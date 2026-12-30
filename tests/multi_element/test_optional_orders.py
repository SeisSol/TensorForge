# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Orders of a chain that an element may leave out (`Tensor.optional`), in the
slot form.

SeisSol's predictor computes every derivative of an element and few elements
have a place for them.  The next order reads the one before in every element,
so that a lane finds it in registers or in the warp's shared memory
(`element_group.unread`), as an order that nothing stores -- and memory gets
it where the element's pointer is one.

Checked: the section, which is that of a kernel that stores them all; where
the plan holds the orders; which forms take the section and why the others do
not; that the text reaches such an output nowhere but under the condition that
there is a place for it; and every output against NumPy, over elements that
leave out all, some or none, of small lists and of SeisSol's predictors -- on
a device as well."""

from __future__ import annotations

import re

import numpy as np
import pytest

import test_bernstein_predictor as bernstein
import test_nodal_corrector as corrector
import test_row_blocks as blocks
import test_row_results as results
import test_slot_carry as carry
import test_unstored_orders as nowhere
from harness.element_group import every
from harness.subject import Subject
from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.generators.legalize import legalize
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

ROWS, COLUMNS = 20, 9

#: Two operators, their numbers known to the generator: an order has fewer
#: rows than the one before it.
NUMBERS = {'D': np.triu(np.fromfunction(lambda i, j: 1 + (i + 2 * j) % 5,
                                        (ROWS, ROWS)), 4),
           'E': 2 * np.eye(ROWS, k=5) - np.eye(ROWS, k=6)}


def _taylor(orders=3, optional='orders', datatype=Datatype.F64, then='',
            alignment=128):
    """The Taylor expansion of `A` -- each order the derivative of the one
    before, along two directions -- and the sum of its terms, `I`.  With one
    thing more, where `then` names it.  `optional`: the outputs an element
    may leave out, by name, or all but the sum."""
    names = [f'O{n}' for n in range(1, orders + 1)]
    ops = Operations(
        temporaries='U V', constants='D E', numbers=NUMBERS,
        optional=' '.join([*names, 'X']) if optional == 'orders' else optional,
        datatype=datatype, alignment=alignment, shapes={
            **{x: (ROWS, COLUMNS) for x in ('A', 'I', 'U', 'V', 'X', *names)},
            **{x: (COLUMNS, COLUMNS) for x in 'MN'},
            **{x: (ROWS, ROWS) for x in 'DE'}, 'G': (1, orders + 1)})
    ops.scaled('I', 'A', 'G', (0, 0))
    for n, (before, name) in enumerate(zip(['A', *names], names), 1):
        ops.product('U', before, 'M')
        ops.product(name, 'D', 'U')
        ops.product('V', before, 'N')
        ops.product(name, 'E', 'V', add=True)
        if then == 'added to' and n == 1:
            ops.scaled(name, 'A', 'G', (0, 1), add=True)
        ops.scaled('I', name, 'G', (0, n), add=True)
    if then == 'read by nothing':
        ops.product('U', names[-1], 'M')
        ops.product('X', 'D', 'U')
    return ops


THEN = ['', 'added to', 'read by nothing']

#: How the lanes hold the orders -- the registers they may come to, by type
#: -- and write the outputs.
HOLDS = {'carried': dict.fromkeys(Datatype, 'auto'),
         'nothing carried': dict.fromkeys(Datatype, 'off'),
         'some carried': {Datatype.F32: 80, Datatype.F64: 130}}
WRITES = {'by lines': 'on', 'by lanes': 'off'}
TARGETS = [('sm_90a', Datatype.F32), ('sm_100a', Datatype.F64)]

each_way = [pytest.mark.parametrize('writes', sorted(WRITES)),
            pytest.mark.parametrize('holds', sorted(HOLDS)),
            pytest.mark.parametrize('arch,datatype', TARGETS,
                                    ids=[arch for arch, _ in TARGETS])]


def _each_way(test):
    """In every way the lanes hold the orders and write the outputs."""
    for mark in each_way:
        test = mark(test)
    return test


def _options(holds, writes, datatype=Datatype.F32):
    return {**carry.SLOTS, 'slot_carry': HOLDS[holds][datatype],
            'slot_lines': WRITES[writes]}


# -- the section and the plan ----------------------------------------------- #

def _section(ops):
    section, why = eg.classify(legalize(ops.descriptions))
    assert section is not None, why
    return section


@pytest.mark.parametrize('then', THEN)
def test_the_section_is_the_one_that_stores_them_all(then):
    """The orders are tensors of the element's, which every one of them
    computes: neither a temporary in their place nor a condition is left."""
    left_out, stored = (_section(_taylor(then=then, optional=optional))
                        for optional in ('orders', ''))
    assert nowhere._phases(left_out) == nowhere._phases(stored)
    assert eg.slot_signature(left_out) == eg.slot_signature(stored)
    for section in (left_out, stored):
        assert not any(b.tensor.alias.startswith('_')
                       for b in section.inputs)
    aliases = [t.alias for t in left_out.outputs]
    assert aliases == [t.alias for t in stored.outputs]
    may = [t for t in left_out.outputs if t.optional]
    assert sorted(t.alias for t in may) == sorted(set(aliases) - {'I'})
    # What nothing reads is computed for its element's memory alone.
    assert [t.alias for t in may if not eg.taken_up(left_out, t)] == [
        'X'] * (then == 'read by nothing')
    assert all(eg.unread(t) == t.optional for t in left_out.outputs)
    assert not any(eg.unread(t) for t in stored.outputs)


def _plan(arch, datatype, then='', orders=3, **options):
    """`(section, plan, areas)`: what the warp's shared memory holds by the
    plan."""
    section = _section(_taylor(orders, datatype=datatype, then=then))
    context = carry._context('s' if datatype is Datatype.F32 else 'd', arch,
                             **options)
    plan, why = eg.slots_plan(section, context)
    assert plan is not None, why
    return section, plan, eg.slot_areas(section, plan, context, lambda t: 128)


@pytest.mark.parametrize('then', THEN)
@_each_way
def test_a_pass_finds_every_row_it_reads(arch, datatype, holds, writes, then):
    """In registers, or in the one place that the output has in the warp's
    shared memory; and whole lines go out of the same place."""
    section, plan, areas = _plan(arch, datatype, then, **_options(
        holds, writes, datatype))
    passes = eg.slot_passes(section, plan.phases)
    places = {id(area.tensor): area for area in areas}
    assert len(places) == len(areas)
    lost = set()
    for tensor in (t for t in section.outputs if t.optional):
        t, area = id(tensor), places.get(id(tensor))
        back = any(not {*each.reads.get(t, ()), *each.adds.get(t, ())}
                   <= nowhere._found(plan, n, t)
                   for n, each in enumerate(passes)
                   if any(t in before.assigns for before in passes[:n]))
        if back:
            lost.add(tensor.alias)
        if writes == 'by lines':
            assert area.last == max(
                n for n, each in enumerate(passes)
                if t in each.assigns or t in each.adds)
            assert area.read == back
        elif back:
            assert (area.last, area.read) == (-1, True)
        else:
            assert area is None
    # The last order is read by the pass that computes it, for the sum.
    back = {'O1', 'O2', *['O3'] * (then == 'read by nothing')}
    assert lost <= back and bool(lost) == (holds != 'carried')
    assert lost == back or holds != 'nothing carried'
    # A little more than a pass takes by itself: the rows of two orders come
    # to too much where nothing else shares them.
    assert any(nowhere._found(plan, n, id(t)) for n in range(len(passes))
               for t in section.outputs if t.optional) == (
        holds == 'carried' or holds == 'some carried' and then != '')


def _said(areas):
    return [(area.tensor.alias, area.place, area.room, area.last, area.read)
            for area in areas]


@pytest.mark.oracle
def test_a_place_that_does_not_grow_is_for_the_passes_alone(monkeypatch):
    """Whole lines take more room than the lanes' columns do, and an SM is to
    have as much for so many blocks: where that is too much the lanes store
    their own."""
    way = 'sm_90a', Datatype.F32
    options = {n: _options('nothing carried', n) for n in WRITES}
    alone, grown = (_said(_plan(*way, **options[n])[2])
                    for n in ('by lanes', 'by lines'))
    assert {last for *_, last, _ in alone} == {-1}
    assert all(last >= 0 for *_, last, _ in grown)
    orders = {alias for alias, *_ in alone}
    assert orders == {'O1', 'O2'}
    most = max(place + room for _, place, room, _, _ in alone)
    assert most < max(place + room for alias, place, room, _, _ in grown
                      if alias in orders)
    context = carry._context(arch='sm_90a')
    monkeypatch.setattr(
        every, 'SLOT_ORDER_BLOCKS',
        context.target.hw.local_mem_size_per_sm // 4 // most)
    held = _said(_plan(*way, **options['by lines'])[2])
    assert [area for area in held if area[0] in orders] == alone
    assert {alias for alias, _, _, last, _ in held if last >= 0} == {
        'O3', 'I'}
    ops = _taylor(datatype=Datatype.F32)
    built = ops.build('sm_90a', **options['by lines'])
    assert ops.wrong_in(built, batch=7, within=2e-5) == {}


def test_an_order_that_lies_in_no_place_is_an_error(monkeypatch):
    """The lowering reads nothing of it in the element's memory."""
    plan = eg.slot_orders
    monkeypatch.setattr(every, 'slot_orders', lambda *given: plan(*given)[1:])
    with pytest.raises(InternalError, match='which nothing stores, no '
                                            'register holds and no shared'):
        _taylor().build('sm_90a', **_options('nothing carried', 'by lanes'))


# -- the other forms -------------------------------------------------------- #

NO_PLACE = 'is an output that an element may leave out, and '


@pytest.mark.parametrize('then,optional,found', [
    ('', 'orders', 'O1'), ('read by nothing', 'orders', 'O1'),
    ('', 'I', 'I')], ids=['an order', 'and one that nothing reads', 'the sum'])
def test_the_lanes_form_reads_the_orders_from_memory(then, optional, found):
    """And the sum, which takes each order's term behind the ones before."""
    ops = _taylor(1, then=then, optional=optional)
    built = ops.build('sm_90a', **corrector.LANES)
    assert built.built._element_group is None
    assert built.built._group_refusal == (
        f'{found} {NO_PLACE}the lanes form reads the orders before from '
        f'memory')
    assert ops.wrong_in(built) == {}


def test_the_lanes_form_takes_what_nothing_reads_again():
    """It stores a column by lane, and asks."""
    ops = _taylor(optional='X', then='read by nothing')
    races = []
    built = ops.build('sm_90a', **corrector.LANES)
    group = built.built._element_group
    assert group is not None, built.built._group_refusal
    assert eg.plan_form(group) == 'lanes'
    assert ops.wrong_in(built, races, batch=7, masked={1, 5}) == {}
    assert races == []
    reached = _reached(ops, built.get_kernel())
    assert reached['X'] and all(reached['X']) and not any(reached['O1'])


@pytest.mark.parametrize('arch,options', [
    ('sm_90a', corrector.WARP), ('sm_100a', corrector.TILE)],
    ids=['warp', 'tile'])
def test_a_form_that_does_not_ask_refuses_it(arch, options):
    """They write an output through a table of the group's pointers, or read
    it back to add to it."""
    def product(optional):
        ops = Operations(
            temporaries='U', constants='D', numbers={'D': NUMBERS['D']},
            optional=optional, datatype=Datatype.F32, alignment=128, shapes={
                'A': (ROWS, COLUMNS), 'U': (ROWS, COLUMNS),
                'C': (ROWS, COLUMNS), 'D': (ROWS, ROWS),
                'M': (COLUMNS, COLUMNS)})
        ops.product('U', 'A', 'M')
        ops.product('C', 'D', 'U')
        return ops
    stored = product('').build(arch, **options)
    if options is corrector.WARP:
        assert stored.built._element_group is not None
    ops = product('C')
    built = ops.build(arch, **options)
    assert built.built._element_group is None
    assert built.built._group_refusal == (
        f'C {NO_PLACE}only the lanes forms ask whether there is a place for '
        f'it')
    assert ops.wrong_in(built, within=2e-5) == {}


def _of_an_input(addressing, batch, alignment=128):
    """`X`, which nothing reads, of an input `Q` that nothing else is made
    of."""
    ops = _taylor(1, datatype=Datatype.F32, alignment=alignment)
    ops.shapes['Q'] = ROWS, COLUMNS
    ops.product('U', 'Q', 'M')
    ops.product('X', 'D', 'U')
    for name, by in (('Q', addressing), ('M', Addressing.PTR_BASED)):
        ops.tensors[name].addressing = by
    return Subject(ops.descriptions, Datatype.F32, batch)


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['LANES', 'SLOTS'])
@pytest.mark.parametrize('addressing', [
    Addressing.PTR_BASED, Addressing.STRIDED], ids=['pointers', 'a stride'])
def test_an_input_of_one_alone_is_not_read(addressing, form):
    """A lane computes an output for its element whether or not that has a
    place for it, and reads what it is made of.  Whoever has no use for an
    input need not have a pointer to it."""
    subject = _of_an_input(addressing, 9)
    built = subject.build('sm_90a', 'cuda', **getattr(corrector, form))
    why = built.built._group_refusal
    if addressing is Addressing.PTR_BASED:
        assert (subject.unneeded['Q'] == subject.absent['X']).all()
        assert built.built._element_group is None
        assert re.fullmatch(
            r'operation \d+ reads Q for X alone, and an element that leaves '
            r'this out need not have the other', why)
    else:
        assert subject.unneeded == {}
        assert (built.built._element_group is None) == (form == 'LANES'), why
    verdict = subject.on_host(built, padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.gpu
def test_an_input_of_one_alone_on_a_device(target, cache_root,
                                           tensorforge_include):
    """Its pointers lead nowhere there: a kernel that reads it faults.  The
    elements lie one behind the other in the buffers, on no more than their
    numbers' own alignment."""
    subject = _of_an_input(Addressing.PTR_BASED, 67, alignment=0)
    assert 0 < subject.unneeded['Q'].sum() < 67
    built = subject.build(target.arch, target.backend, multi_element='off')
    verdict = subject.on_device(built, target, cache_root,
                                tensorforge_include)
    assert verdict.right, verdict


def test_what_it_held_is_no_input_of_the_section():
    """A first operation that adds to what the element holds: there may be
    nothing.  The per-element kernel adds where there is a place."""
    ops = _taylor(1)
    ops.scaled('X', 'O1', 'G', (0, 0), add=True)
    built = ops.build('sm_90a', **carry.SLOTS)
    assert built.built._element_group is None
    assert re.fullmatch(
        r'operation \d+ adds to what X holds, which an element may leave out',
        built.built._group_refusal)
    assert ops.wrong_in(built) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['LANES', 'SLOTS'])
def test_a_term_of_one_alone_that_reads_it(form):
    """A sum that nothing but the output takes, what the output held before
    among its terms: computed where there is a place for the output, and read
    out of what stands for it, as the copy into the element's memory is."""
    lists = []
    for optional in ('', 'C'):
        ops = Operations(
            temporaries='V', constants='D', numbers={'D': NUMBERS['D']},
            optional=optional, datatype=Datatype.F64, alignment=128, shapes={
                **{x: (ROWS, COLUMNS) for x in 'ACV'},
                **{x: (COLUMNS, COLUMNS) for x in 'MN'}, 'D': (ROWS, ROWS)})
        ops.product('C', 'A', 'M')
        ops.product('V', 'A', 'N')
        ops.scaled('V', 'C', add=True)
        ops.product('C', 'D', 'V', add=True)
        lists.append(ops)
    for ops in lists:
        built = ops.build('sm_90a', **getattr(corrector, form))
        assert built.built._element_group is None
        assert built.built._group_refusal == (
            'C is written and read in the section, read before its last '
            'write')
        assert ops.wrong_in(built) == {}


# -- the text --------------------------------------------------------------- #

def _nested(text):
    """Each line of `text`, and the conditions it stands under."""
    around = []
    for line in text.splitlines():
        yield line, ' && '.join(around)
        opened = re.match(r'\s*if \((.*)\) \{$', line)
        for _ in range(line.count('{') - line.count('}')):
            around.append(opened[1] if opened else '')
        for _ in range(line.count('}') - line.count('{')):
            around.pop()


def _reached(ops, text):
    """Of each tensor, by alias: for every access of the text to an element's
    memory of it whether it stands under the condition that there is one."""
    alias = {f'glb_{t.name}': alias for alias, t in ops.tensors.items()}
    out, means, words = {}, {}, {}
    for line, held in _nested(text):
        value = re.match(r'\s*(?:const )?bool (\w+) = (.*);$', line)
        if value:
            means[value[1]] = value[2]
        word = re.match(r'\s*\w+ \*const (e(\w+)_\d+) = '
                        r'reinterpret_cast<\w+\*>\((\w+)\);$', line)
        if word:
            words[word[1]] = word[2], f'{word[3]} != 0'
        for _ in range(3):
            held = re.sub(r'\b\w+_in\b', lambda m: means.get(m[0], m[0]),
                          held)
        for name in re.findall(r'\bglb_\w+(?=\[)', line):
            out.setdefault(alias.get(name, name), []).append(
                f'{name} != nullptr' in held)
        for name in re.findall(r'\be\w+_\d+(?=\[)', line):
            if name in words:
                tensor, there = words[name]
                out.setdefault(tensor, []).append(there in held)
    return out


@pytest.mark.parametrize('then', THEN)
@_each_way
def test_memory_is_reached_where_there_is_a_place(arch, datatype, holds,
                                                  writes, then):
    """Every store, and what asks a sector of L2 for it, and nothing is ever
    read there.  Of the others no access asks."""
    ops = _taylor(datatype=datatype, then=then)
    text = ops.build(arch, **_options(
        holds, writes, datatype)).get_kernel()
    reached = _reached(ops, text)
    may = {'O1', 'O2', 'O3', *['X'] * (then == 'read by nothing')}
    for alias in may:
        assert reached[alias] and all(reached[alias]), alias
        name = ops.tensors[alias].name
        assert not re.search(rf'= [^=;\n]*\bglb_{name}\[', text)
    for alias in ('A', 'M', 'N', 'G'):
        assert reached[alias] and not any(reached[alias]), alias


@pytest.mark.parametrize('holds', ['carried', 'nothing carried'])
def test_shared_memory_gets_what_nobody_reads_there_for_a_place_alone(holds):
    """An order that the registers hold lies there to be written out: an
    element without a place for it has no use for that, and one that a pass
    reads there has."""
    ops = _taylor(datatype=Datatype.F32)
    text = ops.build('sm_90a', **_options(holds, 'by lines')).get_kernel()
    means = dict(re.findall(r'bool (\w+) = (.*);', text))
    kept = [means.get(asked, asked) for asked in re.findall(
        r'if \((\w+)\) \{\n\s*\*\([^\n]*\)&\w+_a\[[^\n]*\] = ', text)]
    for alias in ('O1', 'O2', 'O3'):
        name = f'glb_{ops.tensors[alias].name} != nullptr'
        read = holds != 'carried' and alias != 'O3'
        # Twenty rows, four at a time.
        assert sum(name in asked for asked in kept) == 5 * (not read)
    assert len(kept) > 15
    # Nor is it read there: of three elements' 45 stores, 32 at a time.
    assert len(re.findall(
        r'if \([^\n]*\) \{\n[^\n]* = \*\([^\n]*\)&\w+_a\[[^\n]*;\n'
        r'\s*\*\([^\n]*\)&eO\d_\d+\[', text)) == 3 * 5


@pytest.mark.parametrize('arch,datatype', TARGETS,
                         ids=[arch for arch, _ in TARGETS])
def test_a_warp_without_a_place_passes_a_whole_output_over(arch, datatype):
    """Its pointers go round the lanes, and the lines out of shared memory,
    where any element of the warp has a place for it.  Of the sum that all
    have, everywhere."""
    ops = _taylor(datatype=datatype, then='read by nothing')
    words, asks = {}, {}
    for line, held in _nested(ops.build(arch, **_options(
            'carried', 'by lines', datatype)).get_kernel()):
        word = re.match(r'\s*int64_t (\w+) = .*reinterpret_cast<int64_t>'
                        r'\(glb_(\w+)\)', line)
        if word:
            words[word[1]] = word[2]
        handed = re.search(r'gather<32>\((\w+_p),', line)
        if handed:
            asks.setdefault(words[handed[1]], set()).add(bool(re.search(
                rf'Operation::Or>, 32, 1, bool>\(\({handed[1]} != 0\)\)',
                held)))
    assert asks == {ops.tensors[alias].name: {alias != 'I'}
                    for alias in ('O1', 'O2', 'O3', 'X', 'I')}


# -- the numbers ------------------------------------------------------------ #

def _right(ops, built, datatype=Datatype.F32, **how):
    group = built.built._element_group
    assert group is not None, built.built._group_refusal
    assert eg.plan_form(group) == 'slots'
    races = []
    within = 1e-10 if datatype is Datatype.F64 else 2e-5
    assert ops.wrong_in(built, races, **{'batch': 7, **how},
                        within=within) == {}
    assert races == []


@pytest.mark.oracle
@pytest.mark.parametrize('then', THEN)
@_each_way
def test_each_element_gets_what_it_has_a_place_for(arch, datatype, holds,
                                                   writes, then):
    ops = _taylor(datatype=datatype, then=then)
    _right(ops, ops.build(arch, **_options(holds, writes, datatype)),
           datatype)


@pytest.mark.oracle
@_each_way
def test_the_sum_itself(arch, datatype, holds, writes):
    """Which nothing reads and every pass adds to."""
    ops = _taylor(datatype=datatype, optional='I')
    _right(ops, ops.build(arch, **_options(holds, writes, datatype)),
           datatype)


@pytest.mark.oracle
@pytest.mark.parametrize('second', ['an operator\'s', 'a mixing one'])
@pytest.mark.parametrize('arch,writes', [
    ('sm_90a', 'by lines'), ('sm_90a', 'by lanes'), ('gfx942', 'by lanes')])
def test_a_sum_that_one_pass_takes(arch, writes, second):
    """No pass reads what another has left: no place in shared memory but for
    whole lines, and none is missing where a target has none to give.  Its
    terms are one step of the section, or a step for each kind of product."""
    ops = Operations(
        temporaries='U V', constants='D E', numbers=NUMBERS, optional='C',
        datatype=Datatype.F32, alignment=128, shapes={
            **{x: (ROWS, COLUMNS) for x in 'ACUV'},
            **{x: (COLUMNS, COLUMNS) for x in 'MN'},
            **{x: (ROWS, ROWS) for x in 'DE'}})
    ops.product('U', 'A', 'M')
    ops.product('C', 'D', 'U')
    if second == 'a mixing one':
        ops.product('C', 'A', 'N', add=True)
    else:
        ops.product('V', 'A', 'N')
        ops.product('C', 'E', 'V', add=True)
    assert sum(step.dest.alias == 'C' for step in _section(ops).steps) == (
        2 if second == 'a mixing one' else 1)
    built = ops.build(arch, backend='hip' if arch == 'gfx942' else 'cuda',
                      **_options('nothing carried', writes))
    _right(ops, built)
    assert ('&totalShrMem[' in built.get_kernel()) == (writes == 'by lines')


@pytest.mark.oracle
@pytest.mark.parametrize('writes', sorted(WRITES))
@pytest.mark.parametrize('arch', ['sm_86', 'sm_90a'])
def test_rows_that_end_inside_an_access(arch, writes):
    """What is left of the access is not read to write it whole: an element
    that leaves the output out has nothing there."""
    ops = _taylor(2, datatype=Datatype.F32)
    ops.product('U', 'O2', 'N')
    ops.product('X', 'D', 'U', rows=ROWS - 2)
    _right(ops, ops.build(arch, **_options('carried', writes)))


@pytest.mark.oracle
def test_the_traces_of_all_faces():
    """Of three axes in the description, a matrix in blocks of rows to the
    kernel (`legalize._stacked_rows`): the output it stands for is one that
    an element may leave out."""
    description = blocks._description(4, 's')
    description['version'] = 9
    for tensor in description['tensors']:
        tensor['flags']['optional'] = tensor['name'] == 'faceTracesBlock'
    subject = Subject(description, Datatype.F32, 9)
    assert subject.absent['faceTracesBlock'].sum() == 4
    built = subject.build('sm_90a', 'cuda', multi_element='off')
    verdict = subject.on_host(built, padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.oracle
@pytest.mark.parametrize('writes', sorted(WRITES))
def test_a_masked_element_keeps_all_it_has(writes):
    ops = _taylor(datatype=Datatype.F32)
    _right(ops, ops.build('sm_90a', **_options('nothing carried', writes)),
           batch=10, masked={0, 4, 7})


@pytest.mark.oracle
@pytest.mark.parametrize('add', [False, True])
@pytest.mark.parametrize('faces', [1, 2])
def test_a_result_that_the_lanes_make_by_rows(add, faces):
    """`Wf = Tf Mf` behind the columns (`rowpart.split_results`): a lane
    stores its row, and reads what it adds to, where there is a place."""
    ops = results._waves(faces=faces, add=add, optional='W0')
    built = ops.build('sm_90', **results.SLOTS)
    tail = built.built._element_group.section.tail
    assert tail is not None and ops.tensors['W0'] in tail.results
    _right(ops, built, batch=9, masked={3})


def _predictor(system, order, precision):
    """SeisSol's, as recorded, each of whose derivatives an element may leave
    out."""
    description = bernstein._description(system, order, precision)
    description['version'] = 9
    for tensor in description['tensors']:
        tensor.setdefault('binding', None)
        tensor['flags']['optional'] = tensor['name'].startswith('dQ(')
    return description


def _subject(system, order, precision, batch):
    subject = Subject(_predictor(system, order, precision),
                      results.ahead.TYPES[precision], batch)
    assert sorted(subject.absent) == [f'dQ({n})' for n in range(order)]
    assert all(0 < left_out.sum() < batch
               for left_out in subject.absent.values())
    return subject


@pytest.mark.oracle
@pytest.mark.parametrize('system,order,precision,arch,holds,writes', [
    ('elastic', 4, 's', 'sm_90a', 'carried', 'by lines'),
    ('elastic', 4, 's', 'sm_90a', 'carried', 'by lanes'),
    ('elastic', 4, 's', 'sm_100a', 'nothing carried', 'by lines'),
    ('elastic', 4, 's', 'sm_100a', 'nothing carried', 'by lanes'),
    ('acoustic', 6, 's', 'sm_90a', 'carried', 'by lines'),
    ('elastic', 6, 'd', 'sm_100a', 'carried', 'by lines')])
def test_seissols_predictor(system, order, precision, arch, holds, writes):
    subject = _subject(system, order, precision, 9)
    built = subject.build(arch, 'cuda', **_options(
        holds, writes, subject.datatype))
    assert eg.plan_form(built.built._element_group) == 'slots'
    verdict = subject.on_host(built, padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.gpu
@pytest.mark.parametrize('form', ['slots by lines', 'slots', 'element'])
@pytest.mark.parametrize('system,order,precision', [
    ('elastic', 4, 's'), ('acoustic', 6, 's'), ('elastic', 6, 'd')])
def test_seissols_predictor_on_a_device(
        system, order, precision, form, target, cache_root,
        tensorforge_include):
    """In several blocks at once, the last of them not full.  The group forms
    leave the rows a column is padded with."""
    options = {'multi_element': 'off'}
    if form != 'element':
        if target.backend != 'cuda':
            pytest.skip('orders that memory may not hold lie in shared '
                        'memory under CUDA alone')
        options = {**carry.SLOTS, 'slot_lines': 'on' if 'lines' in form
                   else 'off'}
    subject = _subject(system, order, precision, 67)
    built = subject.build(target.arch, target.backend, **options)
    if form != 'element':
        assert eg.plan_form(built.built._element_group) == 'slots'
    verdict = subject.on_device(built, target, cache_root,
                                tensorforge_include,
                                padding_kept=form != 'element')
    assert verdict.right, verdict

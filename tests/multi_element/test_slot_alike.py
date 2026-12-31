# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a section does for each member of a family, in the kernel once.

A cell hands the same to each of its four faces, each time where a number of
the cell's says so: traces of its state and of the terms of its series, sums
over them at several times, a copy in a buffer.  The phases for one face differ
from the next one's in the condition, in where the results go, and in which
modes of the cell the operator takes.  The slot form has them for the first
face (`element_group.written_once`), in a loop over the faces that each element
has left, whichever another element of the warp is at (`multi_element.turns`).

Checked: what is a family and what is none, for each thing that a loop could
not have two of; that the kernel has the phases once and counts what it
computes for all; which rows a lane holds and which it reads for the face at
hand; and every output against NumPy, for every set of the members that an
element may take part in, with an order that the kernel keeps to itself, and
on a device."""

from __future__ import annotations

import dataclasses
import itertools
import operator
import re
from types import SimpleNamespace

import numpy as np
import pytest

import test_slot_carry as carry
import test_slot_conditions as conditions
from harness.element_group import every
from harness.subject import Subject
from small_lists import Operations
from tensorforge.analysis.pipeline import executed_flops
from tensorforge.backend.instructions.compute.multi_element.turns import (
    _Turns, choice)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

#: The modes of a cell and those of its series' second term, and what a face
#: gets of them.
STATE, TERM, ROWS, COLUMNS = 20, 10, 6, 9


def _operators(faces, state=STATE, term=TERM):
    """An operator for each face: the numbers of the first at other modes of
    the cell.  Those that the second term has stay among themselves."""
    first = np.zeros((ROWS, state))
    for i in range(ROWS):
        first[i, [i, i + 5, term + i]] = 1.0 + i, -2.5, 0.25
    out = {}
    for n in range(faces):
        draw = np.random.default_rng(n)
        modes = np.r_[draw.permutation(term),
                      term + draw.permutation(state - term)]
        out[f'O{n}'] = np.zeros_like(first)
        out[f'O{n}'][:, modes] = first
    return out


def _trace(ops, n, when, state='Q', **more):
    """What face `n` gets in every list: the traces of the state and of the
    term `R`."""
    ops.windowed(f'F{n}', f'O{n}', state, when=when, **more)
    ops.windowed(f'G{n}', f'O{n}', 'R', when=when)


def _each(third=None, faces=4, when='p{}', numbers=None, state=STATE,
          term=TERM, others=_trace, ahead=None, **options):
    """What each face gets where its condition says so: `others` lists that,
    and `third` instead of it for the third face.  `ahead` lists what the
    kernel does before."""
    numbers = {**_operators(faces, state, term),
               'C': np.array([[2.0, 3.0, 2.0]]), 'K': np.eye(state) * 1.5,
               **(numbers or {})}
    options.setdefault('flags', ' '.join(f'p{n}' for n in range(faces)))
    ops = Operations(
        constants=' '.join(numbers), numbers=numbers,
        shapes={**{name: each.shape for name, each in numbers.items()},
                **{name: (state, COLUMNS) for name in 'QPRWD'},
                'M': (COLUMNS, COLUMNS),
                **{f'{x}{n}': (ROWS, COLUMNS) for x in 'FGX'
                   for n in range(faces)}, **options.pop('shapes', {})},
        **{'datatype': Datatype.F32, **options,
           'stored': {'R': ([0, 0], [term, COLUMNS]),
                      **options.get('stored', {})}})
    if ahead is not None:
        ahead(ops)
    for n in range(faces):
        (third if third and n == 2 else others)(ops, n, when.format(n))
    return ops


def _families(gen):
    """The conditions of each family's members, by the section's loops."""
    return [' '.join(flag.view.tensor.alias if flag.bit is None else
                     str(flag.bit) for when in family.whens for flag in when)
            for family in gen.built._element_group.section.alike]


def _loops(gen):
    return gen.get_kernel().count('while (true)')


# -- a family --------------------------------------------------------------- #

def test_what_each_face_gets_is_there_once():
    """The four faces' traces, two phases instead of eight; the operators'
    numbers with them."""
    gen = conditions._built(_each(), 'sm_90a')
    section = gen.built._element_group.section
    assert _families(gen) == ['p0 p1 p2 p3'] and _loops(gen) == 1
    assert [phase.main[-1].dest.alias for phase in section.phases()] == [
        'F0', 'G0']
    apart = conditions._built(_each(), 'sm_90a', slot_alike=False)
    assert _families(apart) == [] and _loops(apart) == 0
    assert len(apart.built._element_group.section.phases()) == 8
    assert len(gen.get_kernel()) < 0.7 * len(apart.get_kernel())


def test_the_kernels_comment_says_who_takes_turns(monkeypatch):
    monkeypatch.setattr(every, 'SLOT_UNSTORED', 50)
    text = conditions._built(_each(when='!p{} q', flags='p0 p1 p2 p3 q', bits={
        f'p{n}': ('w', 3 * n) for n in range(4)}), 'sm_90a').get_kernel()
    line, = (line for line in text.splitlines() if '// alike:' in line)
    assert line.split('// alike: ')[1] == (
        '2 operations once for 4 members of a family, which an element goes '
        'through one after the other: !w[0] q | !w[3] q | !w[6] q | !w[9] q; '
        'Q, R by the rows of the one at hand')


def test_it_counts_what_it_computes_for_all():
    """As often as an element goes through the loop at most
    (`executed_flops`, an upper bound).  Not to the last one: which of a
    row's terms comes first is another matter for each face."""
    once, apart = (executed_flops(conditions._built(
        _each(), 'sm_90a', slot_alike=alike)) for alike in (True, False))
    assert once == pytest.approx(apart, rel=0.05)


def test_a_face_reads_its_own_modes_by_the_same_numbers():
    """The rows of `Alike.rows` are those that each face's operator has the
    first one's numbers at."""
    ops = _each()
    family, = conditions._built(
        ops, 'sm_90a').built._element_group.section.alike
    rows = {ops.tensors['Q'] is tensor: family.rows[id(tensor)]
            for tensor in map(ops.tensors.get, 'QR')
            if id(tensor) in family.rows}
    operators = _operators(4)
    assert set(rows) == {True, False}
    for state, mine in rows.items():
        used = {k for k in np.flatnonzero(operators['O0'].any(axis=0))
                if state or k < TERM}
        assert set(mine) == used
        for first, each in mine.items():
            for n, row in enumerate(each):
                assert (operators[f'O{n}'][:, row]
                        == operators['O0'][:, first]).all()


# -- what is none ----------------------------------------------------------- #

def _another_number():
    numbers = _operators(4)
    numbers['O2'][numbers['O2'] == 1.0] = 1.25
    return _each(numbers=numbers)


def _another_factor():
    def third(ops, n, when):
        _trace(ops, n, when, factor=('C', (0, 1)))
    return _each(third)


def _added():
    return _each(lambda ops, n, when: _trace(ops, n, when, add=True))


def _fewer_rows():
    return _each(lambda ops, n, when: _trace(ops, n, when, rows=(0, 4)),
                 stored={'F2': ([0, 0], [4, COLUMNS])})


def _of_another_state():
    return _each(lambda ops, n, when: _trace(ops, n, when, state='P'))


def _with_room_behind():
    return _each(padded={'F2': 256})


def _with_something_more():
    def third(ops, n, when):
        _trace(ops, n, when)
        ops.windowed(f'X{n}', f'O{n}', 'P', when=when)
    return _each(third)


def _in_another_order():
    def third(ops, n, when):
        ops.windowed(f'G{n}', f'O{n}', 'R', when=when)
        ops.windowed(f'F{n}', f'O{n}', 'Q', when=when)
    return _each(third)


OTHERS = [_another_number, _another_factor, _added, _fewer_rows,
          _of_another_state, _with_room_behind, _with_something_more,
          _in_another_order]


@pytest.mark.oracle
@pytest.mark.parametrize('listed', OTHERS, ids=lambda each: each.__name__)
def test_a_face_that_gets_something_else_has_phases_of_its_own(listed):
    """And the three others theirs once."""
    ops = listed()
    gen = conditions._built(ops, 'sm_90a')
    assert _families(gen) == ['p0 p1 p3']
    conditions._right(ops, gen)


def test_a_factor_of_the_same_number_is_the_same():
    def third(ops, n, when):
        _trace(ops, n, when, factor=('C', (0, 2)))

    def other(ops, n, when):
        _trace(ops, n, when, factor=('C', (0, 0)))
    gen = conditions._built(_each(third, others=other), 'sm_90a')
    assert _families(gen) == ['p0 p1 p2 p3']


def _taken_up_by_others():
    """`X = K' F1` where `q` holds."""
    ops = _each(flags='p0 p1 p2 p3 q', numbers={'L': np.eye(ROWS) * 3})
    ops.product('X0', 'L', 'F1', add=True, when='q')
    return ops


def _by_way_of_another(back=False):
    """`X = L F` of each face's `F` where `r` says so, and `back` from there
    what the face has besides under its first condition."""
    def each(ops, n, when):
        ops.windowed(f'F{n}', f'O{n}', 'Q', when=when)
        ops.product(f'X{n}', 'L', f'F{n}', when=f'r{n}')
        ops.product(f'G{n}', 'L', f'X{n}' if back else f'F{n}', when=when)
    return _each(others=each, flags=' '.join(
        f'{c}{n}' for c in 'pr' for n in range(4)),
        numbers={'L': np.eye(ROWS)[::-1] * 3})


def _and_back():
    """One loop would have to run within the other."""
    return _by_way_of_another(True)


def _of_the_next_one_too():
    """`G = L X + L F'` of the `X` that a face's `F` was made into, and of the
    next face's `F`: for the first face alone nothing says that it has to
    wait for a trace."""
    def trace(ops, n, when):
        ops.windowed(f'F{n}', f'O{n}', 'Q', when=when)
    ops = _each(others=trace, numbers={'L': np.eye(ROWS)[::-1] * 3},
                flags=' '.join(f'{c}{n}' for c in 'pr' for n in range(4)))
    for n in range(4):
        ops.product(f'X{n}', 'L', f'F{n}', when=f'r{n}')
    for n in range(4):
        ops.product(f'G{n}', 'L', f'X{n}', when=f'p{n} r{n}')
        ops.product(f'G{n}', 'L', f'F{(n + 1) % 4}', add=True,
                    when=f'p{n} r{n}')
    return ops


def _summed_up_behind_them():
    """`X = L F0 + L F1 + ...`: by the names that a loop has another for."""
    ops = _each(numbers={'L': np.eye(ROWS) * 3})
    for n in range(4):
        ops.product('X0', 'L', f'F{n}', add=n > 0)
    return ops


def _two_into_one():
    """The third face's sum goes where the second one's does."""
    def add(ops, n, when):
        ops.windowed(f'F{(0, 1, 1, 3)[n]}', f'O{n}', 'Q', add=True, when=when)
    return _each(others=add)


@pytest.mark.oracle
@pytest.mark.parametrize('listed,families', [
    (_taken_up_by_others, ['p0 p2 p3']),
    (_by_way_of_another, ['p0 p1 p2 p3', 'r0 r1 r2 r3']), (_and_back, []),
    (_of_the_next_one_too, []), (_summed_up_behind_them, []),
    (_two_into_one, [])],
    ids=lambda each: getattr(each, '__name__', ''))
def test_a_face_whose_turn_must_not_be_another(listed, families):
    ops = listed()
    gen = conditions._built(ops, 'sm_90a')
    assert _families(gen) == families
    conditions._right(ops, gen)


def test_two_faces_with_one_result_take_no_turns():
    """Nor where a list has another one's first, as no kernel's phases do."""
    section = conditions._section(_two_into_one())
    steps = sorted(section.steps, key=lambda step: step.dest.alias)
    assert [step.dest.alias for step in steps] == ['F0', 'F1', 'F1', 'F3']
    assert not next(eg.written_once(dataclasses.replace(
        section, steps=tuple(steps)), carry._context('s'))).alike


@pytest.mark.oracle
def test_two_faces_may_have_one_operand():
    """A matrix for each, that of the third the second one's."""
    def each(ops, n, when):
        ops.windowed(f'Z{n}', f'O{n}', 'Q', when=when)
        ops.product(f'X{n}', f'Z{n}', f'M{(0, 1, 1, 3)[n]}', when=when)
    ops = _each(others=each, temporaries='Z0 Z1 Z2 Z3', shapes={
        **{f'M{n}': (COLUMNS, COLUMNS) for n in range(4)},
        **{f'Z{n}': (ROWS, COLUMNS) for n in range(4)}})
    gen = conditions._built(ops, 'sm_90a')
    assert _families(gen) == ['p0 p1 p2 p3']
    conditions._right(ops, gen)


@pytest.mark.oracle
def test_the_state_may_be_added_to_behind_them():
    """As a predictor does, last of all."""
    ops = _each(flags='p0 p1 p2 p3 q')
    ops.product('Q', 'K', 'P', add=True, when='q')
    gen = conditions._built(ops, 'sm_90a')
    assert _families(gen) == ['p0 p1 p2 p3']
    conditions._right(ops, gen)


def test_there_is_a_bit_for_each_member():
    """Of a number of 32, but for its sign: 33 faces are two families."""
    section = next(eg.written_once(conditions._section(_each(faces=33)),
                                   carry._context('s')))
    assert [len(each.whens) for each in section.alike] == [31, 2]


# -- the conditions --------------------------------------------------------- #

def _bits(*places):
    return {f'p{n}': ('w', place) for n, place in enumerate(places)}


CONDITIONS = {
    'flags': {},
    'flags, one the other way': {'when': '!p{}'},
    'two flags each': {'when': 'p{} q', 'flags': 'p0 p1 p2 p3 q'},
    'bits': {'bits': _bits(3, 9, 15, 21)},
    'bits from the last down': {'bits': _bits(21, 15, 9, 3)},
    'the last bit': {'bits': _bits(1, 2, 7, 31)},
    'bits that are not set': {'when': '!p{}', 'bits': _bits(3, 9, 15, 21)}}


@pytest.mark.oracle
@pytest.mark.parametrize('asked', CONDITIONS)
@pytest.mark.parametrize('arch,writes', [
    ('sm_90a', 'by lines'), ('sm_100a', 'by lanes'), ('gfx942', 'by lanes')])
def test_every_set_of_faces(asked, arch, writes):
    """Each element of a warp another.  The bits stay where they are in their
    number as long as an `int` is positive with any of them: a lane takes the
    lowest by the number's negative."""
    ops = _each(**CONDITIONS[asked])
    gen = conditions._built(ops, arch, writes)
    assert len(_families(gen)) == _loops(gen) == 1
    assert max(map(int, re.findall(r'(?<![\w.])\d+(?![\w.])',
                                   gen.get_kernel()))) < 2**31
    conditions._right(ops, gen)


@pytest.mark.oracle
@pytest.mark.parametrize('bits', [{}, _bits(0, 1, 2, 3)],
                         ids=['flags', 'bits'])
def test_a_masked_element_has_no_turn(bits):
    ops = _each(bits=bits)
    conditions._right(ops, conditions._built(ops, 'sm_90a'),
                      masked={3, 5, 15})


# -- what a lane holds of the cell ------------------------------------------ #

def _sought(gen):
    """The tensors whose rows a lane reads for the face at hand."""
    section, lanes = (getattr(gen.built._element_group, x)
                      for x in ('section', 'lanes'))
    names = {id(t): t.alias for step in section.steps for t in step.reads()}
    return ''.join(sorted({names[t] for each in eg.slot_passes(
        section, lanes.phases) for t in each.sought}))


@pytest.mark.oracle
@pytest.mark.parametrize('most,sought,datatype', [
    (250, '', Datatype.F32), (70, 'Q', Datatype.F32),
    (50, 'QR', Datatype.F32), (100, 'Q', Datatype.F64)])
@pytest.mark.parametrize('arch', ['sm_90a', 'gfx942'])
def test_what_registers_do_not_hold_a_lane_reads_for_each_face(
        arch, most, sought, datatype, monkeypatch):
    """The larger term first."""
    monkeypatch.setattr(every, 'SLOT_UNSTORED', most)
    ops = _each(datatype=datatype)
    gen = conditions._built(ops, arch)
    assert _families(gen) == ['p0 p1 p2 p3'] and _sought(gen) == sought
    conditions._right(ops, gen)


@pytest.mark.oracle
@pytest.mark.parametrize('faces,state,term', [(5, 20, 10), (4, 230, 140)],
                         ids=['more than a word has bytes for', 'high rows'])
def test_which_row_is_the_faces(faces, state, term, monkeypatch):
    """By a byte of a word where that has one for each face, up to the last
    one's of 200 and more."""
    monkeypatch.setattr(every, 'SLOT_UNSTORED', 50)
    ops = _each(faces=faces, state=state, term=term)
    gen = conditions._built(ops, 'sm_90a')
    assert len(_families(gen)[0].split()) == faces and _sought(gen) == 'QR'
    conditions._right(ops, gen)


def test_a_loop_that_no_register_is_left_for_is_none(monkeypatch):
    monkeypatch.setattr(every, 'SLOT_UNSTORED', 20)
    assert _families(conditions._built(_each(), 'sm_90a')) == []


def _of_an_order(rows, then):
    """Traces of `D`, an order of so many `rows` that nothing stores, for the
    faces, and behind them `X0 = L then` where `q` says so."""
    def order(ops):
        ops.product('W', 'Q', 'M')
        ops.windowed('D', 'K', 'W', rows=(0, rows))

    def trace(ops, n, when):
        ops.windowed(f'F{n}', f'O{n}', 'D', when=when)
    ops = _each(others=trace, ahead=order, temporaries='W D',
                flags='p0 p1 p2 p3 q', state=2 * STATE, term=rows,
                stored={'D': ([0, 0], [rows, COLUMNS])},
                numbers={'L': np.ones((ROWS, 2 * STATE))})
    ops.product('X0', 'L', then, when='q')
    return ops


@pytest.mark.oracle
@pytest.mark.parametrize('most,sought,then', [
    (250, '', 'D'), (250, '', 'P'), (30, 'D', 'D')],
    ids=['held', 'held for them alone', 'sought'])
def test_a_face_reads_some_rows_of_an_order(most, sought, then, monkeypatch):
    """Eleven of twenty, the next one others.  Those that a face reads when
    it is at hand it finds in the warp's shared memory alone, though the
    lanes hold all of them for `X0`."""
    monkeypatch.setattr(every, 'SLOT_UNSTORED', most)
    ops = _of_an_order(20, then)
    gen = conditions._built(ops, 'sm_90a', 'by lines')
    assert _families(gen) == ['p0 p1 p2 p3'] and _sought(gen) == sought
    assert ('D' in conditions._places(gen)) == bool(sought)
    conditions._right(ops, gen)


@pytest.mark.oracle
def test_the_warp_meets_behind_a_loop_that_none_of_it_took():
    """`X0` goes where the order was that the faces get traces of, by lanes
    that had others of its columns.  A warp has written that and not read it
    if none of its elements has a face, as the last two have none."""
    ops = _of_an_order(14, 'P')
    gen = conditions._built(ops, 'sm_90a', 'by lines', slot_carry='off')
    assert _families(gen) == ['p0 p1 p2 p3']
    places = conditions._places(gen)
    assert places['D'] == places['X0']
    conditions._right(ops, gen)


def test_a_choice_asks_once_less_than_there_are_things():
    """And gives each member its own."""
    def asked(of):
        return 1 + asked(of[1]) + asked(of[2]) if isinstance(of, tuple) else 0

    def found(of, m):
        while isinstance(of, tuple):
            question, yes, no = of
            of = yes if question >> m & 1 else no
        return of
    for members in range(1, 6):
        for things in itertools.product(range(4), repeat=members):
            tree = choice(things)
            assert [found(tree, m) for m in range(members)] == list(things)
            assert asked(tree) == len(set(things)) - 1


class _Lane:
    """A builder whose values are those of one lane, numbers of 32 bits."""

    MEANING = {'neg': operator.neg, 'bitand': operator.and_,
               'shr': operator.rshift, 'ne': operator.ne,
               'select': lambda which, yes, no: yes if which else no}

    def op(self, name, type_, *args, hint=''):
        out = self.MEANING[name](*args)
        assert all(-1 << 31 <= x < 1 << 31 for x in (*args, out))
        assert name != 'shr' or args[1] < 32
        return out


@pytest.mark.parametrize('numbers', [
    (7, 7, 7), (3, 255, 14, 200), (3, 256, 14, 300), (5, 1, 9, 2, 8)],
    ids=['one', 'bytes', 'more than a byte', 'more than four'])
def test_the_number_of_the_member_at_hand(numbers):
    """Of the first that is left, whichever are behind it."""
    members = range(len(numbers))
    alike = SimpleNamespace(whens=members, rows={})
    for m in members:
        turns = _Turns(_Lane(), alike, ())
        turns.begin(sum(1 << left for left in members[m:]))
        assert turns.number(numbers) == numbers[m]


# -- all that a cell hands over --------------------------------------------- #

#: What a face may get, a letter each: the terms' traces, sums of them at two
#: times, a copy of the integral's trace in a buffer, that added to it, the
#: trace itself, and three of its columns in another basis.
KINDS = 'dtbswu'


def _handed(datatype=Datatype.F32, bits=False, alignment=0, faces=4):
    """A step of a cell's predictor and what the faces get of it: `D` is an
    order that nothing stores, `I` the integral, and `Q` is added to last."""
    each = range(faces)
    numbers = {**_operators(faces), 'K': np.eye(STATE, k=2) * 0.5,
               'C': np.array([[1.0, 0.5], [0.25, 0.125]]),
               'V': conditions._numbers(V=(12, ROWS))['V']}
    flags = [f'{kind}{n}' for n in each for kind in KINDS]
    ops = Operations(
        flags=' '.join(flags), constants=' '.join(numbers), numbers=numbers,
        bits={f: ('w', n) for n, f in enumerate(flags)} if bits else None,
        temporaries=' '.join(('W D J', *(
            f'{x}{n}' for n in each for x in 'XYZ'))),
        datatype=datatype, alignment=alignment,
        stored={'D': ([0, 0], [TERM, COLUMNS]),
                'W': ([0, 0], [STATE, COLUMNS])},
        shapes={**{name: each.shape for name, each in numbers.items()},
                **{name: (STATE, COLUMNS) for name in 'QWDJI'},
                'M': (COLUMNS, COLUMNS),
                **{f'{x}{n}': (ROWS, COLUMNS) for n in each
                   for x in 'XYZFGSHBT'}, **{f'U{n}': (12, 3) for n in each}})
    ops.product('W', 'Q', 'M')
    ops.windowed('D', 'K', 'W', rows=(0, TERM))
    ops.scaled('J', 'Q')
    ops.windowed('J', 'K', 'D', add=True)
    ops.scaled('I', 'J')
    for n in each:
        ops.product(f'Z{n}', f'O{n}', 'J')
        ops.windowed(f'F{n}', f'O{n}', 'Q', when=f'd{n}')
        ops.windowed(f'G{n}', f'O{n}', 'D', when=f'd{n}')
        ops.windowed(f'X{n}', f'O{n}', 'Q', when=f't{n}')
        ops.windowed(f'Y{n}', f'O{n}', 'D', when=f't{n}')
        for time, name in enumerate('SH'):
            ops.scaled(f'{name}{n}', f'X{n}', 'C', (time, 0), when=f't{n}')
            ops.scaled(f'{name}{n}', f'Y{n}', 'C', (time, 1), add=True,
                       when=f't{n}')
        ops.scaled(f'B{n}', f'Z{n}', when=f'b{n}')
        ops.scaled(f'B{n}', f'Z{n}', add=True, when=f's{n}')
        ops.scaled(f'T{n}', f'Z{n}', when=f'w{n}')
        ops.windowed(f'U{n}', 'V', f'Z{n}', columns=(6, 9), add=True,
                     when=f'u{n}', to=0)
    ops.product('Q', 'K', 'J', add=True)
    return ops


def _subject(batch, **options):
    """Every tensor of an element's by a pointer of its own."""
    ops = _handed(**options)
    for name, tensor in ops.tensors.items():
        if name not in (*ops.constants, *ops.flags, *ops.temporaries):
            tensor.addressing = Addressing.PTR_BASED
    return Subject(ops.descriptions, ops.datatype, batch)


@pytest.mark.oracle
@pytest.mark.parametrize('bits', [False, True], ids=['flags', 'bits'])
@pytest.mark.parametrize('arch,datatype,writes', conditions.WAYS[:4], ids=[
    f'{arch}-{datatype.name}-{writes}'
    for arch, datatype, writes in conditions.WAYS[:4]])
def test_all_that_a_cell_hands_over(arch, datatype, writes, bits):
    """Six families; the buffers' copies and the traces, eight units that do
    the same, are two."""
    subject = _subject(11, datatype=datatype, bits=bits)
    gen = subject.build(arch, 'cuda', **{
        **carry.SLOTS, 'slot_lines': conditions.WRITES[writes]})
    named = sorted(_families(gen))
    assert named == sorted(' '.join(
        str(KINDS.index(kind) + 6 * n) if bits else f'{kind}{n}'
        for n in range(4)) for kind in KINDS)
    assert _loops(gen) == 6
    verdict = subject.on_host(gen, padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.oracle
@pytest.mark.parametrize('most,holds,sought,loops', [
    (70, 'auto', 'Q', 6), (50, 'auto', 'DJQ', 6), (50, 'off', 'DJQ', 6),
    (40, 'off', 'DJQ', 5)])
def test_an_order_that_nothing_stores_by_the_faces_rows(
        most, holds, sought, loops, monkeypatch):
    """Out of the warp's shared memory, where another face's results go in
    whole lines meanwhile.  Where no register is left for the family that
    reads the most, the others are there once."""
    monkeypatch.setattr(every, 'SLOT_UNSTORED', most)
    subject = _subject(11)
    gen = subject.build('sm_90a', 'cuda', **{
        **carry.SLOTS, 'slot_lines': 'on', 'slot_carry': holds})
    assert _sought(gen) == sought and _loops(gen) == loops
    verdict = subject.on_host(gen, padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.gpu
@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=['s', 'd'])
@pytest.mark.parametrize('most', [250, 50], ids=['held', 'sought'])
def test_a_cell_on_a_device(datatype, most, target, cache_root,
                            tensorforge_include, monkeypatch):
    monkeypatch.setattr(every, 'SLOT_UNSTORED', most)
    subject = _subject(67, datatype=datatype, bits=True)
    gen = subject.build(target.arch, target.backend, **carry.SLOTS)
    verdict = subject.on_device(gen, target, cache_root, tensorforge_include,
                                padding_kept=True)
    assert verdict.right, verdict

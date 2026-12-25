# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A sum's numbers are made ones its instructions hold (`pir.immediates`).

A DFMA holds the upper half of a double alone, and any other number is moved
into registers ahead of it.  The rows of an operator are often integers times
one factor: such a sum is formed with the integers and the factor applied once.

Here: which numbers an instruction holds, by target; the factor of a sum's
numbers and the runs it is cut into; the sums of bodies built by hand, their
values followed exactly -- as linear forms of what they read, in fractions --
ahead of the pass and behind it; what ends a sum; and SeisSol's kernels, whose
sums the pass scales in F64 on NVIDIA and leaves elsewhere, against NumPy on
the host oracle.  CPU only.
"""

from __future__ import annotations

import math
import random
import re
import struct
from fractions import Fraction

import pytest

import test_form_choices as tfc
import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor as nodal
import test_nodal_predictor_oracle as npo
from tensorforge.backend.pir import IRBuilder, verify
from tensorforge.backend.pir.core import (BOOL, INDEX, BufferType, Effect,
                                          MemSpace, Op, ScalarType,
                                          Uniformity, Value, walk_stmts)
from tensorforge.backend.pir.immediates import (LARGEST, SLACK, common_factor,
                                                runs, scale_sums)
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.target import Target

F32, F64 = Datatype.F32, Datatype.F64
REAL = ScalarType(F64)
SM100 = Target('sm_100a', 'cuda')


def held(value):
    """Whether a DFMA holds the double."""
    return struct.unpack('<Q', struct.pack('<d', value))[0] % 2 ** 32 == 0


# -- what an instruction holds ------------------------------------------------- #

@pytest.mark.parametrize('arch,backend,short,long', [
    ('sm_86', 'cuda', True, False), ('sm_100a', 'cuda', True, False),
    ('gfx908', 'hip', False, False), ('gfx90a', 'hip', True, False),
    ('gfx942', 'hip', True, False), ('gfx1150', 'hip', True, False),
    ('pvc', 'oneapi', False, False), ('pvc', 'esimd', False, False)])
def test_the_numbers_an_instruction_holds(arch, backend, short, long):
    target = Target(arch, backend)
    for value in (38.0, -0.5, 1 + 2.0 ** -20, 2.0 ** 900):
        assert held(value)
        assert target.holds_number(F64, value) is short
    for value in (0.1, 1 / 3, 1 + 2.0 ** -21):
        assert not held(value)
        assert target.holds_number(F64, value) is long
    # Every number of a float, or none.
    assert target.holds_number(F32, 0.1) is (backend != 'oneapi'
                                             and backend != 'esimd')


@pytest.mark.parametrize('arch,backend,expected', [
    ('sm_86', 'cuda', True), ('sm_100a', 'cuda', True),
    ('gfx942', 'hip', False), ('pvc', 'oneapi', False)])
def test_the_vendor_decides_by_default(arch, backend, expected):
    ctx = Context(arch=arch, backend=backend, fp_type=F64)
    assert ctx.get_user_options().short_literals is expected


# -- the factor of a sum's numbers --------------------------------------------- #

def _row(factor, integers):
    return tuple(factor * z for z in integers)


INTEGERS = (3, -7, 12, 5, 1, -30, 8, 9, -2, 15, 4, -11)
#: How many: a sum of them all is worth two statements more.
N = len(INTEGERS)
#: Factors no product of two of which is a quotient of small integers.
ROOTS = tuple(math.sqrt(p) / 7 for p in (3, 5, 11, 13))


def _moves(numbers, found):
    """How far `found`'s runs move the numbers, of themselves."""
    given = [Fraction(r.factor) * z for r in found for z in r.integers]
    assert len(given) == len(numbers)
    return max(abs(g - Fraction(n)) / abs(Fraction(n))
               for g, n in zip(given, numbers))


def test_a_common_factor_is_found():
    got = common_factor(_row(ROOTS[0], INTEGERS))
    assert got.integers == INTEGERS
    assert got.factor == pytest.approx(ROOTS[0], rel=1e-15)
    # Without a common divisor, whatever the factor is written with.
    assert common_factor(_row(ROOTS[0], (6, 4, -10))).integers == (3, 2, -5)
    # Quotients of integers are integers times a smaller factor.
    assert common_factor((1 / 3, 1 / 5, 2 / 7)).integers == (35, 21, 30)


def test_every_number_is_given_back():
    """To `SLACK` of itself: a number a little further off has no factor
    with the others."""
    numbers = list(_row(ROOTS[1], INTEGERS))
    assert _moves(numbers, [common_factor(tuple(numbers))]) <= SLACK
    numbers[4] *= 1 + 4 * SLACK        # the smallest: what is off is off of it
    assert common_factor(tuple(numbers)) is None


def test_numbers_far_apart_have_none():
    """What rounding leaves of a zero is no multiple of anything, and the
    quotient of a number and the smallest double is no double."""
    assert common_factor((1.0, 3e-16)) is None
    assert common_factor((1.0, 0.5 / LARGEST)) is None
    assert common_factor((1.0, 5e-324)) is None


def test_two_factors_are_two_runs():
    numbers = (_row(ROOTS[0], INTEGERS) + _row(ROOTS[1], (2, 9))
               + _row(ROOTS[2], (4, 1, 5)))
    found = runs(numbers, held)
    assert [r.integers for r in found] == [INTEGERS, (2, 9), (4, 1, 5)]
    assert _moves(numbers, found) <= SLACK
    # Of a run the longest: one number more has no factor with it.
    for a, b in zip(found, found[1:]):
        assert common_factor(_row(a.factor, a.integers)
                             + _row(b.factor, b.integers[:1])) is None


def test_an_integer_the_instruction_does_not_hold_ends_a_run():
    big = 2 ** 21 + 1                   # 22 significant bits
    assert not held(float(big))
    found = runs(_row(ROOTS[0], (3, big, 5)), held)
    assert len(found) > 1
    assert all(held(float(z)) for r in found for z in r.integers)
    # An even one of 22 is one of 21.
    assert len(runs(_row(ROOTS[0], (3, 2 * (2 ** 21 - 1), 5)), held)) == 1


def test_a_target_that_holds_no_number_has_no_runs():
    assert runs(_row(ROOTS[0], INTEGERS), lambda value: False) is None


# -- sums built by hand ---------------------------------------------------------- #

class Body:
    """A body of sums over `x(i)`, each read from the element's memory, with
    what the body stores."""

    def __init__(self, dtype=F64, holds=SM100.holds_number):
        self.type = ScalarType(dtype)
        self.holds = holds
        b = self.b = IRBuilder(fptype=dtype, arena='shrMem')
        self.memory = b.decl_expr(
            f'{dtype.ctype()} *const __restrict__ glb_m0', '&m0[0]',
            BufferType(dtype, (8192,), MemSpace.GLOBAL), 'm0',
            kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb_m0',
            extern='glb_m0')
        self.lane = b.op('rem', INDEX, b.thread_id('x'), 32, hint='lead')
        self.reads = self.stores = 0

    def x(self):
        """Another element of the memory."""
        self.reads += 1
        return self.b.load(self.memory, self.b.op(
            'add', INDEX, self.lane, 64 * self.reads), type_=self.type,
            hint='x')

    def sum(self, numbers, onto=None, attrs=(), swapped=False):
        """`sum_i numbers[i] x(i) + onto`, a link a statement."""
        b, total = self.b, onto
        for number in numbers:
            pair = (b.const(number, self.type), self.x())
            pair = pair[::-1] if swapped else pair
            total = (b.op('mul', self.type, *pair, hint='y') if total is None
                     else b.op('fma', self.type, *pair, total, hint='y',
                               attrs=attrs))
        return total

    def store(self, value):
        self.stores += 1
        self.b.store(self.memory, value, self.b.op(
            'add', INDEX, self.lane, 4096 + 64 * self.stores))

    def run(self):
        """`(the body, the body behind the pass)`, both sound."""
        self.report = []
        body = self.b.finish()
        assert verify(body, strict=False) == []
        out = scale_sums(body, self.b.scratch, holds=self.holds,
                         report=self.report)
        assert verify(out, strict=False) == []
        return body, out


def _linear(body):
    """What each store of `body` stores, as a linear form of what the body
    loads, exactly: `[{statement's place among the loads: Fraction}]`."""
    forms, stored = {}, []
    loads = 0

    def form(x):
        if isinstance(x, Value):
            return forms[x.id]
        return {None: Fraction(x)}

    def times(a, c):
        a, c = (a, c) if set(c) == {None} else (c, a)
        assert set(c) == {None}, 'a product of two values read'
        return {k: v * c[None] for k, v in a.items()}

    def plus(a, c):
        return {k: a.get(k, 0) + c.get(k, 0) for k in {**a, **c}}

    for s in walk_stmts(body):
        if s.op == Op.CONST:
            forms[s.target[0].id] = {None: Fraction(s.attr('value'))}
        elif s.op == Op.LOAD:
            forms[s.target[0].id] = {loads: Fraction(1)}
            loads += 1
        elif s.op == Op.STORE:
            stored.append(form(s.args[1]))
        elif s.op == 'mul' and s.target[0].type != INDEX:
            forms[s.target[0].id] = times(*(form(a) for a in s.args))
        elif s.op == 'fma':
            forms[s.target[0].id] = plus(
                times(form(s.args[0]), form(s.args[1])), form(s.args[2]))
        elif s.op == 'add' and s.target[0].type != INDEX:
            forms[s.target[0].id] = plus(*(form(a) for a in s.args))
    return stored


def _same(before, after, more=0):
    """The stores of both bodies store the same linear forms, but for
    `SLACK` of every coefficient and `more` roundings of a double."""
    a, b = _linear(before), _linear(after)
    assert len(a) == len(b)
    for f, g in zip(a, b):
        assert set(f) == set(g)
        for k in f:
            assert abs(f[k] - g[k]) <= (Fraction(SLACK) + more * Fraction(
                2) ** -53) * abs(f[k])


def _arithmetic(body):
    return [s.op for s in walk_stmts(body)
            if s.op in ('mul', 'fma', 'add') and s.target[0].type != INDEX]


def _long(body):
    """How many uses of the body's numbers the instruction does not hold."""
    numbers = {s.target[0].id: s.attr('value') for s in walk_stmts(body)
               if s.op == Op.CONST}
    return sum(not held(numbers[v.id]) for s in walk_stmts(body)
               if s.op in ('mul', 'fma') for v in s.operands()
               if v.id in numbers and v.type != INDEX)


@pytest.mark.parametrize('swapped', [False, True])
def test_the_sum_is_formed_with_integers_and_the_factor_applied_once(swapped):
    """Onto a value the body read: one statement more, which adds it."""
    body = Body()
    body.store(body.sum(_row(ROOTS[0], INTEGERS), onto=body.x(),
                        swapped=swapped))
    before, after = body.run()
    assert _arithmetic(before) == ['fma'] * N
    assert _arithmetic(after) == ['mul'] + ['fma'] * N
    assert (_long(before), _long(after)) == (N, 1)
    _same(before, after)
    assert body.report == [f'numbers: 1 sums scaled, {N - 1} numbers the '
                           f'instruction does not hold gone for 1 '
                           f'statements, 1 left']


@pytest.mark.parametrize('first', [False, True])
def test_the_addition_of_a_sum_from_nothing_takes_the_factor(first):
    body = Body()
    total, other = body.sum(_row(ROOTS[0], INTEGERS)), body.x()
    pair = (total, other) if first else (other, total)
    body.store(body.b.op('add', REAL, *pair, hint='q'))
    before, after = body.run()
    assert _arithmetic(before) == ['mul'] + ['fma'] * (N - 1) + ['add']
    assert _arithmetic(after) == ['mul'] + ['fma'] * N
    assert _long(after) == 1
    _same(before, after)


def test_the_addition_of_two_sums_takes_the_factor_of_one():
    body = Body()
    a = body.sum(_row(ROOTS[0], INTEGERS))
    c = body.sum(_row(ROOTS[1], INTEGERS))
    body.store(body.b.op('add', REAL, a, c, hint='q'))
    before, after = body.run()
    assert _arithmetic(after) == (['mul'] + ['fma'] * (N - 1)) * 2 + ['mul',
                                                                      'fma']
    _same(before, after)


@pytest.mark.parametrize('read', ['twice', 'store', 'product', 'beyond'])
def test_a_sum_read_otherwise_is_the_value_it_was(read):
    """Read by two additions, by a store, by a product, by an addition of
    another list: a statement of its own applies the factor, into the value
    that is read."""
    body = Body()
    b = body.b
    total = body.sum(_row(ROOTS[0], INTEGERS))
    if read == 'twice':
        for _ in range(2):
            body.store(b.op('add', REAL, total, body.x(), hint='q'))
    elif read == 'store':
        body.store(total)
    elif read == 'product':
        body.store(b.op('mul', REAL, total, b.const(0.3, REAL), hint='q'))
    else:
        with b.if_(b.op('lt', BOOL, body.lane, 8)):
            body.store(b.op('add', REAL, total, body.x(), hint='q'))
    before, after = body.run()
    assert _arithmetic(after)[:N + 1] == ['mul'] + ['fma'] * (N - 1) + ['mul']
    assert _arithmetic(after)[N + 1:] == _arithmetic(before)[N:]
    _same(before, after)


@pytest.mark.parametrize('n', [2, 3])
def test_a_sum_of_two_factors_is_two_runs(n):
    """And of three, three: the quotient of the factors between two runs,
    and the last one at the end."""
    body = Body()
    rows = [_row(root, INTEGERS[:N - i]) for i, root in enumerate(ROOTS[:n])]
    body.store(body.sum(sum(rows, ()), onto=body.x()))
    before, after = body.run()
    expected = ['mul'] + ['fma'] * (N - 1)
    for row in rows[1:]:
        expected += ['mul'] + ['fma'] * len(row)
    assert _arithmetic(after) == expected + ['fma']
    assert _long(after) == n
    _same(before, after, more=n)


@pytest.mark.parametrize('added,cut,least', [
    (True, False, 2), (False, False, 10), (True, True, 11),
    (False, True, 19)])
def test_every_statement_more_spares_more_than_eight_numbers(added, cut,
                                                             least):
    """The fewest numbers without a place in the instruction a sum is scaled
    at: two where its addition takes the factor, no statement more; with one
    more -- the factor's own, or the one between two runs -- nine of them
    gone, with both seventeen.  A factor is such a number too."""
    for count in (least - 1, least):
        body = Body()
        rows = ([_row(ROOTS[0], range(3, 3 + 2 * count, 2))] if not cut else
                [_row(ROOTS[0], range(3, 2 * count - 3, 2)),
                 _row(ROOTS[1], (3, 5, 7))])
        numbers = sum(rows, ())
        assert len(numbers) == count
        if added:
            body.store(body.b.op('add', REAL, body.sum(numbers), body.x()))
        else:
            body.store(body.sum(numbers, onto=body.x()))
        before, after = body.run()
        assert (after is not before) is (count == least), count
        assert bool(body.report) is (count == least)
        _same(before, after, more=1)
    assert (_long(before), _long(after)) == (least, 1 + cut)
    assert (len(_arithmetic(after)) - len(_arithmetic(before))
            == cut + (not added))


def test_numbers_the_instruction_holds_count_for_nothing():
    """What a sum spares are the numbers it moves today: eight of them stay,
    whatever powers of two stand beside them."""
    body = Body()
    numbers = _row(ROOTS[0], range(3, 19, 2)) + (0.5, 4.0) * 6
    body.store(body.sum(numbers, onto=body.x()))
    before, after = body.run()
    assert after is before and body.report == []


def test_numbers_without_a_factor_stay():
    """An operator between nodes, whose numbers have none in common."""
    rng = random.Random(5)
    body = Body()
    body.store(body.sum([rng.uniform(-1, 1) for _ in range(20)],
                        onto=body.x()))
    before, after = body.run()
    assert after is before


@pytest.mark.parametrize('dtype,holds', [
    (F32, SM100.holds_number),
    (F64, Target('pvc', 'oneapi').holds_number)])
def test_where_every_number_is_held_or_none_nothing_changes(dtype, holds):
    body = Body(dtype, holds)
    body.store(body.sum(_row(ROOTS[0], INTEGERS), onto=body.x()))
    before, after = body.run()
    assert after is before


def test_what_the_instruction_holds_already_stays():
    body = Body()
    body.store(body.sum([float(z) for z in INTEGERS], onto=body.x()))
    before, after = body.run()
    assert after is before


def test_a_link_read_elsewhere_ends_the_sum():
    """Both parts are sums of their own, and what is read between them is
    the value it was."""
    body = Body()
    part = body.sum(_row(ROOTS[0], INTEGERS), onto=body.x())
    body.store(part)
    body.store(body.sum(_row(ROOTS[1], INTEGERS), onto=part))
    before, after = body.run()
    assert _arithmetic(after) == (['mul'] + ['fma'] * N) * 2
    _same(before, after)


def test_a_link_named_by_text_ends_the_sum():
    body = Body()
    b = body.b
    part = body.sum(_row(ROOTS[0], INTEGERS))
    named = b.op('fma', REAL, b.const(9 * ROOTS[0], REAL), body.x(), part,
                 hint='named', escapes=True)
    body.store(body.sum(_row(ROOTS[0], INTEGERS), onto=named))
    before, after = body.run()
    _same(before, after)
    # The text's name is that of the value it was.
    where = [s for s in walk_stmts(after)
             if s.op in ('mul', 'fma') and s.attr('escapes')]
    assert [s.target[0] for s in where] == [named]
    assert len(_arithmetic(after)) == 2 * N + 3


def test_a_value_written_in_place_is_read_where_it_was():
    """The value a sum is added to is read at the sum's end: not where the
    body writes it in between."""
    body = Body()
    b = body.b
    acc = b.declare(REAL, hint='acc', init=' = 0.0')
    b.assign(acc, body.x())
    total = body.sum(_row(ROOTS[0], INTEGERS[:1]), onto=acc)
    b.assign(acc, body.x())
    body.store(body.sum(_row(ROOTS[0], INTEGERS[1:]), onto=total))
    body.store(acc)
    before, after = body.run()
    head = next(s for s in walk_stmts(after) if s.op == 'fma')
    assert head.args[2] is acc
    # What follows the read of it is a sum of its own.
    assert _arithmetic(after) == ['fma', 'mul'] + ['fma'] * (N - 1)


def test_a_predicated_link_ends_the_sum():
    from dataclasses import replace
    body = Body()
    b = body.b
    guard = b.op('lt', BOOL, body.lane, 8)
    body.store(body.sum(_row(ROOTS[0], INTEGERS + INTEGERS), onto=body.x()))
    stmts = list(b.finish())
    links = [i for i, s in enumerate(stmts) if s.op == 'fma']
    at = links[N]
    stmts[at] = replace(stmts[at], predicate=guard)
    out = scale_sums(tuple(stmts), b.scratch, holds=SM100.holds_number)
    kept = [s for s in walk_stmts(out) if s.predicate is not None]
    assert kept == [stmts[at]]
    assert _arithmetic(out) == (['mul'] + ['fma'] * N + ['fma']
                                + ['mul'] + ['fma'] * (N - 1))


def test_a_vector_of_numbers_stays():
    body = Body()
    b = body.b
    pair = ScalarType(F64, 2)
    total = None
    for number in _row(ROOTS[0], INTEGERS):
        x = b.pack(pair, body.x(), body.x(), hint='x')
        n = b.const(number, pair)
        total = (b.op('mul', pair, n, x) if total is None
                 else b.op('fma', pair, n, x, total))
    body.store(b.extract(total, 0))
    before, after = body.run()
    assert after is before


def test_the_sums_of_a_loop_are_scaled_in_it():
    """What the trips hand each other is the sum with its factor."""
    body = Body()
    b = body.b
    with b.for_(0, 4, 1, inits=(0.0,), types=(REAL,), hint='l') as loop:
        loop.yield_(body.sum(_row(ROOTS[0], INTEGERS),
                             onto=loop.iter_args[0]))
    body.store(loop.result)
    before, after = body.run()
    inside, = (s for s in after if s.op == Op.FOR)
    ops = [s.op for s in inside.regions[0].body if s.op in ('mul', 'fma')]
    assert ops == ['mul'] + ['fma'] * N
    last = [s for s in inside.regions[0].body if s.op == 'fma'][-1]
    assert last.args[2] is inside.iter_args[0]
    assert inside.regions[0].yielded == (last.target[0],)


def test_the_statements_keep_what_they_say():
    """That an FMA is the one operation it is, and that a link is a statement
    of its own: the added one too, and a product is no fused operation."""
    body = Body()
    attrs = (('fused', True), ('no_inline', True))
    total = body.sum(_row(ROOTS[0], INTEGERS), onto=body.x(), attrs=attrs)
    body.store(total)
    sum_ = body.sum(_row(ROOTS[1], INTEGERS), attrs=attrs)
    body.store(body.b.op('add', REAL, sum_, body.x(), hint='q'))
    _, after = body.run()
    for s in walk_stmts(after):
        if s.op == 'fma':
            assert s.attr('fused')
        elif s.op == 'mul' and s.target[0].type != INDEX:
            assert not s.attr('fused')
    first = [s for s in walk_stmts(after) if s.op in ('mul', 'fma')
             and s.target[0].type != INDEX][:N + 1]
    assert all(s.attr('no_inline') for s in first)


def test_the_numbers_of_before_are_gone():
    body = Body()
    shared = ROOTS[0] * INTEGERS[0]
    body.store(body.sum(_row(ROOTS[0], INTEGERS), onto=body.x()))
    body.store(body.b.op('mul', REAL, body.b.const(shared, REAL), body.x()))
    _, after = body.run()
    numbers = [s.attr('value') for s in walk_stmts(after)
               if s.op == Op.CONST and s.target[0].type != INDEX]
    # The integers, the factor, and the one another product still reads.
    assert sorted(numbers) == sorted(
        [float(z) for z in INTEGERS]
        + [common_factor(_row(ROOTS[0], INTEGERS)).factor, shared])


def test_a_value_keeps_its_lanes():
    """The sum ahead of its factor is as the sum is over the lanes."""
    body = Body()
    body.store(body.sum(_row(ROOTS[0], INTEGERS), onto=body.x()))
    _, after = body.run()
    links = [s.target[0] for s in walk_stmts(after)
             if s.op in ('mul', 'fma') and s.target[0].type != INDEX]
    assert {v.uniformity for v in links} == {Uniformity.LANE}
    assert len({v.id for v in links}) == len(links)


# -- SeisSol's kernels -------------------------------------------------------------- #

#: A number of a kernel's code.
NUMBER = re.compile(r'(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)'
                    r'(?![\w.])')
#: The multi-element form alone: the per-element function `form_dispatch` sets
#: beside it has tables of its own.
AUTO = {'multi_element': 'auto', 'form_dispatch': 'off'}
LITERAL = {'multi_element_values': 'literal'}

#: Kernels of the modal basis at o4: the nodal formulation's corrector and
#: predictor, and the volume of SeisSol's master, its stars stored sparse.
KERNELS = {
    'corrector': lambda p: corrector._read(
        corrector._description('elastic', 4, p)),
    'predictor': lambda p: nodal._descrs('acoustic', 4, p),
    'volume': lambda p: tfc._kernel('gpu_volume/sparse', 4, p),
}


def _built(kernel, precision='d', arch='sm_90', backend='cuda', **options):
    return me._generate(KERNELS[kernel](precision), me._context(
        arch, precision, backend, **options))


def _code(gen):
    """The kernel's code: without the comments, which name the options, and
    its name, a digest of its source."""
    return re.sub(r'kernel_\w+|//[^\n]*|/\*.*?\*/', '', gen.get_kernel(),
                  flags=re.S)


def _unheld(gen):
    """How many of the numbers in the code a DFMA does not hold."""
    return sum(not held(float(n)) for n in NUMBER.findall(_code(gen)))


@pytest.mark.parametrize('kernel', KERNELS)
def test_a_kernel_s_numbers_are_ones_a_dfma_holds(kernel):
    """In F64 on NVIDIA without being asked, in the form whose operators are
    numbers of the code, as `auto` takes it: of those a DFMA does not hold, a
    factor a sum is left, and the sums a statement more does not pay in:
    every third of them at the most."""
    off, on = (_built(kernel, **AUTO, **options)
               for options in ({'short_literals': False}, {}))
    assert off.built._element_group is not None
    assert _unheld(off) > 100
    assert _unheld(on) <= _unheld(off) / 3


@pytest.mark.parametrize('kernel', KERNELS)
@pytest.mark.usefixtures('per_element')
def test_a_kernel_of_tables_is_what_it_was(kernel):
    """The per-element kernel, whose operators are tables."""
    codes = {_code(_built(kernel, short_literals=on)) for on in (False, True)}
    assert len(codes) == 1


@pytest.mark.parametrize('kernel', KERNELS)
def test_the_scaled_kernel_on_the_oracle(kernel):
    """Against NumPy, within rounding, as the kernel of the operators' own
    numbers is: both from one memory, a group and seven elements more."""
    import numpy as np
    descrs = KERNELS[kernel]('d')
    masks = npo._written(descrs)
    reference = me._reference_all(descrs)
    for options in ({}, {'short_literals': False}):
        gen = _built(kernel, **corrector.SLOTS, **options)
        count = gen.built._element_group.elements + 7
        tensors, inputs, scalars, after = me._on_the_oracle(gen, count)
        want = reference(inputs, scalars)
        assert want
        for alias in want:
            got = after(tensors[alias])
            for e in range(count):
                ref = want[alias][e][masks[alias]]
                error = np.abs(got[e][masks[alias]] - ref).max()
                assert error <= 1e-12 * (np.abs(ref).max() or 1.0), (
                    alias, e, options)


@pytest.mark.parametrize('kernel', KERNELS)
def test_a_kernel_in_f32_is_what_it_was(kernel):
    """An FFMA holds every number: to the letter."""
    codes = {_code(_built(kernel, 's', short_literals=on, **corrector.SLOTS))
             for on in (False, True)}
    assert len(codes) == 1


def test_amd_scales_its_sums_where_asked():
    """Its numbers are read from memory; as literals, the ones `v_fmac_f64`
    holds -- and by default the kernel is what it was."""
    def built(**options):
        return _built('corrector', arch='gfx942', backend='hip',
                      **corrector.SLOTS, **LITERAL, **options)
    off, on = built(short_literals=False), built(short_literals=True)
    assert _code(built()) == _code(off)
    assert _unheld(on) <= _unheld(off) / 3


def test_intel_s_kernel_is_what_it_was():
    """Where no number is held, asked for or not."""
    codes = {_code(_built('corrector', arch='pvc', backend='oneapi',
                          short_literals=on, **corrector.SLOTS, **LITERAL))
             for on in (False, True)}
    assert len(codes) == 1

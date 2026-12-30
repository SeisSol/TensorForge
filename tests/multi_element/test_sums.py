# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""One order for the terms of a sum, whichever a kernel states
(`plan.element_group.sums`): a field that the next orders are made of, of what
the element had and what its faces give it.  The forms over several elements
take it begun by what it starts from; what is stated another way is brought to
that where nothing in between reads or writes what is moved past it.
"""

import re

import numpy as np
import pytest

import test_slot_carry as carry
from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.plan import element_group as eg
from tensorforge.plan.element_group import sums
from tensorforge.plan.element_group.model import Kind, Product

ROWS, COLUMNS = 20, 9


# -- the order of the terms ------------------------------------------------- #

class _List:
    """Products stated as `F = Q; F[0:14] += K X; V = F N`: the element's
    tensors `Q X Y Z` and its matrix `N`, the operators `K R`, the
    intermediates `F T U V W`, the orders that nothing stores `O P`, and the
    number `c`."""

    def __init__(self):
        self.tensors = {}

    def view(self, name, rows=(0, ROWS)):
        if name not in self.tensors:
            shape = [] if name == 'c' else [ROWS, COLUMNS]
            tensor = self.tensors[name] = Tensor(
                shape, Addressing.NONE if name in 'KRc'
                else Addressing.STRIDED,
                BoundingBox([0] * len(shape), shape), alias=name,
                is_tmp=name in 'FTUVW', datatype=Datatype.F32)
            tensor.unstored = name in 'OP'
        if name == 'c':
            return SubTensor(self.tensors[name])
        return SubTensor(self.tensors[name], BoundingBox(
            [rows[0], 0], [rows[1], COLUMNS]))

    def products(self, stated):
        out = []
        for text in stated.split('; '):
            dest, first, last, add, terms = re.fullmatch(
                r'(\w)(?:\[(\d+):(\d+)\])? (\+?)= (.*)', text).groups()
            rows = (0, ROWS) if first is None else (int(first), int(last))
            *factor, source = terms.split()
            if not factor or factor == ['c']:
                kind, operands = Kind.SCALE, [self.view(source, rows)] + [
                    self.view(name) for name in factor]
            else:
                kind = (Kind.OPERATOR if factor[0] in 'KR'
                        else Kind.MIXING)
                operands = [self.view(factor[0]), self.view(source)]
            out.append(Product(text, kind, operands[0], (
                *operands, None)[1], self.view(dest, rows), bool(add)))
        return out

    @staticmethod
    def said(products):
        out = []
        for p in products:
            rows = int(p.dest.bbox.lower()[0]), int(p.dest.bbox.upper()[0])
            names = [sub.tensor.alias for sub in p.operands]
            out.append(
                p.dest.tensor.alias
                + ('' if rows == (0, ROWS) else f'[{rows[0]}:{rows[1]}]')
                + (' += ' if p.add else ' = ') + ' '.join(
                    names[::-1] if p.kind is Kind.SCALE else names))
        return '; '.join(out)


def _taken(order, stated):
    ops = _List()
    return ops.said(order(ops.products(stated)))


@pytest.mark.parametrize('stated,taken', [
    ('Q += U; F = Q; V = F N; Q = K V', 'F = Q; F += U; V = F N; Q = K V'),
    ('Q += U; Q[0:5] += K X; F = Q; Q = K V',
     'F = Q; F += U; F[0:5] += K X; Q = K V'),
    # What is between them stays there.
    ('Q += U; W = K X; Q += R W; F = Q; Q = K V',
     'F = Q; F += U; W = K X; F += R W; Q = K V'),
    # Rows that the intermediate does not take from it.
    ('Q[0:9] += U; F[0:9] = Q; Q = K V', 'F[0:9] = Q; F[0:9] += U; Q = K V'),
    ('V = Q N; Q += U; F = Q; Q = K V', 'V = Q N; F = Q; F += U; Q = K V')])
def test_a_sum_in_a_tensor_that_is_assigned_further_on(stated, taken):
    assert _taken(sums.formed_in_the_result, stated) == taken


@pytest.mark.parametrize('stated', [
    'Q += U; F = Q; V = F N',
    'Q += U; F = Q; V = Q N; Q = K V',
    'Q += U; F = Q; Q += K V',
    'Q += U; F = Q; Q = Q N',
    'Q += U; F = Q; Q[0:9] = K V',
    'Q += U; V = Q N; F = Q; Q = K V',
    'F = X; Q += U; V = F N; F = Q; Q = K V',
    'F = X; Q += U; F += Y; F = Q; Q = K V',
    'Q = U; F = Q; Q = K V',
    'Q += U; F[0:9] = Q; Q = K V',
    'Q += U; F += Q; Q = K V',
    'Q += U; F = c Q; Q = K V',
    'Q += U; X = Q; Q = K V',
    'F = Q; V = F N; Q = K V'], ids=[
        'the-kernel-s-result', 'read-again', 'added-to-further-on',
        'of-itself', 'assigned-in-part', 'read-ahead-of-the-copy',
        'the-intermediate-read-between', 'the-intermediate-written-between',
        'no-value-from-before', 'rows-the-copy-leaves', 'an-add',
        'with-a-factor', 'copied-into-memory', 'no-sum'])
def test_a_sum_that_stays_in_its_tensor(stated):
    assert _taken(sums.formed_in_the_result, stated) == stated


@pytest.mark.parametrize('stated,taken', [
    ('O = Q; V = O N; O += K V; Q = O', 'O = Q; V = O N; Q = O; Q += K V'),
    ('O = Q; V = O N; O += U; O[0:5] += K V; Z += O',
     'O = Q; V = O N; Z += O; Z += U; Z[0:5] += K V'),
    ('O = Q; V = O N; O += K V; W = K V; X = W; Q = O',
     'O = Q; V = O N; Q = O; Q += K V; W = K V; X = W')])
def test_a_term_that_an_order_takes_once_it_was_read(stated, taken):
    assert _taken(sums.ended_in_memory, stated) == taken


@pytest.mark.parametrize('stated', [
    'O = Q; V = O N; O += K V; Q = O; W = O N',
    'O = Q; V = O N; O += K V; W = O N; Q = O',
    'O = Q; V = O N; O += K V; Q = c O',
    'O = Q; V = O N; O += K V; X = K Q; Q = O',
    'O = Q; V = O N; O += K V; Q = X; Q += O',
    'O = Q; V = O N; O += K V; Q[0:9] = O',
    'O = Q; V = O N; O += K V; W = O',
    'O = Q; O += K V; Q = O; V = O N',
    'F = Q; V = F N; F += K V; Q = F'], ids=[
        'read-behind-it', 'read-between', 'with-a-factor',
        'the-tensor-read-between', 'the-tensor-written-between',
        'rows-the-copy-leaves', 'into-an-intermediate',
        'complete-when-it-is-read', 'an-intermediate'])
def test_a_term_that_stays_with_the_order(stated):
    assert _taken(sums.ended_in_memory, stated) == stated


@pytest.mark.parametrize('stated,taken', [
    # Stated behind the products.
    ('U = K X; U += R Y; O = Q; O += U', 'O = Q; U = K X; U += R Y; O += U'),
    ('T = X N; U = K T; O = c Q; O += Z; U += R Y; O += U',
     'T = X N; O = c Q; O += Z; U = K T; U += R Y; O += U'),
    # And read before it is whole.
    ('U = K X; O = Q; V = O N; O += O N; O += U',
     'O = Q; V = O N; O += O N; U = K X; O += U'),
    # Behind the copy, which the first product does not cover.
    ('U[0:14] = K X; U += R Y; O = U; O += Q',
     'O = Q; U[0:14] = K X; U += R Y; O += U'),
    ('U[0:14] = K X; U += R Y; O = U; V = Z N; O += c Q; W = O N',
     'O = c Q; U[0:14] = K X; U += R Y; O += U; V = Z N; W = O N'),
    # One sum after the other.
    ('U[0:9] = K X; U += R Y; O = U; O += Q; V = O N; U = K V; Q = O; Q += U',
     'O = Q; U[0:9] = K X; U += R Y; O += U; V = O N; Q = O; U = K V; '
     'Q += U')])
def test_what_a_sum_starts_from_comes_first(stated, taken):
    assert _taken(sums.begun_by_what_was, stated) == taken


@pytest.mark.parametrize('stated', [
    'O = Q; U = K X; U += R Y; O += U',
    'U = K X; U += R Y; O = U; O += Q',
    'U = K X; Q += R Y; O = Q; O += U',
    'U = K X; W = R Y; O = W; O += U',
    'O = Q; U = K V; V = O N; O += U',
    'O = Q; U = K X; V = R Y; W = K V; V = O N; O += U',
    'O = Q; U = K X; V = R Y; V += O N; O += U',
    'U = K X; F = Q; F += U',
    'U[0:14] = O N; O = U; O += Q',
    'U[0:14] = K X; O = U; V = O N; O += Q',
    'U[0:14] = K X; O = U; O += R Q',
    'U[0:14] = K X; O = U; O[0:14] += Q',
    'U[0:14] = K X; O = U; O += F',
    'U[0:14] = K X; O = U; Q += R Y; O += Q',
    'U[0:14] = K X; O = U; V = O N'], ids=[
        'first-already', 'the-first-product-has-all', 'written-between',
        'of-what-is-computed-between', 'what-was-there-read-between',
        'what-was-there-written-between', 'begun-between',
        'into-an-intermediate',
        'a-product-of-the-sum-before', 'read-ahead-of-what-was',
        'what-was-in-a-product', 'what-was-in-some-rows',
        'what-was-an-intermediate', 'what-was-written-between',
        'nothing-else'])
def test_a_sum_that_stays_as_it_is(stated):
    assert _taken(sums.begun_by_what_was, stated) == stated


# -- the kernels ------------------------------------------------------------ #

def _faces(ops):
    """`U = D (A M) + E (B M)`, the first of them 14 rows of the 20."""
    ops.product('S', 'A', 'M')
    ops.windowed('U', 'D', 'S', rows=(0, 14))
    ops.product('T', 'B', 'M')
    ops.product('U', 'E', 'T', add=True)


def _behind(ops, last=True):
    """The order that the kernel stores of the field, `X = K (F N)`, the
    integral `I = F + R X`, and `Q = Y X + F`."""
    ops.product('V', 'F', 'N')
    ops.product('X', 'K', 'V')
    ops.scaled('I', 'F')
    ops.product('I', 'R', 'X', add=True)
    if last:
        ops.product('Q', 'Y', 'X')
        ops.scaled('Q', 'F', add=True)


def _first(ops, last=True):
    ops.scaled('F', 'Q')
    _faces(ops)
    ops.scaled('F', 'U', add=True)
    _behind(ops, last)


def _between(ops):
    _faces(ops)
    ops.scaled('F', 'Q')
    ops.scaled('F', 'U', add=True)
    _behind(ops)


def _last(ops):
    _faces(ops)
    ops.scaled('F', 'U')
    ops.scaled('F', 'Q', add=True)
    _behind(ops)


def _in_memory(ops, last=True):
    _faces(ops)
    ops.scaled('Q', 'U', add=True)
    ops.scaled('F', 'Q')
    _behind(ops, last)


def _one_more(ops, begun=_first):
    begun(ops, last=False)
    ops.product('F', 'Y', 'X', add=True)
    ops.scaled('Q', 'F')


ORDERS = {'first': _first, 'between': _between, 'last': _last,
          'in-memory': _in_memory, 'one-more': _one_more,
          'in-memory-and-one-more': lambda ops: _one_more(ops, _in_memory)}


def _step(order, precision='s'):
    """The field of an element, `F = Q + U`, and what is made of it, stated
    in one of `ORDERS`."""
    shapes = {**{x: (ROWS, COLUMNS) for x in 'QFIUVWH'},
              **{x: (10, COLUMNS) for x in 'ABGSTXZ'},
              **{x: (COLUMNS, COLUMNS) for x in 'MN'}, 'K': (10, ROWS),
              **{x: (ROWS, 10) for x in 'DERY'}}
    ops = Operations(
        temporaries='F G H S T U V W', constants='D E K R Y', shapes=shapes,
        datatype={'s': Datatype.F32, 'd': Datatype.F64}[precision],
        numbers={x: (np.arange(1.0, 1 + np.prod(shapes[x])).reshape(shapes[x])
                     * (2 + n)) % 7 - 3 for n, x in enumerate('DEKRY')})
    ORDERS[order](ops)
    return ops


def _of(section):
    """The products of a section: result, window, operands."""
    return [(p.dest.tensor.alias, p.rows, p.cols, p.add,
             tuple(sub.tensor.alias for sub in p.operands))
            for p in section.products]


@pytest.mark.parametrize('order', list(ORDERS))
def test_every_order_is_one_section(order):
    section, why = eg.classify(_step(order).descriptions)
    assert why == ''
    first, _ = eg.classify(_step('first').descriptions)
    assert sorted(_of(section)) == sorted(_of(first))
    assert [p for p in _of(section) if p[0] == 'F'] == [
        ('F', (0, 20), (0, 9), False, ('Q',)),
        ('F', (0, 14), (0, 9), True, ('D', 'S')),
        ('F', (0, 20), (0, 9), True, ('E', 'T'))]
    assert len(section.phases()) == len(first.phases())


@pytest.mark.oracle
@pytest.mark.parametrize('precision', 'sd')
@pytest.mark.parametrize('order', list(ORDERS))
def test_every_order_is_numpys(order, precision):
    ops = _step(order, precision)
    gen = ops.build('sm_90', **carry.SLOTS)
    assert eg.plan_form(gen._element_group) == 'slots'
    assert ops.wrong_in(gen, batch=5, masked=(1,)) == {}


def test_what_a_message_calls_an_operation():
    """Its number in the kernel, whatever was moved and left out."""
    ops = _step('last')
    ops.product('G', 'K', 'Q')                      # nothing reads it
    ops.descriptions.insert(0, ops.descriptions.pop())
    ops.product('W', 'D', 'A')
    ops.product('H', 'W', 'N')
    ops.product('Z', 'K', 'H')
    ops.scaled('I', 'W', add=True)
    _, why = eg.classify(ops.descriptions)
    last = len(ops.descriptions) - 1
    assert why.startswith(f'operation {last} copies the intermediate W into I')
    assert why.endswith(f'operation {last - 2} reads it too')

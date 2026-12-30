# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Conditions that are bits of a number.

A cell that hands several results over each of its faces has a condition for
each of them: twenty-nine in a predictor with all its outputs.  As numbers of
their own they are as many reads and as many registers, held to where they are
asked for.  As bits of one number (`GuardLiteral.bit`, from version 11 of
yateto's description on) they are one read and one register, and what a guard
asks of the number is one comparison.

Checked: that the operations run where the bits say so, against NumPy, on
every target, whatever the number's other bits are and with its last bit among
those asked; that the number is read once, at the head of the trip; that a bit
asked for both ways holds nowhere; and what the frontend takes of it."""

from __future__ import annotations

import re

import pytest

from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.frontend.yateto import DescriptionReader, YatetoFrontend
from tensorforge.interop import supports
from tensorforge.plan.descriptions import GuardLiteral
from test_guarded_descriptions import (_ARCH, _flag, _matmul_description,
                                       _ref, _tensor)

TARGETS = [('sm_90', 'cuda'), ('sm_100a', 'cuda'), ('gfx90a', 'hip'),
           ('gfx942', 'hip'), ('pvc', 'oneapi')]

each_target = pytest.mark.parametrize(
    'arch,backend', TARGETS, ids=[arch for arch, _ in TARGETS])

#: Three conditions of one number, its last bit among them.
BITS = {'p': ('w', 0), 'q': ('w', 5), 'r': ('w', 31)}


def _listed(bits=None, **how):
    ops = Operations(flags='p q r', bits=BITS if bits is None else bits,
                     **how)
    ops.scaled('C', 'A', when='p')
    ops.product('D', 'A', 'B', when='!q r')
    ops.scaled('E', 'A', add=True, when='p q !r')
    ops.scaled('F', 'B', when='!r')
    return ops


def _read(ops, gen):
    """The reads of the number in the kernel -- in its first function, where
    it has another for larger launches."""
    name, text = ops.tensors['w'].name, gen.get_kernel()
    return re.findall(rf'(\w+) = \(?(?:glb_)?{name}\[0\]', '__global__ '.join(
        text.split('__global__ ')[:2]))


@each_target
@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=['f32', 'f64'])
def test_what_runs_is_what_the_bits_say(arch, backend, datatype):
    races = []
    ops = _listed(datatype=datatype)
    gen = ops.build(arch, backend=backend, multi_element='off')
    assert not ops.wrong_in(
        gen, races, within=1e-10 if datatype is Datatype.F64 else 2e-5)
    assert not races


@each_target
def test_the_number_is_read_once(arch, backend):
    """And not again by a guard: a value held is a register, a read behind
    one is a wait for memory."""
    ops = _listed()
    gen = ops.build(arch, backend=backend, multi_element='off')
    assert len(_read(ops, gen)) == 1


def test_what_a_guard_asks_of_a_number_is_one_comparison():
    ops = _listed()
    gen = ops.build('gfx90a', backend='hip', multi_element='off')
    (word,), text = _read(ops, gen), gen.get_kernel()
    masks = [int(mask) for mask in re.findall(rf'\({word} & (\d+)\)', text)]
    assert sorted(masks) == [1, 1 << 5, 1 | 1 << 5]
    # The last bit is the number's sign, and asked for by itself.
    assert set(re.findall(rf'{word} (<|>=) 0\b', text)) == {'<', '>='}


@each_target
def test_the_same_bit_of_two_numbers(arch, backend):
    races = []
    ops = Operations(flags='p q', bits={'p': ('w', 3), 'q': ('v', 3)})
    ops.scaled('C', 'A', when='p !q')
    ops.scaled('D', 'A', when='q')
    assert not ops.wrong(arch, races, backend=backend, multi_element='off')
    assert not races


@each_target
def test_a_bit_and_the_number_as_a_whole(arch, backend):
    """`p` a bit of the number, `q` that it is not zero."""
    races = []
    ops = Operations(flags='p q', bits={'p': ('w', 3), 'q': ('w', None)})
    ops.scaled('C', 'A', when='p')
    ops.scaled('D', 'A', when='!p q')
    ops.scaled('E', 'A', when='!q')
    assert not ops.wrong(arch, races, 4, backend=backend, multi_element='off')
    assert not races


@each_target
def test_what_one_bit_leaves_undone_is_zero_where_another_reads_it(arch,
                                                                   backend):
    """Two bits of a number are no more one condition than two numbers are."""
    races = []
    ops = Operations(flags='p q', temporaries='T',
                     bits={'p': ('w', 3), 'q': ('w', 4)})
    ops.product('T', 'A', 'B', when='p')
    ops.product('C', 'T', 'A', when='q')
    assert not ops.wrong(arch, races, backend=backend, multi_element='off')
    assert not races


@each_target
def test_a_bit_asked_for_both_ways_holds_nowhere(arch, backend):
    races = []
    ops = Operations(flags='p q', bits={'p': ('w', 3), 'q': ('w', 4)})
    ops.scaled('C', 'A', when='p !p q')
    ops.scaled('D', 'A', when='p q')
    assert not ops.wrong(arch, races, backend=backend, multi_element='off')
    assert not races


def test_two_bits_of_a_number_are_two_conditions():
    word = _flag('w')
    one, other = GuardLiteral(word, bit=1), GuardLiteral(word, bit=2)
    whole = GuardLiteral(word)
    assert len({one.key(), other.key(), whole.key()}) == 3
    assert sorted([other.key(), whole.key(), one.key()]) == [
        whole.key(), one.key(), other.key()]
    assert [one.holds(n) for n in (0, 1, 2, 3, 4)] == [
        False, False, True, True, False]
    assert not GuardLiteral(word, negated=True, bit=1).holds(2)
    assert str(other) == 'w.2@0'


# -- the frontend ----------------------------------------------------------- #

def _described(literal, version=11, datatype='i32'):
    """A product under one condition, as yateto states it."""
    description = _matmul_description()
    description['version'] = version
    if version >= 10:
        description['options'] = {}
    description['tensors'].append({**_tensor('w', []), 'datatype': datatype})
    for tensor in description['tensors']:
        tensor['binding'] = (dict(stride=None, offset=0, slots=1, slot=0)
                             if tensor['addressing'] else None)
        tensor['flags'] = {**tensor['flags'], 'optional': False}
    description['operations'][0]['condition'] = [
        {'tensor': _ref('w', '', []), 'version': 0, 'negated': False,
         **literal}]
    return description


@pytest.mark.parametrize('bit', [None, 0, 31])
def test_a_description_names_the_bit(bit):
    descrs, _ = DescriptionReader(_ARCH, {}).read(
        _described({} if bit is None else {'bit': bit}))
    literal, = descrs[0].condition
    assert literal.tensor.tensor.alias == 'w' and literal.bit == bit


def test_what_says_nothing_may_be_left_out():
    """That no tensor is optional, and that the kernel asks for no options:
    from this version on, whose frontends need not know of either."""
    description = _described({'bit': 3})
    del description['options']
    for tensor in description['tensors']:
        del tensor['flags']['optional']
    reader = DescriptionReader(_ARCH, {})
    descrs, cache = reader.read(description)
    assert descrs[0].condition[0].bit == 3 and not reader.options.asked()
    assert not any(tensor.optional for tensor in cache.values())
    with pytest.raises(NotImplementedError, match='and this one does not'):
        DescriptionReader(_ARCH, {}).read({
            **description, 'version': 10, 'options': {}})


@pytest.mark.parametrize('literal,how,why', [
    ({'bit': 3}, {'version': 10}, 'has no condition that is a bit'),
    ({'bit': 32}, {}, 'bit 32 of w'), ({'bit': -1}, {}, 'bit -1 of w'),
    ({'bit': 3}, {'datatype': 'f64'}, 'bit 3 of w'),
    ({'bit': 0}, {'datatype': 'bool'}, 'bit 0 of w')],
    ids=['version 10', 'past the last', 'below the first', 'of a float',
         'of a flag'])
def test_what_is_no_bit_of_a_number_is_refused(literal, how, why):
    with pytest.raises(NotImplementedError, match=why):
        DescriptionReader(_ARCH, {}).read(_described(literal, **how))


def test_a_frontend_can_ask_whether_it_may_state_bits():
    assert YatetoFrontend.INTERFACE_VERSION >= 11
    assert all(supports('condition_bits', backend)
               for backend in ('cuda', 'hip', 'oneapi'))

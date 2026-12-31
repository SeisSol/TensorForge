# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The accesses that cover a column which may start anywhere
(`Options.slot_cover`).

The nodal formulation stores a face's trace as 21 numbers a column at o6, one
column, one quantity and one face behind the other, and its descriptions
promise nothing of where an element starts.  So a column starts at any number
of the 16 bytes NVIDIA reads at once, and the slot form read it a number at a
time.  A column of enough rows it reads by the accesses that cover it: six
instead of 21, and one select or two a number to move what they hold by where
the column starts in the first.
"""

from __future__ import annotations

import copy
import functools
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import seissol_suite
import test_nodal_corrector as nodal
from harness import syntax
from harness.subject import Subject
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.options import parse_slot_cover
from tensorforge.plan import element_group
from tensorforge.reference import kernel_eval

#: The slot form by itself.
SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots',
         'form_dispatch': 'off', 'ceiling_dispatch': 'off'}
TYPES = {'s': Datatype.F32, 'd': Datatype.F64}

#: How many numbers 16 bytes hold.
WIDTH = {'s': 4, 'd': 2}


def _traces(description):
    """The tensors of `description` that hold a face's trace."""
    return [tensor for tensor in description['tensors']
            if tensor['name'].startswith('faceTraces')]


def _aligned(description, alignment):
    """An element of a trace starts on `alignment` bytes."""
    for tensor in _traces(description):
        tensor['alignment'] = alignment


def _padded(description, alignment):
    """10 rows padded to 12: every column as far from the next as three
    accesses are long, in F32."""
    _aligned(description, alignment)
    for tensor in _traces(description):
        storage = tensor['storage']
        storage['sizes'][0] = storage['shape'][0] = 12


def _from_the_third(description):
    """The neighbors' traces stored without their first two rows, and the
    reflection taken without as many columns."""
    for tensor in _traces(description):
        if 'Neighbor' in tensor['name']:
            tensor['storage']['start'][0] = 2
            tensor['storage']['sizes'][0] -= 2
    for operation in description['operations']:
        if any('Neighbor' in arg['name'] for arg in operation['args']):
            reflection, trace = operation['args']
            reflection['bbox'][0][1] = trace['bbox'][0][0] = 2


#: What the recorded corrector's traces are made to be.
CHANGES = {
    'padded': functools.partial(_padded, alignment=0),
    'aligned': functools.partial(_padded, alignment=16),
    'half-aligned': functools.partial(_aligned, alignment=8),
    'element-aligned': functools.partial(_aligned, alignment=16),
    'from-the-third': _from_the_third,
}


@functools.lru_cache(maxsize=None)
def _subject(system='elastic', order=6, precision='s', change=None):
    description = nodal._description(system, order, precision)
    if change is not None:
        CHANGES[change](description)
    return Subject(description, TYPES[precision])


@functools.lru_cache(maxsize=None)
def _built(system='elastic', order=6, precision='s', change=None,
           arch='sm_100a', backend='cuda', **options):
    """The corrector in the slot form -- cached: the tests only read it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _subject(system, order, precision, change).build(
            arch, backend, **{**SLOTS, **options})


def _text(gen):
    """The kernel without its name and its comments, which the options are in
    as well."""
    return re.sub(r'//.*', '', gen.get_kernel()).replace(
        gen.get_base_name(), '')


def _covers(gen):
    """The accesses that cover a column: by the operand and the number they
    are counted from, how many accesses behind that number's own each is."""
    out = {}
    for ahead, operand, first in re.findall(
            r'tensorforge::covering<\d+, (\d+)>\(&(\w+)\[([^\]]+)\]\)',
            gen.get_kernel()):
        out.setdefault(operand, {}).setdefault(first, []).append(int(ahead))
    return out


def _singles(gen, operand):
    """The reads of `operand` that take one number, or 16 aligned bytes."""
    return re.findall(rf'(?<!&){operand}\[|\*\)&{operand}\[',
                      gen.get_kernel())


# -- the option and the table --------------------------------------------------- #

@pytest.mark.parametrize('precision,arch,backend,asked,rows', [
    ('s', 'sm_100a', 'cuda', 'auto', 15), ('d', 'sm_100a', 'cuda', 'auto', 21),
    ('s', 'sm_90a', 'cuda', 'auto', 21), ('d', 'sm_90a', 'cuda', 'auto', 21),
    ('s', 'sm_120', 'cuda', 'auto', 0),
    ('d', 'gfx942', 'hip', 'auto', 0), ('s', 'sm_100a', 'cuda', 'off', 0),
    ('d', 'sm_90a', 'cuda', 7, 7)])
def test_from_how_many_rows_on_a_column_is_covered(precision, arch, backend,
                                                   asked, rows):
    assert element_group.slot_cover(Context(
        arch=arch, backend=backend, fp_type=TYPES[precision],
        options=Options(slot_cover=asked))) == rows


def test_the_option_takes_nothing_else():
    assert [parse_slot_cover(text) for text in ('AUTO', ' off ', '21', 15)
            ] == ['auto', 'off', 21, 15]
    for text in ('on', '0', '-1', '1.5'):
        with pytest.raises(ValueError, match='slot_cover'):
            parse_slot_cover(text)


# -- the accesses --------------------------------------------------------------- #

@pytest.mark.parametrize('system', ['elastic', 'acoustic'])
@pytest.mark.parametrize('order,precision,whole,last', [
    (6, 's', 6, False), (6, 'd', 11, False), (8, 's', 9, True),
    (8, 'd', 18, True)])
def test_a_trace_is_read_by_the_accesses_that_cover_it(system, order,
                                                       precision, whole, last):
    """Both traces of four faces, and nothing of them by itself.  21 numbers
    from any place on reach into six accesses of four; 36 reach into a tenth
    where they do not start with one, and only then: that one is read where
    the column's last number is."""
    gen = _built(system, order, precision)
    found = _covers(gen)
    assert len(found) == 8
    for operand, columns in found.items():
        ahead = sorted(columns.values(), key=len)
        assert ahead == ([[0]] if last else []) + [list(range(whole))]
        assert not _singles(gen, operand)
    assert gen.get_kernel().count('tensorforge::placeInAccess<') == 8


def test_the_last_access_holds_a_number_of_the_column():
    """What `covering` reads behind a column that ends ahead of an access is
    a number of the column once more, and nothing past it: 10 rows, of which
    the last is 9 behind the first."""
    text = _built(order=4, slot_cover=10).get_kernel()
    [last] = {first for columns in _covers(_built(order=4, slot_cover=10)
                                           ).values()
              for first, ahead in columns.items() if len(ahead) == 1}
    [first] = {first for columns in _covers(_built(order=4, slot_cover=10)
                                            ).values()
               for first, ahead in columns.items() if len(ahead) == 3}
    assert re.search(rf'{re.escape(last)} = {re.escape(first)} \+ 9;', text)


def test_a_shorter_column_is_read_a_number_at_a_time():
    """The traces of o4, 10 numbers a column."""
    plain = _text(_built(order=4, slot_cover='off'))
    assert 'covering' not in plain
    assert [_text(_built(order=4, slot_cover=least)) == plain
            for least in ('auto', 11, 10)] == [True, True, False]


def test_columns_that_start_on_an_access_are_read_as_such():
    """12 numbers a column in F32: where an element starts on 16 bytes, so
    does every column, and it is three accesses; where nothing is said of the
    element, four cover it."""
    assert not _covers(_built(order=4, change='aligned', slot_cover=1,
                              precision='s')).keys() & _covers(
        _built(order=4, change='padded', slot_cover=10)).keys()
    [columns] = {tuple(map(tuple, sorted(columns.values(), key=len)))
                 for columns in _covers(_built(
                     order=4, change='padded', slot_cover=10)).values()}
    assert columns == ((0,), (0, 1, 2))


def test_a_place_that_is_known_in_part_is_not_asked_for_whole():
    """An element that starts on 8 bytes or on 16, and columns of 10 numbers
    of four bytes: a column starts at the first or the third number of an
    access."""
    asked = {change: set(re.findall(
        r'(?:_s|\)\)) & (\d)\) != 0',
        _built(order=4, change=change, slot_cover=10).get_kernel()))
        for change in (None, 'half-aligned', 'element-aligned')}
    assert asked == {None: {'1', '2'}, 'half-aligned': {'2'},
                     'element-aligned': {'2'}}


# -- what the kernel writes ------------------------------------------------------ #

@functools.lru_cache(maxsize=None)
def _chain():
    """The recorded predictor, of whose columns nothing is said to start on
    an access, its derivatives read back from memory."""
    description = seissol_suite.padded_to(copy.deepcopy(
        seissol_suite.description('seissol63/cuda', 'elastic-4-s-s1',
                                  'gpu_derivative')), 1)
    for tensor in description['tensors']:
        tensor['alignment'] = 0
    subject = Subject(description, Datatype.F32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return subject, subject.build('sm_100a', 'cuda', slot_cover=4,
                                      slot_carry='off', slot_lines='off',
                                      **SLOTS)


def test_a_tensor_the_kernel_writes_is_not_covered():
    """Nothing orders such a read behind the store that gave it its number:
    each derivative but the one the kernel starts from is read a number at a
    time."""
    _, gen = _chain()
    covered = set(_covers(gen))
    written = set(re.findall(r'^\s*(glb_\w+)\[[^\]]+\] = ', gen.get_kernel(),
                             re.M))
    assert covered and written and not covered & written
    assert any(re.search(rf'= .*(?<!&){operand}\[', gen.get_kernel())
               for operand in written)


def test_the_other_targets_have_no_such_read():
    text = _built(arch='gfx942', backend='hip', slot_cover=1).get_kernel()
    assert 'covering' not in text and 'placeInAccess' not in text


# -- the numbers ----------------------------------------------------------------- #

@pytest.mark.parametrize('system,order,precision,change,rows,place', [
    (*case, place) for case in [
        ('elastic', 6, 's', None, 'auto'), ('acoustic', 6, 'd', None, 'auto'),
        ('elastic', 4, 's', None, 9), ('acoustic', 4, 's', 'padded', 1),
        ('acoustic', 6, 's', 'from-the-third', 1)]
    for place in range(WIDTH[case[2]])])
def test_the_numbers_are_numpys_wherever_an_element_starts(
        system, order, precision, change, rows, place, monkeypatch):
    monkeypatch.setattr(kernel_eval.Interp, '_place', staticmethod(
        lambda count, at: (place + at.off) % count))
    gen = _built(system, order, precision, change, slot_cover=rows)
    assert len(_covers(gen)) >= 8
    assert _subject(system, order, precision, change).judged(
        gen, padding_kept=True) == 'right'


def test_the_oracle_starts_an_array_at_any_place():
    """Where a test does not say: by its name."""
    assert {kernel_eval.Interp._place(4, kernel_eval.Ptr(None, f'm{n}'))
            for n in range(20)} == {0, 1, 2, 3}


@pytest.mark.parametrize('alignment,asked', [
    (0, {'1', '2'}), (8, {'2'}), (16, {'2'})])
def test_an_array_starts_where_its_layout_says(alignment, asked):
    """`C += K A` of columns of 18 numbers of four bytes: where the elements
    start on 8 bytes, the kernel asks a column's place for one bit, and is
    right on an oracle that is told of it."""
    def listed():
        ops = Operations(
            shapes={'A': (18, 4), 'C': (18, 4), 'K': (18, 18)},
            constants='K', numbers={'K': 1.0 + np.arange(324.0).reshape(
                18, 18) % 5}, datatype=Datatype.F32, alignment=alignment)
        ops.product('C', 'K', 'A', add=True)
        return ops
    gen = listed().build('sm_100a', slot_cover=1, **SLOTS)
    assert set(re.findall(r'(?:_s|\)\)) & (\d)\) != 0',
                          gen.get_kernel())) == asked
    assert not listed().wrong('sm_100a', slot_cover=1, **SLOTS)


def test_the_numbers_of_the_chain_are_numpys():
    subject, gen = _chain()
    assert subject.judged(gen, padding_kept=True) == 'right'


# -- the header ------------------------------------------------------------------ #

@pytest.mark.parametrize('precision', 'sd')
def test_the_reads_compile(precision):
    if syntax.device_compiler('cuda') is None:
        pytest.skip('no nvcc')
    gen = _built('acoustic', 4, precision, arch='sm_90a', slot_cover=1)
    assert _covers(gen)
    context = Context(arch='sm_90a', backend='cuda', fp_type=TYPES[precision])
    result = syntax.check_device_source(
        gen.get_kernel(),
        [*context.target.headers(), *gen.get_helper_headers()], 'cuda',
        arch='sm_90a', path=Path('slot_cover.cuda'))
    if result.ok is None:
        pytest.skip(result.reason)
    assert result.ok, '\n'.join(result.errors())

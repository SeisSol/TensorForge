# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand whose shift along one axis arrives as data.

`offset_from` is how one of several matrices is selected from the frontend
side: the family is a tensor with one axis more, and the shift along that axis
is a value rather than a number.

A selector silently dropped would produce an operand pointing at the first
member of the family, which is a kernel that compiles, runs, verifies and is
right for one configuration in sixteen.  So the absent case, the empty case
and the selecting case each have to come out differently, one that names no
number of the description's is refused by name, and the kernels are held
against NumPy with numbers that differ from element to element.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from harness import syntax
from harness.subject import Subject
from tensorforge.backend.symbol import LeadIndex, VarOffset
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import Tensor
from tensorforge.frontend.yateto import DescriptionReader


def _reader(shape=(4, 56, 56), prefix=''):
    """A frontend with a tensor in its cache and a number to choose by, named
    as a reference will."""
    reader = DescriptionReader.__new__(DescriptionReader)
    reader._prefix = prefix
    reader._cache = {
        f'{prefix}family': Tensor(
            list(shape), Addressing.NONE,
            BoundingBox([0] * len(shape), list(shape)),
            alias='family', datatype=Datatype.F32),
        f'{prefix}side': Tensor([], Addressing.STRIDED, BoundingBox([], []),
                                alias='side', datatype=Datatype.I32)}
    return reader


def _ref(**extra):
    d = {'name': 'family'}
    d.update(extra)
    return d


# --- the occurrence without a selector --------------------------------------


def test_a_reference_without_the_field_is_unchanged():
    """A description from a yateto that predates the field states none."""
    view = _reader().tensor_ref(_ref())
    assert list(view.offset) == [0, 0, 0]
    assert view.selectors is None
    assert not view.sliced


@pytest.mark.parametrize('nothing', [None, [], [None, None, None], [0, 0, 0]])
def test_an_empty_selector_selects_nothing(nothing):
    """Present and empty is the same as absent, and has to stay so: every
    reference in a description carries the field once the frontend emits
    it."""
    view = _reader().tensor_ref(_ref(offset_from=nothing))
    assert list(view.offset) == [0, 0, 0]
    assert view.selectors is None


def test_a_constant_offset_still_arrives():
    view = _reader().tensor_ref(
        _ref(offset=[2, 0, 0], offset_from=[None, None, None]))
    assert list(view.offset) == [2, 0, 0]


def test_the_box_of_the_occurrence_is_kept():
    view = _reader().tensor_ref(_ref(bbox=[[0, 0, 0], [1, 56, 56]]))
    assert list(view.bbox.upper()) == [1, 56, 56]


# --- the occurrence with one -------------------------------------------------


@pytest.mark.parametrize('prefix', ['', 'second.'])
def test_a_selector_names_the_number_of_its_axis(prefix):
    reader = _reader(prefix=prefix)
    view = reader.tensor_ref(_ref(offset=[0, 0, 1],
                                  offset_from=[None, None, 'side']))
    assert [number is not None for number in view.selectors] == [
        False, False, True]
    assert view.selectors[2].tensor is reader._cache[f'{prefix}side']
    # What is known of the shift stays where it was.
    assert list(view.offset) == [0, 0, 1]


def test_a_selector_the_description_has_no_tensor_for_is_refused():
    """The failure mode it stands in front of is silence, not an error."""
    with pytest.raises(NotImplementedError, match='family.*by turn'):
        _reader().tensor_ref(_ref(offset_from=['turn', None, None]))


# --- the kernels -------------------------------------------------------------

ROWS, INNER, COLUMNS, MEMBERS = 10, 9, 5, 4


def _tensor(name, shape, addressing='n&+o&', datatype='f32'):
    return {'name': name, 'addressing': addressing, 'residence': 'memory',
            'datatype': datatype,
            'storage': {'shape': list(shape), 'type': 'bbox',
                        'start': [0] * len(shape), 'sizes': list(shape)},
            'values': None, 'alignment': 0,
            'flags': {'temporary': False, 'constant': addressing == '&'}}


def _view(name, indices, shape, box=None, **given):
    lower, upper = box or ([0] * len(shape), list(shape))
    return {'name': name, 'indices': list(indices), 'bbox': [lower, upper],
            'offset': [0] * len(shape), 'offset_from': None, 'sliced': False,
            **given}


def _member(first=0, rows=ROWS):
    """The matrix of `R` that `side` names, counted from the member `first`:
    an axis of the family the occurrence has an index of extent one for."""
    return _view('R', 'kls', (ROWS, INNER, MEMBERS),
                 ([0, 0, 0], [rows, INNER, 1]), offset=[0, 0, first],
                 offset_from=[None, None, 'side'], sliced=True)


def _description(operation, family='&', number='n&+o&'):
    return {'version': 7, 'operations': [operation], 'tensors': [
        _tensor('R', (ROWS, INNER, MEMBERS), family),
        _tensor('side', (), number, 'i32'),
        _tensor('B', (INNER, COLUMNS)), _tensor('D', (COLUMNS, ROWS)),
        _tensor('C', (ROWS, COLUMNS)), _tensor('E', (COLUMNS, INNER)),
        _tensor('W', (ROWS, INNER))]}


def _product(result, args, target, add=False):
    return {'type': 'multilinear', 'result': result, 'args': args,
            'condition': [], 'target': target,
            'permute': [list(range(len(t))) for t in target],
            'linear': {'alpha': None, 'add': add}}


B = _view('B', 'lq', (INNER, COLUMNS))
C = _view('C', 'kq', (ROWS, COLUMNS))
D = _view('D', 'qk', (COLUMNS, ROWS))
E = _view('E', 'ql', (COLUMNS, INNER))
W = _view('W', 'kl', (ROWS, INNER))

#: The operations, and what an element's result is by hand: `r` is the member
#: it names, `now` the numbers of all its tensors.
PRODUCTS = {
    'on the left': (
        _product(C, [_member(), B], [[0, -1, -2], [-1, 1]]),
        'C', lambda r, now: r(0) @ now['B']),
    'on the right': (
        _product(E, [D, _member()], [[0, -1], [-1, 1, -2]]),
        'E', lambda r, now: now['D'] @ r(0)),
    'from the second member on': (
        _product(C, [_member(1), B], [[0, -1, -2], [-1, 1]]),
        'C', lambda r, now: r(1) @ now['B']),
    'numbered ahead of the sum': (
        _product(C, [_member(), B], [[0, -2, -1], [-2, 1]]),
        'C', lambda r, now: r(0) @ now['B']),
    'added': (
        _product(C, [_member(), B], [[0, -1, -2], [-1, 1]], add=[0, 1]),
        'C', lambda r, now: now['C'] + r(0) @ now['B']),
    'its first rows': (
        _product(C, [_member(rows=6), B], [[0, -1, -2], [-1, 1]]),
        'C', lambda r, now: np.pad(r(0)[:6] @ now['B'], ((0, 4), (0, 0)))),
    # yateto sums over the axis of extent one, which a reduction by a sum is.
    'alone': (
        {'type': 'reduction', 'optype': 'Add', 'result': W,
         'args': [_member()], 'condition': [],
         'linear': {'alpha': None, 'add': False}},
        'W', lambda r, now: r(0)),
}

SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots',
         'form_dispatch': 'off', 'ceiling_dispatch': 'off'}
#: Those a warp of several elements is not built for: a slice, of which it
#: cannot tell what the rest holds, and a copy.
ALONE = ('its first rows', 'alone')


@pytest.mark.parametrize('what', PRODUCTS)
@pytest.mark.parametrize('arch,backend,options', [
    ('sm_86', 'cuda', {}), ('gfx942', 'hip', {}), ('sm_90a', 'cuda', SLOTS)],
    ids=['sm_86', 'gfx942', 'slots'])
def test_a_kernel_reads_the_member_its_element_names(arch, backend, options,
                                                     what):
    """Neighboring elements name different members.  What the harness makes
    of the description is held against the product by hand first."""
    operation, result, by_hand = PRODUCTS[what]
    subject = Subject(_description(operation), Datatype.F32, batch=7)
    assert len(set(subject.before['side'].flat)) > 2
    for element, side in enumerate(subject.before['side'].flat):
        now = {name: numbers[element % len(numbers)]
               for name, numbers in subject.before.items()}
        want = by_hand(lambda first: now['R'][..., first + int(side)], now)
        assert np.allclose(subject.expected[result][element], want,
                           rtol=1e-12)
    gen = subject.build(arch, backend, **options)
    if options:
        assert (gen.built._element_group is None) == (what in ALONE)
    assert subject.judged(gen) == 'right'


@pytest.mark.parametrize('what', PRODUCTS)
def test_a_member_is_a_slice_where_the_operand_is_a_part_of_it(what):
    """Every one is a slice of its family; what says whether the rest of a
    matrix may be read along with it is the slice of the member."""
    subject = Subject(_description(PRODUCTS[what][0]), Datatype.F32)
    members = [view for descr in subject.descrs() for view in descr.reads()
               if view.tensor.selection is not None]
    assert [view.sliced for view in members] == [what == 'its first rows']


@pytest.mark.parametrize('family,number', [
    ('n&+o&', 'n&+o&'), ('&', 'n*N+o&'), ('n*N+o&', '&')])
def test_family_and_number_are_addressed_as_they_are_stated(family, number):
    """A family of the element's own, a number at the element's place in one
    buffer, and one number for the whole batch."""
    subject = Subject(
        _description(PRODUCTS['on the left'][0], family, number),
        Datatype.F32, batch=7)
    assert subject.judged(subject.build('sm_86', 'cuda')) == 'right'


@pytest.mark.gpu
@pytest.mark.parametrize('what', PRODUCTS)
def test_the_device_reads_the_member_its_element_names(
        what, target, cache_root, tensorforge_include):
    """In several blocks at once, the last of them not full."""
    subject = Subject(_description(PRODUCTS[what][0]), Datatype.F32, batch=67)
    verdict = subject.on_device(
        subject.build(target.arch, target.backend), target, cache_root,
        tensorforge_include)
    assert verdict.right, verdict


@pytest.mark.parametrize('arch,backend', [
    ('sm_86', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi')])
def test_a_compiler_takes_the_text(arch, backend):
    gen = Subject(_description(PRODUCTS['from the second member on'][0]),
                  Datatype.F32).build(arch, backend)
    result = syntax.check_kernel(gen.get_kernel(), backend, 'a member')
    if result.ok is None:
        pytest.skip(result.reason)
    assert result.ok, result.stderr


def test_the_corpus_check_refuses_what_it_has_no_numbers_for():
    path = (Path(__file__).resolve().parents[2] / 'tools' / 'host'
            / 'corpus_check.py')
    spec = importlib.util.spec_from_file_location('chosen_corpus_check', path)
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    with pytest.raises(NotImplementedError, match='chosen by each element'):
        host.Kernel(_description(PRODUCTS['on the left'][0]), Datatype.F32,
                    'sm_86')


# --- what will carry it ------------------------------------------------------


def test_a_variable_offset_writes_the_sum():
    class Index:
        def is_thread_dependent(self):
            return False

        def write_nonlead(self):
            return 'v'

    assert VarOffset(Index(), 3).write_nonlead() == '(v + 3)'


def test_a_variable_offset_inherits_thread_dependence():
    class Index:
        def __init__(self, dependent):
            self.dependent = dependent

        def is_thread_dependent(self):
            return self.dependent

    assert VarOffset(Index(True), 0).is_thread_dependent()
    assert not VarOffset(Index(False), 0).is_thread_dependent()


def test_a_lead_index_may_not_be_wrapped():
    """It carries its own offset, in slots where this counts elements."""
    with pytest.raises(InternalError):
        VarOffset(LeadIndex.__new__(LeadIndex), 1)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A function of C++ that somebody writes, called for every cell
(`plan.descriptions.CallDescr`).

What it computes the generator does not know: it hands over the numbers of a
cell, all of its rows at once, and takes back what the function gives.  Here
each is written twice, in Python for NumPy and for the oracle, and in C++ for
the compiler (`LAW`).
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from harness import evaluate, syntax
from harness.subject import Subject
from tensorforge.analysis.cost import list_cost
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import GenerationError, InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.common.operation import Function, Operation as Op
from tensorforge.generators.legalize import legalize
from tensorforge.generators.rolling import ForDescr
from tensorforge.plan.descriptions import CallPart, called_once

from small_lists import Operations

TARGETS = [('sm_90', 'cuda'), ('sm_100a', 'cuda'), ('gfx90a', 'hip'),
           ('gfx942', 'hip'), ('gfx1100', 'hip'), ('sm_86', 'acpp'),
           ('pvc', 'oneapi')]
POINTS = 40

LAW = """
#ifndef __device__
#define __device__
#endif
namespace law {
template <typename T> __device__ T scaled(T x, T by) { return x * by; }
template <typename T> __device__ T apart(T x, T y) { return x - y; }

template <typename T> __device__ T raised(T x) { return x + x; }
template <typename T, std::size_t N>
__device__ tensorforge::Numbers<T, N> raised(
    const tensorforge::Numbers<T, N>& x) {
  tensorforge::Numbers<T, N> out{};
  for (std::size_t i = 0; i < N; ++i) {
    out[i] = x[i] + x[0];
  }
  return out;
}

template <typename T>
__device__ T counted(T x, const tensorforge::Numbers<std::int32_t, 2>& times,
                     bool less) {
  return less ? x : x * static_cast<T>(times[0] + times[1]);
}

template <typename T> struct Root { T now; T moved; };
template <typename T> __device__ Root<T> root(T x, T b) {
  const T now = (x + b / x) / 2;
  return {now, now > x ? now - x : x - now};
}

template <typename T> struct Slid {
  tensorforge::Numbers<T, 3> slip;
  T rate;
};
template <typename T>
__device__ Slid<T> slid(T friction,
                        const tensorforge::Numbers<T, 3>& traction) {
  Slid<T> out{};
  for (std::size_t i = 0; i < 3; ++i) {
    out.slip[i] = traction[(i + 1) % 3] * friction;
    out.rate += out.slip[i] * (i + 1);
  }
  return out;
}

template <typename T>
__device__ tensorforge::Numbers<T, 6> turned(
    const tensorforge::Numbers<T, 6>& x) {
  return {{x[1], x[2], x[3], x[4], x[5], x[0]}};
}
}  // namespace law
"""


def scaled(x, by):
    return x * by


def apart(x, y):
    return x - y


def raised(x):
    """By the first of them."""
    return [v + x[0] for v in x] if isinstance(x, (list, tuple)) else x + x


def counted(x, times, less):
    return x if less else x * (times[0] + times[1])


def root(x, b):
    """One step of Newton's to the root of `b`, and how far it was."""
    now = (x + b / x) / 2
    return SimpleNamespace(now=now, moved=abs(now - x))


def slid(friction, traction):
    slip = [traction[(i + 1) % 3] * friction for i in range(3)]
    return SimpleNamespace(slip=slip, rate=sum(
        x * (i + 1) for i, x in enumerate(slip)))


def turned(x):
    return [*x[1:], x[0]]


def _points(names, own='', shapes=None, **more):
    """Tensors with a number a point, and those with a capital letter with
    three; `own` are the kernel's."""
    return Operations(temporaries=own, shapes={
        **{x: (POINTS, 3) if x.isupper() else (POINTS,)
           for x in f'{names} {own}'.split()}, **(shapes or {})}, **more)


# -- the lists --------------------------------------------------------------- #

def _of_two_numbers():
    ops = _points('x a y')
    ops.called(scaled, 'y', ['x', 'a'])
    return ops


def _of_a_number_that_the_kernel_states():
    ops = _points('x y')
    ops.called(scaled, 'y', ['x', 2.5])
    return ops


def _of_a_number_an_element():
    ops = _points('x y', shapes={'g': ()})
    ops.called(scaled, 'y', ['x', 'g'])
    return ops


def _with_several_results():
    ops = _points('f T S r')
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    return ops


def _with_one_result_of_several():
    ops = _points('f T r')
    ops.called(slid, {'rate': 'r'}, ['f', 'T'])
    return ops


def _with_a_result_nobody_reads():
    ops = _points('f T S', 'r')
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    return ops


def _with_the_points_behind_the_rows():
    ops = _points('f r', shapes={'T': (3, POINTS), 'S': (3, POINTS)})
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'],
               target=[[0], [-1, 0]], into=[[-1, 0], [0]])
    return ops


def _with_rows_of_two_axes():
    ops = _points('', shapes={'X': (POINTS, 2, 3), 'Y': (POINTS, 2, 3)})
    ops.called(turned, 'Y', ['X'])
    return ops


def _with_rows_in_another_order():
    ops = _points('', shapes={'X': (POINTS, 3, 2), 'Y': (2, POINTS, 3)})
    ops.called(turned, 'Y', ['X'], target=[[0, -2, -1]], into=[[-1, 0, -2]])
    return ops


def _over_two_axes():
    ops = _points('', shapes={'X': (POINTS, 5), 'Y': (POINTS, 5), 'a': (5,)})
    ops.called(scaled, 'Y', ['X', 'a'], cells=2, target=[[0, 1], [1]])
    return ops


def _stored_in_part():
    """What the boxes of its operands leave out is zero."""
    ops = _points('f T S r', stored={
        'f': ((3,), (30,)), 'T': ((0, 1), (POINTS, 3)),
        'S': ((5, 0), (37, 3)), 'r': ((5,), (37,))})
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    return ops


def _of_a_sparse_operand():
    """Of which a column has every third number, one none and one the last."""
    ops = _points('f T S r', cells={
        'T': [(p, q) for q in (0, 2) for p in range(q, POINTS, 3 - q)]})
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    return ops


def _in_place():
    """Each result is of what was there."""
    ops = _points('x b')
    ops.cellwise('b', Op.ABS, 'b')
    ops.called(root, {'now': 'x', 'moved': 'b'}, ['x', 'b'])
    return ops


def _between_operations():
    ops = _points('a b y', 'x c d')
    ops.cellwise('x', Op.MUL, 'a', 'a')
    ops.cellwise('x', Op.ADD, 'x', 1.0)
    ops.cellwise('c', Op.ABS, 'b')
    ops.called(root, {'now': 'd', 'moved': 'c'}, ['x', 'c'])
    ops.cellwise('y', Op.ADD, 'c', 'd')
    return ops


def _between_products():
    ops = Operations(temporaries='B C', shapes={
        'M': (12, 12), 'A': (12, 3), 'B': (12, 3), 'C': (12, 3),
        'D': (12, 3), 'f': (12,), 'r': (12,)})
    ops.product('B', 'M', 'A')
    ops.called(slid, {'slip': 'C', 'rate': 'r'}, ['f', 'B'])
    ops.product('D', 'M', 'C')
    return ops


def _under_a_condition():
    ops = _points('f T S r q', flags='c')
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'], when='c')
    ops.called(slid, {'rate': 'q'}, ['f', 'T'], when='!c')
    ops.called(scaled, 'r', ['f', 2.0], when='!c')
    return ops


def _into_what_an_element_may_not_write():
    """The kernel's own, of which it reads zeros."""
    ops = _points('f T Z z', 'S r', flags='c')
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'], when='c')
    ops.cellwise('Z', Op.ADD, 'T', 'S')
    ops.cellwise('z', Op.ADD, 'f', 'r')
    return ops


def _with_room_behind_the_points():
    """Which the kernel owes zeros in, for each result."""
    points = POINTS - 3
    ops = _points('f T S r', padded={'S': 64, 'r': 64}, shapes={
        'f': (points,), 'T': (points, 3), 'S': (points, 3), 'r': (points,)})
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    return ops


def _two_of_the_same_numbers():
    ops = _points('x a y z')
    ops.called(scaled, 'y', ['x', 'a'])
    ops.called(apart, 'z', ['x', 'a'])
    return ops


def _of_rows_and_of_each_number():
    """By one name, which stands for two functions in C++."""
    ops = _points('X Y Z V W')
    ops.called(raised, 'Y', ['X'])
    ops.called(raised, 'Z', ['X'], cells=2)
    ops.called(raised, 'W', ['V'])
    return ops


def _of_outputs_that_may_be_left_out():
    ops = _points('f T S r', optional='S r')
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    return ops


def _several_alike():
    """Which the generator writes as one in a loop, or one by one."""
    ops = _points('f T U V S R Q r s t')
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    ops.called(slid, {'slip': 'R', 'rate': 's'}, ['f', 'U'])
    ops.called(slid, {'slip': 'Q', 'rate': 't'}, ['f', 'V'])
    return ops


def _one_behind_the_other():
    ops = _points('x y z a')
    ops.called(scaled, 'y', ['x', 'a'])
    ops.called(scaled, 'z', ['y', 'a'])
    ops.called(scaled, 'y', ['z', 'x'])
    return ops


def _until_it_is_done(behind=''):
    ops = _points(f'a x {behind}', 'b d')
    ops.versions['stop'] = 0
    ops.flags.append('stop')
    ops.temporaries.append('stop')
    ops.shapes['stop'] = (POINTS,)
    ops.cellwise('b', Op.MUL, 'a', 'a')
    ops.cellwise('b', Op.ADD, 'b', 1.0)
    ops.cellwise('x', Op.COPY, 1.0)
    with ops.repeated('stop', 30):
        ops.called(root, {'now': 'x', 'moved': 'd'}, ['x', 'b'])
        ops.cellwise('stop', Op.LT, 'd', 1e-3)
    return ops


def _whose_results_each_trip_gives_anew():
    """And somebody sees behind the loop."""
    ops = _points('a T S r', 'f', by_cells='stop', shapes={
        'stop': (POINTS,)})
    ops.cellwise('f', Op.ABS, 'a')
    with ops.repeated('stop', 30):
        ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
        ops.cellwise('f', Op.MUL, 'f', 0.5)
        ops.cellwise('stop', Op.LT, 'f', 0.1)
    return ops


def _behind_a_loop():
    """Of what it leaves, and giving anew what it had for itself alone."""
    ops = _until_it_is_done(behind='y z')
    ops.called(root, {'now': 'y', 'moved': 'd'}, ['x', 'b'])
    ops.cellwise('z', Op.ADD, 'x', 'd')
    return ops


def _of_integers_and_conditions():
    """Of the kernel's own, in registers."""
    ops = _points('x y', by_cells='c', types={'k': Datatype.I32},
                  choices={'n': 5}, shapes={
                      'c': (POINTS,), 'n': (POINTS, 2), 'k': (POINTS, 2)})
    ops.temporaries.append('k')
    ops.cellwise('c', Op.LT, 'x', 0.5)
    ops.cellwise('k', Op.ADD, 'n', 1.0)
    ops.called(counted, 'y', ['x', 'k', 'c'])
    return ops


def _for_an_element():
    """A cell without axes."""
    ops = _points('', shapes={'g': (), 'h': (), 'e': (), 'd': ()})
    ops.cellwise('h', Op.ABS, 'h')
    ops.called(root, {'now': 'e', 'moved': 'd'}, ['g', 'h'], cells=0)
    return ops


LISTS = [_of_two_numbers, _of_a_number_that_the_kernel_states,
         _of_a_number_an_element, _with_several_results,
         _with_one_result_of_several, _with_a_result_nobody_reads,
         _with_the_points_behind_the_rows, _with_rows_of_two_axes,
         _with_rows_in_another_order, _over_two_axes, _stored_in_part,
         _of_a_sparse_operand, _in_place, _between_operations,
         _between_products, _under_a_condition,
         _into_what_an_element_may_not_write, _with_room_behind_the_points,
         _two_of_the_same_numbers, _of_rows_and_of_each_number,
         _of_outputs_that_may_be_left_out, _several_alike,
         _one_behind_the_other, _until_it_is_done,
         _whose_results_each_trip_gives_anew, _behind_a_loop,
         _of_integers_and_conditions, _for_an_element]


@pytest.mark.parametrize('arch,backend', TARGETS)
@pytest.mark.parametrize('stated', LISTS,
                         ids=lambda case: case.__name__.strip('_'))
def test_every_cell_has_what_the_function_gives(stated, arch, backend):
    ops, races = stated(), []
    assert ops.wrong(arch, races, backend=backend) == {}
    assert races == []


@pytest.mark.parametrize('arch,backend', TARGETS)
def test_zeros_stand_behind_every_result(arch, backend):
    ops = _with_room_behind_the_points()
    assert ops.wrong(arch, backend=backend) == {}
    for name in 'S', 'r':
        assert set(ops.room_behind(name, 0) + ops.room_behind(name, 1)) == {0}


@pytest.mark.gpu
@pytest.mark.parametrize('batch', [3, 1000])
@pytest.mark.parametrize('stated', LISTS,
                         ids=lambda case: case.__name__.strip('_'))
def test_on_a_device(stated, batch, target, cache_root, tensorforge_include):
    ops = stated()
    subject = Subject(ops.descriptions, ops.datatype, batch=batch,
                      functions={**evaluate.TOTAL, **ops.functions},
                      files={'law.h': LAW})
    verdict = subject.on_device(subject.build(target.arch, target.backend),
                                target, cache_root, tensorforge_include)
    assert verdict.right, verdict


# -- what the kernel looks like ---------------------------------------------- #

def _calls(text):
    """What the kernel calls, and what it names the result."""
    return re.findall(r'(\w+) = law::(\w+)\(', re.sub(r'//.*', '', text))


@pytest.mark.parametrize('arch,backend', TARGETS)
@pytest.mark.parametrize('stated,name', [
    (_with_several_results, 'slid'), (_with_a_result_nobody_reads, 'slid'),
    (_in_place, 'root'), (_between_products, 'slid'),
    (_of_outputs_that_may_be_left_out, 'slid'), (_until_it_is_done, 'root'),
    (_whose_results_each_trip_gives_anew, 'slid')],
    ids=lambda case: getattr(case, '__name__', '').strip('_'))
def test_a_call_is_one_however_many_results_it_has(stated, name, arch,
                                                   backend):
    """In each version of the kernel's body, and for the rows that fill the
    lanes as for the last ones."""
    text = stated().build(arch, backend=backend).get_kernel()
    calls = _calls(text)
    assert {called for _, called in calls} == {name}
    assert 1 <= len(set(calls)) <= 2


@pytest.mark.parametrize('arch,backend', TARGETS)
@pytest.mark.parametrize('ahead', [False, True])
def test_a_lane_without_a_point_calls_nothing(ahead, arch, backend):
    """The function may never have been thought for what it holds."""
    asked = []

    def counted(x, by):
        asked.append(x)
        return x * by
    counted.__name__ = 'scaled'
    ops = _points('a y', 'x')
    ops.cellwise('x', Op.MUL if ahead else Op.COPY, *(
        ('a', 'a') if ahead else ('a',)))
    ops.called(counted, 'y', ['x', 'a'])
    built = ops.build(arch, backend=backend, lanes_per_mult=16)
    ops.computed.clear()                        # NumPy asks for none
    ops.wrong_in(built, batch=2)
    assert len(asked) == 2 * POINTS


def test_what_makes_two_results_those_of_one_call():
    """The same function of the same numbers, which the first of them does not
    write."""
    ops = _points('x a y z')
    x, a, y, z = (ops._view(name) for name in 'xayz')
    root = Function('law::root', 'law.h', 'now')

    def calls(second, first=CallPart(root, y, [x, a], 1)):
        return [len(one.parts) for one in called_once([first, second])]

    moved = root._replace(member='moved')
    assert calls(CallPart(moved, z, [x, a], 1)) == [2]
    assert calls(CallPart(moved, z, [a, x], 1)) == [1, 1]
    assert calls(CallPart(moved, z, [x, y], 1),
                 CallPart(root, y, [x, y], 1)) == [1, 1]
    assert calls(CallPart(moved, z, [x, 1.0], 1),
                 CallPart(root, y, [x, 1.0], 1)) == [2]
    assert calls(CallPart(moved, z, [x, 1.0], 1),
                 CallPart(root, y, [x, 1.5], 1)) == [1, 1]
    assert calls(CallPart(Function('law::apart', 'law.h'), z, [x, a], 1)
                 ) == [1, 1]


@pytest.mark.parametrize('stated,merged', [
    (_several_alike, True), (_of_rows_and_of_each_number, False)],
    ids=lambda case: getattr(case, '__name__', '').strip('_'))
@pytest.mark.parametrize('arch,backend', TARGETS)
def test_calls_that_are_alike_are_merged(stated, merged, arch, backend):
    """Into a loop over what they read and write, in which there is one."""
    ops, races = stated(), []
    built = ops.build(arch, backend=backend, merge_variants=True)
    assert merged == any(isinstance(d, ForDescr)
                         for d in built.built._descr_list)
    assert ops.wrong_in(built, races) == {}
    assert races == []


@pytest.mark.parametrize('arch,backend', [
    ('sm_90', 'cuda'), ('sm_100a', 'cuda'), ('gfx942', 'hip'),
    ('gfx1100', 'hip')])
def test_a_call_for_one_arm_is_made_where_that_is_taken(arch, backend):
    """As dear as it may be (`arms.WEIGHTS`), of a lane with one point."""
    asked = []

    def watched(x, by):
        asked.append(x)
        return x * by
    watched.__name__ = 'scaled'
    ops = _points('x a y', 't', by_cells='far', shapes={'far': (POINTS,)})
    ops.cellwise('far', Op.GT, 'x', 0.0)
    ops.called(watched, 't', ['x', 'a'])
    ops.cellwise('y', Op.SELECT, 't', 'x', 'far')
    built = ops.build(arch, backend=backend)
    ops.computed.clear()                        # NumPy asks for all
    ops.wrong_in(built, batch=2)
    assert asked and all(x > 0 for x in asked)


@pytest.mark.parametrize('arch,backend,apart', [
    ('sm_90', 'cuda', True), ('gfx942', 'hip', True),
    ('pvc', 'oneapi', False)])
def test_a_call_is_dear(arch, backend, apart):
    """So there is a lane for every point, where a kernel may have that."""
    assert _of_two_numbers().build(
        arch, backend=backend).lanes.apart == apart


def test_what_a_function_computes_is_nobodys_to_count():
    cost = list_cost(legalize(_with_several_results().descriptions))
    assert cost.flops == 0
    assert set(cost.unmodeled) == {'law::slid: a function of C++'}


@pytest.mark.parametrize('stated', [
    _with_several_results, _under_a_condition, _until_it_is_done],
    ids=lambda case: case.__name__.strip('_'))
def test_the_header_is_named(stated):
    """Of what is under a guard or in a loop as well."""
    assert stated().build('sm_90').get_helper_headers() == ['law.h']


@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64])
@pytest.mark.parametrize('arch,backend', TARGETS)
def test_the_compiler_finds_the_function(arch, backend, datatype):
    """A number is of the kernel's type, or a template finds two."""
    ops = _points('f T S r')
    ops.datatype = datatype
    ops.called(slid, {'slip': 'S', 'rate': 'r'}, ['f', 'T'])
    ops.called(scaled, 'r', ['f', 0.1])
    text = ops.build(arch, backend=backend).get_kernel()
    result = syntax.check_kernel(LAW + text, backend, 'called')
    assert result.ok, result.errors()


@pytest.mark.parametrize('arch,backend', TARGETS)
def test_an_integer_goes_in_as_one(arch, backend):
    """And the compiler finds the function that takes it."""
    text = _of_integers_and_conditions().build(
        arch, backend=backend).get_kernel()
    assert 'tensorforge::Numbers<int32_t, 2>{{' in text
    result = syntax.check_kernel(LAW + text, backend, 'counted')
    assert result.ok, result.errors()


# -- what is refused, by name ------------------------------------------------ #

def test_the_explicit_vector_has_no_cell_to_call_for():
    with pytest.raises(NotImplementedError, match='whose values are rows of'):
        _of_two_numbers().build('pvc', backend='esimd')


def test_a_group_of_elements_calls_nothing():
    ops = _of_two_numbers()
    built = ops.build('sm_90a', multi_element='force')
    assert built.built._element_group is None
    assert 'a function of C++' in built.built._group_refusal
    assert ops.wrong_in(built) == {}


def test_two_elements_are_not_stacked():
    """Whose rows a multiplication holds one behind the other."""
    with pytest.raises(GenerationError, match='no operation a stack takes'):
        _of_two_numbers().build('gfx942', backend='hip', stack_elements=2)


@pytest.mark.parametrize('how,why', [
    (dict(results={'slip': 'S', 'rate': 'l'}), 'for different cells'),
    (dict(into=[[0, -1], [-1]]), 'has a number for every cell'),
    (dict(target=[[0], [0, 0]]), r'on the axes \[0, 0\]'),
    (dict(target=[[0], [0, -2]]), r'on the axes \[0, -2\]'),
    (dict(target=[[1], [0, -1]]), r'on the axes \[1\] of a cell with 1'),
    (dict(target=[[0]]), '1 axis lists for 2 operands')])
def test_a_call_that_is_stated_wrong(how, why):
    ops = _points('f T S r', shapes={'l': (POINTS - 1,)})
    with pytest.raises(InternalError, match=why):
        ops.called(slid, **{'results': {'slip': 'S', 'rate': 'r'},
                            'args': ['f', 'T'], **how})


@pytest.mark.parametrize('of,why', [
    ('args', 'copy it first'), ('results', 'puts elsewhere')])
def test_nothing_of_a_call_is_chosen(of, why):
    """By a number of the element's own."""
    ops = _points('x y', shapes={'F': (POINTS, 3)}, choices={'side': 3})
    ops.called(scaled, 'y', ['x', 2.0])
    call, = ops.descriptions
    ops._view('F')
    member = SubTensor(ops.tensors['F'], BoundingBox([0, 0], [POINTS, 1]),
                       selectors=[None, ops._view('side')])
    if of == 'args':
        call.args[0], call.target[0] = member, [0, -1]
    else:
        call.results[0], call.into[0] = (None, member), [0, -1]
    with pytest.raises(NotImplementedError, match=why):
        ops.build('sm_90a')

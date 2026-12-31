# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What `test_seissol_numbers.py` says of a kernel is worth what it says of a
wrong one.

Its parts, asked for themselves: NumPy's evaluation of a description
(`harness.evaluate`) against statements worked out by hand, the comparison
(`harness.subject`) with kernels whose text was altered, and the file that
keeps the outcomes (`harness.ledger`).
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

import conftest
import seissol_suite as suite
from harness import driver_emit, evaluate, places, runner
from harness.ledger import Ledger, digest_of_files
from harness.subject import NOT_READ, Subject, Verdict
from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import Operation
from tensorforge.plan import element_group
from tensorforge.plan.descriptions import (ElementwiseDescr,
                                           GuardLiteral,
                                           MultilinearDescr, RepeatDescr)
from tensorforge.reference import kernel_eval

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

# -- NumPy's evaluation -------------------------------------------------------


def _tensor(alias, *shape, tmp=False):
    return Tensor(list(shape), Addressing.STRIDED,
                  BoundingBox([0] * len(shape), list(shape)), alias=alias,
                  is_tmp=tmp, datatype=Datatype.F64)


def _product(dest, *ops, target, add=False):
    return MultilinearDescr(dest, list(ops), [list(t) for t in target],
                            [sorted(range(len(t))) for t in target], add=add)


def _random(*shape):
    return np.random.default_rng(len(shape) + sum(shape)).standard_normal(shape)


def test_an_assignment_defines_all_of_its_tensor():
    """`y = x` with `x` known to be zero past its second row: the others are
    zero afterwards, whatever `y` held, where `y += x` leaves them."""
    rows = BoundingBox([0], [2])
    X, Y = (SubTensor(_tensor(name, 5), rows) for name in 'xy')
    for operation, factor, kept in (
            (_product(Y, X, target=[[0]]), 1, 0),
            (ElementwiseDescr(Operation.NEG, Y, [X]), -1, 0),
            (_product(Y, X, target=[[0]], add=True), 1, 1)):
        arrays = {'x': _random(3, 5), 'y': _random(3, 5) + 1}
        want = kept * arrays['y']
        want[:, :2] += factor * arrays['x'][:, :2]
        evaluate.evaluate([operation], arrays)
        assert np.array_equal(arrays['y'], want)


def test_an_assignment_to_a_slice_leaves_the_rest():
    x, y = _tensor('x', 2), _tensor('y', 5)
    arrays = {'x': _random(3, 2), 'y': _random(3, 5) + 1}
    want = arrays['y'].copy()
    want[:, 3:] = arrays['x']
    evaluate.evaluate([_product(SubTensor(y, BoundingBox([0], [2]), [3]),
                                SubTensor(x), target=[[0]])], arrays)
    assert np.array_equal(arrays['y'], want)


def test_each_element_is_computed_from_its_own_numbers():
    """`c = a b` with `b` shared by the batch."""
    a, b, c = _tensor('a', 2, 3), _tensor('b', 3, 4), _tensor('c', 2, 4)
    arrays = {'a': _random(3, 2, 3), 'b': _random(1, 3, 4),
              'c': _random(3, 2, 4)}
    want = np.einsum('eik,kj->eij', arrays['a'], arrays['b'][0])
    evaluate.evaluate([_product(SubTensor(c), SubTensor(a), SubTensor(b),
                                target=[[0, -1], [-1, 1]])], arrays)
    assert np.allclose(arrays['c'], want, rtol=1e-15)


def test_a_temporary_holds_what_the_operations_name_of_it():
    """One declared as 4 by 2 and used as 2 by 4, as SeisSol's damage model
    has one: `t[c,l] = x[l,c]`, `y[l] = t[c,l] w[c]`."""
    x, y, w = _tensor('x', 4, 2), _tensor('y', 4), _tensor('w', 2)
    t = SubTensor(_tensor('t', 4, 2, tmp=True), BoundingBox([0, 0], [2, 4]))
    arrays = {'x': _random(3, 4, 2), 'y': _random(3, 4), 'w': _random(1, 2)}
    want = np.einsum('elc,c->el', arrays['x'], arrays['w'][0])
    evaluate.evaluate([
        _product(t, SubTensor(x), target=[[1, 0]]),
        _product(SubTensor(y), t, SubTensor(w), target=[[-1, 0], [-1]])],
        arrays)
    assert np.allclose(arrays['y'], want, rtol=1e-15)


def test_a_temporary_starts_anew_for_every_element():
    """`t += x; y = t`, with `t` never assigned: nothing of the element
    before is in it."""
    x, y = _tensor('x', 4), _tensor('y', 4)
    t = SubTensor(_tensor('t', 4, tmp=True))
    arrays = {'x': _random(3, 4), 'y': _random(3, 4) + 1}
    evaluate.evaluate([
        _product(t, SubTensor(x), target=[[0]], add=True),
        _product(SubTensor(y), t, target=[[0]])], arrays)
    assert np.array_equal(arrays['y'], arrays['x'])


def test_an_operation_cell_by_cell_reads_before_it_writes():
    """`x = where(x > y, x, -x); x = x`, the comparison through a temporary."""
    x, y, t = _tensor('x', 4), _tensor('y', 4), _tensor('t', 4, tmp=True)
    n = _tensor('n', 4, tmp=True)
    arrays = {'x': _random(3, 4), 'y': _random(3, 4)[:, ::-1].copy()}
    before = arrays['x'].copy()
    want = np.where(before > arrays['y'], before, -before)
    X, Y, T, N = map(SubTensor, (x, y, t, n))
    evaluate.evaluate([ElementwiseDescr(Operation.GT, T, [X, Y]),
                       ElementwiseDescr(Operation.NEG, N, [X]),
                       ElementwiseDescr(Operation.SELECT, X, [X, N, T]),
                       ElementwiseDescr(Operation.COPY, X, [X])], arrays)
    assert np.array_equal(arrays['x'], want)
    assert 0 < (want != before).sum() < want.size


@pytest.mark.parametrize('most,left', [
    (3, [1.0, 0.25, 0.75, 12.5]), (9, [0.5, 0.25, 0.75, 0.78125]),
    (0, [4.0, 0.25, 1.5, 50.0])])
def test_a_loop_ends_where_every_cell_is_done(most, left):
    """`do x = x / 2 while (x >= 1)`, as often as the element says at most
    and at least once; a cell that is done keeps what it has."""
    X, D, T, N = (SubTensor(_tensor(name, 4, tmp=name != 'x'))
                  for name in 'xdtn')
    M = SubTensor(_tensor('m'))
    trip = [ElementwiseDescr(Operation.MUL, N, [X, 0.5]),
            ElementwiseDescr(Operation.SELECT, X, [X, N, D]),
            ElementwiseDescr(Operation.LT, T, [X, 1.0]),
            ElementwiseDescr(Operation.OR, D, [D, T])]
    arrays = {'x': np.array([[8.0, 0.5, 3.0, 100.0]]),
              'm': np.array([[float(most)]])}
    evaluate.evaluate([RepeatDescr(trip, T, M, done=D)], arrays)
    assert arrays['x'].tolist() == [left]
    with pytest.raises(evaluate.Unevaluable, match='keep what they have'):
        evaluate.evaluate([RepeatDescr(trip, T, M)], arrays)


def test_what_has_no_meaning_is_refused_before_anything_ran():
    x, y = _tensor('x', 4), _tensor('y', 4)
    X, Y = SubTensor(x), SubTensor(y)
    arrays = {'x': _random(3, 4), 'y': _random(3, 4)}
    before = arrays['y'].copy()
    with pytest.raises(evaluate.Unevaluable, match='ERF'):
        evaluate.evaluate([ElementwiseDescr(Operation.COPY, Y, [X]),
                           ElementwiseDescr(Operation.ERF, Y, [Y])], arrays)
    assert np.array_equal(arrays['y'], before)


def _under(operation, *literals):
    """`operation` under a guard: `(condition, version, negated)` each."""
    operation.condition = [
        GuardLiteral(SubTensor(condition), version, negated)
        for condition, version, negated in literals]
    return operation


def _guards():
    """`c = a > b`, which the second and the third of three elements hold,
    and `d = b > a`, which the first one does."""
    a, b = _tensor('a'), _tensor('b')
    arrays = {'a': np.array([[1.], [2.], [3.]]),
              'b': np.array([[2.], [1.], [2.]]),
              'x': _random(3, 5), 'y': _random(3, 5) + 1}
    more, less = (lambda dest, two=two: ElementwiseDescr(
        Operation.GT, SubTensor(dest), list(map(SubTensor, two)))
        for two in ((a, b), (b, a)))
    return arrays, more, less


@pytest.mark.parametrize('negated,runs', [
    (False, [False, True, True]), (True, [True, False, False])])
def test_an_operation_is_left_out_where_its_guard_does_not_hold(negated, runs):
    """`y = x` with `x` known to be zero past its second row: where the guard
    does not hold the zeros stay away as well."""
    arrays, more, _ = _guards()
    rows, c = BoundingBox([0], [2]), _tensor('c', tmp=True)
    want = arrays['y'].copy()
    want[runs] = 0
    want[runs, :2] = arrays['x'][runs, :2]
    X, Y = (SubTensor(_tensor(name, 5), rows) for name in 'xy')
    evaluate.evaluate([more(c), _under(_product(Y, X, target=[[0]]),
                                       (c, 1, negated))], arrays)
    assert np.array_equal(arrays['y'], want)


def test_an_operation_under_two_guards_runs_where_both_hold():
    arrays, more, less = _guards()
    c, d = _tensor('c', tmp=True), _tensor('d', tmp=True)
    X, Y = SubTensor(_tensor('x', 5)), SubTensor(_tensor('y', 5))
    for negated, runs in ((False, []), (True, [1, 2])):
        want = arrays['y'].copy()
        want[runs] = arrays['x'][runs]
        evaluate.evaluate([more(c), less(d), _under(
            _product(Y, X, target=[[0]]), (c, 1, False), (d, 1, negated))],
            arrays)
        assert np.array_equal(arrays['y'], want)


def test_a_guard_asks_for_the_condition_as_it_is_by_then():
    """`y = x` where `c`, whose second value is the other one's opposite.
    Under the first value again, with the second in its place, the operation
    is refused: what it would be judged by is gone."""
    arrays, more, less = _guards()
    c = _tensor('c', tmp=True)
    X, Y = SubTensor(_tensor('x', 5)), SubTensor(_tensor('y', 5))
    want = arrays['y'].copy()
    want[0] = -arrays['x'][0]
    want[1:] = arrays['x'][1:]

    def twice(version):
        return [more(c), _under(_product(Y, X, target=[[0]]), (c, 1, False)),
                less(c), _under(ElementwiseDescr(Operation.NEG, Y, [X]),
                                (c, version, False))]
    before = arrays['y'].copy()
    with pytest.raises(evaluate.Unevaluable, match='c as it was before'):
        evaluate.evaluate(twice(1), arrays)
    assert np.array_equal(arrays['y'], before)
    evaluate.evaluate(twice(2), arrays)
    assert np.array_equal(arrays['y'], want)


# -- the comparison -----------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _subject(config, kernel):
    system = 'elastic-linearck'
    return Subject(suite.description(system, f'{system}-{config}', kernel),
                   Datatype.F64 if config.endswith('d') else Datatype.F32)


def _volume(**options):
    """The volume integral at order 2: `Q += ...` over three elements by two
    multiplications of a block.  The kernel, and its name for `Q`."""
    subject = _subject('o2-d', 'gpu_volume')
    gen = subject.build('sm_90', 'cuda', **options)
    names = {op.alias: op.kernel_name
             for op in driver_emit.collect_operands(gen)}
    return subject, gen, names


def test_a_kernel_as_it_was_generated_is_right():
    subject, gen, _ = _volume()
    verdict = subject.on_host(gen, mults=2)
    assert verdict.right, verdict
    assert verdict.cells == 3 * 8 * 9


@pytest.mark.parametrize('arch,backend', [
    ('sm_80', 'cuda'), ('gfx90a', 'hip'), ('pvc', 'oneapi')])
@pytest.mark.parametrize('file,name,datatype', [
    ('guards', 'guards_0', Datatype.F64),
    ('ternary', 'ternary_rank0', Datatype.F32),
    ('ternary', 'ternary_rank0_t', Datatype.F32),
    ('ternary', 'ternary_rank0_s', Datatype.F32),
    ('yateto_codegen_gaps', 'conditional_3', Datatype.F32),
    ('yateto_codegen_gaps', 'conditional_7', Datatype.F32),
    ('yateto_codegen_gaps', 'conditional_9', Datatype.F32)])
def test_a_condition_decides_for_each_element(file, name, datatype, arch,
                                              backend):
    """A condition that only a guard names is an operand like the others.  It
    holds for one element and not for another, and each is computed by its
    own."""
    recorded = json.loads((places.TESTS / 'fixtures' / 'kernels' /
                           f'{file}.json').read_text())['descriptions'][name]
    subject = Subject(recorded, datatype, batch=4)
    conditions = [subject.before[alias]
                  for alias, tensor in subject.tensors.items()
                  if tensor.datatype is Datatype.BOOL
                  and alias not in subject.written]
    assert conditions
    assert all({0., 1.} == set(c.ravel()) for c in conditions)
    assert subject.judged(subject.build(arch, backend)) == 'right'


#: What is done to the kernel's text: a pattern and what the first match of it
#: becomes.  `Q` stands for the kernel's name for the output.
ALTERED = {
    'a term of a sum left out': (r' \+ \(v\w+ \* v\w+\);', ';'),
    'what the output held left out of its sum':
        (r'(double v\w+) = glb_Q\[.*\];', r'\1 = 0.0;'),
    'a store left out': (r'^ *glb_Q\[.*\] = .*;$', ''),
    'a store beside its cell': (r'(glb_Q\[.*)\] = ', r'\1 + 1] = '),
    'the data of the next element read from the first':
        (r'(wrap_glb_\w+ = &\w+)\[\w+\]', r'\1[0]'),
    'the loop over the elements left after a trip':
        (r'\+= \(gridDim\.x \* blockDim\.y\)\)', '+= numElements0)'),
    'two multiplications in one window of shared memory':
        (r'\* threadIdx\.y \+ 0\]', '* 0 + 0]'),
}


@pytest.mark.parametrize('how', ALTERED)
def test_an_altered_kernel_is_noticed(how):
    subject, gen, names = _volume()
    pattern, instead = (text.replace('glb_Q', f'glb_{names["Q"]}')
                        for text in ALTERED[how])
    text, times = re.subn(pattern, instead, gen.get_kernel(), count=1,
                          flags=re.M)
    assert times == 1, f'the kernel has nothing like {pattern}'
    gen.get_kernel = lambda: text
    verdict = subject.on_host(gen, mults=2)
    assert not verdict.right
    assert 'Q' in str(verdict) or verdict.races, verdict


@pytest.mark.parametrize('wait', ('__syncwarp', '__pipeline_wait_prior'))
def test_a_wait_left_out_is_noticed_where_the_numbers_are_right(wait):
    """The oracle runs the lanes of a block a statement at a time, so that
    each finds what the others stored before.  On a device it need not."""
    subject, gen, _ = _volume()
    text, times = re.subn(rf'^ *{wait}\(.*\);$', '', gen.get_kernel(),
                          flags=re.M)
    assert times
    gen.get_kernel = lambda: text
    verdict = subject.on_host(gen, mults=2)
    assert not verdict.wrong and not verdict.tensors
    assert verdict.races and not verdict.right


@pytest.mark.parametrize('instead', ('1.0', 'power(0)'))
def test_a_factor_left_out_or_taken_for_another_is_noticed(instead,
                                                            one_function):
    """`Q = power(0) dQ(0); Q += power(1) dQ(1)`, the powers known at run
    time only."""
    subject = _subject('o2-d', 'gpu_derivativeTaylorExpansion')
    gen = subject.build('sm_90', 'cuda')
    names = {op.alias: f'glb_{op.kernel_name}' for op in
             driver_emit.collect_operands(gen, subject.scalars)}
    text, times = re.subn(rf' \* {names["power(1)"]}\)',
                          f' * {names.get(instead, instead)})',
                          gen.get_kernel())
    assert times == 1
    assert subject.on_host(gen, mults=2).right
    gen.get_kernel = lambda: text
    assert subject.on_host(gen, mults=2).tensors == ['I']


def test_the_factors_of_a_kernel_have_values_of_their_own():
    scalars = _subject('o2-d', 'gpu_projectToDR[0]').scalars
    assert len(scalars) == 4
    assert len({1.0, *scalars.values()}) == 5


def test_an_input_written_to_is_noticed():
    subject, gen, names = _volume()
    out, given = (f'glb_{names[alias]}' for alias in ('Q', 'star(1)'))
    text, times = re.subn(rf'^( *){out}\[.*\] = .*;$',
                          rf'\g<0>\n\1{given}[0] = 0.0;', gen.get_kernel(),
                          count=1, flags=re.M)
    assert times == 1
    gen.get_kernel = lambda: text
    assert 'star(1), an input, changed' in subject.on_host(gen, 2).tensors


@pytest.mark.parametrize('store', (
    'glb_Q[72 + threadIdx.x]', 'glb_Q[-1 - threadIdx.x]',
    'none[threadIdx.x]'), ids=(
        'past the end', 'ahead of the start', 'of an element there is not'))
def test_a_store_that_no_tensor_shows_is_noticed(store):
    """The three elements have nine columns of eight rows each, and those are
    right."""
    subject, gen, names = _volume()
    text, times = re.subn(
        rf'^ *double \*const __restrict__ glb_{names["Q"]} = .*;$',
        rf'\g<0>\ndouble *const none = &{names["Q"]}[threadIdx.y + 3][0];\n'
        rf'{store.replace("Q", names["Q"])} = 0.0;',
        gen.get_kernel(), count=1, flags=re.M)
    assert times == 1
    gen.get_kernel = lambda: text
    verdict = subject.on_host(gen, mults=2)
    assert not verdict.wrong and not verdict.tensors and not verdict.races
    assert not verdict.right
    assert re.search(r'is stored to at \d+ cells that are no element\'s',
                     str(verdict))


def _apart():
    """A product whose output has its elements 300 cells apart, 256 cells
    each, from the eighth on, and its kernel."""
    case = next(c for c in conftest._discover_cases()
                if c.NAME == 'gemm_addressing_indexed')
    return case, runner._generate(case, 'sm_86', 'cuda')


def test_a_store_between_two_elements_is_noticed(monkeypatch):
    case, gen = _apart()
    monkeypatch.setattr(runner, '_generate', lambda *a: gen)
    assert runner.run_case_on_host(case).passed
    text, times = re.subn(r'^ *float \*const __restrict__ (glb_m0) = .*;$',
                          r'\g<0>\n\1[256 + threadIdx.x] = 0.0f;',
                          gen.get_kernel(), flags=re.M)
    assert times == 1
    gen.get_kernel = lambda: text
    result = runner.run_case_on_host(case)
    assert not result.passed
    assert 'm0 is stored to at 80 cells' in result.detail
    assert result.detail.endswith('the first 264')


def test_between_two_elements_there_are_numbers():
    """A kernel that takes one for an element's adds it to a sum."""
    case, gen = _apart()
    prepared = runner._prepare(case, gen, 'sm_86', 5)
    assert prepared.flats['m0'].size > 5 * 256
    assert all(flat.all() for flat in prepared.flats.values())


@pytest.mark.parametrize('off,wrong', [(1e-13, []), (1e-3, ['Q'])])
@pytest.mark.parametrize('none,instead', [
    (np.nan, 0.), (np.inf, 0.), (np.inf, -np.inf)])
def test_a_cell_without_a_number_excuses_no_other(none, instead, off, wrong,
                                                  monkeypatch):
    """NumPy has no number for the root of a negative one and an infinite one
    for a quotient by zero, and so has a device.  The cells beside it are
    held to what they were held to."""
    subject = Subject(suite.description('elastic-linearck',
                                        'elastic-linearck-o2-d', 'gpu_volume'),
                      Datatype.F64)
    subject.expected['Q'][0, 0, 0] = none
    after = subject.expected['Q'].copy()
    after[1, 2, 3] *= 1 + off
    monkeypatch.setattr(runner, 'execute',
                        lambda *args, **options: {'Q': after})
    assert subject.on_device(None, None, None, None).tensors == wrong
    after[0, 0, 0] = instead
    assert subject.on_device(None, None, None, None).tensors == ['Q']


def test_a_constant_stored_otherwise_than_the_kernel_reads_it_is_noticed():
    """The kernel is as it was, and the host is told another layout: the
    numbers come from where the build says they are, not from where the
    text would find them."""
    subject, gen, names = _volume(pack_reads='held')
    constant, = (symbol.obj for symbol in
                 gen.built._scopes.get_global_scope().values()
                 if symbol.name == names['kDivM(2)'])
    assert constant.packing is not None
    constant.storage_order = constant.packing = None
    verdict = subject.on_host(gen, mults=2)
    assert verdict.tensors == ['Q'], verdict


SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots'}


@pytest.mark.parametrize('lines', ['off', 'on'])
def test_a_group_leaves_the_padding_of_its_outputs(lines):
    """The form that takes several elements to a multiplication does not
    write the rows a matrix is padded with, where yateto's `=` has zeros of
    them (`element_group.classify`), but for the outputs that it writes by
    the line (`Options.slot_lines`).  Allowed where asked for."""
    subject = _subject('o3-s', 'gpu_derivative')
    gen = subject.build('sm_90', 'cuda', slot_lines=lines, **SLOTS)
    assert gen.built._element_group is not None
    assert subject.on_host(gen, padding_kept=True).right
    strict = subject.on_host(gen)
    assert strict.right is (lines == 'on')
    assert strict.wrong <= sum(int(p.sum()) * subject.batch
                               for p in subject.padding.values())


def test_a_group_leaves_nothing_but_the_padding():
    """`Q += ...` with one of its stores left out: a cell that is as it was,
    and in no row of the padding."""
    subject = _subject('o3-s', 'gpu_volume')
    gen = subject.build('sm_90', 'cuda', **SLOTS)
    output, = (op.kernel_name for op in driver_emit.collect_operands(gen)
               if op.alias in subject.written)
    text, times = re.subn(rf'^.*\bglb_{output}\[\w+\] = .*;$', '',
                          gen.get_kernel(), count=1, flags=re.M)
    assert times == 1
    assert subject.on_host(gen, padding_kept=True).right
    gen.get_kernel = lambda: text
    assert subject.on_host(gen, padding_kept=True).tensors == ['Q']


@pytest.mark.parametrize('rows,columns,padding', [
    ((0, 9), (0, 5), 7), ((0, 9), (0, 4), 7), ((0, 8), (0, 5), 0),
    ((1, 16), (0, 5), 0), ((0, 16), (0, 4), 0)])
def test_the_padding_is_what_a_column_ends_with(rows, columns, padding):
    """The rows behind the last that is named, if they are fewer than those
    of 64 bytes, which the columns begin at.  In any other cell that no
    operation names somebody may read the zero that the list has there."""
    ops = Operations(alignment=64, datatype=Datatype.F64,
                     shapes={'A': (16, 5), 'C': (16, 5)})
    ops.windowed('C', 'A', rows=rows, columns=columns)
    want = np.zeros((16, 5), bool)
    want[16 - padding:] = True
    subject = Subject(ops.descriptions, ops.datatype, 2)
    assert (subject.padding['C'] == want).all()


def test_a_kernel_wrong_on_a_part_of_its_block_runs_on_all_of_it():
    """The multiplications of a block may copy what they share together
    (`threadIdx` over all of its lanes): fewer of them leave a part of the
    copy out, and what comes of that says nothing about the kernel.  Nor
    does it where the oracle gave up on a part."""
    _, gen, _ = _volume()
    whole = kernel_eval.launch_geometry(gen.get_launcher())[1]
    ran = []

    class Part(Subject):
        def __init__(self, needs, gives_up):
            self.needs, self.gives_up = needs, gives_up

        def on_host(self, gen, mults, padding_kept):
            ran.append(mults)
            if self.gives_up and mults < self.needs:
                raise kernel_eval.Abort('a lane left')
            return Verdict(cells=1, wrong=int(mults < self.needs), where='Q')

    for gives_up, said in ((False, '1 of 1 cells differ'),
                           (True, 'the oracle cannot run it: a lane')):
        ran.clear()
        assert Part(whole, gives_up).judged(gen, 2) == 'right'
        assert ran == [2, whole]
        assert Part(whole + 1, gives_up).judged(gen, 2).startswith(said)
    ran.clear()
    assert Part(1, False).judged(gen, 2) == 'right' and ran == [2]


def test_a_lane_may_evaluate_what_the_harness_grants_it(monkeypatch):
    """And not what the oracle grants by default, which the largest kernels
    exceed."""
    subject, gen, _ = _volume()
    monkeypatch.setattr('harness.subject.HOST_LIMIT', 100)
    with pytest.raises(kernel_eval.Abort, match='budget exhausted'):
        subject.on_host(gen)


def test_the_oracle_is_told_how_many_lanes_a_wave_has(monkeypatch):
    """Which the text does not say, and the masks of a merge of AMD's and a
    fence at a wave's scope count on."""
    told = []
    run = kernel_eval.evaluate_wave
    monkeypatch.setattr(kernel_eval, 'evaluate_wave', lambda *args, **how: (
        told.append(how['wave']), run(*args, **how))[1])
    subject = _subject('o2-d', 'gpu_volume')
    for arch, lanes in (('gfx942', 64), ('gfx1150', 32)):
        assert subject.on_host(subject.build(arch, 'hip'), mults=2).cells
        assert told.pop() == lanes


def test_a_sycl_kernel_is_judged_like_the_others():
    """In the words of the oracle (`sycl_oracle.restated`): right as it is
    generated, wrong with a store left out, and not judged with something in
    it that the oracle has no words for."""
    subject = _subject('o3-d', 'gpu_volume')
    gen = subject.build('pvc', 'oneapi')
    written = gen.get_kernel()
    assert subject.judged(gen, 2) == 'right'
    output, = (op.kernel_name for op in driver_emit.collect_operands(gen)
               if op.alias in subject.written)
    text, times = re.subn(rf'^ *(v\d+_)?glb_{output}(_lane)?\[.*\] = .*;$',
                          '', written, count=1, flags=re.M)
    assert times == 1
    gen.get_kernel = lambda: text
    assert subject.judged(gen, 2).endswith('wrong: Q')
    text = written.replace('sycl::group_barrier(', 'sycl::unheard_of(', 1)
    assert text != written
    assert subject.judged(gen, 2).startswith(f"{NOT_READ}not translated: ")


def test_another_target_is_asked_for_by_name():
    import test_seissol_numbers as numbers
    assert conftest.seissol_target('hip/gfx942') == numbers.WAVES
    for wrong in ('gfx942', 'hip/', 'esimd/pvc'):
        with pytest.raises(argparse.ArgumentTypeError, match=wrong):
            conftest.seissol_target(wrong)


def test_every_known_defect_is_one_of_a_kernel_and_asked_for_in_every_run():
    """One kernel for each, on a target it was seen on, or nobody would be
    told that it is repaired."""
    import test_seissol_numbers as numbers
    for system, config, kernel, build in numbers.KNOWN:
        assert kernel in suite.kernels(system, config), (config, kernel)
        assert build in numbers.BUILDS
    every_run = [(asked, numbers.ARCH) for asked in numbers.EVERY_RUN]
    every_run += [(asked, numbers.WAVES[0]) for asked in numbers.WITHIN_A_WAVE
                  if numbers._id(asked) in numbers._QUICK]
    assert set(numbers.KNOWN.values()) <= {
        numbers.KNOWN[asked] for asked, arch in every_run
        if asked in numbers.KNOWN and arch in numbers.KNOWN[asked].archs}


def test_a_known_defect_has_to_be_there_and_excuses_nothing_else(monkeypatch):
    """The mark is for the architectures it was seen on, and strict: what
    repairs the kernel takes the entry out.  And it is for what the test said
    of the kernel then: another output wrong is another failure."""
    import test_seissol_numbers as numbers
    asked = ('a system', 'a configuration', 'a kernel', 'default')
    monkeypatch.setattr(numbers, 'KNOWN', {asked: numbers.Defect(
        '', r'\d+ of \d+ cells differ from .*; wrong: Iane(; .*)?',
        (numbers.ARCH,))})

    class Node:
        def __init__(self):
            self.marks = []

        def add_marker(self, mark):
            self.marks.append(mark)

    known, elsewhere, other = Node(), Node(), Node()
    numbers._expect(known, asked, numbers.ARCH)
    numbers._expect(elsewhere, asked, 'gfx942')
    numbers._expect(other, (*asked[:3], 'slots'), numbers.ARCH)
    assert not elsewhere.marks and not other.marks
    (mark,) = known.marks
    assert mark.name == 'xfail' and mark.kwargs['strict']
    assert mark.kwargs['raises'] is numbers.AsKnown

    numbers._hold(asked, 'right')
    wrong = Verdict(cells=9, wrong=3, worst=.5, where='Iane[0]',
                    tensors=['Iane'], races=['RAW'])
    with pytest.raises(numbers.AsKnown):
        numbers._hold(asked, str(wrong))
    wrong.tensors = ['I', 'Iane']
    for what, said in ((asked, str(wrong)), ((*asked[:3], 'slots'),
                                             'wrong: Iane')):
        with pytest.raises(AssertionError) as failed:
            numbers._hold(what, said)
        assert failed.type is AssertionError


# -- the outcomes kept --------------------------------------------------------

def test_an_outcome_is_there_for_the_next_run_and_for_another_process(tmp_path):
    path = tmp_path / 'below' / 'results'
    first, second = Ledger(path), Ledger(path)
    assert first.get('a') is None and second.get('a') is None
    first.put(['a', 'b'], {'said': 'right'})
    assert second.get('b')['said'] == 'right'
    second.put(['c'], {'said': 'wrong'})
    assert first.get('c')['said'] == 'wrong'
    assert Ledger(path).get('a')['said'] == 'right'
    assert len(path.read_text().splitlines()) == 2


def test_what_a_killed_run_left_of_a_line_costs_that_line(tmp_path):
    path = tmp_path / 'results'
    Ledger(path).put(['a'], {'said': 'right'})
    with open(path, 'a') as file:
        file.write('{"said": "ri')
    late = Ledger(path)
    assert late.get('a')['said'] == 'right'
    late.put(['b'], {'said': 'right'})        # behind the torn one
    late.put(['c'], {'said': 'right'})
    read = Ledger(path)
    assert read.get('b') is None
    assert read.get('a') and read.get('c')


def test_without_a_file_the_outcomes_are_the_process_s_own():
    ledger = Ledger()
    ledger.put(['a'], {'said': 'right'})
    assert ledger.get('a')['said'] == 'right' and Ledger().get('a') is None


def test_the_digest_of_files_is_of_their_contents_and_names(tmp_path):
    (tmp_path / 'one').mkdir()
    (tmp_path / 'one' / 'a.py').write_text('x = 1\n')
    digests = [digest_of_files([tmp_path])]
    (tmp_path / 'one' / '__pycache__').mkdir()
    (tmp_path / 'one' / '__pycache__' / 'a.pyc').write_text('compiled')
    assert digest_of_files([tmp_path]) == digests[0]
    (tmp_path / 'one' / 'a.py').write_text('x = 2\n')
    digests.append(digest_of_files([tmp_path]))
    (tmp_path / 'one' / 'a.py').rename(tmp_path / 'one' / 'b.py')
    digests.append(digest_of_files([tmp_path]))
    assert len(set(digests)) == 3
    # And of files one by one: of these and of nothing beside them.
    (tmp_path / 'one' / 'c.py').write_text('x = 2\n')
    alone = [digest_of_files([tmp_path / 'one' / f'{name}.py'])
             for name in 'bc']
    (tmp_path / 'one' / 'c.py').write_text('x = 3\n')
    alone += [digest_of_files([tmp_path / 'one' / f'{name}.py'])
              for name in 'bc']
    assert alone[0] == alone[2] and len(set(alone)) == 3


class _Built:
    """As much of a build as `_outcome` looks at: its text, its launch, and
    how many lanes a wave of its target and how much shared memory a block
    has."""

    #: The slot form (`element_group.plan_form`).
    _element_group = SimpleNamespace(section=SimpleNamespace(tile=None),
                                     lanes=SimpleNamespace(mapping='slots'))

    def __init__(self, text, did, lanes, room):
        self._text, self._did = text, did
        self._context = SimpleNamespace(target=SimpleNamespace(
            hw=SimpleNamespace(vec_unit_length=lanes,
                               max_local_mem_size_per_block=room,
                               max_threads_per_block=1024)))

    @property
    def built(self):
        return self

    def generate(self):
        self._did.append('built')

    def get_kernel(self):
        return self._text

    def launch_config(self):
        return SimpleNamespace(shared_bytes=4096, threads_per_block=32)

    def get_launcher(self):
        return ''


@pytest.fixture
def seissol(monkeypatch):
    """`test_seissol_numbers` with the build and the oracle's run replaced:
    `did` says what was asked for and `target` for which architecture, `text`
    is the kernel, `lanes` those of a wave, `room` the shared memory a block
    can have, `layout` how the host stores what it reads, `code` the digests
    of what it was built and judged by, `batch` the elements it ran on, where
    a group has `elements`."""
    import test_seissol_numbers as numbers

    class Seissol:
        did, text, said, code = [], 'text', 'right', ('all', 'judges')
        lanes, room, layout = 32, 4096, 'packed'
        form, elements = 'slots', 12
        asked = ('elastic-linearck', 'elastic-linearck-o3-s', 'gpu_volume',
                 'default')

        def generator(self, arch, backend, **options):
            self.target = arch, backend
            return _Built(self.text, self.did, self.lanes, self.room)

        def judged(self, *args):
            self.did.append('ran')
            return self.said

        def __call__(self, system, config, kernel, batch, functions):
            self.batch = batch
            return self

        def outcome(self, ledger, asked=None):
            """What a kernel comes to, and what was done for that."""
            self.did.clear()
            said = numbers._outcome(asked or self.asked, ledger)['said']
            return said, list(self.did)

    here = Seissol()
    monkeypatch.setattr(numbers, '_subject', here)
    monkeypatch.setattr(numbers, '_planned',
                        lambda gen: (here.form, here.elements))
    monkeypatch.setattr(numbers, '_laid_out', lambda gen: here.layout)
    monkeypatch.setattr(numbers, '_code', lambda: here.code)
    return here


def test_a_run_for_another_target_is_of_that_target(seissol):
    """A kernel is built for it, and where it has no form for the kernel, or
    the oracle no words, that is no failure.  Of the target that the every-run
    tier was chosen for it is."""
    import test_seissol_numbers as numbers

    def ran(asked, *target):
        seissol.did.clear()
        numbers.test_a_kernel_computes_what_its_description_says(
            asked, target, Ledger(), SimpleNamespace(node=None))

    ran(seissol.asked, *numbers.WAVES)
    assert seissol.target == numbers.WAVES
    seissol.said = f'{NOT_READ}dpas'
    with pytest.raises(pytest.skip.Exception, match='dpas'):
        ran(seissol.asked, 'pvc', 'oneapi')
    seissol.form = 'element'
    grouped = next(asked for asked in numbers.EVERY_RUN
                   if asked[3] == 'slots')
    with pytest.raises(pytest.skip.Exception, match='not take'):
        ran(grouped, *numbers.WAVES)
    with pytest.raises(AssertionError, match='not take'):
        ran(grouped, numbers.ARCH, numbers.BACKEND)


def test_a_run_goes_on_where_the_last_one_was_stopped(seissol, tmp_path):
    path = tmp_path / 'results'
    assert seissol.outcome(Ledger(path)) == ('right', ['built', 'ran'])
    assert seissol.outcome(Ledger(path)) == ('right', [])
    system, config, kernel, _ = seissol.asked
    for other in ((system, config, kernel, 'slots'),
                  (system, config, 'gpu_derivative', 'default'),
                  (system, 'elastic-linearck-o4-s', kernel, 'default')):
        assert seissol.outcome(Ledger(path), other)[1] == ['built', 'ran']


def test_a_build_runs_until_its_loop_comes_around(seissol):
    """Of three elements one of two multiplications takes a second, and of one
    more than a group has the block takes a second group."""
    grouped = (*seissol.asked[:3], 'slots')
    assert seissol.outcome(Ledger()) == ('right', ['built', 'ran'])
    assert seissol.batch == 3
    assert seissol.outcome(Ledger(), grouped) == ('right', ['built', 'ran'])
    assert seissol.batch == 13


def test_a_form_that_does_not_take_a_kernel_is_an_outcome(seissol, tmp_path):
    """Without a build: of SeisSol's kernels it takes a third."""
    import test_seissol_numbers as numbers
    path = tmp_path / 'results'
    seissol.form = 'element'
    grouped = (*seissol.asked[:3], 'slots')
    assert seissol.outcome(Ledger(path), grouped) == (numbers.NOT_TAKEN, [])
    assert 'not take' in path.read_text()


@pytest.mark.parametrize('system,config,kernel,taken', [
    ('elastic-linearck', 'elastic-linearck-o2-d', 'gpu_volume', True),
    ('viscoelastic-linearck', 'viscoelastic-linearck-o2-d', 'gpu_volume',
     False)])
def test_the_form_is_known_ahead_of_the_build(system, config, kernel, taken):
    """What the plan says is what the build then has."""
    import test_seissol_numbers as numbers
    subject = Subject(suite.description(system, config, kernel), Datatype.F64)
    build = numbers.BUILDS['slots']
    gen = subject.build(numbers.ARCH, numbers.BACKEND, **build.options)
    assert (element_group.plan_form(gen.built._element_group)
            == 'slots') == taken
    ahead = numbers._built((system, config, kernel, 'slots'), numbers.ARCH,
                           numbers.BACKEND, 'total')
    assert (ahead is not None) == taken
    if taken:
        # One element more than the group that was built has.
        subject, gen = ahead
        assert subject.batch == gen.built._element_group.elements + 1


def test_a_changed_generator_runs_the_kernels_it_changed(seissol, tmp_path):
    path = tmp_path / 'results'
    seissol.outcome(Ledger(path))
    seissol.code = ('changed', 'judges')
    assert seissol.outcome(Ledger(path)) == ('right', ['built'])
    seissol.code, seissol.text = ('again', 'judges'), 'another text'
    seissol.said = 'wrong'
    assert seissol.outcome(Ledger(path)) == ('wrong', ['built', 'ran'])


def test_the_same_text_over_another_layout_is_another_kernel(seissol,
                                                             tmp_path):
    """What the two of them come to has been different: a fused flux read its
    operators as the one build had packed them, and the host had them as
    another left them."""
    path = tmp_path / 'results'
    seissol.outcome(Ledger(path))
    seissol.code, seissol.layout = ('changed', 'judges'), 'packed otherwise'
    seissol.said = 'wrong'
    assert seissol.outcome(Ledger(path)) == ('wrong', ['built', 'ran'])


def test_the_same_text_for_another_wave_is_another_kernel(seissol, tmp_path):
    """What the lanes of one wave hand on needs no instruction, and the text
    does not say how many they are."""
    path = tmp_path / 'results'
    seissol.outcome(Ledger(path))
    seissol.code, seissol.lanes = ('changed', 'judges'), 64
    seissol.said = 'wrong'
    assert seissol.outcome(Ledger(path)) == ('wrong', ['built', 'ran'])


def test_the_same_text_for_a_block_with_less_memory_is_another_kernel(
        seissol, tmp_path):
    """The launch asks for what it asked for, and the device refuses it."""
    path = tmp_path / 'results'
    seissol.outcome(Ledger(path))
    seissol.code, seissol.room = ('changed', 'judges'), 4095
    seissol.said = 'wrong'
    assert seissol.outcome(Ledger(path)) == ('wrong', ['built', 'ran'])


def test_an_option_that_makes_nothing_of_a_kernel_costs_its_build(
        seissol, tmp_path):
    path = tmp_path / 'results'
    text = """kernel_kernel_%s(float *const * m0) {
    // options: merge_variants=%d
    float v1_c = glb_m0[%d];
"""
    seissol.text = text % ('0123456789abcdef', 1, 5)
    seissol.outcome(Ledger(path))
    written_out = (*seissol.asked[:3], 'written_out')
    seissol.text = text % ('fedcba9876543210', 0, 5)
    assert seissol.outcome(Ledger(path), written_out) == ('right', ['built'])
    seissol.code, seissol.text = ('changed', 'judges'), text % ('0' * 16, 0, 6)
    assert seissol.outcome(Ledger(path), written_out)[1] == ['built', 'ran']


def test_a_changed_judge_judges_again(seissol, tmp_path):
    path = tmp_path / 'results'
    seissol.outcome(Ledger(path))
    seissol.code, seissol.said = ('changed', 'as well'), 'wrong'
    assert seissol.outcome(Ledger(path)) == ('wrong', ['built', 'ran'])


@pytest.mark.parametrize('changed,judges', [
    ('src/tensorforge/generators/generator.py', False),
    ('src/tensorforge/backend/pir/emit.py', False),
    ('src/tensorforge/reference/kernel_eval.py', True),
    ('src/tensorforge/frontend/yateto.py', True),
    ('tests/harness/subject.py', True),
    ('tests/sycl_oracle.py', True),
    ('tests/harness/syntax.py', None),
])
def test_an_outcome_is_filed_under_the_code_it_depends_on(
        changed, judges, monkeypatch, tmp_path):
    """The generator, and by itself what says whether a kernel's text is
    right: the oracle, the reading of the description, the harness's part in
    it.  What has no part in either changes nothing."""
    import test_seissol_numbers as numbers
    root = numbers.HERE.parent
    assert (root / changed).is_file()
    (tmp_path / changed).parent.mkdir(parents=True)
    monkeypatch.setattr(numbers, 'SRC', tmp_path / 'src' / 'tensorforge')
    monkeypatch.setattr(numbers, 'HERE', tmp_path / 'tests')
    digests = []
    for text in ('x = 1', 'x = 2'):
        (tmp_path / changed).write_text(text)
        digests.append(numbers._code.__wrapped__())
    (before, judged), (after, judged_after) = digests
    assert (before != after) == (judges is not None)
    assert (judged != judged_after) == bool(judges)


def test_the_judges_are_all_that_judges():
    """What a judge imports of the harness is one, but for the runner, and
    what it imports from beside it is `sycl_oracle`."""
    import test_seissol_numbers as numbers
    imported, beside = set(), set()
    for name in numbers.JUDGES:
        tree = ast.parse((numbers.HERE / 'harness' / f'{name}.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                imported |= ({node.module} if node.module
                             else {part.name for part in node.names})
            elif isinstance(node, ast.Import):
                beside |= {part.name for part in node.names
                           if (numbers.HERE / f'{part.name}.py').is_file()}
    assert {'layout', 'oracle'} < imported
    assert imported <= {*numbers.JUDGES, 'runner'}
    assert beside == {'sycl_oracle'}

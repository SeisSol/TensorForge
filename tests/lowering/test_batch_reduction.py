# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""One result for all the elements of a launch
(`plan.descriptions.BatchReductionDescr`): the smallest time step, an energy.

A lane keeps its part of every element that it takes, whichever block they
come to; the lanes of a wave make one number of theirs behind the batch loop,
and memory takes those from all the waves at once.  So what is asked here is
what a launch leaves: of elements that one block takes one after the other, of
blocks beside each other, of elements that are masked, and what the result was
ahead of it.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.common.operation import (AddOperator, MaxOperator,
                                          MinOperator, MulOperator,
                                          Operation as Op)
from tensorforge.plan.descriptions import BatchReductionDescr
from tensorforge.reference import kernel_eval

from harness.subject import Subject
from harness.syntax import check_kernel
from small_lists import N, Operations

TARGETS = [('sm_90', 'cuda'), ('sm_100a', 'cuda'), ('gfx90a', 'hip'),
           ('gfx942', 'hip'), ('gfx1100', 'hip'), ('sm_86', 'acpp'),
           ('pvc', 'oneapi')]


def smallest():
    ops = Operations(shared='e', shapes={'e': ()})
    ops.over_all('e', 'a', MinOperator())
    return ops


def energy():
    """Of what the kernel computes, and an output of each element beside."""
    ops = Operations(shared='e', shapes={'e': ()}, temporaries='Q S',
                     constants='A')
    ops.product('Q', 'A', 'R')
    ops.cellwise('S', Op.MUL, 'Q', 'Q')
    ops.over_all('e', 'S', AddOperator())
    ops.product('T', 'A', 'Q')
    return ops


def by_columns():
    """The smallest of numbers above zero, which no lane may hold ahead of
    the first."""
    ops = Operations(shared='f', temporaries='Q')
    ops.cellwise('Q', Op.MUL, 'A', 'A')
    ops.over_all('f', 'Q', MinOperator(), kept=(1,))
    return ops


def by_rows():
    """The lanes have the numbers of the result between them."""
    ops = Operations(shared='f')
    ops.over_all('f', 'A', MaxOperator(), kept=(0,))
    return ops


def matrix():
    ops = Operations(shared='F')
    ops.over_all('F', 'A', AddOperator(), kept=(0, 1))
    return ops


def cube():
    """More rows than lanes, and an axis on each side of the one that goes."""
    ops = Operations(shared='F', shapes={'B': (70, 3, 2), 'F': (70, 2)})
    ops.over_all('F', 'B', AddOperator(), kept=(0, 2))
    return ops


def one_number():
    ops = Operations(shared='e', shapes={'e': (), 'x': ()})
    ops.over_all('e', 'x', AddOperator())
    return ops


def beside_rows():
    """A number that each lane of the element has."""
    ops = Operations(shared='e', shapes={'e': (), 'x': ()})
    ops.cellwise('C', Op.COPY, 'A')
    ops.over_all('e', 'x', AddOperator())
    return ops


def one_of_many():
    """Neither a sum nor a row of the first lane's."""
    ops = Operations(shared='e', shapes={'e': (), 'b': (70,)})
    ops.over_all('e', 'b', MaxOperator())
    return ops


def guarded():
    ops = Operations('p', shared='e g', shapes={'e': (), 'g': ()},
                     temporaries='Q', constants='A')
    ops.product('Q', 'A', 'R', when='p')
    ops.over_all('e', 'Q', AddOperator(), when='p')
    ops.over_all('g', 'R', MinOperator(), when='!p')
    return ops


def in_double():
    """Numbers of single precision, summed as the result is stored."""
    ops = Operations(shared='e', shapes={'e': ()}, datatype=Datatype.F32,
                     types={'e': Datatype.F64})
    ops.over_all('e', 'A', AddOperator())
    return ops


def boxed():
    """Rows that memory leaves out are zeros, and one of them the largest of
    numbers below zero."""
    ops = Operations(shared='e g', shapes={'e': (), 'g': ()},
                     temporaries='Q', stored={'A': ([0, 0], (N - 3, N))})
    ops.cellwise('Q', Op.MUL, 'A', 'A')
    ops.cellwise('Q', Op.MUL, 'Q', -1.0)
    ops.over_all('e', 'Q', MaxOperator())
    ops.over_all('g', 'A', AddOperator())
    return ops


def alike():
    """Three pairs that a loop over the statements could have made."""
    ops = Operations(shared='e f g', shapes={'e': (), 'f': (), 'g': ()},
                     temporaries='P Q S')
    for result, square, operand in zip('efg', 'PQS', 'ABC'):
        ops.cellwise(square, Op.MUL, operand, operand)
        ops.over_all(result, square, AddOperator())
    return ops


LISTS = [smallest, energy, by_columns, by_rows, matrix, cube, one_number,
         beside_rows, one_of_many, guarded, in_double, boxed, alike]


@pytest.mark.oracle
@pytest.mark.parametrize('arch,backend', TARGETS, ids='-'.join)
@pytest.mark.parametrize('make', LISTS, ids=lambda make: make.__name__)
def test_what_a_launch_leaves(make, arch, backend):
    """Five elements in one block, some of them one after the other."""
    races = []
    assert make().wrong(arch, races, batch=5, backend=backend) == {}
    assert not races


@pytest.mark.oracle
@pytest.mark.parametrize('arch,backend', TARGETS, ids='-'.join)
@pytest.mark.parametrize('make', LISTS, ids=lambda make: make.__name__)
def test_elements_that_the_launch_masks(make, arch, backend):
    assert make().wrong(arch, batch=5, masked=(1, 3), backend=backend) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('arch,backend', TARGETS, ids='-'.join)
@pytest.mark.parametrize('make', [energy, by_rows, by_columns],
                         ids=lambda make: make.__name__)
def test_blocks_beside_each_other(make, arch, backend):
    """Three blocks, the last of them without an element."""
    ops = make()
    _, mults = kernel_eval.launch_geometry(
        ops.build(arch, backend=backend).get_launcher())
    assert make().wrong(arch, batch=2 * mults, blocks=3,
                        backend=backend) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('arch,backend,lanes', [
    *((arch, backend, lanes)
      for arch, backend in (('sm_90', 'cuda'), ('gfx942', 'hip'))
      for lanes in (4, 8, 12, 16, 24, 32, 64)),
    ('pvc', 'oneapi', 24), ('sm_86', 'acpp', 48)])
def test_lanes_of_several_multiplications_in_a_wave(arch, backend, lanes):
    """And a multiplication over several waves, or over parts of two: those
    of a group take their trips together then, and one that is past the end
    of the batch computes what another does."""
    whole = [energy] if 32 % lanes == 0 or lanes % 32 == 0 else []
    for make in (by_rows, one_of_many, beside_rows, *whole):
        assert make().wrong(arch, batch=5, lanes_per_mult=lanes,
                            backend=backend) == {}, make


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_several_alike_are_no_loop_over_statements(arch):
    """What each lane holds of them is declared ahead of the batch loop."""
    assert alike().wrong(arch, batch=5, merge_variants=True,
                         merge_min_count=2) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('make', LISTS, ids=lambda make: make.__name__)
def test_the_kernels_that_other_batches_get(make):
    """On fewer lanes, or in fewer registers (`Generator._beside`)."""
    subject = Subject(make().descriptions, make().datatype, batch=5)
    assert subject.judged(subject.build('sm_90a', 'cuda')) == 'right'


@pytest.mark.parametrize('backend', ['cuda', 'hip', 'acpp', 'oneapi'])
@pytest.mark.parametrize('make', LISTS, ids=lambda make: make.__name__)
def test_a_host_compiler_takes_the_text(make, backend):
    arch = dict((b, a) for a, b in TARGETS)[backend]
    said = check_kernel(make().build(arch, backend=backend).get_kernel(),
                        backend, make.__name__)
    assert said.ok, said.errors()


@pytest.mark.parametrize('arch,backend', TARGETS, ids='-'.join)
def test_the_lanes_meet_once_a_launch(arch, backend):
    """Not once an element: behind the batch loop, whose end is that of the
    last line which names an element."""
    gen = energy().build(arch, backend=backend)
    text = gen.get_kernel()
    meet = [m.start() for m in re.finditer(
        r'tensorforge::reduceWave<|sycl::reduce_over_group\(', text)]
    kernels = len(re.findall(r'\n__global__ void|\ninline void kernel_',
                             '\n' + text))
    assert len(meet) == kernels
    behind = text[meet[-1]:]
    assert 'batchId' not in behind and 'for (' not in behind


def test_what_takes_a_number_to_memory():
    """A sum by the device's own addition, and the smallest by the header's
    loop: no device of NVIDIA has it for numbers with a point."""
    add, least = (make().build('sm_90a', multi_element='off')
                  for make in (energy, smallest))
    assert 'red.global.add.f64' in add.get_kernel()
    assert 'atomicUpdate' not in add.get_kernel()
    assert 'atomicUpdate' in least.get_kernel()
    for gen in (add, least):
        assert ('tensorforge_device/launch_reduction.h'
                in gen.get_helper_headers())


def test_it_asks_for_the_lanes_that_an_operation_on_each_number_does():
    """As many as one over the same rows, one for a number alone, and beside
    others as many as those have."""
    def lanes(ops, arch, backend):
        return kernel_eval.launch_geometry(
            ops.build(arch, backend=backend).get_launcher())[0]

    rows, one, product = (Operations(
        shapes={'x': (), 'y': ()}, temporaries='Q', constants='A')
        for _ in range(3))
    rows.cellwise('c', Op.COPY, 'a')
    one.cellwise('y', Op.COPY, 'x')
    product.product('Q', 'A', 'R')
    product.cellwise('S', Op.MUL, 'Q', 'Q')
    product.product('T', 'A', 'Q')
    for arch, backend in TARGETS:
        for make, other in ((smallest, rows), (one_number, one),
                            (beside_rows, rows), (energy, product)):
            assert lanes(make(), arch, backend) == lanes(
                other, arch, backend), (make, arch)


def test_the_form_of_several_elements_in_a_block_has_none():
    built = energy().build('sm_90a', multi_element='force').built
    assert built._element_group is None
    assert 'all the elements have a part in' in built._group_refusal


def test_the_narrower_type_does_not_sum():
    text = in_double().build('sm_90a').get_kernel()
    assert re.search(r'double r\d+\[1\]\{\};', text)
    assert 'red.global.add.f64' in text


WAVES = '''
__global__ void
__launch_bounds__({threads}, 1)
 kernel_waves(const double * m0, double * m1, size_t numElements0) {{
  double held = m0[threadIdx.x + blockDim.x * threadIdx.y];
  double all = tensorforge::reduceWave<tensorforge::ReductionOperation<double, tensorforge::Operation::Add>>(held);
  if (tensorforge::leadsWave()) {{
    tensorforge::atomicUpdate<tensorforge::ReductionOperation<double, tensorforge::Operation::Add>>(&m1[0], all);
  }}
}}
'''


@pytest.mark.parametrize('lanes,mults', [(16, 4), (24, 1), (8, 5), (24, 3)])
def test_a_wave_that_is_not_whole(lanes, mults):
    """The oracle's words for `launch_reduction.h`: each of its lanes takes
    its own to memory."""
    count = lanes * mults
    after = kernel_eval.evaluate_wave(
        WAVES.format(threads=count), lanes, mults=mults, block=True, wave=32,
        preset={'m0': [1.0 + lane for lane in range(count)], 'm1': [0.5]})
    assert after['m1', 0] == 0.5 + count * (count + 1) / 2


# -- what is no such result ------------------------------------------------ #

def _described(change, **more):
    ops = Operations(**{'shared': 'e', 'shapes': {'e': ()}, **more})
    change(ops)
    return ops


def test_nothing_else_names_the_result():
    def twice(ops):
        ops.over_all('e', 'a', AddOperator())
        ops.over_all('e', 'b', AddOperator())

    def read(ops):
        ops.over_all('e', 'a', AddOperator())
        ops.cellwise('c', Op.COPY, 'e')

    def itself(ops):
        ops.over_all('e', 'e', AddOperator())

    for change in (twice, read, itself):
        ops = _described(change, shapes={'e': (), 'c': ()})
        with pytest.raises(NotImplementedError, match='names the result'):
            ops.build('sm_90a')


def test_a_loop_that_cells_leave_has_none():
    ops = Operations(shared='e', by_cells='stop', temporaries='q', shapes={
        'e': (), 'stop': (N,)})
    with ops.repeated('stop', 5):
        ops.cellwise('q', Op.MUL, 'q', 0.5)
        ops.over_all('e', 'q', MinOperator())
        ops.cellwise('stop', Op.LT, 'q', 1.0)
    with pytest.raises(NotImplementedError, match='in a loop, which each'):
        ops.build('sm_90a')


@pytest.mark.parametrize('of,into', [
    (Datatype.F64, Datatype.I32), (Datatype.I32, Datatype.F64),
    (Datatype.I32, Datatype.I8)])
def test_a_result_of_another_kind(of, into):
    ops = Operations(shared='e', shapes={'e': ()},
                     types={'a': of, 'e': into})
    ops.over_all('e', 'a', AddOperator())
    with pytest.raises(NotImplementedError, match='a number with a point'):
        ops.build('sm_90a')


def test_integers():
    """A sum of theirs, and what 32 bits hold of the smallest."""
    for operator, into in ((AddOperator(), Datatype.I64),
                           (MinOperator(), Datatype.I32)):
        ops = Operations(shared='e', shapes={'e': ()},
                         types={'a': Datatype.I32, 'e': into},
                         choices={'a': 9})
        ops.shapes['a'] = (N,)
        ops.over_all('e', 'a', operator)
        assert ops.wrong('sm_90a', batch=5) == {}


def test_the_explicit_vector_is_no_sub_group():
    with pytest.raises(NotImplementedError, match='explicit vector'):
        smallest().build('pvc', backend='esimd')


def test_what_the_description_refuses():
    ops = Operations(shared='e s', shapes=dict.fromkeys('exst', ()),
                     temporaries='s t', constants='k',
                     numbers={'k': np.ones(N)})
    e, a, s, t, x, k = (ops._view(name) for name in 'eastxk')
    with pytest.raises(NotImplementedError, match='a sum, a minimum or'):
        BatchReductionDescr(e, a, [0], MulOperator())
    for own, of, dims in ((s, a, [0]), (t, a, [0]), (x, a, [0]), (k, a, [])):
        with pytest.raises(NotImplementedError, match='one for all elements'):
            BatchReductionDescr(own, of, dims, AddOperator())
    with pytest.raises(InternalError, match='without the axes'):
        BatchReductionDescr(e, a, [], AddOperator())
    for axes in ([1], [0, 0]):
        with pytest.raises(InternalError, match=r'axes \['):
            BatchReductionDescr(e, a, axes, AddOperator())


@pytest.mark.gpu
@pytest.mark.parametrize('batch', [3, 1000])
@pytest.mark.parametrize('make', LISTS, ids=lambda make: make.__name__)
def test_on_a_device(make, batch, target, cache_root, tensorforge_include):
    ops = make()
    subject = Subject(ops.descriptions, ops.datatype, batch=batch)
    verdict = subject.on_device(subject.build(target.arch, target.backend),
                                target, cache_root, tensorforge_include)
    assert verdict.right, verdict

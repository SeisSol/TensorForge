# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A sum with a term that stores nothing: `t = x + 0.0 * y`.

yateto (824455b) sends `0.0 * y` as a temporary whose box is empty -- its
pattern has no nonzero -- and the sum as the first term assigned and the
next one added on.  Adding the empty one on ran a multilinear over an empty
range, and its accumulator had no slots: `float ir5[0]{}`, which nvcc
refuses in device code ("zero-sized variable is not allowed").  SeisSol's
LSW friction kernel ran into it summing its stress sources from `0.0 * X`.
An operand that stores nothing is zero everywhere, so the term adds nothing
(`legalize._adds_zero`); an assignment of one keeps writing the zeros its
destination is promised.
"""

from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pytest

from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.legalize import legalize
from tensorforge.reference import kernel_eval

N = 8
SEED = 3


def tensor(name, sizes=N, temporary=False):
    """A rank-1 tensor of N entries, addressed by a stride per element; a
    `sizes` of 0 is a box with nothing in it."""
    return {'name': name, 'addressing': 'n*N+o&', 'residence': 'memory',
            'datatype': 'f32',
            'storage': {'shape': [N], 'type': 'bbox', 'start': [0],
                        'sizes': [sizes]},
            'values': None, 'alignment': 0,
            'flags': {'temporary': temporary, 'constant': False}}


def number(name, value):
    return {'name': name, 'addressing': '', 'residence': 'argument',
            'datatype': 'f32', 'storage': {'shape': [], 'type': 'full'},
            'alignment': 0,
            'values': {'kind': 'entries', 'data': [[[], value]]},
            'flags': {'temporary': False, 'constant': True}}


def ref(name, box=True):
    """An occurrence over the whole of a tensor -- or, `box` False, over the
    box its pattern gives, which yateto states as null where the pattern has
    no nonzero."""
    return {'name': name, 'indices': ['a'],
            'bbox': [[0], [N]] if box else None, 'offset': [0],
            'offset_from': None, 'sliced': False}


def scale(name):
    return {'name': name, 'indices': [], 'bbox': None, 'offset': None,
            'offset_from': None, 'sliced': False}


def copy(result, arg, factor='_one', add=False, result_box=True,
         arg_box=True):
    return {'type': 'multilinear', 'result': ref(result, result_box),
            'args': [ref(arg, arg_box)], 'condition': [],
            'permute': [[0]], 'target': [[0]],
            'linear': {'alpha': scale(factor), 'add': [0] if add else False}}


def described(onto_output=False):
    """`t = x + 0.0 * y; out = t`, as yateto 824455b sends it -- or, with
    `onto_output`, the empty term added straight onto the output."""
    tensors = [tensor('_tmp0', sizes=0, temporary=True), tensor('y'),
               number('_zero', 0.0), tensor('x'), number('_one', 1.0),
               tensor('out')]
    operations = [copy('_tmp0', 'y', factor='_zero', result_box=False)]
    if onto_output:
        operations += [copy('out', 'x'),
                       copy('out', '_tmp0', add=True, arg_box=False)]
    else:
        tensors.append(tensor('t', temporary=True))
        operations += [copy('t', 'x'),
                       copy('t', '_tmp0', add=True, arg_box=False),
                       copy('out', 't')]
    return {'version': 7, 'tensors': tensors, 'operations': operations}


def read(description):
    return DescriptionReader(None, {}).read(description)[0]


def generated(descrs, arch='sm_86', backend='cuda'):
    generator = Generator(descrs, Context(arch=arch, backend=backend,
                                          fp_type=Datatype.F32))
    with contextlib.redirect_stdout(io.StringIO()):
        generator.generate()
    return generator


def empty(view):
    return any(int(size) == 0 for size in view.bbox.sizes())


@pytest.mark.parametrize('onto_output', [False, True])
def test_the_empty_term_is_dropped(onto_output):
    """What the reader hands on -- legalized (`DescriptionReader.read`) --
    adds nothing that stores nothing, and still assigns the other term."""
    descrs = read(described(onto_output))
    assert not any(isinstance(d, MultilinearDescr) and d.add
                   and any(empty(op) for op in d.ops) for d in descrs)
    target = 'out' if onto_output else 't'
    assert any(isinstance(d, MultilinearDescr) and not d.add
               and d.dest.tensor.alias == target
               and [op.tensor.alias for op in d.ops] == ['x'] for d in descrs)
    # and legalizing again changes nothing
    assert len(legalize(list(descrs))) == len(descrs)


@pytest.mark.parametrize('onto_output', [False, True])
@pytest.mark.parametrize('backend,arch', [('cuda', 'sm_86'),
                                          ('cuda', 'sm_100a'),
                                          ('hip', 'gfx942')])
def test_no_register_array_without_slots(onto_output, backend, arch):
    kernel = generated(read(described(onto_output)), arch, backend).get_kernel()
    assert not re.search(r'\b\w+\s*\[\s*0\s*\]\s*\{\s*\}', kernel), \
        re.findall(r'.*\[\s*0\s*\]\s*\{\s*\}.*', kernel)


@pytest.mark.parametrize('onto_output', [False, True])
def test_the_sum_is_the_other_term(onto_output):
    """`out` is `x`, the zeros adding nothing, through the host oracle."""
    descrs = read(described(onto_output))
    generator = generated(descrs)
    by_alias = {}
    for d in descrs:
        for view in d.matrix_list():
            t = getattr(view, 'tensor', None)
            if t is not None:
                by_alias.setdefault(t.alias, t)
    lanes, mults = kernel_eval.launch_geometry(generator.get_launcher())
    mem = kernel_eval.evaluate_wave(generator.get_kernel(), lanes, seed=SEED,
                                    globals_only=True, mults=mults)
    seed = kernel_eval.Slot(SEED)
    want = np.array([seed.read(by_alias['x'].name, i) for i in range(N)])
    got = np.array([mem.get((by_alias['out'].name, i), np.nan)
                    for i in range(N)])
    assert np.allclose(got, want)


def assigned():
    """`out = 0.0 * y`, as yateto 824455b sends it: the product into a
    temporary that stores nothing, and that temporary assigned to `out`."""
    tensors = [tensor('_tmp0', sizes=0, temporary=True), tensor('y'),
               number('_zero', 0.0), number('_one', 1.0), tensor('out')]
    operations = [copy('_tmp0', 'y', factor='_zero', result_box=False),
                  copy('out', '_tmp0', arg_box=False)]
    return {'version': 7, 'tensors': tensors, 'operations': operations}


def test_an_assignment_of_what_stores_nothing_writes_zeros():
    """Only an accumulation adds nothing: an assignment of an operand that
    stores nothing is kept, and writes the zeros it promises `out`."""
    descrs = read(assigned())
    assert any(isinstance(d, MultilinearDescr) and not d.add
               and d.dest.tensor.alias == 'out' for d in descrs)
    generator = generated(descrs)
    out = next(d.dest.tensor for d in descrs
               if isinstance(d, MultilinearDescr)
               and d.dest.tensor.alias == 'out')
    lanes, mults = kernel_eval.launch_geometry(generator.get_launcher())
    mem = kernel_eval.evaluate_wave(generator.get_kernel(), lanes, seed=SEED,
                                    globals_only=True, mults=mults)
    got = np.array([mem.get((out.name, i), np.nan) for i in range(N)])
    assert np.array_equal(got, np.zeros(N))

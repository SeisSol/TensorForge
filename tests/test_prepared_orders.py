# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operator is stored in the order of a matrix path only where that path
computes the whole product with it.

What the batch shares is laid out for the arrangement the plan names -- k-quads
for CDNA's lane-batched MFMA, whole fragments for NVIDIA's `mma.sync` -- long
before there is a body (`MultilinearInstruction._offer_order`).  Such an order
counts the rows along the operand's first axis, and an operand read transposed
has the steps there: `Z[i,j] = B[k,i] Y[k,j]` read the slots of another
element.

And what those paths decline the nest computes, which reads by row and column.
Two ways led there:

* a second operand that carries the lead index too, `c[i] = A[i,k] B[i,k]`,
  which no matrix path reads.  The nest read `A` out of the fragments, and
  every value was wrong: on CDNA at its defaults, on NVIDIA with
  `tensor_cores`.  On Intel's DPAS it read halves of the values.
* a contraction of one step that leaves a column over beside whole blocks of
  the MFMA.  The DPP chain takes that column and has nothing to spread, so it
  hands the product back, and the generator refused the kernel: SeisSol's
  `derivativeTaylorExpansion` in single precision, on CDNA.

Either is asked before the order is offered (`_reads_prepared`), and a nest
that meets such an order all the same is an error (`_check_read_by_coordinate`),
not a kernel with other numbers.
"""

from __future__ import annotations

import json

import pytest

from harness.subject import Subject
from tensorforge.backend.instructions.compute.multilinear import \
    MultilinearInstruction
from tensorforge.backend.instructions.compute.primitives.amd import tiling
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError

CDNA = ('gfx90a', 'gfx942', 'gfx950')
NVIDIA = ('sm_80', 'sm_90a', 'sm_100a', 'sm_120')
#: Where a matrix path reads an order of its own, and what asks for it.
ORDERED = ([pytest.param(arch, 'hip', {}, id=arch) for arch in CDNA]
           + [pytest.param(arch, 'cuda', {'tensor_cores': True}, id=arch)
              for arch in NVIDIA])


def _tensor(name, shape, values=None):
    """`A`, which the batch shares, or a tensor every element has."""
    shared = name == 'A'
    return {'name': name, 'addressing': '&' if shared else 'n&+o&',
            'residence': 'memory', 'datatype': 'f32',
            'storage': {'shape': list(shape), 'type': 'bbox',
                        'start': [0] * len(shape), 'sizes': list(shape)},
            'values': values, 'alignment': 0,
            'flags': {'temporary': False, 'constant': shared}}


def _ref(name, indices, shape, first=None):
    lower = [0] * len(shape) if first is None else list(first)
    return {'name': name, 'indices': list(indices),
            'bbox': [lower, list(shape)], 'offset': [0] * len(shape),
            'offset_from': None, 'sliced': False}


def _sum_over_k(result, b, extents, first=0, values=None,
                datatype=Datatype.F32, a='ik'):
    """`result = sum over k >= first of A b`, an operand given by its
    indices: `_sum_over_k('ij', 'kj', ...)` is a product of matrices."""
    def shape(indices):
        return [extents[i] for i in indices]

    def place(indices):
        return [-1 if i == 'k' else result.index(i) for i in indices]

    def start(indices):
        return [first if i == 'k' else 0 for i in indices]
    return Subject({
        'version': 7,
        'tensors': [_tensor('A', shape(a), values), _tensor('B', shape(b)),
                    _tensor('C', shape(result))],
        'operations': [{
            'type': 'multilinear', 'result': _ref('C', result, shape(result)),
            'args': [_ref('A', a, shape(a), start(a)),
                     _ref('B', b, shape(b), start(b))],
            'condition': [], 'permute': [[0, 1], list(range(len(b)))],
            'target': [place(a), place(b)],
            'linear': {'alpha': None, 'add': False}}]}, datatype)


def _operand(gen, alias='A'):
    """What the kernel's own comment says of an operand."""
    said = next(line for line in gen.get_kernel().split('\n')
                if 'tensorforge-meta:' in line)
    operands = json.loads(said.split('tensorforge-meta:', 1)[1])['operands']
    return next(op for op in operands if op['alias'] == alias)


@pytest.mark.parametrize('rows, steps, asked', [
    (32, 32, {}), (56, 56, {}), (32, 20, {'prepare_operands': True}),
    (20, 56, {'prepare_operands': True})])
@pytest.mark.parametrize('arch, backend, options', ORDERED)
def test_an_operator_read_transposed(arch, backend, options, rows, steps,
                                     asked):
    """`C[i,j] = A[k,i] B[k,j]`.  An operator is stored in an order where the
    product reads the whole of it, as one with as many rows as steps looks
    transposed too, or where the caller asks for it.  NVIDIA's matrix core
    multiplies halves, which gives the accuracy of single precision."""
    subject = _sum_over_k('ij', 'kj', {'i': rows, 'k': steps, 'j': 9}, a='ki')
    gen = subject.build(arch, backend, **options, **asked)
    said = subject.on_host(gen)
    assert said.worst < (1e-6 if options else 1e-12) and not said.races, said
    assert not _operand(gen)['ordered']


@pytest.mark.parametrize('columns', [False, True], ids=['vector', 'columns'])
@pytest.mark.parametrize('arch, backend, options', ORDERED)
def test_a_second_operand_with_the_lead_index(arch, backend, options, columns):
    """`c[i] = A[i,k] B[i,k]`, and the same with a column beside it."""
    subject = _sum_over_k('ij' if columns else 'i', 'ikj' if columns else 'ik',
                          {'i': 32, 'k': 20, 'j': 9})
    gen = subject.build(arch, backend, **options)
    assert subject.judged(gen) == 'right'
    assert not _operand(gen)['ordered']


@pytest.mark.parametrize('backend, options, ordered', [
    pytest.param('esimd', {'lanes_per_mult': 16, 'tensor_cores': True,
                           'enable_move_loads': False}, True, id='esimd'),
    pytest.param('oneapi', {'sycl_dpas': True}, False, id='spmd')])
def test_the_halves_of_dpas_are_for_dpas(backend, options, ordered):
    """DPAS multiplies the two TF32 halves of a value, and an operator it
    reads is stored as them: slot-major under the explicit vector, which the
    nest reads as well, but whole values, and in tiles otherwise."""
    extents = {'i': 32, 'k': 24, 'j': 9}
    product = _sum_over_k('ij', 'kj', extents).build('pvc', backend,
                                                     **options)
    assert _operand(product)['parts'] == 2
    beside = _operand(_sum_over_k('ij', 'ikj', extents).build(
        'pvc', backend, **options))
    assert (beside['parts'], beside['ordered']) == (1, ordered)


@pytest.mark.parametrize('columns', [1, 5, 9])
@pytest.mark.parametrize('rows', [20, 56])
@pytest.mark.parametrize('arch', CDNA)
def test_one_step_that_leaves_a_column_over(arch, rows, columns):
    """`C[i,j] = A[i,0] B[0,j]`, one column more than whole blocks of four."""
    subject = _sum_over_k('ij', 'kj', {'i': rows, 'k': 1, 'j': columns})
    gen = subject.build(arch, 'hip')
    assert subject.judged(gen) == 'right'
    assert not _operand(gen)['ordered']


@pytest.mark.parametrize('steps, columns', [(1, 8), (2, 9), (35, 9)])
@pytest.mark.parametrize('arch', CDNA)
def test_quads_where_the_paths_take_every_column(arch, steps, columns):
    """Eight columns of one step are two blocks of the MFMA, and over two
    steps the chain has something to spread: `A` stays in k-quads, and the
    ninth column is read out of them."""
    subject = _sum_over_k('ij', 'kj', {'i': 56, 'k': steps, 'j': columns})
    gen = subject.build(arch, 'hip')
    assert _operand(gen)['ordered']
    assert 'mfma_f32' in gen.get_kernel()
    assert subject.judged(gen) == 'right'


@pytest.mark.parametrize('arch', NVIDIA)
def test_fragments_where_the_matrix_core_reads_them(arch):
    gen = _sum_over_k('ij', 'kj', {'i': 56, 'k': 35, 'j': 9}).build(
        arch, 'cuda', tensor_cores=True)
    assert _operand(gen)['ordered'] and 'mma' in gen.get_kernel()


@pytest.mark.parametrize('first, parts', [(1, 1), (2, 1), (4, 3)])
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942'])
def test_an_operator_is_split_where_the_emulated_tile_starts_on_a_quad(
        monkeypatch, arch, first, parts):
    """The emulated tile multiplies quads of the three BF16 terms, and
    declines a window that starts inside a quad of the second operand: that
    one goes to the direct tile, which multiplies the floats."""
    monkeypatch.setattr(tiling, 'EMULATION', True)
    entries = [[[i, k], 1.0 + i + 56 * k] for k in range(first, 16)
               for i in range(56)]
    subject = _sum_over_k('ij', 'kj', {'i': 56, 'k': 16, 'j': 8}, first,
                          {'kind': 'entries', 'data': entries})
    gen = subject.build(arch, 'hip')
    assert _operand(gen)['parts'] == parts
    if parts == 1:
        assert subject.judged(gen) == 'right'


@pytest.mark.parametrize('arch, backend, options', ORDERED)
def test_the_nest_takes_no_order_of_a_matrix_path(monkeypatch, arch, backend,
                                                  options):
    """Offered to a product the nest computes, an order is found there."""
    monkeypatch.setattr(MultilinearInstruction, '_reads_prepared',
                        lambda self, module: True)
    with pytest.raises(InternalError, match='only a matrix path reads'):
        _sum_over_k('i', 'ik', {'i': 32, 'k': 20}).build(arch, backend,
                                                         **options)

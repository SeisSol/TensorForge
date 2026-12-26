# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A fold over an operand that stores less than its index range.

An operand's box says where it can be non-zero.  A sum may stop there.  A
maximum, a minimum and a product may not: the largest of three negative
numbers and a zero is zero.  So `ReductionDescr` says whether the box leaves
out entries along the reduced axes, and the kernel folds one zero for all of
them, starting from it.
"""

from __future__ import annotations

import pytest

from small_lists import N, Operations
from test_ternary import ref, tensor

from tensorforge.analysis.antiunify import Mismatch, anti_unify, rebuild
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import (AndOperator, MaxOperator,
                                          MinOperator, MulOperator)
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.descriptions import ReductionDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.legalize import legalize
from tensorforge.generators.stacking import stack

#: Rows or columns of `A` that memory holds, by the axis they are of: the
#: first two, the last three, and all of them.
HELD = [(0, 2), (5, N), (0, N)]


def _box(axis, held):
    """`A` whole but for `axis`, of which `held` is stored."""
    lower, upper = [0, 0], [N, N]
    lower[axis], upper[axis] = held
    return lower, upper


def _view(lower, upper, datatype=Datatype.F32, **more):
    """Those entries of a matrix that is stored whole."""
    return SubTensor(Tensor([N, N], Addressing.STRIDED,
                            BoundingBox([0, 0], [N, N]), alias='A',
                            datatype=datatype),
                     BoundingBox(list(lower), list(upper)), **more)


def _into(*sizes, datatype=Datatype.F32):
    return SubTensor(Tensor(list(sizes), Addressing.STRIDED,
                            BoundingBox([0] * len(sizes), list(sizes)),
                            alias='x', datatype=datatype))


@pytest.mark.parametrize('held', HELD)
@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('operator', [MaxOperator, MinOperator, MulOperator])
@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_the_zeros_an_operand_leaves_out_take_part(arch, operator, axis,
                                                   held):
    """Over the lanes and over the columns, against NumPy, which folds the
    whole matrix.  Of the lanes only so many meet as hold a row: with two or
    four of them no lane is left to bring the zero."""
    ops = Operations(stored={'A': _box(axis, held)})
    ops.folded('x', 'A', axis, operator())
    assert ops.descriptions[0].zeros == (held != (0, N))
    assert not ops.wrong(arch)


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('operator', [MaxOperator, MinOperator, MulOperator])
def test_a_fold_to_one_number(operator, axis):
    """Every lane folds its row over the columns, and the lanes meet."""
    ops = Operations(shapes={'x': ()}, stored={'A': _box(axis, (0, 2))})
    ops.folded('x', 'A', (0, 1), operator())
    assert not ops.wrong()


@pytest.mark.parametrize('held', HELD)
@pytest.mark.parametrize('axis,start', [
    (0, 'sycl::fmax(double(0.0), '), (1, '_acc0 = 0.0;')])
def test_the_text_for_intel_starts_from_the_zero(axis, start, held):
    """Read, as the evaluator knows no SYCL."""
    ops = Operations(stored={'A': _box(axis, held)})
    ops.folded('x', 'A', axis, MaxOperator())
    text = ops.build('pvc', 'oneapi').get_kernel()
    assert (start in text) == (held != (0, N))


@pytest.mark.parametrize('held', HELD)
def test_all_of_a_box_that_leaves_something_out_is_false(held):
    """What is folded in whole numbers starts from the whole number."""
    var = _view(*_box(1, held), datatype=Datatype.BOOL)
    into = _into(N, datatype=Datatype.BOOL)
    generator = Generator([ReductionDescr(into, var, [1], AndOperator())],
                          Context(arch='sm_90', backend='cuda',
                                  fp_type=Datatype.F64))
    generator.generate()
    assert ('_acc0 = 0_i32;' in generator.get_kernel()) == (held != (0, N))


@pytest.mark.parametrize('axis', [0, 1])
def test_a_fold_that_adds_on_takes_them_too(axis):
    """The fold goes to a scratch, which a second operation adds on
    (`legalize`): the scratch's fold is the one with the zero."""
    ops = Operations(stored={'A': _box(axis, (0, 2))})
    ops.folded('x', 'A', axis, MaxOperator(), add=True)
    assert not ops.wrong()


@pytest.mark.parametrize('lower,upper,more,zeros', [
    ((0, 0), (N, N), {}, False),
    ((0, 0), (N, 5), {}, True),
    ((0, 3), (N, N), {}, True),
    # Of a slice what lies ahead of its box, and nothing behind it.
    ((0, 0), (N, 5), {'offset': [0, 2]}, False),
    ((0, 0), (N, 5), {'sliced': True}, False),
    ((0, 1), (N, 5), {'offset': [0, 2]}, True),
    # Rows the fold keeps are none of its zeros.
    ((0, 0), (5, N), {}, False)])
def test_what_the_views_say(lower, upper, more, zeros):
    var = _view(lower, upper, **more)
    descr = ReductionDescr(_into(upper[0] - lower[0]), var, [1],
                           MaxOperator())
    assert descr.zeros is zeros
    assert descr.to_dict().get('zeros', False) is zeros


@pytest.mark.parametrize('stated', [True, False])
def test_what_a_frontend_states_is_kept(stated):
    """By everything that states the operation anew, and for views that would
    say otherwise themselves."""
    def fold(zeros=stated, **more):
        return ReductionDescr(_into(N), _view((0, 0), (N, N if stated else 5)),
                              [1], MaxOperator(), zeros=zeros, **more)

    first, _ = legalize([fold(add=True)])
    alone, = stack([fold()], 2)
    again = rebuild(fold(), [_into(N), fold().var])
    assert [d.zeros for d in (fold(), first, alone, again)] == [stated] * 4
    assert not isinstance(anti_unify([[fold()], [fold()]]), Mismatch)
    assert isinstance(anti_unify([[fold()], [fold(not stated)]]), Mismatch)


def _described(shape, stored, box, kept, reduced, **more):
    """What the reader makes of `x = max(A)` over the axes `reduced`."""
    arg = ref('A', 'ij', shape)
    arg.update(bbox=[list(b) for b in box], **{
        k: v for k, v in more.items() if k != 'extents'})
    source = tensor('A', shape)
    source['storage'].update(start=list(stored[0]), sizes=[
        hi - lo for lo, hi in zip(*stored)])
    size = [hi - lo for lo, hi in zip(*box)]['ij'.index(kept)]
    operation = {
        'type': 'reduction', 'result': ref('x', kept, (size,)),
        'args': [arg], 'condition': [],
        'linear': {'alpha': None, 'add': False}, 'optype': 'Max',
        **({'extents': more['extents']} if 'extents' in more else {})}
    (descr,), _ = DescriptionReader(None, {}).read(
        {'version': 7, 'tensors': [source, tensor('x', (size,))],
         'operations': [operation]})
    assert descr.dims == ['ij'.index(i) for i in reduced]
    return descr.zeros


def test_what_a_description_says():
    """The columns by the shape; the rows by it only where the storage ends
    ahead of it, as one that ends with it may end in padding."""
    whole = ((0, 0), (8, 6))
    assert not _described((8, 6), whole, whole, 'i', 'j')
    assert _described((8, 6), ((0, 0), (8, 4)), ((0, 0), (8, 4)), 'i', 'j')
    # Stored whole, and known to be zero from its fifth column on.
    assert _described((8, 6), whole, ((0, 0), (8, 4)), 'i', 'j')
    assert _described((8, 6), whole, ((0, 1), (8, 6)), 'i', 'j')
    # The rows: stored to the fifth of eight; stored to the last one stated,
    # of which the last three are padding or zero; and from the second on.
    assert _described((8, 6), ((0, 0), (5, 6)), ((0, 0), (5, 6)), 'j', 'i')
    assert not _described((8, 6), whole, ((0, 0), (5, 6)), 'j', 'i')
    assert _described((8, 6), whole, ((1, 0), (5, 6)), 'j', 'i')
    # A slice of four columns.
    assert not _described((8, 6), whole, ((0, 0), (8, 4)), 'i', 'j',
                          offset=[0, 1], sliced=True)


@pytest.mark.parametrize('kept,reduced,extents,zeros', [
    ('j', 'i', [5, 6], False), ('j', 'i', [8, 6], True),
    ('i', 'j', [5, 6], False), ('i', 'j', [5, 7], True)])
def test_the_extents_a_description_states_decide(kept, reduced, extents,
                                                 zeros):
    """Of a slice as well, and of rows that may be padding."""
    box = ((0, 0), (5, 6))
    for more in ({}, {'offset': [0, 0], 'sliced': True}):
        assert _described((8, 8), ((0, 0), (8, 8)), box, kept, reduced,
                          extents=extents, **more) is zeros

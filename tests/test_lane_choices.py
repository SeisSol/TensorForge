# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What only some lanes read is no branch under SYCL on Intel.

A lane reads its entry of an operand stored by its nonzeros, or takes the zero
that is not stored.  As a branch with a value in both arms IGC computes that
wrong before release 2.34 (`Options.split_predicated_load`), and SeisSol's
`faceDerivatives` had wrong rows on the Max 1550.  So every lane reads, the
ones without an entry the first number of the storage, and the value is chosen
afterwards.

Checked on kernels as small as they get, and on those the other places in
the generator write that had such a branch: the text, by a reader that knows
nothing of the generator (`crosslane_text.chosen`); the numbers, on the host
oracle; and there that no lane reads outside of what is stored, neither ahead
of it nor behind it.
"""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest

import sycl_oracle
import test_multi_element as groups
from crosslane_text import chosen
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import AddOperator
from tensorforge.common.options import Options
from tensorforge.generators.descriptions import (MultilinearDescr,
                                                 ReductionDescr)
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval
from test_image_lanes import _setting_the_lanes

F64 = Datatype.F64
#: Columns of the result.
WIDTH = 3


def _operator(shape, *entries, addressing=Addressing.NONE, box=False):
    """`S`, stored by its nonzeros: rows `first` to `end - 1` of a column for
    each `(first, end, column)`.  `box`: described over the rows and columns
    that have some, as SeisSol does, and not over all."""
    mask = np.zeros(shape, dtype=bool, order='F')
    for first, end, *column in entries:
        mask[(slice(first, end), *column)] = True
    held = np.argwhere(mask)
    return Tensor(list(shape), addressing,
                  BoundingBox([int(i) for i in held.min(axis=0)],
                              [int(i) + 1 for i in held.max(axis=0)])
                  if box else None,
                  alias='S', datatype=F64, spp=MaskSPP(mask))


def _own(shape, alias):
    return Tensor(list(shape), Addressing.STRIDED, alias=alias, datatype=F64)


def _product(operator, rows=None):
    """`C[i,j] = S[i,k] B[k,j]`, over all of the operator's rows or the
    window `rows` of them."""
    height, columns = map(int, operator.shape)
    first, end = rows or (0, height)
    return [MultilinearDescr(
        SubTensor(_own([height, WIDTH], 'C'),
                  BoundingBox([first, 0], [end, WIDTH])),
        [SubTensor(operator, BoundingBox([first, 0], [end, columns])),
         SubTensor(_own([columns, WIDTH], 'B'))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])]


#: Kernels with an entry a lane may not have where all lanes read theirs, or
#: with none in the lane's row.
KERNELS = {
    # Lane 0 has no entry in the first column, and counts three ahead of the
    # storage for it; its entry in the second is a number of cells further.
    'two entries': lambda: _product(_operator(
        (16, 2), (3, 5, 0), (0, 2, 1))),
    # Two runs of one column in the lanes: what the second does not hold is
    # what the first gave.
    'two runs': lambda: _product(_operator(
        (16, 1), (1, 4, 0), (9, 13, 0))),
    'three rounds': lambda: _product(_operator(
        (41, 4), (2, 5, 0), (30, 41, 0), (0, 1, 1), (18, 19, 1), (40, 41, 2),
        (7, 26, 3))),
    # What is stored begins at row 9 and column 1.
    'late box': lambda: _product(_operator(
        (41, 4), (9, 12, 1), (20, 34, 2), (11, 38, 3), box=True)),
    'window': lambda: _product(_operator(
        (41, 3), (0, 3, 0), (14, 29, 1), (6, 9, 2), (33, 41, 2)), (5, 37)),
    # An element's own numbers, as SeisSol's flux and star matrices.
    'one an element': lambda: _product(_operator(
        (16, 3), (4, 6, 0), (0, 3, 1), (13, 16, 2),
        addressing=Addressing.STRIDED)),
}


def _built(descrs, backend='oneapi', arch='pvc', **options):
    gen = Generator(descrs, Context(arch=arch, backend=backend, fp_type=F64,
                                    options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen


def _watched(monkeypatch, unwritten=False):
    """What the oracle's lanes read from here on: the cells of each buffer,
    or those of them that nothing had been written to."""
    read, seen = kernel_eval.Slot.read, {}

    def watching(self, base, idx):
        if not unwritten or (base, int(idx)) not in self.data:
            seen.setdefault(base, set()).add(int(idx))
        return read(self, base, idx)
    monkeypatch.setattr(kernel_eval.Slot, 'read', watching)
    return seen


def _checked(make, gen, monkeypatch):
    """The numbers of `gen`, and which cells of `S` its lanes read: all that
    are stored, and no others."""
    operator, = {op.tensor for d in gen.descr_list for op in d.ops
                 if op is not None and op.tensor.alias == 'S'}
    seen = _watched(monkeypatch)
    races = []
    worst = sycl_oracle.deviations(make(), gen, races=races)
    assert max(worst.values()) < 1e-13, worst
    assert not races, races[0]
    assert seen[operator.name] <= set(range(operator.storage_volume()))


@pytest.mark.parametrize('kernel', KERNELS)
def test_an_entry_a_lane_may_not_have_is_chosen(kernel, monkeypatch):
    make = KERNELS[kernel]
    gen = _built(make())
    assert chosen(gen.get_kernel()) == []
    _checked(make, gen, monkeypatch)
    # and it is a branch where the option asks for none of this
    branches = _built(make(), split_predicated_load=False)
    assert chosen(branches.get_kernel())
    _checked(make, branches, monkeypatch)


# -- the other places that had such a branch ------------------------------------ #

def _run(gen, elements=1):
    """What the kernel leaves, on the host oracle, and a reader of what was
    there before."""
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    after = kernel_eval.evaluate_wave(
        sycl_oracle.restated(gen.get_kernel(), lanes), lanes, seed=5,
        globals_only=True, mults=mults, elements=elements)
    return after, kernel_eval.Slot(5).read


@pytest.mark.parametrize('rows', [40, 33, 7])
def test_the_last_round_of_a_reduction_is_chosen(rows, monkeypatch):
    """`c[j]`, the sum of a column of `rows`: the lanes past the last row add
    a zero, and read what is theirs to read, the first."""
    a, c = _own([rows, 5], 'A'), _own([5], 'C')
    gen = _built([ReductionDescr(SubTensor(c), SubTensor(a), [0],
                                 AddOperator())])
    assert chosen(gen.get_kernel()) == []
    seen = _watched(monkeypatch)
    after, before = _run(gen)
    want = [sum(before(a.name, i + rows * j) for i in range(rows))
            for j in range(5)]
    assert np.allclose([after[c.name, j] for j in range(5)], want, rtol=1e-13)
    assert seen[a.name] == set(range(rows * 5))


def _short(order, precision):
    """`window` with the operator of the product that is cut stored over that
    product's rows alone."""
    d = json.loads(json.dumps(groups.DESCRIPTIONS['window'](order, precision)))
    operator = next(t for t in d['tensors'] if t['name'] == 'kDivM(0)')
    rows = operator['storage']['sizes'][0] = 39
    operator['values']['data'] = [
        entry for entry in operator['values']['data'] if entry[0][0] < rows]
    return d


@pytest.mark.parametrize('shape, order, options', [
    # a lane whose row has fewer terms than the longest of the round
    ('volume', 4, {}), ('sparse-star', 4, {}), ('window', 6, {}),
    # a lane whose output lies outside of a product's rows
    ('volume', 4, {'skip_known_zeros': False}),
    ('window', 6, {'skip_known_zeros': False}),
    ('short', 6, {'skip_known_zeros': False})])
def test_the_products_of_several_elements_a_group(shape, order, options,
                                                  monkeypatch):
    """The form with an element a sub-group, where it is asked for by hand."""
    options = {'multi_element': 'force', 'multi_element_fma': 'warp',
               **options}
    monkeypatch.setitem(groups.DESCRIPTIONS, 'short', _short)
    descrs = groups._descrs(shape, order, 'd')
    gen = groups._generate(descrs, groups._pvc('d', **options))
    assert gen.built._element_group is not None
    assert chosen(gen.get_kernel()) == []
    evaluate = kernel_eval.evaluate_wave
    monkeypatch.setattr(kernel_eval, 'evaluate_wave',
                        lambda src, lanes, **kw: evaluate(
                            sycl_oracle.restated(src, lanes), lanes, **kw))
    seen = _watched(monkeypatch)
    stale = _watched(monkeypatch, unwritten=True)
    tensors, inputs, _, after = groups._on_the_oracle(gen, 2)
    # The operators are read from the group's memory, a copy behind another:
    # past the end of one lies what no lane wrote.
    assert not stale.get(kernel_eval.Races.SHARED)
    operators = [t for t in tensors.values()
                 if t.addressing.kind is Addressing.NONE]
    assert operators
    for t in operators:
        assert seen.get(t.name, set()) <= set(range(t.storage_volume()))
    output = next(t for t in tensors.values() if not t.is_tmp
                  and t.addressing.kind is not Addressing.NONE
                  and any(d.writes().tensor is t for outer in gen.descr_list
                          for d in outer.operations()))
    want = groups._reference(groups._descrs(shape, order, 'd'))(
        inputs, inputs[output.alias])
    for e, got in enumerate(after(output)):
        assert np.abs(got - want[e]).max() < 1e-12 * np.abs(want[e]).max()


def _over_both_axes(*entries):
    """`C[i,j] = S[i,j,k] B[k]` where the lanes hold the rows and the
    columns, eight of the ones by two of the others: which column a lane asks
    for is its own as well."""
    operator = _operator((8, 6, 3), *entries)
    return [_setting_the_lanes(8),
            MultilinearDescr(
                SubTensor(_own([8, 6], 'C')),
                [SubTensor(operator), SubTensor(_own([3], 'B'))],
                [[0, 1, -1], [-1]], [[0, 1, 2], [0]])]


@pytest.mark.parametrize('entries', [
    [(3, 5, 0, 0), (0, 2, 1, 0), (1, 8, 4, 1), (0, 8, 5, 2), (6, 7, 2, 2)]])
def test_an_operand_over_two_axes_of_the_lanes(entries, monkeypatch):
    def make():
        return _over_both_axes(*entries)
    gen = _built(make())
    assert '/ 8) % 2;' in gen.get_kernel()
    assert chosen(gen.get_kernel()) == []
    _checked(make, gen, monkeypatch)

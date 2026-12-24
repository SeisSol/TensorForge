# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which row of the lead a lane is at, under the explicit vector.

The lanes of a multiplication are one work-item's register there.  A read
along the lead takes the address of the first lane, and the run of all lanes
stands behind it (`LeadIndex.build`).  A number that depends on the row is
another matter: the weight of a diagonal, a number written into the code, the
rows a sparse column begins and ends at.  It is found by a comparison with the
row each lane is at, a vector and no address (`LeadIndex.row`).  Compared with
the address, every lane had the answer of the first.

The kernels are carried out from their text (`esimd_text`) and compared with
NumPy.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import esimd_text
from tensorforge.backend import pir
from tensorforge.backend.pir.core import (BOOL, INDEX, BufferType, Effect,
                                          IRError, LaneAxis, MemSpace,
                                          RegisterLayout, ScalarType)
from tensorforge.backend.pir.emit_esimd import EsimdEmitter
from tensorforge.backend.symbol import LeadIndex
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context
from tensorforge.common.exceptions import GenerationError, InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator

F32, F64 = Datatype.F32, Datatype.F64


def _context(backend, dtype=F32):
    return Context(arch='pvc', backend=backend, fp_type=dtype)


def _builder(backend='esimd'):
    return pir.IRBuilder(fptype=F32, context=_context(backend))


# -- the row and the address --------------------------------------------------- #

def test_the_row_is_a_vector_and_the_address_is_the_first_lanes():
    builder, lead = _builder(), LeadIndex(1, 16, 1, offset=5)
    row = lead.row(builder, builder.context)
    address = lead.build(builder, builder.context)
    assert row.distributed and not address.distributed


def test_of_a_thread_the_two_are_one_number():
    builder, lead = _builder('oneapi'), LeadIndex(1, 16, 1, offset=5)
    assert (lead.row(builder, builder.context)
            is lead.build(builder, builder.context))


def test_an_address_computed_ahead_is_no_row():
    """It says where an element is stored, by whatever order."""
    builder = _builder()
    lead = LeadIndex(0, 16, 1, vaddr=builder.const(1, INDEX))
    with pytest.raises(InternalError, match='not which element it is'):
        lead.row(builder, builder.context)


# -- against NumPy ------------------------------------------------------------- #

def _tensor(alias, shape, dtype, **more):
    return Tensor(list(shape), more.pop('addressing', Addressing.PTR_BASED),
                  BoundingBox([0] * len(shape), list(shape)), alias=alias,
                  datatype=dtype, **more)


def _numbers(values, dtype, code=False):
    """An operator whose numbers are known: in memory, or in the code."""
    s = _tensor('S', values.shape, dtype, addressing=Addressing.NONE,
                data=values.copy(),
                **({'residence': Residence.CODE} if code else {}))
    if code:
        s.name = 'm0'
    return s


def _stored(mask, dtype):
    """An element's own matrix, stored without the cells `mask` leaves out."""
    return _tensor('A', mask.shape, dtype, spp=MaskSPP(np.asfortranarray(mask)))


def _band(rows, columns, below, above=0):
    """The cells at most `below` rows under the diagonal and `above` over it."""
    under = np.subtract.outer(np.arange(rows), np.arange(columns))
    return (under <= below) & (under >= -above)


def _random(rows, columns):
    return np.random.default_rng(3).uniform(0.5, 1.5, (rows, columns))


def _product(make, dtype, rows=None, start=0):
    """`C[i,j] = A[i + start, k] X[k,j]` for `rows` rows, `A` as `make` has
    it."""
    a = make(dtype)
    inner = a.shape[1]
    rows = a.shape[0] if rows is None else rows
    return [MultilinearDescr(
        SubTensor(_tensor('C', (rows, 3), dtype)),
        [SubTensor(a, BoundingBox([0, 0], [rows, inner]), [start, 0]),
         SubTensor(_tensor('X', (inner, 3), dtype))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])]


def _generated(descrs, dtype):
    gen = Generator(descrs, _context('esimd', dtype))
    gen.generate()
    return gen


def _check(make, dtype, **what):
    gen = _generated(_product(make, dtype, **what), dtype)
    worst = esimd_text.deviations(_product(make, dtype, **what), gen)
    assert worst['C'] < 1e-12, worst
    return gen.get_kernel()


def _weights(n):
    """Another weight in every row, of either sign."""
    return _random(n, 1)[:, 0] * np.where(np.arange(n) % 2, 1.0, -1.0)


#: The diagonals: every weight another number, a choice of rows (weights of
#: zero and one, the zeros stored), and both.
DIAGONALS = {
    'weighted': _weights,
    'chosen': lambda n: (np.arange(n) % 3 != 0) * 1.0,
    'holed': lambda n: _weights(n) * (np.arange(n) % 3 != 0),
}

both = pytest.mark.parametrize('dtype', [F32, F64], ids=['f32', 'f64'])


@both
@pytest.mark.parametrize('rows', [9, 20, 40])
@pytest.mark.parametrize('kind', DIAGONALS)
def test_a_diagonals_weight_is_that_of_the_lanes_row(kind, rows, dtype):
    """Rows for a part of a vector, for a full one and a part, and more."""
    _check(lambda t: _numbers(np.diag(DIAGONALS[kind](rows)), t), dtype)


@both
def test_a_block_of_a_diagonal(dtype):
    """The rows 5 to 38 of the product alone: a vector starts inside."""
    def descrs():
        s = _numbers(np.diag(_weights(40)), dtype)
        x, c = _tensor('X', (40, 3), dtype), _tensor('C', (40, 3), dtype)
        return [MultilinearDescr(
            SubTensor(c, BoundingBox([5, 0], [39, 3])),
            [SubTensor(s, BoundingBox([5, 5], [39, 39])),
             SubTensor(x, BoundingBox([5, 0], [39, 3]))],
            [[0, -1], [-1, 1]], [[0, 1], [0, 1]])]
    gen = _generated(descrs(), dtype)
    worst = esimd_text.deviations(descrs(), gen)
    assert worst['C'] < 1e-12, worst


@both
@pytest.mark.parametrize('rows, start', [(20, 0), (40, 0), (30, 5), (8, 32)])
def test_numbers_in_the_code_are_chosen_by_the_lanes_row(rows, start, dtype):
    _check(lambda t: _numbers(_random(rows + start, 4), t, code=True), dtype,
           rows=rows, start=start)


@both
@pytest.mark.parametrize('mask, rows, start', [
    # a run that begins and ends inside of the vector, in most columns
    (_band(20, 20, 2, 1), 20, 0),
    # one that crosses from a vector into the next
    (_band(40, 40, 3), 40, 0),
    # one that ends with what is stored
    (_band(20, 6, 30), 20, 0),
    # two in every column, the last of them ending there
    (_band(20, 6, 30) & ~_band(20, 6, 9, -7), 20, 0),
    # a slice of each
    (_band(40, 9, 9, 2), 30, 5),
    (_band(40, 9, 60), 20, 5),
], ids=['inside', 'across', 'last', 'two', 'slice', 'slice-last'])
def test_a_sparse_column_is_read_in_the_rows_it_stores(mask, rows, start,
                                                      dtype):
    """Zeros in the others, and no element past the operand's storage."""
    _check(lambda t: _stored(mask, t), dtype, rows=rows, start=start)


def test_the_columns_share_the_diagonals_weight():
    """It is one vector for all columns of the other factor, twenty rows
    chosen once each, and so is the vector of the lanes' rows it is chosen
    by."""
    text = _check(lambda t: _numbers(np.diag(_weights(20)), t), F32)
    assert len(re.findall(r'simd<int32_t, \d+>\(0, 1\)', text)) == 1
    assert text.count('.merge(') == 20


# -- what the explicit vector has no text for ---------------------------------- #

def test_a_run_a_loop_would_read_past_its_end_is_refused():
    """Seventy rows are read in a loop over the vectors, so that the text is
    one for all of them; a column that ends within one is read past its end,
    and the last column's end is that of the storage."""
    with pytest.raises(GenerationError, match='read for that'):
        _generated(_product(lambda t: _stored(_band(70, 9, 40), t), F32), F32)


# -- the emitter --------------------------------------------------------------- #

VECTOR = RegisterLayout((LaneAxis(16),))


def _emitted(builder):
    writer = Writer()
    EsimdEmitter(writer=writer, context=builder.context,
                 strict=False).run(builder.finish())
    return writer.get_src()


def _image(builder):
    """Forty-eight numbers in registers."""
    return builder.alloc(F32, (48,), MemSpace.REGISTER, hint='r', extern='r9',
                         init='{}')


def _buffer(builder):
    """As many in memory."""
    return builder.decl_expr(
        'float *const glb', '&m0[0]', BufferType(F32, (48,), MemSpace.GLOBAL),
        'm0', kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb',
        extern='glb')


@pytest.mark.parametrize('head, valid, count, start', [
    (3, 16, 13, r'\(16\) \+ 3'), (3, 10, 7, r'\(16\) \+ 3'),
    (0, 10, 10, '16')])
def test_a_run_of_a_register_image_is_read_from_its_first_lane(
        head, valid, count, start):
    """The lanes from `head` up to `valid`, zeros in the others: as a read of
    memory gives them (`EsimdEmitter._valid_access`)."""
    builder = _builder()
    image = _image(builder)
    part = builder.load(image, 16, hint='part', layout=VECTOR, head=head,
                        valid=valid)
    builder.store(image, part, 32)
    src = _emitted(builder)
    assert re.search(rf'simd<float, 16> (\w+)\(0\.0f\);\n'
                     rf'\1\.template select<{count}, 1>\({head}\) = '
                     rf'r9\.template select<{count}, 1>\({start}\);', src), src


@pytest.mark.parametrize('source', ['memory', 'registers'])
def test_a_vector_is_not_read_under_a_lane_mask(source):
    """One element stands at the address: merged under the mask it would be in
    every lane the mask leaves."""
    builder = _builder()
    image = _image(builder)
    first = builder.op('lt', BOOL, builder.lane_index(16), 5, hint='c')
    part = builder.load(image if source == 'registers' else _buffer(builder),
                        0, hint='part', layout=VECTOR, predicate=first,
                        other=builder.const(0.0, ScalarType(F32)))
    builder.store(image, part, 32)
    with pytest.raises(IRError, match='read under a lane mask'):
        _emitted(builder)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Operands whose numbers are looked up by row: one that is stored sparse, and
one whose numbers are written into the code.

Neither has an address that is a formula of the row.  Which rows have a number,
and where it is stored, is known while the kernel is generated, so a read along
the lead sorts the rows by the block of them its lanes are at
(`Symbol.encode_values`, `Symbol._encode_lead_values`): all of the block is
stored, a part of it, or nothing.  Four things have to hold.

* The block is where the lanes are: the slot and the shift of a slice together
  (`LeadIndex.elements`).  By the slot alone, rows of another block are taken
  for the lanes' own.
* It ends where the data ends.  The lanes past the last row of a product read
  zeros (`LeadIndex.valid`), whatever the operand has in the rows they are at
  (`Symbol._data_end`; `test_lanes_past_rows.py` for what comes of it).
* The pattern is asked for the tensor's row.  It numbers the cells of the
  tensor, and a box that starts past the first row numbers its own.
* Nothing stored is a zero.  A read answers None there and a product leaves the
  step out; a loop that fills a register image has a cell to write
  (`Symbol.load_or_zero`), and stored without a value the image got the number
  of its own address.

The kernels are compared with NumPy on the host oracle (`sycl_oracle`), in
blocks of 16 and of 32 rows.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import sycl_oracle
from tensorforge.backend import pir
from tensorforge.backend.pir.core import INDEX, IRError, MemSpace
from tensorforge.backend.symbol import LeadIndex, Symbol
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig

F64 = Datatype.F64

#: Backend, architecture, and the lanes of a multiplication.  AMD's matrix path
#: takes 32; PVC's 16 are its own choice.
TARGETS = [('cuda', 'sm_90', 32), ('cuda', 'sm_90', 16), ('hip', 'gfx942', 32),
           ('oneapi', 'pvc', 16)]


# -- the parts ----------------------------------------------------------------- #

def _builder():
    context = Context(arch='pvc', backend='oneapi', fp_type=F64)
    return pir.IRBuilder(fptype=F64, context=context)


@pytest.mark.parametrize('index, rows', [
    (LeadIndex(0, 16, 1), (0, 16)),
    (LeadIndex(2, 16, 1), (32, 48)),
    # a slice: five rows further, whatever the slot
    (LeadIndex(1, 16, 1, offset=5), (21, 37)),
    # a tail block made a shorter vector: slot 0, shifted to where it starts
    (LeadIndex(0, 8, 1, offset=32), (32, 40)),
    # two rows a lane
    (LeadIndex(1, 16, 1, width=2), (32, 64)),
])
def test_the_rows_of_a_lane_block(index, rows):
    assert index.elements() == rows


def test_the_rows_of_a_block_a_loop_picks_are_not_known():
    """The slot there is the loop's variable, or a number computed ahead: the
    zero `nonlead` holds beside a value is no slot."""
    slot = _builder().const(1, INDEX)
    assert LeadIndex('i', 16, 1, slot).elements() is None
    assert LeadIndex(0, 16, 1, value=slot).elements() is None
    assert LeadIndex(0, 16, 1, vaddr=slot).elements() is None


@pytest.mark.parametrize('index, end', [
    (LeadIndex(0, 16, 1), 40),
    (LeadIndex(0, 16, 1, valid=5), 5),
    (LeadIndex(1, 16, 1, offset=5, valid=3), 24),
    (LeadIndex(1, 16, 1, width=2, valid=3), 38),
    (LeadIndex(2, 16, 1, valid=9), 40),
])
def test_the_rows_behind_the_data_are_not_looked_up(index, end):
    """Of a dimension that ends at 40 itself."""
    assert Symbol._data_end(SimpleNamespace(name='a'), index, 40) == end


def test_where_a_loop_picks_the_block_the_end_of_the_data_is_not_guessed():
    index = LeadIndex('i', 16, 1, _builder().const(1, INDEX), valid=5)
    with pytest.raises(InternalError, match='5 of the lanes'):
        Symbol._data_end(SimpleNamespace(name='a'), index, 40)


def test_a_store_without_a_value_is_refused():
    """The first index would take the value's place: `r0[a] = a`."""
    builder = _builder()
    image = builder.alloc(F64, [4], MemSpace.REGISTER, hint='r')
    builder.store(image, builder.const(0.0), 2)
    with pytest.raises(IRError, match='a store without a value'):
        builder.store(image, None, 2)


# -- against NumPy ------------------------------------------------------------- #

def _band(rows, columns, below, above=0):
    """The cells at most `below` rows under the diagonal and `above` over it."""
    under = np.subtract.outer(np.arange(rows), np.arange(columns))
    return (under <= below) & (under >= -above)


def _sparse(mask, box=None):
    """An element's own matrix, stored without the cells `mask` leaves out."""
    return Tensor(list(mask.shape), Addressing.PTR_BASED,
                  box or BoundingBox([0, 0], list(mask.shape)), alias='A',
                  datatype=F64, spp=MaskSPP(np.asfortranarray(mask)))


def _numbers(rows, columns):
    """A matrix whose numbers are written into the code."""
    values = np.random.default_rng(3).uniform(0.5, 1.5, (rows, columns))
    table = Tensor([rows, columns], Addressing.NONE,
                   BoundingBox([0, 0], [rows, columns]), alias='A',
                   datatype=F64, data=values, residence=Residence.CODE)
    table.name = 'm0'
    return table


def _dense(alias, rows, columns):
    return Tensor([rows, columns], Addressing.PTR_BASED,
                  BoundingBox([0, 0], [rows, columns]), alias=alias,
                  datatype=F64)


def _check(where, make, rows, start=0):
    """`C[i,j] = A[i + start, k] X[k,j]` for `rows` rows, `A` as `make` has it,
    against NumPy."""
    backend, arch, lanes = where

    def product():
        a = make()
        inner = a.shape[1]
        return [MultilinearDescr(
            SubTensor(_dense('C', rows, 5)),
            [SubTensor(a, BoundingBox([0, 0], [rows, inner]), [start, 0]),
             SubTensor(_dense('X', inner, 5))],
            [[0, -1], [-1, 1]], [[0, 1], [0, 1]])]
    gen = Generator(product(), Context(arch=arch, backend=backend, fp_type=F64),
                    lanes=LaneConfig(lanes, lanes, 1))
    gen.generate()
    assert gen.lanes.num_threads == lanes
    worst = sycl_oracle.deviations(product(), gen)
    assert worst['C'] < 1e-12, worst


def _of(targets):
    return pytest.mark.parametrize(
        'where', targets, ids=['-'.join(map(str, t)) for t in targets])


@_of(TARGETS)
@pytest.mark.parametrize('start', [5, 16, 32])
def test_a_slice_of_an_operand_stored_sparse(start, where):
    """Below row 57 nothing is stored: past row 32 and in blocks of 16, the
    last block of the slice holds no number at all."""
    _check(where, lambda: _sparse(_band(70, 12, 45, 1)), 30, start)


@_of(TARGETS)
@pytest.mark.parametrize('start', [5, 32])
def test_a_slice_of_numbers_in_the_code(start, where):
    _check(where, lambda: _numbers(62, 5), 30, start)


@_of(TARGETS)
def test_a_block_of_rows_nothing_is_stored_in(where):
    """Rows 64 to 69, a block of their own at 16 lanes and at 32, are empty in
    every column."""
    _check(where, lambda: _sparse(_band(70, 6, 40)), 70)


@_of(TARGETS)
@pytest.mark.parametrize('corner', [(3, 0), (3, 2), (16, 1)])
def test_an_operand_stored_sparse_whose_box_starts_further_on(corner, where):
    """The box is the tensor's: outside of it every number is zero."""
    # the columns end in every block, the last one at row 32 included
    mask = _band(40, 12, 24, 2)
    mask[:corner[0]] = mask[:, :corner[1]] = False
    _check(where, lambda: _sparse(mask, BoundingBox(list(corner), [40, 12])),
           40)

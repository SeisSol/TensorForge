# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which elements the lanes of an explicit vector stand for.

One work-item is the whole multiplication there, and one access moves the
elements of all lanes.  What a thread's own index and register say by
themselves has to be said about the vector:

* where the elements of the lanes lie.  An operand whose lead index is not
  its innermost dimension has them a stride apart, and an access of a vector
  takes consecutive ones (`Symbol._lane_spacing`);
* what one lane holds for all of them: an element of the vector, not a run
  of it from there on, and of a number that has no lanes the number itself
  (`IRBuilder.lane_broadcast`);
* that a number without lanes is stored at every lane's element.  A store
  writes as many elements as its value has (`IRBuilder.lane_spread`,
  `pir.passes.fold`).

The kernels are carried out from their text (`esimd_text`) and compared with
NumPy.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import esimd_text
from harness import syntax
from harness.placement import placed
from tensorforge.backend import pir
from tensorforge.backend.pir import block_reads
from tensorforge.backend.pir.core import (SCALAR_LAYOUT, BufferType, Effect,
                                          IRError, LaneAxis, MemSpace, Op,
                                          RegisterLayout, ScalarType,
                                          walk_stmts)
from tensorforge.backend.pir.forward import forward_memory
from tensorforge.backend.pir.passes import fold
from tensorforge.backend.scopes import Scopes
from tensorforge.backend.symbol import (DataView, Immediate, LeadIndex,
                                        Symbol, SymbolType, Variable,
                                        add_offset)
from tensorforge.backend.temporaries import Temporaries
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import AddOperator
from tensorforge.generators.descriptions import (MultilinearDescr,
                                                 ReductionDescr)
from tensorforge.generators.generator import Generator
from test_windows_filled import _written_twice

F32, F64 = Datatype.F32, Datatype.F64
both = pytest.mark.parametrize('dtype', [F32, F64], ids=['f32', 'f64'])


def _context(backend='esimd', dtype=F32):
    return Context(arch='pvc', backend=backend, fp_type=dtype)


# -- against NumPy ------------------------------------------------------------- #

def _tensor(alias, shape, dtype, **more):
    return Tensor(list(shape), more.pop('addressing', Addressing.PTR_BASED),
                  BoundingBox([0] * len(shape), list(shape)), alias=alias,
                  datatype=dtype, **more)


def _known(alias, shape, dtype):
    """The same numbers for every element, read where they lie."""
    return _tensor(alias, shape, dtype, addressing=Addressing.NONE,
                   data=np.random.default_rng(5).uniform(0.5, 1.5, shape))


def _box(tensor, *ranges):
    """`tensor`, or the part of it with these rows, columns, .."""
    if not ranges:
        return SubTensor(tensor)
    return SubTensor(tensor, BoundingBox([a for a, _ in ranges],
                                         [b for _, b in ranges]))


def _sum(dest, *factors, add=False):
    """`dest[i,j]` as the sum over the product of `factors`: an operand each,
    and what its dimensions are, 0 and 1 for `i` and `j`, -1 for the sum's."""
    return MultilinearDescr(dest, [op for op, _ in factors],
                            [list(at) for _, at in factors],
                            [list(range(len(at))) for _, at in factors],
                            add=add)


def _check(make, dtype):
    """The text of the kernel of `make(dtype)`, which computes what NumPy
    does and reads nothing past an operand."""
    gen = Generator(make(dtype), _context(dtype=dtype))
    gen.generate()
    worst = esimd_text.deviations(make(dtype), gen)
    assert worst and max(worst.values()) < 1e-12, worst
    return gen.get_kernel()


# .. where the elements of the lanes lie

def _turned(rows, inner, columns=4, known=None):
    """`C[i,j] = A[k,i] X[k,j]`: a row of the product is a column of `A`.
    `known`: a part of so many columns, the same for every element."""
    def make(dtype):
        a = (_box(_tensor('A', (inner, rows), dtype)) if known is None else
             _box(_known('A', (inner, known), dtype), (0, inner), (0, rows)))
        return [_sum(_box(_tensor('C', (rows, columns), dtype)), (a, (-1, 0)),
                     (_box(_tensor('X', (inner, columns), dtype)), (-1, 1)))]
    return make


@both
@pytest.mark.parametrize('rows', [5, 9, 16, 20, 40])
def test_the_lanes_elements_are_read_a_column_apart(rows, dtype):
    """Rows for a part of a vector, for a full one, and more than one."""
    text = _check(_turned(rows, 3), dtype)
    assert re.search(r'loadSpaced<\w+, \d+, 3>\(\w+glb_m\d', text), text


@both
@pytest.mark.parametrize('rows', [9, 40])
def test_of_a_single_row_they_are_neighbors(rows, dtype):
    assert 'loadSpaced' not in _check(_turned(rows, 1), dtype)


@both
def test_a_part_of_the_columns(dtype):
    """The first vector begins inside of the operand."""
    def make(dtype):
        c, a = _tensor('C', (40, 4), dtype), _tensor('A', (3, 40), dtype)
        return [_sum(_box(c, (5, 39), (0, 4)),
                     (_box(a, (0, 3), (5, 39)), (-1, 0)),
                     (_box(_tensor('X', (3, 4), dtype)), (-1, 1)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows', [5, 9])
def test_the_lanes_ahead_of_what_is_stored(rows, dtype):
    """`C[i,j] = A[i,k] X[j,k]`, both stored from step 3 on: a vector over the
    steps begins at step 0, three columns ahead of the operand."""
    def make(dtype):
        box = [BoundingBox([0, 3], [n, 15]) for n in (rows, 4)]
        a, x = (Tensor([n, 20], Addressing.PTR_BASED, b, alias=name,
                       datatype=dtype)
                for n, b, name in zip((rows, 4), box, 'AX'))
        return [_sum(_box(_tensor('C', (rows, 4), dtype)),
                     (SubTensor(a, box[0]), (0, -1)),
                     (SubTensor(x, box[1]), (1, -1)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows', [9, 20, 40])
def test_a_temporary_is_read_a_column_apart(rows, dtype):
    """`T[k,i] = A[k,l] X[l,i]`, `C[i,j] = T[k,i] Y[k,j]`: out of shared
    memory, where the runs of columns were stored."""
    def make(dtype):
        t = _tensor('T', (6, rows), dtype, is_tmp=True)
        return [_sum(_box(t), (_box(_tensor('A', (6, 3), dtype)), (0, -1)),
                     (_box(_tensor('X', (3, rows), dtype)), (-1, 1))),
                _sum(_box(_tensor('C', (rows, 4), dtype)), (_box(t), (-1, 0)),
                     (_box(_tensor('Y', (6, 4), dtype)), (-1, 1)))]
    text = _check(make, dtype)
    assert re.search(r'loadSpaced<\w+, \d+, \d+>\(s\d', text), text


@both
@pytest.mark.parametrize('rows', [9, 20])
def test_an_operand_is_read_both_ways(rows, dtype):
    """`C[i,j] = A[i,j] A[j,i]`: column 0 and row 0 begin at one address."""
    def make(dtype):
        a = _tensor('A', (rows, rows), dtype)
        return [_sum(_box(_tensor('C', (rows, rows), dtype)),
                     (_box(a), (0, 1)), (_box(a), (1, 0)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows, columns', [(9, 9), (9, 12), (12, 12)])
def test_no_lane_reads_past_the_operand(rows, columns, dtype):
    """The matrix paths read all sixteen lanes of a row of the operand where
    it lies.  Those past its end would each read a column further on."""
    _check(_turned(rows, 2, known=columns), dtype)


@pytest.mark.skipif(syntax.compiler() is None, reason='no host C++ compiler')
@both
def test_the_text_is_what_the_headers_take(dtype):
    """From global and from shared memory."""
    def make(dtype):
        t = _tensor('T', (6, 40), dtype, is_tmp=True)
        return [_sum(_box(t), (_box(_tensor('A', (6, 3), dtype)), (0, -1)),
                     (_box(_tensor('X', (40, 3), dtype)), (1, -1))),
                _sum(_box(_tensor('C', (40, 4), dtype)), (_box(t), (-1, 0)),
                     (_box(_tensor('Y', (6, 4), dtype)), (-1, 1)))]
    for text in (_check(make, dtype), _check(_turned(40, 3), dtype)):
        assert 'loadSpaced' in text
        result = syntax.check_source(text, shim=syntax.SYCL_SHIM)
        assert result.ok, result.errors()


# .. what one lane holds

@both
@pytest.mark.parametrize('rows', [5, 20])
@pytest.mark.parametrize('shape, at', [
    ((6,), (0,)), ((6,), (4,)), ((6, 6), (0, 0)), ((6, 6), (2, 1))],
    ids=['first', 'fifth', 'corner', 'inside'])
def test_one_element_of_an_operand_is_every_lanes(shape, at, rows, dtype):
    """`C[i,j] = A[i,j] s`: one lane of the register image has it."""
    def make(dtype):
        s = _box(_tensor('S', shape, dtype), *((a, a + 1) for a in at))
        return [_sum(_box(_tensor('C', (rows, 3), dtype)),
                     (_box(_tensor('A', (rows, 3), dtype)), (0, 1)),
                     (s, (-1, -2)[:len(at)]))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows, stored, at', [
    # stored entries for whole vectors, and for less
    (8, 16, 5), (16, 32, 31), (20, 16, 0)])
def test_one_element_of_a_sparse_operand(rows, stored, at, dtype):
    """Its packed entries are no box, and would lie in a register image in
    an order of their own (`Symbol.store_linear`)."""
    mask = np.zeros((9, 9), dtype=bool, order='F')
    mask.T.reshape(-1)[::2][:stored] = True
    column, row = np.argwhere(mask.T)[at]

    def make(dtype):
        s = _box(_tensor('S', (9, 9), dtype, spp=MaskSPP(mask)),
                 (row, row + 1), (column, column + 1))
        return [_sum(_box(_tensor('C', (rows, 3), dtype)),
                     (_box(_tensor('A', (rows, 3), dtype)), (0, 1)),
                     (s, (-1, -2)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows', [5, 9, 20, 40])
def test_a_product_with_one_step(rows, dtype):
    """`C[i] = M[k,i] w[k]` with one `k`, SeisSol's projection onto one point
    of the output."""
    def make(dtype):
        return [_sum(_box(_tensor('C', (rows,), dtype)),
                     (_box(_tensor('M', (1, rows), dtype)), (-1, 0)),
                     (_box(_tensor('W', (1,), dtype)), (-1,)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows', [5, 9, 10, 20, 40])
def test_an_outer_product(rows, dtype):
    """`C[i,j] = a[i] b[j]`: the second factor is the same on every lane, a
    number and no vector."""
    def make(dtype):
        return [_sum(_box(_tensor('C', (rows, 9), dtype)),
                     (_box(_tensor('A', (rows,), dtype)), (0,)),
                     (_box(_tensor('B', (9,), dtype)), (1,)))]
    _check(make, dtype)


# .. a number without lanes, stored at every lane's element

@both
@pytest.mark.parametrize('rows', [5, 20, 40])
def test_a_number_is_stored_in_every_row(rows, dtype):
    """`C[i,j] = x[j]`: no operand has the lead index."""
    def make(dtype):
        return [_sum(_box(_tensor('C', (rows, 3), dtype)),
                     (_box(_tensor('X', (3,), dtype)), (1,)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows', [5, 20, 40])
def test_a_sum_of_numbers_is_stored_in_every_row(rows, dtype):
    """`C[i,j] = Y[j,k] z[k]`: the sum starts from a vector of zeros."""
    def make(dtype):
        return [_sum(_box(_tensor('C', (rows, 3), dtype)),
                     (_box(_tensor('Y', (3, 5), dtype)), (1, -1)),
                     (_box(_tensor('Z', (5,), dtype)), (-1,)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows, first, end', [
    (10, 0, 4), (20, 0, 4), (40, 0, 4), (33, 0, 20), (40, 5, 12)])
def test_the_rows_nobody_computed_are_zero(rows, first, end, dtype):
    """`T[first:end,:] = A X`, `D = B T`: the other rows of `T` are cleared in
    shared memory (`StoreRegToShr._clear_rest`)."""
    def make(dtype):
        t = _tensor('T', (rows, 3), dtype, is_tmp=True)
        return [_sum(_box(t, (first, end), (0, 3)),
                     (_box(_tensor('A', (end - first, 6), dtype)), (0, -1)),
                     (_box(_tensor('X', (6, 3), dtype)), (-1, 1))),
                _sum(_box(_tensor('D', (20, 3), dtype)),
                     (_box(_tensor('B', (20, rows), dtype)), (0, -1)),
                     (_box(t), (-1, 1)))]
    _check(make, dtype)


@both
@pytest.mark.parametrize('rows', [6, 21])
def test_a_sum_over_the_lanes_goes_to_the_element_it_is(rows, dtype):
    """`T[j,k] = sum_i A[i,j,k]`, an element after the other into an image
    that has `j` on the lanes, and `C = T B` behind it."""
    def make(as_product):
        whole = [SubTensor(_tensor(name, shape, dtype, is_tmp=name == 'T'))
                 for name, shape in (('A', (24, rows, 5)), ('T', (rows, 5)),
                                     ('B', (5, 3)), ('C', (rows, 3)))]
        a, t, b, c = whole
        return [_sum(t, (a, [-1, 0, 1])) if as_product
                else ReductionDescr(t, a, [0], AddOperator()),
                _sum(c, (t, [0, -1]), (b, [-1, 1]))]
    gen = Generator(make(False), _context(dtype=dtype))
    gen.generate()
    assert 'reduce<' in gen.get_kernel()
    worst = esimd_text.deviations(make(True), gen)
    assert worst and max(worst.values()) < 1e-12, worst


@pytest.mark.parametrize('band', [False, True], ids=['whole', 'band'])
@pytest.mark.parametrize('first', [[], [False]], ids=['always', 'where_c'])
@pytest.mark.parametrize('holds', [True, False])
def test_a_temporary_written_again_under_a_condition(holds, first, band):
    """What is left of its first value where the second is not computed
    (`test_windows_filled`), in the vector's shared memory."""
    gen = Generator(_written_twice(first, band), _context())
    gen.generate()
    worst = esimd_text.deviations(_written_twice(first, band), gen,
                                  holds={'c': holds})
    assert worst and max(worst.values()) < 1e-12, worst


# -- the builder --------------------------------------------------------------- #

VECTOR = RegisterLayout((LaneAxis(16),))
NUMBER = ScalarType(F32)


def _builder(backend='esimd'):
    return pir.IRBuilder(fptype=F32, context=_context(backend))


def _buffer(builder, space):
    if space is MemSpace.REGISTER:
        return builder.alloc(F32, (48,), space, hint='r', extern='r9',
                             init='{}')
    return builder.decl_expr(
        'float *const glb', '&m0[0]', BufferType(F32, (48,), space), 'm0',
        kind=Effect.READ, space=space, hint='glb', extern='glb')


def _vector(builder):
    return builder.load(_buffer(builder, MemSpace.GLOBAL), 0, hint='v',
                        layout=VECTOR)


def _single(builder):
    return builder.load(_buffer(builder, MemSpace.GLOBAL), 0, hint='n',
                        layout=SCALAR_LAYOUT)


def test_what_a_lane_holds_is_an_element():
    builder = _builder()
    vector, single = _vector(builder), _single(builder)
    held = builder.lane_broadcast(vector, 3, 16)
    assert not held.distributed
    made = builder._producer(held)
    assert made.op == Op.EXTRACT and made.attr('lane') == 3
    assert builder.lane_broadcast(single, 3, 16) is single


def test_a_number_is_spread_over_the_lanes_that_store_it():
    builder = _builder()
    vector, single = _vector(builder), _single(builder)
    assert builder.lane_spread(vector, 16) is vector
    assert builder.lane_spread(single, 1) is single
    assert builder.lane_spread(single, 16).layout == VECTOR
    zero = builder.lane_spread(builder.const(0.0, NUMBER), 16)
    assert zero.layout == VECTOR and builder._producer(zero).op == Op.CONST


def test_a_thread_has_its_own_of_either():
    builder = _builder('oneapi')
    single = _single(builder)
    assert builder.lane_spread(single, 16) is single
    assert builder.lane_broadcast(single, 3, 16) is not single


@pytest.mark.parametrize('backend, space', [
    ('oneapi', MemSpace.GLOBAL), ('esimd', MemSpace.REGISTER)])
def test_only_a_vector_of_memory_has_a_spacing(backend, space):
    """A thread's address has its lane in it, and a register image has the
    lanes side by side."""
    builder = _builder(backend)
    buffer = _buffer(builder, space)
    with pytest.raises(IRError, match='4 elements apart'):
        builder.load(buffer, 0, layout=VECTOR, spacing=4)


@pytest.mark.parametrize('spacing, held', [(1, False), (2, True)])
def test_a_column_apart_is_another_vector_than_the_one_stored(spacing, held):
    """Lane `l` stored element `l` and reads element `2 l`: what another lane
    has in its register."""
    builder = pir.IRBuilder(fptype=F32, context=_context(), arena='shrMem')
    image = _buffer(builder, MemSpace.REGISTER)
    shared = builder.alloc(F32, (48,), MemSpace.SHARED, hint='s', extern='s0',
                           arena='shrMem')
    builder.store(image, _vector(builder), 0)
    builder.store(shared, builder.load(image, 0, layout=VECTOR), 0)
    builder.store(shared, _vector(builder), 16)
    builder.store(image, builder.load(shared, 0, layout=VECTOR,
                                      spacing=spacing), 32)
    out = forward_memory(builder.finish(), builder.scratch, threads=16,
                         arena='shrMem', simd=True)
    assert any(s.op == Op.LOAD and s.args[0] is shared
               for s in walk_stmts(out)) == held


@pytest.mark.parametrize('spacing, runs', [(1, 1), (3, 0)])
def test_vectors_a_column_apart_are_no_run(spacing, runs):
    """Side by side, two from elements 0 and 16 on are 32 consecutive
    ones."""
    builder = pir.IRBuilder(fptype=F32, context=_context(), arena='shrMem')
    shared = builder.alloc(F32, (128,), MemSpace.SHARED, extern='s0')
    image = _buffer(builder, MemSpace.REGISTER)
    for at in (0, 16):
        builder.store(image, builder.load(shared, at, layout=VECTOR,
                                          spacing=spacing), at)
    out = block_reads.block_reads(placed(builder.finish()))
    assert sum(block_reads.is_block(s) for s in out) == runs


# -- a register image ---------------------------------------------------------- #

def _image(rows, columns, lead, first=0):
    """An image of `rows`, from the `first` one on, and `columns`, dimension
    `lead` on 16 lanes."""
    context = _context()
    box = BoundingBox([first, 0], [rows, columns])
    image, _ = Temporaries(context, Scopes(), 16).register_array(box, lead)
    image.data_view = DataView(shape=box.sizes(), permute=None, bbox=box)
    return image, _builder(), context


def _number(builder, address):
    """What `address` comes to."""
    builder.store(_buffer(builder, MemSpace.REGISTER), _single(builder),
                  address)
    out = fold(builder.finish(), vector=True)
    known = {s.target[0].id: s.attr('value') for s in out if s.op == Op.CONST}
    at, = [s.args[2] for s in out if s.op == Op.STORE]
    return at if isinstance(at, int) else known[at.id]


@pytest.mark.parametrize('lead, index, at', [
    # 16 numbers a cell, the 3 rows ahead of the second run of columns
    (1, [2, LeadIndex(1, 16, 1)], (3 + 2) * 16),
    # .. and the 3 runs of 40 rows ahead of the next column
    (0, [LeadIndex(2, 16, 1), 1], (3 + 2) * 16),
    # from the sixth lane on, inside of the cell
    (1, [2, add_offset(LeadIndex(0, 11, 1), 5)], 2 * 16 + 5)])
def test_the_lanes_lie_side_by_side_in_an_image(lead, index, at):
    image, builder, context = _image(*((3, 40) if lead else (40, 3)), lead)
    address = image.build_address(builder, context, index)
    assert _number(builder, address) == at


def test_a_vector_out_of_two_cells_is_refused():
    """Behind the other rows the second one lies elsewhere."""
    image, builder, context = _image(3, 40, 1)
    with pytest.raises(InternalError, match='end in the next cell'):
        image.build_address(builder, context,
                            [2, add_offset(LeadIndex(0, 16, 1), 5)])


@pytest.mark.parametrize('lead, index, at', [
    # two runs of the lanes hold 23 rows, and the next column lies behind
    (0, [21, 1], 21 + 32),
    # the second run of the columns behind the 3 rows of the first
    (1, [2, 21], (3 + 2) * 16 + 5)])
def test_an_element_a_loop_counts_lies_at_its_lanes_place(lead, index, at):
    """What a sum over the lanes is stored to, one after the other."""
    image, builder, context = _image(*((3, 23) if lead else (23, 3)), lead)
    address = image.build_address(
        builder, context, [Variable('n', Datatype.I32, n) for n in index])
    assert _number(builder, address) == at


def test_and_counts_from_the_first_run_an_image_holds():
    image, builder, context = _image(40, 3, 0, first=17)
    address = image.build_address(
        builder, context, [Variable('n', Datatype.I32, n) for n in (35, 2)])
    assert _number(builder, address) == 35 - 16 + 2 * 32


@pytest.mark.parametrize('number', [17, Immediate(17, Datatype.I32)])
def test_a_lanes_element_by_itself_has_no_address(number):
    image, builder, context = _image(40, 3, 0)
    with pytest.raises(InternalError, match='by itself'):
        image.build_address(builder, context, [number, 1])


# -- folding ------------------------------------------------------------------- #

def _ops(builder, vector):
    return [s.op for s in fold(builder.finish(), vector=vector)]


def test_a_vector_of_zeros_and_a_number_is_a_vector():
    """The number alone would be stored to the first lane's element."""
    def body():
        builder = _builder()
        zeros = builder.splat(0.0, NUMBER, VECTOR)
        total = builder.op('add', NUMBER, zeros, _single(builder), hint='s')
        builder.store(_buffer(builder, MemSpace.REGISTER), total, 0)
        return builder
    assert 'add' in _ops(body(), vector=True)
    assert 'add' not in _ops(body(), vector=False)


@pytest.mark.parametrize('stored, held', [(4, False), (15, False), (16, True)])
def test_a_vector_read_has_what_any_of_its_lanes_elements_was_given(stored,
                                                                    held):
    """An image of zeros of which one element was written: a vector from
    element 0 on still is one of zeros if it was another lane's."""
    builder = _builder()
    image = _buffer(builder, MemSpace.REGISTER)
    builder.store(image, _single(builder), stored)
    read = builder.load(image, 0, hint='v', layout=VECTOR)
    builder.store(image, read, 32)
    ops = _ops(builder, vector=True)
    assert (ops.count(Op.LOAD) == 1) == held, ops


def test_a_wide_number_is_as_many_elements():
    """Of a thread too, whose lanes are other threads."""
    builder = _builder('oneapi')
    image = _buffer(builder, MemSpace.REGISTER)
    pair = builder.load(_buffer(builder, MemSpace.GLOBAL), 0, hint='v',
                        type_=ScalarType(F32, 2), layout=VECTOR)
    builder.store(image, pair, 0)
    for element in (1, 2):
        builder.store(image, builder.load(image, element, hint='n',
                                          layout=VECTOR), 8 + element)
    assert _ops(builder, vector=False).count(Op.LOAD) == 2


def test_and_an_element_has_what_a_vector_gave_it():
    builder = _builder()
    image = _buffer(builder, MemSpace.REGISTER)
    builder.store(image, _vector(builder), 0)
    builder.store(image, builder.load(image, 5, hint='n',
                                      layout=SCALAR_LAYOUT), 32)
    assert _ops(builder, vector=True).count(Op.LOAD) == 2


# -- the text ------------------------------------------------------------------ #

def test_packed_entries_lie_in_no_vector():
    """One lane's own array holds each of them (`Symbol.store_linear`)."""
    builder = _builder()
    image = Symbol('r0', SymbolType.Register, None)
    image.num_threads = 16
    with pytest.raises(InternalError, match='one array for all'):
        image.store_linear(builder, builder.context, _vector(builder), 0)


@pytest.mark.parametrize('index', [[2, LeadIndex(0, 16, 1)],
                                   [LeadIndex(0, 16, 1), 2]],
                         ids=['a column apart', 'as text'])
def test_a_store_is_one_run(index):
    """Lanes a column apart are none, and a text names the first lane's
    element alone: the buffer has its columns on the lanes."""
    builder = _builder()
    tensor = _tensor('A', (3, 40), F32)
    symbol = Symbol('glb_m0', SymbolType.Global, tensor)
    symbol.data_view = DataView(shape=[3, 40], permute=None,
                                bbox=tensor.get_bbox())
    symbol.num_threads, symbol.lead_dims = 16, [1]
    with pytest.raises(InternalError, match='one run from the first one on'):
        symbol.store(builder, builder.context, _vector(builder), index, False)


def test_a_lanes_number_is_no_text():
    """It was a run of the vector from the lane on, which is another number
    in every lane but the first."""
    lexic = _context().target.lexic
    with pytest.raises(NotImplementedError, match='lane 3'):
        lexic.broadcast('v', 3, 16)
    assert _context('oneapi').target.lexic.broadcast('v', 3, 16)

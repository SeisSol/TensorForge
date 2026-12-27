# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A product over blocks of rows, stored in its blocks (`legalize.
_stacked_rows`, `Tensor.row_blocks`).

SeisSol's nodal face traces, `faceTracesBlock['mqf'] <= rTStack['mfk'] *
I['kq']`: each face's trace a contiguous block of the element's output,
computed as the one stacked product `C'[4 nf, nq] = A'[4 nf, nb] x I` -- the
kernel the face traces were measured fastest as -- and stored a block of
`nf` rows at a time where the caller keeps each face.

What is checked here: which products the rule restates and which it leaves
as they are; the restated tensors -- `A`'s numbers in `A'`, `C'`'s blocks,
the reader's tensors by name; where `storage_map` and the three address
paths put a cell, and wgmma's rows split into a lane's part and a number;
tcgen05 generated; and what refuses an output in blocks, each with its
reason, so that a form that would write it otherwise falls back.  The
kernels on the host oracle -- to the bit against the stacked product's on
the same numbers, and against NumPy -- are `test_row_blocks_oracle`'s.  CPU
only, and quick: the mutation group `rowblocks` runs these alone.
"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import ListSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators import element_group as eg
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.legalize import legalize

#: A face's nodes and the basis by order, SeisSol's: nine quantities and
#: four faces at every order.
ORDERS = {4: (10, 20), 6: (21, 56), 8: (36, 120)}
QUANTITIES = 9
FACES = 4
ARCH = 'sm_90a'

#: The forms the stacked product was measured in: the per-element kernel,
#: the multi-element layout's matrix tiling (mma_sync in F32, DMMA in F64),
#: and its asynchronous tiling (wgmma in F32 on sm_90a).
FORMS = {'d': {}, 'mma': {'multi_element': 'force'},
         'async': {'multi_element': 'force', 'matrix_engine': 'auto',
                   'matrix_ring': 'prepared'}}


def _dtype(precision):
    return Datatype.F64 if precision == 'd' else Datatype.F32


def _tensor(name, shape, addressing, precision, values=None, alignment=0):
    return {'name': name, 'addressing': addressing, 'residence': 'memory',
            'datatype': 'f64' if precision == 'd' else 'f32',
            'storage': {'shape': list(shape), 'type': 'bbox',
                        'start': [0] * len(shape), 'sizes': list(shape)},
            'alignment': alignment,
            'flags': {'temporary': False, 'constant': values is not None},
            'binding': None,
            'values': (None if values is None else
                       {'kind': 'flat', 'data': values.tolist()})}


def _ref(name, indices, upper, lower=None):
    lower = list(lower or [0] * len(upper))
    return {'name': name, 'indices': list(indices),
            'bbox': [lower, list(upper)], 'offset': [0] * len(upper),
            'offset_from': None, 'sliced': False}


def _factor(precision, value):
    return {'name': '_scalar0', 'addressing': '', 'residence': 'argument',
            'datatype': 'f64' if precision == 'd' else 'f32',
            'storage': {'shape': [], 'type': 'full'}, 'alignment': 0,
            'flags': {'temporary': False, 'constant': True}, 'binding': None,
            'values': {'kind': 'entries', 'data': [[[], value]]}}


def _operator(order, precision):
    """The stacked operator's numbers, `[m, f, k]`: seeded, a quarter of
    them zero, as a face's trace operator has entries the products skip."""
    nf, nb = ORDERS[order]
    rng = np.random.default_rng(100 * order + (precision == 'd'))
    values = rng.uniform(-1.0, 1.0, (nf, FACES, nb))
    values[rng.random(values.shape) < 0.25] = 0.0
    return values


def _description(order, precision, stacked=False, alpha=1.0):
    """The face traces as yateto exports them: the 3D statement, or the
    stacked product `faceTracesStack = faceTraceStack x I` over the same
    numbers (`stacked`) -- I's columns padded to 64 bytes, as SeisSol's
    device layout pads them."""
    nf, nb = ORDERS[order]
    pad = 64 // _dtype(precision).size()
    rows = -(-nb // pad) * pad
    cube = _operator(order, precision)
    alpha_ref = {'name': '_scalar0', 'indices': [], 'bbox': None,
                 'offset': None, 'offset_from': None, 'sliced': False}
    linear = {'alpha': alpha_ref, 'add': False}
    data = _tensor('I', (rows, QUANTITIES), 'n&+o&', precision, alignment=64)
    if stacked:
        tensors = [
            _tensor('faceTracesStack', (FACES * nf, QUANTITIES), 'n&+o&',
                    precision),
            _tensor('faceTraceStack', (FACES * nf, nb), '&', precision,
                    np.reshape(cube, (FACES * nf, nb), order='F'),
                    alignment=64),
            data, _factor(precision, alpha)]
        op = {'type': 'multilinear',
              'result': _ref('faceTracesStack', 'mq', (FACES * nf, QUANTITIES)),
              'args': [_ref('faceTraceStack', 'mk', (FACES * nf, nb)),
                       _ref('I', 'kq', (nb, QUANTITIES))],
              'condition': [], 'permute': [[0, 1], [0, 1]],
              'target': [[0, -1], [-1, 1]], 'linear': linear}
    else:
        tensors = [
            _tensor('faceTracesBlock', (nf, QUANTITIES, FACES), 'n&+o&',
                    precision),
            _tensor('rTStack', (nf, FACES, nb), '&', precision, cube,
                    alignment=64),
            data, _factor(precision, alpha)]
        op = {'type': 'multilinear',
              'result': _ref('faceTracesBlock', 'mqf',
                             (nf, QUANTITIES, FACES)),
              'args': [_ref('rTStack', 'mfk', (nf, FACES, nb)),
                       _ref('I', 'kq', (nb, QUANTITIES))],
              'condition': [], 'permute': [[0, 1, 2], [0, 1]],
              'target': [[0, 2, -1], [-1, 1]], 'linear': linear}
    return {'version': 8, 'tensors': tensors, 'operations': [op]}


def _read(description):
    return DescriptionReader(None, {}).read(description)


def _context(arch=ARCH, precision='s', backend='cuda', **options):
    return Context(arch=arch, backend=backend, fp_type=_dtype(precision),
                   options=Options(**options))


def _generate(descrs, context, **kwargs):
    gen = Generator(descrs, context, **kwargs)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


# -- the rule ------------------------------------------------------------------ #

def _python(rows=10, faces=4, depth=20, columns=9, add=False, data=True):
    """The statement through the Python API: `C[m,q,f] = A[m,f,k] B[k,q]`,
    and its three tensors."""
    cube = np.arange(rows * faces * depth, dtype=float).reshape(
        rows, faces, depth) if data else None
    a = Tensor([rows, faces, depth], Addressing.NONE, alias='A', data=cube,
               datatype=Datatype.F32)
    b = Tensor([depth, columns], Addressing.PTR_BASED, alias='B',
               datatype=Datatype.F32)
    c = Tensor([rows, columns, faces], Addressing.PTR_BASED, alias='C',
               datatype=Datatype.F32)
    d = MultilinearDescr(SubTensor(c), [SubTensor(a), SubTensor(b)],
                         [[0, 2, -1], [-1, 1]], [[0, 1, 2], [0, 1]], add=add)
    return d, a, b, c


def test_the_operator_is_its_storage_read_as_one_matrix():
    """`A'` is `A`'s storage read as a matrix of `rows faces` rows: its
    numbers reshaped in Fortran order, the order they lie in, its alias and
    addressing `A`'s -- and it says which tensor it stands for.  The
    product is a matrix product of the rows over `B`, assigning."""
    d, a, b, c = _python()
    (out,) = legalize([d])
    assert isinstance(out, MultilinearDescr) and out is not d
    stacked = out.ops[0].tensor
    assert stacked.shape == (40, 20) and stacked.row_blocks is None
    assert np.array_equal(stacked.data, np.reshape(a.data, (40, 20),
                                                   order='F'))
    assert stacked.alias == 'A' and stacked.addressing == a.addressing
    assert stacked.restates is a
    assert out.ops[1].tensor is b
    assert [list(t) for t in out.target] == [[0, -1], [-1, 1]]
    assert [list(p) for p in out.permute] == [[0, 1], [0, 1]]
    assert not out.add


def test_the_destination_is_its_storage_in_blocks_of_rows():
    """`C'` is `C`'s storage as the stacked product's destination, in
    blocks of `rows` rows, its alias and addressing `C`'s; once restated,
    the product is one the rule leaves as it is."""
    d, a, b, c = _python()
    (out,) = legalize([d])
    blocked = out.dest.tensor
    assert blocked.shape == (40, 9) and blocked.row_blocks == (10, 9)
    assert blocked.alias == 'C' and blocked.addressing == c.addressing
    assert blocked.restates is c
    assert legalize([out]) == [out]


def test_a_factor_stays_with_the_product():
    """yateto's alpha, a third operand over no axis, comes along."""
    nf, nb = ORDERS[4]
    descrs, _ = _read(_description(4, 's', alpha=0.5))
    (out,) = descrs
    assert out.dest.tensor.row_blocks == (nf, QUANTITIES)
    assert len(out.ops) == 3 and out.ops[2].tensor.alias == '_scalar0'
    assert [list(t) for t in out.target] == [[0, -1], [-1, 1], []]


def _other(view):
    """A second descriptor naming `view`'s tensor: a copy of it."""
    t = view.tensor
    copy_of = Tensor(list(t.shape), Addressing.PTR_BASED, alias='other',
                     datatype=Datatype.F32)
    axes = list(range(len(t.shape)))
    return MultilinearDescr(SubTensor(copy_of), [SubTensor(t)], [axes],
                            [axes])


def _into(shape):
    """`_python`'s product into a destination of `shape`."""
    d = _python()[0]
    c = Tensor(list(shape), Addressing.PTR_BASED, alias='C',
               datatype=Datatype.F32)
    return [MultilinearDescr(SubTensor(c), d.ops, d.target, d.permute)]


def _changed(shape=None, **changes):
    """`_python`'s product, of `shape`'s extents, with attributes of its
    descriptor (`d`) or of a view of it (`dest`, `a`) changed:
    `name=(view, attribute, value)`."""
    def make():
        d = _python(**(shape or {}))[0]
        for view, attribute, value in changes.values():
            target = {'d': d, 'dest': d.dest, 'a': d.ops[0]}[view]
            setattr(target, attribute, value)
        return [d]
    return make


def _named_elsewhere(view):
    """`_python`'s product, and a copy of its `view`'s tensor beside it."""
    def make():
        d = _python()[0]
        return [d, _other(d.dest if view == 'dest' else d.ops[0])]
    return make


#: What keeps the rule off a product, one decision each: the descriptor
#: list it builds from `_python`'s statement and its tensors.
LEFT = {
    'accumulated': lambda: [_python(add=True)[0]],
    'A-read-elsewhere': _named_elsewhere('a'),
    'C-read-elsewhere': _named_elsewhere('dest'),
    'C-narrower-than-its-box': _changed(
        box=('dest', 'bbox', BoundingBox([0, 0, 0], [9, 9, 4]))),
    'A-sliced': _changed(offset=('a', 'offset', [0, 0, 1]),
                         sliced=('a', 'sliced', True)),
    'faces-on-another-axis': _changed(
        shape={'columns': 4}, target=('d', 'target', [[0, 1, -1], [-1, 2]])),
    'B-permuted': _changed(permute=('d', 'permute', [[0, 1, 2], [1, 0]])),
    'rows-of-another-count': lambda: _into((11, 9, 4)),
    'blocks-of-another-count': lambda: _into((10, 9, 3)),
}


@pytest.mark.parametrize('left', list(LEFT))
def test_the_rule_leaves_every_other_product(left):
    """A product whose destination it accumulates into -- nothing reads a
    matrix in blocks back -- whose tensors another descriptor names, which
    reads or writes a window, or whose axes lie otherwise: as it was."""
    descrs = LEFT[left]()
    out = legalize(descrs)
    assert out == descrs
    assert not any(getattr(view.tensor, 'row_blocks', None)
                   for d in out for view in d.matrix_list())


def test_the_reader_names_the_restated_tensors():
    """A tensor the reader keeps by name is the one the descriptors name:
    a build decides how `A'` is stored, and `layout_offerings` reads that
    off the tensor it finds under `A`'s name."""
    descrs, cache = _read(_description(6, 's'))
    (d,) = descrs
    assert cache['faceTracesBlock'] is d.dest.tensor
    assert cache['rTStack'] is d.ops[0].tensor
    assert cache['I'] is d.ops[1].tensor
    assert d.ops[0].tensor.shape == (84, 56)


# -- the tensor ---------------------------------------------------------------- #

def _blocked(rows=10, faces=4, columns=9):
    t = Tensor([rows * faces, columns], Addressing.PTR_BASED, alias='C',
               datatype=Datatype.F32)
    t.row_blocks = (rows, columns)
    return t


def test_storage_map_is_the_blocks_one_after_another():
    """Slot `m + rows q + rows columns f` holds row `f rows + m` of column
    `q`: the cell `f rows + m + height q` of the box, in F-order."""
    t = _blocked()
    smap = t.storage_map()
    assert len(smap) == 360 and sorted(smap) == list(range(360))
    for f in range(4):
        for q in range(9):
            for m in range(10):
                assert smap[m + 10 * q + 90 * f] == f * 10 + m + 40 * q
    t.row_blocks = None
    assert t.storage_map() is None


@pytest.mark.parametrize('blocks', [(7, 9), (10, 8), (0, 9)])
def test_blocks_that_do_not_tile_the_box_are_refused(blocks):
    with pytest.raises(GenerationError):
        _blocked().row_blocks = blocks


def test_a_sparse_or_ordered_tensor_takes_no_blocks():
    sparse = Tensor([4, 2], Addressing.PTR_BASED, alias='S',
                    spp=ListSPP([(0, 0), (3, 1)], [4, 2]),
                    datatype=Datatype.F32)
    with pytest.raises(GenerationError):
        sparse.row_blocks = (2, 2)
    ordered = Tensor([4, 2], Addressing.NONE, alias='O',
                     data=np.ones((4, 2)), datatype=Datatype.F32)
    ordered.storage_order = tuple(reversed(range(8)))
    with pytest.raises(GenerationError):
        ordered.row_blocks = (2, 2)


def test_tensors_alike_but_for_their_blocks_are_not_one():
    """Two tensors alike but for their blocks address memory differently,
    and the kernel's operand list says so."""
    plain = Tensor([40, 9], Addressing.PTR_BASED, alias='C',
                   datatype=Datatype.F32)
    blocked = _blocked()
    assert not blocked.is_similar(plain) and not plain.is_similar(blocked)
    assert blocked.is_similar(_blocked())
    assert 'blocks of 10x9' in blocked.gen_descr()
    assert 'blocks' not in plain.gen_descr()


def test_a_build_taken_over_states_the_blocks_again():
    """The blocks are among what a build states again of the tensors it
    shares with others (`generator._STORAGE_FIELDS`, `_store_as`)."""
    from tensorforge.generators import generator as gm
    blocked = _blocked()
    state = tuple(getattr(blocked, f) for f in gm._STORAGE_FIELDS)
    blocked.row_blocks = None
    gm._store_as({id(blocked): (blocked, state)})
    assert blocked.row_blocks == (10, 9)


# -- where a cell goes --------------------------------------------------------- #

def _global_symbol(tensor):
    from tensorforge.backend.symbol import DataView, Symbol, SymbolType
    symbol = Symbol('glb', SymbolType.Global, tensor)
    symbol.data_view = DataView(shape=tensor.get_actual_shape(), permute=None,
                                bbox=tensor.get_bbox(),
                                elem_parts=tensor.storage_parts, owner=tensor)
    return symbol


def _addressed(path, t):
    """The address of row `r` of column `q` of `t` by one of the three
    paths, as a function of `(r, q)`."""
    from tensorforge.backend.instructions.compute.multi_element import access
    symbol, context = _global_symbol(t), _context()
    if path == 'element':
        return lambda r, q: symbol.build_address(None, context, [r, q])
    if path == 'text':
        return lambda r, q: eval(
            symbol.access_address(context, [r, q]).replace('/', '//'))
    return lambda r, q: access._address(None, t, r, q)


def _slot(r, q, rows=21, columns=9):
    """Where row `r` of column `q` lies in blocks of `rows` rows: the slot
    `storage_map` holds it in (`test_storage_map_is_the_blocks_one_after_
    another`)."""
    return r % rows + rows * q + rows * columns * (r // rows)


@pytest.mark.parametrize('path', ['element', 'text', 'group'])
def test_every_address_path_puts_a_cell_where_the_map_says(path):
    """The per-element kernel's address (`Symbol.build_address`), its text
    (`Symbol.access_address`) and the multi-element layout's
    (`multi_element._address`): row `r` of column `q` at the slot
    `storage_map` holds it in."""
    address = _addressed(path, _blocked(rows=21))
    for r in range(84):
        for q in range(9):
            assert address(r, q) == _slot(r, q), (r, q)


class _Builder:
    """What `_split_address` asks of a builder, on numbers."""

    @staticmethod
    def op(name, type_, x, y, z=None, hint=''):
        return {'ge': lambda: x >= y, 'select': lambda: y if x else z,
                'add': lambda: x + y, 'mul': lambda: x * y,
                'sub': lambda: x - y, 'div': lambda: x // y}[name]()


@pytest.mark.parametrize('rows', [7, 10, 21, 36])
def test_a_row_split_into_a_lanes_part_and_a_number_is_addressed_alike(rows):
    """wgmma's D (`multi_element._split_address`): the row `base + offset`
    with `base` below seven -- into the next block where `base` reaches
    past the offset's -- where the row's own slot is."""
    from tensorforge.backend.instructions.compute.multi_element import access
    t = _blocked(rows=rows)
    for offset in range(4 * rows - 6):
        for base in range(7):
            for q in (0, 5, 8):
                assert (access._split_address(_Builder, t, base, offset, 7, q)
                        == _slot(base + offset, q, rows)), (offset, base, q)


def _blocked_stack(order=6, precision='s'):
    """The stacked product with its destination in blocks of a face's rows:
    what the rule makes of the face traces (`legalize._stacked_rows`), made
    without it -- what the stores and the forms are asked of the blocks
    alone."""
    nf, _ = ORDERS[order]
    descrs, _ = _read(_description(order, precision, stacked=True))
    descrs[0].dest.tensor.row_blocks = (nf, QUANTITIES)
    return descrs


# -- the asynchronous engines ---------------------------------------------- #

def test_tcgen05_writes_the_blocks():
    """F32 on sm_100a, the asynchronous form: tcgen05 takes the step, and
    its D goes out through `_d_writer`, a cell at a time -- the stores'
    addresses the blocks' (the face's block of a row, `/ 21`)."""
    descrs = _blocked_stack(6, 's')
    context = _context('sm_100a', **FORMS['async'])
    group = eg.plan(descrs, context)
    assert [s.lowering for s in group.section.steps] == ['tcgen05']
    kernel = _generate(descrs, context).get_kernel()
    assert 'tcgen05.mma' in kernel and '/ 21' in kernel


# -- what refuses blocks ------------------------------------------------------- #

def _section(order=6, precision='s'):
    section, why = eg.classify(_blocked_stack(order, precision))
    assert section is not None, why
    return section


def test_the_lanes_form_refuses_the_blocks():
    plan, why = eg.lanes_plan(_section(), _context())
    assert plan is None and 'blocks of rows' in why


def test_the_slot_form_refuses_the_blocks():
    plan, why = eg.slots_plan(_section(), _context())
    assert plan is None and 'blocks of rows' in why


def test_the_high_order_tile_refuses_the_blocks():
    assert 'blocks of rows' in eg.tile_refusal(_section(), _context(
        **FORMS['async']))


def test_bulk_reductions_refuse_the_blocks():
    """Reductions of a span of a column (`Step.output`) -- refused for the
    blocks ahead of any other reason, an assignment's among them."""
    context = _context(multi_element='force', matrix_output='bulk')
    lowered = eg.lower(_section(), context)
    (step,) = lowered.steps
    assert 'blocks of rows' in eg.output_refusal(lowered, step, context)


def test_a_stack_of_elements_refuses_the_blocks():
    with pytest.raises(GenerationError, match='blocks of rows'):
        Generator(_blocked_stack(4, 's'), _context(stack_elements=2))


def test_an_element_surface_refuses_the_blocks():
    """PVC's 2D block stores write a column's rows as one surface."""
    from tensorforge.backend.instructions.memory import element_blocks
    assert 'row_blocks' in element_blocks.surface_refusal(
        _global_symbol(_blocked()))
    plain = Tensor([40, 9], Addressing.PTR_BASED, alias='C',
                   datatype=Datatype.F32)
    assert 'row_blocks' not in (element_blocks.surface_refusal(
        _global_symbol(plain)) or '')


def test_the_blocks_keep_the_lead_one_wide():
    """A vector of rows may reach into the next block: the lead is one
    element wide where the stacked product's would be four."""
    from tensorforge.generators import lanes
    context = _context(lead_vectorize=True)
    stacked = _read(_description(4, 's', stacked=True))[0]
    for d in stacked:
        d.dest.tensor.alignment = 64
    assert lanes.deduce(stacked, context).lead_width == 4
    blocked = _blocked_stack(4, 's')
    for d in blocked:
        d.dest.tensor.alignment = 64
    assert lanes.deduce(blocked, context).lead_width == 1


def test_a_wide_store_of_the_blocks_is_refused():
    """A width the deduction would not choose -- the tuner's -- stops at
    the store rather than writing a vector across a block's end."""
    from tensorforge.generators.lanes import LaneConfig
    with pytest.raises(GenerationError, match='blocks of rows'):
        _generate(_blocked_stack(8, 's'), _context(),
                  lanes=LaneConfig(32, 144, 2))


def test_an_explicit_vector_refuses_the_blocks():
    """Under ESIMD a register image's lanes are one access of the whole
    vector, which a block's end may cut: refused, where the stacked
    product builds."""
    context = Context(arch='pvc', backend='esimd', fp_type=Datatype.F32)
    _generate(_read(_description(4, 's', stacked=True))[0], context)
    with pytest.raises(GenerationError, match='blocks of rows'):
        _generate(_blocked_stack(4, 's'), context)

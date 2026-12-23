# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A register image has each element on the lane its reader takes it from.

Under the two-level lead (`Options.lead_split`, the default of an SPMD SYCL
kernel on PVC) the lanes of a multiplication hold the rows of its destination
and, in two blocks, the columns: lane `t` computes row `t % R` and the columns
`t / R`, `t / R + 2`, ...  The product walks the columns that way in every
operand that has them (`MultilinearInstruction._split_lead`).  Which lanes an
operand's register image holds them on is the builder's to say
(`MultilinearBuilder._image_lead`), and the address in the generated text is a
slot of the lane and shows no lane.  Where the two disagree -- all columns in
every lane, say, and a read as if each lane had its own -- a sum takes elements
of other columns, and nothing in the text gives it away.

`Symbol._check_lanes` refuses such an address while the kernel is generated,
whoever asks for it: the first tests below.

The others compare numbers, on the host oracle (`sycl_oracle`), for an
operand's axes in every order: the destination's and the one the product sums
over, in a tensor and in a temporary a product ahead leaves, as the first
operand and as the second, whole and sliced.  With 8 rows on 16 lanes and with
16 on 32, the two places the two-level lead is taken; a product of more rows in
the same kernel sets the lanes, as one does in SeisSol's flux kernels of eight
fused simulations, one of which is computed as well.  AdaptiveCpp takes it where
the option says so.  CUDA and HIP have no such lead -- `Lexic.exchange_xor` is
None, and the lanes hold rows alone -- and run the weighted sums as a control.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

import sycl_oracle
from tensorforge.backend import pir
from tensorforge.backend.pir.core import INDEX
from tensorforge.backend.scopes import Scopes
from tensorforge.backend.symbol import (DataView, LeadIndex, Variable,
                                        add_offset)
from tensorforge.backend.temporaries import Temporaries
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig

BENCH = Path(__file__).resolve().parents[1] / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import suite  # noqa: E402

F64 = Datatype.F64


# -- the check -------------------------------------------------------------- #

def _image(lead, backend='oneapi'):
    """A register image of 16 rows and 6 columns on 16 lanes, spread as
    `Temporaries.register_array` takes `lead`, and where to read it into."""
    context = Context(arch='pvc', backend=backend, fp_type=F64)
    box = BoundingBox([0, 0], [16, 6])
    image, _ = Temporaries(context, Scopes(), 16).register_array(box, lead)
    image.data_view = DataView(shape=[16, 6], permute=None, bbox=box)
    return image, pir.IRBuilder(fptype=F64, context=context), context


ROW, COLUMN = LeadIndex(0, 8, 1), LeadIndex(0, 2, 8)


@pytest.mark.parametrize('lead, index, said', [
    # all columns in every lane, read as if each block had its own
    ([(0, 8)], [ROW, COLUMN], 'dimension 1 .* whole in every lane'),
    # the rows over all sixteen lanes, read over eight, and the reverse
    (0, [ROW, 3], 'dimension 0 .* on lanes'),
    ([(0, 8), (1, 2)], [LeadIndex(0, 16, 1), COLUMN], 'dimension 0 .* on lanes'),
    # the same blocks at each other's strides
    ([(1, 2), (0, 8)], [ROW, COLUMN], 'dimension [01] .* on lanes'),
], ids=['whole', 'wider', 'narrower', 'strides'])
def test_an_address_on_other_lanes_than_the_images_is_refused(lead, index,
                                                              said):
    """A read and a write alike: either takes the slot, on whatever lane it
    runs."""
    image, builder, context = _image(lead)
    with pytest.raises(InternalError, match=said):
        image.load(builder, context, None, list(index), False)
    with pytest.raises(InternalError, match=said):
        image.store(builder, context, builder.const(1.0), list(index), False)


def test_a_lanes_own_elements_are_read_and_written():
    image, builder, context = _image([(0, 8), (1, 2)])
    value = image.load(builder, context, None, [ROW, COLUMN], False)
    image.store(builder, context, value, [ROW, COLUMN], False)


def test_a_whole_round_further_is_the_lanes_own_too():
    """Row 8 is lane 0's as row 0 is, a slot further; row 9 is lane 1's.  The
    column is a fixed one, which the lanes of the other block take from their
    neighbors in the block that has it."""
    image, builder, context = _image([(0, 8), (1, 2)])
    assert image.load(builder, context, None, [add_offset(ROW, 8), 3], False)
    with pytest.raises(InternalError, match='dimension 0 .* in other lanes'):
        image.load(builder, context, None, [add_offset(ROW, 1), 3], False)


def test_an_image_whose_lanes_nobody_stated_is_refused():
    """Two dimensions on the lanes, and no word on which: whatever an address
    takes them to be may be wrong, a write's as a read's."""
    image, builder, context = _image([(0, 8), (1, 2)])
    image.lead_axes = None
    index = [LeadIndex(0, 16, 1), LeadIndex(0, 16, 1)]
    with pytest.raises(InternalError, match='no axes stating how'):
        image.load(builder, context, None, index, False)
    with pytest.raises(InternalError, match='dimension 0 .* nobody stated'):
        image.store(builder, context, builder.const(1.0), index, False)


def test_an_element_no_lane_is_known_to_hold_is_refused():
    """A column by a number of the run: which block has it is not known here,
    and its slot alone is another column in each."""
    image, builder, context = _image([(0, 8), (1, 2)])
    with pytest.raises(InternalError, match='none of them is known to hold'):
        image.load(builder, context, None, [ROW, Variable('n', INDEX)], False)


def test_a_narrower_vector_reads_the_first_lanes():
    """An explicit vector computes a ragged edge on fewer lanes, the first of
    the image's: the same elements, and no others."""
    image, builder, context = _image(0, backend='esimd')
    assert image.load(builder, context, None, [ROW, 3], False)
    with pytest.raises(InternalError, match='dimension 0 .* on lanes'):
        image.load(builder, context, None, [LeadIndex(0, 8, 2), 3], False)


# -- the numbers ------------------------------------------------------------ #

#: `(backend, arch, options)`: where the two-level lead is taken ...
SPLIT = {
    'oneapi-pvc': ('oneapi', 'pvc', {}),
    'acpp-pvc': ('acpp', 'pvc', {'lead_split': 2}),
}
#: ... and where it is not.
ONE_LEVEL = {
    'oneapi-pvc-one-level': ('oneapi', 'pvc', {'lead_split': 1}),
    'cuda-sm_90': ('cuda', 'sm_90', {}),
    'hip-gfx942': ('hip', 'gfx942', {}),
}


def _tensor(alias, shape, data=None, tmp=False):
    kind = (Addressing.NONE if data is not None
            else Addressing.STRIDED if tmp else Addressing.PTR_BASED)
    return Tensor(list(shape), kind, BoundingBox([0] * len(shape), list(shape)),
                  alias=alias, datatype=F64, data=data, is_tmp=tmp)


def _product(dest, *operands, add=False):
    """`dest = a * b * ...`, an operand as `(tensor or view, target)`."""
    def view(t):
        return t if isinstance(t, SubTensor) else SubTensor(t)
    return MultilinearDescr(view(dest), [view(t) for t, _ in operands],
                            [list(target) for _, target in operands],
                            [list(range(len(target))) for _, target in operands],
                            add=add)


def _setting_the_lanes(rows):
    """A product of `2 * rows` rows on operands of its own."""
    wide = 2 * rows
    return _product(_tensor('Wide', (wide, 3)),
                    (_tensor('Left', (wide, 4)), [0, -1]),
                    (_tensor('Right', (4, 3)), [-1, 1]))


def _check(make, where, rows=8, split=True, lanes=None):
    """The kernel of `make()` with the lead it is about, on `2 * rows` lanes
    unless stated, its numbers right and its accesses to shared memory ordered.

    The lanes rule gives 16 at most on PVC: more are asked for."""
    backend, arch, options = {**SPLIT, **ONE_LEVEL}[where]
    lanes = lanes or 2 * rows
    gen = Generator(make(), Context(arch=arch, backend=backend, fp_type=F64,
                                    options=Options(**options)),
                    lanes=LaneConfig(lanes, lanes, 1) if lanes > 16 else None)
    gen.generate()
    assert gen.lanes.num_threads == lanes
    # a lane asks for the block it is in
    assert (f'/ {rows}) % 2;' in gen.get_kernel()) is split
    races = []
    worst = sycl_oracle.deviations(make(), gen, races=races)
    wrong = {alias: err for alias, err in worst.items() if not err < 1e-13}
    assert not wrong, f'{len(wrong)} of {len(worst)} results: {wrong}'
    assert not races, races[0]


# one tensor for several readers

def _both_roles(first, second):
    """`C = A[first] A[second]`: the image staged for one reader is what the
    other is offered."""
    def make():
        a, c = _tensor('A', (8, 8)), _tensor('C', (8, 8))
        return [_setting_the_lanes(8), _product(c, (a, first), (a, second))]
    return make


def _chain():
    """`T[i,k,j] = A[i,k,l] B[l,j]`, `C[i,j] = T[i,k,j] D[k]`: the first has
    `k` on the blocks, the second `j`.  `C` is then added to, from a tensor
    and from `T` once more."""
    a, b = _tensor('A', (8, 5, 7)), _tensor('B', (7, 6))
    t, d = _tensor('T', (8, 5, 6), tmp=True), _tensor('D', (5,))
    c, e = _tensor('C', (8, 6)), _tensor('E', (6, 8))
    return [_setting_the_lanes(8),
            _product(t, (a, [0, 1, -1]), (b, [-1, 2])),
            _product(c, (t, [0, -1, 1]), (d, [-1])),
            _product(c, (e, [1, 0]), add=True),
            _product(c, (t, [0, -1, 1]), add=True)]


def _read_and_added_to():
    """`C += E C`: `C` as the operand the sum runs over, its rows on all
    sixteen lanes, and as what the product, its rows on eight of them, is
    added to."""
    c, e = _tensor('C', (8, 8)), _tensor('E', (8, 8))
    return [_setting_the_lanes(8),
            _product(c, (e, [0, -1]), (c, [-1, 1]), add=True)]


def _two_windows(*starts):
    """`C[i,j] = A[i,k,j+a] A[i,k,j+b]`: with one of the two on an odd
    column, its columns lie on the other block than the other window's."""
    def make():
        a = _tensor('A', (8, 3, 6))
        return [_setting_the_lanes(8), _product(_tensor('C', (8, 5)), *(
            (SubTensor(a, BoundingBox([0, 0, 0], [8, 3, 5]), [0, 0, start],
                       sliced=True), [0, -1, 1]) for start in starts))]
    return make


@pytest.mark.parametrize('make', [
    _both_roles([0, -1], [-1, 1]), _both_roles([-1, 1], [0, -1]),
    _both_roles([0, 1], [1, 0]), _both_roles([1, 0], [0, 1]), _chain,
    _read_and_added_to, _two_windows(0, 1), _two_windows(1, 0)],
    ids=['ik-kj', 'kj-ik', 'ij-ji', 'ji-ij', 'chain', 'added-to',
         'windows-01', 'windows-10'])
def test_one_tensor_for_several_readers(make):
    _check(make, 'oneapi-pvc')


@pytest.mark.parametrize('first, second', [([0, -1], [-1, 1]),
                                           ([-1, 1], [0, -1])],
                         ids=['ik-kj', 'kj-ik'])
def test_one_tensor_for_both_roles_over_several_sub_groups(first, second):
    """`C = A[first] A[second]` on 64 lanes, two sub-groups of 32.  A
    broadcast reaches the lanes of one, so the rows it reads lie in each of
    the two; the rows the product goes over lie on all 64."""
    def make():
        a, c = _tensor('A', (64, 64)), _tensor('C', (64, 6))
        columns = SubTensor(a, BoundingBox([0, 0], [64, 6]), [0, 0], sliced=True)
        views = [columns if target == [-1, 1] else a
                 for target in (first, second)]
        return [_product(c, *zip(views, (first, second)))]
    _check(make, 'oneapi-pvc', split=False, lanes=64)


@pytest.mark.parametrize('backend, arch', [
    ('cuda', 'sm_90'), ('hip', 'gfx942'), ('oneapi', 'pvc'), ('acpp', 'sm_90')])
def test_an_operand_with_the_rows_twice_is_refused(backend, arch):
    """`C[i] = A[i,i]`: the image spreads the rows and holds the columns whole,
    so the lane's own column is no slot that is the same on every lane."""
    a, c = _tensor('A', (8, 8)), _tensor('C', (8,))
    gen = Generator([_product(c, (a, [0, 0]))],
                    Context(arch=arch, backend=backend, fp_type=F64))
    with pytest.raises(InternalError, match='dimension 1 .* whole in every lane'):
        gen.generate()


# an operand's axes in every order

#: The extents of the destination's columns -- odd, so that the last round of
#: the two blocks is half full -- and of the axis the product sums over.
COLUMNS, SUMMED = 5, 3
AXES = {0: 'i', 1: 'j', -1: 'k'}


def _pairs():
    """The axes of the two operands of a product `C[i,j]`: of the one, `i`,
    `j` and the sum's `k` in every selection and order; of the other, every
    selection that supplies what the first lacks."""
    for n in range(1, 4):
        for first in itertools.permutations((0, 1, -1), n):
            for m in range(4):
                for second in itertools.combinations((0, 1, -1), m):
                    if {0, 1} <= {*first, *second}:
                        yield first, second


PAIRS = list(_pairs())
#: Products to a kernel.
SHARE = 10
PARTS = range(-(-len(PAIRS) // SHARE))


def _products(part, rows=8, made=False, sliced=0):
    """`SHARE` of the pairs, a product each: `C = A B`, and `C = B A` every
    other time.  `made`: `A` a temporary, twice a tensor with its axes.
    `sliced`: `A` a window that begins at this number in the columns and in
    the summed axis, and `C` one that begins there in its columns."""
    extent = {0: rows, 1: COLUMNS, -1: SUMMED}
    out = [_setting_the_lanes(rows)]
    share = PAIRS[part * SHARE:(part + 1) * SHARE]
    for n, (first, second) in enumerate(share):
        name = '_'.join(''.join(AXES[a] for a in axes) or 'one'
                        for axes in (first, second))
        shape = [extent[a] for a in first]
        begin = [0 if a == 0 else sliced for a in first]
        whole = [s + b for s, b in zip(shape, begin)]
        a = _tensor(f'A_{name}', whole)
        if made:
            t = _tensor(f'T_{name}', whole, tmp=True)
            out.append(_product(t, (a, range(len(whole))),
                                (_tensor(f'two_{name}', ()), [])))
            a = t
        view = SubTensor(a, BoundingBox([0] * len(shape), shape), begin,
                         sliced=whole != shape)
        b = _tensor(f'B_{name}', [extent[x] for x in second])
        c = SubTensor(_tensor(f'C_{name}', (rows, COLUMNS + sliced)),
                      BoundingBox([0, 0], [rows, COLUMNS]), [0, sliced],
                      sliced=bool(sliced))
        operands = [(view, first), (b, second)]
        out.append(_product(c, *(operands[::-1] if n % 2 else operands)))
    return out


@pytest.mark.parametrize('part', PARTS)
@pytest.mark.parametrize('where, rows', [
    ('oneapi-pvc', 8), ('oneapi-pvc', 16), ('acpp-pvc', 8)])
def test_a_tensor_with_its_axes_in_any_order(where, rows, part):
    _check(lambda: _products(part, rows), where, rows=rows)


@pytest.mark.parametrize('part', PARTS)
def test_a_temporary_with_its_axes_in_any_order(part):
    """The image a product leaves is spread for that product: another order
    of the axes needs an image of its own, or a broadcast."""
    _check(lambda: _products(part, made=True), 'oneapi-pvc')


@pytest.mark.parametrize('part', PARTS)
@pytest.mark.parametrize('sliced', [1, 2])
def test_a_window_with_its_axes_in_any_order(sliced, part):
    """A window that begins within a round of the two blocks has its columns
    on the other block than the tensor has them; one that begins with a round
    has them on the same, a slot further."""
    _check(lambda: _products(part, sliced=sliced), 'oneapi-pvc')


# weighted sums over the points of a face

WEIGHTS = np.arange(1.0, 26.0).reshape(5, 5)


def _front(rows):
    """`F = Q * Q`, `Q[j,p,X,V] = CeR[j,p,k] qt[k,X,V]`: values at 5 x 5
    points of 3 quantities `V`, squared.  `k` has more rows than `j` and sets
    the lanes."""
    wide = 2 * rows - 1
    qk, cer = _tensor('Qk', (wide, 5, 3)), _tensor('CeR', (rows, 5, wide))
    cft = _tensor('Cft', (5, 5), data=WEIGHTS / 7)
    qt = _tensor('qt', (wide, 5, 3), tmp=True)
    q = _tensor('Q', (rows, 5, 5, 3), tmp=True)
    f = _tensor('F', (rows, 5, 5, 3), tmp=True)
    return f, [_product(qt, (qk, [0, -1, 2]), (cft, [1, -1])),
               _product(q, (cer, [0, 1, -1]), (qt, [-1, 2, 3])),
               _product(f, (q, [0, 1, 2, 3]), (q, [0, 1, 2, 3]))]


def _scaled(rows, t):
    """`G = lseg T`."""
    return _product(_tensor('G', (rows, 3)), (_tensor('lseg', ()), []),
                    (t, [0, 1]))


def _at_once(rows):
    """`G[j,V] = lseg W[p,X] F[j,p,X,V]`: the columns `V` last of four."""
    f, products = _front(rows)
    t = _tensor('T', (rows, 3), tmp=True)
    return products + [
        _product(t, (f, [0, -1, -2, 1]),
                 (_tensor('W', (5, 5), data=WEIGHTS), [-1, -2])),
        _scaled(rows, t)]


def _in_two_steps(rows):
    """The same with `W[p,X] = u[p] w[X]`, a sum over `p` and one over `X`."""
    f, products = _front(rows)
    a = _tensor('A', (rows, 5, 3), tmp=True)
    s = _tensor('S', (5,), tmp=True)
    return products + [
        _product(a, (f, [0, -1, 1, 2]),
                 (_tensor('u', (5,), data=WEIGHTS[0]), [-1])),
        _product(s, (_tensor('lseg', ()), []),
                 (_tensor('w', (5,), data=WEIGHTS[0] / 10), [0])),
        _product(_tensor('G', (rows, 3)), (a, [0, -1, 1]), (s, [-1]))]


def _by_a_diagonal(rows):
    """The weights as a diagonal matrix over the rows, `W[j,i,p,X]`."""
    f, products = _front(rows)
    w = _tensor('W', (rows, rows, 5, 5),
                data=np.einsum('ij,pX->ijpX', np.eye(rows), WEIGHTS))
    t = _tensor('T', (rows, 3), tmp=True)
    return products + [
        _product(t, (w, [0, -1, -2, -3]), (f, [-1, -2, -3, 1])),
        _scaled(rows, t)]


@pytest.mark.parametrize('kernel', [_at_once, _in_two_steps, _by_a_diagonal])
@pytest.mark.parametrize('where', [*SPLIT, *ONE_LEVEL])
def test_the_weighted_sums(where, kernel):
    if kernel is _by_a_diagonal and where == 'acpp-pvc':
        pytest.skip('selects nested deeper than Python parses')
    _check(lambda: kernel(8), where, split=where in SPLIT)


@pytest.mark.parametrize('kernel', [_at_once, _in_two_steps])
def test_the_weighted_sums_on_32_lanes(kernel):
    _check(lambda: kernel(16), 'oneapi-pvc', rows=16)


# SeisSol's own

@pytest.mark.parametrize('order', [3, 4])
def test_a_flux_of_eight_fused_simulations(order):
    """`gpu_fsgFlux`, `I[s,b,q] += T[b,s] n[q] scale`: the eight simulations
    `s` are the rows, and the basis functions `b` the columns that lie on the
    two blocks.  `T` comes out of shared memory with `b` in front."""
    kernel = 'gpu_fsgFlux[0]'
    flux, = [w for w in suite.from_dump(
        BENCH / 'data' / 'seissol63' / 'oneapi' / f'elastic-{order}-d-s8.json.xz',
        pattern='gpu_fsgFlux*') if w.name == kernel]
    _check(flux.descrs, 'oneapi-pvc')

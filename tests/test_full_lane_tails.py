# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.full_lane_tails`: the ragged end of a lead dimension on every lane.

On by default.  On, the tail block of a multiplication computes on the whole
wave and only its memory accesses are held to the lanes that hold data
(`LeadIndex.valid`) -- which under ESIMD turns a 24-wide vector, issued as
16 + 8, into a 32-wide one issued once.  Held here: that it is on unless
turned off, what it changes where it applies, that it does not apply where
the lanes past the window are another slice's rows (a lead origin shift, or
an accumulator image larger than the window), that what it computes beside
the window stays out of a destination larger than the window, and that a
store which writes the end of a slice whole leaves the rows before it alone.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import UNSUPPORTED
from harness.accesses import access
from harness.compare import apart
from small_lists import Operations
from tensorforge.backend.instructions.compute.multilinear import (
    MultilinearInstruction)
from tensorforge.backend.instructions.memory.store import StoreRegToGlb
from tensorforge.backend.symbol import SymbolType
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import registry
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator

CASES = Path(__file__).resolve().parent / "cases"


def _module(name):
    path = next(CASES.rglob(f'{name}.py'))
    spec = importlib.util.spec_from_file_location('tf_flt__' + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _kernel(descrs, backend='esimd', arch='pvc', dtype=Datatype.F32, **opts):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen = Generator(descrs, Context(arch=arch, backend=backend, fp_type=dtype,
                                        options=Options(**opts)))
        gen.generate()
    # the kernel's name is a hash of its source, the options line names what
    # was asked: neither is what these tests compare
    return re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', gen.get_kernel())


def test_on_by_default():
    assert registry()['full_lane_tails'].default is True


def test_the_tail_computes_on_the_whole_wave_under_esimd():
    """`local_flux`: 56 rows on 32 lanes, a tail of 24.  Off, the accumulator
    is written as a `select<24>` of its register array -- an update, or the
    sum the forward pass leaves of the updates; on, none is, and the
    operator's rows are read 24 wide into a zeroed 32-wide vector."""
    mod = _module('local_flux')
    off = _kernel(mod.descr_list(), full_lane_tails=False)
    on = _kernel(mod.descr_list(), full_lane_tails=True)
    narrow_update = re.compile(r'\bi?r\d+\.template select<24, 1>\(\d+\) =')
    assert narrow_update.search(off)
    assert not narrow_update.search(on), 'the accumulator tail is 32 wide'
    assert 'template select<24, 1>(0) = ' in on, 'the read stays 24 wide'


def test_a_lead_origin_shift_keeps_the_tail_narrow():
    """Theta: the window starts inside a register block, and the lanes past
    its end in the next block are the tensor's next rows.  The code is the
    same; the listing is not quite: with the tail on every lane the product
    promises zeros past its rows (`PromisedZeros`), an instruction that
    emits nothing but the line naming it."""
    mod = _module('lead_window_spans_two_blocks')

    def code(kernel):
        return re.sub(r'\n[ \t]*//[^\n]*', '', kernel)
    assert (code(_kernel(mod.descr_list(), full_lane_tails=True))
            == code(_kernel(mod.descr_list(), full_lane_tails=False)))


def test_spmd_keeps_only_the_memory_to_the_tail():
    """The same tail under SPMD: no branch around the block, the operator read
    folded to `lane < 24 ? p[i] : 0`, and the updates of the accumulator's
    padding lanes unguarded -- so the scheduler can look across them."""
    mod = _module('local_flux')
    # Unprepared, because the predicate below is what a tail does to a read
    # of the operand *as the frontend described it*.  Stored in the SIMT
    # interleave the tail needs none: the lanes past the data reach the
    # order's own padding, which is stored and is zero
    # (`Symbol._interleaved_load`).
    off = _kernel(mod.descr_list(), backend='cuda', arch='sm_100',
                  full_lane_tails=False, prepare_operands=False)
    on = _kernel(mod.descr_list(), backend='cuda', arch='sm_100',
                 full_lane_tails=True, prepare_operands=False)
    guarded = re.compile(r'if \(v\d+_g\)')
    assert len(guarded.findall(on)) < len(guarded.findall(off)) / 10
    assert re.search(r'v\d+_g \? \(glb_m0\[', on), 'the read keeps its lanes'
    assert not re.search(r'v\d+_g \? \(glb_m0\[', off)


def _guarded_reads(kernel, operand):
    """Branches on a lane guard with a read of `operand` right inside."""
    lines = kernel.splitlines()
    return sum(1 for i, line in enumerate(lines)
               if re.search(r'if \(v\d+_g\) \{', line)
               and any(re.search(access(operand), x)
                       for x in lines[i + 1:i + 5]))


def test_a_transfer_into_registers_reads_its_tail_on_every_lane():
    """`chain_five`: a 56-row operand into registers, on 32 lanes.  Off, the
    tail block of the transfer is a loop in a branch on the lane; on, the loop
    stands alone and reads `lane < 24 ? p[i] : 0`, zeros into the image's
    padding."""
    mod = _module('chain_five')
    off = _kernel(mod.descr_list(), backend='cuda', arch='sm_86',
                  full_lane_tails=False, inline_pir_values=True)
    on = _kernel(mod.descr_list(), backend='cuda', arch='sm_86',
                 full_lane_tails=True, inline_pir_values=True)
    folded = re.compile(r'v\d+_g \? \(__ldcg\(&' + access('peel_glb_m0'))
    assert folded.search(on) and not folded.search(off)
    assert _guarded_reads(off, 'peel_glb_m0') and not _guarded_reads(
        on, 'peel_glb_m0')


def _slice_accumulation():
    """`t = A v` over 64 rows, then `t[0:40] += B w` into the image that
    already holds `t`, then `D = t`: the accumulator of the second product is
    a 40-row window of a 64-row image, so lanes 8..31 of its last block are
    `t`'s rows 40..63."""
    def tensor(shape, alias, tmp=False, addressing=Addressing.PTR_BASED):
        return Tensor(shape, addressing, BoundingBox([0] * len(shape), list(shape)),
                      alias=alias, is_tmp=tmp, datatype=Datatype.F32)
    t = tensor([64, 9], 't', tmp=True, addressing=Addressing.STRIDED)
    window = SubTensor(t, BoundingBox([0, 0], [40, 9]))
    return [
        MultilinearDescr(dest=SubTensor(t),
                         ops=[SubTensor(tensor([64, 64], 'A', addressing=Addressing.NONE)),
                              SubTensor(tensor([64, 9], 'v'))],
                         target=[[0, -1], [-1, 1]], permute=[[0, 1], [0, 1]]),
        MultilinearDescr(dest=window,
                         ops=[SubTensor(tensor([40, 40], 'B', addressing=Addressing.NONE)),
                              SubTensor(tensor([40, 9], 'w'))],
                         target=[[0, -1], [-1, 1]], permute=[[0, 1], [0, 1]],
                         add=True),
        MultilinearDescr(dest=SubTensor(tensor([64, 9], 'D')), ops=[SubTensor(t)],
                         target=[[0, 1]], permute=[[0, 1]]),
    ]


def test_an_accumulation_into_a_slice_of_an_image_keeps_the_tail_narrow():
    """The space-time predictor's shape without the shift: the window's end
    is not the image's, so a full-lane tail would overwrite `t[40:64]`."""
    try:
        off = _kernel(_slice_accumulation(), full_lane_tails=False)
    except UNSUPPORTED as exc:  # pragma: no cover - shape not lowerable
        import pytest
        pytest.skip(f'the slice accumulation does not lower: {exc}')
    on = _kernel(_slice_accumulation(), full_lane_tails=True)
    # the 40-row window's tail is 8 lanes; its update stays 8 wide
    assert re.search(r'select<8, 1>', off)
    assert re.search(r'select<8, 1>', on), on


def _padded_local_flux():
    """`local_flux` with its result stored as the whole `64 x 9`: the box is
    the tensor, 56 rows are computed, and the store promises zeros beyond."""
    mod = _module('local_flux')
    made = mod._tensor

    def tensor(shape, alias, *args, **kwargs):
        if alias == 'R':
            kwargs['bbox'] = None
        return made(shape, alias, *args, **kwargs)
    mod._tensor = tensor
    try:
        return mod.descr_list()
    finally:
        mod._tensor = made


def test_a_zero_filled_tail_is_written_whole():
    """The rows after the 56 computed ones are zero-filled by the store
    anyway: the tail writes them in its own write, padding lanes zeroed --
    under ESIMD a merge and a 32-wide write where off has 16 + 8 and a fill
    nest -- and the fill nest has nothing left to do.  Under SPMD the run's
    trips keep `R` in a register and store it whole behind the last: its rows
    past the 56 are the zeros it holds there, the tail on every lane or not.
    What the first face writes ahead of the run, the rows a lane holds and
    the zeros past them, the first trip reads from the registers it came
    from, and that write goes."""
    off = _kernel(_padded_local_flux(), full_lane_tails=False)
    on = _kernel(_padded_local_flux(), full_lane_tails=True)
    assert 'v' not in re.findall(r'v\d+_pad', off) and not re.search(r'v\d+_pad', off)
    assert re.search(r'v\d+_pad', on), on
    assert not re.search(r'simd<float, 24>\([^;]*\)\.copy_to\(glb_m2', on)
    cuda_off = _kernel(_padded_local_flux(), backend='cuda', arch='sm_100',
                       full_lane_tails=False)
    cuda = _kernel(_padded_local_flux(), backend='cuda', arch='sm_100',
                   full_lane_tails=True)
    zeros = re.compile(r'glb_m2\[[^\]]*\] = 0\.0f;')
    assert not zeros.search(cuda_off) and not zeros.search(cuda), 'no fill nest left'
    assert len(re.findall(r'glb_m2\[[^\]]*\] = ', cuda_off)) == 1, cuda_off
    assert len(re.findall(r'glb_m2\[[^\]]*\] = ', cuda)) == 1, cuda
    assert not re.search(r'= glb_m2\[', cuda), cuda


def test_a_tensor_stored_as_its_box_keeps_its_narrow_write():
    """Plain `local_flux`: 56 of 64 rows in the box, and stored as the box --
    there is no row after the tail to write."""
    mod = _module('local_flux')
    assert '_pad' not in _kernel(mod.descr_list(), full_lane_tails=True)


def test_a_window_ending_inside_the_data_keeps_its_narrow_write():
    """Theta: `D[20:35] +=` of a 64-row tensor.  An accumulation promises no
    zeros, and past row 35 are the tensor's own rows."""
    mod = _module('lead_window_spans_two_blocks')
    on = _kernel(mod.descr_list(), full_lane_tails=True)
    assert '_pad' not in on


@pytest.mark.parametrize('data,promised,whole', [
    ((0, 20), (0, 32), True),
    ((4, 20), (0, 32), True),       # rows 0 to 3 are owed zeros as well
    ((4, 20), (4, 32), False),      # they are another's
    ((4, 20), (1, 32), False),      # row 0 is
    ((36, 40), (32, 64), True),
    ((36, 40), (36, 64), False),
    ((36, 70), (32, 96), True),
    ((36, 70), (36, 96), False),    # rows 32 to 35 are, two rounds ahead
    ((0, 20), (0, 31), False),      # row 31 is
    ((0, 32), (0, 64), False),      # nothing is written in part
], ids=lambda v: str(v) if isinstance(v, bool) else f'{v[0]} to {v[1]}')
def test_a_tail_is_written_whole_where_its_rounds_are_all_the_store_s(
        data, promised, whole):
    """`_pad_writable` on 32 lanes: rows `data` written, zeros promised over
    the rest of `promised`."""
    this = SimpleNamespace(
        _context=Context(arch='sm_90', backend='cuda', fp_type=Datatype.F64,
                         options=Options()),
        _zero_fill=True, _lead_width=1, _num_threads=32)
    assert StoreRegToGlb._pad_writable(
        this, *(BoundingBox([lo, 0], [hi, 9])
                for lo, hi in (data, promised))) is whole


def _of_eight_rows(ops):
    """Eight lanes, in which the slice begins in the middle."""
    ops.product('Z', 'X', 'R', at=(4, 0, 4, 4), rows=3)
    ops.product('Y', 'B', 'S')


def _behind_a_product(ops):
    ops.product('Y', 'B', 'S')
    ops.product('Z', 'X', 'R', at=(4, 0, 4, 4), rows=3)


def _in_place(ops):
    ops.product('Z', 'Z', 'R', at=(4, 0, 4, 4), rows=3)
    ops.product('Y', 'B', 'S')


def _of_forty_rows(ops):
    """The second round of 32 lanes: rows 32 to 35 are another's."""
    ops.product('W', 'V', 'R', at=(36, 0, 28, 4), rows=20)
    ops.product('U', 'V', 'S')


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', ['sm_90', 'sm_120', 'gfx942', 'gfx1250'])
@pytest.mark.parametrize('stated', [
    _of_eight_rows, _behind_a_product, _in_place, _of_forty_rows],
    ids=lambda f: f.__name__.strip('_'))
def test_the_rows_before_a_slice_stay_as_they_were(stated, arch, datatype):
    """`Z[4:8, 0:4] = X[0:3] R`: row 7 is owed a zero, which goes with the
    data, and rows 0 to 3 are nobody's here."""
    ops = Operations(datatype=datatype,
                     shapes={name: (64, 8) for name in 'UVW'})
    stated(ops)
    assert ops.wrong(arch) == {}


# --------------------------------------------------------------------------- #
# what a window leaves out
# --------------------------------------------------------------------------- #


def _host():
    path = CASES.parent.parent / 'tools' / 'host' / 'corpus_check.py'
    spec = importlib.util.spec_from_file_location('tf_flt_corpus_check', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOST = _host()
GEMM = dict(target=[[0, -1], [-1, 1]], permute=[[0, 1], [0, 1]])


def _beside(shape):
    """Four faces into `R`, `64 x 9` and stored as its whole box, of which 56
    rows are computed.  `past`: `R (+)= T[0:56] C_f`, `T = A_f B` of 64 rows,
    whose image holds rows 56..63 of `T` in the lanes past the window.
    `before`: `R (+)= T[8:56] C_f`, `T` of 56 rows, rows 0..7 in the lanes
    before it.  `operator`: `R (+)= A_f[8:56] B`, the operator read from
    global memory, which the lanes before the window read whole.
    `interleaved`: `R (+)= A_f[0:40] B`, the operator of 64 rows stored two of
    a lane's side by side, which the lanes past the window read whole.  The
    operators carry numbers, so that every build reads the same matrices
    whatever order it stores them in."""
    rng = np.random.default_rng(5)

    def tensor(dims, alias, addressing=Addressing.STRIDED, box=None,
               is_tmp=False):
        data = (rng.uniform(-1.0, 1.0, size=tuple(dims))
                if addressing == Addressing.NONE else None)
        return Tensor(list(dims), addressing,
                      BoundingBox([0, 0], list(box or dims)), alias=alias,
                      is_tmp=is_tmp, datatype=Datatype.F64, data=data)

    head = 0 if shape == 'past' else 8
    b = tensor([64, 9], 'B', Addressing.PTR_BASED, box=[56, 9])
    r = tensor([64, 9], 'R', Addressing.PTR_BASED)
    out = []
    if shape in ('operator', 'interleaved'):
        rows, first, end = ((56, head, 56) if shape == 'operator'
                            else (64, 0, 40))
        for f in range(4):
            a = tensor([rows, 56], f'A{f}', Addressing.NONE)
            out.append(MultilinearDescr(
                dest=SubTensor(r),
                ops=[SubTensor(a, BoundingBox([first, 0], [end, 56])),
                     SubTensor(b)], add=f > 0, **GEMM))
        return out
    rows = 64 if shape == 'past' else 56
    t = tensor([rows, 9], 'T', is_tmp=True)
    for f in range(4):
        a = tensor([rows, 56], f'A{f}', Addressing.NONE)
        c = tensor([9, 9], f'C{f}', Addressing.PTR_BASED)
        out.append(MultilinearDescr(dest=SubTensor(t),
                                    ops=[SubTensor(a), SubTensor(b)], **GEMM))
        out.append(MultilinearDescr(
            dest=SubTensor(r),
            ops=[SubTensor(t, BoundingBox([head, 0], [56, 9])), SubTensor(c)],
            add=f > 0, **GEMM))
    return out


class _Beside(HOST.Kernel):
    def __init__(self, shape):
        self._shape = shape
        super().__init__(None, Datatype.F64, 'sm_86')

    def descrs(self):
        return _beside(self._shape)


BUILDS = {'written out': dict(merge_variants=False),
          'merged': dict(merge_variants=True)}


@pytest.mark.oracle
@pytest.mark.parametrize('build', list(BUILDS))
@pytest.mark.parametrize('shape', ['past', 'before', 'operator',
                                   'interleaved'])
def test_what_a_window_leaves_out_adds_nothing_to_the_destination(shape,
                                                                   build):
    """`R`'s rows outside those its products compute are zeros, on the host
    oracle against NumPy, which zero-fills an assignment's whole box.  The
    window computes on every lane, and the lanes beside it hold what the
    products there come to -- rows of `T`, or of the operator read whole --
    and not the zeros the accumulator is declared with; the epilogue that
    writes `R`'s box keeps them out (`MultilinearEpilogue`,
    `MultilinearInstruction._beside`)."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        kernel = _Beside(shape)
        got, runs = kernel.run(BUILDS[build])
        want = kernel.expected()
    assert runs == (0 if build == 'written out' else 1)
    wrong = sorted(key for key, value in want.items()
                   if apart(got[key], value) > 1e-9 * max(1.0, abs(value)))
    assert not wrong, wrong[:8]


def _operand(stype, image, window, zero_past=True):
    """An operand read over rows `window` of a symbol of `stype` whose image
    holds rows `image`, nine columns each."""
    view = SimpleNamespace(get_bbox=lambda: BoundingBox([image[0], 0],
                                                        [image[1], 9]))
    symbol = SimpleNamespace(stype=stype, zero_past=zero_past, data_view=view)
    return SimpleNamespace(symbol=symbol, offset=[0, 0],
                           bbox=BoundingBox([window[0], 0], [window[1], 9]))


def _multiplication(*operands, every_lane=True, numbers=False, path=False,
                    factor=False, first=0, width=1):
    """What `_beside` asks of a multiplication over rows `first` to 55, at
    `width` rows a lane; `numbers`: the first operand's memory holds some past
    them.  What its body says once it is written: `path`, that a matrix path
    computed it, and `factor`, that the first operand's factor may be a number
    past the rows."""
    this = SimpleNamespace(
        _lead_dims=[0], _ns=[(first, 56), (0, 9)], _ops=list(operands),
        _target=[[0, -1], [0, 1]][:len(operands)], _lead_width=width,
        _every_lane=path, _factor_past=factor,
        _full_lane_tail=lambda i, lo, hi: every_lane,
        _numbers_past=lambda axis: numbers)
    this._zero_past = lambda op, axis: MultilinearInstruction._zero_past(
        this, op, axis)
    this._eff_offset = lambda op, axis: operands[op].offset[axis]
    this._end_of_rows = lambda op, axis: MultilinearInstruction._end_of_rows(
        this, op, axis)
    return this


@pytest.mark.parametrize('stype,image,zero_past,numbers,reads_zero', [
    (SymbolType.SharedMem, (0, 64), None, False, True),
    (SymbolType.Global, (0, 64), None, True, False),
    (SymbolType.Register, (0, 56), True, False, True),
    (SymbolType.Register, (0, 64), True, False, False),
    (SymbolType.Register, (0, 56), False, False, False),
], ids=['memory', 'memory read whole', 'an image ending with the window',
        'an image with rows past it', 'an image nobody vouched for'])
def test_an_operand_reads_zero_past_its_window_where_nothing_lies_there(
        stype, image, zero_past, numbers, reads_zero):
    """Rows 0..55 read: memory holds the read to them or has zeros past them,
    an image of the 56 rows holds the zeros its producer said it does past
    them, and one of 64 holds rows 56..63 there
    (`MultilinearInstruction._zero_past`)."""
    region = _operand(stype, image, (0, 56), zero_past)
    this = _multiplication(region, numbers=numbers)
    assert this._zero_past(0, 0) is reads_zero


def test_only_the_first_operand_is_stored_in_an_order_of_the_kernel_s():
    """The numbers past the window are asked of the first operand alone."""
    region = _operand(SymbolType.Global, (0, 64), (0, 56), None)
    assert _multiplication(region, region, numbers=True)._zero_past(1, 0)


def test_the_lanes_beside_a_window_computed_on_every_lane_are_told():
    """`_beside`: nothing where the window keeps to its rows; where it
    computes on every lane, the lanes before it, and those past it where an
    operand holds rows there."""
    def beside(every_lane, image):
        return MultilinearInstruction._beside(_multiplication(
            _operand(SymbolType.Register, image, (0, 56)),
            every_lane=every_lane))
    assert beside(False, (0, 64)) == {}
    assert beside(True, (0, 56)) == {0: (True, False)}
    assert beside(True, (0, 64)) == {0: (True, True)}


def test_the_lanes_beside_what_a_matrix_path_computed_are_told():
    """It computes on every lane whatever the nest would do with its tail,
    and an operand in memory is read there as well."""
    def beside(**said):
        return MultilinearInstruction._beside(_multiplication(
            _operand(SymbolType.SharedMem, (0, 56), (0, 56)),
            every_lane=False, **said))
    assert beside() == {}
    assert beside(path=True) == {0: (True, False)}
    assert beside(path=True, factor=True) == {0: (True, True)}


def test_the_rows_a_lane_computes_ahead_of_the_window_are_told():
    """With several rows a lane the first of the window's may stand inside a
    lane's vector, which the nest computes whole; its last rows it takes one
    by one."""
    def beside(first, width):
        return MultilinearInstruction._beside(_multiplication(
            _operand(SymbolType.Register, (0, 64), (0, 56)),
            every_lane=False, first=first, width=width))
    assert beside(8, 1) == beside(8, 2) == beside(8, 4) == {}
    assert beside(6, 4) == beside(7, 2) == {0: (True, False)}


def test_a_factor_the_lanes_past_the_rows_have_is_the_first_operand_s():
    """Whatever holds the operand, whose own rows end with the window here;
    the second one is asked for its own."""
    for stype in (SymbolType.SharedMem, SymbolType.Register):
        region = _operand(stype, (0, 56), (0, 56))
        assert _multiplication(region, region)._zero_past(0, 0)
        this = _multiplication(region, region, factor=True)
        assert not this._zero_past(0, 0)
        assert this._zero_past(1, 0)


@pytest.mark.parametrize('diagonal,stype,image,rows,number', [
    ([1.0, 1.0], SymbolType.SharedMem, (0, 64), 64, False),
    ([1.0, 1.0], SymbolType.Register, (0, 56), 56, False),
    ([2.5, 2.5], SymbolType.Register, (0, 64), 64, True),
    ([2.5, 2.5], SymbolType.Register, (0, 64), 56, True),
    ([1.0, 2.5], SymbolType.Register, (0, 64), 64, False),
], ids=['memory', 'an image ending with the rows', 'the sum has more steps',
        'an image of more rows than the sum has steps',
        'weights that differ'])
def test_a_diagonal_s_weight_is_a_number_past_the_rows_where_all_share_it(
        diagonal, stype, image, rows, number):
    """`_diagonal_past`: `C[i, j] = w_i B[i, j]` over 56 rows, in a sum of
    `rows` steps.  In registers `B` holds the rows `image`, from memory it is
    read in the lanes of the 56 alone."""
    this = _diagonal(_operand(stype, image, (0, rows)), rows)
    assert MultilinearInstruction._diagonal_past(this, diagonal) is number


def _diagonal(operand, steps):
    """`C[i, j] = w_i B[i, j]` over 56 rows, in a sum of `steps` steps."""
    this = _multiplication(_operand(SymbolType.Data, (0, 56), (0, 56)),
                           operand)
    this._ks = [(0, steps)]
    this._target = [[0, -1], [-1, 1]]
    this._opdim_to_nks = [['n0', 'k0'], ['k0', 'n1']]
    return this


def test_rows_a_window_offers_past_the_product_s_are_numbers():
    """`T[0:56] = B X` with 64 rows of `B` in its window, and in its image:
    the lanes past the 56 hold rows 56 to 63 (`_end_of_rows`).  So they do
    where the product is a diagonal's, which takes rows of `B` for the steps
    of the sum."""
    image = _operand(SymbolType.Register, (0, 64), (0, 64))
    assert not _multiplication(image)._zero_past(0, 0)
    this = _diagonal(image, 56)
    assert not this._zero_past(1, 0)
    assert MultilinearInstruction._diagonal_past(this, [2.5, 2.5])


@pytest.mark.parametrize('end,reads_zero', [(88, True), (89, False)])
def test_a_slice_of_an_image_is_followed_by_the_image_s_next_row(
        end, reads_zero):
    """Rows 32 to 87 read of an image that begins with them, and ends with
    them or not."""
    region = _operand(SymbolType.Register, (32, end), (0, 56))
    region.offset = [32, 0]
    assert _multiplication(region)._zero_past(0, 0) is reads_zero


def _operator(numbers, box=(64, 5), addressing=Addressing.NONE):
    return Tensor([64, 5], addressing, BoundingBox([0, 0], list(box)),
                  alias='A', datatype=Datatype.F64, data=numbers)


def _read(tensor, options=(), columns=(0, 3), window=40):
    """`tensor[0:window, columns]` as the first operand of a product of 40
    rows on 32 lanes."""
    context = Context(arch='sm_86', backend='cuda', fp_type=Datatype.F64,
                      options=Options(**dict(options)))
    lo, hi = columns
    this = SimpleNamespace(
        _context=context, _num_threads=32, _lead_width=1,
        _ns=[(0, 40), (0, 9)], _target=[[0, -1], [-1, 1]],
        _zero_pattern=MultilinearInstruction._zero_pattern,
        _ops=[SimpleNamespace(symbol=SimpleNamespace(obj=tensor),
                              offset=[0, lo],
                              bbox=BoundingBox([0, 0], [window, hi - lo]))])
    this._eff_offset = lambda op, axis: this._ops[op].offset[axis]
    this._end_of_rows = lambda op, axis: MultilinearInstruction._end_of_rows(
        this, op, axis)
    return this


def test_the_numbers_an_operator_has_past_the_window_are_looked_for():
    """`_numbers_past`: a number in rows 40..63 of the columns the product
    reads, whether or not the operand's window ends with the product, or
    numbers nobody told; not one in another column, none where the operator's
    box ends with the window, and not where the operand is an element's own or
    the host leaves it in its order, since every read of it is then held to
    the rows.  A copy the file defines is ordered whatever the host does
    (`_offer_order`)."""
    def past(*args, **kwargs):
        return MultilinearInstruction._numbers_past(_read(*args, **kwargs), 0)

    def with_one_at(row, column):
        numbers = np.zeros((64, 5))
        numbers[:40] = 1.0
        numbers[row, column] = 2.0
        return numbers
    assert past(_operator(with_one_at(40, 0)))
    assert past(_operator(with_one_at(63, 2)))
    assert past(_operator(with_one_at(63, 3)), columns=(1, 4))
    assert past(_operator(with_one_at(40, 0)), window=64)
    assert not past(_operator(with_one_at(39, 0)), window=64)
    assert past(_operator(None))
    assert not past(_operator(with_one_at(39, 0)))
    assert not past(_operator(with_one_at(63, 3)))
    assert not past(_operator(with_one_at(63, 0)), columns=(1, 4))
    assert not past(_operator(with_one_at(63, 0), box=(40, 5)))
    assert not past(_operator(None, addressing=Addressing.STRIDED))
    left = dict(options=dict(prepare_operands=False, pack_reads='block'))
    assert not past(_operator(with_one_at(40, 0)), **left)
    assert past(_operator(with_one_at(40, 0)), options=dict(
        prepare_operands=False, pack_reads='vector'))
    copy = _operator(with_one_at(40, 0))
    copy.residence = Residence.MODULE
    assert past(copy, **left)


# -- `Options.register_tails`: the tail of a transfer into registers ---------------- #

def _rows_into_registers(rows):
    """`D = I A` with `I` and `D` of `rows` rows and no padding -- their box
    their whole storage, so a transfer reads the whole box along the lead --
    and `A` nine by nine: `I` goes into registers, a row a lane."""
    def tensor(shape, alias):
        return Tensor(shape, Addressing.PTR_BASED,
                      BoundingBox([0] * len(shape), list(shape)),
                      alias=alias, datatype=Datatype.F32)
    return [MultilinearDescr(dest=SubTensor(tensor([rows, 9], 'D')),
                             ops=[SubTensor(tensor([rows, 9], 'I')),
                                  SubTensor(tensor([9, 9], 'A'))],
                             target=[[0, -1], [-1, 1]],
                             permute=[[0, 1], [0, 1]])]


#: `I`'s tail read under a select on the lane, or in a branch on it (`I` is
#: `m1`: the operands are named in order, the destination first).
_SELECT = re.compile(r'v\d+_g \? \((?:__ldcg\(&)?'
                     + access('(?:peel_|wrap_)?glb_m1'))


def _tail_form(kernel):
    selects = bool(_SELECT.search(kernel))
    branches = any(_guarded_reads(kernel, f'{p}glb_m1')
                   for p in ('', 'peel_', 'wrap_'))
    return selects, branches


def test_register_tails_is_auto_by_default():
    """auto by default: 20 unpadded rows on 32 lanes in the branch on
    NVIDIA, as asked for; `select` keeps the select.  Of the per-element
    kernel, here and below: the form with several elements holds columns."""
    from tensorforge.common.options import registry
    assert registry()['register_tails'].default == 'auto'
    asked = _kernel(_rows_into_registers(20), backend='cuda', arch='sm_90a',
                    register_tails='auto', multi_element='off')
    default = _kernel(_rows_into_registers(20), backend='cuda', arch='sm_90a',
                      multi_element='off')
    assert asked == default
    assert _tail_form(default) == (False, True)
    select = _kernel(_rows_into_registers(20), backend='cuda', arch='sm_90a',
                     register_tails='select', multi_element='off')
    assert _tail_form(select) == (True, False)


@pytest.mark.parametrize('mode', ['auto', 'branch'])
def test_a_one_slot_transfer_takes_the_branch_on_nvidia(mode):
    """20 unpadded rows on 32 lanes: the tail is the whole slot, read in a
    branch on the lane as a window of a padded column is, under `auto` and
    `branch` alike."""
    kernel = _kernel(_rows_into_registers(20), backend='cuda', arch='sm_90a',
                     register_tails=mode, multi_element='off')
    assert _tail_form(kernel) == (False, True)


def test_a_transfer_of_several_slots_keeps_the_select_under_auto():
    """56 rows: two slots; `auto` keeps the select, `branch` takes it."""
    auto = _kernel(_rows_into_registers(56), backend='cuda', arch='sm_90a',
                   register_tails='auto', multi_element='off')
    assert _tail_form(auto) == (True, False)
    branch = _kernel(_rows_into_registers(56), backend='cuda', arch='sm_90a',
                     register_tails='branch', multi_element='off')
    assert _tail_form(branch) == (False, True)


def test_auto_off_nvidia_keeps_the_select():
    auto = _kernel(_rows_into_registers(20), backend='hip', arch='gfx942',
                   register_tails='auto')
    select = _kernel(_rows_into_registers(20), backend='hip', arch='gfx942',
                     register_tails='select')
    assert auto == select


def test_the_explicit_vector_keeps_the_select():
    branch = _kernel(_rows_into_registers(20), register_tails='branch')
    select = _kernel(_rows_into_registers(20), register_tails='select')
    assert branch == select


def test_a_padded_column_is_read_in_its_branch_whatever_the_mode():
    """A window of a larger box -- 20 rows of 32 -- keeps the branch it
    always had: nothing to decide."""
    def tensor(shape, box, alias):
        return Tensor(shape, Addressing.PTR_BASED,
                      BoundingBox([0] * len(shape), list(box)),
                      alias=alias, datatype=Datatype.F32)
    padded = [MultilinearDescr(
        dest=SubTensor(tensor([32, 9], [32, 9], 'D'),
                       BoundingBox([0, 0], [20, 9])),
        ops=[SubTensor(tensor([32, 9], [32, 9], 'I'),
                       BoundingBox([0, 0], [20, 9])),
             SubTensor(tensor([9, 9], [9, 9], 'A'))],
        target=[[0, -1], [-1, 1]], permute=[[0, 1], [0, 1]])]
    kernels = {mode: _kernel(padded, backend='cuda', arch='sm_90a',
                             register_tails=mode, multi_element='off')
               for mode in ('select', 'auto', 'branch')}
    assert kernels['select'] == kernels['auto'] == kernels['branch']

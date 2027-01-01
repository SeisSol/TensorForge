# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A lane for each point, and the next element's points behind them.

Where no lane reads what another one computes (`lanes.a_lane_a_point`), a
kernel for twelve points runs on twelve lanes an element, and eight elements
fill three warps; at the vector unit's width twenty lanes of every warp would
hold no point.  A multiplication may begin in the middle of a wave then, and
no lane waits for it.  A kernel in which one lane takes what another has keeps
the lanes that can hand it over, and one of sums and products alone, which
waits for memory, has whole waves.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from small_lists import Operations
from tensorforge.common.context import Context, Options
from tensorforge.common.operation import MaxOperator, Operation as Op
from tensorforge.common.threads import MultLayout
from tensorforge.common.vm.lexic import CudaLexic
from tensorforge.generators import lanes
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig
from tensorforge.plan.descriptions import ElementwiseDescr
from tensorforge.reference import kernel_eval


def _backend(arch):
    return 'hip' if arch.startswith('gfx') else 'cuda'


def _list(points=12, columns=3, temporaries='T e', shapes=None, of=Op.EXP):
    """T = exp(A) + B, over what the kernel keeps to itself."""
    ops = Operations(
        flags='p', temporaries=temporaries, constants='K', by_cells='done',
        shapes={**{x: (points, columns) for x in ('A', 'B', 'C', 'T', 'done')},
                'K': (points, points), **{x: (columns,) for x in 'def'},
                **{x: () for x in 'gh'}, **(shapes or {})})
    ops.cellwise('T', of, 'A')
    ops.cellwise('T', Op.ADD, 'T', 'B')
    return ops


def _pointwise(*sizes):
    """And C = T T, point by point."""
    ops = _list(*sizes)
    ops.cellwise('C', Op.MUL, 'T', 'T')
    return ops


def _right(ops, gen, **how):
    races = []
    assert ops.wrong_in(gen, races, **how) == {}
    return races == []


def _text(gen):
    """The kernel, but for its name and what it says of its options."""
    return re.sub(r'//.*|_[0-9a-f]{16}', '', gen.get_kernel())


# -- how many ---------------------------------------------------------------- #

@pytest.mark.parametrize('arch,points,columns,mults', [
    ('sm_90', 12, 3, 21), ('sm_90', 16, 3, 16), ('sm_90', 20, 1, 11),
    ('sm_90', 25, 3, 10), ('sm_90', 33, 1, 7), ('sm_90', 42, 3, 6),
    ('sm_90', 100, 1, 2), ('sm_90', 354, 1, 1), ('sm_90', 700, 1, 1),
    ('gfx1100', 12, 3, 8), ('gfx942', 12, 3, 16), ('gfx942', 42, 3, 6),
    ('gfx942', 65, 1, 15)])
def test_an_element_has_as_many_lanes_as_points(arch, points, columns, mults):
    """And a block as many elements as leave no more than one lane in 32 of
    its waves without a point: under CUDA the most of eight waves, under HIP
    the fewest of two at least; or the ones that leave the fewest."""
    ops = _pointwise(points, columns)
    gen = ops.build(arch, backend=_backend(arch))
    assert gen.lanes == LaneConfig(points, points, 1, apart=True)
    assert kernel_eval.launch_geometry(gen.get_launcher()) == (points, mults)
    assert not re.search(r'__sync|barrier', _text(gen))
    assert _right(ops, gen, batch=2 * mults + 1, masked=(1,))


@pytest.mark.parametrize('points,asked,bounds', [
    (12, {}, '252, 2'), (20, {}, '220, 2'), (100, {}, '200, 2'),
    (160, {}, '160, 3'), (354, {}, '354, 1'), (700, {}, '700, 1'),
    (33, {'one_round_grid': False}, '231, 2'),
    (33, {'min_blocks_per_sm': 1}, '231, 1'),
    (33, {'min_blocks_per_sm': 0}, '231'),
    (33, {'lane_a_point': False}, '128, 1')])
def test_a_processor_holds_sixteen_waves_of_them(points, asked, bounds):
    """For which `ptxas` sizes the registers, unless it was told otherwise."""
    gen = _pointwise(points, 1).build('sm_90', multi_element='off', **asked)
    assert f'__launch_bounds__({bounds})' in gen.get_kernel()


def test_lanes_that_meet_have_the_registers_of_a_block():
    ops = _list()
    ops.product('C', 'K', 'T')
    gen = ops.build('sm_90', multi_element='off')
    assert re.search(r'__launch_bounds__\(\d+, 1\)', gen.get_kernel())


@pytest.mark.parametrize('arch,asked,blocks', [
    ('sm_90', {}, '(numElements0 + mults - 1) / mults'),
    ('sm_90', {'one_round_grid': False},
     'std::min(gridsize, (numElements0 + mults - 1) / mults)'),
    ('gfx942', {},
     'std::min(gridsize, (numElements0 + mults - 1) / mults)')])
def test_a_small_batch_has_less_in_a_block(arch, asked, blocks):
    """As many elements a block as the batch needs to be on all processors
    (`tests/cpp/block_mults.cpp`), and as many blocks as they fill: under
    CUDA at once, however many the device holds."""
    gen = _pointwise(33, 1).build(arch, _backend(arch), **asked)
    most, said = gen.launch_config().mults_per_block, gen.get_launcher()
    assert most > 4
    assert (f'const std::size_t mults = tensorforge::blockMults(numElements0, '
            f'{most}, processors, gridsize);') in said
    assert f'config.grid[0] = {blocks};' in said
    assert 'gridsize' in said[:said.index('blockMults')]
    assert 'config.block[1] = mults;' in said
    # What the device holds at once is asked of the largest block.
    assert re.search(rf'\bblock ?\(33, {most}, 1\)', said)


@pytest.mark.parametrize('mults', [1, 2, 6])
def test_a_kernel_in_a_smaller_block(mults, monkeypatch):
    """The kernel reads the size of its block as it runs."""
    ops = _pointwise(33, 1)
    gen = ops.build('sm_90')
    lanes, most = kernel_eval.launch_geometry(gen.get_launcher())
    assert mults < most
    monkeypatch.setattr(kernel_eval, 'launch_geometry',
                        lambda launcher: (lanes, mults))
    assert _right(ops, gen, batch=7)


def test_who_has_the_block_that_was_planned(monkeypatch):
    """Lanes that meet, one element a block, and a target whose runtime does
    not say how many processors a device has."""
    def planned(ops):
        gen = ops.build('sm_90')
        said = gen.get_launcher()
        return 'blockMults' not in said and (
            f'config.block[1] = {gen.launch_config().block[1]};' in said)
    meet = _list()
    meet.product('C', 'K', 'T')
    assert planned(meet) and planned(_pointwise(700, 1))
    assert not planned(_pointwise(33, 1))
    monkeypatch.setattr(CudaLexic, 'multiprocessor_count',
                        lambda self, var: None)
    assert planned(_pointwise(33, 1))


def test_a_body_that_knows_its_block_keeps_it(monkeypatch):
    """What a body was told of the launch is a number in its text."""
    read = Generator._launch_read
    monkeypatch.setattr(Generator, '_launch_read', lambda gen, section: (
        16, *read(gen, section)[1:]))
    said = _pointwise(33, 1).build('sm_90').get_launcher()
    assert 'config.block[1] = ' in said and 'blockMults' not in said


@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_a_product_that_sums_nothing_is_pointwise(arch):
    ops = _list(shapes={'S': (2, 2)})
    ops.scaled('C', 'T', 'S', (1, 1))
    gen = ops.build(arch, backend=_backend(arch))
    assert gen.lanes.apart and _right(ops, gen)


def _in_a_loop():
    ops = _list(of=Op.ABS)
    with ops.repeated('done', 5):
        ops.cellwise('T', Op.ADD, 'T', 1.0)
        ops.cellwise('done', Op.GT, 'T', 3.0)
    ops.cellwise('C', Op.MUL, 'T', 'T')
    return ops


def _by_a(function):
    def listed():
        ops = _list(of=Op.ABS)
        ops.cellwise('C', function, 'A', 'T')
        return ops
    return listed


@pytest.mark.parametrize('listed,apart', [
    (_in_a_loop, True), (_by_a(Op.DIV), True), (_by_a(Op.MUL), False),
    (_by_a(Op.MAX), False)], ids=['loop', 'division', 'product', 'larger'])
@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_a_lane_has_much_to_do_for_its_point(listed, apart, arch):
    """Or it waits for memory, which whole waves ask for several rows."""
    ops = listed()
    gen = ops.build(arch, backend=_backend(arch))
    assert gen.lanes.apart == apart and _right(ops, gen)


def test_a_multiplication_of_their_own_is_a_run_of_threads():
    """Twelve lanes are dealt out four to a wave where they have to meet."""
    apart, meeting = (MultLayout(12, 32, apart=on) for on in (True, False))
    assert apart.contiguous and not meeting.contiguous
    assert (apart.unit, meeting.unit) == (12, 4)
    assert (apart.mults_per_group, meeting.mults_per_group) == (1, 8)


# -- where a lane takes what another one has --------------------------------- #

def _the_largest_of_the_points(ops):
    ops.folded('d', 'T', 0, MaxOperator())


def _a_product(ops):
    ops.product('C', 'K', 'T')


def _a_product_of_what_is_given(ops):
    ops.product('C', 'K', 'A')


def _a_number_of_the_element(ops):
    ops.cellwise('g', Op.MUL, 'h', 2.0)


def _along_the_other_axis(ops):
    ops.cellwise('e', Op.MUL, 'f', 'f')
    ops.cellwise('C', Op.MUL, 'T', ('e', (1,)))


def _of_the_next_point(ops):
    here, there = (0, 0, 11, 3), (1, 0, 11, 3)
    ops._note(ElementwiseDescr(Op.COPY, ops._view('C', here),
                               [ops._view('T', there)]), '')
    ops._compute('C', lambda now: np.roll(now['T'], -1, axis=0), '', here)


@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
@pytest.mark.parametrize('more', [
    _the_largest_of_the_points, _a_product, _a_product_of_what_is_given,
    _a_number_of_the_element, _along_the_other_axis, _of_the_next_point],
    ids=lambda f: f.__name__.strip('_'))
def test_lanes_that_hand_on_values_are_the_wave_s(more, arch):
    ops = _list()
    more(ops)
    gen = ops.build(arch, backend=_backend(arch))
    assert not gen.lanes.apart and gen.lanes.num_threads in (16, 32)
    assert lanes.a_lane_a_point(ops.descriptions, gen._context) is None
    assert _right(ops, gen)


def _with_a_number_a_column(points=12):
    """The caller's, along another axis than the points.  On NVIDIA it is
    read from a copy in shared memory; on AMD one lane reads it and hands it
    on."""
    ops = _list(points)
    ops.cellwise('C', Op.MUL, 'T', ('f', (1,)))
    return ops


def _on_half_a_warp():
    """Whose lanes a barrier could hold."""
    return _with_a_number_a_column(16)


def _of_what_some_elements_have():
    ops = _list()
    ops.maximum('T', 'A', 'B', when='p')
    ops.cellwise('C', Op.MUL, 'T', 'T')
    return ops


@pytest.mark.parametrize('stated,arch,options', [
    (_with_a_number_a_column, 'sm_90', {}), (_on_half_a_warp, 'sm_90', {}),
    (_with_a_number_a_column, 'gfx942', {}),
    (_of_what_some_elements_have, 'sm_90', dict(keep_own=False))],
    ids=['by_a_copy', 'on_half_a_warp', 'by_one_lane', 'by_a_barrier'])
def test_what_only_the_body_says_builds_the_kernel_again(stated, arch,
                                                         options):
    """The operations are pointwise, and what the kernel does for one of them
    is not: it is the one that is built where no lane is asked for a point
    of its own."""
    ops, options = stated(), dict(options, backend=_backend(arch))
    gen = ops.build(arch, **options)
    assert lanes.a_lane_a_point(ops.descriptions, gen._context)
    assert not gen.lanes.apart and _right(ops, gen)
    assert _text(gen) == _text(stated().build(arch, lane_a_point=False,
                                              **options))


def test_what_stays_with_a_lane_keeps_its_lanes():
    """The same under a condition of the element's, in registers."""
    ops = _of_what_some_elements_have()
    gen = ops.build('sm_90')
    assert gen.lanes.apart and _right(ops, gen, batch=9)


# -- who asks for something else --------------------------------------------- #

@pytest.mark.parametrize('arch,backend,options,count', [
    ('sm_90', 'cuda', dict(lane_a_point=False), 32),
    ('sm_90', 'cuda', dict(lanes_per_mult=16), 16),
    ('sm_90', 'cuda', dict(lanes_per_mult=12), 12),
    ('sm_86', 'acpp', {}, 32), ('pvc', 'oneapi', {}, 16)],
    ids=['off', 'lanes_per_mult', 'a_group_of_waves', 'acpp', 'oneapi'])
def test_a_count_that_was_asked_for_is_kept(arch, backend, options, count):
    """And a sub-group of SYCL's may end with the row of its group."""
    gen = _pointwise().build(arch, backend=backend, **options)
    assert not gen.lanes.apart and gen.lanes.num_threads == count


@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_barriers_that_the_builders_place_are_for_whole_waves(arch):
    """One for a copy in shared memory stands in a loop over the elements,
    which the lanes of a wave go through a different number of times."""
    ops = _with_a_number_a_column()
    gen = ops.build(arch, backend=_backend(arch), enable_sync_block_opt=False)
    assert not gen.lanes.apart and _right(ops, gen)


def test_more_points_than_a_block_has_threads():
    context = Context(arch='sm_90', backend='cuda', fp_type=_list().datatype,
                      options=Options())
    assert [lanes.a_lane_a_point(_pointwise(points).descriptions, context)
            is None for points in (1024, 1025)] == [False, True]


def test_a_kernel_of_points_has_no_twin_of_fewer_lanes():
    """`Options.lanes_dispatch`: its registers are few already, and none is
    built to find that out.  At the width of a warp the same operations have
    one."""
    def twin(on):
        ops = _list(32, 1)
        ops.cellwise('T', Op.EXP, 'T')
        ops.cellwise('T', Op.LOG, 'T')
        ops.cellwise('C', Op.MUL, 'T', 'T')
        gen = ops.build('sm_100a', lane_a_point=on)
        return 'narrow' in gen.kernel_info(), gen.built._narrow_refused

    assert twin(True) == (False, None)
    assert twin(False) == (True, None)

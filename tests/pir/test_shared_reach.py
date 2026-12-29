# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The launch asks for the shared memory that the lanes read.

A lane past the last row of an operand reads on behind it and drops what it
finds: mostly the next column, or the buffer behind.  Behind the last buffer
of the block's last multiplication it is what the launch did not ask for.  No
number shows it, so three things are held to each other here: how far the
finished body goes (`pir.reach`), what the launch asks for
(`Generator._make_launch_config`), and what the lanes touch on the host
oracle, which has the end of the block's memory from the launcher
(`kernel_eval.Stray`).  Every test that judges a kernel by its numbers asks
the last one as well (`harness`, `small_lists`).

Ahead of the block's first buffer nothing is either, and there the placement
leaves the room (`Generator._settle`).
"""

from __future__ import annotations

import re

import pytest

import conftest
import seissol_suite as suite
from harness import oracle, runner
from harness.subject import Subject, Verdict
from small_lists import Operations
from tensorforge.backend.pir import reach
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, LaneAxis, MemSpace,
                                          RegisterLayout, ScalarType)
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.options import Options
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

# --------------------------------------------------------------------------- #
# How far a body reads
# --------------------------------------------------------------------------- #

LANES, MULTS = 32, 4


class _Body:
    """A body of loads from shared memory, its buffers placed by hand: those
    of the block from 0 on, those of a multiplication from `MINE` on."""

    BLOCK, MULT, MINE, STRIDE = 'theBlock', 'mine', 256, 64

    def __init__(self, fptype=Datatype.F64, context=None):
        self.fptype = fptype
        self.b = IRBuilder(fptype=fptype, arena=self.MULT, context=context)
        self.lane = self.b.thread_id('x')

    def buffer(self, size, offset=0, arena=BLOCK, elem=None, **more):
        return self.b.alloc(elem or self.fptype, (size,), MemSpace.SHARED,
                            hint='tile', arena=arena, offset=offset, **more)

    def plus(self, a, b):
        return self.b.op('add', INDEX, a, b, hint='i')

    def times(self, a, b):
        return self.b.op('mul', INDEX, a, b, hint='i')

    def overrun(self, end, mine=MINE, **more) -> reach.Overrun:
        return reach.overrun(
            self.b.finish(),
            {self.BLOCK: (0, 0), self.MULT: (mine, self.STRIDE)}, end,
            {'x': LANES, 'y': MULTS}, self.fptype.size(), **more)


@pytest.mark.parametrize('rows,columns', [(20, 3), (32, 3), (35, 15)])
def test_a_column_read_by_every_lane_ends_a_wave_behind_its_start(rows,
                                                                  columns):
    """The last of `columns` columns of `rows`, by every lane: the ones past
    the rows are past the operand, and past the block where nothing is behind
    it."""
    body = _Body()
    a = body.buffer(rows * columns)
    for k in range(columns):
        body.b.load(a, body.plus(body.lane, k * rows))
    found = body.overrun(rows * columns)
    past = max(0, LANES - rows)
    assert found == reach.Overrun(past, (('tile', past),) if past else ())
    assert body.overrun(rows * columns + past) == reach.Overrun(0)


def test_what_holds_a_load_to_the_rows_holds_it_to_the_memory():
    """A condition around it, either arm, and one of its own."""
    rows = 20
    for hold in range(4):
        body = _Body()
        a = body.buffer(rows)
        below = body.b.op('lt', BOOL, body.lane, rows, hint='g')
        beyond = body.b.op('ge', BOOL, body.lane, rows, hint='g')
        if hold == 0:
            with body.b.if_(below):
                body.b.load(a, body.lane)
        elif hold == 1:
            body.b.load(a, body.lane, predicate=below)
        else:
            arms = body.b.if_else(beyond if hold == 2 else below, ())
            with arms.then():
                body.b.const(1.0)
            with arms.otherwise():
                body.b.load(a, body.lane)
        # The else arm of `below` is for the lanes past the rows.
        assert body.overrun(rows).elements == (LANES - rows) * (hold == 3)


def test_a_condition_that_cannot_be_read_holds_nothing_back():
    body = _Body()
    a = body.buffer(20)
    with body.b.if_(body.b.rawexpr('mask[{0}]', body.lane, type_=BOOL)):
        body.b.load(a, body.lane)
    assert body.overrun(20) == reach.Overrun(12, (('tile', 12),))


def test_the_trips_of_a_loop_count():
    """`a[lane + 20 k]` for `k` of four trips, held to the rows in the last
    of them or not at all."""
    for held in (False, True):
        body = _Body()
        a = body.buffer(80)
        with body.b.for_(0, 4) as loop:
            at = body.plus(body.lane, body.times(loop.induction, 20))
            before = body.b.op('lt', BOOL, at, 80, hint='g')
            body.b.load(a, at, predicate=before if held else None)
        assert body.overrun(80).elements == (0 if held else 12)


def test_the_last_multiplication_is_the_one_that_ends_the_block():
    """A buffer of the multiplication's own: in front of the next one's in
    all but the last, whatever is behind it there."""
    body = _Body()
    body.b.load(body.buffer(20, offset=40, arena=body.MULT), body.lane)
    end = body.MINE + MULTS * body.STRIDE
    assert body.overrun(end).elements == 40 + LANES - body.STRIDE
    assert body.overrun(end + 8).elements == 0


def test_the_last_stage_of_a_ring_is_the_farthest():
    body = _Body()
    a = body.buffer(20, offset='16 + ({0}) * 20', stages=3,
                    stage=body.b.const(1, INDEX))
    body.b.load(a, body.lane)
    assert body.overrun(16 + 60).elements == LANES - 20


def test_a_column_out_of_a_table_of_the_file():
    """A gathered column (`ell_gather`): its number is in a table, and only
    the entries that are asked for count."""
    body = _Body()
    a = body.buffer(60)
    with body.b.for_(0, 2) as loop:
        column = body.b.rawexpr('columns[{0}]', loop.induction, type_=INDEX)
        body.b.load(a, body.plus(body.lane, body.times(column, 20)))
    tables = {'columns': (0, 1, 2)}
    assert body.overrun(60, tables=tables).elements == 0
    assert body.overrun(40, tables=tables).elements == LANES - 20
    # A table that nobody handed over: the address is not known.
    assert body.overrun(60) == reach.Overrun(0, unread=1)


def test_a_loop_whose_trips_nobody_knows_is_not_guessed():
    body = _Body()
    a = body.buffer(60)
    trips = body.b.rawexpr('several', type_=INDEX)
    with body.b.for_(0, trips) as loop:
        body.b.load(a, body.plus(body.lane, body.times(loop.induction, 20)))
    assert body.overrun(20) == reach.Overrun(0, unread=1)


@pytest.mark.parametrize('filled,past', [(None, LANES - 20), (20, 0)])
def test_a_message_of_the_explicit_vector_reads_the_lanes_it_fills(filled,
                                                                   past):
    """Under ESIMD one load is a run of elements from one address on, or one
    element a lane at theirs, and says how many lanes it fills."""
    esimd = Context(arch='pvc', backend='esimd', fp_type=Datatype.F64)
    for run in (True, False):
        body = _Body(context=esimd)
        a = body.buffer(40)
        lanes = 0 if run else body.b.lane_index(LANES)
        body.b.load(a, body.plus(lanes, 20), valid=filled,
                    layout=RegisterLayout((LaneAxis(LANES, 1),)))
        assert body.overrun(40, simd=True).elements == past


@pytest.mark.parametrize('filled', [None, 5, 6])
def test_the_lanes_of_a_spaced_message_are_apart(filled):
    """A column a lane, `B[k, j]` with `j` on the lanes: the last lane that is
    filled reads the farthest."""
    body = _Body(context=Context(arch='pvc', backend='esimd',
                                 fp_type=Datatype.F64))
    a = body.buffer(40)
    body.b.load(a, 3, valid=filled, spacing=8,
                layout=RegisterLayout((LaneAxis(LANES, 1),)))
    last = 3 + 8 * ((filled or LANES) - 1)
    assert body.overrun(40, simd=True).elements == max(0, last + 1 - 40)


@pytest.mark.parametrize('left_out,ahead', [(None, 3), (1, 2), (3, 0)])
def test_a_message_of_the_explicit_vector_leaves_out_what_is_ahead(left_out,
                                                                   ahead):
    """An operand whose first row is on the vector's fourth lane: the message
    is stated from where the first lane would read, and fills those from
    `head` on.  Next to each other, as far apart as it says, two numbers a
    lane, and a lane at an address of its own."""
    esimd = Context(arch='pvc', backend='esimd', fp_type=Datatype.F64)
    for apart, numbers in ((1, 1), (8, 1), (2, 2), (None, 1)):
        body = _Body(context=esimd)
        a = body.buffer(8 * LANES)
        at = (-3 * apart if apart else
              body.plus(body.b.lane_index(LANES), -3))
        body.b.load(a, at, type_=ScalarType(Datatype.F64, numbers),
                    head=left_out, spacing=apart if apart == 8 else 1,
                    layout=RegisterLayout((LaneAxis(LANES, 1),)))
        assert body.overrun(8 * LANES, simd=True) == reach.Overrun(
            0, ahead=ahead * (apart or 1))


def test_the_elements_of_one_load_and_of_another_type_count_in_bytes():
    body = _Body(Datatype.F32)
    a = body.buffer(80)
    body.b.load(a, body.times(body.lane, 2), type_=ScalarType(Datatype.F32, 2))
    assert body.overrun(60).elements == 2 * LANES - 60
    body = _Body(Datatype.F32)
    wide = body.buffer(20, elem=Datatype.F64)
    body.b.load(wide, body.lane)
    assert body.overrun(40).elements == 2 * (LANES - 20)
    # Half an element of the arena is one to ask for.
    body = _Body(Datatype.F64)
    narrow = body.buffer(20, elem=Datatype.F32)
    body.b.load(narrow, body.plus(body.lane, 1))
    assert body.overrun(LANES // 2).elements == 1


def test_a_vector_that_starts_ahead_of_the_operand():
    """Four rows a lane, and the operand's first is the second of them: the
    first lane reads an element ahead of it, unless a condition holds it
    back."""
    for held in (False, True):
        body = _Body(Datatype.F32)
        a = body.buffer(4 * LANES)
        at = body.plus(body.times(body.lane, 4), -1)
        others = body.b.op('ge', BOOL, body.lane, 1, hint='g')
        body.b.load(a, at, type_=ScalarType(Datatype.F32, 4),
                    predicate=others if held else None)
        assert body.overrun(4 * LANES) == reach.Overrun(0, ahead=not held)


def test_what_is_ahead_of_the_block_is_the_first_multiplication_s():
    """Its own buffer where the block has none, by six elements: two of them
    ahead of a block that starts with its arena.  In another's it is the
    memory of the one before."""
    body = _Body()
    body.b.load(body.buffer(40, offset=4, arena=body.MULT),
                body.plus(body.lane, -6))
    end = MULTS * body.STRIDE
    assert body.overrun(end, mine=0) == reach.Overrun(0, ahead=2)
    assert body.overrun(end + 2, mine=2) == reach.Overrun(0)


def test_what_is_ahead_of_a_ring_is_ahead_of_its_first_stage():
    body = _Body()
    a = body.buffer(40, offset='2 + ({0}) * 40', stages=3,
                    stage=body.b.const(1, INDEX))
    body.b.load(a, body.plus(body.lane, -5))
    assert body.overrun(2 + 120) == reach.Overrun(0, ahead=3)


def test_half_an_element_ahead_is_one_to_leave_room_for():
    body = _Body(Datatype.F64)
    narrow = body.buffer(40, elem=Datatype.F32)
    body.b.load(narrow, body.plus(body.lane, -1))
    assert body.overrun(20) == reach.Overrun(0, ahead=1)


def test_a_store_past_the_end_is_not_the_launch_s_to_mend():
    body = _Body()
    body.b.store(body.buffer(20), body.b.const(1.0), body.lane)
    assert body.overrun(20) == reach.Overrun(0)


# --------------------------------------------------------------------------- #
# What the launch asks for, and what the lanes touch
# --------------------------------------------------------------------------- #


def _product(rows, columns, datatype):
    """`X = A Z` with an operator the batch shares, copied into the block's
    shared memory and nothing behind it."""
    ops = Operations(constants='A', datatype=datatype, shapes={
        'A': (rows, columns), 'Z': (columns, 4), 'X': (rows, 4)})
    ops.product('X', 'A', 'Z')
    return ops


def _buffers(gen) -> int:
    """The elements of shared memory that a kernel's buffers take."""
    return max(s.shr_mem_obj.get_total_size() for s in gen.built._sections)


#: AMD's exchange chain reads the operator over all lanes, 32 of them here for
#: 35 rows: 29 past the last.
CHAIN = [(arch, 35, columns, Datatype.F64)
         for arch in ('gfx90a', 'gfx942', 'gfx950') for columns in (3, 4)]


@pytest.mark.parametrize('arch,rows,columns,datatype', CHAIN)
def test_the_launch_asks_for_what_the_lanes_read(arch, rows, columns, datatype,
                                                 monkeypatch):
    """As much more as they read, to the element, and nothing else changes:
    with less of it the oracle finds them outside."""
    ops = _product(rows, columns, datatype)
    assert ops.wrong(arch) == {}
    gen = ops.build(arch, 'hip')
    more = gen.built._sections[0].overrun
    assert more > 0
    assert gen.built._launch.shared_elements == _buffers(gen) + more

    kernel = gen.get_kernel()
    monkeypatch.setattr(Generator, '_overrun', lambda self, body: more - 1)
    short = _product(rows, columns, datatype)
    wrong = short.wrong(arch)
    assert list(wrong) == ['shared memory']
    assert all(' reads shared slot ' in s and ', 1 past the end of the ' in s
               for s in wrong['shared memory'])
    text = short.build(arch, 'hip').get_kernel()
    assert _without_name(text) == _without_name(kernel)


@pytest.mark.parametrize('arch,backend,asked', [
    ('sm_90', 'cuda', 'config.sharedMemBytes = {} * sizeof(double);'),
    ('gfx942', 'hip', 'config.sharedMemBytes = {} * sizeof(double);'),
    ('pvc', 'oneapi', 'local_accessor<double, 1> totalShrMem ({}, cgh)'),
    ('pvc', 'esimd', 'slmReserve<{} * sizeof(double)>()')])
def test_every_backend_asks_for_it(arch, backend, asked, monkeypatch):
    monkeypatch.setattr(Generator, '_overrun', lambda self, body: 5)
    gen = _product(35, 3, Datatype.F64).build(arch, backend)
    assert asked.format(_buffers(gen) + 5) in (gen.get_kernel()
                                               + gen.get_launcher())


def _without_name(text):
    """A kernel without its digest and its comments, which say how much
    shared memory the launch asks for."""
    return re.sub(r'//.*|(?<=kernel_)[0-9a-f]{16}\b', '', text)


def test_a_block_that_is_full_asks_for_no_more_than_it_can_have(monkeypatch):
    """The read stays outside there, as `_make_launch_config` says."""
    asked = _product(35, 3, Datatype.F64).build('gfx942', 'hip')
    most = asked.built._launch.shared_elements
    for room in (0, 4):
        gen = _product(35, 3, Datatype.F64).build('gfx942', 'hip').built
        limit = _buffers(gen) + room
        monkeypatch.setattr(gen._context.target.hw,
                            'max_local_mem_size_per_block', 8 * limit)
        assert gen._make_launch_config().shared_elements == limit < most


def test_the_shards_of_an_operand_leave_room_for_it(monkeypatch):
    """They take what a block can have more with as many blocks to an SM
    (`Generator._shard_budget`), and what is read past the end is a part of
    the block."""
    case = next(c for c in conftest._discover_cases()
                if c.NAME == 'local_flux')
    monkeypatch.setattr(Generator, '_overrun', lambda self, body: 16)
    gen = Generator(case.descr_list(), Context(
        arch='sm_86', backend='cuda', fp_type=Datatype.F32,
        options=Options(preload_shards=True)))
    gen.generate()
    section, = gen.built._sections
    assert any(line.startswith('+ ') for line in section.shard_report)
    launch, hw = gen.built._launch, gen._context.target.hw

    def blocks(shared_bytes):
        return min(hw.max_block_per_sm,
                   hw.max_local_mem_size_per_block // shared_bytes,
                   hw.max_threads_per_sm // (launch.threads_per_mult
                                             * launch.mults_per_block))
    shards = 4 * section.shr_mem_obj.get_global_size()
    assert blocks(launch.shared_bytes) == blocks(launch.shared_bytes - shards)


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx950', 'gfx1100',
                                  'gfx1201', 'gfx1250', 'gfx1251'])
def test_a_block_has_room_for_the_lanes_ahead_of_an_operator(arch, datatype):
    """At the defaults: the operator's first row is the product's fourth, and
    the lanes of the three before it read the operator's copy as well, ahead
    of the first of the block's buffers.  Where it starts with the product
    there is nothing to leave room for."""
    for first in (0, 3):
        ops = Operations(constants='A', datatype=datatype,
                         shapes={'A': (20, 20), 'Z': (20, 8), 'X': (20, 8)},
                         stored={'A': ([first, 0], [12, 20])})
        ops.product('X', 'A', 'Z', add=True)
        assert ops.wrong(arch) == {}
        assert ops.build(arch, 'hip').built._sections[0].front == first


@pytest.mark.parametrize('arch,asked', [
    ('gfx942', {}), ('gfx1250', {}), ('sm_90', {'preload_globals': True}),
    ('sm_90a', {'preload_shards': True})], ids=str)
def test_a_block_has_room_ahead_of_its_first_buffer(arch, asked):
    """An operator whose first row is the third of a lane's four
    (`Options.lead_vectorize`), read from the vector's start: AMD's copy of
    it, NVIDIA's, and its shards, each the first of the block's buffers."""
    for first, room in ((0, 0), (2, 2)):
        ops = Operations(constants='A', datatype=Datatype.F32, alignment=16,
                         shapes={'A': (12, 12), 'Z': (12, 8), 'X': (12, 8)},
                         stored={'A': ([first, 0], [9, 12])})
        ops.product('X', 'A', 'Z', add=True)
        assert ops.wrong(arch, lead_vectorize=True, **asked) == {}
        gen = ops.build(arch, 'hip' if arch.startswith('gfx') else 'cuda',
                        lead_vectorize=True, **asked).built
        assert gen._sections[0].front == room


def test_a_window_inside_the_explicit_vector_takes_no_room_ahead():
    """The derivative at order 3 under ESIMD.  An operator of a direction has
    nothing in its first column, so its other factor is stored from the second
    row on, and the message that reads it leaves the vector's first lane
    out."""
    gen = Subject(suite.description('seissol63/cuda', 'elastic-3-s-s1',
                                    'gpu_derivative'),
                  Datatype.F32).build('pvc', 'esimd')
    assert 'slmLoad<float, 15>((s1 + (-1_i32)) + 1)' in gen.get_kernel()
    assert [s.front for s in gen.built._sections] == [0]


#: Kernels of a time step whose lanes read past the end of the block's
#: buffers, on AMD's CDNA GPUs at the defaults.
RECORDED = [('elastic-5-d-s1', 'gpu_fsgFlux[0]'),
            ('viscoelastic-5-d-s1', 'gpu_localFluxNodal[0]'),
            ('elastic-5-s-s1', 'gpu_volume'),
            ('viscoelastic-4-s-s1', 'gpu_fsgKernel[0]')]


@pytest.mark.parametrize('config,kernel', RECORDED,
                         ids=lambda name: str(name))
def test_a_recorded_kernel_stays_in_what_its_launch_asks_for(config, kernel,
                                                             monkeypatch):
    datatype = Datatype.F64 if '-d-' in config else Datatype.F32
    subject = Subject(suite.description('seissol63/cuda', config, kernel),
                      datatype)
    assert subject.judged(subject.build('gfx90a', 'hip')) == 'right'
    monkeypatch.setattr(Generator, '_overrun', lambda self, body: 0)
    verdict = subject.on_host(subject.build('gfx90a', 'hip'))
    assert verdict.strays and not verdict.right
    verdict.strays.clear()
    assert verdict.right, verdict


# --------------------------------------------------------------------------- #
# The oracle's end of the block's memory
# --------------------------------------------------------------------------- #

_KERNEL = '''
__global__ void kernel_x(double* m0, size_t numElements0) {
  auto* totalShrMem = reinterpret_cast<double*>(totalShrMemPtr);
  double* mine = &totalShrMem[8 * threadIdx.y + 16];
  double a = mine[threadIdx.x];
  double b = totalShrMem[threadIdx.x - 1];
  mine[threadIdx.x + 4] = a;
  m0[threadIdx.x] = a + b;
}
'''


def test_the_oracle_says_what_reaches_outside():
    """Of each statement the farthest access, and which way it went."""
    strays = []
    kernel_eval.evaluate_wave(_KERNEL, 4, shared=20, strays=strays)
    assert [(s.does, s.slot, s.beyond) for s in strays] == [
        ('reads', -1, 1), ('writes', 23, 4)]
    assert 'b = totalShrMem[threadIdx.x - 1]' in str(strays[0])
    assert str(strays[0]).endswith(
        'ahead of the start of the 20 the launch gives the block')
    assert '4 past the end of the 20' in str(strays[1])
    strays = []
    kernel_eval.evaluate_wave(_KERNEL, 4, shared=19, strays=strays)
    assert [(s.does, s.slot) for s in strays] == [
        ('reads', 19), ('reads', -1), ('writes', 23)]


def test_the_end_of_a_block_of_fewer_multiplications():
    """The launcher's, less the windows of those that are not run."""
    launcher = ('dim3 block(4, 8, 1);\n'
                'config.sharedMemBytes = 80 * sizeof(double);')
    assert kernel_eval.launch_shared(launcher) == 80
    assert kernel_eval.launch_shared(launcher, _KERNEL, 8) == 80
    assert kernel_eval.launch_shared(launcher, _KERNEL, 2) == 80 - 6 * 8
    other = _KERNEL + _KERNEL.replace('8 * threadIdx.y', '5 * tfMult')
    assert kernel_eval.launch_shared(launcher, other, 2) == 80 - 6 * 5
    assert kernel_eval.launch_shared(launcher, '', 2) == 80
    with pytest.raises(kernel_eval.Abort, match='states no shared memory'):
        kernel_eval.launch_shared('dim3 block(4, 8, 1);')


@pytest.mark.parametrize('arch,backend', [
    ('sm_90', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi')])
def test_the_judge_finds_it_on_every_backend(arch, backend, monkeypatch):
    """What the block shares and a window for each multiplication that runs,
    also where the kernel is put into the oracle's words first; of the
    launcher of one kernel, without the one on eight lanes beside it."""
    subject = Subject(suite.description('seissol63/cuda', 'elastic-3-d-s1',
                                        'gpu_fsgKernel[0]'), Datatype.F64)
    gen = subject.build(arch, backend, lanes_dispatch='off')
    memory = gen.built._sections[0].shr_mem_obj
    asked, told = kernel_eval.launch_shared, []
    monkeypatch.setattr(kernel_eval, 'launch_shared',
                        lambda *args: told.append(asked(*args)) or told[-1])
    for mults in (1, None):
        subject.on_host(gen, mults)
    shared, own = memory.get_global_size(), memory.get_size_per_mult()
    assert own and told == [shared + own, shared + own
                            * memory.get_mults_per_block()]


def test_a_kernel_that_leaves_its_memory_is_not_right():
    assert Verdict(cells=3).right
    outside = Verdict(cells=3, strays=['`x` reads shared slot 9'])
    assert not outside.right
    assert 'outside the memory of the launch in 1 places' in str(outside)


@pytest.mark.parametrize('limit,asked', [
    ('max_local_mem_size_per_block', 'shared_bytes'),
    ('max_threads_per_block', 'threads_per_block')])
def test_a_launch_the_device_refuses_is_not_right(limit, asked, monkeypatch):
    """SeisSol's poroelastic `gpu_spaceTimePredictor` asked for 66816 bytes
    of shared memory on gfx942, where a block has 65536.  The oracle gave
    them to it and found its numbers right."""
    subject = Subject(suite.description('seissol63/cuda', 'elastic-3-d-s1',
                                        'gpu_volume'), Datatype.F64)
    gen = subject.build('gfx942', 'hip')
    count, hw = getattr(gen.launch_config(), asked), gen._context.target.hw
    monkeypatch.setattr(hw, limit, count)
    assert subject.on_host(gen).right
    monkeypatch.setattr(hw, limit, count - 1)
    verdict = subject.on_host(gen)
    assert not verdict.right and not verdict.wrong
    assert f'the launch asks for {count} ' in str(verdict)


def test_a_small_list_the_device_refuses_is_not_right(monkeypatch):
    ops = Operations()
    ops.product('C', 'A', 'B')
    assert not ops.wrong('gfx942')
    monkeypatch.setattr(oracle, 'refused', lambda gen: ['the launch'])
    assert ops.wrong('gfx942') == {'shared memory': ['the launch']}


def test_a_case_that_leaves_its_memory_does_not_pass(monkeypatch):
    """`harness.runner`'s, on a launch that asks for no shared memory."""
    case = next(c for c in conftest._discover_cases()
                if c.NAME == 'gemm_square_16')
    assert runner.run_case_on_host(case).passed
    monkeypatch.setattr(kernel_eval, 'launch_shared', lambda *a: 0)
    result = runner.run_case_on_host(case)
    assert not result.passed
    assert result.detail.startswith("outside the memory of the launch: ")

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The host oracle says where the hardware would not have ordered two lanes.

The interpreter runs its lanes in lockstep, so a missing barrier never
changes a value there: a reader always finds the write done.  What
`kernel_eval.Races` adds is the question the hardware asks -- were the two
lanes' accesses of one slot separated by a barrier both took part in -- and
for an asynchronous copy, whether the slot is still in flight.

A check like this is worth its runtime only if it fails where it should, so
most of what follows takes a barrier out of a generated kernel and expects
the race it was there to prevent.

The same is asked of the tensors in global memory, which lanes hand rows of to
each other as they do through shared memory.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import random
import re
from pathlib import Path

import pytest

import sycl_oracle
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import Options
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval as ke

CASES = Path(__file__).resolve().parent / "cases"
_SYNC = re.compile(r'__syncwarp|__syncthreads|barrier\.sync')


def _kernel(case: str, **options):
    path = next(CASES.rglob(f'{case}.py'))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Context(arch='sm_86', backend='cuda',
                  fp_type=getattr(mod, 'DTYPE', None),
                  options=Options(**options))
    gen = Generator(mod.descr_list(), ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen.get_kernel(), ke.launch_geometry(gen.get_launcher())


def _races(src, lanes, elements=2):
    found = []
    ke.evaluate_wave(src, lanes, seed=3, races=found, elements=elements)
    return found


@pytest.mark.parametrize('name', ['chain_three', 'accumulate_then_read',
                                  'temp_slice_after_whole',
                                  'temp_dead_slice_reassign'])
def test_a_generated_kernel_is_ordered(name):
    src, (lanes, _) = _kernel(name)
    assert _races(src, lanes) == []


@pytest.mark.parametrize('name', ['chain_three'])
def test_every_barrier_of_a_generated_kernel_is_there_for_a_reason(name):
    """Take any one out and the oracle finds what it was ordering -- the
    barrier placement puts none that nothing needs, and the oracle misses
    none that is gone.

    All but the last: that one ends the persistent loop's body and is there
    whatever the body does (`Generator._generate_bound`), so where nothing
    crosses the back edge it orders nothing.

    Not `temp_dead_slice_reassign`: every row of its temporary is written and
    read in the lane of its row (`MultilinearBuilder._lead_origin_shift`),
    and the barriers between those hand-overs order nothing the oracle
    finds.  The placement asks buffers, not lanes (`pir.barriers`)."""
    src, (lanes, _) = _kernel(name)
    lines = src.split('\n')
    sync = [k for k, line in enumerate(lines) if _SYNC.search(line)]
    assert len(sync) > 1, 'no barrier placed in the kernel; nothing to test'
    for k in sync[:-1]:
        without = '\n'.join(line for j, line in enumerate(lines) if j != k)
        assert _races(without, lanes, elements=3), (
            f'nothing races without line {k}: {lines[k].strip()}')


def test_a_race_names_the_slot_the_lanes_and_the_statement():
    src, (lanes, _) = _kernel('chain_three')
    lines = src.split('\n')
    k = next(k for k, line in enumerate(lines) if _SYNC.search(line))
    without = '\n'.join(line for j, line in enumerate(lines) if j != k)
    race = _races(without, lanes)[0]
    assert race.kind in ('RAW', 'WAR', 'WAW', 'FLIGHT')
    assert race.lane != race.other or race.kind == 'FLIGHT'
    assert race.statement and str(race.slot) in str(race)


def test_every_spelling_of_a_barrier_is_one():
    races = ke.Races()
    for stmt in ('__syncthreads()', '__syncwarp(0xffff)',
                 '__builtin_amdgcn_s_barrier()',
                 'asm volatile("barrier.sync.aligned 1, 64;")',
                 'asm volatile("bar.sync 1, 64;")',
                 'cooperative_groups::this_grid().sync()'):
        assert races.statement_kind(stmt) == 'barrier', stmt
    assert races.statement_kind('__pipeline_commit()') == 'commit'
    assert races.statement_kind('__pipeline_wait_prior(1)') == 'wait'
    assert races.statement_kind('float x = s0[0]') is None


def test_a_slot_in_flight_is_touched_by_nobody():
    """Until the wait retires the copy's group, the copy may still land: a
    read of its slot is a race even from the lane that issued it."""
    races = ke.Races()
    races.lane = 0
    races.issuing = True
    races.write(7)
    races.issuing = False
    races.read(7)
    assert [r.kind for r in races.found] == ['FLIGHT']


def test_a_retired_copy_is_ordered_for_its_own_lane_only():
    races = ke.Races()
    races.lane = 0
    races.issuing = True
    races.write(7)
    races.issuing = False
    races.tick('__pipeline_commit()')
    races.commit(0)
    races.tick('__pipeline_wait_prior(0)')
    races.wait(0, '__pipeline_wait_prior(0)')
    races.read(7)
    assert races.found == []
    races.lane = 1
    races.read(7)
    assert [r.kind for r in races.found] == ['RAW']


# --------------------------------------------------------------------------- #
# stores of the same bits
# --------------------------------------------------------------------------- #

class _Word:
    """One word of memory that lanes access in turn: of the shared one, or of
    the tensor `buffer`."""

    def __init__(self, buffer=ke.Races.SHARED):
        self.at = buffer, 7
        self.memory = ke.Slot()
        self.races = self.memory.tracker = ke.Races()

    def store(self, value, *lanes):
        for self.races.lane in lanes:
            self.memory.write(*self.at, value)

    def read(self, *lanes):
        for self.races.lane in lanes:
            self.memory.read(*self.at)

    def add(self, *lanes):
        for self.races.lane in lanes:
            self.races.adding = True
            self.memory.write(*self.at, self.memory.read(*self.at) + 1)
            self.races.adding = False

    def meet(self, *lanes):
        self.races.tick('__syncwarp()')
        self.races.barrier(lanes)
        self.races.tick('float x')

    @property
    def found(self):
        return [(r.kind, r.lane, r.other) for r in self.races.found]


@pytest.mark.parametrize('value', [0.1, -0.0, math.inf, math.nan, 3, True])
def test_lanes_that_store_the_same_bits_do_not_race(value):
    word = _Word()
    word.store(value, 0, 1, 2, 3)
    word.meet(0, 1, 2, 3)
    word.read(0, 1, 2, 3)
    assert word.found == []


@pytest.mark.parametrize('value,other', [
    (0.1, math.nextafter(0.1, 1)), (0.0, -0.0), (math.nan, -math.nan),
    (3, 4)], ids=['last-bit', 'sign-of-zero', 'sign-of-nan', 'integers'])
def test_a_bit_of_difference_is_a_race(value, other):
    word = _Word()
    word.store(value, 0, 1)
    word.store(other, 2)
    assert word.found == [('WAW', 2, 1)]


def test_what_comes_behind_such_stores_lies_behind_each():
    """A barrier that one of the lanes did not take part in orders the others
    alone: its store may still land on top."""
    read, stored = _Word(), _Word()
    for word in (read, stored):
        word.store(0.1, 0, 1, 2, 3)
        word.meet(1, 2, 3)
    read.read(1)
    assert read.found == [('RAW', 1, 0)]
    stored.store(0.2, 1)
    assert stored.found == [('WAW', 1, 0)]


def _history(seed, reread):
    """What a tracker finds, and what it keeps, over a history of stores,
    copies, barriers and waits drawn from `seed`, in which lanes read whole
    operands again: by `reread`, or slot by slot."""
    rng = random.Random(seed)
    memory = ke.Slot()
    memory.end = 9
    races = memory.tracker = ke.Races(limit=10 ** 6)
    base = 'm0' if seed % 5 == 4 else ke.Races.SHARED
    lanes = range(4)
    held, changed = [], []
    for _ in range(120):
        races.tick(f'statement {races.time}')
        memory.statement = races.statement
        races.lane = rng.choice(lanes)
        what = rng.choice(('store', 'store', 'add', 'meet', 'bulk', 'landed',
                           'copy', 'wait', 'hold', 'reread', 'reread'))
        slots = tuple(sorted(rng.sample(range(10), rng.randrange(1, 7))))
        if what in ('store', 'bulk', 'copy'):
            races.bulk = rng.choice('cd') if what == 'bulk' else None
            races.issuing = what == 'copy'
            for slot in slots[:3]:
                memory.write(base, slot, rng.choice((0.5, 1.5)))
            races.bulk, races.issuing = None, False
            if what == 'copy':
                races.commit(races.lane)
        elif what == 'add':
            races.adding = True
            memory.write(base, slots[0], memory.read(base, slots[0]) + 1)
            races.adding = False
        elif what == 'meet':
            races.barrier(rng.sample(lanes, rng.randrange(2, 5)))
        elif what == 'landed':
            races.bulk_wait(races.lane, rng.choice('cd'))
        elif what == 'wait':
            races.wait(races.lane, '__pipeline_wait_prior(0)')
        elif what == 'hold':
            held.append(ke._Held.of([(base, slot, memory.read(base, slot))
                                     for slot in slots]))
        elif held:
            operand = rng.choice(held)
            for races.lane in rng.sample(lanes, rng.randrange(1, 5)):
                if reread:
                    changed.append(memory.reread(operand))
                    continue
                changed.append(next(
                    (slot for slot, now, was in
                     [(slot, memory.read(base, slot), was)
                      for slot, was in zip(operand.slots, operand.values)]
                     if now != was), None))
    return (changed, races.found, races._reads, races._writes, races._before,
            memory.strays)


def test_an_operand_read_again_is_each_of_its_slots_read():
    """A wait reads what the multiplication read in one go: it finds what
    `read` of each slot finds, the races and the values that changed, and a
    store behind it races with it alike."""
    found = [_history(seed, True) for seed in range(200)]
    assert found == [_history(seed, False) for seed in range(200)]
    # Each kind was among them, and a value that changed and one that did not.
    assert {r.kind for f in found for r in f[1]} == {
        'RAW', 'WAR', 'WAW', 'FLIGHT'}
    assert {c is None for f in found for c in f[0]} == {True, False}
    assert any(f[5] for f in found)


@pytest.mark.parametrize('between', [(), (0,)], ids=['at-once', 'again'])
def test_each_of_them_lies_behind_what_the_first_replaced(between):
    """The first store of the new number met the lane that stored the old
    one and the lane that read it.  The next lane did not: what it stores is
    the same as the first one's, and may land ahead of the old number.  That
    stays so where the first lane stores its number once more."""
    word = _Word()
    word.store(0.1, 4)
    word.meet(4, 5)
    word.read(5)
    word.meet(0, 4, 5)
    word.store(0.2, 0, *between)
    assert word.found == []
    word.store(0.2, 1)
    assert word.found == [('WAW', 1, 4), ('WAR', 1, 5)]


def test_a_store_over_an_unordered_read_is_a_race_whatever_it_stores():
    word = _Word()
    word.store(0.1, 0)
    word.meet(0, 1)
    word.read(1)
    word.store(0.1, 0)
    assert word.found == [('WAR', 0, 1)]


def test_the_bits_of_a_copy_are_not_asked():
    """The copy that landed in the word was lane 0's, and lane 1 met nobody
    since.  That it stored the same number ahead of the copy is no matter."""
    word = _Word()
    word.store(0.1, 1)
    word.meet(0, 1)
    word.races.issuing = True
    word.store(0.1, 0)
    word.races.issuing = False
    word.races.tick('__pipeline_commit()')
    word.races.commit(0)
    word.races.tick('__pipeline_wait_prior(0)')
    word.races.wait(0, '__pipeline_wait_prior(0)')
    word.store(0.1, 1)
    assert word.found == [('WAW', 1, 0)]


# --------------------------------------------------------------------------- #
# the tensors in global memory
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('first,second,kind', [
    ('store', 'read', 'RAW'), ('read', 'store', 'WAR'),
    ('store', 'store', 'WAW')])
@pytest.mark.parametrize('buffer', ['shr', 'm2', 'm12@3'],
                         ids=['shared', 'tensor', 'table'])
def test_every_memory_the_lanes_share_is_watched(buffer, first, second, kind):
    def access(word, how, lane):
        word.store(0.5 + lane, lane) if how == 'store' else word.read(lane)
    for met in (False, True):
        word = _Word(buffer)
        access(word, first, 4)
        if met:
            word.meet(4, 5)
        access(word, second, 5)
        assert word.found == ([] if met else [(kind, 5, 4)])


@pytest.mark.parametrize('buffer', ['r3#140', 'm3_x#140', 'flags0',
                                    'elementIndices'])
def test_what_a_lane_has_to_itself_is_not_watched(buffer):
    word = _Word(buffer)
    word.store(0.5, 0)
    word.read(1)
    word.store(0.7, 2)
    assert word.found == []


#: Every lane stores its own row and reads the one of the lane `SHIFT` on.
_ROWS = """__global__ void kernel(float * m0) {
  float* s0 = reinterpret_cast<float*>(totalShrMemPtr);
  float *const __restrict__ glb_m0 = &m0[0];
  MEMORY[threadIdx.x] = 2.5f;
  BETWEEN
  float next = MEMORY[threadIdx.x + SHIFT];
}
"""


def _handed_on(between, memory='glb_m0', lanes=64, shift=16, **how):
    """The pairs of lanes that `_ROWS` leaves unordered, `(reader, writer)`."""
    found = []
    ke.evaluate_wave(
        _ROWS.replace('MEMORY', memory).replace('BETWEEN', between)
        .replace('SHIFT', str(shift)), lanes, races=found, **how)
    assert {r.kind for r in found} <= {'RAW'}, found
    return {(r.lane, r.other) for r in found}


_PAIRS = {(lane, lane + 16) for lane in range(48)}


@pytest.mark.parametrize('memory', ['s0', 'glb_m0'])
@pytest.mark.parametrize('between,apart', [
    ('', lambda a, b: True),
    ('__syncthreads();', lambda a, b: False),
    ('asm volatile("barrier.sync %0, %1;" :: "r"(1), "r"(64) : "memory");',
     lambda a, b: False),
    ('__syncwarp();', lambda a, b: a // 32 != b // 32),
    ('__syncwarp(0xffff << (threadIdx.x / 16 % 2 * 16));',
     lambda a, b: True)],
    ids=['nothing', 'block', 'named', 'warp', 'half-a-warp'])
def test_a_barrier_orders_both_memories(memory, between, apart):
    assert _handed_on(between, memory) \
        == {(a, b) for a, b in _PAIRS if apart(a, b)}


def test_a_race_in_global_memory_names_the_cell_and_both_lines():
    found = []
    ke.evaluate_wave(_ROWS.replace('MEMORY', 'glb_m0').replace('BETWEEN', '')
                     .replace('SHIFT', '16'), 64, races=found)
    race = found[0]
    assert (race.kind, race.buffer, race.slot, race.lane, race.other) \
        == ('RAW', 'm0', 16, 0, 16)
    assert str(race) == (
        'RAW on m0[16] in global memory: lane 0 against lane 16 at '
        '`float next = glb_m0[threadIdx.x + 16]`, behind '
        '`glb_m0[threadIdx.x] = 2.5f`')


def test_a_line_that_reads_two_tensors_is_reported_for_each():
    src = _ROWS.replace('MEMORY', 'glb_m0').replace('BETWEEN', (
        'float *const __restrict__ glb_m1 = &m1[0];\n'
        'glb_m1[threadIdx.x] = 1.5f;')).replace(
            'glb_m0[threadIdx.x + SHIFT]',
            'glb_m0[threadIdx.x + 16] * glb_m1[threadIdx.x + 16]').replace(
                'float * m0', 'float * m0, float * m1')
    found = []
    ke.evaluate_wave(src, 32, races=found)
    assert {(r.buffer, r.lane, r.other) for r in found} == {
        (buffer, lane, lane + 16) for buffer in ('m0', 'm1')
        for lane in range(16)}


@pytest.mark.parametrize('first,second,kind', [
    ('store', 'read', 'RAW'), ('read', 'store', 'WAR'),
    ('store', 'store', 'WAW')])
def test_what_another_multiplication_loads_of_a_tensor_it_drops(
        first, second, kind):
    """Where no mask says who has an element, each multiplication has one of
    its own, and what loads another's is past the last.  It stores nothing,
    though, and in shared memory every multiplication has its own."""
    for buffer, other, asked in (('m0', 5, kind == 'WAW'), ('m0', 3, True),
                                 ('shr', 5, True)):
        word = _Word(buffer)
        word.races.lanes = 4
        for how, lane in ((first, 2), (second, other)):
            word.store(lane, lane) if how == 'store' else word.read(lane)
        assert word.found == ([(kind, other, 2)] if asked else [])
    # As well behind two stores of the same number.
    word = _Word('m0')
    word.races.lanes = 4
    word.read(5)
    word.store(0.5, 2, 3)
    assert word.found == []


@pytest.mark.parametrize('grid', [1, 2])
def test_a_multiplication_is_as_wide_as_the_launch_has_it(grid):
    assert _handed_on('', lanes=16, shift=8, mults=2, block=True, grid=grid) \
        == {(lane, lane + 8) for first in (0, 16)
            for lane in range(first, first + 8)}


# -- lanes without an element -------------------------------------------------- #

_LOADS = 'float v = POINTER[threadIdx.x % 16];\n'
_STORES = 'if (threadIdx.x < 16) {\n  glb_m0[threadIdx.x] = 1.5f;\n}\n'


def _masked(body, pointer='glb_m0', memory='&m0[0]', lanes=32, **how):
    """What the oracle says of `body`, whose `POINTER` is `pointer`."""
    found = []
    names = {'glb_m0': memory, pointer: memory}
    ke.evaluate_wave(
        '__global__ void kernel(float * m0) {\n'
        'float* s0 = reinterpret_cast<float*>(totalShrMemPtr);\n' + ''.join(
            f'float *const __restrict__ {name} = {at};\n'
            for name, at in names.items())
        + body.replace('POINTER', pointer) + '}\n', lanes, races=found, **how)
    return {(r.kind, r.lane, r.other) for r in found}


def _mask(has, ahead=''):
    return f'const bool {ahead}batchIdActive0 = {has};\n'


@pytest.mark.parametrize('body,pair', [
    (_LOADS + _STORES, lambda lane: ('WAR', lane - 16, lane)),
    (_STORES + _LOADS, lambda lane: ('RAW', lane, lane - 16))],
    ids=['loaded-first', 'stored-first'])
@pytest.mark.parametrize('elements', [16, 20, 32])
def test_a_lane_without_an_element_drops_what_it_loads(body, pair, elements):
    """The mask that it stores under says so.  Lane 16 and those behind it
    load the rows of the first 16.  In shared memory it is a lane like any
    other."""
    mask = _mask(f'threadIdx.x < {elements}')
    assert _masked(mask + body) == {pair(k) for k in range(16, elements)}
    assert _masked(mask + body, memory='s0') \
        == {pair(k) for k in range(16, 32)}


def test_the_mask_is_asked_in_every_trip():
    def trips(has, ordered):
        return ('for (int i = 0; i < 2; ++i) {\n' + _mask(has) + _LOADS
                + f'if (i == {ordered}) {{\n  __syncwarp();\n}}\n'
                + _STORES + '__syncwarp();\n}\n')
    pairs = {('WAR', lane, lane + 16) for lane in range(16)}
    last, first = 'threadIdx.x < 16 * (1 + i)', 'threadIdx.x < 16 * (2 - i)'
    assert _masked(trips(last, ordered=0)) == pairs
    assert _masked(trips(last, ordered=1)) == set()
    assert _masked(trips(first, ordered=0)) == set()
    assert _masked(trips(first, ordered=1)) == pairs


@pytest.mark.parametrize('ahead', ['peel_', 'wrap_'])
@pytest.mark.parametrize('which', ['this', 'that'])
def test_what_is_loaded_ahead_is_for_the_element_ahead(ahead, which):
    """The first or the next one, which has a mask and pointers of its own.
    The first or the next of the rounds of a run (`glb_v0`) is this
    element's."""
    here, there = 'threadIdx.x < 16', 'threadIdx.x < 32'
    if which == 'that':
        here, there = there, here
    pairs = {('WAR', lane, lane + 16) for lane in range(16)}
    for pointer, none in (('glb_m0', which == 'this'),
                          (f'{ahead}glb_v0', which == 'this'),
                          (f'{ahead}glb_m0', which == 'that')):
        assert _masked(_mask(there, ahead) + _mask(here) + _LOADS + _STORES,
                       pointer) == (set() if none else pairs), pointer


@pytest.mark.parametrize('elements', [1, 2])
@pytest.mark.parametrize('pointer', ['peel_glb_m0', 'wrap_glb_m0'])
def test_a_group_past_the_end_has_no_first_element(pointer, elements):
    """Both multiplications have a loop over groups of one row, and each loads
    a row of its first group ahead of it.  The second's is past the end of a
    batch of one: the batch's first takes its place, under a mask that says
    this one is there.  What is loaded for the next element is the lane's
    own, whatever the first group was."""
    own = 'threadIdx.y + blockDim.y * (blockIdx.x)'
    ahead = pointer[:5]
    body = (f'size_t v1_batchIdGroup0First = ({own} < numElements0) ? {own} '
            ': 0u;\n'
            + _mask('v1_batchIdGroup0First < numElements0', ahead)
            + 'float v = POINTER[threadIdx.x];\n'
            + f'for (size_t v2_batchIdGroup0 = {own}; v2_batchIdGroup0 < '
              'numElements0; v2_batchIdGroup0 += (gridDim.x * blockDim.y)) {\n'
            + _mask('v2_batchIdGroup0 < numElements0')
            + 'if (threadIdx.y == 0) {\n  glb_m0[threadIdx.x] = v;\n}\n}\n')
    past = elements == 1 and ahead == 'peel_'
    assert _masked(body, pointer, mults=2, block=True, elements=elements) \
        == (set() if past else {('WAR', lane, lane + 32)
                                for lane in range(32)})


@pytest.mark.parametrize('memory', ['&m0[0]', 's0'])
@pytest.mark.parametrize('address', [
    '(v1_g ? ((threadIdx.x + 1)) : (0))',
    '(((threadIdx.x % 2) == 0) ? ((threadIdx.x + 1)) : (0))'],
    ids=['by-name', 'in-place'])
def test_a_load_taken_out_of_its_guard_is_dropped_outside(memory, address):
    """The even lanes load the row of the next.  The odd ones load the first
    row, for nothing."""
    assert _masked('bool v1_g = threadIdx.x % 2 == 0;\n'
                   f'float v2_data_pre = glb_m0[{address}];\n'
                   'float v2_data = v1_g ? (v2_data_pre) : (0.0f);\n'
                   'glb_m0[threadIdx.x] = v2_data;\n', memory=memory) \
        == {('WAR', lane + 1, lane) for lane in range(0, 32, 2)}


@pytest.mark.parametrize('memory', ['&m0[0]', 's0'])
@pytest.mark.parametrize('place', [
    '(v1_g ? (threadIdx.x + 1) : 0)', 'threadIdx.x ^ 1'],
    ids=['the-first', 'its-own'])
@pytest.mark.parametrize('guard, lanes', [
    ('v1_g ? v2_read : 0.0f', 2), ('((threadIdx.x % 2) == 0) ? v2_read : 0.0f', 2),
    ('v2_read', 1)], ids=['by-name', 'in-place', 'none'])
def test_a_load_of_every_lane_is_dropped_where_a_guard_says_so(
        memory, place, guard, lanes):
    """The odd lanes load the row of the first lane, or of the one ahead of
    them, and a guard keeps the even ones' numbers: where there is none, all
    of them have loaded something."""
    found = _masked('bool v1_g = threadIdx.x % 2 == 0;\n'
                    f'float v2_read = glb_m0[{place}];\n'
                    f'float v2_data = {guard};\n'
                    'glb_m0[threadIdx.x] = v2_data;\n', memory=memory)
    taken = {('WAR', lane + 1, lane) for lane in range(0, 32, 2)}
    assert (found == taken) is (lanes == 2) and taken < found | {None}


@pytest.mark.parametrize('memory', ['&m0[0]', 's0'])
@pytest.mark.parametrize('uses,read', [
    ('', {1}), ('float v3_e = v1_e[0];\n', {0, 1}),
    ('tensorforge::VectorT<float, 2> v3_e = v1_e + v1_e;\n', {0, 1}),
    ('int32_t v4_k = 0;\nfloat v3_e = v1_e[v4_k];\n', {0, 1})],
    ids=['one', 'both', 'whole', 'by-a-variable'])
def test_what_nothing_reads_of_a_vector_is_dropped(memory, uses, read):
    """Every lane loads the pair of rows that its own is in, and then stores
    its own, which is a number of the neighbor's pair."""
    assert _masked(
        'tensorforge::VectorT<float, 2> v1_e = *(tensorforge::VectorT<float, '
        '2>*)&glb_m0[threadIdx.x - threadIdx.x % 2];\n'
        f'float v2_e = v1_e[1];\n{uses}glb_m0[threadIdx.x] = v2_e;\n',
        memory=memory) == {('WAR', lane, lane ^ 1) for lane in range(32)
                           if lane % 2 in read}


def test_what_is_loaded_behind_such_a_vector_counts():
    """Of the pair the first number is read and the second is not.  Then
    every lane loads the row of the next."""
    assert _masked(
        'tensorforge::VectorT<float, 2> v1_e = *(tensorforge::VectorT<float, '
        '2>*)&glb_m0[threadIdx.x - threadIdx.x % 2];\n'
        'float v2_e = v1_e[0];\n'
        'float v3_e = glb_m0[(threadIdx.x + 1) % 32];\n'
        'glb_m0[threadIdx.x] = v2_e + v3_e;\n') == {
            *(('WAR', (lane + 1) % 32, lane) for lane in range(32)),
            *(('WAR', lane - 1, lane) for lane in range(1, 32, 2))}


def test_warps_that_share_the_elements_hand_rows_to_each_other():
    """A lane an element, and the warps of the block all at the same ones:
    the mask alone says who has none."""
    body = ('if (threadIdx.y == 0) {\n  glb_m0[threadIdx.x] = 1.5f;\n}\n'
            'float v = glb_m0[threadIdx.x];\n')
    block = {'mults': 2, 'block': True}
    assert _masked(_mask('threadIdx.x < 8') + body, **block) \
        == {('RAW', lane + 32, lane) for lane in range(8)}
    assert _masked(body, **block) == set()


# -- a wave of AMD's ----------------------------------------------------------- #

def _fence(*what):
    return f'__builtin_amdgcn_fence({", ".join(what)});'


_WAVE = '"wavefront"'


@pytest.mark.parametrize('memory', ['s0', 'glb_m0'])
@pytest.mark.parametrize('order', ['__ATOMIC_ACQ_REL', '__ATOMIC_SEQ_CST'])
def test_within_a_wave_a_fence_of_the_compiler_is_the_barrier(memory, order):
    fence = _fence(order, _WAVE)
    assert _handed_on(fence, memory, wave=64) == set()
    # And of the lanes of one wave alone.
    assert _handed_on(fence, memory, wave=32) \
        == {(a, b) for a, b in _PAIRS if a // 32 != b // 32}


@pytest.mark.parametrize('names,memory,ordered', [
    (['"local"'], 's0', True), (['"local"'], 'glb_m0', False),
    (['"global"'], 's0', False), (['"global"'], 'glb_m0', True),
    (['"local"', '"global"'], 's0', True),
    (['"local"', '"global"'], 'glb_m0', True)])
def test_a_fence_orders_the_memory_it_names(names, memory, ordered):
    fence = _fence('__ATOMIC_ACQ_REL', _WAVE, *names)
    assert _handed_on(fence, memory) == (set() if ordered else _PAIRS)


@pytest.mark.parametrize('stmt', [
    _fence('__ATOMIC_RELEASE', _WAVE), _fence('__ATOMIC_ACQUIRE', _WAVE),
    _fence('__ATOMIC_ACQ_REL', '"workgroup"'),
    _fence('__ATOMIC_ACQ_REL', '"singlethread"'),
    '__atomic_signal_fence(__ATOMIC_SEQ_CST);',
    '__builtin_amdgcn_sched_barrier(0);', '__builtin_amdgcn_s_waitcnt(0);'])
def test_nothing_else_is_one(stmt):
    assert _handed_on(stmt) == _PAIRS


def test_a_fence_waits_for_nobody_and_orders_those_that_reach_it():
    """The other lanes of the wave are no arrivals it misses."""
    found = _handed_on('if (threadIdx.x < 40) {\n'
                       + _fence('__ATOMIC_ACQ_REL', _WAVE) + '\n}')
    assert found == {(a, b) for a, b in _PAIRS if b >= 40}


# -- atomic additions ---------------------------------------------------------- #

def _added(ahead='', behind='', buffer='glb_m0'):
    """Every lane adds one to a cell, with `ahead` and `behind` around it."""
    found = []
    memory = ke.evaluate_wave(
        '__global__ void kernel(float * m0) {\n'
        'float* s0 = reinterpret_cast<float*>(totalShrMemPtr);\n'
        'float *const __restrict__ glb_m0 = &m0[0];\n'
        f'{ahead}\natomicAdd(&{buffer}[3], 1.0f);\n{behind}\n}}\n', 8,
        preset={'m0': 0.5}, races=found)
    return memory, [(r.kind, r.lane, r.other) for r in found]


_ZERO_STORES = 'if (threadIdx.x == 0) {\n    glb_m0[3] = 7.0f;\n}\n'
_ZERO_READS = 'float r = (threadIdx.x == 0) ? (glb_m0[3]) : (0.0f);\n'


@pytest.mark.parametrize('buffer', ['glb_m0', 's0'])
def test_atomic_additions_need_no_order_among_each_other(buffer):
    memory, found = _added(buffer=buffer)
    assert found == []
    if buffer == 'glb_m0':
        assert memory['m0', 3] == 0.5 + 8


@pytest.mark.parametrize('ahead,kind', [(_ZERO_STORES, 'WAW'),
                                        (_ZERO_READS, 'WAR')])
def test_each_of_them_needs_it_with_what_is_no_addition(ahead, kind):
    """Not the first alone, behind which the cell holds a sum."""
    assert _added(ahead)[1] == [(kind, lane, 0) for lane in range(1, 8)]
    assert _added(ahead + '__syncwarp();')[1] == []


@pytest.mark.parametrize('behind,kind', [(_ZERO_STORES, 'WAW'),
                                         (_ZERO_READS, 'RAW')])
def test_what_is_no_addition_needs_it_with_them(behind, kind):
    assert _added(behind=behind)[1] == [(kind, 0, 7)]
    assert _added(behind='__syncwarp();\n' + behind)[1] == []


def test_an_addition_behind_a_store_lies_behind_it():
    """The additions ahead of the store are no excuse for one behind it."""
    word = _Word('m0')
    word.add(0, 1)
    word.meet(0, 1)
    word.store(0.5, 0)
    assert word.found == []
    word.add(1)
    assert word.found == [('WAW', 1, 0)]


# -- generated kernels ----------------------------------------------------------- #

def _tensor(alias, *shape):
    return Tensor(list(shape), Addressing.STRIDED,
                  BoundingBox([0, 0], list(shape)), alias=alias,
                  datatype=Datatype.F32)


def _product(dest, *ops, add=False):
    return MultilinearDescr(dest=dest, ops=list(ops), add=add,
                            target=[[0, -1], [-1, 1]],
                            permute=[[0, 1], [0, 1]])


def _generated(descrs, arch, backend, **options):
    """The kernel's text as the oracle reads it, its lanes and how many
    multiplications a block has."""
    gen = Generator(descrs, Context(
        arch=arch, backend=backend, fp_type=Datatype.F32,
        options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    lanes, mults = ke.launch_geometry(gen.get_launcher())
    text = gen.get_kernel()
    return (sycl_oracle.restated(text, lanes) if backend == 'oneapi'
            else text), lanes, mults


def _of_two_products(arch, backend, shift):
    """`D = A B; E = D[shift:shift + 16] C`: the lane of row `i` stores it,
    and the lane of row `i - shift` reads it."""
    d = _tensor('D', 32, 4)
    text, lanes, _ = _generated([
        _product(SubTensor(d), SubTensor(_tensor('A', 32, 6)),
                 SubTensor(_tensor('B', 6, 4))),
        _product(SubTensor(_tensor('E', 16, 4)),
                 SubTensor(d, bbox=BoundingBox([0, 0], [16, 4]),
                           offset=[shift, 0]),
                 SubTensor(_tensor('C', 4, 4)))], arch, backend)
    return text, lanes


def _accumulated(rows, arch, backend, **options):
    """`E += A B`: a lane loads its row of E, and then it stores it."""
    return _generated([_product(
        SubTensor(_tensor('E', rows, 4)), SubTensor(_tensor('A', rows, 6)),
        SubTensor(_tensor('B', 6, 4)), add=True)], arch, backend, **options)


_TARGETS = [('sm_86', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi')]


@pytest.mark.parametrize('arch,backend', _TARGETS)
def test_lanes_that_read_their_own_rows_need_no_barrier(arch, backend):
    text, lanes = _of_two_products(arch, backend, 0)
    assert _races(text, lanes) == []


@pytest.mark.parametrize('arch,backend', _TARGETS)
def test_lanes_that_read_other_rows_have_one(arch, backend):
    text, lanes = _of_two_products(arch, backend, 8)
    assert _races(text, lanes) == []


@pytest.mark.parametrize('arch,backend,barrier', [
    ('sm_86', 'cuda', '__syncwarp();'),
    ('gfx942', 'hip', _fence('__ATOMIC_ACQ_REL', _WAVE)),
    ('pvc', 'oneapi', '__syncwarp(0xffff << (threadIdx.y % 2 * 16));')])
def test_a_barrier_missing_in_global_memory_is_reported(arch, backend,
                                                        barrier):
    """The kernel without any barrier from the store of D on, and with one
    again ahead of the read of its rows."""
    text, lanes = _of_two_products(arch, backend, 8)
    lines = text.split('\n')
    stored = next(k for k, line in enumerate(lines)
                  if re.match(r'\s*glb_m0\[.*\] = ', line))
    lines[stored:] = [line for line in lines[stored:] if not re.search(
        r'__sync|barrier|amdgcn_fence', line)]
    read = next(k for k, line in enumerate(lines)
                if k > stored and '= glb_m0[' in line)
    # Ahead of the loops and the guard the read stands in.
    while re.match(r'\s*(for|if|#pragma|int32_t) ?', lines[read - 1]):
        read -= 1
    of_d = lambda lines: [r for r in _races('\n'.join(lines), lanes)
                          if r.buffer == 'm0']
    missing = of_d(lines)
    assert missing and {r.kind for r in missing} == {'RAW'}, missing
    assert {abs(r.lane - r.other) for r in missing} == {8}, missing
    assert of_d(lines[:read] + [barrier] + lines[read:]) == []


def test_a_slot_without_an_element_reads_the_rows_of_the_first():
    """Three elements in a group of 32 slots: the 29 that have none load E of
    the first one, and store nothing.  With its pointers in every slot, the
    second and the third one's lanes store what the first one's have read."""
    text, lanes, mults = _accumulated(
        8, 'sm_90', 'cuda', multi_element='force', multi_element_fma='slots')
    own = re.compile(
        r'(size_t v\d+_batchId0 = )batchIdActive0 \? \w+ : (\w+);')
    assert mults == 32 and len(own.findall(text)) == 1

    def races(text):
        found = []
        ke.evaluate_wave(text, lanes, mults=mults, block=True, elements=3,
                         races=found)
        return found
    assert races(text) == []
    shared = races(own.sub(r'\1\2;', text))
    assert shared and {r.buffer for r in shared} == {'m0'}, shared
    assert {r.lane // lanes for r in shared} \
        | {r.other // lanes for r in shared} == {0, 1, 2}, shared


@pytest.mark.parametrize('bases, row', [
    (False, r'(_pre = glb_m0\[.*? \? \(+)(\w+_lead)\b'),
    (True, r'(_glb_m0_lane = glb_m0 \+ \(\w+ \? )(\w+_lead)\b')])
def test_lanes_beyond_the_rows_load_the_first_cell_for_nothing(bases, row):
    """Twelve rows on sixteen lanes, the load of a row taken out of its
    guard: four lanes load the first row, which its lane then stores.  A lane
    that loads another's row under the guard loads it for something."""
    text, lanes, _ = _accumulated(12, 'pvc', 'oneapi', lane_bases=bases)
    row = re.compile(row)
    assert lanes == 16 and len(row.findall(text)) == 1
    assert _races(text, lanes) == []
    found = _races(row.sub(r'\1(\2 ^ 1)', text), lanes)
    assert {(r.buffer, r.kind, r.lane, r.other) for r in found} \
        == {('m0', 'WAR', lane, lane ^ 1) for lane in range(12)}


# --------------------------------------------------------------------------- #
# how long a lane may run
# --------------------------------------------------------------------------- #

def test_a_run_is_given_up_at_the_limit_the_caller_sets():
    src, (lanes, _) = _kernel('chain_three')
    wave = lambda **limit: ke.evaluate_wave(src, lanes, elements=1, **limit)
    lane = lambda **limit: ke.evaluate(src, **limit)
    for run in (wave, lane):
        with pytest.raises(ke.Abort, match='budget exhausted'):
            run(limit=20)
        assert run() == run(limit=10 * ke.LIMIT)


# --------------------------------------------------------------------------- #
# whom a barrier meets
# --------------------------------------------------------------------------- #

def test_each_spelling_says_whom_it_meets():
    races = ke.Races()
    assert races.reach('__syncthreads()') == ('block',)
    assert races.reach('__syncwarp()') == ('warp', None)
    assert races.reach('__syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16))') \
        == ('warp', '0x0000ffffu << (threadIdx.y % 2 * 16)')
    assert races.reach('asm volatile("barrier.sync %0, %1;" :: '
                       '"r"(threadIdx.y + 1), "r"(64) : "memory")') \
        == ('named', 'threadIdx.y + 1', '64')
    assert races.reach('asm volatile("bar.sync 1, 64;")') \
        == ('named', '1', '64')


@pytest.mark.parametrize('lanes', [64, 96])
@pytest.mark.parametrize('name', ['chain_three', 'accumulate_then_read',
                                  'temp_dead_slice_reassign'])
def test_a_multiplication_wider_than_a_warp_is_ordered(name, lanes):
    """Its barrier is a named one, met by the warps of the multiplication
    and nobody else, and every lane of it reaches each."""
    src, (got, _) = _kernel(name, lanes_per_mult=lanes)
    assert got == lanes and 'barrier.sync' in src
    assert _races(src, got, elements=3) == []


def test_the_multiplications_of_a_warp_meet_on_their_own_masks():
    """Two multiplications share a warp and each barrier names its own half:
    run together, each reaches the barrier it waits at, and nothing races."""
    src, (lanes, mults) = _kernel('chain_three', lanes_per_mult=16)
    assert lanes == 16 and mults > 1 and '__syncwarp(0x' in src
    found = []
    ke.evaluate_wave(src, lanes, seed=3, races=found, elements=2,
                     mults=mults, block=True)
    assert found == []


def test_a_multiplication_meets_on_its_own_half_where_the_other_has_none():
    """Where the batch ends at the first multiplication of a warp, the second
    has no element and skips the body: the barrier the first reaches names
    its own half, and it waits for nobody beyond it."""
    src, (lanes, mults) = _kernel('chain_three', lanes_per_mult=16)
    assert lanes == 16 and mults > 1 and '__syncwarp(0x' in src
    found = []
    ke.evaluate_wave(src, lanes, seed=3, races=found, elements=1,
                     mults=mults, block=True)
    assert found == []


def _wide(name='chain_three', lanes=64):
    src, (got, _) = _kernel(name, lanes_per_mult=lanes)
    lines = src.split('\n')
    named = [k for k, line in enumerate(lines) if 'barrier.sync' in line]
    assert named, 'no named barrier in a multiplication wider than a warp'
    return lines, named, got


def test_a_barrier_some_lanes_of_the_multiplication_skip_is_reported():
    """Under a lane guard the lockstep run goes on without the lanes outside;
    the hardware would wait for them."""
    lines, named, lanes = _wide()
    k = named[0]
    guarded = lines[:k] + ['if (threadIdx.x < 40) {', lines[k], '}'] \
        + lines[k + 1:]
    found = _races('\n'.join(guarded), lanes)
    arrivals = [r for r in found if r.kind == 'ARRIVAL']
    assert arrivals and arrivals[0].lane == 40 and arrivals[0].other == 40, \
        found
    assert 'does not reach' in str(arrivals[0])


def test_a_count_its_warps_do_not_fill_is_reported():
    lines, named, lanes = _wide()
    half = [line.replace(f'"r"({lanes})', f'"r"({lanes // 2})')
            for line in lines]
    found = _races('\n'.join(half), lanes)
    assert [r.kind for r in found if r.kind == 'COUNT'], found


def test_a_warp_barrier_does_not_order_the_warps_of_one_multiplication():
    """`__syncwarp` executed by all 64 lanes is two rendezvous, one per warp:
    what one warp stages, the other reads unordered."""
    lines, named, lanes = _wide()
    warp = [('__syncwarp();' if k in named else line)
            for k, line in enumerate(lines)]
    found = _races('\n'.join(warp), lanes)
    across = [r for r in found if r.kind in ('RAW', 'WAR', 'WAW')
              and (r.lane < 32) != (r.other < 32)]
    assert across, found

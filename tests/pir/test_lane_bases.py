# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Global memory is addressed from each lane's own place in it
(`pir.lane_bases`).

What the lane adds to an address is the same for every element of the batch,
and so is the number an access adds to that.  IGC formed the sum of the two
for every access of a kernel ahead of the loop over the batch and held them
all through it: SeisSol's order-5 `volume` with eight simulations took 72 kB
of scratch space a thread, more than half of it for them.

No text shows what a compiler does with it, so these tests ask for what
leaves it nothing to hold: no access adds the lane to its index, the pointer
it goes through is another one for every element, and an address that comes
again further on is one of another pointer.  And for what the change must not
do:

* a number read or written somewhere else -- compared with NumPy's, on the
  host oracle (`sycl_oracle`), which runs the text as it is;
* a lane without a row sent past the end of a buffer;
* a sub-group block read lost, or one made across a store to what it reads;
* another target's text changed.
"""

from __future__ import annotations

import contextlib
import io
import json
import lzma
import re
import warnings
from collections import Counter, defaultdict

import numpy as np
import pytest

import sycl_oracle
from harness import places
from tensorforge import toolchain
from tensorforge.backend import pir
from tensorforge.backend.instructions import abstract_instruction
from tensorforge.backend.pir import (BOOL, INDEX, BufferType, IRBuilder,
                                     MemSpace, Op, ScalarType, block_reads)
from tensorforge.backend.pir.core import SIZE, Stmt, Uniformity, walk_stmts
from tensorforge.backend.pir.lane_bases import FAR, zero
from tensorforge.backend.pir.passes import verify
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import Tensor
from tensorforge.plan.descriptions import GemmDescr
from tensorforge.reference import kernel_eval
from test_block_reads import _spmd_reads
from test_rolling import _projected, _scratch, gemm, make

SEISSOL63 = (places.ROOT / 'tools' / 'bench'
             / 'data' / 'seissol63' / 'oneapi')

#: An access to global memory, up to its index.
ACCESS = re.compile(r'\b((?:v\d+_)?glb_\w+)\[')
#: A lane's place in a buffer: its name, the pointer and what is added.
BASE = re.compile(r'\* (\w+_lane) = \(*(\w+) \+ ([^;]+);')
#: The loop over the batch.
BATCH = re.compile(r'for \(size_t (\w+) = .*?; \1 < (\w+);')
#: The loop of a merged run.
RUN = re.compile(r'^( *)for \(int32_t (batchId\w+) = 0; \2 < \d+; \+\+\2\) \{$'
                 r'(.*?)^\1\}', re.MULTILINE | re.DOTALL)


@pytest.fixture(autouse=True)
def fresh_pool():
    """`test_rolling` hands out one tensor a name, and the generator notes on
    it how it is stored."""
    make.pool = {}


def _generate(descrs, dtype=Datatype.F64, arch='pvc', backend='oneapi',
              **options):
    from tensorforge.generators.generator import Generator
    gen = Generator(descrs, Context(arch=arch, backend=backend, fp_type=dtype,
                                    options=Options(**{'lane_bases': True,
                                                       **options})))
    with contextlib.redirect_stdout(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def _described(tag, kernel):
    from tensorforge.frontend.yateto import DescriptionReader
    blob = json.loads(lzma.decompress(
        (SEISSOL63 / f'{tag}.json.xz').read_bytes()))
    return DescriptionReader(None, {}).read(blob['descriptions'][kernel])


def _seissol(tag, kernel, **options):
    return _generate(_described(tag, kernel)[0],
                     Datatype.F64 if '-d-' in tag else Datatype.F32, **options)


def _code(gen):
    """The text but for the kernel's name and its comments, which say the
    options."""
    return re.sub(r'//.*|(?<=kernel_kernel_)[0-9a-f]{16}', '',
                  gen.get_kernel())


def _transposed():
    """An operand stored the other way round: the lanes are its columns, and
    its rows are what the product sums over."""
    return [GemmDescr(trans_a=True, trans_b=False, a=make('A', [20, 35]),
                      b=make('B', [20, 9]), c=make('C', [35, 9]),
                      alpha=1.0, beta=0.0)]


def _steps(count=3):
    """`X_i+1 = V X_i`: one operator for the whole batch, read again by every
    step."""
    operator = make('V', [20, 20])
    operator.tensor.addressing = Addressing.NONE
    return [gemm(operator, make(f'X{i}', [20, 5]), make(f'X{i + 1}', [20, 5]))
            for i in range(count)]


def _accesses(src):
    """The buffer and the index of every access to global memory, and its
    line."""
    code = re.sub(r'//.*', '', src)
    for m in ACCESS.finditer(code):
        depth, at = 1, m.end()
        while depth:
            depth += {'[': 1, ']': -1}.get(code[at], 0)
            at += 1
        yield m[1], code[m.end():at - 1], code.count('\n', 0, m.start())


def _lanes(src):
    """The numbers that differ from lane to lane, and the guards of a row or
    of a window."""
    names = set()
    for m in re.finditer(r'(?:int32_t (\w+)|bool (\w+)) = ([^;]*);',
                         re.sub(r'//.*', '', src)):
        if ('get_local_id(2)' in m[3]
                or names.intersection(re.findall(r'\w+', m[3]))):
            names.add(m[1] or m[2])
    return names


def _lane_in_an_index(src):
    """The accesses whose index the lane is a part of, or a choice: of
    `p[a ? 1 : 0]` and `p[b ? 1 : 0]` IGC gets the second wrong."""
    lanes = _lanes(src)
    assert lanes
    return [(name, index) for name, index, _ in _accesses(src)
            if ' : (0)' in index
            or lanes.intersection(re.findall(r'\w+', index))]


CASES = {
    'scratch': lambda **o: _generate(_scratch(), **o),
    'projected': lambda **o: _generate(_projected(), **o),
    'projected, merged': lambda **o: _generate(_projected(),
                                               merge_variants=1, **o),
    'eight lanes': lambda **o: _generate(_projected(), lanes_per_mult=8, **o),
    'transposed': lambda **o: _generate(_transposed(), **o),
    'steps': lambda **o: _generate(_steps(), **o),
}
KERNELS = [
    ('elastic-3-d-s8', 'gpu_volume'),
    # Eight simulations on sixteen lanes: two values of the lane in an index,
    # one of them times eight.
    ('elastic-3-s-s8', 'gpu_localFlux[0]'),
    ('elastic-3-d-s8', 'gpu_projectToDR[0]'),
    ('elastic-4-s-s1', 'gpu_derivative'),
    ('viscoelastic-4-d-s1', 'gpu_local'),
    # Windows of the rows, some with their first one on a lane of their own.
    ('viscoelastic-4-d-s1', 'gpu_neighborFluxExt[1]'),
]


@pytest.mark.parametrize('which', CASES)
def test_no_index_has_the_lane_in_it(which):
    src = CASES[which]().get_kernel()
    assert BASE.search(src)
    assert not _lane_in_an_index(src)


@pytest.mark.parametrize('tag, kernel', KERNELS)
def test_nor_one_of_seissols(tag, kernel):
    src = _seissol(tag, kernel).get_kernel()
    assert BASE.search(src)
    assert not _lane_in_an_index(src)


def test_the_lanes_part_is_found_wherever_it_stands():
    """Of an operand stored the other way round the lane is the column: its
    number goes to the pointer with the length of a column."""
    src = CASES['transposed']().get_kernel()
    lead = re.search(r'int32_t (\w+_lead) = ', src)[1]
    assert 'm0[i,j] = m1[k,i] × m2[k,j]' in src
    adds = {'glb_m0': set(), 'glb_m1': set(), 'glb_m2': set()}
    for base, lane, _, _ in _zeros(src).values():
        adds[base].add(re.sub(r'\bv\d+_g\b|[()]', '', lane).strip())
    assert adds == {'glb_m0': {lead},
                    'glb_m1': {f'{lead} * 20', f'? {lead} * 20 : 0_i32'},
                    'glb_m2': {lead, f'? {lead} : 0_i32'}}


def _zeros(src):
    """Of every pointer to a lane's place: the pointer it is made from, what
    the lane adds to that, how many zeros go along and whether the pointer is
    the batch's."""
    loop = BATCH.search(src)
    ahead = src[:loop.start()]
    nothing = re.search(rf'size_t (\w+) = \({loop[2]} >> 62\);', ahead)
    name = nothing[1] if nothing else 'none'
    # There where a pointer has it.
    assert src.count(name) - src.count('// ' + name) > 1 or not nothing
    out = {}
    for m in BASE.finditer(src):
        assert m.start() > loop.start(), m[0]
        zero = re.search(
            rf'\)? \+ \(+{loop[1]} \* {name}\)(?: \* (\d+))?', m[3])
        out[m[1]] = (m[2], m[3][:zero.start()] if zero else m[3],
                     int(zero[1] or 1) if zero else 0,
                     bool(re.search(rf'\b{m[2]} = ', ahead)))
    return out


@pytest.mark.parametrize('tag, kernel', KERNELS)
def test_the_pointer_is_another_one_for_every_element(tag, kernel):
    """An operand of the element has a pointer of its own.  An operator of the
    batch has one for all of them, and a zero with the counter of the loop
    goes along that no compiler can prove to be one; another one goes with
    every further pointer to the same place."""
    zeros = defaultdict(set)
    for base, lane, n, of_batch in _zeros(
            _seissol(tag, kernel).get_kernel()).values():
        zeros[base, lane, of_batch].add(n)
    assert zeros
    for (*_, of_batch), found in zeros.items():
        assert found == set(range(of_batch, of_batch + len(found)))
    if kernel == 'gpu_derivative':
        assert any(of_batch for *_, of_batch in zeros)


@pytest.mark.parametrize('agreed', [Uniformity.BLOCK, Uniformity.GRID])
def test_the_zero_is_one_for_all_whoever_counts(agreed):
    """A block may count the elements of a part of the batch that is its own
    (`sycl_core_threads`): the upper bits are zero in every block."""
    b = IRBuilder()
    count = b.extern_value('n', SIZE, uniform=agreed)
    nothing, made = zero(b, count)
    assert nothing.uniformity == Uniformity.GRID
    assert verify((*b.finish(), made), strict=False) == []


def test_a_kernel_without_such_a_pointer_has_no_zero():
    src = _generate([gemm(make('A', [16, 9]), make('B', [9, 9]),
                          make('C', [16, 9]))]).get_kernel()
    assert BASE.search(src) and '>> 62' not in src


@pytest.mark.parametrize('tag, kernel', [
    ('elastic-4-s-s1', 'gpu_derivative'), ('elastic-3-d-s8', 'gpu_volume')])
def test_an_address_that_comes_again_is_one_of_another_pointer(tag, kernel):
    """No compiler can tell that the two are the same, and hold the first."""
    src = _seissol(tag, kernel).get_kernel()
    found = _zeros(src)
    assert len({(base, lane, zeros) for base, lane, zeros, _
                in found.values()}) == len(found)
    pointers = Counter((base, lane) for base, lane, _, _ in found.values())
    assert max(pointers.values()) > 1
    # An index with a counter in it is any, once the loop is written out.
    last = defaultdict(dict)
    for name, index, line in _accesses(src):
        if name in found:
            here = index if index.isdigit() else ''
            before = [at for other, at in last[name].items()
                      if other == here or not (other and here)]
            assert not before or line - min(before) <= 2 * FAR, (name, index)
            last[name][here] = line


def test_a_loop_the_compiler_writes_out_has_one_pointer():
    """Made ahead of it: on every trip it would be another one."""
    src = _seissol('elastic-3-d-s8', 'gpu_volume').get_kernel()
    loops = re.findall(r'^( *)#pragma unroll\n\1for [^\n]*\n(.*?)^\1\}', src,
                       re.MULTILINE | re.DOTALL)
    assert any('_lane[' in body for _, body in loops)
    assert not any(BASE.search(body) for _, body in loops)


@pytest.mark.parametrize('tag, kernel', [
    ('elastic-3-d-s8', 'gpu_projectToDR[0]'),
    ('viscoelastic-4-s-s1', 'gpu_projectToDR[0]'),
    ('viscoelastic-6-d-s1', 'gpu_derivative')])
def test_every_trip_of_a_run_has_pointers_of_its_own(tag, kernel):
    """A projection to a fault face reads the same derivatives of the element
    for every point in time.  From pointers made ahead of the run, or alike on
    every trip, IGC loads all of them ahead of it, and holds them and their
    addresses through it: 139 kB a thread for the viscoelastic one of order 4
    in single precision with eight simulations, and up to its version 2.11 it
    computes that kernel wrong."""
    runs = RUN.findall(_seissol(tag, kernel, merge_variants=1).get_kernel())
    assert runs
    for _, counter, text in runs:
        made = {m[1]: (m[2], m[3]) for m in BASE.finditer(text)}
        read = {name for name, *_ in _accesses(text)
                if name.endswith('_lane')}
        assert read and read <= set(made)
        for name in read:
            pointer, added = made[name]
            # A trip's own operand is one of a table already.
            assert (re.search(rf'\({counter} \* \w+_nothing\)', added)
                    or f' {pointer} = ' in text), name


@pytest.mark.parametrize('lanes', [8, 16, None])
@pytest.mark.parametrize('dtype', [Datatype.F32, Datatype.F64])
@pytest.mark.parametrize('merged', [0, 1])
@pytest.mark.parametrize('descrs', [_projected, _scratch, _transposed,
                                    _steps])
def test_the_numbers_are_numpys(descrs, merged, dtype, lanes):
    asked = {} if lanes is None else {'lanes_per_mult': lanes}
    gen = _generate(descrs(), dtype, merge_variants=merged, **asked)
    assert BASE.search(gen.get_kernel())
    worst = sycl_oracle.deviations(descrs(), gen)
    bound = 1e-4 if dtype is Datatype.F32 else 1e-12
    assert worst and max(worst.values()) < bound, worst


def _read_outside(monkeypatch, descrs, gen):
    """The operands of which a number is read that their buffer does not have
    for the element."""
    reads, real = defaultdict(set), kernel_eval.Slot.read

    def read(self, base, idx):
        reads[base].add(int(idx))
        return real(self, base, idx)
    monkeypatch.setattr(kernel_eval.Slot, 'read', read)
    assert max(sycl_oracle.deviations(descrs, gen).values()) < 1e-4
    sizes = {m.tensor.name: m.tensor.storage_volume() for d in gen.descr_list
             for op in d.operations() for m in op.matrix_list()}
    found = {name.split('@')[0]: at for name, at in reads.items()}
    assert len(sizes.keys() & found.keys()) > 2
    return [name for name in sizes.keys() & found.keys()
            if min(found[name]) < 0 or max(found[name]) >= sizes[name]]


def test_no_lane_reads_past_the_end(monkeypatch):
    """A lane without a row reads the first lane's number and drops it.  Of a
    matrix of 3 rows and columns, most of sixteen lanes would read behind the
    end from places of their own."""
    descrs = [gemm(make('A', [20, 3]), make('B', [3, 3]), make('C', [20, 3]))]
    gen = _generate(descrs, Datatype.F32)
    src = gen.get_kernel()
    assert not _read_outside(monkeypatch, descrs, gen)
    assert len(re.findall(r'\(v\d+_g \? v\d+_lead : 0_i32\)', src)) == 2
    assert len(re.findall(r'v\d+_g \? v\d+_read : 0\.0f', src)) == 2


@pytest.mark.parametrize('kernel', ['gpu_neighborFluxExt[1]',
                                    'gpu_volumeExt'])
def test_nor_ahead_of_the_beginning(monkeypatch, kernel):
    """Of a window that begins on a later lane, the lanes ahead of it read
    from their own places on where the buffer goes that far."""
    descrs = _described('viscoelastic-4-d-s1', kernel)[0]
    gen = _seissol('viscoelastic-4-d-s1', kernel)
    assert not _read_outside(monkeypatch, descrs, gen)


def _one_load(index=lambda b, lane: lane, guard=None, volume=60, type_=None,
              space=MemSpace.GLOBAL, trips=1):
    """A load by each of sixteen lanes, at `index` where `guard` lets it, in
    a loop of `trips`, and what becomes of it: the pointers made and the
    load."""
    b = IRBuilder(fptype=Datatype.F32)
    buffer = b.value(BufferType(Datatype.F32, (volume,), space), hint='m1')
    lane = b.op('rem', INDEX, b.thread_id('x'), 16, hint='lead')
    with b.for_(0, trips, 1, unroll=True) as loop:
        b.counter = loop.induction
        b.load(buffer, index(b, lane), type_=type_,
               predicate=None if guard is None else guard(b, lane))
    body = b.finish()
    changed = pir.lane_bases(body, b.scratch, pir.element_accesses(body))
    load, = (s for s in walk_stmts(changed) if s.op == Op.LOAD)
    return changed, _bases(changed), load


@pytest.mark.parametrize('kept', [True, False])
def test_a_place_read_ahead_of_a_loop_and_in_it(kept):
    """From the pointer made ahead a loop would read at the same address on
    every trip.  The trips of one that is written out are code like any
    other."""
    b = IRBuilder(fptype=Datatype.F32)
    buffer = b.value(BufferType(Datatype.F32, (60,), MemSpace.GLOBAL),
                     hint='m1')
    lane = b.op('rem', INDEX, b.thread_id('x'), 16, hint='lead')
    b.load(buffer, lane)
    with b.for_(0, 4, 1, unroll=not kept):
        b.load(buffer, lane)
    body = b.finish()
    changed = pir.lane_bases(body, b.scratch, pir.element_accesses(body))
    loop, = (s for s in walk_stmts(changed) if s.op == Op.FOR)
    ahead, inside = (s.args[0] for s in walk_stmts(changed)
                     if s.op == Op.LOAD)
    assert (inside is not ahead) is kept
    assert (inside in [s.target[0] for s in _bases(loop.regions[0].body)]
            ) is kept


def _made_by(body, value):
    return next(s for s in walk_stmts(body) if value in s.target)


@pytest.mark.parametrize('volume, number, away', [
    # There for sixteen lanes, the last time.
    (60, 0, None), (60, 44, None), (60, 45, 0), (60, 59, 0), (15, 0, 0),
    # Ahead of the buffer for the first four lanes.
    (60, -4, 4), (15, -4, 4)])
@pytest.mark.parametrize('guard', [
    lambda b, lane: b.op('lt', BOOL, 3, lane),
    lambda b, lane: b.op('lt', BOOL, b.op('add', INDEX, lane, 5), 4)])
def test_where_the_first_lane_has_no_row_either(guard, volume, number, away):
    """A lane the guard holds back reads from its own place on where that is
    there for all, and otherwise what the first lane does that finds a number
    in the buffer.  It drops it."""
    changed, (base,), load = _one_load(
        lambda b, lane: b.op('add', INDEX, lane, number), guard, volume)
    assert load.predicate is None and load.args[1] == number
    added = _made_by(changed, base.args[1])
    assert (added.op, added.args[2:]) == (
        ('rem', ()) if away is None else ('select', (away,)))
    taken, = (s for s in walk_stmts(changed) if load.target[0] in s.args)
    held = _made_by(changed, taken.args[0])
    assert (taken.op, taken.args[1:]) == ('select', (load.target[0], 0))
    assert held.op == 'lt'


@pytest.mark.parametrize('step, volume, away', [
    # The last of four trips reads at 36, and with the lane at 51.
    (12, 52, None), (12, 51, 0),
    # The last trip reads at -16, and the lanes ahead of 16 not at all.
    (-12, 60, 36)])
def test_the_trips_of_a_loop_count_too(step, volume, away):
    guard = lambda b, lane: b.op('lt', BOOL, 3, lane)
    changed, (base,), _ = _one_load(
        lambda b, lane: b.op('add', INDEX, lane, b.op(
            'mul', INDEX, b.counter, step)), guard, volume, trips=4)
    added = _made_by(changed, base.args[1])
    assert added.args[2:] == (() if away is None else (away,))


def test_a_guard_with_a_counter_in_it_says_nothing_of_the_first_lane():
    """`lane + 16 * trip < 40` holds for the first lane on three trips of
    four.  On the last one every lane would read behind the end."""
    at = lambda b, lane: b.op('add', INDEX, lane,
                              b.op('mul', INDEX, b.counter, 16))
    guard = lambda b, lane: b.op('lt', BOOL, at(b, lane), 40)
    _, bases, load = _one_load(at, guard, 40, trips=4)
    assert not bases and load.predicate is not None


@pytest.mark.parametrize('volume, index', [
    (15, lambda b, lane: b.op('add', INDEX, lane, 15)),
    (15, lambda b, lane: b.op('add', INDEX, lane, b.thread_id('y')))])
def test_a_guarded_load_stays_where_no_place_is_known(volume, index):
    """There is none in the buffer for a lane that is held back, or none the
    text says: it reads the first number, by its index."""
    _, bases, load = _one_load(index, lambda b, lane: b.op(
        'lt', BOOL, 3, lane), volume)
    assert not bases and load.predicate is not None


def test_a_guarded_load_of_a_vector_stays():
    """What the lanes it holds back get is a vector, and the plain zero of a
    `select` is none."""
    _, bases, load = _one_load(type_=ScalarType(Datatype.F32, 2),
                               guard=lambda b, lane: b.op('lt', BOOL, lane, 4))
    assert not bases and load.predicate is not None


def test_what_the_lane_adds_is_one_sum():
    """Nine times the lane from two parts of an index, and the rest of it
    stays."""
    changed, (base,), load = _one_load(volume=600, index=lambda b, lane: b.op(
        'add', INDEX, b.op('add', INDEX, lane, 3),
        b.op('mul', INDEX, lane, 8)))
    times, = (s for s in walk_stmts(changed)
              if s.target and s.target[0] is base.args[1])
    assert times.op == 'mul' and times.args[1] == 9
    assert load.args == (base.target[0], 3)


@pytest.mark.parametrize('space', [MemSpace.SHARED, MemSpace.REGISTER])
def test_another_memorys_place_stays(space):
    """An address in shared memory is four bytes a lane, and nothing holds
    it."""
    changed, bases, _ = _one_load(space=space)
    assert changed and not bases


def test_a_sub_group_block_read_stays_one(monkeypatch):
    """It is found by the lane in the index of the reads it serves."""
    ask = ('elastic-5-d-s1', 'gpu_localFluxAll')
    now = _seissol(*ask).get_kernel()
    monkeypatch.setattr(pir, 'lane_bases', lambda body, *a, **k: body)
    before = _seissol(*ask).get_kernel()
    runs = before.count('tensorforge::subGroupRun<')
    assert runs and now.count('tensorforge::subGroupRun<') == runs
    assert BASE.search(now) and not BASE.search(before)


def _reads_with_a_store_between():
    b = IRBuilder(fptype=Datatype.F32)
    _spmd_reads(b, between=lambda b, g, lane: b.store(g, b.const(1.0), lane))
    return b, b.finish()


def _bases(body):
    return [s for s in walk_stmts(body) if s.attr('lane_base')]


def test_a_store_through_the_lanes_place_ends_a_run():
    """Four reads a sub-group apart with a store to the same buffer behind
    the second are two runs, whatever name the store goes by."""
    b, body = _reads_with_a_store_between()
    changed = pir.lane_bases(body, b.scratch, pir.element_accesses(body, 16))
    assert len(_bases(changed)) == 2              # of the two buffers written
    allocs, names = block_reads.allocations(walk_stmts(changed))
    runs = block_reads.plan_spmd_runs(changed, allocs, names, 16)
    assert [[flat for _, flat in run.reads] for run in runs] == [
        [0, 16], [32, 48]]


@pytest.mark.parametrize('op', [Op.LOAD, Op.STORE])
def test_the_caller_says_which_accesses(op):
    """Another target has its own reason to take an access, and the others
    stay as they are."""
    b, body = _reads_with_a_store_between()
    changed = pir.lane_bases(body, b.scratch, lambda s: s.op == op)
    names = {s.target[0].id for s in _bases(changed)}
    assert names
    for s in walk_stmts(changed):
        if s.op in (Op.LOAD, Op.STORE):
            assert (getattr(s.args[0], 'id', None) in names) == (s.op == op)


# --------------------------------------------------------------------------- #
# Which kernels `auto` does it for
# --------------------------------------------------------------------------- #

def test_how_many_addresses_an_element_has():
    """One for a place however often it is read or written, and for however
    many lanes; one a trip in a loop the compiler writes out, where the trip
    has a part in it, and one in a loop it keeps, which forms them anew."""
    b = IRBuilder(fptype=Datatype.F32)
    m1, m2, m3 = (b.value(BufferType(Datatype.F32, (600,), MemSpace.GLOBAL),
                          hint=name) for name in ('m1', 'm2', 'm3'))
    lane = b.op('rem', INDEX, b.thread_id('x'), 16, hint='lead')
    column = lambda n: b.op('add', INDEX, lane, b.op('mul', INDEX, n, 16))
    value = b.load(m1, lane)
    b.load(m1, column(9))
    b.load(m1, column(9), predicate=b.op('lt', BOOL, lane, 4))
    b.load(m1, 3)
    with b.for_(0, 5, 1, unroll=True) as loop:
        b.load(m1, column(loop.induction))
        b.load(m2, lane)
    with b.for_(0, 5, 1) as loop:
        b.load(m3, column(loop.induction))
        b.load(m3, lane, predicate=b.op('lt', BOOL, lane, 4))
    b.store(m1, value, lane)
    b.store(m2, value, lane)
    body = b.finish()
    assert pir.lane_addresses(body, pir.element_accesses(body)) == (
        2 + 5 + 1 + 2)
    assert pir.lane_addresses(body, lambda s: s.op == Op.STORE) == 2


@pytest.mark.parametrize('lanes, found', [(8, 480), (16, 330), (32, 330)])
def test_what_a_thread_holds(monkeypatch, lanes, found):
    """Of what a whole thread agrees on it holds one, and two multiplications
    on its sixteen lanes agree on nothing."""
    monkeypatch.setattr(abstract_instruction, 'body_pressure',
                        lambda context, body, simd, n: (30, [20, 10]))
    assert abstract_instruction.thread_bytes(
        Context(arch='pvc', backend='oneapi', fp_type=Datatype.F32), (),
        lanes) == found


@pytest.mark.parametrize('ocloc, holds, addresses, taken', [
    (None, 20, 32, False), (None, 21, 32, True), (None, 200, 8, True),
    (None, 1, 185, True), ('27642', 20, 32, False), ('27642.67', 21, 32, True),
    ('39758', 200, 32, True), ('40196.8', 4, 32, False),
    ('40196.8', 5, 32, True), ('40196.8', 14, 8, True),
    ('40196.8', 15, 8, False), ('40196.8', 14, 336, True),
    ('40196.8', 14, 337, False), ('40196.8', 13, 800, True),
    ('41000.3', 15, 800, False)])
def test_auto_goes_by_what_the_registers_would_have_to_hold(
        monkeypatch, ocloc, holds, addresses, taken):
    """The KiB a thread holds and an address of eight bytes a lane for each of
    the element's.  Where more than the addresses does not fit, IGC 2.42.6
    forms every one where it is used by itself."""
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a: ocloc)
    monkeypatch.setattr(pir, 'lane_addresses', lambda body, takes: addresses)
    monkeypatch.setattr(abstract_instruction, 'thread_bytes',
                        lambda *a: holds * 1024)
    says = lambda body=(), **options: abstract_instruction._lane_bases_pay(
        Context(arch='pvc', backend='oneapi', fp_type=Datatype.F32,
                options=Options(**options)), body, 16, None)
    assert says() is taken
    assert says(lane_bases=True) is True and says(lane_bases=False) is False
    # The later one is not left those whose repeated runs are merged.
    run = Stmt(op=Op.FOR, attrs=(('rolled', True),))
    later = ocloc in ('40196.8', '41000.3')
    assert says((run,)) is (taken or later and holds + addresses / 8 > 8)


@pytest.mark.parametrize('ocloc, tag, kernel, taken', [
    (None, 'elastic-3-s-s1', 'gpu_volume', False),
    (None, 'viscoelastic-4-d-s1', 'gpu_local', True),
    (None, 'viscoelastic-4-d-s1', 'gpu_nodalFlux[0]', False),
    ('40196.8', 'viscoelastic-4-d-s1', 'gpu_nodalFlux[0]', True),
    ('40196.8', 'viscoelastic-4-d-s1', 'gpu_local', False),
    ('40196.8', 'elastic-3-d-s8', 'gpu_volume', False)])
def test_auto_leaves_the_others_as_they_were(monkeypatch, ocloc, tag, kernel,
                                             taken):
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a: ocloc)
    texts = {asked: _code(_seissol(tag, kernel, lane_bases=asked))
             for asked in ('auto', True, False)}
    assert texts[True] != texts[False]
    assert texts['auto'] == texts[taken]


@pytest.mark.parametrize('arch', ['skl', 'dg1', 'bdw'])
def test_auto_is_for_the_max_gpu_alone(monkeypatch, arch):
    """The other Intel GPUs have half its registers and were not timed: they
    get the pass where it is asked for."""
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a: None)
    texts = {asked: _code(_seissol('elastic-3-d-s1', 'gpu_volume', arch=arch,
                                   lane_bases=asked))
             for asked in ('auto', True, False)}
    assert texts['auto'] == texts[False] != texts[True]


@pytest.mark.parametrize('ocloc, asked, second, loops', [
    # Room for the first loop's pointers and none for the second's: IGC 2.42.6
    # makes the kernel anew as a whole, or not at all.
    ('40196.8', 'auto', 20, 0), ('40196.8', 'auto', 10, 2),
    # The second needs none.
    ('40196.8', 'auto', 1, 1),
    # The earlier ones never do, and a loop with much in it is where the
    # pointers pay most.
    ('27642', 'auto', 30, 1), (None, 'auto', 30, 1),
    ('40196.8', True, 20, 2), ('40196.8', False, 20, 0)])
def test_every_loop_has_pointers_or_none_has(monkeypatch, ocloc, asked, second,
                                             loops):
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a: ocloc)
    # The second operand of the list is the first loop's alone.
    first = lambda body: any(getattr(a, 'hint', None) == 'glb_m1'
                             for s in walk_stmts(body) for a in s.args)
    monkeypatch.setattr(abstract_instruction, 'thread_bytes',
                        lambda context, body, lanes:
                        (10 if first(body) else second) * 1024)
    monkeypatch.setattr(pir, 'lane_addresses', lambda body, takes: 16)
    gen = _generate(_scratch(), fission=2, lane_bases=asked,
                    merge_variants=False)
    assert len(gen._sections) == 2
    assert [first(s.body) for s in gen._sections] == [True, False]
    assert sum(any(s.attr('lane_base') for s in walk_stmts(section.body))
               for section in gen._sections) == loops
    assert not gen._context.no_lane_bases
    if not loops:
        # The kernel built anew is the one asked for without a pointer.
        make.pool = {}
        other = _generate(_scratch(), fission=2, lane_bases=False,
                          merge_variants=False)
        assert _code(gen) == _code(other)


def test_a_kernel_built_anew_begins_with_its_operands_as_they_were_given(
        monkeypatch):
    """The build before it packed the operators, and a packing that is there
    when a build begins is the caller's to it."""
    from tensorforge.generators import generator
    operators = [Tensor([24, 24], Addressing.NONE,
                        BoundingBox([0, 0], [24, 24]), alias=f'P{i}',
                        datatype=Datatype.F32,
                        data=np.tril(np.full((24, 24), 1.0 + i)))
                 for i in range(4)]
    make.pool.update({(p.alias, (24, 24)): p for p in operators})
    as_given = []
    build = generator.Generator._generate_bound

    def begin(gen):
        as_given.append(all(p.packing is None for p in operators))
        return build(gen)

    monkeypatch.setattr(generator.Generator, '_generate_bound', begin)
    monkeypatch.setattr(generator, 'lane_bases_in_part',
                        lambda context, bodies, lanes:
                        not context.no_lane_bases)
    _generate(_scratch(), Datatype.F32, fission=2, merge_variants=False,
              pack_operands='runs')
    assert as_given == [True, True]
    assert not any(p.packing is None for p in operators)


@pytest.mark.parametrize('arch, backend', [
    ('sm_90', 'cuda'), ('gfx942', 'hip'), ('pvc', 'acpp'), ('pvc', 'esimd')])
def test_no_other_target_has_them(arch, backend):
    src = _seissol('elastic-3-d-s8', 'gpu_volume', arch=arch,
                   backend=backend).get_kernel()
    assert not BASE.search(src) and '>> 62' not in src

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`preload_shards`: the shards of the batch-constant operands that the
block's shared memory holds (`pir.shards`).

Two things are pinned.  That a kernel computes with its shards held what it
computes without -- on the host oracle with every multiplication of the
block taking part, since the copy is the block's and a run of the first
multiplication alone sees only that multiplication's share of it.  And what
is held: the shards the budget admits, least cover first, each keeping the
alignment its operand gives it, copied by the whole block in as few copies
as their layout allows and behind a barrier the oracle cannot do without.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorforge.backend.pir import shards as S
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, SIZE, BufferType,
                                          Effect, MemSpace, Uniformity)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import Options
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig
from tensorforge.reference import kernel_eval as ke

CASES = Path(__file__).resolve().parent / 'cases'

#: Held: a shard buffer, the loads that read it, and its copy.
SHARD = re.compile(r'\bfloat \* (v\d+_shard) = &totalShrMem\[')
_SYNC = re.compile(r'__syncthreads\(\);')


def _module(stem: str):
    path = next(CASES.rglob(f'{stem}.py'))
    spec = importlib.util.spec_from_file_location('tf_shard__' + stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build(stem: str, arch: str = 'sm_86', backend: str = 'cuda',
           report: list = None, lanes: LaneConfig = None, **options):
    """The kernel, its launcher's geometry, and -- where asked for -- what
    the pass reports."""
    mod = _module(stem)
    return _generated(mod.descr_list(), arch, backend, report,
                      getattr(mod, 'DTYPE', None), options,
                      attrs=getattr(mod, 'ATTRS', None), lanes=lanes)


def _generated(descrs, arch, backend, report, fp_type, options, **how):
    if report is not None:
        options['ir_debug'] = 'report'
    ctx = Context(arch=arch, backend=backend, fp_type=fp_type,
                  options=Options(**options))
    gen = Generator(descrs, ctx, **how)
    out = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(out):
        warnings.simplefilter('ignore')
        gen.generate()
    if report is not None:
        report.extend(line[len('shards: '):]
                      for line in out.getvalue().splitlines()
                      if line.startswith('shards: '))
    return gen.get_kernel(), ke.launch_geometry(gen.get_launcher())


def _written(src: str, geometry, elements: int = 1) -> dict:
    """What the kernel leaves in the operands it writes, every
    multiplication of the block taking part."""
    lanes, mults = geometry
    signature = re.search(r'\bkernel_\w+\(([^)]*)\)', src).group(1)
    outputs = {p.split()[-1] for p in signature.split(',')
               if '*' in p and not p.strip().startswith('const')
               and '<const ' not in p}
    assert outputs, 'the kernel writes no operand'
    mem = ke.evaluate_wave(src, lanes, seed=17, globals_only=True,
                           mults=mults, block=True, elements=elements)
    written = {k: v for k, v in mem.items() if k[0] in outputs}
    assert written, 'nothing written to compare'
    return written


def _reads(src: str) -> int:
    """How many loads read a shard buffer."""
    held = SHARD.findall(src)
    return sum(len(re.findall(rf'(?<!\w){b}\[', line))
               for b in held for line in src.splitlines()
               if not re.match(rf'\s*{b}\[', line))


# --------------------------------------------------------------------------- #
# What the kernel computes
# --------------------------------------------------------------------------- #

#: Cases with a batch-constant operand read at an index every thread knows,
#: whose kernels the oracle runs.
HELD = ['addressing_none', 'known_zero_rows']


@pytest.mark.parametrize('budget', [0, 512], ids=['all', 'some'])
@pytest.mark.parametrize('stem', HELD + ['known_zero_tiles'])
def test_the_kernel_computes_what_it_computes_without(stem, budget):
    """Bit for bit: a shard holds the operand's own numbers in the operand's
    own order, and the loads read them there.  `known_zero_tiles` copies
    more elements than its block has threads, a few for each."""
    plain, plain_at = _build(stem)
    held, held_at = _build(stem, preload_shards=True,
                           preload_shard_budget=budget)
    assert SHARD.search(held) and _reads(held), 'nothing held'
    assert _written(held, held_at) == _written(plain, plain_at)


def test_a_wide_load_is_held_whole():
    """Four rows a lane, read as one vector: the shard holds the four."""
    wide = LaneConfig(num_threads=4, num_active_threads=4, lead_width=4)
    plain, plain_at = _build('addressing_none', lanes=wide)
    held, held_at = _build('addressing_none', lanes=wide, preload_shards=True,
                           preload_shard_budget=1 << 20)
    assert re.search(r'\*\([^()]*, 4>\*\)&v\d+_shard\[', held)
    assert _written(held, held_at) == _written(plain, plain_at)


@pytest.mark.parametrize('stem', HELD)
def test_the_copy_is_ordered_ahead_of_the_reads(stem):
    """No race with the barrier behind the copy, and one without it: the
    elements a multiplication reads were copied in by threads of the
    others."""
    src, (lanes, mults) = _build(stem, preload_shards=True)
    assert mults > 1, 'one multiplication per block: nobody else copies'

    def races(text):
        found = []
        ke.evaluate_wave(text, lanes, seed=3, races=found, elements=2,
                         mults=mults, block=True)
        return found

    assert races(src) == []
    lines = src.split('\n')
    loop = next(k for k, line in enumerate(lines) if 'batchId0 = ' in line)
    barrier = max(k for k in range(loop) if _SYNC.search(lines[k]))
    without = '\n'.join(line for k, line in enumerate(lines) if k != barrier)
    assert races(without)


@pytest.mark.parametrize('stem', HELD)
def test_every_thread_of_the_block_copies_its_share(stem):
    """The copy steps by the threads of the block the launcher starts, not
    by the block the body was first built for: a block wider than its
    stride copies an element twice, a narrower one leaves some out."""
    src, (lanes, mults) = _build(stem, preload_shards=True)
    # Named and then used, or declared in the loop head -- an operand stored
    # in one contiguous run is copied by a single `for` and needs no name of
    # its own, where one shaped like the box is copied in guarded pieces.
    # What the two have to agree on is the step, which is what this is about.
    flat = re.search(r'int32_t (v\d+_(?:flat|s)) = \(?threadIdx\.x \+ '
                     r'\(threadIdx\.y \* (\d+)\)\)?', src)
    assert flat and int(flat.group(2)) == lanes
    steps = re.findall(rf'{flat.group(1)} < (\d+); v\d+_s \+= (\d+)\)', src)
    guards = re.findall(rf'if \({flat.group(1)} < (\d+)\)', src)
    # Or written out (`shards.UNROLL`): the passes after the first at the
    # block's threads and its multiples.
    passes = re.findall(rf'int32_t v\d+_s = {flat.group(1)} \+ (\d+);', src)
    assert steps or guards or passes
    assert all(int(step) == lanes * mults for _, step in steps)
    assert all(int(n) <= lanes * mults for n in guards)
    assert all(int(n) % (lanes * mults) == 0 for n in passes)


def test_the_budget_bounds_what_is_held():
    """Bytes of the operand, at most, and more of it for more bytes."""
    held = []
    for budget in (256, 512, 1024):
        report = []
        _build('addressing_none', preload_shards=True,
               preload_shard_budget=budget, report=report)
        line = next(r for r in report if r.startswith('+ '))
        count, total = map(int, re.search(r'(\d+) of (\d+) element',
                                          line).groups())
        assert count * 4 <= budget
        held.append(count)
    assert held == sorted(held) and held[0] < held[-1] <= total


def test_the_shards_leave_the_sm_as_many_blocks_as_it_holds_without():
    """By default the shards take what each block can have more and the SM
    still hold as many blocks -- by shared memory and threads, the block
    sized as one that holds a copy of operator data.  `local_flux`'s
    operators are far more than that on sm_86, so the budget is what
    decides."""
    report = []
    src, (lanes, mults) = _build('local_flux', report=report,
                                 preload_shards=True)
    held = [int(m.group(1)) for m in
            (re.search(r'(\d+) of (\d+) element', r) for r in report) if m]
    total = int(re.search(r'of (\d+) element', report[-1]).group(1))
    assert 0 < held[-1] < total
    shared = int(re.search(r'// launch: .*?, (\d+) B shared', src).group(1))
    arena = int(re.search(r'localShrMem0 = &totalShrMem\[\d+ \* threadIdx\.y '
                          r'\+ (\d+)\]', src).group(1))
    hw = Context(arch='sm_86', backend='cuda',
                 fp_type=Datatype.F32).target.hw

    def blocks(per_block):
        return min(hw.max_block_per_sm,
                   hw.max_local_mem_size_per_block // per_block,
                   hw.max_threads_per_sm // (lanes * mults))

    assert blocks(shared) == blocks(shared - arena * 4)


def test_nothing_to_hold_leaves_the_kernel_as_it_was():
    """`local_flux` stages all of its operators on gfx942: nothing is left
    for a shard, and the kernel is the one without the option."""
    def normal(src):
        return re.sub(r'kernel_\w*?_[0-9a-f]{16}', 'K', '\n'.join(
            line for line in src.splitlines() if '// options:' not in line))

    # Neither copies a merged run's members a trip at a time: that is
    # `stage_members`' question (`test_stage_members`), not this one.
    report = []
    with_, _ = _build('local_flux', 'gfx942', 'hip', report=report,
                      preload_shards=True, stage_members=False)
    without, _ = _build('local_flux', 'gfx942', 'hip', preload_shards=False,
                        stage_members=False)
    assert report and all(r.startswith('- ') for r in report)
    assert normal(with_) == normal(without)


# --------------------------------------------------------------------------- #
# What does not fit, a use at a time (`stream_shards`)
# --------------------------------------------------------------------------- #

#: The room the uses share.
ROOM = re.compile(r'\bfloat \* (v\d+_rest) = &totalShrMem\[')


def _in_turn(**options):
    """`operators_in_turn` with half of one operator's bytes held for the
    whole loop and half a room: `P` half held, the rest of it and half of
    `Q` copied in a use at a time."""
    report = []
    src, geometry = _build('operators_in_turn', report=report,
                           preload_shards=True, preload_shard_budget=1024,
                           stream_shards=0.5, **options)
    return src, geometry, report


def _room(lines):
    """Where the room is filled -- each time the barrier ahead of the copy,
    which is the stores between two -- and the lines that read it."""
    room = next(filter(None, map(ROOM.search, lines))).group(1)
    syncs = [k for k, line in enumerate(lines) if _SYNC.search(line)]
    stores = [k for k, line in enumerate(lines)
              if re.search(rf'\b{room}\[[^]]*\] = ', line)]
    reads = [k for k, line in enumerate(lines)
             if re.search(rf'\b{room}\[', line) and k not in stores]
    return sorted({max(j for j in syncs if j < k) for k in stores}), reads


def test_what_does_not_fit_is_copied_in_a_use_at_a_time():
    """`P` is read, then `Q`, then `P` again: two uses of `P`, one of `Q`,
    and what the kernel computes over several trips of the batch loop, with
    every multiplication of the block, is what it computes without."""
    src, at, report = _in_turn()
    uses = {re.search(r'glb_(m\d+)', r).group(1):
            int(re.search(r'in (\d+) use', r).group(1))
            for r in report if 'use(s)' in r}
    assert sorted(uses.values()) == [1, 2]
    plain, plain_at = _build('operators_in_turn')
    assert _written(src, at, elements=24) == _written(plain, plain_at,
                                                      elements=24)


def test_the_uses_share_one_room():
    """One buffer for all of them, as large as the largest use -- the
    room's share of the budget, 128 elements -- where the uses together
    copy three times that."""
    src, _, report = _in_turn()
    rooms = ROOM.findall(src)
    assert len(rooms) == 1
    copied = sum(int(re.search(r'(\d+) element\(s\) an element', r).group(1))
                 for r in report if 'use(s)' in r)
    assert copied == 3 * 128
    start = int(re.search(rf'{rooms[0]} = &totalShrMem\[(\d+)\]',
                          src).group(1))
    end = int(re.search(r'localShrMem0 = &totalShrMem\[\d+ \* threadIdx\.y '
                        r'\+ (\d+)\]', src).group(1))
    assert end - start == 128


@pytest.mark.parametrize('arch, backend, share', [
    ('gfx942', 'hip', 0.25), ('gfx90a', 'hip', 0.25), ('gfx1250', 'hip', 0.25),
    ('sm_90', 'cuda', 0.0), ('pvc', 'oneapi', 0.0)])
def test_the_room_is_amds_default(arch, backend, share):
    """A quarter of the shards' budget on AMD, where the shards are on and
    the room is measured; nothing where the shards are off."""
    ctx = Context(arch=arch, backend=backend, fp_type=Datatype.F32)
    assert ctx.get_user_options().stream_shards == share


def test_the_block_takes_the_loop_as_one_group():
    """The copies' barriers stand in the batch loop, which the whole block
    then takes in step: one group, as large as the block."""
    src, (lanes, mults), _ = _in_turn()
    group = int(re.search(r'threadIdx\.y - threadIdx\.y % (\d+)\)', src).group(1))
    assert group == mults > 1


def test_nothing_is_copied_a_use_at_a_time_in_a_loop_out_of_step():
    """A batch loop each multiplication takes on its own: a block barrier
    there waits for threads that left it, and their share of the copy is
    missing.  So no room, whatever the caller asks."""
    b, body = _section()
    report = []
    out = S.shard_loads(body, b.scratch, arena='totalShrMem', align=4,
                        budget=16, mults=2, threads=32, fptype=Datatype.F32,
                        stream_rest=0.5, report=report)
    assert ('- a batch loop the block does not take in step: nothing copied '
            'a trip or a use at a time') in report
    assert not any(a.space is MemSpace.SHARED and 'rest' in str(a.base)
                   for x in S.walk_stmts(out) for a in x.accesses)


@pytest.mark.parametrize('side', ['ahead', 'behind'])
def test_a_use_is_fenced_on_both_sides(side):
    """No race with both barriers of a use's copy, and one without either:
    ahead of the copy, the use before still reads the room; behind it, the
    use reads what other multiplications' threads copied.  The second
    use's copy, whose room the first use read."""
    src, (lanes, mults), _ = _in_turn()
    assert mults > 1

    def races(text):
        found = []
        ke.evaluate_wave(text, lanes, seed=3, races=found, elements=16,
                         mults=mults, block=True)
        return found

    assert races(src) == []
    lines = src.split('\n')
    filled, _ = _room(lines)
    assert len(filled) >= 2, 'one use only'
    ahead = filled[1]
    barrier = ahead if side == 'ahead' else min(
        k for k, line in enumerate(lines) if k > ahead and _SYNC.search(line))
    without = '\n'.join(line for k, line in enumerate(lines) if k != barrier)
    assert races(without)


def _rounds(*runs, **options):
    """`N = P X` and `Y = Q N` with batch-constant `P` and `Q`, for every
    `(count, columns)` that many times over as many columns.  Once, the two
    products are statements of the batch loop's body; more often, they are a
    merged run, whose loop is one statement that reads both operators."""
    def box(alias, rows, cols, addressing=Addressing.STRIDED):
        return SubTensor(Tensor([rows, cols], addressing,
                                BoundingBox([0, 0], [rows, cols]),
                                alias=alias, datatype=Datatype.F32))

    p = box('P', 12, 8, Addressing.NONE)
    q = box('Q', 8, 12, Addressing.NONE)
    descrs = []
    for g, (count, cols) in enumerate(runs):
        for k in range(count):
            n = box(f'N{g}{k}', 12, cols)
            descrs += [GemmDescr(False, False, p, box(f'X{g}{k}', 8, cols), n,
                                 alpha=1.0, beta=0.0),
                       GemmDescr(False, False, q, n, box(f'Y{g}{k}', 8, cols),
                                 alpha=1.0, beta=0.0)]
    return _generated(descrs, 'sm_86', 'cuda', None, Datatype.F32,
                      {'merge_variants': True, **options})


#: 256 bytes held for the whole loop and a room of as many, where each
#: operator of `_rounds` is 384: the room takes what is left of `P` and some
#: of `Q`, or more of `Q` alone.
TIGHT = {'preload_shards': True, 'preload_shard_budget': 512,
         'stream_shards': 0.5}

#: The loop of a merged run.
RUN = re.compile(r'\bfor \(int32_t batchIdv\d+ = 0; ')


def test_a_merged_run_finds_every_operator_it_reads_in_the_room():
    """`P`, then `Q`, then a run that reads both.  No other operator is read
    between `Q`'s own product and the run, but `P` is copied in again ahead
    of the run, over what `Q`'s copy left -- so `Q` is as well."""
    plain, plain_at = _rounds((1, 2), (3, 4), preload_shards=False)
    src, at = _rounds((1, 2), (3, 4), **TIGHT)
    lines = src.split('\n')
    (run,) = [k for k, line in enumerate(lines) if RUN.search(line)]
    filled, reads = _room(lines)
    assert len(filled) == 3 and max(filled) < run < max(reads)
    assert _written(src, at, elements=16) == _written(plain, plain_at,
                                                      elements=16)


def test_two_merged_runs_in_a_row_read_one_copy():
    """Both runs read both operators, and nothing goes over them between the
    first and the second: the room is filled once, ahead of the first."""
    plain, plain_at = _rounds((3, 4), (3, 3), preload_shards=False)
    src, at = _rounds((3, 4), (3, 3), **TIGHT)
    lines = src.split('\n')
    first, second = [k for k, line in enumerate(lines) if RUN.search(line)]
    filled, reads = _room(lines)
    assert len(filled) == 1 and filled[0] < first
    assert any(first < k < second for k in reads) and max(reads) > second
    assert _written(src, at, elements=16) == _written(plain, plain_at,
                                                      elements=16)


class _Statement:
    """What `_rest` walks: a statement, and those `inside` it."""

    def __init__(self, *inside):
        self.regions = (SimpleNamespace(body=inside),) if inside else ()
        self._flat = None


def _filled(reads, free):
    """What `_rest` makes of a batch loop whose statement `n` reads the
    operands `reads[n]`, eight elements of each: the operands it copies in
    ahead of each statement, and the statement ahead of which the copy
    stands that a load, by its operand and its own statement, reads."""
    operands = {name: _Buffer(name) for name in sorted(set().union(*reads))}
    body, loads, which = [], [], {}
    for n, names in enumerate(reads):
        inside = {name: _Statement() for name in sorted(names)}
        body.append(_Statement(*inside.values()))
        for name, stmt in inside.items():
            which[id(stmt)] = name, n
            loads.append(S._Load(stmt=stmt, buffer=operands[name], lo=0, hi=7,
                                 cover=0, position=len(loads)))
    place = {id(stmt): n for n, stmt in enumerate(body)}
    copied, read = {}, {}
    for shard in S._rest(S._shards(loads), [], free, 4, SimpleNamespace(
            regions=(SimpleNamespace(body=tuple(body)),))):
        at = place[id(shard.use)]
        copied.setdefault(at, set()).add(shard.buffer.id)
        read.update({which[id(load.stmt)]: at for load in shard.loads})
    return copied, read


@pytest.mark.parametrize('free', [64, 8], ids=['room for all', 'for one'])
def test_a_load_reads_what_the_last_copy_ahead_of_it_left(free):
    """Four statements that read three operands in every way there is.  The
    room is one set of cells, and what a load finds there is the last copy
    ahead of it, whichever operand that was made for.  And nothing is copied
    in twice: a statement that reads no more than the one ahead of it finds
    it all there."""
    some = [frozenset(names) for n in range(4)
            for names in itertools.combinations('PQR', n)]
    for reads in itertools.product(some, repeat=4):
        copied, read = _filled(reads, free)
        assert free == 8 or len(read) == sum(map(len, reads))
        for (name, n), at in read.items():
            assert at == max(k for k in copied if k <= n), (reads, name, n)
        for n, names in copied.items():
            assert names <= reads[n], (reads, n)
            assert n == 0 or not reads[n] <= reads[n - 1], (reads, n)


# --------------------------------------------------------------------------- #
# What a load to hold is
# --------------------------------------------------------------------------- #

def _section(index='lane', written=False, trips=0, below=None):
    """A batch loop reading a batch-constant operand bound ahead of it, at
    `index`: the lane's own element, every lane the same one, or one of the
    element's own; `written` stores to the operand in the loop as well, and
    `trips` reads it in a counted loop too, a lane block every trip.  With
    `below` the lanes from that one on read eight elements further, in the
    second arm of a branch."""
    b = IRBuilder(fptype=Datatype.F32, arena='shrMem')

    def binding(name, base, args=(), writable=False, offset=''):
        return b.decl_expr(
            f'const float *const __restrict__ {name}', f'&{base}[{offset}0]',
            BufferType(Datatype.F32, (64,), MemSpace.GLOBAL,
                       readonly=not writable), base, args=args,
            kind=Effect.READ, space=MemSpace.GLOBAL, hint=name, extern=name)

    operand = binding('glb_m1', 'm1')
    count = b.extern_value('numElements0', SIZE, hint='count')
    with b.for_('start', count, 'stride', hint='batchId0', index_type=SIZE,
                uniform=Uniformity.MULT) as f:
        f._next_index = b.op('add', SIZE, f.induction, 'stride', hint='next')
        out = binding('glb_m0', 'm0', args=(f.induction,), writable=True,
                      offset='{0} * 64 + ')
        lane = b.thread_id('x')
        at = {'lane': lane, 'uniform': 3,
              'element': b.op('rem', INDEX, f.induction, 64)}[index]
        if below is None:
            b.store(out, b.load(operand, at, hint='a'), lane)
        else:
            branch = b.if_else(b.op('lt', BOOL, lane, below, hint='g'), ())
            with branch.then():
                b.store(out, b.load(operand, at, hint='a'), lane)
            with branch.otherwise():
                at = b.op('add', INDEX, lane, 8, hint='i')
                b.store(out, b.load(operand, at, hint='a'), lane)
        if written:
            b.store(binding('glb_w', 'm1', writable=True), 0.0, lane)
        if trips:
            with b.for_(0, trips, 1, hint='t') as t:
                at = b.op('add', INDEX, lane,
                          b.op('mul', INDEX, t.induction, 32))
                b.store(out, b.load(operand, at, hint='t'), lane)
    return b, b.finish()


@pytest.mark.parametrize('index, written, expected', [
    ('lane', False, '+ v0_glb_m1: 1 of 1 shard(s), 32 of 32 element(s)'),
    ('uniform', False, '- no load to hold'),
    ('element', False, '- 1 load(s): an index not known per thread '
                       '(the element)'),
    ('lane', True, '- 1 load(s): the kernel writes the operand')])
def test_a_load_held_reads_an_operand_nothing_writes_at_an_index_each_lane_knows(
        index, written, expected):
    """A lane reads its own element: held.  Every lane one element: a
    scalar load, left alone.  An element's own: a shard per element is no
    shard.  An operand the kernel writes: what a shard holds would go
    stale.  Who only asks whether anything would be held is told the same,
    for the same reasons (`holds_shards`)."""
    b, body = _section(index, written)
    report = []
    out = S.shard_loads(body, b.scratch, arena='totalShrMem', align=4,
                        budget=1024, mults=2, threads=32,
                        fptype=Datatype.F32, report=report)
    assert expected in report
    assert (out is body) == (not expected.startswith('+'))
    asked = []
    assert S.holds_shards(body, arena='totalShrMem', align=4, budget=1024,
                          mults=2, threads=32, fptype=Datatype.F32,
                          report=asked) == (out is not body)
    assert out is not body or asked == report


@pytest.mark.parametrize('spec, held', [
    (dict(budget=32), True), (dict(budget=31), False),
    (dict(budget=32, static=False), False)])
def test_whether_anything_is_held_is_asked_by_what_it_is_held_by(spec, held):
    """The lane block fits into 32 elements and into no fewer, and an operand
    of the whole batch is held only where the caller wants those."""
    b, body = _section()
    how = dict(arena='totalShrMem', align=4, mults=2, threads=32,
               fptype=Datatype.F32, **spec)
    assert S.holds_shards(body, **how) == held
    assert (S.shard_loads(body, b.scratch, **how) is not body) == held


def test_a_load_over_the_trips_of_a_loop_takes_no_lane_block_with_it():
    """The load in the loop reads two lane blocks, one of them the one the
    load ahead of it reads.  Its shard is both and does not fit; the lane
    block alone does, and is held for the load that reads only it."""
    b, body = _section(trips=2)
    report = []
    S.shard_loads(body, b.scratch, arena='totalShrMem', align=4, budget=40,
                  mults=2, threads=32, fptype=Datatype.F32, report=report)
    assert report[-1] == '+ v0_glb_m1: 1 of 2 shard(s), 32 of 96 element(s)'


def test_the_second_arm_of_a_branch_is_read_by_the_lanes_left_out():
    """Lanes 0 to 7 read their own elements, lanes 8 to 31 eight further:
    elements 0 to 7 and 16 to 39."""
    b, body = _section(below=8)
    report = []
    S.shard_loads(body, b.scratch, arena='totalShrMem', align=4, budget=1024,
                  mults=2, threads=32, fptype=Datatype.F32, report=report)
    assert report[-1] == '+ v0_glb_m1: 2 of 2 shard(s), 32 of 32 element(s)'


# --------------------------------------------------------------------------- #
# What is held, and how it is copied
# --------------------------------------------------------------------------- #

class _Buffer:
    """What `shards` reads of an operand: its identity."""

    def __init__(self, ident):
        self.id = ident


def _load(cover, position=0):
    return S._Load(stmt=None, buffer=None, lo=0, hi=0, cover=cover,
                   position=position)


def _shard(buffer, lo, size, cover=0, position=0):
    return S._Shard(buffer, lo, lo + size - 1,
                    [_load(cover, position)])


def test_the_shards_whose_loads_wait_soonest_go_first():
    """Least cover first, then in the loop's order, each as long as it
    fits."""
    a = _Buffer(1)
    late, soon, sooner = (_shard(a, 0, 32, cover=9), _shard(a, 64, 32, cover=2),
                          _shard(a, 128, 32, cover=0, position=5))
    assert S._choose([late, soon, sooner], free=64, align=4) == [sooner, soon]
    assert S._choose([late, soon, sooner], free=63, align=4) == [sooner]


def test_a_shard_is_counted_with_the_gap_its_alignment_takes():
    """The gap ahead of it in its buffer, where `_layout` puts it, and a
    buffer after the first with what its start's alignment may take."""
    a, b = _Buffer(1), _Buffer(2)
    first, second = _shard(a, 1, 30), _shard(a, 33, 30)
    assert S._choose([first], free=31, align=4) == [first]
    assert S._choose([first], free=30, align=4) == []
    assert S._choose([first, second], free=63, align=4) == [first, second]
    assert S._choose([first, second], free=62, align=4) == [first]
    size, _ = S._layout([first, second], align=4)[a.id]
    assert size == 63
    other = _shard(b, 0, 30)
    assert S._choose([first, other], free=64, align=4) == [first, other]
    assert S._choose([first, other], free=63, align=4) == [first]


def test_a_shard_keeps_the_alignment_its_operand_gives_it():
    """A shard starts in its buffer where its first element is on the
    alignment it has in the operand, so a wide load stays as aligned."""
    a = _Buffer(1)
    shards = [_shard(a, lo, 21) for lo in (3, 59, 115)]
    size, placed = S._layout(shards, align=4)[a.id]
    assert [base % 4 for _, base in placed] == [lo % 4 for lo in (3, 59, 115)]
    assert all(b1 >= b0 + 21 for (_, b0), (_, b1) in zip(placed, placed[1:]))
    assert size == placed[-1][1] + 21


def test_runs_at_one_distance_are_one_copy():
    """A lane block of every column -- one length, one distance in the
    operand and in the buffer -- is copied by one copy, and what follows
    each other in both is one run."""
    a = _Buffer(1)
    columns = [(_shard(a, 32 + 56 * k, 24), 24 * k) for k in range(9)]
    assert S._copies(columns) == [S._Copy(32, 0, 24, 9, 56, 24)]
    joined = [(_shard(a, 0, 16), 0), (_shard(a, 16, 16), 16)]
    assert S._copies(joined) == [S._Copy(0, 0, 32)]
    ragged = [(_shard(a, 0, 16), 0), (_shard(a, 40, 8), 16),
              (_shard(a, 80, 16), 24)]
    assert [c.count for c in S._copies(ragged)] == [16, 8, 16]


def _dense_volume_f64(monkeypatch=None, **options):
    """SeisSol's volume at order 6, dense and in double precision, for
    gfx942: `Q += kDivM_d (I star_d)` over three 56 x 56 operators of 25 kB,
    which a 64 kB block cannot preload whole.  The kernel, its launch, and
    the blocks the registers leave a CU (`_register_blocks_at_most`)."""
    import json
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.helper import generate_tmp_matrix
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr

    def t(shape, alias, addressing=Addressing.STRIDED):
        return SubTensor(Tensor(list(shape), addressing,
                                BoundingBox([0, 0], list(shape)),
                                alias=alias, datatype=Datatype.F64))
    i, q = t((56, 9), 'I'), t((56, 9), 'Q')
    descrs = []
    for d in range(3):
        star = t((9, 9), f'star{d}')
        tmp = SubTensor(generate_tmp_matrix(i, star))
        descrs.append(GemmDescr(False, False, i, star, tmp))
        descrs.append(GemmDescr(False, False,
                                t((56, 56), f'kDivM{d}', Addressing.NONE),
                                tmp, q, alpha=1.0, beta=1.0))
    # The budget the registers leave, without the room for what does not fit
    # (`stream_shards`, on by default on AMD), which takes what the block has
    # left instead.
    options.setdefault('stream_shards', 0.0)
    seen = []
    if monkeypatch is not None:
        real = Generator._register_blocks_at_most

        def spy(self, body, mults):
            out = real(self, body, mults)
            seen.append(out)
            return out
        monkeypatch.setattr(Generator, '_register_blocks_at_most', spy)
    ctx = Context(arch='gfx942', backend='hip', fp_type=Datatype.F64,
                  options=Options(merge_variants=False, **options))
    gen = Generator(descrs, ctx)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    src = gen.get_kernel()
    launch = json.loads(re.search(r'tensorforge-meta: (\{.*\})',
                                  src).group(1))['launch']
    return src, launch, seen, ctx.target.hw


def test_on_amd_the_shards_take_what_the_registers_leave(monkeypatch):
    """Where even the fewest registers hipcc could allocate for the body
    leave a CU fewer blocks than its shared memory and threads would, those
    blocks are what the shards leave room for (`Preferences.register_floor`):
    more than the eighth of a CU that eight blocks of 256 threads would
    leave each, and never so much that shared memory holds fewer blocks than
    the registers do."""
    src, launch, seen, hw = _dense_volume_f64(monkeypatch,
                                              preload_shards=True)
    registers = seen[-1]
    threads = launch['threads_per_mult'] * launch['mults_per_block']
    assert registers is not None
    assert registers < hw.max_threads_per_sm // threads
    shared = launch['shared_bytes']
    assert hw.max_local_mem_size_per_block // shared >= registers
    assert shared > hw.max_local_mem_size_per_block // (
        hw.max_threads_per_sm // threads)
    assert re.search(r'\bdouble \* v\d+_shard = &totalShrMem\[', src)


def test_without_a_floor_the_registers_are_not_asked(monkeypatch):
    """A target that states no floor sizes the shards by shared memory and
    threads alone, as before: the registers could not be known to bind."""
    from dataclasses import replace
    from tensorforge.common import target as T
    monkeypatch.setitem(T.PREFERENCES, 'amd',
                        replace(T.PREFERENCES['amd'], register_floor=None))
    _, launch, seen, hw = _dense_volume_f64(monkeypatch, preload_shards=True)
    assert seen and all(s is None for s in seen)
    threads = launch['threads_per_mult'] * launch['mults_per_block']
    assert launch['shared_bytes'] <= hw.max_local_mem_size_per_block // (
        hw.max_threads_per_sm // threads)

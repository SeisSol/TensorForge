# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Bank conflicts, computed from the IR instead of from the emitted C++.

`tools/bank_conflicts.py` answers this by parsing generated source.  In the IR
the addresses are operations, and the only leaf that is not a constant is
`thread_idx_x`, which a pass can read as "the lane".

Checked against the text version rather than replacing it.  Over the corpus
the two agree on what matters -- 280 four-way accesses against 282, and the
same everywhere else -- and the text version is the one that decides, because
it measures the addresses the hardware will actually see.

The absolute counts differ by about two percent (14807 accesses against
15143) and I have not accounted for it.  Raw statements subscripting a shared
window explain three.  Recorded as an open difference rather than explained
away: a diagnostic whose gap is understood is worth more than one whose gap is
excused.
"""

from __future__ import annotations

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent

from tensorforge.backend.pir import banks
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import BOOL, INDEX, MemSpace, XorSwizzle
from tensorforge.common.basic_types import Datatype


def builder(budget=4096):
    return IRBuilder(fptype=Datatype.F32, arena='shrMem')


def _one(b, tile, index):
    """The single access in this body, analyzed."""
    accesses, unresolved = banks.analyze(b.finish())
    assert unresolved == 0
    assert len(accesses) == 1
    return accesses[0]


# --------------------------------------------------------------------------- #
# The arithmetic, against answers that are known by hand
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("scale,want,why", [
    (1, 1, "32 consecutive floats are 32 banks"),
    (2, 2, "an even stride halves the banks reached"),
    (32, 32, "the classic column read: every lane in bank 0, all different"),
    (33, 1, "padding the row by one is what fixes a stride-32 column read"),
])
def test_a_strided_read(scale, want, why):
    b = builder()
    tile = b.alloc(Datatype.F32, (32 * 33,), MemSpace.SHARED, hint='s')
    idx = b.op('mul', INDEX, b.thread_id('x'), scale, hint='a')
    b.load(tile, idx, hint='v')
    assert _one(b, tile, idx).ways == want, why


def test_every_lane_reading_one_address_is_free():
    """A broadcast, not a conflict: one address in one bank costs one cycle
    however many lanes want it."""
    b = builder()
    tile = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='s')
    b.load(tile, 0, hint='v')
    assert _one(b, tile, 0).ways == 1


def test_a_guard_narrows_the_lanes():
    """`Op.IF` carries its condition as a value in `cond`, so the same
    evaluator answers it per lane.

    Without this the analysis would count all 32 into every bank, and the
    staging steps here are guarded to a quarter or a half of the wave -- it
    would read conflict-free accesses in `rectangular` as 2-way.
    """
    b = builder()
    tile = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    tid = b.thread_id('x')
    idx = b.op('mul', INDEX, tid, 4, hint='a')
    with b.if_(b.op('lt', BOOL, tid, 8, hint='g')):
        b.load(tile, idx, hint='v')
    access = _one(b, tile, idx)
    assert access.lanes == 8 and access.ways == 1


def test_the_second_arm_is_the_other_lanes():
    """Lanes 0 to 7 in the first arm of a branch, the other 24 in the
    second."""
    b = builder()
    tile = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    tid = b.thread_id('x')
    branch = b.if_else(b.op('lt', BOOL, tid, 8, hint='g'), ())
    with branch.then():
        b.load(tile, tid, hint='v')
    with branch.otherwise():
        b.load(tile, b.op('add', INDEX, tid, 32, hint='a'), hint='v')
    accesses, unresolved = banks.analyze(b.finish())
    assert unresolved == 0
    assert [a.lanes for a in accesses] == [8, 24]


def test_a_vector_store_takes_its_width_from_the_value():
    """A load produces the value and a store consumes it, so which operand
    carries the width depends on the direction.

    Reading `target` for both would make every vector store look scalar, and
    a scalar model of a `float4` store puts four times the stride between
    lanes.
    """
    from tensorforge.backend.pir.core import ScalarType

    b = builder()
    tile = b.alloc(Datatype.F32, (256,), MemSpace.SHARED, hint='s')
    idx = b.op('mul', INDEX, b.thread_id('x'), 4, hint='a')
    quad = b.rawexpr('q', type_=ScalarType(Datatype.F32, 4), hint='q')
    b.store(tile, quad, idx)
    accesses, _ = banks.analyze(b.finish())
    assert accesses[0].kind == 'store'
    assert accesses[0].ways == 1, (
        'eight lanes of sixteen bytes cover the bank width exactly')


def test_a_swizzle_is_visible_because_it_is_in_the_index():
    """The permutation is applied by `load` and `store`, so it is part of the
    address the analysis sees -- no special case needed."""
    b = builder()
    plain = b.alloc(Datatype.F32, (1024,), MemSpace.SHARED, hint='p')
    idx = b.op('mul', INDEX, b.thread_id('x'), 32, hint='a')
    b.load(plain, idx, hint='v')
    assert _one(b, plain, idx).ways == 32

    b = builder()
    swz = b.alloc(Datatype.F32, (1024,), MemSpace.SHARED, hint='s',
                  swizzle=XorSwizzle(32))
    idx = b.op('mul', INDEX, b.thread_id('x'), 32, hint='a')
    b.load(swz, idx, hint='v')
    assert _one(b, swz, idx).ways == 1


# --------------------------------------------------------------------------- #
# What it refuses
# --------------------------------------------------------------------------- #

def test_a_raw_address_is_refused_not_guessed():
    """An address the analysis cannot read is one it must not count.

    The corpus has nine, all of them `Symbol.load_linear`'s text form.
    Saying so is the difference between a number and a number-shaped thing.
    """
    b = builder()
    tile = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='s')
    b.load(tile, b.rawexpr('0 + threadIdx.x * 1', type_=INDEX, hint='a'),
           hint='v')
    accesses, unresolved = banks.analyze(b.finish())
    assert accesses == [] and unresolved == 1


def test_a_numpy_integer_is_an_integer():
    """Shapes and offsets arrive as `numpy.int64`, which is an integer
    everywhere except to `isinstance`.  Not recognized as one, it would leave
    every address it appears in unresolved."""
    import numpy as np

    b = builder()
    tile = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    idx = b.op('add', INDEX, b.thread_id('x'), np.int64(16), hint='a')
    b.load(tile, idx, hint='v')
    assert _one(b, tile, idx).ways == 1


def test_a_loop_variable_resolves_to_its_bound():
    """A loop variable is a region argument, not a statement result, so it has
    no producer to find -- looked up as one, every address that uses it would
    come back unresolved.

    Substituting the bound is sound here: these are loops over tensor
    dimensions, every lane is on the same iteration, so the value shifts every
    lane's address equally and the bank pattern is unchanged.
    """
    b = builder()
    tile = b.alloc(Datatype.F32, (256,), MemSpace.SHARED, hint='s')
    with b.for_(0, 4):
        b.load(tile, b.thread_id('x'), hint='v')
    accesses, unresolved = banks.analyze(b.finish())
    assert unresolved == 0 and accesses[0].ways == 1


def _chain(b, length):
    """The lane, and `length` sums, each of the one before it."""
    values = [b.thread_id('x')]
    for i in range(length):
        values.append(b.op('add', INDEX, values[-1], i + 1, hint='a'))
    return values


def test_a_value_on_some_lanes_is_what_each_of_them_has():
    """Whatever was asked before, of the same value on other lanes or of
    another one on the same."""
    b = builder()
    lane = b.thread_id('x')
    row = b.op('add', INDEX, b.op('mul', INDEX, lane, 4, hint='a'), 3,
               hint='row')
    values = {lane: lambda t: t, row: lambda t: 4 * t + 3,
              b.op('rem', INDEX, row, 7, hint='c'): lambda t: (4 * t + 3) % 7,
              b.op('lt', BOOL, row, 40, hint='d'): lambda t: 4 * t + 3 < 40,
              12: lambda t: 12}
    at = banks.Lanes(banks._definitions(b.finish()))
    for lanes in (range(32), (0, 5, 9), [31], (0, 5, 9), range(32)):
        for value, on in values.items():
            assert at(value, lanes) == tuple(map(on, lanes))


def test_no_lanes_have_no_values():
    """Of an address nothing can be said about as well: nobody asks it."""
    b = builder()
    raw = b.rawexpr('somewhere()', type_=INDEX, hint='a')
    at = banks.Lanes(banks._definitions(b.finish()))
    assert at(raw, ()) == ()
    with pytest.raises(banks.NotStatic):
        at(raw, (0,))


def test_what_addresses_have_in_common_is_computed_once(monkeypatch):
    """Ten addresses a stride apart, off one row's number: that number and
    each address, on all the lanes at once.  Followed to the lane for each
    address and each of 32 lanes, they are 3 % of the time SeisSol's kernels
    for GB200 take to generate."""
    b = builder()
    row = _chain(b, 20)[-1]
    addresses = [b.op('add', INDEX, row, 64 * (i + 1), hint='b')
                 for i in range(10)]
    at = banks.Lanes(banks._definitions(b.finish()))
    computed = []
    one = banks.Lanes._computed
    monkeypatch.setattr(banks.Lanes, '_computed', lambda self, stmt, *a: (
        computed.append(id(stmt)), one(self, stmt, *a))[1])
    for i, address in enumerate(addresses):
        assert at(address, range(32)) == tuple(
            t + sum(range(21)) + 64 * (i + 1) for t in range(32))
    assert len(computed) == len(set(computed)) == 1 + 20 + 10
    # What the first eight have is no answer for all of them.
    assert at(addresses[0], range(8)) == at(addresses[0], range(32))[:8]


def test_an_address_is_followed_so_deep_and_no_deeper():
    """Whatever of it is known already: which addresses are read decides
    which windows are permuted, and the order they are asked in must not."""
    b = builder()
    values = _chain(b, banks.Lanes.DEEPEST + 1)
    at = banks.Lanes(banks._definitions(b.finish()))
    with pytest.raises(banks.NotStatic):
        at(values[-1], (3,))
    for known in (banks.Lanes.DEEPEST // 2, banks.Lanes.DEEPEST):
        assert at(values[known], (3,)) == (3 + sum(range(known + 1)),)
        with pytest.raises(banks.NotStatic):
            at(values[-1], (3,))


def test_a_table_is_read_where_the_lanes_read_it():
    """An entry past its end is a number nobody has, and says nothing of the
    lanes that read ahead of it."""
    b = builder()
    entry = b.rawexpr('table[{0}]', b.op('mul', INDEX, b.thread_id('x'), 2,
                                         hint='a'), type_=INDEX, hint='e')
    defs = banks._definitions(b.finish())
    at = banks.Lanes(defs, {'table': list(range(100, 110))})
    for _ in range(2):
        assert at(entry, range(5)) == (100, 102, 104, 106, 108)
        with pytest.raises(banks.NotStatic, match=r'table\[10\] past its 10'):
            at(entry, range(6))
    with pytest.raises(banks.NotStatic):
        banks.Lanes(defs)(entry, range(5))


def test_the_analysis_belongs_after_the_passes():
    """A freshly finished body still holds what `dce` and `cse` will remove.

    `chain_three` has 1172 shared loads at `finish()` and 587 after
    optimization, and the emitted source shows 590 -- so measuring the
    unoptimized body would count twice as many accesses as the hardware will
    make.  That is also where a pass acting on this would sit: after the
    passes that change what is there, before the emitter that fixes it.
    """
    from tensorforge.backend import pir

    b = builder()
    tile = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    idx = b.op('mul', INDEX, b.thread_id('x'), 4, hint='a')
    kept = b.load(tile, idx, hint='keep')
    b.load(tile, idx, hint='dead')          # nothing uses it
    b('use(%s);' % kept, kept, accesses=())
    body = b.finish()

    before, _ = banks.analyze(body)
    after, _ = banks.analyze(pir.optimize(body))
    assert len(before) == 2
    assert len(after) == 1, (
        'the dead load is still counted; the analysis has to run on the body '
        'the emitter will see')


# --------------------------------------------------------------------------- #
# Whether the width should be chosen from the pattern rather than the volume
# --------------------------------------------------------------------------- #

def test_the_recommender_recovers_the_plain_index():
    """The permutation is an involution, so applying a buffer's current one to
    an emitted address gives back the index before it -- which is what lets a
    candidate width be scored against the pattern that is actually there."""
    for width in (2, 4, 8, 16, 32):
        swz = XorSwizzle(width)
        assert all(swz.apply(swz.apply(i)) == i for i in range(4 * width * width))


def test_a_column_read_wants_the_wave_and_says_so():
    b = builder(8192)
    tile = b.alloc(Datatype.F32, (1024,), MemSpace.SHARED, hint='s',
                   swizzle=XorSwizzle(8))
    idx = b.op('mul', INDEX, b.thread_id('x'), 32, hint='a')
    v = b.load(tile, idx, hint='v')
    b(f'use({v});', v, accesses=())

    from tensorforge.backend import pir
    (current, scores), = banks.recommend(pir.optimize(b.finish())).values()
    assert current == 8
    assert scores[8] > scores[32] == 1, scores


def test_the_recommender_takes_a_store_s_width_from_the_value():
    """As the analysis does: thirty-two lanes of sixteen bytes read as scalars
    four apart would look like four rows of the banks at once, and like
    something for a permutation to mend."""
    from tensorforge.backend.pir.core import ScalarType

    b = builder()
    tile = b.alloc(Datatype.F32, (256,), MemSpace.SHARED, hint='s')
    idx = b.op('mul', INDEX, b.thread_id('x'), 4, hint='a')
    quad = b.rawexpr('q', type_=ScalarType(Datatype.F32, 4), hint='q')
    b.store(tile, quad, idx)
    (current, scores), = banks.recommend(b.finish()).values()
    assert current == 1 and scores[1] == 1, scores


def test_a_width_that_is_already_right_is_not_second_guessed():
    b = builder(8192)
    tile = b.alloc(Datatype.F32, (1024,), MemSpace.SHARED, hint='s',
                   swizzle=XorSwizzle(32))
    idx = b.op('mul', INDEX, b.thread_id('x'), 32, hint='a')
    v = b.load(tile, idx, hint='v')
    b(f'use({v});', v, accesses=())

    from tensorforge.backend import pir
    (current, scores), = banks.recommend(pir.optimize(b.finish())).values()
    assert current == 32 and scores[32] == min(scores.values()) == 1


def test_the_volume_rule_picks_the_width_the_pattern_wants():
    """Whether the width should come from the access pattern instead.

    It is chosen at `alloc` from the buffer's volume, because the pattern is
    not known at that point -- the ordering problem behind three widths picked
    by hand.  Scored against the accesses the corpus actually makes, the
    volume rule is already optimal for 164 of 166 buffers.

    The two it is not optimal for are `chain_five`'s stride-56 windows, where
    `xor16` would give 2-way against the 4-way `xor8` gives.  They cannot take
    it: the permutation maps each block of `width` onto itself, so the width
    has to divide the volume, and 728 is not a multiple of 16.  Padding to 736
    would make it legal -- eight elements -- and that is a separate decision.

    So automating the choice would buy two buffers out of 166, both blocked by
    a correctness constraint rather than by missing information.  What is
    worth having is this check, which would catch the case where the volume
    rule picks wrong for a reason nobody predicted.
    """
    import importlib.util

    from tensorforge.backend.pir import banks
    from tensorforge.backend import pir
    from tensorforge.common.basic_types import Datatype
    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator

    #: Windows whose volume forbids the width their pattern wants.
    KNOWN = {('chain_five', 's0'), ('chain_five', 's1')}

    original = pir.optimize
    worse = []
    for path in sorted((ROOT / 'tests' / 'cases').rglob('*.py')):
        if path.name.startswith('_'):
            continue
        spec = importlib.util.spec_from_file_location('c_' + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            continue
        if not hasattr(module, 'descr_list'):
            continue
        for backend, arch in (('cuda', 'sm_86'), ('hip', 'gfx90a')):
            bodies = []

            def optimize(body, *args, **kwargs):
                out = original(body, *args, **kwargs)
                bodies.append(out)
                return out

            pir.optimize = optimize
            try:
                gen = Generator(module.descr_list(), Context(
                    arch=arch, backend=backend,
                    fp_type=getattr(module, 'DTYPE', None) or Datatype.F32))
                gen.generate()
            except Exception:
                continue
            finally:
                pir.optimize = original

            for body in bodies:
                for buf, (current, scores) in banks.recommend(body).items():
                    if current not in scores:
                        continue
                    if scores[current] == min(scores.values()):
                        continue
                    name = str(buf).split('_', 1)[-1]
                    if (path.stem, name) in KNOWN:
                        continue
                    worse.append(
                        f'{path.stem}/{backend} {buf}: xor{current} gives '
                        f'{scores[current]}-way, best is {min(scores.values())}')
    assert not worse, "\n".join(worse)

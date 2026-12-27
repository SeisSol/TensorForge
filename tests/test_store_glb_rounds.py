# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A store into global memory zeroes the rounds of the lanes its data starts
or ends inside ahead of the data, under DPC++'s SPMD lowering and for the IGCs
that give one register to both arms of a lane branch
(`StoreRegToGlb._rounds_first`, `Options.zero_rounds_first`).

The promise of an assignment (`_fill_lead_remainder`) has zeros for the rows
around the data: SeisSol's viscoelastic volumeExt writes `Qext` over rows 1..34
of 0..47.  Zeroed after the data, the round the data starts in is split
between two guards, each the other's negation -- `lead < 1` for the zero of
row 0, `lead >= 1` for the data -- the shape IGC 2.40.13 and 2.41.5 give one
register to across the two arms (`StoreRegToShr._clear_rest`, the shared
stores' twin).  Where the `ocloc` on PATH has one of them, the round is
zeroed on every lane first and the data written over it by the same lane, so
no such pair is left.  Elsewhere the store is as it was: the pair computed
right under all three IGCs (SNG2 569626), and the zeros first cost 2.5 % of
the order-5 volumeExt under 2.42.6.

What a wrong answer would come from: a pair left in place where the IGC is
one of the two; the zeros first where it is not (2.42 and later, IGC 1.x, no
`ocloc` to ask), or under a set of revisions other than the window loads'
(`load.UNGUARD_REVISIONS`); an explicit setting overruled; the zeros written
after the data (they would win); a round zeroed on lowerings other than
DPC++'s SPMD one (AdaptiveCpp, the explicit vector, CUDA, HIP), whose text has
to stay as it is; the zeros where a store's lanes are not its data's (a lead
width above one, split axes); zeros over an accumulation, which promises
none; and a round zeroed where the data fills its rounds or the promise has
nothing beside it, which splits nothing.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings

import pytest

from tensorforge import toolchain
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options

GUARD = re.compile(r'bool (v\d+_\w+) = ([^;\n]*);')
STORE = re.compile(r'if \(([^{}\n]*)\) \{\s*\n\s*(glb_\w+)\[[^\]]*\] = ')
LANE = re.compile(r'(v\d+_lead) (>=|<) (\d+)')

#: The `ocloc` on PATH, as the two probes answer: (resolves the DPAS builtin,
#: NEO revision).
IGC_242 = (True, '40196.8')
IGC_241 = (True, '39758')
IGC_240 = (True, '39395.13')
IGC_LATER = (True, '41000.2')
IGC_1X = (False, '27642')
NO_OCLOC = (None, None)


@pytest.fixture
def igc(monkeypatch):
    """Put an IGC on PATH, as its probes answer."""
    def put(probe):
        resolves, revision = probe
        monkeypatch.setattr(toolchain, 'intel_dpas_tf32', lambda *a, **k: resolves)
        monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a, **k: revision)
    return put


@pytest.fixture(autouse=True)
def _igc_241(igc):
    """IGC 2.41.5 on PATH unless a test says otherwise: the step's own IGC, and
    the generator's text does not depend on the machine's."""
    igc(IGC_241)


def _conditions(cond, guards):
    """The lane comparisons a guard implies: its own and its named parts', a few levels down."""
    out, names = set(), {cond.strip('() ')}
    for _ in range(4):
        for n in list(names):
            expr = guards.get(n, n)
            out |= {(c.group(2), int(c.group(3))) for c in LANE.finditer(expr)}
            names |= set(re.findall(r'\bv\d+_\w+\b', guards.get(n, '')))
    return out


def pairs(text):
    """The complementary pairs of lane-guarded stores into one global array:
    (array, bound) with a store under `lead >= bound` and one under
    `lead < bound`, anywhere in the kernel."""
    guards = {m.group(1): m.group(2) for m in GUARD.finditer(text)}
    seen = {}
    for m in STORE.finditer(text):
        for op, bound in _conditions(m.group(1), guards):
            seen.setdefault((m.group(2), bound), set()).add(op)
    return sorted(k for k, ops in seen.items() if ops == {'>=', '<'})


def _generate(descrs, backend, arch, options):
    from tensorforge.generators.generator import Generator
    gen = Generator(descrs, Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                                    options=Options(
                                        # The lane in every index.
                                        pvc_table=False, lane_bases=False,
                                        **options)))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def _store(system, cfg, kernel, backend='oneapi', arch='pvc', **options):
    import seissol_suite as store
    from tensorforge.frontend.yateto import DescriptionReader
    descrs = DescriptionReader(None, {}).read(store.description(system, cfg, kernel))[0]
    return _generate(descrs, backend, arch, options).get_kernel()


def _vex(order=5, **kw):
    return _store('viscoelastic-linearckanelastic', f'viscoelastic-linearckanelastic-o{order}-s', 'gpu_volumeExt',
                  **kw)


def _old(monkeypatch):
    """The store as it was: the promise zeroed after the data alone."""
    from tensorforge.backend.instructions.memory.store import StoreRegToGlb
    monkeypatch.setattr(StoreRegToGlb, '_rounds_first', lambda self, src_bbox, dest_bbox, pad: [])


#: Where the zeros come first: FMA under the two IGCs (`auto`), and DPAS --
#: gated off below 2.42 -- with the step asked for under 2.42.6, the text SNG2
#: 569626 built for the experiment.
FIRST = [pytest.param(IGC_241, {}, id='fma-2.41.5'), pytest.param(IGC_240, {}, id='fma-2.40.13'),
         pytest.param(IGC_242, {'sycl_dpas': True, 'zero_rounds_first': True}, id='dpas-asked')]


@pytest.mark.parametrize('order', [4, 5, 6])
@pytest.mark.parametrize('probe, options', FIRST)
def test_no_round_of_a_global_store_is_split(order, probe, options, igc, monkeypatch):
    igc(probe)
    assert pairs(_vex(order, **options)) == []
    _old(monkeypatch)
    assert pairs(_vex(order, **options)), 'the kernel has a round to split, or the check sees nothing'


#: Where the store stays as it was: 2.42 and later, IGC 1.x, no `ocloc`; DPAS
#: where the build takes it.
AS_IT_WAS = [pytest.param(IGC_242, {}, id='fma-2.42.6'), pytest.param(IGC_242, {'sycl_dpas': True}, id='dpas-2.42.6'),
             pytest.param(IGC_LATER, {}, id='fma-41000'), pytest.param(IGC_LATER, {'sycl_dpas': True}, id='dpas-41000'),
             pytest.param(IGC_1X, {}, id='fma-1.x'), pytest.param(NO_OCLOC, {}, id='fma-no-ocloc'),
             pytest.param(NO_OCLOC, {'sycl_dpas': True}, id='dpas-no-ocloc'),
             pytest.param(IGC_241, {'zero_rounds_first': False}, id='fma-2.41.5-asked-off')]


@pytest.mark.parametrize('probe, options', AS_IT_WAS)
def test_where_the_igc_computes_the_pair_right_the_store_is_as_it_was(probe, options, igc, monkeypatch):
    """The order-5 volumeExt, byte for byte the text of the store before the
    step, with its pair."""
    igc(probe)
    text = _vex(5, **options)
    assert pairs(text)
    _old(monkeypatch)
    assert _vex(5, **options) == text


@pytest.mark.parametrize('revision, expected', [
    ('39758', True), ('39758.10', True), ('39395.13', True), ('39395', True),
    ('40196.8', False), ('41000.2', False), ('27642', False), (None, False)])
def test_auto_follows_the_runtime_of_the_ocloc_on_path(monkeypatch, revision, expected):
    from tensorforge.backend.instructions.memory.store import _zero_rounds_first
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a, **k: revision)
    assert _zero_rounds_first(_resolved()) is expected
    assert _zero_rounds_first(_resolved(zero_rounds_first=True)) is True
    assert _zero_rounds_first(_resolved(zero_rounds_first=False)) is False


def _resolved(**options):
    return Context(arch='pvc', backend='oneapi', fp_type=Datatype.F32,
                   options=Options(**options)).get_user_options()


def test_the_revisions_are_the_window_loads(monkeypatch):
    """One set of IGCs for both precautions (`load.UNGUARD_REVISIONS`)."""
    from tensorforge.backend.instructions.memory import load
    from tensorforge.backend.instructions.memory.store import _zero_rounds_first
    monkeypatch.setattr(load, 'UNGUARD_REVISIONS', ('40196',))
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a, **k: '40196.8')
    assert _zero_rounds_first(_resolved()) is True
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a, **k: '39758')
    assert _zero_rounds_first(_resolved()) is False


_GLB_STORE = re.compile(r'(glb_\w+)\[\((v\d+_lead)\b[^\]]*\] = ([^;\n]*);')
_ADDRESS = re.compile(r'int32_t (v\d+_a) = (v\d+_lead\b[^;\n]*);')


def _glb_stores(text):
    """The stores into global arrays, in the kernel's order: the array, the
    round's lead and what is stored.  Where a pin stands between a value's load
    and its store (`pir.values.pin_crosslane_sources`), the address has a name,
    which is looked up."""
    held = dict(_ADDRESS.findall(text))
    return list(_GLB_STORE.finditer(re.sub(
        r'\[(v\d+_a)\]', lambda m: f'[({held.get(m.group(1), m.group(1))})]',
        text)))


def zeros_after_data(text):
    """The rounds of a global array where a store of zero comes after a store of
    data, in the kernel's order: (array, the round's lead).  A zero written
    there last is what stays."""
    out, data = set(), set()
    for m in _glb_stores(text):
        where = (m.group(1), m.group(2))
        if m.group(3).strip() == '0.0f':
            if where in data:
                out.add(where)
        else:
            data.add(where)
    return sorted(out)


@pytest.mark.parametrize('order', [4, 5, 6])
def test_the_zeros_come_ahead_of_the_data(order, monkeypatch):
    """Row 0 of `Qext` ends zero without a zero written after the data of its
    round: the old FMA text wrote it last, under `lead < 1`.  (Its DPAS text
    wrote it between two stores, a pair across them: `pairs` sees that.)"""
    assert zeros_after_data(_vex(order)) == []
    _old(monkeypatch)
    assert zeros_after_data(_vex(order))


def _slice_from_row_1(backend='oneapi', arch='pvc', **options):
    """`C = A[1:20] @ B`, `C` promised over rows 0..19: the store is the last to
    write `C`, its data starts on lane 1 of the first round, and row 0 is
    the promise's zero."""
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr

    def tensor(shape, bbox, alias):
        return Tensor(list(shape), Addressing.STRIDED, BoundingBox([0, 0], list(bbox)), alias=alias,
                      datatype=Datatype.F32)

    a, b, c = tensor((32, 9), (20, 9), 'A'), tensor((9, 9), (9, 9), 'B'), tensor((32, 9), (20, 9), 'C')
    descrs = [GemmDescr(False, False, a=SubTensor(a, bbox=BoundingBox([1, 0], [20, 9])), b=SubTensor(b),
                        c=SubTensor(c), alpha=1.0, beta=0.0)]
    return _generate(descrs, backend, arch, options).get_kernel()


def test_a_last_write_zeroes_its_round_before_its_data(monkeypatch):
    """Where the store is the last to write the rows, the zeros of row 0's
    round must come ahead of the data: after it, they would be what stays."""
    text = _slice_from_row_1()
    block = text[text.index('store{r>g}'):]
    stores = _glb_stores(block)
    zeros = [m.start() for m in stores if m.group(3).strip() == '0.0f']
    data = [m.start() for m in stores if m.group(3).strip() != '0.0f']
    assert zeros and data and max(zeros) < min(data)
    assert pairs(text) == []
    _old(monkeypatch)
    old = _slice_from_row_1()
    assert pairs(old) == [('glb_m0', 1)]


@pytest.mark.parametrize('backend, arch', [('acpp', 'pvc'), ('esimd', 'pvc'), ('cuda', 'sm_86'), ('hip', 'gfx90a')])
def test_other_lowerings_keep_their_text(backend, arch, monkeypatch):
    """Even asked for, the zeros first are DPC++'s SPMD lowering's alone."""
    text = _vex(backend=backend, arch=arch, zero_rounds_first=True)
    _old(monkeypatch)
    assert _vex(backend=backend, arch=arch, zero_rounds_first=True) == text


@pytest.mark.parametrize('order', [4, 5, 6])
@pytest.mark.parametrize('kernel', ['gpu_volume', 'gpu_derivative'])
def test_a_store_with_nothing_to_zero_first_is_left_as_it_was(order, kernel, monkeypatch):
    """The elastic volume accumulates (`Q +=`): no promise, no zeros to
    write first -- its data's own guards at order 5 (`lead >= 1` in the first
    round, `lead < 1` in the last) are another shape, with nothing this store
    may write around them.  The elastic derivative's promised rows go with its
    data, a full tail (`_pad_writable`).  Both texts are what they were."""
    args = ('elastic-linearck', f'elastic-linearck-o{order}-s', kernel)
    text = _store(*args)
    _old(monkeypatch)
    assert _store(*args) == text


def _probe(backend='oneapi', explicit=False, threads=16, width=1, zero_fill=True, asked=True):
    from tensorforge.backend.instructions.memory.store import StoreRegToGlb

    class Probe:
        _rounds_first = StoreRegToGlb._rounds_first

    p = Probe()
    options = _resolved(zero_rounds_first=asked)
    p._context = type('C', (), {'target': type('T', (), {'backend': backend, 'explicit_simd': explicit})(),
                                'get_user_options': staticmethod(lambda: options)})()
    p._num_threads, p._lead_width, p._zero_fill = threads, width, zero_fill
    p._src = object()
    return p


class _Box:
    def __init__(self, lo, hi):
        self._lo, self._hi = list(lo), list(hi)

    def lower(self):
        return self._lo

    def upper(self):
        return self._hi

    def rank(self):
        return len(self._lo)


@pytest.mark.parametrize('src, dest, pad, first', [
    ((1, 33), (0, 48), True, [(0, 16)]),       # the volumeExt's first store: row 0 with the data's first round
    ((1, 35), (0, 48), False, [(0, 16), (32, 48)]),
    ((1, 3), (0, 16), False, [(0, 16)]),       # one round: zeroed once
    ((0, 35), (0, 48), False, [(32, 48)]),     # starts on a round: the end alone
    ((16, 35), (0, 48), False, [(32, 48)]),    # the gap before ends on a round: nothing pairs there
    ((0, 32), (0, 48), False, []),             # fills its rounds
    ((1, 35), (1, 35), False, []),             # the promise has nothing beside the data
    ((1, 35), (0, 48), True, [(0, 16)]),       # a full tail writes its own zeros
])
def test_the_rounds_zeroed_first(src, dest, pad, first):
    p = _probe()
    assert p._rounds_first(_Box([src[0], 0], [src[1], 9]), _Box([dest[0], 0], [dest[1], 9]), pad) == first


@pytest.mark.parametrize('kw', [dict(backend='acpp'), dict(backend='cuda'), dict(explicit=True), dict(width=2),
                                dict(threads=0), dict(zero_fill=False), dict(asked=False)])
def test_the_rounds_only_on_spmd_with_one_lane_a_row_and_zeros_promised(kw):
    p = _probe(**kw)
    assert p._rounds_first(_Box([1, 0], [35, 9]), _Box([0, 0], [48, 9]), False) == []

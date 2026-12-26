# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A clearing store into shared memory zeroes whole rounds of the lanes under
DPC++'s SPMD lowering (`StoreRegToShr._whole_rounds`).

`StoreRegToShr._clear_rest` zeroes the cells of a buffer the store does not
write.  Where the store's rows end inside a round of the lanes, the
complement alone splits that round between two guards, each the other's
negation: `lead >= 1` for the zeros, `lead < 1` for the row.  IGC 2.40.13 and
2.41.5 merge the two stores into one branch and give a register the other
arm writes to the sub-group broadcasts the row's arithmetic reads; the
elastic order-5 `fsgKernel` under `sycl_dpas` computed 242 of 1024 elements
wrong on the Max 1550 (SNG2 569217).  Under `oneapi` the round is zeroed on
every lane first and the row written over it by the same lane, so no such
pair is left.

What a wrong answer would come from: a pair left in place; a round zeroed on
lowerings other than DPC++'s SPMD one (AdaptiveCpp, the explicit vector, CUDA,
HIP), whose text has to stay as it is; the zeros written where the store's
lanes are not the clear's (a lead width above one, split axes, an offset that
is not whole rounds); and a round zeroed where the buffer has no rows past the
store's on the lane axis, which splits nothing and writes the store's cells
twice (`slicing/temp_partial_write`).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import sys
import warnings
from pathlib import Path

import pytest

from tensorforge import toolchain
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / 'tools' / 'bench'
CAPTURE = BENCH / 'data' / 'elastic-5-s-s1.json'
PARTIAL = ROOT / 'tests' / 'cases' / 'slicing' / 'temp_partial_write.py'
GUARD = re.compile(r'bool (v\d+_\w+) = (v\d+_lead) (>=|<) (\d+);')
STORE = re.compile(r'if \((v\d+_\w+)\) \{\s*\n\s*(\w+)\[[^\]]*\] = ')


@pytest.fixture(autouse=True)
def _igc(monkeypatch):
    """IGC 2.42.6 on PATH: the generator's text does not depend on the machine's."""
    monkeypatch.setattr(toolchain, 'intel_dpas_tf32', lambda *a, **k: True)
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a, **k: '40196.8')


def pairs(text):
    """The complementary guarded store pairs of a text: a store into a buffer
    under `lead >= c` and one into the same buffer under `lead < c`."""
    guards = {m.group(1): (m.group(2), m.group(3), int(m.group(4))) for m in GUARD.finditer(text)}
    stores = {}
    for m in STORE.finditer(text):
        g = guards.get(m.group(1))
        if g:
            stores.setdefault((m.group(2), g[0], g[2]), set()).add(g[1])
    return sorted(k for k, ops in stores.items() if ops == {'>=', '<'})


def _fsg(backend='oneapi', arch='pvc', **options):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    from capture import read_capture
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator
    descrs = DescriptionReader(None, {}).read(read_capture(CAPTURE)['descriptions']['gpu_fsgKernel[0]'])[0]
    gen = Generator(descrs, Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                                    options=Options(pvc_table=False, **options)))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen.get_kernel()


def _case(path, **options):
    """The oneapi/pvc kernel of a case of tests/cases."""
    from tensorforge.generators.generator import Generator
    spec = importlib.util.spec_from_file_location(f'case_{path.stem}', path)
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    gen = Generator(case.descr_list(), Context(arch='pvc', backend='oneapi', fp_type=case.DTYPE,
                                               options=Options(pvc_table=False, **options)))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen.get_kernel()


def _complement_only(monkeypatch):
    """The store as it was: the complement alone, on every lowering."""
    from tensorforge.backend.instructions.memory.store import StoreRegToShr
    monkeypatch.setattr(StoreRegToShr, '_whole_rounds', lambda self, src_bbox: False)


@pytest.mark.parametrize('options', [{}, {'sycl_dpas': True}, {'sycl_dpas': True, 'unguard_window_loads': True}],
                         ids=['fma', 'dpas', 'dpas-unguarded'])
def test_no_round_is_split_between_complementary_guards(options, monkeypatch):
    text = _fsg(**options)
    assert pairs(text) == []
    _complement_only(monkeypatch)
    assert pairs(_fsg(**options)), 'the kernel has a round to split, or the check sees nothing'


def test_the_round_is_zeroed_on_every_lane_before_the_row(monkeypatch):
    """In a shared buffer a store clears, the zeros of the round the rows end
    in come ahead of the rows' store under its own guard."""
    text = _fsg(sycl_dpas=True)
    guards = {m.group(1): (m.group(3), int(m.group(4))) for m in GUARD.finditer(text)}
    cleared = set(re.findall(r'(s\d+)\[[^\]]*\] = 0\.0f;', text))
    rows = [(m.start(), m.group(2)) for m in STORE.finditer(text)
            if guards.get(m.group(1), ('', 0))[0] == '<' and m.group(2) in cleared]
    assert rows
    for at, buffer in rows:
        before = text[:at]
        zero = before.rfind(f'{buffer}[')
        assert zero >= 0 and before[zero:].split('\n')[0].endswith('= 0.0f;'), buffer


@pytest.mark.parametrize('options', [{}, {'sycl_dpas': True}], ids=['fma', 'dpas'])
def test_no_round_where_the_lane_axis_has_no_rest(options, monkeypatch):
    """`temp_partial_write` writes twelve rows on sixteen lanes and six of
    twelve columns: the buffer has no row past the store's, the rest lies past
    column 6 under the store's own guard, and nothing pairs.  The text is the
    complement's alone -- not every row zeroed first and written again."""
    text = _case(PARTIAL, **options)
    assert 'store{r>s, clear}' in text
    _complement_only(monkeypatch)
    assert _case(PARTIAL, **options) == text


@pytest.mark.parametrize('backend, arch', [('acpp', 'pvc'), ('esimd', 'pvc'), ('cuda', 'sm_86'), ('hip', 'gfx90a')])
def test_other_lowerings_keep_their_text(backend, arch, monkeypatch):
    text = _fsg(backend=backend, arch=arch)
    _complement_only(monkeypatch)
    assert _fsg(backend=backend, arch=arch) == text


def test_the_rounds_only_where_both_nests_give_a_row_the_same_lane():
    from tensorforge.backend.instructions.memory.store import StoreRegToShr

    class Probe:
        _whole_rounds = StoreRegToShr._whole_rounds

    class Box:
        def rank(self):
            return 2

    def probe(backend='oneapi', explicit=False, threads=16, width=1, offset=0):
        p = Probe()
        p._context = type('C', (), {'target': type('T', (), {'backend': backend, 'explicit_simd': explicit})()})()
        p._num_threads, p._lead_width, p._dest_offset = threads, width, [offset, 0]
        p._src = object()
        return p._whole_rounds(Box())

    assert probe()
    assert not probe(backend='acpp')
    assert not probe(explicit=True)
    assert not probe(width=2)
    assert not probe(offset=3)
    assert probe(offset=32)
    assert not probe(threads=0)


@pytest.mark.parametrize('rows, threads, shrunk', [
    ((0, 1), 16, (0, 0)),       # the order-5 fsgKernel's row: the round goes to the clear whole
    ((0, 10), 16, (0, 0)),
    ((3, 10), 16, (0, 0)),      # inside one round: empty, at the round's start
    ((20, 25), 16, (16, 16)),
    ((5, 40), 16, (16, 32)),    # starts and ends inside rounds: those two go to the clear
    ((0, 32), 16, (0, 32)),     # whole rounds stay the store's own
    ((16, 35), 16, (16, 32)),
    ((0, 35), 32, (0, 32)),
])
def test_the_rows_shrink_to_the_rounds_they_fill(rows, threads, shrunk):
    """The cells the clear leaves to the store (`_rounds_filled`): whole
    rounds only, so every round the store shares with the zeros is zeroed on
    every lane first."""
    from tensorforge.backend.instructions.memory.store import _rounds_filled
    assert _rounds_filled(*rows, threads) == shrunk
    lo, hi = _rounds_filled(*rows, threads)
    assert lo % threads == 0 and hi % threads == 0 or lo == hi
    assert rows[0] <= lo <= hi <= rows[1] or lo == hi

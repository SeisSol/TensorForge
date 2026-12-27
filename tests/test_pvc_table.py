# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The PVC table (`Options.pvc_table`, `generators.pvc_table`).

A row says how TensorForge builds a kind of SeisSol kernel on the Max 1550
where the caller left the choice to it.  What a wrong answer would come from:

* a key blind to how an operand is stored, so that a row measured on one
  layout or storage reaches the same operations stored otherwise -- a star
  measured dense on a sparse one, NVIDIA's 64-byte padding on SeisSol's
  32-byte PVC build -- or one that sees the values, or keeps the family
  index, so that fifteen of sixteen neighbor fluxes miss their row; or one so
  loose that two kinds of kernel share a row;
* a row whose key names no kernel it was measured on;
* a rule (`choose`) that takes the fastest configuration by floors where it
  loses by medians, or a build that does not win both ways;
* a row that reaches a kernel it should not: one without a row, a caller who
  asked for an option the row sets or for `autotune`, the table switched off,
  another target;
* DPAS taken where the IGC computes it wrong (2.40, 2.41) or cannot build it
  (1.x), or where nobody can say which IGC builds it; the FMA path's columns
  dropped where a DPAS row falls back, or applied to DPAS; a DPAS row's window
  column lost where DPAS is taken;
* two measured builds combined that nobody timed together: the cut with the
  other FMA columns; the variant switch (`CUT_FALLBACKS`) reaching a row it
  does not name, or not reaching the one it does;
* a column taken for the driver's compiler that costs the reference IGC, or
  the one kernel that compiler computes wrong read in blocks left without it;
* a kernel read otherwise than in blocks that gains nothing by it for the two
  compilers together, or whose caller said how its operands are read;
* one path's register images built on the other, half of what a form of them
  asks for, or a caller's own form of them overruled;
* a form below the accuracy class asked for; DPAS's split under
  `ffma-strict`;
* an explicit `sycl_dpas` built under IGC 2.41;
* the caller's headers where the row built with others;
* a table that says what it cannot mean.

The toolchain probes are set by each test (`igc`): what the generator writes
does not depend on the machine's `ocloc`.  The rows' own check -- every key
against the kernel it names -- is the slow part.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import lzma
import math
import re
import warnings
from collections import defaultdict
from pathlib import Path

import pytest

from tensorforge import toolchain
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.exceptions import GenerationError
from tensorforge.generators import pvc_table
from tensorforge.generators.pvc_table import PvcRow

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / 'tools' / 'bench' / 'data'
#: The seissol63 captures, each backend's build (`tools/seissol_export63.sh`).
SEISSOL63 = BENCH / 'seissol63'
LAYOUTS = ROOT / 'tests' / 'fixtures' / 'seissol' / 'layouts'

#: Kernels with a row, in each of its forms (`pvc_table.ROWS`): seissol63's PVC build, its oneapi captures.
S63 = 'bench:seissol63/oneapi/'
DPAS_ROW = (S63 + 'elastic-5-s-s1', 'gpu_derivative')               # dpas, anchor
LANES_ROW = (S63 + 'elastic-5-s-s1', 'gpu_volume')                  # lanes
FMA_ROW = (S63 + 'elastic-4-d-s1', 'gpu_localFluxAll')              # fma F64, anchor
RUNS_ROW = (S63 + 'elastic-7-s-s1', 'gpu_neighboringFlux[0]')       # dpas, anchor and runs off
WINDOW_ROW = (S63 + 'elastic-7-s-s1', 'gpu_localFluxAll')           # dpas, window loads unguarded
ANCHOR_ROW = (S63 + 'viscoelastic-4-s-s1', 'gpu_derivative')        # fma, anchor (over DPAS)
DPAS_WINDOW_ROW = (S63 + 'viscoelastic-7-s-s1', 'gpu_volumeExt')    # dpas, its window; window unguarded
HELD_ROW = (S63 + 'elastic-6-d-s1', 'gpu_derivative')               # fma F64, packed operands held
HELD_ANCHOR_ROW = (S63 + 'elastic-5-d-s1', 'gpu_volume')            # fma F64, anchor and held
HELD_DPAS_ROW = (S63 + 'elastic-6-s-s1', 'gpu_derivative')          # dpas, its window; anchor and held
#: And one without: the fixture store's, laid out for NVIDIA.
NO_ROW = ('elastic-linearck-o4-s', 'gpu_derivativeTaylorExpansion')

IGC_242 = (True, '40196.8')
IGC_241 = (True, '39758')
IGC_240 = (True, '39395.13')
IGC_1X = (False, '27642')
NO_OCLOC = (None, None)


@pytest.fixture(autouse=True)
def _quiet_environment(monkeypatch):
    """The options a row sets and the switches it reads, from no variable."""
    for var in ('TF_OPTIONS', 'TF_SYCL_DPAS', 'TF_MULTI_ELEMENT', 'TF_SYCL_LANE_ANCHOR',
                'TF_SPMD_BLOCK_RUNS', 'TF_UNGUARD_WINDOW_LOADS', 'TF_FISSION', 'TF_FISSION_CUT',
                'TF_PACK_READS', 'TF_AUTOTUNE', 'TF_PVC_TABLE', 'TF_ACCURACY',
                'TF_REGISTER_VALUES', 'TF_REGISTER_UNGUARD', 'TF_REGISTER_SPILL'):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def igc(monkeypatch):
    """`igc((resolves, revision))`: what the two probes answer
    (`toolchain.intel_dpas_tf32`, `toolchain.intel_neo_revision`).  No `ocloc`
    until a test says otherwise."""
    def answer(probe):
        resolves, revision = probe
        monkeypatch.setattr(toolchain, 'intel_dpas_tf32', lambda *a, **k: resolves)
        monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a, **k: revision)
    answer(NO_OCLOC)
    return answer


def _store_descrs(cfg, kernel):
    import seissol_suite as store
    from tensorforge.frontend.yateto import DescriptionReader
    fixture = cfg.rsplit('-o', 1)[0]
    return DescriptionReader(None, {}).read(store.description(fixture, cfg, kernel))[0]


def _capture_descrs(blob, kernel):
    from tensorforge.frontend.yateto import DescriptionReader
    return DescriptionReader(None, {}).read(json.loads(json.dumps(blob['descriptions'][kernel])))[0]


def _descrs(source, kernel):
    """A kernel's descriptions: from the fixture store's configuration, or from
    a capture of `tools/bench/data` (`bench:`, the seissol63 set's as
    `bench:seissol63/<backend>/<tag>`)."""
    if source.startswith('bench:'):
        path = BENCH / f'{source[len("bench:"):]}.json.xz'
        return _capture_descrs(json.loads(lzma.decompress(path.read_bytes())), kernel)
    return _store_descrs(source, kernel)


def _seissol63(backend, tag, kernel):
    """A kernel's descriptions as seissol63's `backend` build generates it."""
    blob = json.loads(lzma.decompress((SEISSOL63 / backend / f'{tag}.json.xz').read_bytes()))
    return _capture_descrs(blob, kernel)


def _parts(descrs):
    """What the key is made of: the operations and the operands' layouts, of
    the list as `key_for` legalizes it."""
    from tensorforge.generators.legalize import legalize
    legal = legalize(list(descrs))
    return pvc_table.operations(legal), pvc_table.layouts(legal)


def _dtype(source):
    return Datatype.F64 if source.endswith(('-d', '-d-s1')) else Datatype.F32


def _ctx(dtype=Datatype.F32, backend='oneapi', arch='pvc', **options):
    return Context(arch=arch, backend=backend, fp_type=dtype, options=Options(**options))


def _generate(descrs, ctx):
    from tensorforge.generators.generator import Generator
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def _kernel(which, **options):
    source, kernel = which
    gen = _generate(_descrs(source, kernel), _ctx(_dtype(source), **options))
    return gen, gen.get_kernel()


def _sets(context):
    """What was asked of `context`, but for the way its accesses are addressed,
    which every row says under IGC 2.42 (`pvc_table._addresses`)."""
    return {option: value for option, value in context.get_asked_options().asked().items() if option != 'lane_bases'}


def _comment(text, head):
    """The lines of the kernel's comment block (`_write_kernel_meta_data`,
    inside the kernel's body) that start with `head`."""
    return [line.strip() for line in text.splitlines() if line.strip().startswith(f'// {head}: ')]


# --------------------------------------------------------------------------- #
# The key
# --------------------------------------------------------------------------- #

def test_the_key_sees_the_layout():
    """pvcport J10's captures of one SeisSol build, laid out for NVIDIA (64-B
    rows) and for PVC (32 B): the same operations, every kernel two keys."""
    blobs = [json.loads(lzma.decompress((LAYOUTS / f'elastic-linearck-o5-s-{kind}.json.xz').read_bytes()))
             for kind in ('bench', 'pvc')]
    assert blobs[0]['config']['device'] != blobs[1]['config']['device']
    kernels = sorted(blobs[0]['descriptions'])
    assert kernels == ['gpu_derivative', 'gpu_localFluxAll', 'gpu_neighboringFlux[0]', 'gpu_volume']
    for kernel in kernels:
        (ops_a, lay_a), (ops_b, lay_b) = (_parts(_capture_descrs(blob, kernel)) for blob in blobs)
        assert ops_a == ops_b and lay_a != lay_b, kernel
        keys = {pvc_table.key_for(_capture_descrs(blob, kernel)) for blob in blobs}
        assert len(keys) == 2, kernel


def _only_row_for(monkeypatch, descrs, dtype=Datatype.F32):
    """A table of one row, measured on `descrs` (whatever the table holds)."""
    row = _row(key=pvc_table.key_for(descrs), dtype=dtype.name)
    monkeypatch.setattr(pvc_table, '_INDEX', {(row.key, row.dtype): row})
    return row


def test_a_row_measured_on_nvidias_padding_does_not_reach_the_32_byte_kernel(monkeypatch):
    """A row measured on the bench's capture (cuda/sm_86, 64-B rows), and the
    kernel seissol63's PVC build generates of it: the same operations and
    storage, padded to 32 bytes -- the row does not reach it."""
    kernel = 'gpu_neighborFluxExt[0]'
    (ops_old, lay_old) = _parts(_descrs('bench:viscoelastic-6-s-s1', kernel))
    (ops_new, lay_new) = _parts(_seissol63('oneapi', 'viscoelastic-6-s-s1', kernel))
    assert ops_old == ops_new
    changed = [(a, b) for a, b in zip(lay_old.splitlines(), lay_new.splitlines()) if a != b]
    assert changed and all(a.split()[-1] == b.split()[-1] == 'full' for a, b in changed)
    row = _only_row_for(monkeypatch, _descrs('bench:viscoelastic-6-s-s1', kernel))
    assert pvc_table.lookup(pvc_table.key_for(_descrs('bench:viscoelastic-6-s-s1', kernel)), Datatype.F32) is row
    assert pvc_table.lookup(pvc_table.key_for(_seissol63('oneapi', 'viscoelastic-6-s-s1', kernel)),
                            Datatype.F32) is None


def test_a_row_measured_dense_does_not_reach_the_sparse_kernel(monkeypatch):
    """A row measured on the fixture store's volume (its stars stored dense),
    and the kernel seissol63's GPU build generates of it (NVIDIA's padding,
    as the store's): the same operations and layout but the stars, stored
    sparse -- the row does not reach it."""
    old_kernel = ('elastic-linearck-o4-s', 'gpu_volume')
    (ops_old, lay_old) = _parts(_descrs(*old_kernel))
    (ops_new, lay_new) = _parts(_seissol63('cuda', 'elastic-4-s-s1', 'gpu_volume'))
    assert ops_old == ops_new
    changed = [(a, b) for a, b in zip(lay_old.splitlines(), lay_new.splitlines()) if a != b]
    assert len(changed) == 3
    assert all(a.split()[1] == 'star' and a.endswith('full') and ' list 24 ' in b for a, b in changed)
    row = _only_row_for(monkeypatch, _descrs(*old_kernel))
    assert pvc_table.lookup(pvc_table.key_for(_descrs(*old_kernel)), Datatype.F32) is row
    assert pvc_table.lookup(pvc_table.key_for(_seissol63('cuda', 'elastic-4-s-s1', 'gpu_volume')),
                            Datatype.F32) is None


def _edited(edit):
    """seissol63's elastic o4 volume (cuda) with one thing about one operand
    changed."""
    import copy
    blob = json.loads(lzma.decompress((SEISSOL63 / 'cuda' / 'elastic-4-s-s1.json.xz').read_bytes()))
    d = copy.deepcopy(blob['descriptions']['gpu_volume'])
    tensors = {t['name']: t for t in d['tensors']}
    if edit == 'values':
        tensors['kDivM(0)']['values']['data'][0][1] += 1.0
    elif edit == 'padding':
        tensors['I']['storage']['shape'][0] += 8
    elif edit == 'box':
        tensors['kDivM(0)']['storage']['sizes'][1] += 2
    elif edit == 'alignment':
        tensors['I']['alignment'] = 32
    elif edit == 'pattern':
        tensors['star(0)']['storage']['entries'].pop()
    from tensorforge.frontend.yateto import DescriptionReader
    return DescriptionReader(None, {}).read(d)[0]


@pytest.mark.parametrize('edit, same', [('values', True), ('padding', False), ('box', False),
                                        ('alignment', False), ('pattern', False)])
def test_what_the_key_sees_of_an_operand(edit, same):
    """An operand's values change the numbers and not the code; its padding,
    its stored box, its alignment and its sparsity pattern change the code."""
    base = pvc_table.key_for(_edited(None))
    assert (pvc_table.key_for(_edited(edit)) == base) is same


@pytest.mark.parametrize('cfg', ['elastic-linearck-o5-s', 'viscoelastic-linearckanelastic-o6-d'])
def test_a_family_shares_its_key_and_two_kinds_do_not(cfg):
    import seissol_suite as store
    keys = defaultdict(set)
    for kernel in store.kernels(cfg.rsplit('-o', 1)[0], cfg):
        if 'Vtk' in kernel:
            continue
        keys[pvc_table.key_for(_store_descrs(cfg, kernel))].add(kernel.split('[')[0])
    for families in keys.values():
        assert len(families) == 1, families
    flux = 'gpu_neighboringFlux' if cfg.startswith('elastic') else 'gpu_neighborFluxExt'
    for family in (flux, 'gpu_projectToDR'):
        assert sum(1 for f in keys.values() if family in f) == 1, family


def test_a_premultiplied_neighbor_flux_is_another_kernel():
    """The bench's captures premultiply the neighbor flux (three operations),
    the fixture store does not (four): two keys, rightly."""
    bench = pvc_table.key_for(_descrs('bench:elastic-5-s-s1', 'gpu_neighboringFlux[0]'))
    stored = pvc_table.key_for(_descrs('elastic-linearck-o5-s', 'gpu_neighboringFlux[0]'))
    assert bench != stored


@pytest.mark.slow
def test_every_row_names_a_kernel_with_its_key():
    for row in pvc_table.ROWS:
        source, kernel = row.kernel.split(' ', 1)
        assert pvc_table.key_for(_descrs(source, kernel)) == row.key, row.kernel
        assert row.dtype == ('F64' if _dtype(source) == Datatype.F64 else 'F32'), row.kernel


# --------------------------------------------------------------------------- #
# Who gets a row
# --------------------------------------------------------------------------- #

def test_a_kernel_without_a_row_keeps_todays_text(igc):
    igc(IGC_242)
    assert pvc_table.lookup(pvc_table.key_for(_descrs(*NO_ROW)), Datatype.F32) is None
    _, on = _kernel(NO_ROW)
    _, off = _kernel(NO_ROW, pvc_table=False)
    assert on == off
    assert not _comment(on, 'pvc table')


def test_a_test_case_has_no_row(igc):
    """No case of `tests/cases` is a SeisSol kernel: none has a row."""
    import importlib.util
    igc(IGC_242)
    for path in sorted((ROOT / 'tests' / 'cases').glob('*/*.py'))[:40]:
        spec = importlib.util.spec_from_file_location(f'pvc_case_{path.stem}', path)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                spec.loader.exec_module(mod)
            except Exception:  # noqa: BLE001 -- a case that needs more than its module
                continue
        if not hasattr(mod, 'descr_list'):
            continue
        try:
            descrs = mod.descr_list()
        except Exception:  # noqa: BLE001
            continue
        for dtype in (Datatype.F32, Datatype.F64):
            assert pvc_table.lookup(pvc_table.key_for(descrs), dtype) is None, path


@pytest.mark.parametrize('option, value', [('sycl_dpas', False), ('multi_element', 'off'),
                                           ('sycl_lane_anchor', False), ('spmd_block_runs', True),
                                           ('unguard_window_loads', 'auto'), ('fission', 0),
                                           ('fission_cut', 'flops')])
def test_a_caller_who_asked_an_option_a_row_sets_gets_no_row(igc, option, value):
    igc(IGC_242)
    descrs = _descrs(*DPAS_ROW)
    ctx = _ctx(**{option: value})
    assert pvc_table.apply(descrs, ctx) == (ctx, None)


def test_autotune_gets_no_row(igc):
    igc(IGC_242)
    descrs = _descrs(*DPAS_ROW)
    ctx = _ctx(autotune='lanes')
    assert pvc_table.apply(descrs, ctx) == (ctx, None)
    asked_off = _ctx(autotune='off')
    assert pvc_table.apply(descrs, asked_off)[1] is not None


def test_the_environment_asks_too(igc, monkeypatch):
    igc(IGC_242)
    descrs = _descrs(*DPAS_ROW)
    monkeypatch.setenv('TF_SPMD_BLOCK_RUNS', '1')
    ctx = _ctx()
    assert pvc_table.apply(descrs, ctx) == (ctx, None)


@pytest.mark.parametrize('arch, backend', [('pvc', 'esimd'), ('pvc', 'acpp'), ('sm_86', 'cuda')])
def test_other_targets_have_no_table(igc, arch, backend):
    igc(IGC_242)
    ctx = _ctx(arch=arch, backend=backend)
    assert ctx.get_user_options().pvc_table is False
    assert pvc_table.apply(_descrs(*DPAS_ROW), ctx) == (ctx, None)


def test_switched_off_the_table_names_nothing(igc):
    igc(IGC_242)
    on, off = _ctx(), _ctx(pvc_table=False)
    assert on.get_user_options().pvc_table is True
    assert off.get_user_options().describe() == 'default'
    assert pvc_table.apply(_descrs(*DPAS_ROW), off) == (off, None)


# --------------------------------------------------------------------------- #
# What a row takes
# --------------------------------------------------------------------------- #

def test_a_dpas_row_takes_dpas_with_igc_242_and_not_its_fma_columns(igc):
    igc(IGC_242)
    gen, text = _kernel(DPAS_ROW)
    assert _comment(text, 'options') == ['// options: lane_bases=0,sycl_dpas=1']
    note = _comment(text, 'pvc table')
    assert len(note) == 1 and ': DPAS (' in note[0] and 'devcheck' in note[0]
    assert 'dpasTF32(' in text


@pytest.mark.parametrize('probe, why', [(IGC_241, 'NEO 39758 (IGC below 2.42)'),
                                        (IGC_240, 'NEO 39395.13 (IGC below 2.42)'),
                                        (IGC_1X, '(IGC 1.x)'),
                                        (NO_OCLOC, 'no ocloc to ask')])
def test_below_242_a_dpas_row_builds_the_fma_path_with_its_columns(igc, probe, why):
    igc(probe)
    _, text = _kernel(DPAS_ROW)
    assert _comment(text, 'options') == ['// options: sycl_lane_anchor=1']
    note = _comment(text, 'pvc table')
    assert len(note) == 1 and 'DPAS not taken' in note[0] and why in note[0]
    assert 'dpasTF32(' not in text


def test_a_fallback_takes_the_runs_column(igc):
    igc(IGC_241)
    _, text = _kernel(RUNS_ROW)
    [line] = _comment(text, 'options')
    assert sorted(line.split(': ', 1)[1].split(',')) == ['spmd_block_runs=0', 'sycl_lane_anchor=1']


def test_a_lanes_row_asks_auto(igc):
    igc(NO_OCLOC)
    descrs = _descrs(*LANES_ROW)
    derived, note = pvc_table.apply(descrs, _ctx())
    assert _sets(derived) == {'multi_element': 'auto'}
    assert 'the lanes form' in note


@pytest.mark.usefixtures('images_as_today')
def test_an_fma_row_sets_its_columns_in_double(igc):
    igc(IGC_242)
    _, text = _kernel(FMA_ROW)
    assert _comment(text, 'options') == ['// options: lane_bases=0,sycl_lane_anchor=1']
    assert 'F64: the FMA path, sycl_lane_anchor=1' in _comment(text, 'pvc table')[0]


def test_the_callers_other_options_stay(igc):
    igc(IGC_242)
    descrs = _descrs(*DPAS_ROW)
    derived, _ = pvc_table.apply(descrs, _ctx(sycl_dpas_min_depth=24))
    assert _sets(derived) == {'sycl_dpas': True, 'sycl_dpas_min_depth': 24}


def test_a_form_below_the_accuracy_asked_gives_way(igc, monkeypatch):
    """Intel's DPAS is FFMA's class (`pir.terms.ACCURACY`); were it not, a
    caller asking `ffma`, or asking nothing -- `ffma` is the default -- would
    get the FMA path, and the note says why; a caller asking `relaxed`
    would get DPAS."""
    from tensorforge.backend.pir import terms
    igc(IGC_242)
    descrs = _descrs(*DPAS_ROW)
    derived, note = pvc_table.apply(descrs, _ctx(accuracy='ffma'))
    assert _sets(derived) == {'accuracy': 'ffma', 'sycl_dpas': True}
    monkeypatch.setitem(terms.ACCURACY, ('3xtf32/b', 'intel'), 'relaxed')
    derived, note = pvc_table.apply(descrs, _ctx(accuracy='ffma'))
    assert _sets(derived) == {'accuracy': 'ffma', 'sycl_lane_anchor': True}
    assert 'dpas not taken: its arithmetic is relaxed, below accuracy=ffma' in note
    derived, note = pvc_table.apply(descrs, _ctx())
    assert _sets(derived) == {'sycl_lane_anchor': True}
    assert 'dpas not taken: its arithmetic is relaxed, below accuracy=ffma' in note
    derived, _ = pvc_table.apply(descrs, _ctx(accuracy='relaxed'))
    assert _sets(derived) == {'accuracy': 'relaxed', 'sycl_dpas': True}


def test_no_dpas_under_ffma_strict(igc):
    """DPAS splits F32 (3xTF32 in two chains), of FFMA's class: `better`
    takes it -- PVC builds nothing better yet -- and `ffma-strict`, which
    takes no split, gives the row the FMA path, the note saying why."""
    igc(IGC_242)
    descrs = _descrs(*DPAS_ROW)
    derived, _ = pvc_table.apply(descrs, _ctx(accuracy='better'))
    assert _sets(derived) == {'accuracy': 'better', 'sycl_dpas': True}
    derived, note = pvc_table.apply(descrs, _ctx(accuracy='ffma-strict'))
    assert _sets(derived) == {'accuracy': 'ffma-strict',
                                                   'sycl_lane_anchor': True}
    assert 'dpas not taken: its arithmetic splits F32, and accuracy=ffma-strict takes no split' in note


def test_the_generator_builds_with_the_rows_context_and_names_its_headers(igc):
    """The caller's context is not the one the kernel was built with: a
    translation unit takes the generator's headers (`get_target_headers`),
    as the frontend, the bench and the test harness do."""
    igc(IGC_242)
    caller = _ctx()
    gen = _generate(_descrs(*DPAS_ROW), caller)
    assert gen._context is not caller
    assert _sets(gen._context) == {'sycl_dpas': True}
    assert gen.get_target_headers() == gen._context.target.headers()


# --------------------------------------------------------------------------- #
# An explicit request
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('probe, stops', [(IGC_241, True), (IGC_240, True), (IGC_1X, True),
                                          (IGC_242, False), (NO_OCLOC, False)])
def test_an_explicit_request_stops_below_242(igc, probe, stops):
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    igc(probe)
    why = intel_spmd.igc_refusal('pvc')
    assert (why is not None) == stops
    if probe in (IGC_241, IGC_240):
        assert '2.42' in why and 'lane-divergent branch' in why and str(probe[1]) in why
    descrs = _descrs(*DPAS_ROW)
    ctx = _ctx(sycl_dpas=True)
    if stops:
        with pytest.raises(GenerationError, match='IGC 2.42'):
            _generate(descrs, ctx)
    else:
        assert 'dpasTF32(' in _generate(descrs, ctx).get_kernel()


def test_dpas_is_available_from_242_on(igc):
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    for probe, taken in ((IGC_242, True), ((True, '40196'), True), ((True, '41000.2'), True),
                         (IGC_241, False), (IGC_240, False), (IGC_1X, False), (NO_OCLOC, False),
                         ((True, None), False)):
        igc(probe)
        assert intel_spmd.dpas_available('pvc')[0] is taken, probe


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #

def _row(**kw):
    base = dict(key='0123456789abcdef', dtype='F32', form='dpas', kernel='x y', evidence='provisional: z')
    base.update(kw)
    return PvcRow(**base)


@pytest.mark.parametrize('row, says', [
    (_row(form='tile'), 'form'),
    (_row(dtype='F16'), 'dtype'),
    (_row(dtype='F64'), 'dpas in F64'),
    (_row(form='lanes', dtype='F64'), 'lanes in F64'),
    (_row(form='fma'), 'says nothing'),
    (_row(form='fma', lane_anchor=1), 'not a bool'),
    (_row(key='0123'), 'key'),
    (_row(evidence='569159 dp 0.73'), 'device check'),
    (_row(form='fma', lane_anchor=True, dpas_window=True), 'DPAS window'),
    (_row(form='fma', window=1), 'not a bool'),
    (_row(form='fma', pack_reads='block'), 'not held'),
    (_row(form='fma', pack_reads=True), 'not held'),
    (_row(form='fma', fission='by_flops'), 'fission'),
    (_row(form='fma', dtype='F64', fission='window_rereads'), 'never timed'),
    (_row(form='fma', fission='window_rereads', fission_variant=True), 'fallback'),
    (_row(fission_variant=True), 'fallback'),
    (_row(form='fma', registers='arrays'), 'not one of'),
    (_row(form='fma', registers=True), 'not one of'),
    (_row(dpas_registers='remat'), 'not one of'),
    (_row(form='fma', registers='values', dpas_registers='values'), 'DPAS\'s register images'),
    (_row(form='lanes', registers='values'), 'never timed'),
    (_row(form='fma', registers='values', fission='window_rereads'), 'never timed'),
    (_row(lane_bases=1), 'not a bool'),
    (_row(lane_bases='auto'), 'not a bool'),
])
def test_the_table_refuses_what_it_cannot_mean(row, says):
    with pytest.raises(ValueError, match=says):
        pvc_table.check([row])


def test_one_row_a_key_and_precision():
    with pytest.raises(ValueError, match='a second row'):
        pvc_table.check([_row(), _row(form='lanes')])
    pvc_table.check([_row(), _row(dtype='F64', form='fma', lane_anchor=True)])


def test_a_dpas_row_beyond_provisional_names_its_device_check():
    pvc_table.check([_row(evidence='569248 dp 0.70 (IGC 2.42.6); devcheck 0 off; xlane 0')])


def test_the_rule_takes_the_fastest_configuration_that_wins_both_ways():
    """`choose`: of the configurations timed, the fastest by floors of those
    5 % or more faster than today's text by floors and by medians.  Two
    configurations, the fastest by floors losing by medians and the second
    winning both ways: the second.  Neither winning both ways: none."""
    floors = {'d': 10.0, 'first': 8.9, 'second': 9.2}
    medians = {'d': 10.0, 'first': 9.7, 'second': 9.3}
    assert pvc_table.choose(floors, medians) == 'second'
    assert pvc_table.choose(floors, dict(medians, first=9.4)) == 'first'
    assert pvc_table.choose(floors, dict(medians, second=9.6)) is None
    assert pvc_table.choose(dict(floors, second=9.6), medians) is None
    assert pvc_table.choose({'d': 10.0}, {'d': 10.0}) is None


def test_the_order_5_elastic_neighbor_flux_is_the_rules_case():
    """SNG2 570315: DPAS with its window loads unguarded is the fastest by
    floors (0.895 of today's) but loses by medians (0.957); DPAS wins both
    ways (0.908, 0.916).  The row is DPAS, its window guarded."""
    assert pvc_table.choose({'d': 1.0, 'dpu': 0.895, 'dp': 0.908},
                            {'d': 1.0, 'dpu': 0.957, 'dp': 0.916}) == 'dp'
    row = _row_of((S63 + 'elastic-5-s-s1', 'gpu_neighboringFlux[0]'))
    assert (row.form, row.dpas_window) == ('dpas', None)
    assert ': dp x0.908 [0.916]' in row.evidence


#: The jobs that timed packed operands `held` and read in blocks, the lane anchor beside none: under IGC 2.42.6 and
#: under the driver's.
READS_JOBS = 'SNG2 581727 and 581728'

#: The jobs that timed the forms of the register images, under IGC 2.42.6 and under the driver's.
IMAGES_JOBS = 'SNG2 582240 and 582268'


def _ratios(evidence, said):
    """The times the evidence has behind `said`, over those of what stands
    against it, by floors and by medians: under IGC 2.42.6, None where DPAS
    computes the kernel there, and under the driver's compiler."""
    ratio = r'x([\d.]+) \[([\d.]+)\] under IGC '
    part = evidence.partition(said)[2].partition(';')[0]
    return [found and tuple(float(v) for v in found.groups())
            for found in (re.search(ratio + igc, part) for igc in (r'2\.42\.6\b', r'1\.0\.15468\b'))]


def test_the_rows_as_they_stand():
    """Every row was measured on a kernel of seissol63's PVC build (its oneapi
    captures, `tools/bench/data/seissol63/oneapi`) under IGC 2.42.6, the
    reference IGC, by the cap63 jobs (SNG2 570314: the kernels whose key or
    storage changed; 570315: those padded otherwise alone), every
    configuration of a kernel in one job; or it has its columns by the jobs
    that timed the ways to read a packed operand under both compilers
    (`READS_JOBS`), the lane anchor, `held` or both; or it has nothing but the
    form of its register images (`IMAGES_JOBS`).  Nothing is provisional.
    Each row's build wins by its own evidence both ways the rule asks
    (`choose`).  DPAS and the lanes form only in single precision; a
    DPAS row names its device check, and its fallback takes no cut; a cut
    only in single precision, on the elastic derivative, the cut the job
    timed; and no row takes the variant's cut."""
    rows = pvc_table.ROWS
    assert rows and all('IGC 2.42.6' in r.evidence and 'seissol63 oneapi' in r.evidence for r in rows)
    assert all(r.kernel.startswith('bench:seissol63/oneapi/') for r in rows)
    assert all(r.evidence.startswith(('SNG2 570314', 'SNG2 570315', READS_JOBS, IMAGES_JOBS)) for r in rows)
    assert not any('provisional' in r.evidence or 'IGC 2.41.5' in r.evidence for r in rows)
    for r in rows:
        own = set(r.fma_options()) - set(pvc_table.REGISTER_OPTIONS)
        if r.evidence.startswith(IMAGES_JOBS):
            assert r.form == 'fma' and r.registers and not own, r.kernel
        elif r.evidence.startswith(READS_JOBS):
            assert r.form == 'fma' and own and own <= {'sycl_lane_anchor', 'pack_reads'}, r.kernel
        else:
            x, xm = (float(v) for v in re.search(r'batch \d+: \w+ x([\d.]+) \[([\d.]+)\]', r.evidence).groups())
            assert x <= pvc_table.WIN and xm <= pvc_table.WIN, r.kernel
        if r.form != 'fma':
            assert r.dtype == 'F32', r.kernel
        if r.form == 'dpas':
            assert 'devcheck' in r.evidence and 'xlane2 0' in r.evidence, r.kernel
            assert r.fission is None, r.kernel
        if r.dpas_window:
            assert ': dpu x' in r.evidence, r.kernel
        if r.fission is not None:
            assert (r.dtype, r.fission) == ('F32', 'operator_rereads') and r.kernel.endswith(' gpu_derivative')
            assert 'bench:seissol63/oneapi/elastic-' in r.kernel and 'cut operator_rereads' in r.evidence
    assert not any(r.fission_variant for r in rows)
    assert len({(r.key, r.dtype) for r in rows}) == len(rows)


def test_the_register_images_are_the_ones_their_evidence_times():
    """On the FMA path both compilers' ratios multiplied win 5 % in the
    geometric mean, by floors and by medians, and neither loses more than
    `LOSS`; where DPAS computes the kernel, its own images win under the
    reference IGC, the fallback's under the driver's compiler.  The forms
    named are the columns, and no row has a column without its times."""
    said = r'register images (\w+)(?: \([^)]*\))?(.*?)(?:;|$)'
    seen = 0
    for r in pvc_table.ROWS:
        got = {}
        for what, form, times in re.findall(r'(DPAS with |the fallback with |)' + said, r.evidence):
            got[what.split(' with')[0]] = form
            ratios = [tuple(float(v) for v in x) for x in re.findall(r'x([\d.]+) \[([\d.]+)\] under IGC', times)]
            assert len(ratios) == (1 if what else 2), r.kernel
            for way in zip(*ratios):
                assert math.prod(way) <= pvc_table.WIN ** len(way) and max(way) <= pvc_table.LOSS, r.kernel
            seen += 1
        assert set(got) <= ({'DPAS', 'the fallback'} if r.form == 'dpas' else {''}), r.kernel
        assert got.get('DPAS') == r.dpas_registers, r.kernel
        assert got.get('the fallback' if r.form == 'dpas' else '') == r.registers, r.kernel
    assert seen >= 40


@pytest.mark.parametrize('which, probe, options', [
    (FMA_ROW, NO_OCLOC, {'sycl_lane_anchor': True, 'register_values': True, 'register_unguard': True}),
    (HELD_ROW, IGC_242, {'pack_reads': 'held', 'register_spill': 'remat'}),
    (HELD_DPAS_ROW, IGC_242, {'sycl_dpas': True, 'unguard_window_loads': True}),
    (HELD_DPAS_ROW, NO_OCLOC, {'sycl_lane_anchor': True, 'pack_reads': 'held', 'register_values': True,
                               'register_unguard': True})])
def test_a_rows_register_images_reach_its_kernel(igc, which, probe, options):
    """Beside its other columns, on the path they were timed on, and in the kernel's note."""
    igc(probe)
    context, note = pvc_table.apply(_descrs(*which), _ctx(_dtype(which[0])))
    assert _sets(context) == options
    for option in set(options) & set(pvc_table.REGISTER_OPTIONS):
        value = options[option]
        assert f', {option}={value if isinstance(value, str) else int(value)}' in note


def test_no_row_asks_for_a_form_a_compiler_gets_wrong():
    """The driver's compiler computed these three derivatives wrong, in SNG2
    582268: two with values put back past the budget, one with values."""
    rows = {r.kernel.split('/')[-1]: r for r in pvc_table.ROWS}
    for kernel, forms in (('elastic-8-d-s1 gpu_derivative', ('reloaded', 'reloaded_unguarded')),
                          ('viscoelastic-6-d-s1 gpu_derivative', ('reloaded', 'reloaded_unguarded')),
                          ('viscoelastic-7-d-s1 gpu_derivative', ('values', 'unguarded'))):
        assert kernel not in rows or rows[kernel].registers not in forms, kernel


def test_the_anchor_for_the_drivers_compiler_costs_the_reference_nothing():
    """A row takes the lane anchor for IGC 1.0.15468, the driver's own, where
    the kernel gains 5 % by it both ways (`WIN`) and loses nothing past the
    noise under IGC 2.42.6 (`NOISE`), or has another text there: DPAS.  Two
    kernels take it by that rule with their operands `held`."""
    rows = [r for r in pvc_table.ROWS if 'read in blocks' in r.evidence]
    assert {r.form for r in rows} == {'fma', 'dpas'}
    for r in rows:
        reference, drivers = _ratios(r.evidence, 'read in blocks')
        assert r.lane_anchor and max(drivers) <= pvc_table.WIN, r.kernel
        assert (reference is None) == (r.form == 'dpas'), r.kernel
        assert reference is None or max(reference) <= pvc_table.NOISE, r.kernel
    rows = [r for r in pvc_table.ROWS if 'held with a over held' in r.evidence]
    assert len(rows) == 2
    for r in rows:
        both = re.search(r'held with a over held x([\d.]+) \[([\d.]+)\] and x([\d.]+) \[([\d.]+)\](?:;|$)', r.evidence)
        reference, drivers = (tuple(float(v) for v in both.groups()[i:i + 2]) for i in (0, 2))
        assert (r.form, r.lane_anchor, r.pack_reads) == ('fma', True, 'held'), r.kernel
        assert max(reference) <= pvc_table.NOISE and max(drivers) <= pvc_table.WIN, r.kernel


def test_a_kernel_is_held_where_that_is_faster_for_both_compilers_together():
    """One text serves both: a row says `held` where that takes less than 0.95
    (`WIN`) of the time in blocks, the ratios of IGC 2.42.6 and of the driver's
    compiler multiplied, by floors and by medians.  Where DPAS computes the
    kernel under 2.42.6 the text is the same there, and the driver's ratio
    speaks alone."""
    rows = [r for r in pvc_table.ROWS if r.pack_reads is not None]
    assert rows == [r for r in pvc_table.ROWS if 'held over blocks' in r.evidence] and len(rows) == 13
    for r in rows:
        reference, drivers = _ratios(r.evidence, 'held over blocks')
        assert (reference is None) == (r.form == 'dpas'), r.kernel
        for one, other in zip(drivers, reference or (1.0, 1.0)):
            assert one * other < pvc_table.WIN, r.kernel


@pytest.mark.parametrize('which, probe, options, reads', [
    (HELD_ROW, IGC_242, {'pack_reads': 'held'}, 'held'),
    (HELD_ROW, NO_OCLOC, {'pack_reads': 'held'}, 'held'),
    (HELD_ANCHOR_ROW, IGC_1X, {'sycl_lane_anchor': True, 'pack_reads': 'held'}, 'held'),
    (HELD_DPAS_ROW, IGC_1X, {'sycl_lane_anchor': True, 'pack_reads': 'held'}, 'held'),
    (HELD_DPAS_ROW, IGC_242, {'sycl_dpas': True, 'unguard_window_loads': True}, 'held'),
    (FMA_ROW, NO_OCLOC, {'sycl_lane_anchor': True}, 'block'),
])
@pytest.mark.usefixtures('images_as_today')
def test_a_row_says_how_its_kernels_operands_are_read(igc, which, probe, options, reads):
    """On the FMA path alone: beside DPAS they are `held` whatever the row
    says (`symbol.pack_reads`)."""
    from tensorforge.backend.symbol import pack_reads
    igc(probe)
    context, note = pvc_table.apply(_descrs(*which), _ctx(_dtype(which[0])))
    assert _sets(context) == options
    assert pack_reads(context) == reads
    assert ('pack_reads=held' in note) == ('pack_reads' in options)


@pytest.mark.usefixtures('images_as_today')
def test_a_held_row_is_the_text_with_held_operands(igc):
    igc(NO_OCLOC)

    def body(**options):
        _, text = _kernel(HELD_ROW, **options)
        return [line for line in text.splitlines() if not line.strip().startswith('//') and 'kernel_' not in line]
    assert body() == body(pvc_table=False, pack_reads='held') != body(pack_reads='block')


@pytest.mark.parametrize('probe', [IGC_242, IGC_1X, NO_OCLOC])
def test_the_order_8_derivative_is_read_in_blocks_with_the_anchor_alone(igc, probe):
    """In double precision the driver's compiler computes it wrong without
    (SNG2 581728, 87 times its largest number): read in blocks it takes more
    than 64 KB of scratch space a thread."""
    from tensorforge.backend.symbol import pack_reads
    igc(probe)
    descrs = _descrs(S63 + 'elastic-8-d-s1', 'gpu_derivative')
    context, note = pvc_table.apply(descrs, _ctx(Datatype.F64))
    assert pack_reads(context) == 'block'
    assert _sets(context) == {'sycl_lane_anchor': True}
    assert 'wrong without' in note


@pytest.mark.parametrize('by', ['keyword', 'environment'])
@pytest.mark.parametrize('which, reads, options', [
    (FMA_ROW, 'held', {'sycl_lane_anchor': True}),
    (HELD_ANCHOR_ROW, 'block', {'sycl_lane_anchor': True}),
    (HELD_ROW, 'block', {}),
])
@pytest.mark.usefixtures('images_as_today')
def test_a_caller_says_how_operands_are_read_and_keeps_the_row(igc, monkeypatch, which, reads, options, by):
    """The row's word on it gives way and its other columns stay
    (`pvc_table.CALLERS_OWN`)."""
    from tensorforge.backend.symbol import pack_reads
    igc(NO_OCLOC)
    asked = {'pack_reads': reads} if by == 'keyword' else {}
    if by == 'environment':
        monkeypatch.setenv('TF_PACK_READS', reads)
    context, note = pvc_table.apply(_descrs(*which), _ctx(Datatype.F64, **asked))
    assert pack_reads(context) == reads
    assert _sets(context) == {**asked, **options}
    assert note is not None and 'pack_reads' not in note


@pytest.fixture
def images_as_today(monkeypatch):
    """The rows without the forms of their register images, which tests of their own read: what the other columns do."""
    monkeypatch.setattr(pvc_table, '_INDEX', {
        key: dataclasses.replace(row, registers=None, dpas_registers=None)
        for key, row in pvc_table._INDEX.items()})


def _row_of(which):
    source, kernel = which
    return pvc_table.lookup(pvc_table.key_for(_descrs(source, kernel)), _dtype(source))


def _resolved(which, probe, igc):
    igc(probe)
    return pvc_table.resolve(_row_of(which), _ctx(_dtype(which[0])))


def test_one_measured_build_a_path(igc):
    """The order-4 viscoelastic derivative: its anchor (570314, 0.673 of
    today) against DPAS (0.811) and the window loads unguarded (0.882) -- the
    anchor alone, on the FMA path, nothing combined."""
    row = _row_of(ANCHOR_ROW)
    assert (row.form, row.lane_anchor, row.fission, row.window) == ('fma', True, None, None)
    options, note = _resolved(ANCHOR_ROW, IGC_242, igc)
    assert options == {'sycl_lane_anchor': True}
    assert 'the FMA path, sycl_lane_anchor=1' in note


#: The fission column's row, for its tests alone: no row of the table takes the cut now -- the elastic derivative's
#: cut lost to today's text at every order (570314: 1.14x to 2.95x), the viscoelastic one has no legal cut, and a
#: DPAS row's fallback takes none -- so the column is tested on a row of the shape it was made for.
CUT = PvcRow(key='0fedcba987654321', dtype='F32', form='fma', kernel='synthetic cut',
             evidence='provisional: the fission column\'s test row', fission='operator_rereads')


def test_the_cut_is_a_build_of_its_own(igc):
    pvc_table.check([CUT])
    igc(IGC_242)
    options, note = pvc_table.resolve(CUT, _ctx())
    assert options == {'fission': 2, 'fission_cut': 'operator_rereads'}
    assert 'fission=2, fission_cut=operator_rereads' in note
    assert not any(r.fission for r in pvc_table.ROWS)


@pytest.mark.parametrize('probe, options', [
    (IGC_242, {'sycl_dpas': True, 'unguard_window_loads': True}),
    (IGC_241, {'unguard_window_loads': True}),
    (NO_OCLOC, {'unguard_window_loads': True})])
@pytest.mark.usefixtures('images_as_today')
def test_a_dpas_row_takes_its_window_with_dpas_and_its_fma_columns_without(igc, probe, options):
    assert _resolved(DPAS_WINDOW_ROW, probe, igc)[0] == options


@pytest.mark.parametrize('probe, options', [
    (IGC_242, {'sycl_dpas': True}),
    (NO_OCLOC, {'sycl_lane_anchor': True, 'unguard_window_loads': True})])
@pytest.mark.usefixtures('images_as_today')
def test_a_dpas_rows_window_column_is_its_fallbacks(igc, probe, options):
    assert _resolved(WINDOW_ROW, probe, igc)[0] == options


@pytest.mark.parametrize('says, taken', [(True, True), (None, False), (False, False)])
@pytest.mark.parametrize('probe, later', [(IGC_242, True), (IGC_241, False), (IGC_1X, False), (NO_OCLOC, False)])
def test_a_row_says_how_its_kernel_is_addressed(igc, monkeypatch, probe, later, says, taken):
    """Under the IGC it was timed with, in the form it names.  An earlier IGC
    gets what the generator finds by itself, and nothing of it where the row
    says not; a caller what was asked."""
    descrs = _descrs(*DPAS_ROW)
    key = pvc_table.key_for(descrs), 'F32'
    monkeypatch.setitem(pvc_table._INDEX, key, dataclasses.replace(pvc_table._INDEX[key], lane_bases=says))
    igc(probe)
    asked = lambda **options: pvc_table.apply(descrs, _ctx(**options))[0].get_asked_options().asked()
    left = says is False and not later
    earlier = False if left else None
    assert asked().get('lane_bases') is (taken if later else earlier)
    assert asked().get('sycl_grf') == ('auto' if left else None)
    assert asked(lane_bases=not taken).get('lane_bases') is (not taken)
    assert 'sycl_grf' not in asked(lane_bases=not taken)
    assert asked(sycl_grf='256').get('sycl_grf') == '256'
    assert asked(sycl_grf='256').get('lane_bases') is (taken if later else earlier)
    # The row's fallback: another form than the one that was timed.
    assert asked(accuracy='ffma-strict').get('lane_bases') is (False if later else earlier)
    assert asked().get('sycl_dpas') is (True if later else None)


def test_the_kernels_addressed_from_the_lanes_places_gain_by_it():
    """By floors and by medians, 5 % or more, under the reference IGC; and
    those that are not under an earlier one lose more than that there."""
    assert len([r for r in pvc_table.ROWS if r.lane_bases]) > 10
    for r in pvc_table.ROWS:
        said = re.search(r'lanes\' places x([\d.]+) \[([\d.]+)\]', r.evidence)
        assert bool(said) is (r.lane_bases is not None), r.kernel
        if said:
            ratios = [float(x) for x in said.groups()]
            assert (max(ratios) <= pvc_table.WIN if r.lane_bases
                    else min(ratios) > 1 / pvc_table.WIN), r.kernel


#: A row whose two paths have register images of their own, for the tests of those columns alone.
IMAGES = PvcRow(key='00112233445566aa', dtype='F32', form='dpas', kernel='synthetic images',
                evidence='provisional: the register columns\' test row', lane_anchor=True,
                registers='unguarded', dpas_registers='reloaded')


@pytest.mark.parametrize('probe, options', [
    (IGC_242, {'sycl_dpas': True, 'register_spill': 'remat'}),
    (IGC_1X, {'sycl_lane_anchor': True, 'register_values': True, 'register_unguard': True})])
def test_each_path_has_the_register_images_it_was_timed_with(igc, probe, options):
    pvc_table.check([IMAGES])
    igc(probe)
    taken, note = pvc_table.resolve(IMAGES, _ctx())
    assert taken == options
    assert all(option in note for option in options if option != 'sycl_dpas')


@pytest.mark.parametrize('by', ['keyword', 'environment'])
@pytest.mark.parametrize('option, value', [('register_values', False), ('register_unguard', True),
                                           ('register_spill', 'remat'), ('enable_move_loads', True)])
def test_a_caller_says_what_the_register_images_are_and_keeps_the_row(igc, monkeypatch, option, value, by):
    """The column's options belong together: who asks for one gets none of
    them, and the row's other columns."""
    igc(IGC_1X)
    assert option in pvc_table.REGISTER_OPTIONS
    if by == 'environment':
        monkeypatch.setenv('TF_OPTIONS', f'{option}={value if isinstance(value, str) else int(value)}')
    context = _ctx(**({option: value} if by == 'keyword' else {}))
    assert pvc_table.resolve(IMAGES, context)[0] == {'sycl_lane_anchor': True}


def test_every_form_of_the_register_images_is_a_text_of_its_own(igc):
    """Over a kernel with images and with loads to move ahead: the options of
    each form (`REGISTER_FORMS`) reach the generator."""
    igc(NO_OCLOC)

    def body(**options):
        _, text = _kernel(HELD_ANCHOR_ROW, pvc_table=False, **options)
        return tuple(line for line in text.splitlines()
                     if not line.strip().startswith('//') and 'kernel_' not in line)
    texts = {name: body(**options) for name, options in pvc_table.REGISTER_FORMS.items()}
    texts['today'] = body()
    assert len(set(texts.values())) == len(texts)


#: The variant mechanism's row, for its tests alone: no row of the table takes the variant's cut now (seissol63's
#: viscoelastic derivative has no legal cut), so the mechanism is tested on a row of the shape it was made for --
#: DPAS where it is taken, the cut on the FMA path where variant 1 is chosen, the window loads unguarded otherwise.
VARIANT = PvcRow(key='fedcba9876543210', dtype='F32', form='dpas', kernel='synthetic variant',
                 evidence='provisional: the variant mechanism\'s test row', window=True, fission='window_rereads',
                 fission_variant=True)


def _resolved_variant(probe, igc):
    igc(probe)
    return pvc_table.resolve(VARIANT, _ctx())


@pytest.mark.parametrize('variant, options', [
    (True, {'fission': 2, 'fission_cut': 'window_rereads'}),
    (False, {'unguard_window_loads': True})])
def test_the_variant_switch_decides_the_variant_rows_fallback(igc, monkeypatch, variant, options):
    monkeypatch.setattr(pvc_table, 'CUT_FALLBACKS', variant)
    pvc_table.check([VARIANT])
    assert _resolved_variant(NO_OCLOC, igc)[0] == options
    assert _resolved_variant(IGC_242, igc)[0] == {'sycl_dpas': True}


def test_the_variant_switch_reaches_no_other_row(monkeypatch):
    """No row of the table takes the variant; beside them, the switch moves
    the variant's row alone."""
    rows = list(pvc_table.ROWS) + [VARIANT]
    monkeypatch.setattr(pvc_table, 'CUT_FALLBACKS', True)
    on = [r.fma_options() for r in rows]
    monkeypatch.setattr(pvc_table, 'CUT_FALLBACKS', False)
    off = [r.fma_options() for r in rows]
    assert [r.kernel for r, a, b in zip(rows, on, off) if a != b] == ['synthetic variant']


def test_the_variant_line_is_the_conservative_one(igc):
    """The user's choice (2026-12-02): a DPAS row's FMA fallback without the
    cut where the cut loses under IGC 2.41.5 -- the variant's row builds its
    window loads unguarded wherever DPAS is not taken."""
    assert pvc_table.CUT_FALLBACKS is False
    for probe in (NO_OCLOC, IGC_1X, IGC_241, IGC_240):
        assert _resolved_variant(probe, igc)[0] == {'unguard_window_loads': True}, probe
    assert _resolved_variant(IGC_242, igc)[0] == {'sycl_dpas': True}

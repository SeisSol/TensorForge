# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a thread of the Max GPU holds of a kernel (`generators.scratch`): the
register file the kernel states, and whether its repeated runs are merged.

What a wrong answer would come from:

* a count that takes the lanes of a multiplication for those of a thread, or
  the first section for the kernel;
* the large register file for a kernel that fits the small one, which halves
  the threads that run, or none for one that does not; IGC left to choose where
  it does so badly, or told where it does it well; a file stated where the
  caller said another; a property of DPC++ given to another compiler;
* a kernel merged that is slower for it, or for whom the caller or a row of
  the PVC table says how it is built; one left as it is that no compiler
  builds; one a thread holds little of built a second time;
* a merged kernel with other operands than the kernel has, or other numbers;
* a kernel counted on another target.

The compiler is what each test says (`compiler`), not the `ocloc` on PATH.
"""

from __future__ import annotations

import contextlib
import io
import json
import lzma
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import sycl_oracle
from tensorforge import toolchain
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators import scratch
from tensorforge.generators.generator import Generator
from test_rolling import _projected, gemm, make

KIB = 1024
SEISSOL63 = (Path(__file__).resolve().parent.parent / 'tools' / 'bench'
             / 'data' / 'seissol63' / 'oneapi')

#: What `ocloc query NEO_REVISION` says: the login nodes' of SuperMUC-NG
#: Phase 2 (IGC 1.0.15468) and compute-runtime 26.40 (IGC 2.42.6).
INSTALLED, LATE = '27642.52', '40196.8'
#: The register file a text states.
STATED = re.compile(r'grf_size(?:<(\d+)>|_(automatic))')


@pytest.fixture(autouse=True)
def compiler(monkeypatch):
    """`compiler(revision)`: what the `ocloc` on PATH says of itself; none is
    there until a test says otherwise."""
    for var in ('TF_OPTIONS', 'TF_SYCL_DPAS', 'TF_PVC_TABLE', 'TF_LANE_BASES',
                'TF_FISSION', 'TF_FISSION_CUT', 'TF_MERGE_VARIANTS',
                'TF_SYCL_GRF'):
        monkeypatch.delenv(var, raising=False)

    def answer(revision):
        monkeypatch.setattr(toolchain, 'intel_dpas_tf32',
                            lambda *a, **k: None if revision is None
                            else revision == LATE)
        monkeypatch.setattr(toolchain, 'intel_neo_revision',
                            lambda *a, **k: revision)
    answer(None)
    return answer


def _context(dtype=Datatype.F32, arch='pvc', backend='oneapi', **options):
    return Context(arch=arch, backend=backend, fp_type=dtype,
                   options=Options(**options))


def _build(descrs, context):
    from tensorforge.generators.identity import registry
    # A test builds one kernel for several compilers: texts that one build of
    # an application never holds beside each other.
    registry().clear()
    gen = Generator(descrs, context)
    with contextlib.redirect_stdout(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def _seissol(tag, kernel, **options):
    from tensorforge.frontend.yateto import DescriptionReader
    blob = json.loads(lzma.decompress(
        (SEISSOL63 / f'{tag}.json.xz').read_bytes()))
    descrs = DescriptionReader(None, {}).read(blob['descriptions'][kernel])[0]
    dtype = Datatype.F64 if '-d-' in tag else Datatype.F32
    return _build(descrs, _context(dtype, **options))


def _stated(src):
    m = STATED.search(src)
    return m and (m[1] or 'auto')


def _form(src):
    m = re.search(r'// form: (.*)', src)
    return m and m[1]


def _merges(monkeypatch, pays, least=0):
    """Merging pays for every kernel a thread holds more than `least` bytes
    of, or for none."""
    monkeypatch.setattr(scratch, 'LEAST', least)
    monkeypatch.setattr(scratch, 'merging_pays', lambda first, merged: pays)


# --------------------------------------------------------------------------- #
# The count
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('lanes, holds', [(16, 16 * 80 + 20), (32, 1300),
                                          (8, 16 * 100), (4, 1600)])
def test_a_thread_holds_its_lanes_values_and_what_they_share_once(
        monkeypatch, lanes, holds):
    """Sixteen lanes of one multiplication agree on what is uniform; those of
    two or more on nothing."""
    from tensorforge.backend.instructions import abstract_instruction
    counted = {'a': (40, (30, 10)), 'b': (100, (80, 20)), 'c': (60, (60, 0))}
    monkeypatch.setattr(abstract_instruction, 'body_pressure',
                        lambda context, body, *a, **k: counted[body])
    gen = SimpleNamespace(
        _context=_context(), _num_threads=lanes,
        _sections=[SimpleNamespace(body=b) for b in counted])
    assert scratch.held(gen) == holds


def test_the_projection_holds_less_of_itself_merged(monkeypatch):
    """The kernel this is for: SeisSol's order-4 `projectToDR` with eight
    simulations reads four time derivatives at four points in time, and
    written out it reads all of them ahead."""
    tag = 'elastic-4-s-s8', 'gpu_projectToDR[0]'
    plain = scratch.held(_seissol(*tag, merge_variants=False).built)
    merged = scratch.held(_seissol(*tag, merge_variants=1).built)
    assert merged < scratch.MERGED * plain and plain > 48 * KIB


# --------------------------------------------------------------------------- #
# The register file
# --------------------------------------------------------------------------- #
def test_the_large_file_past_three_quarters_of_the_small_one(monkeypatch):
    gen = SimpleNamespace(_context=_context())
    monkeypatch.setattr(scratch, 'held', lambda gen: 6 * KIB)
    assert scratch.register_file(gen) is None
    monkeypatch.setattr(scratch, 'held', lambda gen: 6 * KIB + 1)
    assert scratch.register_file(gen) == '256'


@pytest.mark.parametrize('placed', [False, True])
@pytest.mark.parametrize('revision, stated', [
    (None, '256'), (INSTALLED, '256'), (LATE, 'auto')])
def test_a_kernel_states_the_file_it_needs(compiler, revision, stated,
                                           placed):
    """IGC 2.42.6 finds it by itself, but for a kernel that is addressed from
    the lanes' places."""
    compiler(revision)
    src = _seissol('elastic-4-s-s8', 'gpu_volume',
                   lane_bases=placed).get_kernel()
    assert _stated(src) == ('256' if placed else stated)


@pytest.mark.parametrize('placed', [False, True])
@pytest.mark.parametrize('revision', [None, INSTALLED, LATE])
def test_one_that_the_small_file_holds_states_none(compiler, revision,
                                                   placed):
    compiler(revision)
    src = _seissol('elastic-4-s-s8', 'gpu_rotateFaceDisplacement',
                   lane_bases=placed).get_kernel()
    assert _stated(src) is None


@pytest.mark.parametrize('asked, stated', [('128', '128'), ('auto', 'auto'),
                                           ('256', '256')])
@pytest.mark.parametrize('kernel', ['gpu_volume',
                                    'gpu_rotateFaceDisplacement'])
def test_the_file_the_caller_asked_for_stands(kernel, asked, stated):
    src = _seissol('elastic-4-s-s8', kernel, sycl_grf=asked).get_kernel()
    assert _stated(src) == stated


@pytest.mark.parametrize('asked', ['128', 'auto'])
def test_so_does_the_one_in_the_environment(monkeypatch, asked):
    monkeypatch.setenv('TF_OPTIONS', f'sycl_grf={asked}')
    src = _seissol('elastic-4-s-s8', 'gpu_volume').get_kernel()
    assert _stated(src) == asked


def test_adaptivecpp_is_told_nothing():
    src = _seissol('elastic-4-s-s8', 'gpu_volume',
                   backend='acpp').get_kernel()
    assert _stated(src) is None


# --------------------------------------------------------------------------- #
# The repeated runs merged
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('first, merged, pays', [
    (20, 12, True), (20, 13, False), (100, 56, True), (100, 57, False),
    (256, 60, False),
    # Past what a thread can have the merged one is the one that is built.
    (257, 150, True), (257, 155, False)])
def test_merged_where_a_thread_holds_much_less_then(first, merged, pays):
    assert scratch.merging_pays(first * KIB, merged * KIB) is pays


@pytest.mark.parametrize('holds, asked', [(12, False), (13, True)])
def test_a_kernel_of_which_little_is_held_is_built_once(monkeypatch, holds,
                                                        asked):
    built = []
    monkeypatch.setattr(scratch, 'held', lambda gen: holds * KIB)
    monkeypatch.setattr(Generator, '_merged',
                        lambda self: built.append(self))
    assert _form(_build(_projected(), _context()).get_kernel()) is None
    assert bool(built) is asked


OPERANDS = re.compile(r'^\s*//   (m\d+ .*)$', re.MULTILINE)


def _parameters(src):
    return re.search(r'inline void \w+\((.*?)\) \{', src, re.DOTALL)[1]


def test_the_projection_is_merged_for_every_compiler(compiler):
    tag = 'elastic-4-s-s8', 'gpu_projectToDR[0]'
    plain = _seissol(*tag, merge_variants=False).get_kernel()
    assert _form(plain) is None
    for revision in (None, INSTALLED, LATE):
        compiler(revision)
        src = _seissol(*tag).get_kernel()
        assert _form(src) == 'its repeated runs merged'
        # Addressed from the lanes' places, of which 2.42.6 gets none for the
        # kernel as it is.
        assert '_lane = glb_' in src
        assert _parameters(src) == _parameters(plain)
        assert OPERANDS.findall(src) == OPERANDS.findall(plain)


@pytest.mark.parametrize('tag, kernel, options', [
    ('elastic-4-s-s8', 'gpu_projectToDR[0]', {'merge_variants': False}),
    ('elastic-4-d-s1', 'gpu_localFluxAll', {})])
def test_what_somebody_says_of_the_runs_is_not_taken_back(monkeypatch, tag,
                                                          kernel, options):
    """The caller, or a row of the PVC table, which was timed as it is."""
    _merges(monkeypatch, True)
    src = _seissol(tag, kernel, **options).get_kernel()
    assert _form(src) is None
    assert options or '// pvc table: ' in src


def _steps(count=4):
    """`T_i = X_0 A_i + X_1 B_i` and `O_i = V T_i`, eight rows long, as the
    kernels of eight simulations are.  `V` is one operator for the whole
    batch, which every step reads again."""
    operator = make('V', [8, 8])
    operator.tensor.addressing = Addressing.NONE
    out = []
    for i in range(count):
        step = make(f'T{i}', [8, 9], True)
        out.append(gemm(make('X0', [8, 9]), make(f'A{i}', [9, 9]), step))
        out.append(gemm(make('X1', [8, 9]), make(f'B{i}', [9, 9]), step,
                        add=True))
        out.append(gemm(operator, step, make(f'O{i}', [8, 9])))
    return out


@pytest.mark.parametrize('dtype', [Datatype.F32, Datatype.F64])
def test_the_merged_kernel_computes_what_the_kernel_does(monkeypatch, dtype):
    _merges(monkeypatch, True)
    gen = _build(_steps(), _context(dtype))
    assert _form(gen.get_kernel()) == 'its repeated runs merged'
    worst = sycl_oracle.deviations(_steps(), gen)
    bound = 1e-4 if dtype is Datatype.F32 else 1e-12
    assert worst and max(worst.values()) < bound, worst


def test_a_kernel_of_which_nothing_repeats_is_built_once(monkeypatch):
    built = []
    real = Generator._sibling
    monkeypatch.setattr(Generator, '_sibling', lambda self, *a, **kw:
                        built.append(kw) or real(self, *a, **kw))
    _merges(monkeypatch, True)
    single = [gemm(make('A', [16, 9]), make('B', [9, 9]), make('C', [16, 9]))]
    assert _form(_build(single, _context()).get_kernel()) is None
    assert not any(kw.get('merge_within') == Generator.EVERY_RUN
                   for kw in built)


@pytest.mark.parametrize('tag, kernel, options', [
    ('elastic-4-d-s1', 'gpu_localFluxAll', {'pvc_table': False}),
    # The matrix engine reads copies of some operators that the kernel brings
    # along.  No host stores them, and the merged build asks for them its way.
    ('elastic-4-s-s1', 'gpu_localFluxAll', {'sycl_dpas': True}),
    # A merged run has fewer scratch tensors than the list written out, and
    # the ones behind it get other numbers.
    ('viscoelastic-4-s-s1', 'gpu_fluxLocalAll', {'pvc_table': False})])
def test_a_kernel_merging_does_not_help_is_the_one_written_out(
        monkeypatch, tag, kernel, options):
    """The builds share the caller's tensors: names and storage are the
    kernel's own again behind them, and what the host goes by."""
    with monkeypatch.context() as m:
        m.setattr(scratch, 'LEAST', 1 << 40)
        plain = _seissol(tag, kernel, **options).get_kernel()
    left = []
    real = Generator._merged

    def merged(self):
        final = self.built
        tensors = [m.tensor for d in final._descr_list
                   for m in d.matrix_list()]
        names = [t.name for t in tensors]
        other = real(self)
        left.append((tensors, names, [t.name for t in tensors] != names,
                     final._stored_operands() != final._storage))
        return other
    monkeypatch.setattr(Generator, '_merged', merged)
    _merges(monkeypatch, False)
    gen = _seissol(tag, kernel, **options)
    assert gen.get_kernel() == plain
    (tensors, names, named, stored), = left
    assert named or stored
    assert [t.name for t in tensors] == names
    assert gen.built._stored_operands() == gen.built._storage


@pytest.mark.parametrize('arch, backend', [
    ('sm_90', 'cuda'), ('gfx942', 'hip'), ('pvc', 'acpp'), ('pvc', 'esimd')])
def test_no_other_target_is_counted(monkeypatch, arch, backend):
    def none(*args, **kwargs):
        raise AssertionError('counted')
    for name in ('held', 'merging_pays', 'register_file'):
        monkeypatch.setattr(scratch, name, none)
    _build(_projected(), _context(arch=arch, backend=backend))

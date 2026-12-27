# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a thread of the Max GPU holds of a kernel (`generators.scratch`): the
register file the kernel states.

What a wrong answer would come from:

* a count that takes the lanes of a multiplication for those of a thread, or
  the first section for the kernel;
* the large register file for a kernel that fits the small one, which halves
  the threads that run, or none for one that does not; IGC left to choose where
  it does so badly, or told where it does it well; a file stated where the
  caller said another; a property of DPC++ given to another compiler;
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

from tensorforge import toolchain
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators import scratch
from test_rolling import _projected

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
    from tensorforge.generators.generator import Generator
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


@pytest.mark.parametrize('arch, backend', [
    ('sm_90', 'cuda'), ('gfx942', 'hip'), ('pvc', 'acpp'), ('pvc', 'esimd')])
def test_no_other_target_is_counted(monkeypatch, arch, backend):
    def none(*args, **kwargs):
        raise AssertionError('counted')
    for name in ('held', 'register_file'):
        monkeypatch.setattr(scratch, name, none)
    _build(_projected(), _context(arch=arch, backend=backend))

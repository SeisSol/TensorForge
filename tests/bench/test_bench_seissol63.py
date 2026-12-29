# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The seissol63 capture set: what SeisSol's GPU builds generate today.

`tools/bench/data` holds the first captures, recorded from seissol21 with
the exporter's first settings (dense stars, unpremultiplied fluxes, the
stroud rule) and kept as they are, so that what was measured on them stays
reproducible.  `tools/bench/data/seissol63/<backend>/<tag>.json.xz` holds
the same configurations recorded from seissol63 with each backend's build
settings (its CMake's defaults for the device): on cuda the fluxes
premultiplied, on oneapi not; on both the dunavant rule, plasticity sq, and
TensorForge among the gemm tools, which gives the memory layout
tensorforge.xml with the stars sparse.  Here: every capture says what it
is, the way its file is named and as its backend's build would; the set has
every configuration it should; and `suite.from_dump` reads a compressed
capture as the plain one.

Host-only: no GPU, no toolchain.
"""

from __future__ import annotations

import json
import lzma
import sys
from pathlib import Path

import pytest

from harness import places

ROOT = places.ROOT
BENCH = ROOT / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import capture  # noqa: E402

DATA = BENCH / 'data'
SET = DATA / 'seissol63'

#: Each backend's build settings, as the config records them.
BUILDS = {
    'cuda': dict(device='cuda/sm_90a', host='neon', premultiply_flux=True),
    'oneapi': dict(device='oneapi/pvc', host='skx', premultiply_flux=False),
}
COMMON = dict(plasticity='sq', dr_quad='dunavant', mem_layout='auto', gemm_tools='Eigen,TensorForge')

#: The configurations, the first set's and orders 7 and 8.
TAGS = sorted([f'{eq}-{o}-{p}-s1' for eq in ('elastic', 'viscoelastic') for o in range(3, 9) for p in 'sd']
              + [f'elastic-{o}-{p}-s8' for o in (3, 4) for p in 'sd'])


def _blob(path: Path) -> dict:
    return json.loads(lzma.decompress(path.read_bytes()))


def _captures():
    return sorted(SET.glob('*/*.json.xz'))


def test_the_set_has_every_configuration_for_every_backend():
    for backend in BUILDS:
        got = sorted(p.name[:-len('.json.xz')] for p in (SET / backend).glob('*.json.xz'))
        assert got == TAGS, backend
    assert sorted(p.name for p in SET.iterdir() if p.is_dir()) == sorted(BUILDS)


@pytest.mark.parametrize('path', _captures(), ids=lambda p: f'{p.parent.name}/{p.name}')
def test_a_capture_says_what_it_is_and_how_it_was_built(path):
    blob = _blob(path)
    config = blob['config']
    got = capture.Capture.from_config(config)
    assert got is not None and got.tag == path.name[:-len('.json.xz')]
    assert {k: config[k] for k in (*BUILDS[path.parent.name], *COMMON)} == {**BUILDS[path.parent.name], **COMMON}
    assert config['mechanisms'] == (3 if config['equation'] == 'viscoelastic' else 0)
    assert blob['source'].startswith('SeisSol codegen (seissol63 e791276e) through yateto d490d625')
    assert path.parent.name in blob['source']


@pytest.mark.parametrize('backend', sorted(BUILDS))
def test_the_stars_are_sparse_as_the_builds_store_them(backend):
    """tensorforge.xml: `star` and `ET` sparse.  The first captures had them
    dense (gemm tools none: no memory layout fit, all dense)."""
    blob = _blob(SET / backend / 'elastic-6-s-s1.json.xz')
    stars = [t for t in blob['descriptions']['gpu_volume']['tensors'] if t['name'].startswith('star')]
    assert stars and all(t['storage']['type'] == 'spp' for t in stars)
    first = capture.read_capture(DATA / 'elastic-6-s-s1.json')
    assert all(t['storage']['type'] == 'bbox' for t in first['descriptions']['gpu_volume']['tensors']
               if t['name'].startswith('star'))


@pytest.mark.parametrize('backend, operations, matrices', [('cuda', 8, {'plusFluxMatrices(0)'}),
                                                           ('oneapi', 12, {'fMrT(0)', 'rDivM(0)'})])
def test_the_fluxes_premultiplied_on_cuda_alone(backend, operations, matrices):
    kernel = _blob(SET / backend / 'elastic-4-s-s1.json.xz')['descriptions']['gpu_localFluxAll']
    assert len(kernel['operations']) == operations
    assert matrices <= {t['name'] for t in kernel['tensors']}


def test_from_dump_reads_a_compressed_capture_as_the_plain_one(tmp_path):
    import suite
    packed = DATA / 'elastic-3-s-s1.json.xz'
    plain = tmp_path / 'elastic-3-s-s1.json'
    plain.write_bytes(lzma.decompress(packed.read_bytes()))
    a, b = suite.from_dump(plain), suite.from_dump(packed)
    assert [w.name for w in a] == [w.name for w in b] and len(a) > 100
    assert [(w.datatype, w.capture, w.origin) for w in a] == [(w.datatype, w.capture, w.origin) for w in b]
    assert all(x.description == y.description for x, y in zip(a, b))

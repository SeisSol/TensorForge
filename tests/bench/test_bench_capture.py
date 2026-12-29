# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel is its name *and* the export it was captured from.

Over the sixteen exports in `tools/bench/data`, the compulsory intensity
under one name -- `gpu_localFluxAll` -- spans 3.6 to 38 flop/byte, so a
reader that keys on the name alone keys on whichever export came first.
What is pinned here is that the identity travels: from the export's
`config` into the workload, from the directory name where a row predates
that, and into the points the readers draw.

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
import compare  # noqa: E402

DATA = BENCH / 'data'


def test_the_tag_is_the_name_evaluate_gives_an_export():
    """The readers place a run by its directory where its rows do not say,
    so the two spellings have to be one."""
    import evaluate
    for entry in evaluate.EXPORT_MATRIX:
        name = evaluate.export_name(*entry)
        assert capture.Capture.from_tag(name).tag == name


@pytest.mark.parametrize('tag,expected', [
    ('elastic-6-s-s1', ('elastic', 6, 's', 1)),
    ('viscoelastic-3-d-s8', ('viscoelastic', 3, 'd', 8)),
    ('elastic-linearck-o8-s', None),     # a recorded configuration, no export
    ('sm_120', None),
    ('runs', None),
])
def test_a_tag_is_read_or_refused(tag, expected):
    got = capture.Capture.from_tag(tag)
    if expected is None:
        assert got is None
    else:
        assert (got.equation, got.order, got.precision,
                got.simulations) == expected


def test_every_vendored_export_says_what_it_is():
    """And says it the way its file is named, which is what lets a run of
    it be placed by its directory."""
    exports = capture.captures_in(DATA)
    assert len(exports) == 20
    for path in exports:
        got = capture.Capture.from_config(
            capture.read_capture(path).get('config'))
        assert got is not None, path.name
        assert got.tag == capture.capture_name(path)


def test_a_row_carries_the_fields_flat():
    c = capture.Capture('viscoelastic', 4, 'd', 1, 3, 'linearckanelastic')
    row = dict(c.fields(), workload='gpu_derivative', datatype='F64')
    assert capture.Capture.from_row(row) == c
    assert row['capture'] == 'viscoelastic-4-d-s1'


def test_the_rows_are_believed_over_the_directory():
    rows = [capture.Capture('elastic', 4, 'd').fields()]
    got = capture.capture_of(Path('/eval/runs/elastic-6-s-s1'), rows)
    assert got.order == 4 and got.precision == 'd'


def test_a_directory_is_read_from_the_innermost_part():
    got = capture.capture_of(
        Path('/gb200/runs/elastic-6-s-s1/sub'), [])
    assert got.tag == 'elastic-6-s-s1'


def test_a_workload_from_an_export_knows_its_capture():
    import suite
    path = DATA / 'viscoelastic-3-s-s1.json'
    workloads = suite.from_dump(path, pattern='gpu_derivative')
    assert len(workloads) == 1
    got = workloads[0].capture
    assert got.tag == 'viscoelastic-3-s-s1'
    assert got.mechanisms == 3


# ----------------------------------------------------------------------
# A capture as a file
# ----------------------------------------------------------------------

def test_a_capture_goes_by_its_name_however_it_is_stored(tmp_path):
    """`NAME.json` is the compressed file where only that is there; where
    both are, the one named is read, so that what somebody unpacked and
    changed is what a run takes."""
    plain, packed = tmp_path / 'a.json', tmp_path / 'a.json.xz'
    packed.write_bytes(lzma.compress(b'{"a": 1}'))
    assert capture.stored(plain) == capture.stored(packed) == packed
    assert capture.read_capture(plain) == {'a': 1}
    plain.write_text('{"a": 2}')
    assert capture.stored(plain) == plain
    assert capture.read_capture(str(plain)) == {'a': 2}
    assert capture.read_capture(str(packed)) == {'a': 1}
    assert capture.capture_name(plain) == 'a' == capture.capture_name(packed)


def test_a_directory_holds_a_capture_once(tmp_path):
    for name in ('b.json', 'a.json.xz', 'b.json.xz', 'c.json', 'a.log',
                 'd.xz'):
        (tmp_path / name).touch()
    assert [p.name for p in capture.captures_in(tmp_path)] == [
        'a.json.xz', 'b.json', 'c.json']
    assert capture.captures_in(tmp_path / 'nowhere') == []


@pytest.mark.parametrize('name, raw', [
    ('a.json', b'{'), ('a.json.xz', b'{}'),
    ('a.json.xz', lzma.compress(b'{}')[:-4]),
    ('a.json.xz', lzma.compress(b'{'))])
def test_what_is_no_capture_is_a_value_error(tmp_path, name, raw):
    (tmp_path / name).write_bytes(raw)
    with pytest.raises(ValueError):
        capture.read_capture(tmp_path / name)


@pytest.mark.parametrize('name', ['seissol', 'seissolbench', 'seissolforge',
                                  'seissolsplit'])
def test_a_suite_finds_a_capture_by_the_name_it_was_written_under(
        monkeypatch, tmp_path, name):
    """`TF_BENCH_DUMP=tools/bench/data/elastic-3-s-s1.json`, as every
    command line written before the captures were compressed has it."""
    import suite
    packed = DATA / 'elastic-3-s-s1.json.xz'
    (tmp_path / packed.name).write_bytes(packed.read_bytes())
    monkeypatch.setenv('TF_BENCH_DUMP', str(tmp_path / 'elastic-3-s-s1.json'))
    spec = suite.load(BENCH / 'suites' / f'{name}.py')
    assert {w.capture.tag for w in spec.workloads} == {'elastic-3-s-s1'}


# ----------------------------------------------------------------------
# The interface of a kernel
# ----------------------------------------------------------------------

@pytest.mark.parametrize('split', [False, True])
def test_a_kernel_of_an_export_takes_the_mask_seissol_gives_it(split):
    """None, but for the plasticity's return to the modal basis.  A mask that
    may be null, the answer to a frontend without attributes, is a test
    around every element's body, and SeisSol runs no such kernel."""
    import suite
    from tensorforge.common.basic_types import FlagMode
    modes = {}
    for w in suite.from_dump(DATA / 'elastic-3-s-s1.json', split=split):
        kernel = capture.Piece.of(w.name).kernel if split else w.name
        modes.setdefault(FlagMode.from_attrs(w.attrs), set()).add(kernel)
    assert modes.pop(FlagMode.REQUIRED) == {'gpu_plConvertToModal'}
    assert set(modes) == {FlagMode.ABSENT}
    assert {'gpu_volume', 'gpu_derivative'} <= modes[FlagMode.ABSENT]


def test_an_export_that_states_the_attributes_is_believed(tmp_path):
    import suite
    blob = capture.read_capture(DATA / 'elastic-3-s-s1.json')
    blob['descriptions'] = {k: blob['descriptions'][k]
                            for k in ('gpu_volume', 'gpu_plConvertToModal')}

    def attrs(**stated):
        path = tmp_path / 'out.json'
        path.write_text(json.dumps(dict(blob, **stated)))
        return {w.name: w.attrs for w in suite.from_dump(path)}

    assert attrs() == {'gpu_volume': {},
                       'gpu_plConvertToModal': {'flags': True}}
    assert attrs(attrs={}) == {'gpu_volume': {}, 'gpu_plConvertToModal': {}}
    assert attrs(attrs={'gpu_volume': {'flags': True}}) == {
        'gpu_volume': {'flags': True}, 'gpu_plConvertToModal': {}}


# ----------------------------------------------------------------------
# Into the points
# ----------------------------------------------------------------------

def _row(workload, **extra):
    r = {'workload': workload, 'config': 'baseline', 'arch': 'sm_90',
         'backend': 'cuda', 'datatype': 'F32', 'batch': 1024,
         'flops': 1e9, 'bytes': 1e8, 'event_ns': 1e5}
    r.update(extra)
    return r


def _write(tmp_path, name, rows):
    d = tmp_path / name
    d.mkdir(parents=True)
    (d / 'bench.json').write_text(json.dumps({'results': rows}))
    return d


def test_one_name_in_two_exports_is_two_kernels(tmp_path):
    _write(tmp_path, 'elastic-3-s-s1', [_row('gpu_volume')])
    _write(tmp_path, 'elastic-6-s-s1', [_row('gpu_volume')])
    got = compare.collect([tmp_path])
    assert sorted(p.kernel for p in got.points) == [
        'gpu_volume @ elastic-3-s-s1', 'gpu_volume @ elastic-6-s-s1']


def test_a_capture_the_row_contradicts_is_dropped(tmp_path):
    """A directory named for single precision holding a double row is not
    evidence of which export the row is; the row is the record."""
    _write(tmp_path, 'elastic-6-s-s1', [_row('k', datatype='F64')])
    point = compare.collect([tmp_path]).points[0]
    assert point.capture is None
    assert point.order == 6

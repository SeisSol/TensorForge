# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel held against NumPy before it is timed: `compare` of
`harness.driver_bench`, NumPy's numbers for it (`harness.expected`) and what
`run.py` makes of the comparison.

A check that passes what it should not is worse than none.  So most of what is
here is wrong on purpose: a number of one element far into the batch, one that
is no number, one written where the kernel has no business, a file of another
layout, a program that dies.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import buffers, driver_bench, driver_emit, machine, syntax
from harness.driver_bench import PERIOD, Buffer, filled
from harness.expected import Expected
from tensorforge.common.basic_types import Datatype

BENCH = Path(__file__).resolve().parent.parent / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import build as bench_build  # noqa: E402
import evaluate as bench_evaluate  # noqa: E402
import run as bench_run  # noqa: E402
import suite  # noqa: E402

DATA = BENCH / 'data'


def _workload(export, kernel):
    workload, = [w for w in suite.from_dump(DATA / export)
                 if w.name == kernel]
    return workload


# ----------------------------------------------------------------------
# The driver, on a host that plays the device
# ----------------------------------------------------------------------

#: CUDA's calls, for memory of the host.
RUNTIME = r'''
#pragma once
#include <cstdlib>
#include <cstring>
typedef int cudaStream_t; typedef int cudaEvent_t;
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
template <typename T> int cudaMalloc(T** p, size_t n) {
  *p = static_cast<T*>(std::malloc(n)); return 0;
}
template <typename T> int cudaFree(T* p) { std::free((void*)p); return 0; }
inline int cudaMemcpy(void* to, const void* from, size_t n, int) {
  std::memcpy(to, from, n); return 0;
}
enum { cudaSuccess };
inline int cudaPeekAtLastError() { return cudaSuccess; }
inline const char* cudaGetErrorName(int) { return ""; }
inline int cudaSetDevice(int) { return 0; }
inline int cudaStreamCreate(int*) { return 0; }
inline int cudaStreamDestroy(int) { return 0; }
inline int cudaStreamSynchronize(int) { return 0; }
inline int cudaEventCreate(int*) { return 0; }
inline int cudaEventDestroy(int) { return 0; }
inline int cudaEventRecord(int, int) { return 0; }
inline int cudaEventSynchronize(int) { return 0; }
inline int cudaEventElapsedTime(float* ms, int, int) { *ms = 1.0f; return 0; }
'''

#: The numbers of an element, and the kernel of the workloads: `C += 2 A`,
#: what `$FAULT` puts into C instead, `element,number,value` for each, and
#: what `$STRAY` adds to a number of a buffer, `buffer,place,value`.
PER = 7
KERNEL = r'''
  for (size_t e = 0; e < batch; ++e)
    for (size_t i = 0; i < %(per)du; ++i) %(C)s[i] += 2.0f * %(A)s[i];
  if (const char* fault = std::getenv("FAULT")) {
    size_t at = 0, i = 0;
    double x = 0.0;
    int read = 0;
    while (std::sscanf(fault, "%%zu,%%zu,%%lf%%n", &at, &i, &x, &read) == 3) {
      if (at >= tfb_first && at < tfb_first + batch) {
        const size_t e = at - tfb_first;
        %(C)s[i] = (float)x;
      }
      fault += read + (fault[read] == ';');
    }
  }
  if (const char* stray = std::getenv("STRAY")) {
    char buffer = 0;
    size_t at = 0;
    double x = 0.0;
    int read = 0;
    while (tfb_first == 0 && std::sscanf(stray, "%%c,%%zu,%%lf%%n", &buffer,
                                         &at, &x, &read) == 3) {
      (buffer == 'A' ? tfb_%(kind)s::d_a : tfb_%(kind)s::d_c)[at] += (float)x;
      stray += read + (stray[read] == ';');
    }
  }
'''

#: How the kernel finds an element of an operand, by its addressing.
ELEMENT = {'strided': '(d_{0} + e * {1})', 'pointer_based': 'd_p_{0}[e]',
           'indexed': '(d_{0} + d_elementIndices[e] * {1})',
           'none': 'd_{0}'}

#: The workloads: the addressing of A and of C.
KINDS = {'strided': ('strided', 'strided'),
         'pointers': ('pointer_based', 'pointer_based'),
         'mixed': ('none', 'pointer_based'),
         'given': ('none', 'strided'),
         'cells': ('strided', 'indexed')}

#: The numbers of A where the description has them, an operator's.
GIVEN = [0.25 * n for n in range(PER)]


def _workload_tu(kind):
    held = [Buffer(name.lower(), name, 'float', PER, addressing,
                   written=name == 'C',
                   host=GIVEN if (kind, name) == ('given', 'A') else None)
            for name, addressing in zip('AC', KINDS[kind])]
    parts = driver_bench.buffer_code(held)
    tables = []
    if 'indexed' in KINDS[kind]:
        tables.append('d_elementIndices')
        for part, extra in zip(parts, driver_bench.indices_code()):
            part.extend(extra)
    body = KERNEL % {'per': PER, 'kind': kind, **{
        b.alias: ELEMENT[b.addressing].format(b.stem, PER) for b in held}}
    return (driver_bench.tu_head('cuda', '')
            + driver_bench.entry_points(
                kind, *parts, [*driver_bench.start_code(kind, held, tables),
                               body], held, kind, 1))


def _numbers(kind, shift=0):
    """C as the kernel leaves it, a row for each element until the numbers
    repeat."""
    def held(name, addressing):
        if (kind, name) == ('given', 'A'):
            return np.array(GIVEN)
        ahead = shift if addressing == 'pointer_based' else 0
        rows = 1 if addressing == 'none' else PERIOD
        values = filled(rows * (PER + ahead), np.float32, name)
        return values.reshape(rows, -1)[:, ahead:].astype(np.float64)
    a, c = (held(*at) for at in zip('AC', KINDS[kind]))
    return c + 2 * a


@pytest.fixture(scope='module')
def program(tmp_path_factory):
    """The driver of the workloads, for the host."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    where = tmp_path_factory.mktemp('compare')
    (where / 'cuda_runtime.h').write_text(RUNTIME)
    (where / 'driver.cpp').write_text(driver_bench.emit_driver(KINDS, 'cuda'))
    for kind in KINDS:
        (where / f'{kind}.cpp').write_text(_workload_tu(kind))
    built = subprocess.run(
        [syntax.compiler(), '-std=c++17', '-O2', '-ffast-math', '-I',
         str(where), str(where / 'driver.cpp'),
         *(str(where / f'{kind}.cpp') for kind in KINDS), '-o',
         str(where / 'driver')], capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stderr
    return where / 'driver'


@pytest.fixture
def compared(program, tmp_path):
    """What the driver prints of `kind` at `batches`, a line of JSON each,
    with `want` for NumPy's numbers of C."""
    def run(kind, batches, want=None, **env):
        want = _numbers(kind) if want is None else want
        (tmp_path / 'C.bin').write_bytes(want.astype('<f8').tobytes())
        ran = subprocess.run(
            [str(program), 'compare', kind, batches, '1', '0', '0'],
            capture_output=True, text=True, timeout=60,
            env={'TFB_EXPECTED': str(tmp_path), **env})
        assert ran.returncode == 0, ran.stderr
        return [json.loads(line) for line in ran.stdout.splitlines()]
    return run


@pytest.mark.parametrize('ctype,dtype', [
    ('float', np.float32), ('double', np.float64), ('bool', np.bool_),
    ('int32_t', np.int32)])
def test_the_fill_is_the_one_numpy_starts_from(ctype, dtype, tmp_path):
    """The same numbers in both languages, over again after the elements
    that have their own, and others for another tensor."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    (tmp_path / 'fill.cpp').write_text(
        '#include <algorithm>\n#include <cstdint>\n#include <cstdio>\n'
        '#include <cstring>\n#include <vector>\n'
        f'static {ctype} h[1000];\nint main() {{\n'
        + driver_bench._fill(ctype, 'h', '(size_t)1000u', '(size_t)300u',
                             'star(0)')
        + f'\n  std::fwrite(h, sizeof({ctype}), 1000, stdout);\n}}\n')
    subprocess.run([syntax.compiler(), '-std=c++17', '-o',
                    str(tmp_path / 'fill'), str(tmp_path / 'fill.cpp')],
                   check=True, timeout=120)
    raw = subprocess.run([str(tmp_path / 'fill')], capture_output=True,
                         check=True, timeout=60).stdout
    once = filled(300, dtype, 'star(0)')
    np.testing.assert_array_equal(np.frombuffer(raw, dtype),
                                  np.resize(once, 1000))
    if np.issubdtype(dtype, np.floating):
        assert 0.5 <= once.min() and once.max() < 1.5
        assert len(np.unique(once)) == 300
        assert not np.isin(filled(300, dtype, 'star(1)')[:20], once[:20]).any()
    else:
        assert 100 < np.count_nonzero(once) < 200


@pytest.mark.parametrize('kind', KINDS)
def test_every_element_of_every_batch_is_compared(compared, kind):
    """A batch the numbers repeat in, one they end in, and one without
    repetition: each its line, and one of the output."""
    lines = compared(kind, '200,61,7')
    assert [line['batch'] for line in lines[::2]] == [200, 61, 7]
    for asked, output in zip(lines[::2], lines[1::2]):
        assert asked['workload'] == kind
        assert output['output'] == 'C'
        assert output['cells'] == asked['batch'] * PER
        assert output['lost'] == 0 and output['off'] < 1e-6
        assert output['largest'] == pytest.approx(_numbers(kind).max())


@pytest.mark.parametrize('kind', KINDS)
def test_a_number_of_one_element_is_found(compared, kind):
    """Behind the elements that NumPy computes, and by its place."""
    _, line = compared(kind, '200', FAULT='130,4,2.5')
    want = _numbers(kind)[130 % PERIOD, 4]
    assert (line['element'], line['slot'], line['found']) == (130, 4, 2.5)
    assert line['expected'] == pytest.approx(want)
    assert line['off'] == pytest.approx(abs(2.5 - want))
    assert line['lost'] == 0
    # The farthest of several, wherever it is.
    _, line = compared(kind, '200', FAULT='3,1,90;130,4,900;150,2,80')
    assert (line['element'], line['slot']) == (130, 4)


def test_a_cell_that_holds_no_number_is_lost(compared):
    """However far another one is off, and with a compiler told that there
    are none (-ffast-math); an infinity is none either."""
    _, line = compared('strided', '200', FAULT='3,1,90;130,4,nan;140,0,inf')
    assert (line['element'], line['slot'], line['found']) == (130, 4, None)
    assert line['lost'] == 2 and line['off'] > 80


def test_a_cell_numpy_says_nothing_of_is_left_out(compared):
    """The padding of an output, which a kernel may write or not."""
    want = _numbers('strided')
    want[:, 4] = np.nan
    _, line = compared('strided', '200', want, FAULT='130,4,nan;131,4,90')
    assert line['cells'] == 200 * (PER - 1)
    assert line['lost'] == 0 and line['off'] < 1e-6


@pytest.mark.parametrize('want,said', [
    (np.zeros((PERIOD, PER - 1)), 'another layout'),
    (np.zeros((PERIOD, PER + 1)), 'another layout'),
    (np.zeros((PERIOD - 1, PER)), 'another layout')])
def test_numbers_of_another_layout_are_no_measure(compared, want, said):
    _, line = compared('strided', '200', want)
    assert said in line['error'] and 'cells' not in line


def test_an_output_without_numbers_says_so(program, tmp_path):
    """As a temporary between two launches has none."""
    ran = subprocess.run([str(program), 'compare', 'strided', '9'],
                         capture_output=True, text=True, timeout=60,
                         env={'TFB_EXPECTED': str(tmp_path)})
    assert "no numbers of NumPy's" in json.loads(
        ran.stdout.splitlines()[1])['error']
    # And where nobody says where they would be, nothing runs.
    assert subprocess.run([str(program), 'compare', 'strided', '9'],
                          capture_output=True, timeout=60,
                          env={}).returncode == 2


@pytest.mark.parametrize('kind', KINDS)
def test_more_elements_than_a_launch_takes(compared, kind):
    """Every one of them is computed once -- twice, and the sum is off --
    as far as whole batches reach."""
    asked, line = compared(kind, '30', TFB_ELEMENTS='100')
    assert asked['elements'] == 90 and line['cells'] == 90 * PER
    assert line['off'] < 1e-6
    _, line = compared(kind, '30', TFB_ELEMENTS='100', FAULT='89,0,9')
    assert line['element'] == 89


#: The elements A has in a batch of 200: a constant one.
A_ELEMENTS = {'strided': 200, 'pointers': 200, 'mixed': 1, 'given': 1,
              'cells': 200}


@pytest.mark.parametrize('kind', KINDS)
def test_what_a_kernel_writes_elsewhere_is_told(compared, kind):
    """Into an input, its first number and its last, and behind the last
    element of either buffer; the numbers of the output are right all the
    same."""
    last = A_ELEMENTS[kind] * PER
    for stray, name, element, slot in (
            ('A,0,1', 'A', 0, 0),
            (f'A,{last - 1},1', 'A', A_ELEMENTS[kind] - 1, PER - 1),
            (f'A,{last + 2},1', 'A', A_ELEMENTS[kind], 2),
            (f'C,{200 * PER},1', 'C', 200, 0),
            (f'C,{201 * PER - 1},1', 'C', 200, PER - 1)):
        lines = compared(kind, '200', STRAY=stray)
        line, = [line for line in lines if 'strays' in line]
        assert line == {'strays': name, 'numbers': 1, 'element': element,
                        'slot': slot}
        output, = [line for line in lines if 'output' in line]
        assert output['cells'] == 200 * PER and output['lost'] == 0
        assert output['off'] < (3 if name == 'A' else 1e-6)


def test_several_of_them_are_counted_and_the_first_is_named(compared):
    """Whatever was written: one that is no number counts as another."""
    end = 200 * PER
    lines = compared('strided', '200',
                     STRAY=f'C,{end + 6},1;C,{end + 3},nan;A,9,1;A,8,1')
    assert [line for line in lines if 'strays' in line] == [
        {'strays': 'A', 'numbers': 2, 'element': 1, 'slot': 1},
        {'strays': 'C', 'numbers': 2, 'element': 200, 'slot': 3}]


@pytest.mark.parametrize('kind', KINDS)
def test_an_element_no_launch_computes_stays_as_it_was(compared, kind):
    """Three launches of 30 elements leave ten of the 100 set up."""
    def strays(place):
        return [line for line in compared(kind, '30', TFB_ELEMENTS='100',
                                          STRAY=f'C,{place},1')
                if 'strays' in line]
    assert strays(90 * PER - 1) == []           # Compared with NumPy's.
    line, = strays(90 * PER)
    assert (line['strays'], line['element'], line['slot']) == ('C', 90, 0)


def test_what_lies_between_the_elements_stays_as_it_was(compared):
    """Ahead of an element in its slab, where the slabs are longer."""
    want = _numbers('pointers', shift=3)
    for slot, told in ((0, True), (2, True), (3, False)):
        lines = compared('pointers', '200', want, TFB_ELEMENT_SHIFT='3',
                         STRAY=f'C,{130 * (PER + 3) + slot},1e-7')
        assert [(line['element'], line['slot']) for line in lines
                if 'strays' in line] == [(130, slot)] * told


def test_elements_at_another_alignment(compared):
    """`TFB_ELEMENT_SHIFT`: each a few numbers into a longer slab."""
    want = _numbers('pointers', shift=3)
    _, line = compared('pointers', '200', want, TFB_ELEMENT_SHIFT='3')
    assert line['cells'] == 200 * PER and line['off'] < 1e-6
    _, line = compared('pointers', '200', want, TFB_ELEMENT_SHIFT='3',
                       FAULT='130,4,2.5')
    assert (line['element'], line['slot'], line['found']) == (130, 4, 2.5)


# ----------------------------------------------------------------------
# NumPy's numbers
# ----------------------------------------------------------------------

def _stars_stored_sparse(description):
    """The description with the matrices of an element stored by their
    entries, in an order that is not the box's."""
    entries = [[r, c] for r in range(9) for c in range(9)
               if (r < 6) != (c < 6)]
    for tensor in description['tensors']:
        if tensor['name'].startswith('star('):
            tensor['storage'] = {'type': 'spp', 'shape': [9, 9],
                                 'entries': entries}
    return description


def _stars_one_after_another(description):
    """The matrices of an element without pointers to them, which nothing
    can shift."""
    for tensor in description['tensors']:
        if tensor['name'].startswith('star('):
            tensor['addressing'] = 'n*N+o&'
    return description


@pytest.mark.parametrize('export,kernel,change', [
    ('elastic-4-s-s1.json', 'gpu_volume', None),
    ('elastic-4-s-s1.json', 'gpu_volume', _stars_stored_sparse),
    ('elastic-4-s-s1.json', 'gpu_volume', _stars_one_after_another),
    ('elastic-3-d-s1.json', 'gpu_derivative', None),
    ('elastic-3-s-s8.json', 'gpu_neighboringFlux[0]', None),
    ('viscoelastic-3-d-s1.json', 'gpu_volumeExt', None)])
@pytest.mark.parametrize('shift', [0, 5])
def test_numpy_starts_from_what_the_driver_fills_in(export, kernel, change,
                                                    shift):
    """For every operand the buffer its numbers make is the one the driver
    fills: a tensor stored whole or by its entries, padded or not, a constant
    the description gives the numbers of or not.  And an output's rows are in
    the order of the buffer the kernel leaves."""
    workload = _workload(export, kernel)
    description = copy.deepcopy(workload.description)
    if change is not None:
        description = change(description)
    want = Expected(description, workload.datatype, shift)
    gen = want.build('sm_80', 'cuda')
    seen = set()
    for op in driver_emit.collect_operands(gen, want.scalars):
        if op.is_scalar:
            continue
        seen.add(op.alias)
        dtype = np.dtype({'float': np.float32, 'double': np.float64}[op.ctype])
        per = op.storage_volume or op.volume
        held = buffers.device_buffer(op, want.before[op.alias],
                                     workload.datatype, PERIOD)
        given = driver_bench.host_values(op)
        if given is not None:
            np.testing.assert_array_equal(held, np.asarray(given, dtype))
            continue
        ahead = shift if op.addressing == 'pointer_based' else 0
        rows = 1 if op.addressing == 'none' else PERIOD
        np.testing.assert_array_equal(
            held, filled(rows * (per + ahead), dtype, op.alias).reshape(
                rows, -1)[:, ahead:].ravel())
        if op.alias in want.written:
            left = buffers.device_buffer(op, want.expected[op.alias],
                                         workload.datatype, PERIOD)
            rows = want.rows(op.alias)
            assert rows.shape == (PERIOD, per)
            named = np.isfinite(rows)
            assert named.any()
            np.testing.assert_allclose(rows[named],
                                       left.reshape(PERIOD, -1)[named],
                                       rtol=1e-6)
    assert want.written <= seen


def test_what_no_operation_names_is_not_compared():
    """The rows a matrix is padded with, of the integrated derivatives."""
    workload = _workload('elastic-3-s-s1.json', 'gpu_derivative')
    want = Expected(workload.description, workload.datatype)
    rows = want.rows('dQ(2)').reshape(PERIOD, 9, -1)
    assert rows.shape[2] == 16                  # One row, padded to 16.
    assert np.isfinite(rows[:, :, 0]).all()
    assert np.isnan(rows[:, :, 1:]).all()


def test_an_output_stored_by_its_entries_is_compared_in_their_order():
    """What the kernel adds to a cell is the same wherever the cell is."""
    workload = _workload('elastic-3-s-s1.json', 'gpu_volume')

    def added(entries=None):
        description = copy.deepcopy(workload.description)
        if entries is not None:
            for t in description['tensors']:
                if t['name'] == 'Q':
                    t['storage'] = {'type': 'spp', 'shape': [16, 9],
                                    'entries': entries}
        rows = Expected(description, workload.datatype).rows('Q')
        return rows - filled(rows.size, np.float32, 'Q').reshape(rows.shape)
    # Every cell but the first, from the last on.
    cells = list(range(1, 16 * 9))[::-1]
    dense, sparse = added(), added([[i % 16, i // 16] for i in cells])
    assert dense.shape == (PERIOD, 16 * 9) and np.nanmax(dense) > 1
    np.testing.assert_allclose(sparse, dense[:, cells], atol=1e-12)


def test_a_condition_holds_for_some_of_the_elements():
    """`A = sqrt(B)` under a condition that no operation reads: NumPy has it
    from the driver's numbers, and leaves the others as they were."""
    recorded = json.loads((
        Path(__file__).parent / 'fixtures' / 'kernels' / 'guards.json'
    ).read_text())['descriptions']['guards_0']
    want = Expected(recorded, Datatype.F64)
    holds = want.before['X'].ravel() == 1
    assert 20 < holds.sum() < 41
    np.testing.assert_array_equal(
        want.expected['A'], np.where(holds[:, None, None],
                                     np.sqrt(want.before['B']),
                                     want.before['A']))


def test_two_outputs_of_one_name_in_the_driver_are_refused(tmp_path):
    want = Expected(_workload('elastic-3-s-s1.json', 'gpu_volume').description,
                    Datatype.F32)
    want.written = {'Q(1)', 'Q_1_'}
    with pytest.raises(ValueError, match='one name'):
        want.write(tmp_path)


def test_a_factor_of_run_time_has_a_number_of_its_own():
    """Each another, none of them 1, and the one the kernel is handed."""
    workload = _workload('elastic-4-s-s1.json', 'gpu_derivativeTaylorExpansion')
    want = Expected(workload.description, workload.datatype)
    assert len(want.scalars) == 4 == len(set(want.scalars.values()))
    assert all(0.25 < value < 0.9 for value in want.scalars.values())
    handed = {op.alias: op.scalar_value for op in driver_emit.collect_operands(
        want.build('sm_80', 'cuda')) if op.is_scalar}
    assert handed.items() <= want.scalars.items() and len(handed) == 4


def test_tensors_of_one_shape_hold_different_numbers():
    """So that a kernel which takes one for the other is off."""
    want = Expected(_workload('elastic-4-s-s1.json', 'gpu_volume').description,
                    Datatype.F32)
    stars = [want.before[f'star({i})'] for i in range(3)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not np.array_equal(stars[i], stars[j])


def test_the_files_are_the_outputs(tmp_path):
    workload = _workload('elastic-3-d-s1.json', 'gpu_derivative')
    want = Expected(workload.description, workload.datatype)
    names = want.write(tmp_path)
    assert names['dQ_1_'] == 'dQ(1)' and set(names.values()) == want.written
    assert {path.stem for path in tmp_path.iterdir()} == set(names)
    np.testing.assert_array_equal(
        np.frombuffer((tmp_path / 'dQ_1_.bin').read_bytes(), '<f8'),
        want.rows('dQ(1)').ravel())


# ----------------------------------------------------------------------
# What the runner makes of it
# ----------------------------------------------------------------------

DEVICE = bench_run.Device(suite.TargetSpec('cuda', 'sm_80'), 'nvidia', 0,
                          'device')
ARGS = SimpleNamespace(check_batch=61, timeout=60.0, elements=0)


def _built(workload, exe, datatype=None, batches=(256, 4096)):
    unit = suite.BuildUnit('t', suite.TargetSpec('cuda', 'sm_80'),
                           datatype or workload.datatype,
                           suite.CONFIGS['baseline'], (workload,), batches)
    record = bench_build.WorkloadBuild(name=workload.name, origin='',
                                       obj=Path('x.o'))
    return unit, bench_build.UnitBuild(unit, exe, [record])


def _line(batch, output='Q', **fields):
    return [{'workload': 'w', 'batch': batch, 'elements': batch},
            {'output': output, 'cells': 90, 'lost': 0, 'off': 1e-6,
             'largest': 2.0, 'element': 3, 'slot': 17, 'expected': 1.0,
             'found': 1.000001, **fields}]


def _verdict(tmp_path, lines, status=0, export='elastic-4-s-s1.json'):
    """What is said of `gpu_volume` where its binary prints `lines`."""
    exe = tmp_path / 'driver'
    (tmp_path / 'said').write_text('\n'.join(map(json.dumps, lines)))
    exe.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/asked\n'
                   f'ls $TFB_EXPECTED >> {tmp_path}/files\n'
                   f'cat {tmp_path}/said\nexit {status}\n')
    exe.chmod(0o755)
    unit, built = _built(_workload(export, 'gpu_volume'), exe)
    verdicts = bench_run.check_units([(unit, built)], DEVICE, ARGS)
    assert list(verdicts) == [(unit.label, 'gpu_volume')]
    return verdicts[unit.label, 'gpu_volume'], (unit, built, verdicts)


def test_a_kernel_that_agrees_is_timed(tmp_path):
    """Asked at the batches it is timed at and at one more, in one run, over
    NumPy's file for its output."""
    verdict, (unit, built, verdicts) = _verdict(
        tmp_path, _line(61) + _line(256, off=2e-5) + _line(4096))
    assert verdict == {'failed': False, 'check': 'agrees with NumPy',
                       'deviation': 1e-5, 'checked': [61, 256, 4096]}
    assert (tmp_path / 'asked').read_text().split()[:3] == [
        'compare', 'gpu_volume', '61,256,4096']
    assert (tmp_path / 'files').read_text().split() == ['Q.bin']
    rows = bench_run.measure(built, DEVICE, list(unit.workloads), ARGS,
                             verdicts)
    assert [row['batch'] for row in rows] == [256, 4096]
    assert all(row['check'] == 'agrees with NumPy'
               and row['deviation'] == 1e-5 for row in rows)
    assert bench_run.summary(verdicts) == {
        'kernels': 1, 'right': 1, 'deviation': 1e-5, 'wrong': {}, 'left': {}}


@pytest.mark.parametrize('lines,said,deviation', [
    # Off at one of the batches, and at two.
    (_line(61) + _line(256) + _line(4096, off=0.5, found=0.5),
     r'Q at 4096 elements: 2\.5e-01 of its largest number off, element 3, '
     r'number 17: 0\.5 for 1\.0$', 0.25),
    (_line(61) + _line(256, off=1.0) + _line(4096, off=0.5),
     r'Q at 256 elements: .* \(and 1 more\)$', 0.5),
    # No number where there should be one, whatever the rest is.
    (_line(61) + _line(256, lost=2, found=None) + _line(4096),
     r'Q at 256 elements: 2 of 90 are no numbers, .*None for 1\.0$', None),
    # A difference beyond every number.
    (_line(61) + _line(256, off=None) + _line(4096), 'Q at 256', None),
    # An output that is all zeros, and is not.
    (_line(61, largest=0.0, off=1e-30) + _line(256) + _line(4096),
     'Q at 61', None),
    # A batch the driver says nothing of, an output it does not know.
    (_line(61) + _line(256), 'Q at 4096 elements: not an output', 1e-6 / 2),
    (_line(61) + _line(256) + _line(4096, output='X'),
     'Q at 4096 elements: not an output', 1e-6 / 2),
    (_line(61) + _line(256) + [{'batch': 4096}, {
        'output': 'Q', 'error': 'no numbers'}],
     'Q at 4096 elements: no numbers', 1e-6 / 2)])
def test_a_kernel_that_differs_is_not(tmp_path, lines, said, deviation):
    verdict, (unit, built, verdicts) = _verdict(tmp_path, lines)
    assert verdict['failed']
    assert re.search(f'^differs from NumPy: {said}', verdict['check'])
    assert verdict['deviation'] == deviation
    row, = bench_run.measure(built, DEVICE, list(unit.workloads), ARGS,
                             verdicts)
    assert row['error'] == verdict['check'] and 'batch' not in row
    summary = bench_run.summary(verdicts)
    assert summary['right'] == 0 and summary['deviation'] is None
    assert summary['wrong'] == {f'{unit.label}: gpu_volume': verdict['check']}


def test_a_kernel_that_writes_elsewhere_is_not(tmp_path):
    """Its outputs may be right; an input is named as the driver does."""
    stray = {'strays': 'star_0_', 'numbers': 6, 'element': 256, 'slot': 1}
    verdict, _ = _verdict(tmp_path, _line(61) + _line(256) + [stray]
                          + _line(4096) + [{**stray, 'strays': 'Q'}])
    assert verdict['failed'] and verdict['deviation'] == 5e-7
    assert verdict['check'] == (
        'differs from NumPy: star_0_ at 256 elements: 6 written that the '
        'kernel has no business with, the first in element 256, number 1 '
        '(and 1 more)')


def test_an_output_numpy_has_no_number_for_is_not_checked(tmp_path):
    """At any of the batches: nothing of it was looked at."""
    empty = {'cells': 0, 'off': 0.0, 'largest': 0.0}
    verdict, (unit, _, verdicts) = _verdict(
        tmp_path, _line(61) + _line(256, **empty) + _line(4096))
    assert verdict == {'failed': False, 'check': (
        'not checked (NumPy has no number for Q)')}
    summary = bench_run.summary(verdicts)
    assert summary['right'] == 0 and not summary['wrong']
    assert summary['left'] == {f'{unit.label}: gpu_volume': verdict['check']}


def test_a_program_that_dies_has_no_verdict_but_a_failure(tmp_path):
    verdict, _ = _verdict(tmp_path, _line(61) + _line(256) + _line(4096),
                          status=3)
    assert verdict['failed'] and verdict['check'].startswith(
        'check failed: exit 3')


@pytest.mark.parametrize('export,off,failed', [
    ('elastic-4-s-s1.json', 1.9e-4, False),
    ('elastic-4-s-s1.json', 2.1e-4, True),
    ('elastic-4-d-s1.json', 1.9e-11, False),
    ('elastic-4-d-s1.json', 2.1e-11, True)])
def test_a_precision_has_its_rounding(tmp_path, export, off, failed):
    """A share of the output's largest number, which is 2 here."""
    verdict, _ = _verdict(tmp_path, _line(61, off=off) + _line(256, off=0.0)
                          + _line(4096, off=0.0), export=export)
    assert verdict['failed'] is failed


def test_a_suite_checks_unless_it_says_otherwise(tmp_path):
    for name, line, checked in (('a', '', True), ('b', 'CHECK = False', False)):
        path = tmp_path / f'{name}.py'
        path.write_text(f'from suite import from_dump\nNAME = "{name}"\n'
                        f'{line}\ndef workloads():\n'
                        f'    return list(from_dump({str(DATA)!r} + '
                        f'"/elastic-3-s-s1.json"))[:1]\n')
        assert suite.load(path).check is checked


def test_the_elements_lie_in_order_and_are_as_many_as_timed(tmp_path,
                                                            monkeypatch):
    """A pointer table in another order leaves an operand without one where
    it was; and what walks through more elements than a launch takes is
    checked that way."""
    exe = tmp_path / 'driver'
    exe.write_text(f'#!/bin/sh\necho "[$TFB_ELEMENT_ORDER] [$TFB_ELEMENTS]" '
                   f'>> {tmp_path}/seen\nexit 1\n')
    exe.chmod(0o755)
    monkeypatch.setenv('TFB_ELEMENT_ORDER', 'shuffled')
    monkeypatch.delenv('TFB_ELEMENTS', raising=False)
    built = _built(_workload('elastic-4-s-s1.json', 'gpu_volume'), exe)
    for elements in (0, 1000):
        bench_run.check_units([built], DEVICE, SimpleNamespace(
            check_batch=61, timeout=60.0, elements=elements))
    assert (tmp_path / 'seen').read_text() == '[] []\n[] [1000]\n'


def test_the_evaluation_says_what_was_wrong(tmp_path):
    """Of every run that checked, by its directory."""
    said = {'kernels': 2, 'right': 1, 'deviation': 1e-7,
            'wrong': {'u: gpu_volume': 'differs from NumPy: Q'}, 'left': {}}
    for where, checked in (('runs/a', said), ('split/a', None),
                           ('build/a', False)):
        (tmp_path / where).mkdir(parents=True)
        (tmp_path / where / 'bench.json').write_text(
            json.dumps({'run': {'checked': checked}}))
    assert bench_evaluate.checked(tmp_path) == {'runs/a': said}
    assert '1 of 2 kernels agree with NumPy' in bench_run.say_checked(said)
    assert '1 did not pass' in bench_run.say_checked(said)


# ----------------------------------------------------------------------
# On the hardware
# ----------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize('export,kernel', [
    ('elastic-4-s-s1.json', 'gpu_volume'),
    ('elastic-3-d-s1.json', 'gpu_derivative'),
    ('elastic-4-s-s1.json', 'gpu_derivativeTaylorExpansion')])
def test_gpu_a_kernel_agrees_and_a_changed_one_does_not(export, kernel,
                                                        tmp_path):
    """The binary of the benchmark, on the GPU present: it agrees with the
    description it was built from, at every batch, and not with one in which
    two of its operands have changed places."""
    gpu = machine.nvidia()
    machine.nvcc(gpu.arch)
    workload = _workload(export, kernel)

    def unit(description):
        return suite.BuildUnit(
            't', suite.TargetSpec('cuda', gpu.arch), workload.datatype,
            suite.CONFIGS['baseline'],
            (dataclasses.replace(workload, description=description),),
            (1024, 20011))
    asked = unit(workload.description)
    built = bench_build.build(asked, cache=tmp_path, jobs=2)
    assert built.usable, built.error or built.workloads[0].error
    device = bench_run.Device(asked.target, 'nvidia', gpu.gpu.index, gpu.arch)

    def verdict(of, elements=0):
        args = SimpleNamespace(check_batch=61, timeout=120.0,
                               elements=elements)
        said, = bench_run.check_units([(of, built)], device, args).values()
        return said['check']
    assert verdict(asked) == 'agrees with NumPy'
    assert verdict(asked, elements=30000) == 'agrees with NumPy'

    one, other = (('power(1)', 'power(2)') if 'Taylor' in kernel
                  else ('star(0)', 'star(1)'))
    text = json.dumps(workload.description)
    for old, new in ((one, '@'), (other, one), ('@', other)):
        text = text.replace(f'"{old}"', f'"{new}"')
    assert verdict(unit(json.loads(text))).startswith('differs from NumPy')

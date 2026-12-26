# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Launches that share the device: a run's launches sent to several streams in
turn (`TFB_STREAMS` of `harness.driver_bench`, `run.py --streams`).

What has to hold for that to time a kernel as launches of a solver find it:
as many launches in flight as were asked for, no two of them over the same
elements; the clock stopped once all of them are through; the outputs still
those NumPy is asked for; and a run that says so, wherever its times go.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import driver_bench, syntax

BENCH = Path(__file__).resolve().parent.parent / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import compare as bench_compare  # noqa: E402
import evaluate as bench_evaluate  # noqa: E402
import run as bench_run  # noqa: E402

# ----------------------------------------------------------------------
# Which launch goes where
# ----------------------------------------------------------------------

#: A runtime that numbers its streams and says which of them is waited for,
#: and a workload that says what is asked of it: `s` the elements set up,
#: `first+batch@stream` a launch, `w` a wait, `d` a stream destroyed.  The
#: launch whose number `$FAILS` gives, counted from 0, is one the device
#: faults in; those after it do nothing.
RUNTIME = r'''
#pragma once
#include <cstdio>
typedef long cudaStream_t; typedef int cudaEvent_t;
enum { cudaSuccess, cudaErrorIllegalAddress = 700 };
extern "C" int launches_left();
inline int cudaPeekAtLastError() {
  return launches_left() < 0 ? cudaErrorIllegalAddress : cudaSuccess;
}
inline const char* cudaGetErrorName(int) { return "cudaErrorIllegalAddress"; }
inline int cudaSetDevice(int) { return 0; }
inline int cudaStreamCreate(long* s) {
  static long last = 0;
  *s = ++last;
  return 0;
}
inline int cudaStreamDestroy(long s) {
  return std::fprintf(stderr, "d%ld ", s);
}
inline int cudaStreamSynchronize(long s) {
  return std::fprintf(stderr, "w%ld ", s);
}
inline int cudaEventCreate(int*) { return 0; }
inline int cudaEventDestroy(int) { return 0; }
inline int cudaEventRecord(int, long) { return 0; }
inline int cudaEventSynchronize(int) { return 0; }
inline int cudaEventElapsedTime(float* ms, int, int) { *ms = 1.0f; return 0; }
'''
WORKLOAD = r'''
#include <cstddef>
#include <cstdio>
#include <cstdlib>
static size_t at = 0;
static const char* fails = std::getenv("FAILS");
static int left = fails ? std::atoi(fails) : 1 << 30;
extern "C" int launches_left() { return left; }
extern "C" void tfb_setup_w(size_t n) { std::fprintf(stderr, "s%zu ", n); }
extern "C" void tfb_start_w(size_t first) { at = first; }
extern "C" void tfb_launch_w(void* stream, size_t n) {
  --left;
  std::fprintf(stderr, "%zu+%zu@%ld ", at, n, (long)stream);
}
extern "C" void tfb_teardown_w() {}
extern "C" const char* tfb_symbol_w() { return "w"; }
extern "C" double tfb_checksum_w(size_t, double*) { return 0.0; }
extern "C" void tfb_compare_w(size_t, size_t, const char*) {}
extern "C" unsigned tfb_launches_w() { return 1u; }
'''


@pytest.fixture(scope='module')
def driver(tmp_path_factory):
    """The driver of one workload, compiled for the host: what a run prints
    and what it asks of the runtime and the workload."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    where = tmp_path_factory.mktemp('streams')
    (where / 'cuda_runtime.h').write_text(RUNTIME)
    (where / 'driver.cpp').write_text(driver_bench.emit_driver(['w'], 'cuda'))
    (where / 'w.cpp').write_text(WORKLOAD)
    built = subprocess.run(
        [syntax.compiler(), '-std=c++17', '-I', str(where),
         str(where / 'driver.cpp'), str(where / 'w.cpp'), '-o',
         str(where / 'driver')], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr

    def run(mode, batch, iters, warmup, ends=0, **env):
        ran = subprocess.run(
            [str(where / 'driver'), mode, 'w', str(batch), str(iters),
             str(warmup), '0'], capture_output=True, text=True, timeout=60,
            env=env)
        assert ran.returncode == ends, ran.stderr
        return ran.stdout, ran.stderr.split()
    return run


@pytest.mark.parametrize('mode,iters,warmup', [
    ('time', 4, 2), ('profile', 4, 2), ('check', 1, 0), ('compare', 1, 0)])
def test_a_launch_that_failed_is_no_measurement(driver, mode, iters, warmup):
    """Behind a fault every launch returns at once: the run says what the
    device says and ends as one that failed, with nothing printed that could
    be taken for its result -- whichever of its launches it was, the clock's
    own too."""
    count = {'time': warmup + 2 * iters, 'profile': warmup + iters}.get(mode, 1)
    for number in range(count):
        out, said = driver(mode, 3, iters, warmup, ends=4, FAILS=str(number),
                           TFB_EXPECTED='.')
        assert out == ''
        assert ' '.join(said).endswith(
            'w at 3 elements: the device says cudaErrorIllegalAddress')
    out, _ = driver(mode, 3, iters, warmup, FAILS=str(count),
                    TFB_EXPECTED='.')
    assert bool(out) is (mode != 'profile')


def test_the_launches_take_the_streams_in_turn(driver):
    """Each over the next batch, with as many set up as launches run at once;
    the warm-up's are through before the others start, and all of those
    before the run ends."""
    _, asked = driver('profile', 3, 5, 2, TFB_STREAMS='3')
    assert asked == ['s9', '0+3@1', '3+3@2', 'w1', 'w2', 'w3',
                     '6+3@3', '0+3@1', '3+3@2', '6+3@3', '0+3@1',
                     'w1', 'w2', 'w3', 'd1', 'd2', 'd3']


@pytest.mark.parametrize('elements,setup,starts', [
    ('12', 12, (0, 3, 6, 9, 0, 3, 6, 9)),
    ('17', 17, (0, 3, 6, 9, 0, 3, 6, 9)),       # No batch a stream left.
    ('4', 6, (0, 3, 0, 3, 0, 3, 0, 3))])        # Never fewer than those.
def test_no_two_streams_take_the_same_elements(driver, elements, setup,
                                               starts):
    """Walking through more elements than run at once, a stream comes back to
    its own: another one's launch over them might still be running."""
    _, asked = driver('profile', 3, 8, 0, TFB_STREAMS='2',
                      TFB_ELEMENTS=elements)
    launches = [word for word in asked if '@' in word]
    assert asked[0] == f's{setup}'
    assert launches == [f'{at}+3@{n % 2 + 1}' for n, at in enumerate(starts)]


@pytest.mark.parametrize('asked', [{}, {'TFB_STREAMS': '1'},
                                   {'TFB_STREAMS': '0'}])
def test_one_stream_unless_more_are_asked_for(driver, asked):
    out, seen = driver('time', 3, 2, 1, **asked)
    line = json.loads(out)
    assert line['streams'] == 1 and line['event_ns'] == 1e6
    assert {word for word in seen if '@' in word} == {'0+3@1'}
    assert [word for word in seen if word[0] == 'd'] == ['d1']


def test_a_timing_of_several_has_the_wall_clock_alone(driver):
    """The device clock takes one launch at a time, which is none of launches
    that run at once."""
    out, asked = driver('time', 3, 4, 2, TFB_STREAMS='2')
    line = json.loads(out)
    assert line['streams'] == 2 and line['elements'] == 6
    assert line['wall_ns'] > 0 and line['event_ns'] is None
    assert sum('@' in word for word in asked) == 6


@pytest.mark.parametrize('mode', ['check', 'compare'])
def test_the_outputs_are_those_of_one_stream(driver, mode):
    """What a kernel computes is held against NumPy's numbers, or summed,
    over the elements of a batch."""
    _, asked = driver(mode, 3, 1, 0, TFB_STREAMS='4', TFB_EXPECTED='.')
    assert asked[:3] == ['s3', '0+3@1', 'w1']
    assert asked[-1] == 'd1'


# ----------------------------------------------------------------------
# Asking for it, and saying so
# ----------------------------------------------------------------------

def test_the_runner_hands_the_streams_to_the_binary(monkeypatch):
    """And leaves the variable alone where it is asked for nothing."""
    seen = []

    def ran(command, env, **_):
        seen.append((env.get('TFB_ELEMENTS'), env.get('TFB_STREAMS')))
        return SimpleNamespace(returncode=0, stdout='{"wall_ns": 1.0}',
                               stderr='')
    monkeypatch.setattr(bench_run.subprocess, 'run', ran)
    for name in ('TFB_ELEMENTS', 'TFB_STREAMS'):
        monkeypatch.delenv(name, raising=False)
    device = SimpleNamespace(vendor='nvidia', index=0)
    args = (Path('w'), 'w', 64, 1, 0, device, 1.0)
    bench_run.run_binary(*args)
    bench_run.run_binary(*args, streams=3)
    bench_run.run_binary(*args, 4096, 2)
    monkeypatch.setenv('TFB_STREAMS', '5')
    bench_run.run_binary(*args)
    assert seen == [(None, None), (None, '3'), ('4096', '2'), (None, '5')]


def test_a_run_times_its_launches_as_asked_and_says_so(monkeypatch):
    """Every pass of the timing on the streams and over the elements asked
    for, and the run's file names both; one stream is no news."""
    seen = []

    def binary(exe, workload, batch, iters, warmup, device, timeout,
               elements=0, streams=0):
        seen.append((elements, streams))
        return {'wall_ns': 640.0, 'event_ns': None}
    monkeypatch.setattr(bench_run, 'run_binary', binary)
    args = SimpleNamespace(iters=10, warmup=2, repeat=2, timeout=1.0,
                           verbose=False, elements=4096, streams=3)
    row = {'batch': 64, '_run': (Path('w'), 'w', 64, None),
           '_cost': SimpleNamespace(flops=1280, bytes=0)}
    bench_run.time_rows([row], args)
    assert seen == [(4096, 3)] * 2
    assert row['ns_per_element'] == 10.0 and row['rate_clock'] == 'wall'
    said = bench_run.launches_said(args)
    assert (said['elements'], said['streams'], said['repeat']) == (4096, 3, 2)
    args.elements, args.streams = 0, 1
    said = bench_run.launches_said(args)
    assert said['elements'] is None and said['streams'] is None


def test_the_evaluation_hands_them_to_the_runner():
    args = SimpleNamespace(repeat=3, iters=200, backend='cuda', arch=None,
                           elements=0, streams=0)
    command = bench_evaluate.bench_command(Path('s.py'), Path('out'), args)
    assert '--streams' not in command
    args.streams = 3
    command = bench_evaluate.bench_command(Path('s.py'), Path('out'), args)
    assert command[command.index('--streams') + 1] == '3'


def _run_of(where, name, ns, **said):
    """A run's results with what it `said` of its launches."""
    (where / name).mkdir()
    row = {'workload': 'k', 'config': 'baseline', 'arch': 'sm_90',
           'backend': 'cuda', 'batch': 4096, 'datatype': 'F32',
           'event_ns': None, 'wall_ns': ns}
    (where / name / 'bench.json').write_text(json.dumps(
        {'run': said, 'results': [row]}))


def test_launches_that_share_the_device_are_a_configuration_of_their_own(
        tmp_path):
    """Beside runs of one launch at a time, and with the elements they walk
    through where the runs differ in both; alone they need no telling
    apart."""
    _run_of(tmp_path, 'elastic-4-s-s1', 80.0)
    _run_of(tmp_path, 'elastic-4-s-s1-three', 100.0, streams=3)
    _run_of(tmp_path, 'elastic-4-s-s1-both', 120.0, streams=3,
            elements=65536)
    got = bench_compare.collect([tmp_path])
    assert sorted((p.config, p.row['wall_ns']) for p in got.points) == [
        ('baseline', 80.0), ('baseline, 3 streams', 100.0),
        ('baseline, 65536 elements, 3 streams', 120.0)]
    alone = bench_compare.collect([tmp_path / 'elastic-4-s-s1-three'])
    assert alone.configs == ['baseline']

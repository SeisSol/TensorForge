# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Launches that walk through more elements than one of them takes
(`TFB_ELEMENTS` of `harness.driver_bench`, `run.py --elements`).

A launch that takes the same elements as the one before finds them in the
cache; one that takes others does not.  What has to hold for the second to be
a measurement of the same kernel: every launch gets a batch of elements that
were set up, each its own; the names a launch reads by point at them, whatever
an operand's addressing; and a run says how many there were.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import driver_bench, machine, syntax
from harness.driver_emit import collect_operands
from tensorforge import toolchain
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator

BENCH = Path(__file__).resolve().parent.parent / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import evaluate as bench_evaluate  # noqa: E402
import run as bench_run  # noqa: E402

#: The operands of `C = A @ B` by how each is addressed.
KINDS = {'strided': (Addressing.STRIDED,) * 3,
         'pointers': (Addressing.PTR_BASED,) * 3,
         'mixed': (Addressing.NONE, Addressing.PTR_BASED, Addressing.STRIDED),
         'cells': (Addressing.INDEXED, Addressing.STRIDED, Addressing.INDEXED),
         'pointers-by-cells': (Addressing.INDEXED_POINTER,
                               Addressing.PTR_BASED, Addressing.STRIDED)}


def _product(kinds, arch='sm_80', attrs=None):
    """The kernel of `C = A @ B`, 9 by 9 each, and what `kernel_info` calls
    its operands."""
    box = BoundingBox([0, 0], [9, 9])
    a, b, c = (SubTensor(Tensor([9, 9], kind, box, alias=name,
                                datatype=Datatype.F32))
               for name, kind in zip('ABC', kinds))
    gen = Generator([GemmDescr(False, False, a, b, c, alpha=1.0, beta=0.0)],
                    Context(arch=arch, backend='cuda', fp_type=Datatype.F32),
                    attrs=attrs)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen, {op.alias: op.kernel_name for op in collect_operands(gen)
                 if not op.is_scalar}


def _launch(tu, tag):
    """The body of `tfb_launch_<tag>`."""
    return re.search(rf'void tfb_launch_{tag}\(void\* stream, size_t batch\)'
                     r' \{\n(.*?)\n\}\n', tu, re.S).group(1)


# ----------------------------------------------------------------------
# What a launch reads by
# ----------------------------------------------------------------------

@pytest.mark.parametrize('kind', KINDS)
def test_a_launch_reads_from_the_element_it_starts_at(kind):
    """A strided operand's data and a pointer table move to it, the operator
    of all elements and the cells of an index list stay, the list moves."""
    gen, names = _product(KINDS[kind])
    tu = driver_bench.emit_workload_tu(gen, 'cuda', 'w', '')
    opening = [line.strip() for line in _launch(tu, 'w').splitlines()
               if line.strip().startswith('auto* const')]
    want = []
    for alias, how in zip('ABC', KINDS[kind]):
        if how is Addressing.STRIDED:
            want.append(f'auto* const d_{names[alias]} = '
                        f'tfb_w::d_{names[alias]} + tfb_first * (size_t)81u;')
        elif how is Addressing.PTR_BASED:
            want.append(f'auto* const d_p_{names[alias]} = '
                        f'tfb_w::d_p_{names[alias]} + tfb_first;')
    if any(how in (Addressing.INDEXED, Addressing.INDEXED_POINTER)
           for how in KINDS[kind]):
        want.append('auto* const d_elementIndices = tfb_w::d_elementIndices '
                    '+ tfb_first;')
    assert sorted(opening) == sorted(want)


def test_the_flags_move_with_the_elements():
    """A kernel that takes flags reads its element's own."""
    gen, _ = _product(KINDS['strided'], attrs={'flags': True})
    tu = driver_bench.emit_workload_tu(gen, 'cuda', 'w', '')
    assert 'auto* const d_flags = tfb_w::d_flags + tfb_first;' in _launch(
        tu, 'w')


def test_the_launches_of_a_sequence_start_at_the_same_element():
    """A kernel cut into launches names the element once, ahead of them."""
    gens = [_product(KINDS['mixed'])[0] for _ in range(2)]
    tu, _ = driver_bench.emit_sequence_tu(gens, 'cuda', 'w', '')
    body = _launch(tu, 'w')
    assert body.count('tfb_first') == 2             # B's table, and C.
    assert body.rindex('tfb_first') < body.index('launcher_')


# ----------------------------------------------------------------------
# Which elements the launches of a run take
# ----------------------------------------------------------------------

#: A runtime in which nothing happens, and a workload that says what is asked
#: of it.
RUNTIME = r'''
#pragma once
typedef int cudaStream_t; typedef int cudaEvent_t;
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
WORKLOAD = r'''
#include <cstddef>
#include <cstdio>
static size_t at = 0;
extern "C" void tfb_setup_w(size_t n) { std::fprintf(stderr, "s%zu ", n); }
extern "C" void tfb_start_w(size_t first) { at = first; }
extern "C" void tfb_launch_w(void*, size_t n) {
  std::fprintf(stderr, "%zu+%zu ", at, n);
}
extern "C" void tfb_teardown_w() {}
extern "C" const char* tfb_symbol_w() { return "w"; }
extern "C" double tfb_checksum_w(size_t, double*) { return 0.0; }
extern "C" void tfb_compare_w(size_t, size_t, const char*) {}
extern "C" unsigned tfb_launches_w() { return 1u; }
'''


@pytest.fixture(scope='module')
def driver(tmp_path_factory):
    """The driver of one workload, compiled for the host."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    where = tmp_path_factory.mktemp('walk')
    (where / 'cuda_runtime.h').write_text(RUNTIME)
    (where / 'driver.cpp').write_text(driver_bench.emit_driver(['w'], 'cuda'))
    (where / 'w.cpp').write_text(WORKLOAD)
    built = subprocess.run(
        [syntax.compiler(), '-std=c++17', '-I', str(where),
         str(where / 'driver.cpp'), str(where / 'w.cpp'), '-o',
         str(where / 'driver')], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr

    def run(mode, batch, iters, warmup, **env):
        ran = subprocess.run(
            [str(where / 'driver'), mode, 'w', str(batch), str(iters),
             str(warmup), '0'], capture_output=True, text=True, timeout=60,
            env=env)
        assert ran.returncode == 0, ran.stderr
        return ran.stdout, ran.stderr.split()
    return run


@pytest.mark.parametrize('elements,setup,starts', [
    (None, 3, (0, 0, 0, 0, 0, 0)),      # The same ones, as ever.
    ('2', 3, (0, 0, 0, 0, 0, 0)),       # Never fewer than a launch takes.
    ('10', 10, (0, 3, 6, 0, 3, 6)),     # The tenth is left alone.
    ('12', 12, (0, 3, 6, 9, 0, 3))])    # Up to the last.
def test_each_launch_takes_the_next_of_the_elements(driver, elements, setup,
                                                    starts):
    """The warm-up's launches among them."""
    env = {} if elements is None else {'TFB_ELEMENTS': elements}
    _, asked = driver('profile', 3, 4, 2, **env)
    assert asked == [f's{setup}'] + [f'{at}+3' for at in starts]


def test_a_timing_says_how_many_elements_there_were(driver):
    """The launches of both clocks go on where the ones before stopped."""
    out, asked = driver('time', 3, 2, 1, TFB_ELEMENTS='18')
    assert json.loads(out)['elements'] == 18
    assert asked == ['s18'] + [f'{at}+3' for at in (0, 3, 6, 9, 12)]
    assert json.loads(driver('time', 3, 2, 1)[0])['elements'] == 3


def test_a_check_takes_the_batch_alone(driver):
    """Its checksum is over all that was set up."""
    assert driver('check', 3, 1, 0, TFB_ELEMENTS='18')[1] == ['s3', '0+3']


# ----------------------------------------------------------------------
# Asking for it
# ----------------------------------------------------------------------

def test_the_runner_hands_the_elements_to_the_binary(monkeypatch):
    """And leaves the variable alone where it is asked for nothing: whoever
    set it meant the binary."""
    seen = []

    def ran(command, env, **_):
        seen.append(env.get('TFB_ELEMENTS'))
        return SimpleNamespace(returncode=0, stdout='{"wall_ns": 1.0}',
                               stderr='')
    monkeypatch.setattr(bench_run.subprocess, 'run', ran)
    device = SimpleNamespace(vendor='nvidia', index=0)
    monkeypatch.delenv('TFB_ELEMENTS', raising=False)
    bench_run.run_binary(Path('w'), 'w', 64, 1, 0, device, 1.0)
    bench_run.run_binary(Path('w'), 'w', 64, 1, 0, device, 1.0, 4096)
    monkeypatch.setenv('TFB_ELEMENTS', '512')
    bench_run.run_binary(Path('w'), 'w', 64, 1, 0, device, 1.0)
    assert seen == [None, '4096', '512']


def test_the_evaluation_hands_them_to_the_runner():
    args = SimpleNamespace(repeat=3, iters=200, backend='cuda', arch=None,
                           elements=0, streams=0)
    command = bench_evaluate.bench_command(Path('s.py'), Path('out'), args)
    assert '--elements' not in command
    args.elements = 262144
    command = bench_evaluate.bench_command(Path('s.py'), Path('out'), args)
    assert command[command.index('--elements') + 1] == '262144'


# ----------------------------------------------------------------------
# On the hardware
# ----------------------------------------------------------------------

#: `argv[1]` elements set up, a launch of `argv[2]` from each of the others
#: on, and the outputs dumped (`$TFB_DUMP`).
MAIN = r'''
#include <cstdlib>
#include <cuda_runtime.h>
extern "C" void tfb_setup_w(size_t);
extern "C" void tfb_start_w(size_t);
extern "C" void tfb_launch_w(void*, size_t);
extern "C" double tfb_checksum_w(size_t, double*);
int main(int argc, char** argv) {
  const size_t elements = std::strtoull(argv[1], nullptr, 10);
  const size_t batch = std::strtoull(argv[2], nullptr, 10);
  cudaStream_t stream;
  if (cudaStreamCreate(&stream) != cudaSuccess) return 1;
  tfb_setup_w(elements);
  for (int i = 3; i < argc; ++i) {
    tfb_start_w(std::strtoull(argv[i], nullptr, 10));
    tfb_launch_w((void*)stream, batch);
  }
  cudaStreamSynchronize(stream);
  double magnitude = 0.0;
  tfb_checksum_w(elements, &magnitude);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
'''


@pytest.mark.gpu
@pytest.mark.parametrize('kind', KINDS)
def test_gpu_a_launch_computes_the_elements_it_starts_at(kind, tmp_path):
    """On the GPU present: of 4000 elements, launches of 1000 from the third
    and from the first thousand on compute those as one launch over all does,
    and leave the others as they were set up."""
    gpu = machine.nvidia()
    cuda = toolchain.COMPILERS['cuda']
    gen, names = _product(KINDS[kind], arch=gpu.arch)
    headers = list(gen._context.target.headers()) + list(
        gen.get_helper_headers())
    (tmp_path / 'w.cu').write_text(driver_bench.emit_workload_tu(
        gen, 'cuda', 'w', '\n'.join(f'#include "{h}"' for h in headers)))
    (tmp_path / 'main.cu').write_text(MAIN)
    built = subprocess.run(
        [machine.nvcc(gpu.arch), *cuda.language_flags(), '-O3', '-DNDEBUG',
         *cuda.target_flags(gpu.arch), '-I', toolchain.include_dir(),
         str(tmp_path / 'w.cu'), str(tmp_path / 'main.cu'),
         str(Path(toolchain.include_dir()) / cuda.aux), '-o',
         str(tmp_path / 'w')], capture_output=True, text=True, timeout=600)
    assert built.returncode == 0, built.stderr[-3000:]

    def output(label, *argv):
        dump = tmp_path / label
        dump.mkdir()
        ran = gpu.run(tmp_path / 'w', *argv, timeout=120, TFB_DUMP=str(dump))
        assert ran.returncode == 0, ran.stderr[-2000:]
        raw = (dump / f'{names["C"]}.bin').read_bytes()
        return np.frombuffer(raw, np.float32).reshape(4000, 81)
    untouched, whole = output('none', 4000, 4000), output('all', 4000, 4000, 0)
    parts = output('parts', 4000, 1000, 2000, 0)
    done = np.zeros(4000, bool)
    done[0:1000] = done[2000:3000] = True
    assert not np.array_equal(untouched, whole)
    np.testing.assert_array_equal(parts[done], whole[done])
    np.testing.assert_array_equal(parts[~done], untouched[~done])

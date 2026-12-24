# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a test is told of the machine it runs on (`harness.machine`).

A wrong answer there is a silent one: a test skipped that could have run, on
every machine at once, or one that takes a device somebody else works on.  So
the answers are asked of machines made up here: compilers that are scripts,
and a list of devices.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

import conftest
from harness import machine
from harness.gpu_detect import DetectedGPU
from tensorforge import toolchain
from test_known_failures import session


@pytest.fixture
def asked_by(monkeypatch):
    """Makes the caller of `machine` a test with these markers."""
    def ask(*markers):
        monkeypatch.setattr(machine, 'asking', SimpleNamespace(
            nodeid='test_x.py::test_x',
            get_closest_marker=lambda name: name if name in markers else None))
    return ask


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """Puts a script in the place of a compiler."""
    def put(backend, script):
        path = tmp_path / backend
        path.write_text(f'#!/bin/sh\n{script}\n')
        path.chmod(0o755)
        monkeypatch.setenv(toolchain.COMPILERS[backend].env[0], str(path))
        return str(path)
    return put


@contextlib.contextmanager
def served():
    """Where an answer is expected: a skip would be this test's own, and say
    nothing."""
    try:
        yield
    except pytest.skip.Exception as skipped:
        pytest.fail(f'skipped: {skipped}')


def _nvcc(release, *targets, preprocesses=':'):
    """An nvcc as far as it says what it is and what it builds, and what it
    does with a `$source` to preprocess."""
    return f'''case "$1" in
  --version) echo "Cuda compilation tools, release {release}, V{release}.9" ;;
  --list-gpu-code) echo "{' '.join(targets)}" ;;
  -E) for source; do :; done; {preprocesses} ;;
esac'''


@pytest.mark.parametrize('ask,marker', [
    (lambda: machine.compiler('cuda'), 'toolchain'),
    (lambda: machine.nvcc('sm_86'), 'toolchain'),
    (lambda: machine.program('cuobjdump'), 'toolchain'),
    (lambda: machine.amd_clang(), 'toolchain'),
    (lambda: machine.nvidia(), 'gpu'),
    (lambda: machine.amd(), 'gpu'),
], ids=['compiler', 'nvcc', 'program', 'clang', 'nvidia', 'amd'])
def test_who_asks_without_its_marker_fails(asked_by, monkeypatch, ask, marker):
    """Fails, also here where there is nothing to hand out: skipped, the
    missing marker would show on no machine that lacks what is asked for."""
    monkeypatch.setenv('TF_NVCC', '/nonexistent/nvcc')
    asked_by('slow')
    with pytest.raises(pytest.fail.Exception, match=f'`pytest.mark.{marker}`'):
        ask()


_ASKING = '''
import pytest
from harness import machine

def test_says_nothing():
    machine.compiler("cuda")

@pytest.mark.toolchain
def test_says_so():
    machine.compiler("cuda")

def test_over_the_targets(target):
    pass
'''


@pytest.mark.parametrize('arguments,said', [
    ((), '1 failed, 2 skipped'),
    (('-m', 'gpu'), '1 skipped, 2 deselected'),
    (('-m', 'toolchain'), '1 skipped, 2 deselected')],
    ids=['all', 'gpu', 'toolchain'])
def test_the_suite_knows_who_asks(monkeypatch, tmp_path, arguments, said):
    """conftest.py says which test runs, and gives those over the targets
    their marker itself."""
    monkeypatch.setenv('TF_NVCC', '/nonexistent/nvcc')
    _, out = session(tmp_path, _ASKING, *arguments)
    assert said in out, out
    assert ('test_says_nothing asks for a toolchain' in out) == (
        not arguments), out


def test_a_device_test_may_ask_for_the_compiler_too(asked_by, stand_in):
    path = stand_in('cuda', _nvcc('12.4', 'sm_86'))
    asked_by('gpu')
    with served():
        assert machine.compiler('cuda') == path


def test_a_compiler_that_is_not_there_is_a_skip(asked_by, monkeypatch):
    monkeypatch.setenv('TF_NVCC', '/nonexistent/nvcc')
    asked_by('toolchain')
    with pytest.raises(pytest.skip.Exception, match=r'set \$TF_NVCC'):
        machine.compiler('cuda')


@pytest.mark.parametrize('release,arch,built', [
    ('12.4', 'sm_90', True),
    ('12.4', 'sm_90a', True),
    ('12.4', 'sm_120', False),              # not on its list
    ('12.4', 'sm_100a', False),             # on the list, plain, and too old
    ('12.8', 'sm_100a', True),
    ('12.8', 'sm_100f', False),
    ('12.10', 'sm_100f', True),             # ten is more than nine
])
def test_what_an_nvcc_builds(asked_by, stand_in, release, arch, built):
    path = stand_in('cuda', _nvcc(release, 'sm_90', 'sm_100'))
    asked_by('toolchain')
    if built:
        with served():
            assert machine.nvcc(arch) == path
        return
    with pytest.raises(pytest.skip.Exception,
                       match=f'nvcc {release} builds no {arch}$'):
        machine.nvcc(arch)


def test_an_nvcc_older_than_the_runtimes_header_is_a_skip(asked_by, stand_in):
    """It lists the target, and takes none of our kernels."""
    stand_in('cuda', _nvcc('12.0', 'sm_86', preprocesses=(
        'grep "^#error" "$source" 1>&2; exit 1')))
    asked_by('toolchain')
    for ask in (lambda: machine.compiler('cuda'),
                lambda: machine.nvcc('sm_86')):
        with pytest.raises(pytest.skip.Exception, match='older than <cuda/p'):
            ask()


def test_what_an_nvcc_does_not_like_otherwise_is_for_the_test(asked_by,
                                                              stand_in):
    path = stand_in('cuda', _nvcc('12.4', 'sm_86', preprocesses=(
        'echo "#error -- unsupported GNU version!" 1>&2; exit 1')))
    asked_by('toolchain')
    with served():
        assert machine.nvcc('sm_86') == path


@pytest.mark.parametrize('said', [
    "clang++: error: invalid offload arch 'gfx1250'",
    "clang++: error: invalid target ID 'gfx1250'; format is a processor name",
    "error: unsupported HIP gpu architecture: gfx1250",
])
def test_an_arch_hipcc_does_not_know_is_a_skip(asked_by, stand_in, tmp_path,
                                               said):
    stand_in('hip', f'echo "{said}" 1>&2; exit 1')
    asked_by('toolchain')
    with pytest.raises(pytest.skip.Exception, match='does not know gfx1250'):
        machine.amd_assembly('', 'gfx1250', tmp_path)


def test_what_hipcc_refuses_otherwise_is_a_failure(asked_by, stand_in,
                                                   tmp_path):
    """Behind the compiler's words hipcc writes the command, whatever the
    error was."""
    stand_in('hip', 'echo "error: expected expression" 1>&2; '
                    'echo "failed to execute:clang++ $*" 1>&2; exit 1')
    asked_by('toolchain')
    with served(), pytest.raises(AssertionError, match='expected expression'):
        machine.amd_assembly('', 'gfx90a', tmp_path)


def test_a_clang_that_builds_for_amd(asked_by, monkeypatch, tmp_path):
    """The first on the path may be one built for the host alone."""
    monkeypatch.setenv('PATH', str(tmp_path))
    asked_by('toolchain')
    for name, code in (('clang++', 1), ('clang', 0)):
        with pytest.raises(pytest.skip.Exception, match='no clang'):
            machine.amd_clang()
        (tmp_path / name).write_text(f'#!/bin/sh\nexit {code}\n')
        (tmp_path / name).chmod(0o755)
    with served():
        assert machine.amd_clang() == str(tmp_path / 'clang')


def test_the_instructions_of_an_assembly(asked_by, stand_in, tmp_path):
    stand_in('hip', r"printf 'k:\n\t; a remark\n\tv_mov_b32_e32 v0, 1\n'")
    asked_by('toolchain')
    with served():
        assembly = machine.amd_assembly('', 'gfx90a', tmp_path)
    assert machine.instructions(assembly) == ['v_mov_b32_e32 v0, 1']


@pytest.fixture
def devices(monkeypatch):
    """A machine with these devices of each vendor."""
    found = {
        'nvidia': [DetectedGPU('nvidia', arch, index, arch) for index, arch
                   in enumerate(('sm_75', 'sm_86', 'sm_90', 'sm_120'))],
        'amd': [DetectedGPU('amd', arch, index, arch) for index, arch
                in enumerate(('gfx90a', 'gfx1150'))]}
    monkeypatch.setattr(machine, '_devices', found.__getitem__)


@pytest.mark.parametrize('asked,arch', [
    ({}, 'sm_75'), ({'at_least': 80}, 'sm_86'), ({'at_least': 86}, 'sm_86'),
    ({'at_least': 100}, 'sm_120'), ({'exactly': 'sm_90'}, 'sm_90')])
def test_the_first_device_that_will_do(asked_by, devices, asked, arch):
    asked_by('gpu')
    with served():
        assert machine.nvidia(**asked).arch == arch


@pytest.mark.parametrize('ask,said', [
    (lambda: machine.nvidia(at_least=130), 'no GPU of sm_130 or newer'),
    (lambda: machine.nvidia(exactly='sm_100'), 'no sm_100 GPU'),
    (lambda: machine.amd(exactly='gfx942'), 'no gfx942 GPU')])
def test_no_device_that_will_do_is_a_skip(asked_by, devices, ask, said):
    asked_by('gpu')
    with pytest.raises(pytest.skip.Exception, match=said):
        ask()


@pytest.mark.parametrize('ask,variables', [
    (lambda: machine.nvidia(exactly='sm_90'),
     {'CUDA_VISIBLE_DEVICES': '2', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}),
    (lambda: machine.amd(exactly='gfx1150'), {'HIP_VISIBLE_DEVICES': '1'})],
    ids=['nvidia', 'amd'])
def test_a_program_finds_its_device_alone(asked_by, devices, monkeypatch, ask,
                                          variables):
    """Whatever the environment says, which a caller may have set for
    another device; and with what the caller adds."""
    for name in variables:
        monkeypatch.setenv(name, '0')
    asked_by('gpu')
    with served():
        device = ask()
    run = device.run(sys.executable, '-c',
                     'import json, os; print(json.dumps(dict(os.environ)))',
                     ADDED='1')
    seen = json.loads(run.stdout)
    assert {name: seen[name] for name in variables} == variables
    assert seen['ADDED'] == '1'


# ----------------------------------------------------------------------
# Room
# ----------------------------------------------------------------------

_LARGE = '''
import gc
from harness import machine

gc.disable()                      # It may come by itself as well.
AHEAD = machine.held()
KEPT = []

def test_large():
    ring = [bytearray(b"1" * 50_000) for _ in range(8_000)]
    ring.append(ring)
    # What is free between these, the allocator by itself keeps.
    KEPT.extend(ring[50::100])
    assert machine.held() > AHEAD + 300_000_000

def test_next():
    assert machine.held() < AHEAD + 100_000_000
'''


@pytest.mark.skipif(not machine.held(), reason='the system does not say what '
                                               'a process holds')
def test_what_a_large_test_leaves_goes_ahead_of_the_next(tmp_path):
    code, out = session(tmp_path, _LARGE)
    assert code == 0, out


@pytest.fixture
def room(monkeypatch, tmp_path):
    """The workers there is room for on a machine of eight cores with so many
    workers' memory free, in these control groups: the innermost last, each
    with its files."""
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)),
                        raising=False)

    def workers(free, *groups):
        (tmp_path / 'proc/self').mkdir(parents=True)
        (tmp_path / 'proc/meminfo').write_text(
            f'MemTotal: 999999999 kB\nMemAvailable: '
            f'{int(free * machine.WORKER) >> 10} kB\nHugePages_Total: 0\n')
        at = tmp_path / 'sys/fs/cgroup'
        at.mkdir(parents=True)
        names = []
        for n, files in enumerate(groups):
            at /= f'group{n}'
            at.mkdir()
            names.append(at.name)
            for name, said in files.items():
                (at / name).write_text(said)
        (tmp_path / 'proc/self/cgroup').write_text(
            f'1:name=systemd:/other\n0::/{"/".join(names)}\n')
        return machine.workers(tmp_path)
    return workers


def _limit(limit, taken, cached=0):
    """The files of a control group that may hold `limit` workers' memory and
    holds `taken`, of it `cached` in files that were read."""
    return {'memory.max': f'{int(limit * machine.WORKER)}\n',
            'memory.current': f'{int(taken * machine.WORKER)}\n',
            'memory.stat': f'anon 1\ninactive_file '
                           f'{int(cached * machine.WORKER)}\nfile 2\n'}


@pytest.mark.parametrize('free,groups,workers', [
    (99, (), 8),
    (3.9, (), 3),
    (0.5, (), 1),
    (99, ({'cpu.max': '250000 100000\n'},), 2),
    (99, ({'cpu.max': '50000 100000\n'},), 1),
    (99, ({'cpu.max': 'max 100000\n'},), 8),
    (99, (_limit(6, 2.5),), 3),
    (99, (_limit(6, 2.5, cached=2),), 5),
    (99, (_limit(4, 0), _limit(6, 0)), 4),
    (99, (_limit(4, 0), {}), 4),
    (2, (_limit(6, 0),), 2),
    (99, ({**_limit(4, 1), 'memory.max': 'max\n'},), 8),
], ids=['cores', 'memory', 'at-least-one', 'quota', 'part-of-a-core',
        'no-quota', 'container', 'its-cache', 'the-group-around-it',
        'a-group-without-limits', 'less-than-its-limit', 'no-limit'])
def test_the_workers_there_is_room_for(room, free, groups, workers):
    assert room(free, *groups) == workers


def test_a_machine_that_does_not_say_what_is_free(monkeypatch, tmp_path):
    """One without `/proc`: a worker a core, as xdist has it."""
    monkeypatch.setattr(os, 'cpu_count', lambda: 6)
    assert machine.workers(tmp_path) == 6


_ROOM = '''
import os
from harness import machine
machine.WORKER = 1 << 60

def test_is_alone():
    assert os.environ["PYTEST_XDIST_WORKER_COUNT"] == "{count}"
'''


def test_a_run_starts_no_more_than_there_is_room_for(tmp_path):
    """`-n auto` with a worker counted as more than any machine has."""
    code, out = session(tmp_path, _ROOM.format(count=1),
                        '-p', 'test_sample', '-n', 'auto')
    assert code == 0, out


def test_xdists_own_variable_goes_first(monkeypatch):
    monkeypatch.setattr(machine, 'workers', lambda: 5)
    monkeypatch.delenv('PYTEST_XDIST_AUTO_NUM_WORKERS', raising=False)
    assert conftest.pytest_xdist_auto_num_workers() == 5
    monkeypatch.setenv('PYTEST_XDIST_AUTO_NUM_WORKERS', '3')
    assert conftest.pytest_xdist_auto_num_workers() is None

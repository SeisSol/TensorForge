# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What `tools/bench/evaluate.py` runs, without running it.

Every step is a subprocess, so the steps are recorded instead of executed and
the plan is checked: that one command yields what the publication reads --
the ramp-up sweep where the launch cost is fitted, the matrix units in the
same run where the target reads the option, each kernel whole and in pieces,
the whole configuration built once, and the publication at the end.
"""

from __future__ import annotations

import json
import lzma
import sys
from pathlib import Path

import pytest

from harness import places

BENCH = places.ROOT / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import evaluate  # noqa: E402
from publish import RAMPUP_BATCHES  # noqa: E402

SWEEP = ','.join(map(str, RAMPUP_BATCHES))


def _plan(monkeypatch, tmp_path, *argv, wrong=None):
    """The steps `evaluate.py` takes for two exports, one of a single
    simulation and one of eight, stored compressed, by name: the command
    each would run.  `wrong`: what the timing runs say of a kernel they
    checked."""
    exports = tmp_path / 'exports'
    exports.mkdir()
    (exports / 'elastic-4-d-s1.json').write_text('{}')
    (exports / 'elastic-4-d-s8.json.xz').write_bytes(lzma.compress(b'{}'))
    plan = {}

    def record(name, command, *rest):
        plan[name] = command
        if wrong and name.startswith('run '):
            out = Path(_flag(command, '--out'))
            out.mkdir(parents=True)
            (out / 'bench.json').write_text(json.dumps({'run': {'checked': {
                'kernels': 2, 'right': 1, 'deviation': 1e-7,
                'wrong': {'cuda: gpu_volume': wrong}, 'left': {}}}}))
        return evaluate.Step(name, command, 'ok')

    # The comparison with gemmforge and chainforge is planned as though both
    # were installed: whether they are is a fact about this machine.
    import forge
    monkeypatch.setattr(forge, 'missing', lambda: None)
    monkeypatch.setattr(evaluate, 'run_step', record)
    monkeypatch.setattr(evaluate, 'run_with_env',
                        lambda name, command, env, *rest: record(name,
                                                                 command))
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--out',
                                      str(tmp_path / 'eval'), '--exports',
                                      str(exports), *argv])
    assert evaluate.main() == (1 if wrong else 0)
    return plan


def _flag(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def test_one_command_plans_everything_the_publication_reads(monkeypatch,
                                                             tmp_path):
    plan = _plan(monkeypatch, tmp_path, '--arch', 'sm_90')
    one, eight = plan['run elastic-4-d-s1'], plan['run elastic-4-d-s8']
    # The sweep where the launch cost is fitted, the suite's batches where
    # only the largest is read.
    assert _flag(one, '--batches') == SWEEP and '--batches' not in eight
    # The matrix units beside the suite's configurations, in the same run.
    assert _flag(one, '--configs') == '+tensor-cores'
    # Whole and in pieces for one simulation only.
    assert 'seissolsplit.py' in plan['split elastic-4-d-s1'][2]
    assert 'split elastic-4-d-s8' not in plan
    # Against the old generators for one simulation too, the elastic system
    # being what they are measured on.
    assert plan['forge elastic-4-d-s1'][2].endswith('seissolforge.py')
    assert _flag(plan['forge elastic-4-d-s1'], '--arch') == 'sm_90'
    manifest = json.loads((tmp_path / 'eval' / 'evaluation.json').read_text())
    skipped = [s for s in manifest['steps'] if s['status'] == 'skipped']
    assert {s['step'] for s in skipped} == {'split elastic-4-d-s8',
                                            'forge elastic-4-d-s8'}
    # The whole configuration built, nothing run.
    build = plan['buildcost elastic-4-d-s1']
    assert build[2].endswith('seissol.py') and '--build-only' in build
    assert _flag(build, '--configs') == 'baseline'
    # And the publication over the whole tree, the comparison over runs.
    assert plan['publish'][2] == str(tmp_path / 'eval')
    assert str(tmp_path / 'eval' / 'split') not in plan['compare']
    assert all(_flag(c, '--arch') == 'sm_90' for name, c in plan.items()
               if name.startswith(('run', 'split', 'buildcost')) and c)


def test_a_kernel_that_is_wrong_is_the_result(monkeypatch, tmp_path, capsys):
    """Beside what was timed, by the run that found it: in the manifest, at
    the end of the output, and in the exit status."""
    _plan(monkeypatch, tmp_path, '--arch', 'sm_90', wrong='differs by 0.3')
    manifest = json.loads((tmp_path / 'eval' / 'evaluation.json').read_text())
    assert set(manifest['checked']) == {'runs/elastic-4-d-s1',
                                        'runs/elastic-4-d-s8'}
    assert manifest['checked']['runs/elastic-4-d-s1']['wrong'] == {
        'cuda: gpu_volume': 'differs by 0.3'}
    assert ('runs/elastic-4-d-s8, cuda: gpu_volume: differs by 0.3'
            in capsys.readouterr().out)


def test_an_export_says_what_it_is_by_its_name_or_its_config(tmp_path):
    """Read only where the name does not say it, compressed or not; what is
    no export says nothing."""
    named = tmp_path / 'viscoelastic-6-d-s1.json.xz'
    assert evaluate._capture_of(named).tag == 'viscoelastic-6-d-s1'
    config = {'config': {'equation': 'elastic', 'order': 5,
                         'precision': 's'}}
    unnamed = tmp_path / 'mine.json.xz'
    unnamed.write_bytes(lzma.compress(json.dumps(config).encode()))
    assert evaluate._capture_of(unnamed).tag == 'elastic-5-s-s1'
    unnamed.write_bytes(b'cut off')
    assert evaluate._capture_of(unnamed) is None


def test_an_export_that_is_there_is_not_made_again(monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(evaluate, 'codegen_available', lambda: tmp_path)
    monkeypatch.setattr(evaluate, 'run_step',
                        lambda name, *rest: made.append(name))
    (tmp_path / 'elastic-3-s-s1.json').touch()
    (tmp_path / 'elastic-3-d-s1.json.xz').touch()
    steps = []
    evaluate.do_exports(tmp_path, 1.0, steps)
    cached = [s.name for s in steps if s is not None]
    assert cached == ['export elastic-3-s-s1.json',
                      'export elastic-3-d-s1.json']
    assert len(made) == len(evaluate.EXPORT_MATRIX) - 2
    assert not set(made) & set(cached)


def test_amd_is_timed_in_the_suites_configurations_alone(monkeypatch,
                                                         tmp_path):
    plan = _plan(monkeypatch, tmp_path, '--backend', 'hip', '--arch',
                 'gfx90a')
    assert '--configs' not in plan['run elastic-4-d-s1']


@pytest.mark.parametrize('backend,arch,expected', [
    ('cuda', None, True), ('oneapi', None, False), ('esimd', 'pvc', True),
    ('hip', None, False), (None, 'sm_80', True), (None, 'gfx942', False)])
def test_which_targets_read_the_matrix_option(backend, arch, expected):
    assert evaluate.matrix_paths(backend, arch) is expected


def test_asked_for_is_what_is_run(monkeypatch, tmp_path):
    plan = _plan(monkeypatch, tmp_path, '--arch', 'sm_90', '--configs',
                 'baseline', '--batches', '4096', '--no-split',
                 '--no-buildcost', '--no-publish',
                 '--seissol', 'runs/')
    run = plan['run elastic-4-d-s1']
    assert (_flag(run, '--configs'), _flag(run, '--batches')) == (
        'baseline', '4096')
    assert not [n for n in plan if n.startswith(('split', 'buildcost',
                                                 'publish'))]


def test_the_old_generators_run_where_they_emit_and_on_what_they_take(
        monkeypatch):
    import forge
    from capture import Capture
    monkeypatch.setattr(forge, 'missing', lambda: None)
    elastic = Capture('elastic', 4, 'd')
    assert evaluate.forge_skipped(elastic, 'cuda', 'sm_90') is None
    assert evaluate.forge_skipped(elastic, None, 'gfx942') is None
    assert 'CUDA and HIP' in evaluate.forge_skipped(elastic, 'oneapi', 'pvc')
    assert 'CUDA and HIP' in evaluate.forge_skipped(elastic, None, 'pvc')
    assert 'elastic' in evaluate.forge_skipped(
        Capture('viscoelastic', 4, 'd', mechanisms=3), 'cuda', 'sm_90')
    assert 'one simulation' in evaluate.forge_skipped(
        Capture('elastic', 4, 'd', simulations=8), 'cuda', 'sm_90')
    monkeypatch.setattr(forge, 'missing', lambda: 'chainforge not importable')
    assert evaluate.forge_skipped(elastic, 'cuda', 'sm_90') == \
        'chainforge not importable'


def test_publish_takes_the_seissol_runs_and_clusterings(monkeypatch,
                                                         tmp_path):
    plan = _plan(monkeypatch, tmp_path, '--arch', 'gfx942', '--seissol',
                 'runs/', '--clustering', 'synthetic')
    command = plan['publish']
    assert (_flag(command, '--seissol'), _flag(command, '--clustering')) == (
        'runs', 'synthetic')


def test_a_step_out_of_time_ends_what_it_started(tmp_path):
    """A benchmark whose kernel hangs keeps the device busy for every later
    measurement, so a timeout ends the step's whole process group -- the step
    started a process that sleeps on, and both are gone -- and the log says
    where it stopped."""
    import os
    import time
    pidfile = tmp_path / 'grandchild.pid'
    script = ('import subprocess, sys, time\n'
              'p = subprocess.Popen([sys.executable, "-c", '
              '"import time; time.sleep(600)"])\n'
              f'open({str(pidfile)!r}, "w").write(str(p.pid))\n'
              'print("started", flush=True)\n'
              'time.sleep(600)\n')
    log = tmp_path / 'step.log'
    step = evaluate.run_step('hang', [sys.executable, '-c', script], log,
                             timeout=3.0)
    assert step.status == 'timeout'
    assert 'started' in log.read_text() and 'timeout' in log.read_text()
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail('what the step started outlived its timeout')

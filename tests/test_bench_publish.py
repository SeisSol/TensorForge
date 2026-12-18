# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The figures and tables for a paper (`publish.py`, `texout.py`).

What is checked is what a reader of the paper would otherwise take on
trust: the fit a launch cost is read off, a time step put together the way
SeisSol launches it, a performance portability that tells a failure from a
gap in the campaign, a kernel drawn under its own equation only -- and that
what comes out is LaTeX a document can `\\input`, compiled where a TeX
installation is there to compile it.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import compare  # noqa: E402
import publish  # noqa: E402
import texout  # noqa: E402


@pytest.fixture(autouse=True)
def _issued_flops():
    """The flop basis is module state; every test here reads the default."""
    publish.set_flop_basis('executed')
    yield
    publish.set_flop_basis('executed')


# ----------------------------------------------------------------------
# A campaign tree
# ----------------------------------------------------------------------

#: A machine's roof: 10 TFLOP/s and 1 TB/s, the ridge at 10 flop/byte.
CEILING = {'flops_per_s': 1e13, 'bytes_per_s': 1e12,
           'peak_bytes_per_s': 1.2e12}


def _point(kernel, arch, order, efficiency=None, *, equation='elastic',
           batch=65536, intensity=1.0, error=None, precision='d',
           simulations=1, config='baseline', **extra):
    """A row at `efficiency` of the roof (`CEILING`) at `intensity`, or a
    row that produced no number.  Anything in `extra` goes into the row."""
    tag = f'{equation}-{order}-{precision}-s{simulations}'
    row = {'workload': kernel, 'config': config, 'arch': arch,
           'backend': 'cuda', 'device': f'device {arch}',
           'datatype': {'d': 'F64', 's': 'F32'}[precision],
           'capture': tag, 'equation': equation, 'order': order,
           'precision': precision, 'simulations': simulations}
    if error:
        return dict(row, error=error)
    flops = 1e9
    byts = flops / intensity
    roof = min(CEILING['flops_per_s'], CEILING['bytes_per_s'] * intensity)
    ns = flops / (efficiency * roof) * 1e9
    return dict(row, batch=batch, flops=flops, bytes=byts, event_ns=ns,
                wall_ns=ns + 2000.0, **extra)


def _tree(tmp_path, rows, manifest=(), datatypes=('F64',)):
    """One run directory per machine, each with its ceilings beside it."""
    for arch in sorted({r['arch'] for r in rows}):
        d = tmp_path / arch / 'run'
        d.mkdir(parents=True)
        (d / 'bench.json').write_text(json.dumps(
            {'run': {'suite': 'test'},
             'manifest': [m for m in manifest if m['arch'] == arch],
             'results': [r for r in rows if r['arch'] == arch]}))
        for dt in datatypes:
            c = d / 'ceiling' / dt
            c.mkdir(parents=True)
            (c / 'roofline.json').write_text(json.dumps({'ceiling': dict(
                CEILING, arch=arch, backend='cuda', device=f'device {arch}',
                datatype=dt,
                flops_per_s=CEILING['flops_per_s'] * (2 if dt == 'F32'
                                                      else 1))}))
    return compare.collect([tmp_path])


# ----------------------------------------------------------------------
# The cost of a launch
# ----------------------------------------------------------------------

def test_the_fit_recovers_a_launch_cost_and_its_half_rate_batch():
    """`t(n) = 5 us + 2 ns n`: half the asymptotic rate at 2 500 elements,
    and the first measured batch with half the best rate is 4 096."""
    fit = publish.launch_fit([(n, 5000.0 + 2.0 * n)
                              for n in (16, 64, 256, 1024, 4096, 16384)])
    assert fit.t0_ns == pytest.approx(5000.0)
    assert fit.c_ns == pytest.approx(2.0)
    assert fit.half == pytest.approx(2500.0)
    assert fit.residual == pytest.approx(0.0, abs=1e-12)
    assert fit.measured == 4096


def test_no_fit_is_made_up_from_too_little_or_from_no_slope():
    assert publish.launch_fit([(16, 10.0), (32, 12.0)]) is None
    assert publish.launch_fit([(16, 10.0), (32, 10.0), (64, 10.0)]) is None


def test_a_small_launch_counts_as_much_as_a_large_one():
    """Three percent either way on every launch, as repeated runs scatter,
    moves the fixed cost by under one percent.  Unweighted, the fit would
    take it from the largest launches, whose three percent is three times
    the whole fixed cost, and be a fifth off."""
    batches = (16, 64, 256, 1024, 4096, 16384, 65536, 262144)
    fit = publish.launch_fit([(n, (5000.0 + 2.0 * n) * (1 + 0.03 * (-1) ** i))
                              for i, n in enumerate(batches)])
    assert fit.t0_ns == pytest.approx(5000.0, rel=0.01)
    assert fit.c_ns == pytest.approx(2.0, rel=0.02)
    assert fit.residual == pytest.approx(0.03, rel=0.25)


# ----------------------------------------------------------------------
# The time step
# ----------------------------------------------------------------------

def _timed(ns, flops):
    return {'wall_ns': ns, 'event_ns': ns, 'flops': flops,
            'executed_flops': flops}


def test_a_time_step_is_launched_the_way_seissol_launches_it():
    """The neighbour flux: sixteen launches of a quarter of the elements,
    four at a time.  Taken together, four launches of all of them; one
    after another, sixteen of a quarter.  The arithmetic is the same
    either way, the time is not."""
    step = {'derivative': publish.Launch(),
            'flux': publish.Launch(16, 0.25, 4)}
    at = {'derivative': {n: _timed(100.0 + n, 10.0 * n)
                         for n in (64, 128, 256)},
          'flux': {n: _timed(50.0 + n / 2, 4.0 * n)
                   for n in (16, 32, 64, 128, 256)}}
    together = publish.step_series(at, step, 'wall', together=True)
    serial = publish.step_series(at, step, 'wall', together=False)
    assert [n for n, _, _ in together] == [64, 128, 256]
    assert [n for n, _, _ in serial] == [64, 128, 256]
    n, t, f = together[0]
    assert t == pytest.approx(164.0 + 4 * (50.0 + 32.0))
    assert f == pytest.approx(640.0 + 4 * 256.0)
    n, t, f = serial[0]
    assert t == pytest.approx(164.0 + 16 * (50.0 + 8.0))
    assert f == pytest.approx(together[0][2])
    assert publish.Launch(16, 0.25, 4).per_element == 4


def test_a_step_with_a_launch_not_measured_at_its_batch_is_left_out():
    step = {'derivative': publish.Launch(),
            'flux': publish.Launch(16, 0.25, 4)}
    at = {'derivative': {n: _timed(100.0 + n, 10.0 * n)
                         for n in (64, 128, 256)},
          'flux': {n: _timed(50.0 + n / 2, 4.0 * n) for n in (64, 128, 256)}}
    assert [n for n, _, _ in publish.step_series(at, step, 'wall', False)
            ] == [256]
    assert publish.step_series({'flux': at['flux']}, step, 'wall',
                               True) == []


def test_every_kernel_of_a_step_is_in_the_exports_of_its_equation():
    """A name in `STEP` that no export has would leave the breakdown and the
    time step out without a word of why but `skipped`."""
    for equation, step in publish.STEP.items():
        exports = sorted((BENCH / 'data').glob(f'{equation}-*.json'))
        assert exports, equation
        for path in exports:
            names = set(json.loads(path.read_text())['descriptions'])
            assert set(step) <= names, (path.name, set(step) - names)


# ----------------------------------------------------------------------
# Portability
# ----------------------------------------------------------------------

def test_portability_tells_a_failure_from_a_kernel_not_run(tmp_path):
    """Order 6 ran everywhere: the harmonic mean.  Order 4 failed on C: zero,
    as the definition has it.  Order 3 was not asked of C: no number at all
    -- a gap in a campaign says nothing about the code."""
    rows = [_point('gpu_volume', 'A', 6, 0.5), _point('gpu_volume', 'B', 6,
                                                      0.25),
            _point('gpu_volume', 'C', 6, 1.0),
            _point('gpu_volume', 'A', 4, 0.5), _point('gpu_volume', 'B', 4,
                                                      0.5),
            _point('gpu_volume', 'C', 4, error='exit 1: out of registers'),
            _point('gpu_volume', 'A', 3, 0.5), _point('gpu_volume', 'B', 3,
                                                      0.5)]
    field = _tree(tmp_path, rows)
    assert len(field.failed) == 1
    out = publish.table_portability(field, ['gpu_volume'])
    by = {r['order']: r for r in out.rows}
    assert by[6]['pp'] == pytest.approx(3 / (2 + 4 + 1))
    assert by[4]['pp'] == 0.0 and by[4]['failed_on'] == 'C'
    assert by[3]['pp'] is None and by[3]['not_run_on'] == 'C'
    assert r'\texttt{volume} & -- & 0 & 43 \\' in out.tex


def test_one_machine_makes_no_portability(tmp_path):
    field = _tree(tmp_path, [_point('gpu_volume', 'A', 4, 0.5)])
    assert publish.table_portability(field, ['gpu_volume']) is None


# ----------------------------------------------------------------------
# Across machines
# ----------------------------------------------------------------------

#: The kernels of an elastic time step (`publish.STEP`).
ELASTIC_STEP = ('gpu_derivative', 'gpu_volume', 'gpu_localFluxAll',
                'gpu_neighboringFlux[0]')


def test_machines_keep_one_order_and_colour_by_their_numbers(tmp_path):
    rows = [_point('gpu_volume', a, 4, 0.5)
            for a in ('sm_100', 'sm_80', 'gfx90a', 'sm_90')]
    look = publish.Machines(_tree(tmp_path, rows))
    assert look.names == ['gfx90a', 'sm_80', 'sm_90', 'sm_100']
    assert look.fill('sm_100') == 'tfc4' and look('gfx90a') == 'tf s1'


def test_the_peak_turned_round_is_a_bar_per_machine(tmp_path):
    """At one order, each kernel on every machine, as shares of the
    machine's own ceilings: at intensity 1 a kernel at half the roof moves
    half the triad and does a twentieth of the FMA chain (`CEILING`).  A
    kernel that failed on a machine is a cross; one not asked of it, a
    gap."""
    rows = [_point('gpu_volume', 'A', 4, 0.5),
            _point('gpu_volume', 'B', 4, 0.25),
            _point('gpu_volume', 'C', 4, error='exit 1: out of registers'),
            _point('gpu_derivative', 'A', 4, 0.5),
            _point('gpu_derivative', 'C', 4, 0.5),
            _point('gpu_volume', 'A', 6, 0.5),
            _point('gpu_volume', 'B', 6, 0.5)]
    field = _tree(tmp_path, rows)
    peaks, rates, skipped = publish.figure_machines(
        field, ['gpu_volume', 'gpu_derivative'], publish.Machines(field))
    assert not skipped
    assert [o.name for o in peaks] == ['machines-peak-elastic-f64-o4',
                                       'machines-peak-elastic-f64-o6']
    assert [o.name for o in rates] == ['machines-rate-elastic-f64-o4',
                                       'machines-rate-elastic-f64-o6']
    o4 = peaks[0]
    by = {(r['kernel'], r['arch']): r for r in o4.rows}
    assert by[('gpu_volume', 'A')]['fraction_of_roof'] == pytest.approx(0.5)
    assert by[('gpu_volume', 'A')]['fraction_of_triad'] == pytest.approx(0.5)
    assert by[('gpu_volume', 'A')]['fraction_of_fma'] == pytest.approx(0.05)
    assert by[('gpu_volume', 'B')]['fraction_of_roof'] == pytest.approx(0.25)
    assert by[('gpu_volume', 'C')]['failed'] is True
    assert ('gpu_derivative', 'B') not in by
    assert o4.tex.count('$\\times$') == 3          # one per panel
    assert o4.tex.count('\\addlegendentry') == 3   # A, B, C
    assert 'A cross marks' in o4.caption
    assert 'A cross marks' not in peaks[1].caption
    rate = {(r['kernel'], r['arch']): r for r in rates[0].rows}
    assert rate[('gpu_volume', 'A')]['gflops'] == pytest.approx(500.0)


def test_a_machine_without_a_ceiling_has_rates_but_no_shares(tmp_path):
    rows = [_point('gpu_volume', a, 4, 0.5) for a in 'AB']
    field = _tree(tmp_path, rows)
    del field.ceilings[('B', 'F64')]
    peaks, rates, skipped = publish.figure_machines(
        field, ['gpu_volume'], publish.Machines(field))
    assert not peaks and len(rates) == 1
    assert skipped == ['machines-peak: fewer than two machines with a '
                       'ceiling ran at elastic-f64-o4']


def test_a_time_step_per_element_on_every_machine(tmp_path):
    """Each kernel's time per element, the neighbour flux four times; a
    machine that misses one of the step's kernels has no step."""
    rows = [_point(k, a, 4, e) for k in ELASTIC_STEP
            for a, e in (('A', 0.5), ('B', 0.25))]
    rows += [_point(k, 'C', 4, 0.5) for k in ELASTIC_STEP[:3]]
    field = _tree(tmp_path, rows)
    out, skipped = publish.figure_machines_step(
        field, list(ELASTIC_STEP), publish.Styles(),
        publish.Machines(field))
    assert not skipped
    fig, = out
    assert fig.name == 'machines-step-elastic-f64-o4'
    assert {r['arch'] for r in fig.rows} == {'A', 'B'}
    ns = {(r['kernel'], r['arch']): r['ns_per_element'] for r in fig.rows}
    # 1 GFLOP at intensity 1 and half of a 1 TFLOP/s roof: 2 ms a launch.
    assert ns[('gpu_volume', 'A')] == pytest.approx(2e6 / 65536)
    assert ns[('gpu_neighboringFlux[0]', 'A')] == pytest.approx(
        4 * 2e6 / 65536)
    assert texout.num(7 * 2e6 / 65536) in fig.tex
    assert '\\texttt{C}' not in fig.tex


#: The kernels of a viscoelastic time step (`publish.STEP`).
VISCO_STEP = ('gpu_derivative', 'gpu_volumeExt', 'gpu_fluxLocalAll',
              'gpu_neighborFluxExt[0]', 'gpu_neighbor')


def _stack(tex):
    """A stacked figure's bars from the foot up: each one's fill and its
    entry in the key."""
    return list(zip(re.findall(r'\\addplot\[fill=(tfc\d+)', tex),
                    re.findall(r'\\addlegendentry\{(.*)\}', tex)))


def test_the_step_is_stacked_with_the_volume_on_top(tmp_path):
    """The predictor at the foot of the bar and the volume integral on top
    (`STACK`), each kernel in the color it has everywhere (`SLOTS`) and
    under its label (`LABELS`), and the key reversed, so that it lists them
    as they stand, the top one first -- on every machine and in the
    breakdown of each.  The two equations' counterparts share color and
    label.  The step is the step whatever the order: seven launches of
    2 ms on A."""
    rows = [_point(k, a, o, e, equation=eq)
            for eq, step in (('elastic', ELASTIC_STEP),
                             ('viscoelastic', VISCO_STEP))
            for k in step for a, e in (('A', 0.5), ('B', 0.25))
            for o in (3, 4)]
    field = _tree(tmp_path, rows)
    kernels = list(ELASTIC_STEP + VISCO_STEP)
    elastic = [('tfc1', 'derivative'), ('tfc3', 'local'),
               ('tfc4', 'neighbor $\\times4$'), ('tfc2', 'volume')]
    visco = [('tfc1', 'derivative'), ('tfc3', 'local'),
             ('tfc4', 'neighbor $\\times4$'), ('tfc6', 'anelastic'),
             ('tfc2', 'volume')]
    steps, _ = publish.figure_machines_step(field, kernels, publish.Styles(),
                                            publish.Machines(field))
    breakdowns, _ = publish.figure_breakdown(field, kernels,
                                             publish.Styles())
    assert len(steps) == 4 and len(breakdowns) == 4
    for fig in steps + breakdowns:
        assert _stack(fig.tex) == (visco if 'viscoelastic' in fig.name
                                   else elastic), fig.name
        assert 'reverse legend' in fig.tex
    by = {o.name: o for o in steps}
    assert texout.num(7 * 2e6 / 65536) in by[
        'machines-step-elastic-f64-o4'].tex
    assert [r['kernel'] for r in by['machines-step-elastic-f64-o4'].rows
            if r['arch'] == 'A'] == [
        'gpu_derivative', 'gpu_localFluxAll', 'gpu_neighboringFlux[0]',
        'gpu_volume']


def test_a_kernel_the_stack_does_not_name_goes_on_top():
    step = {'gpu_volume': publish.Launch(), 'gpu_other': publish.Launch(),
            'gpu_derivative': publish.Launch()}
    assert [k for k, _ in publish.stacked('elastic', step)] == [
        'gpu_derivative', 'gpu_volume', 'gpu_other']
    assert [k for k, _ in publish.stacked('acoustic', step)] == list(step)
    for equation, kernels in publish.STEP.items():
        assert sorted(publish.STACK[equation]) == sorted(kernels)


def test_a_figure_of_some_machines_keeps_their_places_and_colors(tmp_path):
    """`--machines`: the figures across machines draw the machines named,
    each in the place and the color it has among all of them."""
    rows = [_point(k, a, 4, e) for k in ELASTIC_STEP
            for a, e in (('A', 0.5), ('B', 0.25), ('C', 0.4), ('D', 0.2))]
    field = _tree(tmp_path, rows)
    look = publish.Machines(field, ('D', 'B'))
    assert look.every == ['A', 'B', 'C', 'D'] and look.names == ['B', 'D']
    assert look.fill('D') == 'tfc4' and look('B') == 'tf s2'
    peaks, rates, skipped = publish.figure_machines(
        field, list(ELASTIC_STEP), look)
    assert not skipped
    for fig in peaks + rates:
        assert {r['arch'] for r in fig.rows} == {'B', 'D'}
        assert re.findall(r'\\addlegendentry\{\\texttt\{(\w+)\}\}',
                          fig.tex) == ['B', 'D']
        assert set(re.findall(r'fill=(tfc\d+)', fig.tex)) == {'tfc2', 'tfc4'}
    (step,), _ = publish.figure_machines_step(
        field, list(ELASTIC_STEP), publish.Styles(), look)
    assert 'xticklabels={\\texttt{B},\\texttt{D}}' in step.tex
    _, every, _ = publish.figure_machines(field, list(ELASTIC_STEP),
                                          publish.Machines(field))
    assert {r['arch'] for r in every[0].rows} == set('ABCD')


def test_the_rate_figures_of_one_precision_share_their_scales(tmp_path):
    """`--common-axes`: the elastic and the viscoelastic rate figure of one
    precision and order on the scales of the taller bars of the two, panel
    by panel, and another precision on its own; `--bandwidth-unit TB/s`
    the bandwidth in TB/s, the CSV still in GB/s.  At half a 1 TB/s roof
    and intensity 1 a kernel moves 500 GB/s and does 0.5 TFLOP/s; at a
    quarter, half that; at all of it, twice."""
    rows = [_point(k, a, 4, e, equation=eq, precision=p)
            for eq, k, e, p in (('elastic', 'gpu_volume', 0.5, 'd'),
                                ('viscoelastic', 'gpu_volumeExt', 0.25, 'd'),
                                ('elastic', 'gpu_volume', 1.0, 's'),
                                ('viscoelastic', 'gpu_volumeExt', 0.5, 's'))
            for a in 'AB']
    field = _tree(tmp_path, rows, datatypes=('F64', 'F32'))
    kernels = ['gpu_volume', 'gpu_volumeExt']
    _, rates, _ = publish.figure_machines(
        field, kernels, publish.Machines(field), common_axes=True,
        bandwidth_unit='TB/s')
    by = {o.name: o for o in rates}
    assert len(by) == 4
    for eq in ('elastic', 'viscoelastic'):
        for dt, top in (('f64', 'ymax=0.56'), ('f32', 'ymax=1.12')):
            fig = by[f'machines-rate-{eq}-{dt}-o4']
            # 1.12 times the tallest bar of the two, in both panels.
            assert fig.tex.count(top) == 2, fig.name
            assert 'enlarge y limits' not in fig.tex
            assert 'ylabel={TB/s}' in fig.tex
            assert 'set by the tallest bars of them all' in fig.tex
            assert 'on these scales' in fig.caption
    visco = by['machines-rate-viscoelastic-f64-o4']
    assert '    0 0.25 \\\\' in visco.tex
    assert [r['gbytes'] for r in visco.rows] == pytest.approx([250.0, 250.0])
    _, alone, _ = publish.figure_machines(field, kernels,
                                          publish.Machines(field))
    fig = alone[0]
    assert fig.tex.count('enlarge y limits={upper, value=0.12}') == 2
    assert 'ylabel={GB/s}' in fig.tex and 'ymax' not in fig.tex
    assert 'on these scales' not in fig.caption


def test_on_the_nonzero_count_every_bar_stands_on_one_count(tmp_path):
    """A kernel that reached a matrix unit carries no count of what it
    issued: on the default count its bar stands on the dense one, which
    the figure's note counts.  On the nonzero count every bar stands on
    what the operation needs, and the axis says so."""
    rows = [_point('gpu_volume', 'A', 4, 0.5, executed_flops=2e9,
                   nonzero_flops=4e8),
            _point('gpu_volume', 'B', 4, 0.5, executed_flops=None,
                   nonzero_flops=4e8)]
    field = _tree(tmp_path, rows)
    _, (issued,), _ = publish.figure_machines(field, ['gpu_volume'],
                                              publish.Machines(field))
    # 2 ms a launch: 2e9 issued, the dense 1e9, 4e8 needed.
    assert {r['arch']: r['gflops'] for r in issued.rows} == {
        'A': pytest.approx(1000.0), 'B': pytest.approx(500.0)}
    assert '1 of 2 points carry no executed_flops' in issued.tex
    assert 'ylabel={TFLOP/s (issued)}' in issued.tex
    publish.set_flop_basis('nonzero')
    _, (needed,), _ = publish.figure_machines(field, ['gpu_volume'],
                                              publish.Machines(field))
    assert {r['arch']: r['gflops'] for r in needed.rows} == {
        'A': pytest.approx(200.0), 'B': pytest.approx(200.0)}
    assert {r['flops'] for r in needed.rows} == {'nonzero'}
    assert 'ylabel={TFLOP/s (needed)}' in needed.tex
    assert 'carry no' not in needed.tex


def test_the_options_across_machines_from_the_command_line(tmp_path,
                                                          monkeypatch):
    """A machine no run has is refused, with those there are; the options
    reach the figures and the manifest, which records only what differs
    from the default."""
    _tree(tmp_path / 'runs', [_point('gpu_volume', a, 4, 0.5)
                              for a in 'ABC'])
    argv = ['publish.py', str(tmp_path / 'runs'), '--kernels', 'gpu_volume',
            '--exports', str(tmp_path / 'none'), '--out',
            str(tmp_path / 'pub')]
    monkeypatch.setattr(sys, 'argv', argv + ['--machines', 'C,Z'])
    with pytest.raises(SystemExit) as stop:
        publish.main()
    assert str(stop.value) == ('--machines: no runs of Z; the machines are '
                               'A, B, C')
    assert not (tmp_path / 'pub').exists()
    monkeypatch.setattr(sys, 'argv', argv + [
        '--machines', 'C,A', '--common-axes', '--bandwidth-unit', 'TB/s'])
    assert publish.main() == 0
    pub = tmp_path / 'pub'
    manifest = json.loads((pub / 'manifest.json').read_text())
    assert (manifest['machines'], manifest['common_axes'],
            manifest['bandwidth_unit']) == (['C', 'A'], True, 'TB/s')
    rate = (pub / 'figures' / 'machines-rate-elastic-f64-o4.tex').read_text()
    assert 'ylabel={TB/s}' in rate and '\\texttt{B}' not in rate
    with (pub / 'data' / 'machines-rate-elastic-f64-o4.csv').open() as fh:
        assert {r['arch'] for r in csv.DictReader(fh)} == {'A', 'C'}
    monkeypatch.setattr(sys, 'argv', argv)
    assert publish.main() == 0
    manifest = json.loads((pub / 'manifest.json').read_text())
    assert not {'machines', 'common_axes', 'bandwidth_unit'} & set(manifest)


def test_the_time_step_ramps_up_on_every_machine(tmp_path):
    rows = []
    for a, t0 in (('A', 5000.0), ('B', 20000.0)):
        for k in ELASTIC_STEP:
            for b in (1024, 4096, 16384):
                r = _point(k, a, 4, 0.5, batch=b)
                r['wall_ns'] = t0 + 2.0 * b
                rows.append(r)
    field = _tree(tmp_path, rows)
    out, skipped = publish.figure_machines_rampup(
        field, list(ELASTIC_STEP), publish.Machines(field), 'wall')
    assert not skipped
    fig, = out
    assert fig.name == 'machines-rampup-elastic-f64-o4'
    half = {r['arch']: r['half_fit'] for r in fig.rows}
    # Seven launches of t0 + 2 n (the neighbour flux four times, its
    # relations taken together as one launch of n), so n-half is t0 / 2.
    assert half['A'] == pytest.approx(5000.0 / 2)
    assert half['B'] == pytest.approx(20000.0 / 2)


def test_the_time_step_ramps_up_on_every_machine_as_a_time(tmp_path):
    """The same sweep drawn as what a step takes per element, on the axes
    of the ramp-up against the old generators, the rate as a fraction of
    the machine's best below it.  One after another, the neighbor flux's
    sixteen launches need a quarter of n, which the smallest n leaves
    unmeasured."""
    rows = []
    for a, t0 in (('A', 5000.0), ('B', 20000.0)):
        for k in ELASTIC_STEP:
            for b in (1024, 4096, 16384):
                rows.append(dict(_point(k, a, 4, 0.5, batch=b),
                                 wall_ns=t0 + 2.0 * b))
    field = _tree(tmp_path, rows)
    out, skipped = publish.figure_machines_rampup_time(
        field, list(ELASTIC_STEP), publish.Machines(field), 'wall')
    assert not skipped
    fig, = out
    assert fig.name == 'machines-rampup-time-elastic-f64-o4'
    by = {(r['arch'], r['batch']): r for r in fig.rows}
    # Seven launches of t0 + 2 n, the neighbor flux's relations together.
    assert by[('A', 4096)]['ns_per_element'] == pytest.approx(
        7 * (5000.0 + 8192.0) / 4096)
    assert by[('A', 4096)]['ns_per_element_serial'] == pytest.approx(
        (3 * (5000.0 + 8192.0) + 16 * (5000.0 + 2048.0)) / 4096)
    assert by[('A', 1024)]['ns_per_element_serial'] is None
    assert by[('A', 16384)]['of_best'] == pytest.approx(1.0)
    assert by[('A', 1024)]['of_best'] == pytest.approx(
        (5000.0 / 16384 + 2) / (5000.0 / 1024 + 2))
    assert by[('B', 1024)]['half_fit'] == pytest.approx(20000.0 / 2)
    assert by[('B', 1024)]['t0_us'] == pytest.approx(7 * 20.0)
    assert 'ylabel={ns per element\\\\and step}' in fig.tex
    # Every other power of two from the first batch, on both axes; the
    # times over less than two decades at one, two and five.
    assert fig.tex.count('xtick={1024,4096,16384}') == 2
    assert 'ytick={10,20,50,100,200,500,1000,2000,5000}' in fig.tex
    assert fig.tex.count('\\addlegendentry') == 2


def test_one_roof_stands_for_every_machine(tmp_path):
    """The intensity over the machine's ridge and the rate over its FMA
    chain: under a ridge of 10, intensity 1 is a tenth of the way, and
    half the roof there is 5 % of A's FMA chain -- 2.5 % of B's, whose
    chain is twice as fast and whose ridge is twice as far."""
    import dataclasses
    rows = [_point('gpu_volume', a, 4, 0.5) for a in 'AB']
    rows.append(_point('gpu_derivative', 'B', 4, 0.5))
    field = _tree(tmp_path, rows)
    c = field.ceilings[('B', 'F64')]
    field.ceilings[('B', 'F64')] = dataclasses.replace(
        c, flops_per_s=2 * c.flops_per_s)
    out, skipped = publish.figure_machines_roofline(
        field, ['gpu_derivative', 'gpu_volume'], publish.Machines(field))
    assert not skipped
    fig, = out
    by = {(r['kernel'], r['arch']): r for r in fig.rows}
    assert by[('gpu_volume', 'A')]['intensity_over_ridge'] == \
        pytest.approx(0.1)
    assert by[('gpu_volume', 'A')]['fraction_of_fma'] == pytest.approx(0.05)
    assert by[('gpu_volume', 'B')]['intensity_over_ridge'] == \
        pytest.approx(0.05)
    assert by[('gpu_volume', 'B')]['fraction_of_fma'] == pytest.approx(0.025)
    # Both machines in the key, though A did not run the first panel's
    # kernel.
    assert fig.tex.count('\\addlegendentry') == 2
    assert '\\texttt{derivative}' in fig.tex


def test_a_long_kernel_name_breaks_where_a_word_starts():
    assert publish._breakable('derivativeTaylorExpansion') == (
        '\\texttt{derivative\\allowbreak{}Taylor\\allowbreak{}Expansion}')


# ----------------------------------------------------------------------
# What a kernel is called
# ----------------------------------------------------------------------

#: SeisSol's kernels of a time step and of local time stepping, both
#: equations, and the label each is set under (`LABELS`).
CALLED = {
    'gpu_derivative': 'derivative',
    'gpu_derivativeTaylorExpansion': 'integral',
    'gpu_derivativeTaylorExpansionEla': 'integral',
    'gpu_volume': 'volume', 'gpu_volumeExt': 'volume',
    'gpu_localFluxAll': 'local', 'gpu_fluxLocalAll': 'local',
    'gpu_neighboringFlux[0]': 'neighbor', 'gpu_neighborFluxExt[0]': 'neighbor',
    'gpu_neighbor': 'anelastic', 'gpu_local': 'anelasticLocal',
}


def test_a_kernel_is_called_by_its_part_in_the_scheme():
    """One label for an elastic kernel and its viscoelastic counterpart;
    the viscoelastic `local`, the anelastic update after the local fluxes,
    is not the local fluxes' `local`.  A variant keeps its index but for
    the first, which stands for the family, and a kernel the table does not
    name keeps SeisSol's name -- which `short` still gives."""
    assert {k: publish.kernel_label(k) for k in CALLED} == CALLED
    assert publish.kernel_label('gpu_neighboringFlux[3]') == 'neighbor[3]'
    assert publish.kernel_label('gpu_neighborFluxExt[15]') == 'neighbor[15]'
    assert publish.kernel_label('gpu_localFlux[2]') == 'localFlux[2]'
    assert publish.kernel_label('gpu_addVelocity[0]') == 'addVelocity'
    assert publish.kernel_label('gpu_plConvertToNodal') == 'plConvertToNodal'
    assert publish.short('gpu_neighborFluxExt[0]') == 'neighborFluxExt'
    assert set(publish.DEFAULT_KERNELS) <= set(CALLED)


def _exports():
    """The workloads of every export the bench carries, by equation: the
    paper's (`data/*.json`) and SeisSol's builds of today
    (`data/seissol63/<backend>/*.json.xz`)."""
    import lzma
    found = {}
    paths = sorted((BENCH / 'data').glob('*.json')) + sorted(
        (BENCH / 'data' / 'seissol63').glob('*/*.json.xz'))
    for path in paths:
        text = (lzma.open(path, 'rt').read() if path.suffix == '.xz'
                else path.read_text())
        equation = path.name.split('-')[0]
        found.setdefault(equation, set()).update(
            json.loads(text)['descriptions'])
    return found


def _by_label(names):
    found = {}
    for name in names:
        found.setdefault(publish.kernel_label(name), set()).add(name)
    return found


def test_counterparts_share_a_label_and_no_two_other_kernels_do():
    """Within an equation every kernel of every export has a label of its
    own; across the two, kernels share a label only where they are
    counterparts -- one color slot (`SLOTS`) and one variant."""
    exports = _exports()
    assert set(exports) == {'elastic', 'viscoelastic'}
    for equation, names in exports.items():
        assert {label: ks for label, ks in _by_label(names).items()
                if len(ks) > 1} == {}, equation
    every = set().union(*exports.values())
    for label, names in _by_label(every).items():
        slots = {publish.SLOTS.get(publish._family(n)) for n in names}
        variants = {re.search(r'(\[\d+\])?$', publish.short(n)).group(0)
                    for n in names}
        assert len(slots) == 1 and len(variants) == 1, (label, names)
        assert len(names) == 1 or None not in slots, (label, names)
    assert set(_by_label(every)) >= set(CALLED.values())


def test_a_kernel_keeps_its_color_under_its_label():
    """The labels rename and do not recolor: the colors go by SeisSol's
    families, a counterpart in its elastic kernel's color, as before."""
    styles = publish.Styles()
    fills = {k: styles.fill(k) for k in CALLED}
    assert fills == {
        'gpu_derivative': 'tfc1', 'gpu_volume': 'tfc2', 'gpu_volumeExt': 'tfc2',
        'gpu_localFluxAll': 'tfc3', 'gpu_fluxLocalAll': 'tfc3',
        'gpu_neighboringFlux[0]': 'tfc4', 'gpu_neighborFluxExt[0]': 'tfc4',
        'gpu_derivativeTaylorExpansion': 'tfc5',
        'gpu_derivativeTaylorExpansionEla': 'tfc5', 'gpu_neighbor': 'tfc6',
        'gpu_local': 'tfc7'}
    assert styles('gpu_neighborFluxExt[3]') == 'tf s4'
    assert publish.STACK == {
        'elastic': ('gpu_derivative', 'gpu_localFluxAll',
                    'gpu_neighboringFlux[0]', 'gpu_volume'),
        'viscoelastic': ('gpu_derivative', 'gpu_fluxLocalAll',
                         'gpu_neighborFluxExt[0]', 'gpu_neighbor',
                         'gpu_volumeExt')}


def test_a_label_is_one_line_and_keeps_its_index():
    """A label is one word: the names under the legacy columns keep it on a
    line, a variant's index with it, and a narrow title has nothing to
    break.  SeisSol's names still break where a word starts."""
    for k in publish.DEFAULT_KERNELS:
        label = publish.kernel_label(k)
        assert publish._name_lines(label) == [label]
        assert publish._breakable(label) == f'\\texttt{{{label}}}'
    assert publish._name_lines('neighbor[3]') == ['neighbor[3]']
    assert publish._name_lines('neighboringFlux[3]') == ['neighboring',
                                                          'Flux[3]']
    assert publish._name_lines('derivativeTaylorExpansion') == [
        'derivative', 'Taylor', 'Expansion']
    assert publish._name_lines('anelasticLocal') == ['anelastic', 'Local']


def _labels_by_group(tex):
    """A table's labels, by the row that heads their group -- an equation,
    and in some tables a precision with it."""
    groups, heading = {}, None
    for line in tex.splitlines():
        if '\\textit{' in line:
            heading = line
        found = re.match(r'(?:\\begin\{tabular\}\[t\]\{@\{\}l@\{\}\})?'
                         r'\\texttt\{([^}]*)\}', line)
        if found:
            groups.setdefault(heading, []).append(found.group(1))
    return groups


def test_no_figure_or_table_sets_two_kernels_under_one_label(tmp_path):
    """Everything published from both equations' kernels: a figure is of
    one equation, so the kernels it draws have a label each, and a table of
    both sets each equation's under its own heading, a label once there."""
    import describe
    kernels = list(publish.DEFAULT_KERNELS)
    rows = [_point(k, a, o, e, equation=eq, precision=p)
            for eq, ks in (('elastic', ELASTIC_STEP
                            + ('gpu_derivativeTaylorExpansion',)),
                           ('viscoelastic', VISCO_STEP
                            + ('gpu_derivativeTaylorExpansionEla',)))
            for k in ks for a, e in (('A', 0.5), ('B', 0.25))
            for o in (3, 4) for p in 'ds']
    field = _tree(tmp_path, rows, datatypes=('F64', 'F32'))
    described = describe.describe_all([BENCH / 'data'], kernels)
    outputs, _ = publish.build(field, described, kernels, 4, 'wall')
    names = {o.name for o in outputs}
    for name in ('kernels', 'intensity', 'bound-f32', 'portability',
                 'roofline-A-viscoelastic-f32', 'machines-step-elastic-f32-o4',
                 'machines-rate-viscoelastic-f64-o4'):
        assert name in names
    for o in outputs:
        if o.kind == 'figure':
            drawn = {r['kernel'] for r in o.rows if r.get('kernel') in kernels}
            assert len({publish.kernel_label(k) for k in drawn}) == \
                len(drawn), o.name
        else:
            for heading, labels in _labels_by_group(o.tex).items():
                assert len(set(labels)) == len(labels), (o.name, heading)


def test_one_machine_is_compared_with_nothing(tmp_path):
    field = _tree(tmp_path, [_point('gpu_volume', 'A', 4, 0.5)])
    outputs, skipped = publish.build(field, [], ['gpu_volume'], 4, 'wall')
    assert not [o for o in outputs if o.name.startswith('machines-')]
    assert 'machines-*: one machine only' in skipped


# ----------------------------------------------------------------------
# A kernel is its export
# ----------------------------------------------------------------------

def test_a_roofline_draws_one_equation_and_nothing_of_another(tmp_path):
    """`gpu_derivative` is a kernel of both equations; each roofline has
    the points of its own, told apart here by their intensity."""
    rows = [_point('gpu_derivative', 'A', o, 0.5, equation='elastic',
                   intensity=1.0) for o in (3, 4)]
    rows += [_point('gpu_derivative', 'A', o, 0.5, equation='viscoelastic',
                    intensity=4.0) for o in (3, 4)]
    figures, skipped = publish.figure_rooflines(
        _tree(tmp_path, rows), ['gpu_derivative'], publish.Styles())
    assert not skipped
    by = {o.name: o for o in figures}
    assert set(by) == {'roofline-A-elastic-f64', 'roofline-A-viscoelastic-f64'}
    assert {round(r['intensity'], 9)
            for r in by['roofline-A-elastic-f64'].rows} == {1.0}
    assert {round(r['intensity'], 9)
            for r in by['roofline-A-viscoelastic-f64'].rows} == {4.0}
    assert all(r['fraction'] == pytest.approx(0.5)
               for o in figures for r in o.rows)


def test_a_ramp_up_needs_a_sweep_and_says_so(tmp_path):
    rows = [_point('gpu_volume', 'A', 4, 0.5, batch=b) for b in (4096, 65536)]
    figures, tables, skipped = publish.figure_rampup(
        _tree(tmp_path, rows), ['gpu_volume'], publish.Styles(), 'wall', 4)
    assert figures == [] and tables == []
    assert any('--batches 16,32,' in s for s in skipped)


# ----------------------------------------------------------------------
# From the exports alone
# ----------------------------------------------------------------------

def test_the_kernel_table_has_a_formula_for_every_default_kernel():
    import describe
    kernels = list(publish.DEFAULT_KERNELS)
    described = describe.describe_all([BENCH / 'data'], kernels)
    out = publish.table_kernels(described, kernels, order=4)
    assert out is not None
    rows = {(r['equation'], r['kernel']): r for r in out.rows}
    for equation, step in publish.STEP.items():
        for kernel in step:
            row = rows[(equation, kernel)]
            assert row['order'] == 4 and row['formula'] and row['yateto']
    intensity = publish.table_intensity(described, kernels)
    assert {r['precision'] for r in intensity.rows} == {'s', 'd'}
    assert all(r['intensity_dense'] > 0 for r in intensity.rows)


def test_the_kernel_table_names_seissols_kernel_under_each_label():
    """A label is traced to SeisSol's kernel in the kernel table: SeisSol's
    name under each label, in the secondary ink, under a heading that says
    whose name it is; the CSV keeps the workloads, as the data has them."""
    import describe
    kernels = list(publish.DEFAULT_KERNELS)
    out = publish.table_kernels(
        describe.describe_all([BENCH / 'data'], kernels), kernels, order=4)
    for k in kernels:
        assert (f'\\begin{{tabular}}[t]{{@{{}}l@{{}}}}\\texttt{{'
                f'{publish.kernel_label(k)}}} \\\\ {{\\color{{tfsecondary}}'
                f'\\texttt{{{publish.short(k)}}}}}\\end{{tabular}} & '
                ) in out.tex, k
    assert ('\\begin{tabular}[t]{@{}l@{}}Kernel \\\\ {\\color{tfsecondary}'
            'SeisSol}\\end{tabular} & Step & Computes & Ops & Steps \\\\'
            ) in out.tex
    assert {r['kernel'] for r in out.rows} == set(kernels)
    assert len(out.rows) == 11
    assert 'SeisSol\'s name under it' in out.caption


# ----------------------------------------------------------------------
# Local time stepping and the runs
# ----------------------------------------------------------------------

import seissolrun  # noqa: E402
from capture import Capture, Legacy, Piece  # noqa: E402

HEADER = ('"profilingId","localId","layerType","size","dynamicRuptureSize",'
          '"rank","localRank","timestep","updateFactor","runId"\n')


def _clustering_csv(tmp_path, layers, run_id='mesh'):
    lines = [f'{i},{k},"{kind}",{cells},0,0,0,{dt},2,"{run_id}"'
             for i, (k, kind, cells, dt) in enumerate(layers)]
    path = tmp_path / 'mesh-clustering.csv'
    path.write_text(HEADER + '\n'.join(lines) + '\n')
    return path


def _fit(arch, t0_us, c_ns, reading='time step'):
    return {'arch': arch, 'kernel': reading, 'equation': 'elastic',
            'order': 4, 'datatype': 'F64', 'clock': 'wall',
            't0_us': t0_us, 'ns_per_element': c_ns,
            'half_fit': t0_us * 1e3 / c_ns}


def test_a_clustering_is_priced_with_each_machines_launch_cost(tmp_path):
    clustering = seissolrun.read_clustering(_clustering_csv(
        tmp_path, [(0, 'Interior', 1000, 1.0), (1, 'Interior', 50000, 2.0),
                   (2, 'Interior', 200000, 4.0)]))
    series = publish.lts_series(
        [(clustering, Capture.from_tag('elastic-4-d-s1'))], [])
    fits = [_fit('A', 50.0, 2.0), _fit('A', 120.0, 2.0, 'time step, serial'),
            _fit('B', 200.0, 4.0)]
    figures, skipped = publish.figure_lts(series, fits, [], None)
    assert not skipped
    out, = figures
    speed = {r['arch']: r for r in out.rows if r['source'] == 'speedup'}
    assert speed['A']['ideal'] == pytest.approx(clustering.ideal_speedup())
    assert speed['A']['predicted_together'] == pytest.approx(
        clustering.predicted_speedup(50e3, 2.0))
    assert speed['A']['predicted_serial'] == pytest.approx(
        clustering.predicted_speedup(120e3, 2.0))
    assert speed['B']['predicted_serial'] is None
    halves = {r['arch']: r for r in out.rows if r['source'] == 'kernels'}
    # n-half 25 000 cells on A: the first cluster's updates are below it.
    updates = [1000 / 1.0, 50000 / 2.0, 200000 / 4.0]
    assert halves['A']['updates_below'] == pytest.approx(
        updates[0] / sum(updates))
    assert 'ybar interval' in out.tex and r'\texttt{A}' in out.tex
    assert 'synthetic' not in out.caption


def test_without_launch_costs_the_clustering_is_still_drawn(tmp_path):
    clustering = seissolrun.read_clustering(
        publish.SYNTHETIC_CLUSTERING)
    series = publish.lts_series(
        [(clustering, Capture.from_tag('elastic-4-d-s1'))], [])
    figures, skipped = publish.figure_lts(series, [], [], None)
    assert len(figures) == 1 and 'synthetic, not from a mesh' in \
        figures[0].caption
    assert any('no time step was swept' in s for s in skipped)


def test_a_clustering_argument_names_its_kernels(tmp_path):
    path = _clustering_csv(tmp_path, [(0, 'Interior', 10, 1.0)])
    clustering, capture = publish.clustering_arg(f'{path}@viscoelastic-6-s',
                                                 4)
    assert capture.tag == 'viscoelastic-6-s-s1' and clustering.name == 'mesh'
    clustering, capture = publish.clustering_arg('synthetic', 3)
    assert clustering.synthetic and capture.tag == 'elastic-3-d-s1'
    with pytest.raises(SystemExit):
        publish.clustering_arg(f'{path}@nonsense', 4)
    with pytest.raises(SystemExit, match='--clustering'):
        publish.clustering_arg(f'{tmp_path / "absent.csv"}@elastic-4-d', 4)


def _summary(tmp_path, name, arch, *, clusters=1, seconds=100.0,
             config='elastic-linearck-o4-f64-stroud'):
    blob = {
        'schema': seissolrun.SCHEMA, 'status': 'completed',
        'build': {'deviceArch': arch, 'deviceBackend': 'cuda'},
        'configurations': [config], 'parallel': {'ranks': 2},
        'mesh': {'cells': {'sum': 1000.0}},
        'simulation': {'startTime': 0.0, 'endTime': 1.0,
                       'cellUpdates': 4e9},
        'time': {'simulation': {'total': {'max': seconds,
                                          'mean': seconds},
                                'io': {'mean': 5.0},
                                'outsideKernels': {'mean': 10.0}}},
        'kernels': {'regions': {
            'computeLocalIntegration': {'time': {'mean': 50.0}},
            'computeNeighboringIntegration': {'time': {'mean': 25.0}}}},
        'lts': {'clusters': [{'id': i, 'timestep': 2.0 ** i, 'cells': 500}
                             for i in range(clusters)]}}
    (tmp_path / f'{name}-summary.json').write_text(json.dumps(blob))


def test_what_the_runs_got_through_and_where_their_time_went(tmp_path):
    _summary(tmp_path, 'a', 'sm_90', seconds=100.0)
    _summary(tmp_path, 'b', 'gfx90a', seconds=200.0)
    runs = seissolrun.collect_runs([tmp_path])
    throughput, = publish.figure_throughput(runs)
    rates = {r['arch']: r['updates_per_s_per_rank'] for r in throughput.rows}
    assert rates == {'sm_90': pytest.approx(4e9 / 100 / 2),
                     'gfx90a': pytest.approx(4e9 / 200 / 2)}
    split, = publish.figure_timesplit(runs)
    first = next(r for r in split.rows if r['arch'] == 'sm_90')
    assert first['other_s'] == pytest.approx(100 - 50 - 25 - 10 - 5)
    assert 'xbar stacked' in split.tex


# ----------------------------------------------------------------------
# Fusion, the cascade, and what explains the curves
# ----------------------------------------------------------------------

def _split_run(tmp_path, rows):
    """The split suite's run, beside the main one as `evaluate.py` lays
    them out: every row from one binary."""
    d = tmp_path / 'A' / 'split' / 'elastic-4-d-s1'
    d.mkdir(parents=True)
    (d / 'bench.json').write_text(json.dumps({'run': {'suite': 'split'},
                                              'results': [
        dict(r, unit='seissolsplit-cuda-A-f64-baseline') for r in rows]}))


def test_the_pieces_of_a_kernel_are_added_up_against_it(tmp_path):
    """Against the whole kernel of their own run, not against the main
    run's measurement of it, which is another clock."""
    main, split = [], []
    for batch in (256, 65536):
        main.append(dict(_point('gpu_volume', 'A', 4, 0.5, batch=batch),
                         wall_ns=4000.0 * batch / 256))
        split.append(dict(_point(Piece('gpu_volume', 0, 1).name, 'A', 4,
                                 0.5, batch=batch),
                          wall_ns=1000.0 * batch / 256))
        for i in range(3):
            split.append(dict(_point(Piece('gpu_volume', i, 3).name, 'A', 4,
                                     0.5, batch=batch),
                              wall_ns=500.0 * batch / 256, bytes=2e9))
    _split_run(tmp_path, split)
    out, = publish.figure_fusion(_tree(tmp_path, main), ['gpu_volume'],
                                 'wall')[0]
    entry, = out.rows
    assert (entry['batch_large'], entry['batch_small']) == (65536, 256)
    assert entry['ratio_large'] == pytest.approx(1.5)
    assert entry['ratio_small'] == pytest.approx(1.5)
    assert entry['bytes_ratio'] == pytest.approx(6.0)


def test_no_pieces_say_where_to_get_them(tmp_path):
    made, why = publish.figure_fusion(
        _tree(tmp_path, [_point('gpu_volume', 'A', 4, 0.5)]),
        ['gpu_volume'], 'wall')
    assert made == [] and 'seissolsplit' in why[0]


def test_pieces_without_their_whole_kernel_in_the_run_say_so(tmp_path):
    _split_run(tmp_path, [_point(Piece('gpu_volume', i, 2).name, 'A', 4,
                                 0.5, batch=256) for i in range(2)])
    made, why = publish.figure_fusion(
        _tree(tmp_path, [_point('gpu_volume', 'A', 4, 0.5, batch=256)]),
        ['gpu_volume'], 'wall')
    assert made == [] and 'same run' in why[0]


# ----------------------------------------------------------------------
# Against the generators before TensorForge
# ----------------------------------------------------------------------

#: A time per launch of each configuration of the legacy comparison at a
#: batch of 256: TensorForge whole, at the old generators' launches and one
#: per operation, and the old generators at both.
LEGACY_NS = {'baseline': 1000.0, 'chains': 1500.0,
             'gemmforge-chainforge': 3000.0, 'ops': 2000.0,
             'gemmforge': 5000.0}


def _legacy_rows(arch='A', order=4, kernel='gpu_volume',
                 batches=(256, 65536), times=LEGACY_NS):
    """The legacy suite's rows of one kernel, from one binary per
    configuration, the old generators' moving twice the bytes."""
    rows = []
    for config, ns in times.items():
        for batch in batches:
            rows.append(dict(
                _point(Legacy(kernel).name, arch, order, 0.5, batch=batch,
                       config=config, nonzero_flops=6e8,
                       launches={'gemmforge-chainforge': 8,
                                 'gemmforge': 23}.get(config, 1)),
                wall_ns=ns * batch / 256, event_ns=ns * batch / 256,
                bytes=(2e9 if config != 'baseline' else 1e9) * batch / 256,
                unit=f'seissolforge-cuda-{arch}-f64-{config}'))
    return rows


def _legacy_run(tmp_path, rows, arch='A'):
    """The legacy suite's run, beside the main one as `evaluate.py` lays
    them out."""
    d = tmp_path / arch / 'forge' / 'elastic-4-d-s1'
    d.mkdir(parents=True)
    (d / 'bench.json').write_text(json.dumps(
        {'run': {'suite': 'seissolforge'}, 'results': rows}))


def test_the_old_generators_part_into_fusion_and_code(tmp_path):
    """What SeisSol gained, and the two steps it parts into, which multiply
    to it: against its own run's `baseline`, not the main run's."""
    _legacy_run(tmp_path / 'runs', _legacy_rows())
    field = _tree(tmp_path / 'runs', [_point('gpu_volume', 'A', 4, 0.9)])
    (out,), skipped = publish.figure_legacy(field, ['gpu_volume'], 'wall')
    assert not skipped
    entry, = out.rows
    assert (entry['batch_large'], entry['batch_small']) == (65536, 256)
    assert entry['total_large'] == pytest.approx(3.0)
    assert entry['total_small'] == pytest.approx(3.0)
    assert entry['fusion'] == pytest.approx(1.5)
    assert entry['code'] == pytest.approx(2.0)
    assert entry['fusion'] * entry['code'] == pytest.approx(
        entry['total_large'])
    assert (entry['fusion_ops'], entry['code_ops']) == (
        pytest.approx(2.0), pytest.approx(2.5))
    assert (entry['launches_chains'], entry['launches_ops']) == (8, 23)
    assert entry['bytes_chains'] / entry['bytes_fused'] == pytest.approx(2)
    assert out.name == 'legacy-A-elastic-f64'


@pytest.mark.parametrize('kind', ['columns', 'bars', 'fusionbars'])
def test_the_old_generators_upright_and_as_bars(tmp_path, kind):
    """The same comparison stood upright and as bars: fusing, the code and
    the total they multiply to (or fusing and the total alone), at the
    largest launch -- the smallest left out -- the kernels along the
    bottom, the ratios up a log axis."""
    _legacy_run(tmp_path / 'runs', _legacy_rows())
    field = _tree(tmp_path / 'runs', [_point('gpu_volume', 'A', 4, 0.9)])
    make = {'columns': publish.figure_legacy_columns,
            'bars': publish.figure_legacy_bars,
            'fusionbars': publish.figure_legacy_fusionbars}[kind]
    (out,), skipped = make(field, ['gpu_volume'], 'wall')
    assert not skipped
    assert out.name == f'legacy-{kind}-A-elastic-f64'
    entry, = out.rows
    assert entry['fusion'] * entry['code'] == pytest.approx(
        entry['total_large'])
    assert 'ymode=log' in out.tex and 'xmode=log' not in out.tex
    assert out.tex.count('\\addplot') == (2 if kind == 'fusionbars'
                                           else 3)
    assert ('\\addlegendentry{the code}' in out.tex) == (
        kind != 'fusionbars')
    assert '\\addlegendentry{total}' in out.tex
    assert 'all of it' not in out.tex
    # The kernel's name under its own orders, broken at its words.
    assert '{volume}' in out.tex and 'align=center' in out.tex
    assert ('ybar' in out.tex) == (kind != 'columns')
    assert 'smallest' not in out.caption.split('largest launch')[0]


def test_without_the_old_generators_say_where_to_get_them(tmp_path):
    made, why = publish.figure_legacy(
        _tree(tmp_path, [_point('gpu_volume', 'A', 4, 0.5)]),
        ['gpu_volume'], 'wall')
    assert made == [] and 'seissolforge' in why[0]


def test_the_old_generators_stay_out_of_every_other_figure(tmp_path):
    """The legacy runs have configurations of their own and their kernels a
    name of their own: the configurations figure draws the main run's, and
    what making the kernels cost leaves theirs out."""
    _legacy_run(tmp_path / 'runs', _legacy_rows())
    main = [_point('gpu_volume', 'A', 4, e, config=c)
            for c, e in (('baseline', 0.5), ('tensor-cores', 0.6))]
    field = _tree(tmp_path / 'runs', main)
    out, = publish.figure_configs(field, ['gpu_volume'])
    assert {r['config'] for r in out.rows} == {'tensor-cores'}
    assert out.tex.count('\\addplot') == 1
    manifests = [{'workload': w, 'arch': 'A', 'datatype': 'F64',
                  'config': 'baseline', 'capture': 'elastic-4-d-s1',
                  'error': '', 'generate_s': 1.0}
                 for w in ('gpu_volume', Legacy('gpu_volume').name)]
    table, = publish.table_buildcost(manifests, field)
    assert table.rows[0]['kernels'] == 1


def test_the_arrow_rises_by_the_speedup_and_runs_by_the_bytes(tmp_path):
    """On the flops the operation needs for both, since the count a kernel
    issues is TensorForge's to know: the arrow's rise is the speed-up and
    its run what the launches between the old kernels move."""
    _legacy_run(tmp_path / 'runs', _legacy_rows())
    field = _tree(tmp_path / 'runs', [_point('gpu_volume', 'A', 4, 0.9)])
    (out,), skipped = publish.figure_legacy_roofline(
        field, ['gpu_volume'], publish.Styles())
    assert not skipped
    row, = out.rows
    assert row['flops'] == 'nonzero'
    assert row['speedup'] == pytest.approx(3.0)
    assert row['bytes_ratio'] == pytest.approx(2.0)
    assert '-stealth' in out.tex
    table, = publish.table_legacy(field, ['gpu_volume'])
    assert table.name == 'legacy-elastic-f64'
    assert table.rows[0]['launches_chains'] == 8


def _legacy_step_rows(arch, t0, order=4, batches=(256, 1024, 4096),
                      kernels=ELASTIC_STEP):
    """The legacy suite's rows of a time step's kernels: every launch
    `t0 + 2 ns n` built by TensorForge, twice that by the old generators."""
    return [dict(_point(Legacy(k).name, arch, order, 0.5, batch=b,
                        config=config), wall_ns=scale * (t0 + 2.0 * b))
            for k in kernels
            for config, scale in (('baseline', 1.0),
                                  (publish.LEGACY_CONFIG, 2.0))
            for b in batches]


def test_the_time_step_against_the_old_generators_ramps_up(tmp_path):
    """Both builds' step from the legacy run alone -- not from the main
    run's TensorForge, timed in other processes -- per element, and theirs
    over TensorForge's.  An order the legacy runs measured without a whole
    step says so."""
    for arch, t0 in (('A', 5000.0), ('B', 20000.0)):
        _legacy_run(tmp_path / 'runs', _legacy_step_rows(arch, t0)
                    + _legacy_step_rows(arch, t0, order=3,
                                        kernels=ELASTIC_STEP[:1]), arch=arch)
    main = [dict(_point(k, a, 4, 0.5, batch=b), wall_ns=1.0)
            for k in ELASTIC_STEP for a in 'AB' for b in (256, 1024, 4096)]
    field = _tree(tmp_path / 'runs', main)
    out, skipped = publish.figure_legacy_rampup(
        field, list(ELASTIC_STEP), publish.Machines(field), 'wall')
    assert skipped == ['legacy-rampup: no time step timed by both builds in '
                       'one run, each kernel at three batches or more, at '
                       'elastic-f64-o3']
    fig, = out
    assert fig.name == 'legacy-rampup-elastic-f64-o4'
    by = {(r['arch'], r['config'], r['batch']): r for r in fig.rows}
    tf = by[('A', 'baseline', 1024)]
    assert tf['ns_per_element'] == pytest.approx(7 * (5000.0 + 2048.0) / 1024)
    assert tf['ns_per_element_serial'] == pytest.approx(
        (3 * (5000.0 + 2048.0) + 16 * (5000.0 + 512.0)) / 1024)
    assert by[('A', 'baseline', 256)]['ns_per_element_serial'] is None
    assert by[('B', publish.LEGACY_CONFIG, 4096)]['ns_per_element'] == \
        pytest.approx(2 * 7 * (20000.0 + 8192.0) / 4096)
    assert all(r['speedup'] == pytest.approx(2.0) for r in fig.rows)
    assert tf['half_fit'] == pytest.approx(5000.0 / 2)
    assert tf['t0_us'] == pytest.approx(7 * 5.0)
    assert by[('B', publish.LEGACY_CONFIG, 256)]['half_fit'] == \
        pytest.approx(20000.0 / 2)
    # A machine each and an empty place, to fill the first column of three,
    # then a column of the two builds.
    assert fig.tex.count('\\addlegendentry') == 5
    assert fig.tex.count('empty legend') == 1
    assert '\\addlegendentry{gemmforge-chainforge}' in fig.tex
    assert 'densely dashed' in fig.tex and 'log basis y=2' in fig.tex


def test_the_proxy_figure_per_machine(tmp_path):
    """SeisSol's proxy figure from the benchmark: the step's dense flops,
    counted from TensorForge's rows for both builds -- the old generators'
    rows say three times as many here and are not read -- over its time;
    against the time of a step at every n, against n above a thousand, at
    the order the legacy comparison ran nearest the one asked for.  A
    machine without the comparison draws TensorForge alone, from its main
    run."""
    for arch, t0 in (('A', 5000.0), ('B', 20000.0)):
        _legacy_run(tmp_path / 'runs', [
            dict(r, flops=(1000.0 if r['config'] == 'baseline' else 3000.0)
                 * r['batch'], nonzero_flops=400.0 * r['batch'])
            for r in _legacy_step_rows(arch, t0)], arch=arch)
    main = [dict(_point(k, 'C', 4, 0.5, batch=b), wall_ns=8000.0 + 2.0 * b,
                 flops=1000.0 * b, nonzero_flops=400.0 * b)
            for k in ELASTIC_STEP for b in (256, 1024, 4096)]
    field = _tree(tmp_path / 'runs', main)
    out, skipped = publish.figure_steprate(
        field, list(ELASTIC_STEP), publish.Machines(field), 'wall', 6)
    assert not skipped
    by = {o.name: o for o in out}
    assert set(by) == {f'steprate-{form}{kind}{m}-elastic-f64-o4'
                       for form in ('', 'hw-', 'nz-')
                       for kind in ('time-', 'size-', '') for m in 'ABC'}
    rows = {(r['config'], r['batch']): r
            for r in by['steprate-time-A-elastic-f64-o4'].rows}
    tf, old = rows[('baseline', 1024)], rows[(publish.LEGACY_CONFIG, 1024)]
    # Seven launches of t0 + 2 n and of 1000 n flops: n / (t0 + 2 n)
    # TFLOP/s, and half that for the old generators' twice the time.
    assert tf['hw_tflops'] == pytest.approx(1024 / (5000.0 + 2048.0))
    assert old['hw_tflops'] == pytest.approx(tf['hw_tflops'] / 2)
    assert old['hw_flops_per_element'] == pytest.approx(7000.0)
    assert tf['nz_tflops'] == pytest.approx(0.4 * tf['hw_tflops'])
    assert tf['step_s'] == pytest.approx(7 * (5000.0 + 2048.0) * 1e-9)
    assert {r['batch'] for r in by['steprate-size-A-elastic-f64-o4'].rows
            } == {1024, 4096}
    tex = by['steprate-time-A-elastic-f64-o4'].tex
    # The rate's axis from a little under the lowest rate, so that its mark
    # stands clear of the axis line.
    lowest = min(r['hw_tflops'] for r in rows.values())
    ymin = float(re.search(r'ymin=([0-9.e+-]+)', tex).group(1))
    assert lowest / 2 < ymin < lowest
    # A gray line per n, and n at every fourth power of two.
    assert tex.count('forget plot') == 3
    assert '{$2^{8}$}' in tex and '{$2^{12}$}' in tex
    assert '$2^{10}$' not in tex
    assert '\\addlegendentry{ChainForge}' in tex
    alone = by['steprate-time-C-elastic-f64-o4']
    assert {r['config'] for r in alone.rows} == {'baseline'}
    assert 'ChainForge' not in alone.tex and 'forget plot' not in alone.tex
    assert by['steprate-A-elastic-f64-o4'].tex.count(
        '\\begin{tikzpicture}') == 2
    assert 'group size=2 by 1' in by['steprate-hw-A-elastic-f64-o4'].tex


def test_the_proxy_figure_reads_both_counts(tmp_path):
    """In its first form the nonzero count is a second ordinate on the
    right of every panel: an axis without plots laid over the one that has
    them, its range the left one's times the nonzero flops over the dense
    -- 0.4 here -- so that it reads the same curves in the other count.
    The other two forms have one ordinate each, the dense count's and the
    nonzero count's, over the same limits in their count."""
    _legacy_run(tmp_path / 'runs', [
        dict(r, flops=1000.0 * r['batch'], nonzero_flops=400.0 * r['batch'])
        for r in _legacy_step_rows('A', 5000.0)], arch='A')
    field = _tree(tmp_path / 'runs', [_point('gpu_volume', 'A', 4, 0.5)])
    out, _ = publish.figure_steprate(field, list(ELASTIC_STEP),
                                     publish.Machines(field), 'wall', 4)
    by = {o.name: o.tex for o in out}
    assert len(by) == 9

    def limits(tex):
        return [(float(lo), float(hi)) for lo, hi in re.findall(
            r'ymin=([0-9.e+-]+), ymax=([0-9.e+-]+)', tex)]

    for kind, panels in (('time-', 1), ('size-', 1), ('', 2)):
        both, hw, nz = (by[f'steprate-{form}{kind}A-elastic-f64-o4']
                        for form in ('', 'hw-', 'nz-'))
        # The plotted axis and its scale, a pair per panel -- each limit
        # written to six digits.
        pairs = limits(both)
        assert len(pairs) == 2 * panels
        for (lo, hi), (nlo, nhi) in zip(pairs[::2], pairs[1::2]):
            assert hi > lo
            assert (nlo, nhi) == (pytest.approx(0.4 * lo, rel=2e-5),
                                  pytest.approx(0.4 * hi, rel=2e-5))
        assert both.count('ylabel={NZ-TFLOP/s}') == panels
        assert both.count('ylabel={HW-TFLOP/s}') == panels
        assert both.count('axis y line*=right') == panels
        assert 'the scale 0.4000 times the left one' in both
        # One count each, over the same limits in its count.
        assert limits(hw) == pairs[::2] and limits(nz) == pairs[1::2]
        assert 'NZ-TFLOP/s' not in hw and 'HW-TFLOP/s' not in nz
        assert 'axis y line' not in hw + nz
    assert re.search(r'ymin=0, ymax=', by['steprate-size-A-elastic-f64-o4'])
    # The nonzero form draws the nonzero rate: TensorForge's at 1024, 0.4
    # times the dense one, n / (t0 + 2 n) TFLOP/s.
    assert (f' {0.4 * 1024 / 7048:.6g} '
            in by['steprate-nz-time-A-elastic-f64-o4'])
    assert "over the step's time" in by['steprate-nz-time-A-elastic-f64-o4']
    # Every form's time axis from a tenth of a decade beyond the slowest
    # step, its mark clear of the axis line, to a share of the range left
    # of the quickest -- a third with both ordinates, 0.15 with one.
    seconds = [r['step_s'] for o in out
               if o.name == 'steprate-time-A-elastic-f64-o4' for r in o.rows]
    for form, share in (('', 0.35), ('hw-', 0.15), ('nz-', 0.15)):
        left, right = map(float, re.search(
            r'xmin=([0-9.e+-]+), xmax=([0-9.e+-]+)',
            by[f'steprate-{form}time-A-elastic-f64-o4']).groups())
        assert right == pytest.approx(max(seconds) * 10 ** 0.1, rel=1e-5)
        assert left == pytest.approx(
            min(seconds) / (right / min(seconds)) ** share, rel=1e-5)
    # With both ordinates the plot is narrow: a label at every second
    # decade -- the one decade here -- and n at every fourth power of two;
    # the forms of one count keep their ticks.
    both = by['steprate-time-A-elastic-f64-o4']
    assert 'xtick={0.0001}' in both and 'xticklabels={$10^{-4}$}' in both
    assert 'xticklabels' not in by['steprate-hw-time-A-elastic-f64-o4']
    assert 'xtick={4096}' in by['steprate-size-A-elastic-f64-o4']
    assert 'xtick={1024,4096}' in by['steprate-hw-size-A-elastic-f64-o4']


def test_the_cascade_puts_the_most_efficient_machine_first(tmp_path):
    rows = [_point('gpu_volume', a, 4, e)
            for a, e in (('A', 0.25), ('B', 0.5), ('C', 1.0))]
    out, = publish.figure_cascade(_tree(tmp_path, rows), ['gpu_volume'], 4,
                                  publish.Styles())
    assert [r['arch'] for r in out.rows] == ['C', 'B', 'A']
    assert [r['pp_first'] for r in out.rows] == pytest.approx(
        [1.0, 2 / 3, 3 / 7])


def test_lanes_and_resources_come_from_what_the_build_recorded(tmp_path):
    # On NVIDIA the stack frame lands under `scratchsize`, and it holds more
    # than spills: what spilled is the traffic, as the ranking reads it.
    rows = [_point('gpu_volume', 'A', o, 0.5, executed_flops=2e9,
                   nonzero_flops=1e9 * share, lanes=32,
                   static={'vgprs': 40 * o, 'spillstores': 16 * (o - 3),
                           'spillloads': 16 * (o - 3), 'scratchsize': 64},
                   code_bytes=30000 * o, icache_bytes=131072)
            for o, share in ((3, 0.25), (4, 0.5))]
    styles = publish.Styles()
    fieldset = _tree(tmp_path, rows)
    lanes, = publish.figure_lanes(fieldset, ['gpu_volume'], styles)
    assert [(r['order'], r['needed_of_issued'], r['dense_of_issued'])
            for r in lanes.rows] == [(3, 0.125, 0.5), (4, 0.25, 0.5)]
    resources, = publish.figure_resources(fieldset, ['gpu_volume'], styles)
    assert {(r['order'], r['registers'], r['spilled_bytes'],
             r['code_bytes']) for r in resources.rows} == {
        (3, 120, 0, 90000), (4, 160, 32, 120000)}
    assert '128\\,KiB, the rule' in resources.caption


def test_double_against_single_beside_the_machines_rates(tmp_path):
    rows = [_point('gpu_volume', 'A', 4, 0.5, precision=p, intensity=i)
            for p, i in (('d', 1.0), ('s', 2.0))]
    out, = publish.figure_precision(
        _tree(tmp_path, rows, datatypes=('F64', 'F32')), ['gpu_volume'])
    row, = out.rows
    # Same rate on a memory roof, half the bytes: twice as fast in single.
    assert row['f64_over_f32'] == pytest.approx(2.0)
    assert '(FMA 2.0:1)' in out.tex


def test_fused_simulations_per_simulation(tmp_path):
    rows = [_point('gpu_volume', 'A', 4, 0.5, simulations=1),
            dict(_point('gpu_volume', 'A', 4, 0.5, simulations=8),
                 event_ns=4 * _point('gpu_volume', 'A', 4, 0.5)['event_ns'])]
    out, = publish.figure_simulations(_tree(tmp_path, rows), ['gpu_volume'],
                                      4, publish.Styles())
    assert [(r['simulations'], r['speedup']) for r in out.rows] == [
        (1, 1.0), (8, pytest.approx(2.0))]


def test_traffic_is_matched_to_the_run_by_arch_and_symbol(tmp_path):
    """The symbol is a digest of the source, which another architecture of
    the same backend can share: a profile counts for the machine it ran
    on."""
    rows = [_point('gpu_volume', 'A', 4, 0.5, batch=b, symbol='kernel_x')
            for b in (1024, 65536)]
    for r in rows:
        r['bytes'] = 1000.0 + 100.0 * r['batch']
    fieldset = _tree(tmp_path, rows)
    for arch, read in (('A', 600000.0), ('B', 9e9)):
        profile = tmp_path / arch / 'profiles' / 'profile.json'
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({
            'batch': 4096,
            'device': {'spec': {'backend': 'cuda', 'arch': arch}},
            'collections': [
                {'workload': 'gpu_volume', 'symbol': 'kernel_x',
                 'rows': [{'duration_ns': 5.0, 'dram_read_bytes': read,
                           'dram_write_bytes': 211400.0}]}]}))
    profiles = publish._profiles([tmp_path])
    assert profiles[('A', 'kernel_x')] == (811400.0, 4096)
    out, = publish.figure_traffic(fieldset, profiles, ['gpu_volume'])
    row, = out.rows
    assert row['compulsory_bytes'] == pytest.approx(1000 + 100 * 4096)
    assert row['ratio'] == pytest.approx(811400 / 410600)


def test_a_profile_counts_for_the_machine_of_its_backend(tmp_path):
    """One GPU under two backends is two machines; the profile names the
    GPU, and the kernel's symbol tells the backends apart."""
    rows = [dict(_point('gpu_volume', 'pvc', 4, 0.5, batch=b,
                        symbol=f'kernel_{backend}'), backend=backend)
            for backend in ('oneapi', 'esimd') for b in (1024, 65536)]
    for r in rows:
        r['bytes'] = 1000.0 + 100.0 * r['batch']
    fieldset = _tree(tmp_path, rows)
    profile = tmp_path / 'pvc' / 'profiles' / 'profile.json'
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({
        'batch': 4096,
        'device': {'spec': {'backend': 'oneapi', 'arch': 'pvc'}},
        'collections': [
            {'workload': 'gpu_volume', 'symbol': 'kernel_esimd',
             'rows': [{'duration_ns': 5.0, 'dram_read_bytes': 600000.0,
                       'dram_write_bytes': 211400.0}]}]}))
    out, = publish.figure_traffic(fieldset, publish._profiles([tmp_path]),
                                  ['gpu_volume'])
    assert out.name == 'traffic-esimd-pvc-elastic-f64'
    assert '(esimd)' in out.caption


def test_what_making_the_kernels_cost_is_summed_per_export(tmp_path):
    manifest = [{'workload': w, 'arch': 'A', 'datatype': 'F64',
                 'config': 'baseline', 'capture': 'elastic-4-d-s1',
                 'error': '', 'generate_s': g, 'compile_s': 10.0,
                 'object_bytes': 2 ** 20, 'code_bytes': c,
                 'icache_bytes': 131072}
                for w, g, c in (('a', 1.5, 1024), ('b', 2.5, 4096))]
    manifest.append(dict(manifest[0], workload='c', error='refused'))
    # Not a kernel of the build: a piece of the split suite.
    manifest.append(dict(manifest[0], workload=Piece('a', 0, 2).name))
    fieldset = _tree(tmp_path, [_point('gpu_volume', 'A', 4, 0.5)],
                     manifest=manifest)
    # The whole configuration, built by another run: `a` again, and `d`.
    build = tmp_path / 'A' / 'build' / 'elastic-4-d-s1'
    build.mkdir(parents=True)
    (build / 'bench.json').write_text(json.dumps({
        'run': {'suite': 'test'}, 'results': [],
        'manifest': [dict(manifest[0], compile_s=None),
                     dict(manifest[1], workload='d')]}))
    out, = publish.table_buildcost(publish._manifests([tmp_path]), fieldset)
    row, = out.rows
    assert (row['kernels'], row['generate_s'], row['compile_s'],
            row['object_bytes'], row['largest_code_bytes']) == (
        3, 6.5, 30.0, 3 * 2 ** 20, 4096)
    assert '128' in out.caption and row['suite'] == 'test'


def test_the_builds_of_two_backends_on_one_gpu_cost_apart(tmp_path):
    """SPMD and ESIMD make kernels of the same names on one GPU: each
    machine its own build cost (`compare.Field.split_backends`)."""
    rows = [dict(_point('gpu_volume', 'pvc', 4, 0.5), backend=b)
            for b in ('oneapi', 'esimd')]
    manifest = [{'workload': 'gpu_volume', 'arch': 'pvc', 'backend': b,
                 'datatype': 'F64', 'config': 'baseline',
                 'capture': 'elastic-4-d-s1', 'error': '', 'generate_s': g,
                 'compile_s': 10.0, 'object_bytes': 2 ** 20,
                 'code_bytes': 1024, 'icache_bytes': 131072}
                for b, g in (('oneapi', 1.0), ('esimd', 3.0))]
    fieldset = _tree(tmp_path, rows, manifest=manifest)
    out = {o.name: o for o in publish.table_buildcost(
        publish._manifests([tmp_path]), fieldset)}
    assert sorted(out) == ['buildcost-esimd-pvc', 'buildcost-oneapi-pvc']
    assert out['buildcost-esimd-pvc'].rows[0]['generate_s'] == 3.0
    assert '(esimd)' in out['buildcost-esimd-pvc'].caption


# ----------------------------------------------------------------------
# Which side of a machine's ridge
# ----------------------------------------------------------------------

def test_a_mark_says_which_side_of_the_ridge_and_how_far():
    ratios = (0.01, 0.125, 0.3, 0.5, 0.99, 1.0, 1.99, 2.0, 7.9, 8.0, 100.0)
    assert [publish.bound_step(r) for r in ratios] == \
        [1, 2, 2, 3, 3, 5, 5, 6, 6, 7, 7]


def test_the_intensity_is_marked_against_each_machines_ridge(tmp_path):
    """The volume kernel at order 6 needs 3.78 flop per byte in double, its
    destination read back as well as written: under A's ridge of 10, by
    more than half, and over B's of 2.5, by less than twice -- and A stands
    first, as in the machines table, though B's ridge is the lower."""
    import dataclasses
    import describe
    kernels = ['gpu_volume', 'gpu_derivative']
    field = _tree(tmp_path, [_point('gpu_volume', a, 4, 0.5) for a in 'AB'],
                  datatypes=('F64', 'F32'))
    c = field.ceilings[('B', 'F64')]
    field.ceilings[('B', 'F64')] = dataclasses.replace(
        c, flops_per_s=c.flops_per_s / 4)
    described = describe.describe_all([BENCH / 'data'], kernels)
    out, skipped = publish.table_bound(described, kernels, field)
    assert not skipped
    assert [o.name for o in out] == ['bound-f32', 'bound-f64']
    f64 = out[1]
    at = {(r['kernel'], r['order'], r['arch']): r for r in f64.rows
          if r['equation'] == 'elastic'}
    assert at[('gpu_volume', 6, 'A')]['intensity'] == pytest.approx(
        3.78, rel=1e-2)
    assert at[('gpu_volume', 6, 'A')]['step'] == 2
    assert at[('gpu_volume', 6, 'B')]['step'] == 5
    assert '\\tfbound{2}\\tfbound{5}' in f64.tex
    assert f64.caption.index('\\texttt{A}') < f64.caption.index(
        '\\texttt{B}')
    assert 'the operation needs' in f64.caption


def test_the_marks_stand_in_the_order_of_the_machines_table(tmp_path):
    """A bound table's caption names its marks by their place in the
    machines table, so they stand in its order -- by name, the numbers by
    value, `sm_80` before `sm_100` -- and not by ridge, which would put
    `sm_100`'s, an eighth of the others, first."""
    import dataclasses
    import describe
    machines = ('sm_100', 'sm_80', 'gfx942')
    field = _tree(tmp_path, [_point('gpu_volume', a, 4, 0.5)
                             for a in machines], datatypes=('F32',))
    c = field.ceilings[('sm_100', 'F32')]
    field.ceilings[('sm_100', 'F32')] = dataclasses.replace(
        c, flops_per_s=c.flops_per_s / 8)
    described = describe.describe_all([BENCH / 'data'], ['gpu_volume'])
    (f32,), _ = publish.table_bound(described, ['gpu_volume'], field)
    table = [r['arch'] for r in publish.table_machines(field).rows]
    assert table == ['gfx942', 'sm_80', 'sm_100']
    assert publish.Machines(field).names == table
    marks = [r['arch'] for r in f32.rows if (r['equation'], r['kernel'],
                                             r['order'])
             == ('elastic', 'gpu_volume', 6)]
    assert marks == table
    assert ('in the order of the machines table, with its ridge: gfx942 20, '
            'sm_80 20, sm_100 2.5') in f32.tex


# ----------------------------------------------------------------------
# What each machine did
# ----------------------------------------------------------------------

def test_each_ridge_is_the_fma_chain_over_the_triad_beside_it(tmp_path):
    """The machines table prints each precision's triad, the one its ridge
    divides by: with the triad over floats a fifth below the one over
    doubles, the single-precision ridge is 25 -- not the 20 that the faster
    triad, which the table used to print alone, would give."""
    import dataclasses
    field = _tree(tmp_path, [_point('gpu_volume', a, 4, 0.5)
                             for a in ('sm_100', 'sm_80')],
                  datatypes=('F64', 'F32'))
    for a in ('sm_100', 'sm_80'):
        c = field.ceilings[(a, 'F32')]
        field.ceilings[(a, 'F32')] = dataclasses.replace(c,
                                                         bytes_per_s=0.8e12)
    out = publish.table_machines(field)
    assert [r['arch'] for r in out.rows] == ['sm_80', 'sm_100']
    row = out.rows[0]
    assert (row['gbytes_triad_F32'], row['gbytes_triad_F64'],
            row['gbytes_bus']) == (pytest.approx(800.0),
                                   pytest.approx(1000.0),
                                   pytest.approx(1200.0))
    for dt in ('F32', 'F64'):
        assert row[f'ridge_{dt}'] == pytest.approx(
            row[f'tflops_{dt}'] * 1e3 / row[f'gbytes_triad_{dt}'])
    assert ('\\texttt{sm\\_80} & 20.0 & 10.0 & 800 & 1\\,000 & 1\\,200 & '
            '25.0 & 10.0 \\\\') in out.tex
    assert ('& \\multicolumn{2}{c}{FMA chain, TF/s} & '
            '\\multicolumn{2}{c}{triad, GB/s} & bus & '
            '\\multicolumn{2}{c}{ridge, flop/byte} \\\\') in out.tex
    assert ('\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-9}'
            in out.tex)
    assert 'Device & Arch & FP32 & FP64 & FP32 & FP64 & GB/s & FP32 & FP64' \
        in out.tex


def test_a_bus_the_runtime_reports_at_half_is_left_out(tmp_path):
    """The bus is twice the memory clock the runtime reports, which for the
    HBM3 of a gfx942 is half its rate: a dash in the machines table and
    none in its CSV, and the caption says why.  The MI210 beside it, gfx90a,
    keeps its bus."""
    rows = [dict(_point('gpu_volume', arch, 4, 0.5), device=device)
            for arch, device in (('gfx942', 'AMD Instinct MI300A'),
                                 ('gfx90a', 'AMD Instinct MI210'))]
    out = publish.table_machines(_tree(tmp_path, rows))
    by = {r['arch']: r for r in out.rows}
    assert by['MI300A']['gbytes_bus'] is None
    assert by['MI210']['gbytes_bus'] == pytest.approx(1200.0)
    assert '\\texttt{MI300A} & 10.0 & 1\\,000 & -- & 10.0 \\\\' in out.tex
    assert '\\texttt{MI210} & 10.0 & 1\\,000 & 1\\,200 & 10.0 \\\\' in out.tex
    assert 'left out for MI300A' in out.tex
    assert 'A dash for the bus of \\texttt{MI300A}' in out.caption


def test_a_roof_names_the_precision_the_machines_table_gives_it(tmp_path):
    """Each roofline's roofs are its precision's, labeled with it and with
    the numbers of the machines table: the triad over floats is not the
    one over doubles."""
    import dataclasses
    rows = [_point('gpu_volume', 'A', 4, 0.5, precision=p) for p in 'sd']
    field = _tree(tmp_path, rows, datatypes=('F64', 'F32'))
    c = field.ceilings[('A', 'F32')]
    field.ceilings[('A', 'F32')] = dataclasses.replace(c, bytes_per_s=0.8e12)
    figures, _ = publish.figure_rooflines(field, ['gpu_volume'],
                                          publish.Styles())
    by = {o.name: o for o in figures}
    assert ('{FP32 FMA chain 20.0\\,TFLOP/s \\\\ FP32 triad 800\\,GB/s}'
            in by['roofline-A-elastic-f32'].tex)
    assert ('{FP64 FMA chain 10.0\\,TFLOP/s \\\\ FP64 triad 1\\,000\\,GB/s}'
            in by['roofline-A-elastic-f64'].tex)
    assert 'as the machines table gives them' in by[
        'roofline-A-elastic-f32'].caption
    assert ' & 20.0 & 10.0 & 800 & 1\\,000 & ' in publish.table_machines(
        field).tex


def test_the_backends_of_one_gpu_share_its_ridge_and_its_mark(tmp_path):
    import describe
    rows = [dict(_point('gpu_volume', 'pvc', 4, 0.5), backend=b)
            for b in ('oneapi', 'esimd')]
    field = _tree(tmp_path, rows)
    described = describe.describe_all([BENCH / 'data'], ['gpu_volume'])
    out, skipped = publish.table_bound(described, ['gpu_volume'], field)
    assert skipped == ['bound-f32: no FP32 ceiling measured']
    f64, = out
    assert {r['arch'] for r in f64.rows} == {'pvc'}


# ----------------------------------------------------------------------
# The kernels drawn
# ----------------------------------------------------------------------

def _described(*kernels):
    import describe
    return describe.describe_all([BENCH / 'data'], kernels, costs=False)


def test_a_formula_is_drawn_with_what_the_kernel_reaches():
    """The volume kernel at order 4: the stiffness matrices as one family
    over the reach of all three, drawn with the first one's nonzeros; the
    time integral as the ten rows the kernel reads of it."""
    out = {o.name: o for o in publish.figure_operations(
        _described('gpu_volume', 'gpu_derivative'),
        ['gpu_derivative', 'gpu_volume'])}
    assert 'operations-elastic-o4' in out
    assert any(n.startswith('operations-viscoelastic-o4') for n in out)
    rows = [r for r in out['operations-elastic-o4'].rows
            if r['kernel'] == 'gpu_volume']
    by = {r['tensor']: r for r in rows}
    assert (by['Q']['rows'], by['Q']['cols']) == (20, 9)
    k = by['kDivM(0)']
    assert k['members'] == 'kDivM(0) kDivM(1) kDivM(2)'
    assert (k['rows'], k['cols'], k['shared'], k['nonzeros']) == (
        20, 10, True, 33)
    assert (by['I']['rows'], by['I']['cols'], by['I']['shared']) == (
        10, 9, False)
    # The recursion at its first step: the first derivative is ten rows.
    first = [r for r in out['operations-elastic-o4'].rows
             if r['kernel'] == 'gpu_derivative' and r['tensor'] == 'dQ(1)']
    assert first and first[0]['rows'] == 10
    assert '\\sum_{i=0}^{2}' in out['operations-elastic-o4'].tex


def test_a_time_step_taller_than_a_page_comes_in_parts():
    kernels = list(publish.DEFAULT_KERNELS)
    parts = [o for o in publish.figure_operations(_described(*kernels),
                                                  kernels)
             if o.name.startswith('operations-viscoelastic-o6')]
    assert [o.name for o in parts] == [
        f'operations-viscoelastic-o6-{i + 1}' for i in range(len(parts))]
    assert len(parts) > 1 and parts[0].rows and not parts[-1].rows
    # Every part says whose rows it holds, and what the colours mean.
    assert all('\\texttt{' in o.tex and 'each element its own' in o.tex
               for o in parts)
    # As even as that many parts can be: none of them a leftover.
    heights = [-min(float(y) for y in re.findall(r'\(-?[\d.]+,(-?[\d.]+)\)',
                                                  o.tex)) for o in parts]
    assert max(heights) <= publish._OPS_HEIGHT
    assert min(heights) > 0.75 * max(heights)


def test_the_shared_operators_are_drawn_by_family():
    out = {o.name: o for o in publish.figure_operators(
        _described('gpu_volume', 'gpu_localFluxAll'),
        ['gpu_volume', 'gpu_localFluxAll'])}
    rows = out['operators-elastic-o4'].rows
    assert [r['operator'] for r in rows] == [
        'kDivM(0)', 'kDivM(1)', 'kDivM(2)', 'fMrT(0)', 'fMrT(1)', 'fMrT(2)',
        'fMrT(3)', 'rDivM(0)', 'rDivM(1)', 'rDivM(2)', 'rDivM(3)']
    assert [r['nonzeros'] for r in rows[:3]] == [33, 77, 92]


# ----------------------------------------------------------------------
# texout
# ----------------------------------------------------------------------

def test_names_from_data_are_set_as_text():
    assert texout.escape('gpu_neighboringFlux[0] & 50%') == \
        r'gpu\_neighboringFlux[0] \& 50\%'


def test_a_number_in_a_table_has_significant_digits_and_thin_spaces():
    assert texout.num(None) == '--'
    assert texout.num(float('nan')) == '--'
    assert texout.num(12.345) == '12.3'
    assert texout.num(0.012345) == '0.0123'
    assert texout.num(123456.0) == r'123\,456'
    assert texout.num(0.0) == '0'


def test_a_table_is_booktabs_with_its_groups():
    tex = texout.table('l r', [['a', 'b'], r'\cmidrule{1-2}'],
                       [['x', '1'], None, ['y', '2'], texout.GAP,
                        ['z', '3']])
    lines = tex.splitlines()
    assert lines[:2] == [r'\begin{tabular}{l r}', r'\toprule']
    assert r'\cmidrule{1-2}' in lines
    assert lines.index(r'y & 2 \\') == lines.index(r'\midrule', 5) + 1
    assert r'\addlinespace' in lines and lines[-2] == r'\bottomrule'


def test_a_gap_in_a_line_is_left_open():
    plot = texout.Plot('tf s1', [(1, 2.0), (2, None), (4, 3.0)], 'k',
                       labels=['3', '', '6'])
    text = plot.render()
    assert 'nan nan {}' in text and 'unbounded coords=jump' in text
    assert 'meta=m' in text and '1 2 {3}' in text
    assert text.startswith(r'\addplot[tf s1')
    assert r'\addlegendentry{k}' in text


def test_a_rule_spans_the_axis_whatever_its_x_axis():
    rule = texout.hrule(100, 'roof', pos=0.5)
    assert '{rel axis cs:0,0}|-{axis cs:1,100}' in rule
    assert '{rel axis cs:1,0}|-{axis cs:1,100}' in rule
    assert 'node[pos=0.50, anchor=south east, tf label] {roof}' in rule


# ----------------------------------------------------------------------
# The whole of it, typeset
# ----------------------------------------------------------------------

def _tex_with_pgfplots() -> bool:
    if shutil.which('pdflatex') is None or shutil.which('kpsewhich') is None:
        return False
    found = subprocess.run(['kpsewhich', 'pgfplots.sty'], capture_output=True,
                           text=True, check=False)
    return bool(found.stdout.strip())


def test_what_is_written_is_complete_and_says_what_it_left_out(tmp_path):
    rows = [_point(k, a, o, 0.4 + 0.1 * i, batch=b)
            for i, a in enumerate('AB') for o in (3, 4)
            for k in ('gpu_volume', 'gpu_derivative')
            for b in (256, 4096, 65536)]
    field = _tree(tmp_path / 'runs', rows)
    outputs, skipped = publish.build(field, [], ['gpu_volume',
                                                 'gpu_derivative'], 4, 'wall')
    out = tmp_path / 'pub'
    publish.write(outputs, out, 'test', {'skipped': skipped})
    names = {o.name for o in outputs}
    assert {'machines', 'portability', 'roofline-A-elastic-f64',
            'peak-B-elastic-f64', 'rampup-A'} <= names
    assert any(s.startswith('kernels, intensity') for s in skipped)
    for o in outputs:
        where = 'figures' if o.kind == 'figure' else 'tables'
        assert (out / where / f'{o.name}.tex').exists()
    with (out / 'data' / 'portability.csv').open() as fh:
        assert len(list(csv.DictReader(fh))) == 4
    assert 'kernels, intensity' in (out / 'preview.tex').read_text()


def test_a_publish_over_an_earlier_one_leaves_none_of_its_figures(tmp_path):
    """`--compile` sets every standalone figure in the directory: one that an
    earlier publish wrote and this one does not came out beside the new ones,
    freshly dated and drawn from the older tree."""
    out = tmp_path / 'pub'

    def publish_machines(machines):
        rows = [_point(k, a, o, 0.4 + 0.1 * i, batch=b)
                for i, a in enumerate(machines) for o in (3, 4)
                for k in ('gpu_volume', 'gpu_derivative')
                for b in (256, 4096, 65536)]
        field = _tree(tmp_path / machines, rows)
        outputs, skipped = publish.build(field, [], ['gpu_volume',
                                                     'gpu_derivative'], 4,
                                         'wall')
        publish.write(outputs, out, 'test', {'skipped': skipped})
        return {o.name for o in outputs}

    first = publish_machines('AB')
    (out / 'standalone' / 'peak-B-elastic-f64.pdf').write_text('set before')
    second = publish_machines('A')
    assert 'peak-B-elastic-f64' in first - second
    assert 'peak-A-elastic-f64' in second
    left = [p.name for sub in ('figures', 'tables', 'data', 'standalone')
            for p in (out / sub).iterdir()]
    assert left
    assert all(name.startswith(tuple(f'{n}.' for n in second))
               for name in left), sorted(left)


def test_where_the_runs_come_from_heads_every_file(tmp_path):
    """`--provenance`, which the manifest carries, after the comment saying
    what generated each figure and table and before any of its LaTeX; and
    without it, each file exactly as built."""
    rows = [_point('gpu_volume', a, 4, 0.5) for a in 'AB']
    outputs, skipped = publish.build(_tree(tmp_path / 'runs', rows), [],
                                     ['gpu_volume'], 4, 'wall')
    note = '% campaign c1: commit abc\n% jobs 1, 2\n'
    publish.write(outputs, tmp_path / 'noted', 'test',
                  {'skipped': skipped,
                   'provenance': ['campaign c1: commit abc\njobs 1, 2']})
    publish.write(outputs, tmp_path / 'plain', 'test', {'skipped': skipped})
    assert outputs
    for o in outputs:
        where = 'figures' if o.kind == 'figure' else 'tables'
        text = (tmp_path / 'noted' / where / f'{o.name}.tex').read_text()
        before, after = text.split(note)
        assert all(line.startswith('%') for line in before.splitlines())
        assert before + after == o.tex and not after.startswith('%')
        assert (tmp_path / 'plain' / where /
                f'{o.name}.tex').read_text() == o.tex


@pytest.mark.skipif(not _tex_with_pgfplots(),
                    reason='needs pdflatex with pgfplots')
def test_the_preview_compiles(tmp_path):
    """Every kind of output at once, so that each one's LaTeX is set: two
    machines, two orders, both precisions, fused simulations, a kernel in
    pieces, what the builds recorded, a profile, SeisSol runs and the
    synthetic clustering."""
    import describe
    kernels = ['gpu_volume', 'gpu_derivative']
    batches = (256, 1024, 4096, 16384, 65536)
    built = dict(lanes=32, static={'vgprs': 96}, code_bytes=90000,
                 icache_bytes=131072, executed_flops=1.5e9,
                 nonzero_flops=6e8)
    rows = [_point(k, a, o, 0.4 + 0.1 * i, batch=b, precision=p,
                   symbol=f'kernel_{k}_{a}_{o}_{p}', **built)
            for i, a in enumerate('AB') for o in (3, 4) for p in 'ds'
            for k in kernels for b in batches]
    rows += [_point(k, 'A', 4, 0.6, batch=b, simulations=8, **built)
             for k in kernels for b in batches]
    rows += [dict(_point(Piece('gpu_volume', i, n).name, 'A', o, 0.3,
                         batch=b), bytes=1.5e9)
             for i, n in ((0, 1), (0, 2), (1, 2)) for o in (3, 4)
             for b in batches]
    _legacy_run(tmp_path / 'runs', [r for o in (3, 4) for r in
                                    _legacy_rows(order=o)])
    manifest = [{'workload': k, 'arch': a, 'datatype': 'F64',
                 'config': 'baseline', 'capture': f'elastic-{o}-d-s1',
                 'error': '', 'generate_s': 2.0, 'compile_s': 9.0,
                 'object_bytes': 2 ** 20, 'code_bytes': 90000,
                 'icache_bytes': 131072}
                for k in kernels for a in 'AB' for o in (3, 4)]
    field = _tree(tmp_path / 'runs', rows, manifest=manifest,
                  datatypes=('F64', 'F32'))
    profile = tmp_path / 'runs' / 'A' / 'profiles' / 'profile.json'
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({
        'batch': 65536, 'device': {'spec': {'backend': 'cuda', 'arch': 'A'}},
        'collections': [
            {'workload': 'gpu_volume', 'symbol': 'kernel_gpu_volume_A_4_d',
             'rows': [{'duration_ns': 1.0, 'dram_read_bytes': 7e10}]}]}))
    seissol = tmp_path / 'seissol'
    seissol.mkdir()
    _summary(seissol, 'gts', 'A', seconds=300.0)
    _summary(seissol, 'lts', 'A', clusters=3, seconds=100.0)
    _summary(seissol, 'other', 'B', seconds=150.0)
    extra = publish.Extra(
        runs=seissolrun.collect_runs([seissol]),
        clusterings=[publish.clustering_arg('synthetic', 4)],
        profiles=publish._profiles([tmp_path / 'runs']),
        manifests=publish._manifests([tmp_path / 'runs']))
    described = describe.describe_all([BENCH / 'data'], kernels)
    outputs, skipped = publish.build(field, described, kernels, 4, 'wall',
                                     extra)
    kinds = {o.name.split('-')[0] for o in outputs}
    assert {'bound', 'lts', 'timesplit', 'throughput', 'cascade',
            'machines', 'fusion', 'lanes', 'resources', 'precision',
            'simulations', 'traffic', 'buildcost', 'legacy'} <= kinds, \
        sorted(kinds)
    assert {'legacy-A-elastic-f64', 'legacy-roofline-A-elastic-f64',
            'legacy-columns-A-elastic-f64', 'legacy-bars-A-elastic-f64',
            'legacy-fusionbars-A-elastic-f64',
            'legacy-elastic-f64'} <= {o.name for o in outputs}
    out = tmp_path / 'pub'
    publish.write(outputs, out, 'test', {'skipped': skipped})
    ok, why = texout.compile_tex(out / 'preview.tex')
    assert ok, why
    assert (out / 'preview.pdf').read_bytes().startswith(b'%PDF')
    if shutil.which('pdffonts'):
        # Every font embedded, and none a Type 3 bitmap: the two things a
        # publisher's PDF check turns a paper away for.
        fonts = subprocess.run(['pdffonts', str(out / 'preview.pdf')],
                               capture_output=True, text=True,
                               check=True).stdout.splitlines()[2:]
        assert fonts
        assert not [f for f in fonts if 'Type 3' in f]
        assert all(f.split()[-5] == 'yes' for f in fonts)


@pytest.mark.skipif(not _tex_with_pgfplots(),
                    reason='needs pdflatex with pgfplots')
def test_the_figures_across_machines_compile(tmp_path):
    """Each figure across machines, with the time step the bars and the
    ramp-up need and a failure among them, and the ramp-up against the old
    generators on two of them -- an empty place in its key -- set as the
    preview sets them; with the proxy figure of each machine in its three
    forms, the third machine without the old generators."""
    rows = []
    for i, a in enumerate(('sm_80', 'gfx942', 'esimd-pvc')):
        for k in ELASTIC_STEP:
            for b in (1024, 4096, 16384, 65536):
                if (a, k) == ('gfx942', 'gpu_volume'):
                    continue
                r = _point(k, a, 4, 0.3 + 0.2 * i, batch=b)
                r['wall_ns'] = 4000.0 * (i + 1) + 2.0 * b
                rows.append(r)
        if i < 2:
            _legacy_run(tmp_path / 'runs',
                        _legacy_step_rows(a, 4000.0 * (i + 1)), arch=a)
    rows.append(_point('gpu_volume', 'gfx942', 4, error='exit 1'))
    field = _tree(tmp_path / 'runs', rows)
    outputs, skipped = publish.build(field, [], list(ELASTIC_STEP), 4,
                                     'wall')
    names = {o.name for o in outputs if o.name.startswith('machines-')}
    assert names == {f'machines-{kind}-elastic-f64-o4' for kind in
                     ('peak', 'rate', 'step', 'rampup', 'rampup-time',
                      'roofline')}
    legacy, = [o for o in outputs if o.name.startswith('legacy-rampup-')]
    assert legacy.tex.count('empty legend') == 1
    names.add(legacy.name)
    proxy = {o.name for o in outputs if o.name.startswith('steprate')}
    assert len(proxy) == 27
    names |= proxy
    out = tmp_path / 'pub'
    publish.write([o for o in outputs if o.name in names], out, 'test',
                  {'skipped': skipped})
    ok, why = texout.compile_tex(out / 'preview.tex')
    assert ok, why


@pytest.mark.skipif(not _tex_with_pgfplots(),
                    reason='needs pdflatex with pgfplots')
def test_some_machines_on_common_scales_compile(tmp_path):
    """The figures across machines of two machines of three, the rates of
    both equations on one scale in TB/s, the steps stacked; with the
    machines table and the rooflines, set as the preview sets them."""
    rows = [_point(k, a, 4, 0.3 + 0.2 * i, equation=eq)
            for eq, step in (('elastic', ELASTIC_STEP),
                             ('viscoelastic', VISCO_STEP))
            for k in step
            for i, a in enumerate(('sm_80', 'gfx942', 'esimd-pvc'))]
    field = _tree(tmp_path / 'runs', rows, datatypes=('F64', 'F32'))
    outputs, skipped = publish.build(
        field, [], list(ELASTIC_STEP + VISCO_STEP), 4, 'wall',
        across=publish.AcrossOptions(machines=('sm_80', 'esimd-pvc'),
                                     common_axes=True,
                                     bandwidth_unit='TB/s'))
    names = {o.name for o in outputs
             if o.name.startswith(('machines', 'roofline', 'breakdown'))}
    assert {'machines', 'machines-rate-elastic-f64-o4',
            'machines-rate-viscoelastic-f64-o4',
            'machines-step-viscoelastic-f64-o4',
            'roofline-gfx942-elastic-f64'} <= names
    rate = next(o for o in outputs
                if o.name == 'machines-rate-viscoelastic-f64-o4')
    assert 'gfx942' not in rate.tex and 'ylabel={TB/s}' in rate.tex
    out = tmp_path / 'pub'
    publish.write([o for o in outputs if o.name in names], out, 'test',
                  {'skipped': skipped})
    ok, why = texout.compile_tex(out / 'preview.tex')
    assert ok, why


def test_a_tree_without_its_manifest_is_named_partial(tmp_path):
    """`evaluate.py` writes `evaluation.json` last: a campaign tree with runs
    and none stopped early, and the preview says so beside what it drew."""
    for machine, finished in (('aac7', True), ('pvc', False)):
        (tmp_path / machine / 'eval' / 'runs').mkdir(parents=True)
        if finished:
            (tmp_path / machine / 'eval' / 'evaluation.json').write_text('{}')
    trees = sorted(tmp_path.glob('*/eval'))
    assert publish.partial_trees(trees) == ['pvc']
    tex = publish.preview([], 'title', partial=['pvc'])
    assert r'\textbf{Partial:} \texttt{pvc}' in tex
    assert 'Partial' not in publish.preview([], 'title')

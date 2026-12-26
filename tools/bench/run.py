# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Time a suite on whatever device is here, without a profiler.

The number this produces is comparable across vendors, which is the one thing
the profiling path cannot offer: `ncu`, `rocprofv3` and `unitrace` measure
different quantities under the same words, and a table mixing them is a table
of three things. A launch counted with a steady clock is the same measurement
everywhere.

Two clocks per workload, because they answer different questions. Wall time
over back-to-back launches on one stream includes the launch overhead, which is
what SeisSol pays: it dispatches thousands of small kernels per timestep and
the overhead is a real term, not an artifact of the harness. Device event time
around a single launch excludes the queueing and is what an achieved
FLOP-per-second should be divided by. Both are reported; neither is called
*the* time.

## Read the batch column before the throughput column

The launcher sizes its grid `min(occupancy_gridsize, numElements0)`. Below
saturation the kernel is launch-bound and its throughput is a statement about
the runtime, not about the code. The runner therefore sweeps the batch and
prints nanoseconds per element next to the totals: where that column has
stopped falling, the grid is full and the number means what it looks like it
means. A single batch would have produced one number and no way to tell which
regime it came from.

## What a small batch finds in the cache

Every launch takes the same elements, so that a batch which fits the last
cache is read from there -- up to some 50000 elements of order 4 in F32 on a
card with 126 MB of it -- where a solver's launch reads most of its data from
memory. `--elements N` sets N elements up and lets every launch take the next
batch of them.

## What a launch shares the device with

Every launch waits for the one before, so that it has the whole device: the
time of a small batch is mostly one element's chain of operations, and the
kernel that spreads an element over more threads wins it. A solver with
several streams has launches of several kernels there at once. `--streams N`
sends the launches to N streams in turn, each over a batch of its own.

## A kernel is checked before it is timed

A time says nothing about a kernel that computes something else. So every
exported kernel first computes each batch it is timed at, and a small one no
block divides, in the binary that is timed, and its outputs are held against
NumPy's (`harness.expected`). One that differs has no time in the results but
an error that says where; the others say how far off they were. `--no-check`
leaves it out.

    python3 tools/bench/run.py suites/corpus.py
    python3 tools/bench/run.py suites/corpus.py --configs baseline,wave -v
    python3 tools/bench/run.py suites/corpus.py --elements 262144
    python3 tools/bench/run.py suites/corpus.py --batches 1024,4096 --streams 3
    TF_BENCH_DUMP=descriptors.json python3 tools/bench/run.py suites/seissol.py
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for extra in (str(HERE), str(ROOT / 'src'), str(ROOT / 'tests')):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import build as bench_build                                     # noqa: E402
import suite as suite_mod                                       # noqa: E402
from harness.driver_bench import PERIOD                         # noqa: E402
from harness.expected import Expected                           # noqa: E402
from tensorforge import interop                                 # noqa: E402


@dataclass(frozen=True)
class Device:
    """A target joined with a device to run it on."""
    spec: suite_mod.TargetSpec
    vendor: str
    index: int
    name: str


def detect_devices(explicit_backend: Optional[str],
                   explicit_arch: Optional[str]) -> List[Device]:
    """What is here, or what was asked for.

    An explicit `--arch` is taken at face value and paired with device 0: a
    cross-compile for an architecture the host does not have is a legitimate
    thing to want from the *build* half, and refusing it here would mean the
    only way to check that a configuration compiles is to own the hardware.
    Running it will fail, loudly, which is the right place for that to happen.
    """
    if explicit_arch:
        backend = explicit_backend or 'cuda'
        vendor = {'cuda': 'nvidia', 'hip': 'amd'}.get(backend, 'intel')
        return [Device(suite_mod.TargetSpec(backend, explicit_arch),
                       vendor, 0, f'requested {explicit_arch}')]

    from harness.gpu_detect import detect_all
    backends = {'nvidia': ['cuda'], 'amd': ['hip'],
                'intel': ['oneapi', 'esimd']}
    out: List[Device] = []
    for gpu in detect_all():
        for backend in backends.get(gpu.vendor, []):
            if explicit_backend and backend != explicit_backend:
                continue
            out.append(Device(suite_mod.TargetSpec(backend, gpu.arch),
                              gpu.vendor, gpu.index, gpu.name))
    return out


def run_binary(exe: Path, workload: str, batch: int, iters: int, warmup: int,
               device: Device, timeout: float, elements: int = 0,
               streams: int = 0) -> Dict:
    """One invocation, one workload.

    One process per measurement rather than a loop inside the binary. It costs
    a device initialization each time, and it buys two things worth more than
    that: a workload that hangs or faults takes down its own run and not the
    sweep, and the profiling path -- which wants exactly one workload per
    process so a counter collection stays small -- drives the same binary the
    same way.

    `elements`: how many are set up for the launches to walk through, a batch
    if fewer than that (`TFB_ELEMENTS` of `driver_bench`); `streams`: how many
    streams they go to in turn (`TFB_STREAMS`).
    """
    variables = {name: str(value) for name, value in (
        ('TFB_ELEMENTS', elements), ('TFB_STREAMS', streams)) if value}
    return _invoke(exe, ['time', workload, str(batch), str(iters),
                         str(warmup)], device, timeout, **variables)


def check_binary(exe: Path, workload: str, batch: int, device: Device,
                 timeout: float) -> Dict:
    """One launch of one workload at `batch`, its outputs read back: the
    checksum and its magnitude (`driver_bench`)."""
    return _invoke(exe, ['check', workload, str(batch), '1', '0'], device,
                   timeout)


def compare_binary(exe: Path, workload: str, batches: Sequence[int],
                   expected: Path, device: Device, timeout: float,
                   elements: int = 0) -> Tuple[List[Dict], str]:
    """Every element of each of `batches` computed once, and the outputs held
    against NumPy's numbers for them, which are in `expected`: the lines the
    driver printed of it (`driver_bench`), and what went wrong with the run,
    '' where nothing did.  The elements lie in order, whatever order a timing
    is asked to have them in: an operand that has no pointers to its elements
    has none to put in another."""
    variables = {'TFB_EXPECTED': str(expected), 'TFB_ELEMENT_ORDER': ''}
    if elements:
        variables['TFB_ELEMENTS'] = str(elements)
    return _lines(exe, ['compare', workload, ','.join(map(str, batches)), '1',
                        '0'], device, timeout, **variables)


def _invoke(exe: Path, args: List[str], device: Device,
            timeout: float, **variables: str) -> Dict:
    """The first line of JSON a run of the binary prints, or the error it
    ends in."""
    lines, error = _lines(exe, args, device, timeout, **variables)
    return {'error': error} if error else lines[0]


def _lines(exe: Path, args: List[str], device: Device, timeout: float,
           **variables: str) -> Tuple[List[Dict], str]:
    """The lines of JSON a run of the binary prints, and what went wrong with
    it, '' where nothing did."""
    env = {**os.environ, **variables}
    if device.vendor == 'nvidia':
        env['CUDA_VISIBLE_DEVICES'] = str(device.index)
    elif device.vendor == 'amd':
        env['HIP_VISIBLE_DEVICES'] = str(device.index)
    # The index is consumed by the environment above, so the binary always
    # opens device 0 of what it can see.  Passing both would select the second
    # device of a one-device view.
    cmd = [str(exe), *args, '0']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, check=False, env=env)
    except subprocess.TimeoutExpired:
        return [], f'timeout after {timeout}s'
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or ['(no output)'])[-3:]
        return [], f'exit {proc.returncode}: ' + ' / '.join(tail)
    lines = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                # A checksum that is no number: C prints it as `nan` or
                # `inf`, and JSON has neither word.
                return lines, f'no measurement: {line}'
    return lines, '' if lines else 'the driver printed no measurement'


#: How far apart two builds' checksums may lie, as a share of their
#: magnitude, and still be one computation: what reassociating the sums of a
#: chain of small products moves, with room to spare -- and orders of
#: magnitude below what a wrong row, column or factor moves.
CHECK_TOLERANCE = {'F64': 1e-10, 'F32': 1e-4}

#: How far a number of an output may be from NumPy's, as a share of the
#: output's largest.  A kernel adds a sum up in another order than NumPy, and
#: in its own precision: the farthest of SeisSol's, the high derivatives of
#: the high orders, come to a tenth of it.
NUMPY_TOLERANCE = {'F64': 1e-11, 'F32': 1e-4}

#: What a verdict leaves in a row and in the manifest: what was said, how far
#: the farthest number was off as a share of its output's largest, and the
#: batches it was held against NumPy at; or, where NumPy could not say, what
#: the checksums were.
VERDICT = ('check', 'deviation', 'checked', 'checksum', 'magnitude')


def check_units(built: List, device: Device, args) -> Dict[Tuple[str, str],
                                                              Dict]:
    """Whether every exported workload computes what its description says, in
    every configuration, by unit and workload.

    A configuration that cuts a kernel into launches, or builds it with
    another generator, computes the same thing in another order, and so does
    TensorForge itself: the numbers NumPy has of the same inputs, up to
    rounding.  A kernel that does not has a time that is not the kernel's,
    and a failed verdict keeps it out of the timing.  A workload that is no
    export has no description to know its outputs by, and is left alone.

    Checked is the binary that is timed, at the batches it is timed at --
    the launcher picks a kernel by the batch -- and at `check_batch`.  Where
    NumPy has no meaning for an operation of the kernel, the configurations
    are compared with each other instead (`_against_reference`).
    """
    found: Dict[Tuple[str, str], Tuple] = {}
    for unit, unit_build in built:
        if unit_build.exe is None:
            continue
        exported = {w.name: w for w in unit.workloads
                    if w.description is not None}
        for record in unit_build.usable:
            if record.name in exported:
                found.setdefault((unit.datatype.name, record.name),
                                 (exported[record.name], []))[1].append(
                                     (unit, unit_build))
    verdicts: Dict[Tuple[str, str], Dict] = {}
    shift = int(os.environ.get('TFB_ELEMENT_SHIFT') or 0)
    for (_, name), (workload, units) in found.items():
        with tempfile.TemporaryDirectory(prefix='tfb-') as scratch:
            try:
                outputs = Expected(workload.description, units[0][0].datatype,
                                   shift).write(Path(scratch))
            except Exception as exc:                      # noqa: BLE001
                verdicts.update(_against_reference(
                    name, units, device, args,
                    f'{type(exc).__name__}: {exc}'))
                continue
            for unit, unit_build in units:
                verdicts[unit.label, name] = _against_numpy(
                    name, unit, unit_build.exe, outputs, Path(scratch),
                    device, args)
    return verdicts


def _against_numpy(name: str, unit, exe: Path, outputs: Dict[str, str],
                   expected: Path, device: Device, args) -> Dict:
    """What the comparison with NumPy's numbers in `expected` comes to
    (`compare_binary`), for the `outputs` they are of: the driver's name for
    each and its own."""
    batches = sorted({args.check_batch, *unit.batches})
    lines, error = compare_binary(exe, name, batches, expected, device,
                                  args.timeout, args.elements)
    found, strays, batch = {}, [], None
    for line in lines:
        if 'output' in line:
            found[batch, line['output']] = line
        elif 'strays' in line:
            strays.append((batch, line))
        else:
            batch = line.get('batch')
    tolerance = NUMPY_TOLERANCE.get(unit.datatype.name, 1e-4)
    deviation, wrong, unsaid = 0.0, [], set()
    for batch in batches if not error else ():
        for output, alias in outputs.items():
            line = found.get((batch, output)) or {'error': 'not an output'}
            if line.get('error'):
                wrong.append(f'{alias} at {batch} elements: {line["error"]}')
                continue
            if not line['cells']:
                unsaid.add(alias)
            share = _share(line)
            deviation = max(deviation, share)
            if not share <= tolerance:
                wrong.append(
                    f'{alias} at {batch} elements: '
                    + (f'{line["lost"]} of {line["cells"]} are no numbers'
                       if line['lost'] else
                       f'{share:.1e} of its largest number off')
                    + f', element {line["element"]}, number {line["slot"]}: '
                      f'{line["found"]} for {line["expected"]}')
    for batch, line in strays:
        wrong.append(
            f'{outputs.get(line["strays"], line["strays"])} at {batch} '
            f'elements: {line["numbers"]} written that the kernel has no '
            f'business with, the first in element {line["element"]}, number '
            f'{line["slot"]}')
    verdict = {'failed': bool(error or wrong), 'checked': batches,
               'deviation': deviation if math.isfinite(deviation) else None}
    if error:
        verdict['check'] = f'check failed: {error}'
    elif wrong:
        more = f' (and {len(wrong) - 1} more)' if len(wrong) > 1 else ''
        verdict['check'] = f'differs from NumPy: {wrong[0]}{more}'
    elif unsaid:
        # Nothing was found wrong, and nothing of these was looked at.
        verdict = {'failed': False, 'check': (
            f'not checked (NumPy has no number for '
            f'{", ".join(sorted(unsaid))})')}
    else:
        verdict['check'] = 'agrees with NumPy'
    return verdict


def _share(line: Dict) -> float:
    """How far an output is off by the driver's line of it, as a share of its
    largest number."""
    if line['lost'] or line['off'] is None:
        return math.inf
    if not line['off']:
        return 0.0
    return line['off'] / line['largest'] if line['largest'] else math.inf


def _against_reference(name: str, units: List, device: Device, args,
                       reason: str) -> Dict[Tuple[str, str], Dict]:
    """The outputs of one launch in every configuration against the reference
    configuration's, by a checksum: `baseline` where it was built, else the
    first.  `reason` is why NumPy could not say, which leaves the reference
    itself unchecked."""
    by_config = {unit.config.label: (unit.label, check_binary(
                     unit_build.exe, name, args.check_batch, device,
                     args.timeout))
                 for unit, unit_build in units}
    reference = 'baseline' if 'baseline' in by_config else sorted(by_config)[0]
    _, ref = by_config[reference]
    tolerance = CHECK_TOLERANCE.get(units[0][0].datatype.name, 1e-4)
    verdicts: Dict[Tuple[str, str], Dict] = {}
    for label, (unit_label, got) in by_config.items():
        verdict = {'checksum': got.get('checksum'),
                   'magnitude': got.get('magnitude')}
        if got.get('error'):
            verdict.update(failed=True,
                           check=f'check failed: {got["error"]}')
        elif label == reference:
            verdict.update(failed=False, check=f'not checked ({reason})')
        elif ref.get('error') or ref.get('checksum') is None:
            verdict.update(failed=False,
                           check=f'not checked ({reason}), and {reference} '
                                 f'has no checksum to compare with')
        else:
            scale = max(abs(ref.get('magnitude') or 0.0),
                        abs(got.get('magnitude') or 0.0))
            off = abs(got['checksum'] - ref['checksum'])
            share = off / scale if scale else (0.0 if not off else math.inf)
            verdict.update(
                failed=share > tolerance,
                check=(f'agrees with {reference}, not checked ({reason})'
                       if share <= tolerance
                       else f'differs from {reference} by {share:.1e} '
                            f'of the magnitude'))
        verdicts[unit_label, name] = verdict
    return verdicts


def summary(verdicts: Dict[Tuple[str, str], Dict]) -> Dict:
    """The verdicts of a run: how many of the `kernels` agree with NumPy, how
    far off the farthest of their numbers is, and by name what was said of
    those that are `wrong` and of those `left`, which NumPy did not
    compute."""
    right = [v for v in verdicts.values() if 'deviation' in v
             and not v['failed']]
    return {'kernels': len(verdicts), 'right': len(right),
            'deviation': max((v['deviation'] for v in right), default=None),
            **{key: {f'{unit}: {name}': v['check']
                     for (unit, name), v in verdicts.items()
                     if v['failed'] is failed and v not in right}
               for key, failed in (('wrong', True), ('left', False))}}


def say_checked(said: Dict) -> str:
    """The check in a line (`summary`)."""
    text = f'{said["right"]} of {said["kernels"]} kernels agree with NumPy'
    if said['right']:
        text += (f', the farthest number {said["deviation"]:.1e} of its '
                 f'output\'s largest off')
    if said['wrong']:
        text += f'; {len(said["wrong"])} did not pass and are not timed'
    if said['left']:
        text += f'; {len(said["left"])} NumPy did not compute'
    return text


def _said(verdict: Dict) -> Dict:
    return {key: verdict[key] for key in VERDICT if key in verdict}


def measure(unit_build: bench_build.UnitBuild, device: Device,
            workloads: List[suite_mod.Workload], args,
            verdicts: Optional[Dict[Tuple[str, str], Dict]] = None
            ) -> List[Dict]:
    """Every surviving workload at every batch, joined with its cost.

    The rows come back *without* their timings: `time_rows` fills those in,
    once every unit has been built, so that the configurations can be
    measured against each other rather than one after the other.
    """
    by_name = {w.name: w for w in workloads}
    rows: List[Dict] = []
    for record in unit_build.workloads:
        base = {
            'unit': unit_build.unit.label,
            'workload': record.name,
            'origin': record.origin,
            'symbol': record.symbol,
            'backend': unit_build.unit.target.backend,
            'arch': unit_build.unit.target.arch,
            'device': device.name,
            'datatype': unit_build.unit.datatype.name,
            'config': unit_build.unit.config.label,
            # How the configuration launches the kernel, and with what: a
            # row of a kernel cut into launches is the whole sequence's.
            'partition': unit_build.unit.config.partition,
            'generator': unit_build.unit.config.generator,
            'launches': record.launches,
            'lanes': record.lanes,
            'static': record.static,
            **record.cost_fields(),
        }
        # Which export the kernel came from, where it came from one: the
        # name is shared by every order, precision and equation, and a
        # reader keying on it alone mixes them (`capture.py`).
        captured = by_name[record.name].capture
        if captured is not None:
            base.update(captured.fields())
        verdict = (verdicts or {}).get((unit_build.unit.label, record.name))
        if verdict is not None:
            base.update(_said(verdict))
            if verdict['failed']:
                rows.append({**base, 'error': verdict['check']})
                continue
        if not record.ok:
            # A refusal always carries a reason: `report` takes a row without
            # an error for a measurement, and a measurement has a batch.
            rows.append({**base, 'error': record.error or 'not built'})
            continue
        for batch in unit_build.unit.batches:
            cost = bench_build.workload_cost(
                by_name[record.name], unit_build.unit.config, batch,
                unit_build.unit.datatype)
            row = {**base, 'batch': batch,
                   'flops': cost.flops, 'bytes': cost.bytes,
                   # What the operation needs once the structural zeros are
                   # taken out, beside what a dense implementation performs.
                   # Recorded and not divided by: the generator emits the
                   # dense figure today, so a rate against this one would
                   # report work nobody does.  The pair is what says how much
                   # the sparsity is worth.
                   'nonzero_flops': cost.nonzero_flops,
                   'nonzero_exact': cost.nonzero_exact,
                   # And what the built kernel performs, which is above both:
                   # a destination twenty rows wide computes on thirty-two
                   # lanes.  Recorded, not divided by -- see the manifest.
                   'executed_flops': (record.executed_flops * batch
                                      if record.executed_flops else None),
                   'transcendental': cost.transcendental,
                   'intensity': cost.intensity}
            row['_run'] = (unit_build.exe, record.name, batch, device)
            row['_cost'] = cost
            rows.append(row)
    return rows


def time_rows(rows: List[Dict], args) -> None:
    """Fill in the timings: several passes over *all* rows, keeping the best.

    A pass is a round over every row rather than a repetition of one.  The
    device's clock moves between processes and the runner starts one process
    per measurement: the same binary timed six times over
    `elastic-o4s:localFluxAll` spanned 6.3 % while a single process's own
    min-to-p90 stayed under 1 %.  Two configurations timed one after the
    other therefore differ by the clock as much as by the code -- which is
    how two builds of a *byte-identical* kernel came out 7.5 % apart and the
    difference was read as a result.

    Interleaving spreads the drift over every row instead of over the order
    they happen to be built in, and the minimum is what the machine did on
    the pass where it was not throttled.  The spread across passes is kept
    beside it, because a difference smaller than that is not a difference.
    """
    jobs = [row for row in rows if '_run' in row]
    for pass_no in range(max(1, args.repeat)):
        for row in jobs:
            exe, name, batch, device = row['_run']
            timing = run_binary(exe, name, batch, args.iters, args.warmup,
                                device, args.timeout, args.elements,
                                args.streams)
            row.setdefault('_samples', []).append(timing)
        if args.verbose and args.repeat > 1:
            print(f'  pass {pass_no + 1}/{args.repeat} done', file=sys.stderr)

    for row in jobs:
        samples = row.pop('_samples', [])
        cost = row.pop('_cost')
        row.pop('_run')
        good = [t for t in samples if not t.get('error')]
        if not good:
            row.update(samples[0] if samples else
                       {'error': 'no measurement attempted'})
            continue

        def clock(t):
            return t.get('event_ns') or t.get('wall_ns') or float('inf')

        best = min(good, key=clock)
        row.update(best)
        row['passes'] = len(good)
        if len(good) > 1:
            lo, hi = clock(best), max(clock(t) for t in good)
            row['pass_spread'] = (hi / lo - 1.0) if lo else None
        # Achieved rates use the device clock where there is one and the
        # wall clock where there is not, and say which -- dividing a
        # compulsory byte count by a time that includes launch overhead
        # gives a bandwidth no memory system ever delivered.
        nanos = best.get('event_ns') or best.get('wall_ns')
        row['rate_clock'] = ('event' if best.get('event_ns')
                             else 'wall' if best.get('wall_ns') else None)
        if nanos:
            row['gflops'] = cost.flops / nanos
            row['gbytes'] = cost.bytes / nanos
            row['ns_per_element'] = nanos / row['batch']


def launches_said(args) -> Dict:
    """What a run's file says of its launches: `compare.py` tells runs apart
    by it whose times are none of the same thing."""
    return {'iters': args.iters, 'warmup': args.warmup, 'repeat': args.repeat,
            'elements': args.elements or None,
            'streams': args.streams if args.streams > 1 else None}


def report(rows: List[Dict], verbose: bool) -> None:
    errors = [r for r in rows if r.get('error')]
    good = [r for r in rows if not r.get('error')]

    if good:
        # The target and the datatype are columns only where they vary.  A run
        # on two devices printed `chain_five_multiplies baseline 4096` twice
        # with different numbers and nothing saying which was which; a run on
        # one device does not need the column and reads worse with it.
        def variant(row: Dict) -> str:
            parts = []
            if len({(r['backend'], r['arch']) for r in good}) > 1:
                parts.append(f'{row["backend"]}-{row["arch"]}')
            if len({r['datatype'] for r in good}) > 1:
                parts.append(row['datatype'].lower())
            return ' '.join(parts)

        width = max((len(variant(r)) for r in good), default=0)
        column = f'{"target":{width}s} ' if width else ''
        spread = any(r.get('pass_spread') is not None for r in good)
        head = (f'{"workload":30s} {column}{"cfg":12s} {"batch":>8s} '
                f'{"wall ns":>10s} {"dev ns":>10s} {"ns/elem":>8s} '
                f'{"GFLOP/s":>9s} {"GB/s":>8s} {"AI":>6s}'
                + (f' {"+/-":>6s}' if spread else ''))
        print(head)
        print('-' * len(head))
        for r in sorted(good, key=lambda r: (r['workload'], variant(r),
                                             r['config'], r['batch'])):
            cell = f'{variant(r):{width}s} ' if width else ''
            print(f'{r["workload"][:30]:30s} {cell}{r["config"][:12]:12s} '
                  f'{r["batch"]:8d} {r.get("wall_ns", 0):10.1f} '
                  f'{(r.get("event_ns") or float("nan")):10.1f} '
                  f'{r.get("ns_per_element", 0):8.4f} '
                  f'{r.get("gflops", 0):9.1f} {r.get("gbytes", 0):8.1f} '
                  f'{(r.get("intensity") or 0):6.2f}'
                  + (f' {r["pass_spread"] * 100:5.1f}%'
                     if spread and r.get('pass_spread') is not None
                     else '       ' if spread else ''))

    if errors:
        print(f'\n{len(errors)} workloads produced no number:')
        seen: Dict[str, List[str]] = {}
        for r in errors:
            seen.setdefault(r['error'].splitlines()[0][:90], []).append(
                f'{r["workload"]}/{r["config"]}')
        for message, who in sorted(seen.items(), key=lambda x: -len(x[1])):
            print(f'  {len(who):3d}x {message}')
            if verbose:
                for name in who:
                    print(f'         {name}')


def _generators(spec: suite_mod.Suite) -> Dict[str, str]:
    """The versions of the generators other than TensorForge the suite's
    configurations build with."""
    if all(c.generator == 'tensorforge' for c in spec.configs):
        return {}
    import forge
    return forge.versions()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('suite', type=Path)
    ap.add_argument('--backend', default=None,
                    help='restrict to one generator backend')
    ap.add_argument('--arch', default=None,
                    help='build for this architecture instead of detecting; '
                         'running still needs the hardware')
    ap.add_argument('--workloads', default='*',
                    help='glob over workload names')
    ap.add_argument('--configs', default=None,
                    help='comma-separated configurations: the suite\'s, or '
                         'any other suite.CONFIGS names; a leading + adds '
                         'them to the suite\'s')
    ap.add_argument('--batches', default=None,
                    help='comma-separated batch sizes, overriding the suite')
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--repeat', type=int, default=3,
                    help='passes over every row; the best is kept and the '
                         'spread across passes reported (1 to time each row '
                         'once, as before)')
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--elements', type=int, default=0,
                    help='set this many elements up and let every launch '
                         'take the next batch of them, so that it reads '
                         'memory and not what the launch before left in the '
                         'cache (default: a batch, the same elements every '
                         'time)')
    ap.add_argument('--streams', type=int, default=0,
                    help='send the launches to this many streams in turn, so '
                         'that as many of them share the device, each over a '
                         'batch of its own (default: one stream, one launch '
                         'after the other)')
    ap.add_argument('--timeout', type=float, default=300.0)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out', type=Path, default=None,
                    help='write results and manifest here as JSON')
    ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--check', action=argparse.BooleanOptionalAction,
                    default=None,
                    help='hold every exported workload\'s outputs against '
                         'NumPy\'s first, at every batch, and keep a kernel '
                         'that differs out of the timing (default: what the '
                         'suite says, CHECK, and yes where it says nothing)')
    ap.add_argument('--check-batch', type=int, default=PERIOD,
                    help='a batch the check runs at beside those that are '
                         'timed (default: %(default)s, which leaves the last '
                         'block a part of its elements)')
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args()

    spec = suite_mod.load(args.suite)
    if args.workloads != '*':
        spec = replace(spec, workloads=tuple(
            w for w in spec.workloads
            if fnmatch.fnmatch(w.name, args.workloads)))
    try:
        spec = suite_mod.select_configs(spec, args.configs)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.batches:
        spec = replace(spec, batches=tuple(
            int(b) for b in args.batches.split(',')))
    if not spec.workloads or not spec.configs:
        print('nothing left to run after filtering', file=sys.stderr)
        return 2

    devices = detect_devices(args.backend, args.arch)
    if spec.targets is not None:
        wanted = set(spec.targets)
        devices = [d for d in devices if d.spec in wanted]
    if not devices:
        print('no usable device; pass --arch to build without running',
              file=sys.stderr)
        return 2

    print(f'suite {spec.name}: {len(spec.workloads)} workloads, '
          f'{len(spec.configs)} configs, batches {spec.batches}')
    for device in devices:
        print(f'  - {device.spec.backend}-{device.spec.arch} ({device.name})')
    if args.elements:
        print(f'  every launch takes the next batch of {args.elements} '
              f'elements')
    if args.streams > 1:
        print(f'  the launches go to {args.streams} streams in turn')

    started = time.time()
    rows: List[Dict] = []
    manifest: List[Dict] = []
    said: Dict[Tuple[str, str], Dict] = {}
    captures = {w.name: w.capture for w in spec.workloads}
    check = spec.check if args.check is None else args.check
    for device in devices:
        built_units = []
        entries: Dict[Tuple[str, str], Dict] = {}
        for unit in suite_mod.expand(spec, [device.spec]):
            built = bench_build.build(unit, jobs=args.jobs)
            built_units.append((unit, built))
            if built.error:
                print(f'{unit.label}: {built.error}', file=sys.stderr)
            for record in built.workloads:
                captured = captures.get(record.name)
                entries[(unit.label, record.name)] = {
                    'unit': unit.label, 'workload': record.name,
                    'backend': unit.target.backend, 'arch': unit.target.arch,
                    'datatype': unit.datatype.name,
                    'config': unit.config.label,
                    'partition': unit.config.partition,
                    'generator': unit.config.generator,
                    'launches': record.launches,
                    'kernels': record.kernels,
                    'capture': captured.tag if captured else None,
                    'symbol': record.symbol, 'origin': record.origin,
                    'lanes': record.lanes, 'static': record.static,
                    'error': record.error,
                    'flops_per_element': (record.cost.flops
                                          if record.cost else None),
                    'nonzero_flops_per_element': (record.cost.nonzero_flops
                                                  if record.cost else None),
                    'executed_flops_per_element': record.executed_flops,
                    'bytes_per_element': (record.cost.bytes
                                          if record.cost else None),
                    **record.cost_fields(),
                }
        verdicts = (check_units(built_units, device, args)
                    if check and not args.build_only else {})
        for key, verdict in verdicts.items():
            entries[key].update(_said(verdict))
        said.update(verdicts)
        manifest.extend(entries.values())
        if args.build_only:
            continue
        for unit, built in built_units:
            if built.exe is None:
                continue
            rows.extend(measure(built, device, list(unit.workloads), args,
                                verdicts))

    checked = summary(said) if said else None
    if checked:
        print(say_checked(checked))
    if not args.build_only:
        time_rows(rows, args)
        report(rows, args.verbose)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        blob = {
            'run': {
                'suite': spec.name,
                'tensorforge': interop.get_version(),
                'started': started,
                'elapsed_s': time.time() - started,
                **launches_said(args),
                'checked': checked,
                'generators': _generators(spec),
                'devices': [asdict(d) for d in devices],
            },
            'manifest': manifest,
            'results': rows,
        }
        (args.out / 'bench.json').write_text(json.dumps(blob, indent=2,
                                                        default=str))
        print(f'\nwritten: {args.out / "bench.json"}')

    return 0 if any(not r.get('error') for r in rows) or args.build_only else 1


if __name__ == '__main__':
    raise SystemExit(main())

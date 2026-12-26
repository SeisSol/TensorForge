# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Drive the vendor's profiler over a suite, and normalize just enough of it.

The same binary `run.py` times, run in its `profile` mode: a fixed number of
dispatches after the warm-up and no timing of its own, so the tool attached to
it is the only clock. One workload per process, which keeps a counter
collection small and keeps `rocprof-compute` -- which re-runs the whole
application once per counter pass -- to a runtime measured in seconds.

## What is normalized, and what is not

A small common set: duration, DRAM bytes each way, L2 bytes, achieved
occupancy, launch geometry. Everything else stays in the vendor's own file,
which is kept beside the normalized rows rather than parsed. Normalizing more
would mean claiming that `dram__bytes_read.sum` and `FETCH_SIZE` are the same
quantity in more places than they are, and the failure mode of that claim is a
table that looks comparable and is not.

Nothing here makes a cross-vendor comparison legitimate. `run.py` is the tool
for that, because a launch counted with a steady clock is the same measurement
everywhere and a hardware counter is not.

## The number worth the trouble

The counters give bytes that moved; :mod:`tensorforge.analysis.cost` gives
bytes that had to. Their ratio is the traffic amplification, and for a batched
small-operator kernel it is the whole question: an `Addressing.NONE` operator
matrix is read by every block and should be an L2 hit, so a ratio near one says
the cache did its job and a ratio near the block count says it did not. No
timing run can tell those apart -- they differ in where the bytes came from,
not in how many arrived.

## Flags are probed, not trusted

Vendor command lines move between releases. Every flag this builds lives in one
adapter, `--dry-run` prints the exact command without running it, and where the
vendor ships a validator (`rocprofv3-avail pmc-check`, `ncu --query-metrics`)
the metric set is checked against the installed tool before a collection
starts. A metric the tool does not know is dropped with a note rather than
failing the run: a partial collection is worth having and a rejected command
line is not.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import io
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for extra in (str(HERE), str(ROOT / 'src'), str(ROOT / 'tests')):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import build as bench_build                                     # noqa: E402
import run as bench_run                                         # noqa: E402
import suite as suite_mod                                       # noqa: E402
from tensorforge.analysis.cost import list_cost                 # noqa: E402


@dataclass(frozen=True)
class Metric:
    """One normalized quantity and the vendor metric that supplies it.

    `scale` converts the vendor's unit to the normalized one -- bytes for
    traffic, nanoseconds for time, a fraction for occupancy. Kept beside the
    name because the unit is part of what the name means: ROCm's `FETCH_SIZE`
    is kilobytes and Nsight's `dram__bytes_read.sum` is bytes, and a table
    mixing them silently is off by 1024 in a direction nobody notices.
    """
    key: str
    expr: str
    scale: float = 1.0
    note: str = ''
    #: Other spellings of the same quantity, tried in order where the
    #: installed tool does not offer `expr`.  A vendor renaming a counter
    #: between releases is the normal case, and the old name is usually
    #: still *accepted* while reporting nothing -- so the choice has to be
    #: made against what the tool says it has, not against what it swallows.
    alternatives: Tuple[str, ...] = ()


#: The normalized set.  Deliberately short; see the module docstring.
#:
#: `simd_utilization` is the fraction of the vector's lanes that carried work
#: -- VTune's own column, and the figure that separates "the machine was
#: busy" from "the machine was busy on lanes that were masked off".  Declared
#: here rather than left as one vendor's extra column, because the others can
#: supply it too (`smsp__thread_inst_executed_per_inst_executed` on NVIDIA)
#: and a column that exists for one vendor only is the shape of an accidental
#: cross-vendor comparison.
NORMALIZED = ('duration_ns', 'dram_read_bytes', 'dram_write_bytes',
              'l2_bytes', 'occupancy', 'simd_utilization',
              'grid_size', 'block_size')


@dataclass
class Collection:
    """What one profiler invocation produced."""
    workload: str
    symbol: Optional[str]
    commands: List[List[str]]
    outdir: Path
    config: str = ''
    rows: List[Dict] = field(default_factory=list)
    raw: List[str] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)
    error: str = ''


# ----------------------------------------------------------------------
# Long-format CSV
# ----------------------------------------------------------------------

#: Column headings that carry the kernel, the metric and the value.  Both
#: `ncu --csv` and `rocprofv3 --output-format csv` emit *long* format -- one
#: row per kernel per metric -- which is why one reader serves both.  Matched
#: case-insensitively and by substring, because the exact heading has changed
#: between releases of each while the shape has not.
#: `name` for rocprofv3's kernel summary, whose column is called exactly
#: that -- without it the duration was read from no file and the table
#: reported a kernel that took no time beside traffic figures that were right.
_KERNEL_COLUMNS = ('kernel name', 'kernel_name', 'kernel', 'name')
_METRIC_COLUMNS = ('metric name', 'counter_name', 'metric')
_VALUE_COLUMNS = ('metric value', 'counter_value', 'value')


def _pick(header: Sequence[str], candidates: Sequence[str]) -> Optional[int]:
    lowered = [h.strip().strip('"').lower() for h in header]
    for candidate in candidates:
        for i, name in enumerate(lowered):
            if name == candidate:
                return i
    for candidate in candidates:
        for i, name in enumerate(lowered):
            if candidate in name:
                return i
    return None


def read_long_csv(text: str) -> Tuple[Dict[str, Dict[str, float]], str]:
    """`{kernel: {metric: value}}` from a long-format CSV, plus what went wrong.

    Tolerant on purpose. A profiler's CSV carries banner lines, a units row,
    thousands separators and occasionally an `n/a`; refusing the file over any
    of those would throw away a collection that took minutes to gather and that
    nobody can reproduce without the machine.
    """
    rows = list(csv.reader(io.StringIO(text)))
    header_at = None
    for i, row in enumerate(rows[:40]):
        if _pick(row, _METRIC_COLUMNS) is not None and \
                _pick(row, _VALUE_COLUMNS) is not None:
            header_at = i
            break
    if header_at is None:
        return {}, 'no header row carrying a metric and a value column'

    header = rows[header_at]
    k_at = _pick(header, _KERNEL_COLUMNS)
    m_at = _pick(header, _METRIC_COLUMNS)
    v_at = _pick(header, _VALUE_COLUMNS)

    out: Dict[str, Dict[str, float]] = {}
    skipped = 0
    for row in rows[header_at + 1:]:
        if len(row) <= max(m_at, v_at, k_at or 0):
            continue
        raw = row[v_at].strip().replace(',', '')
        try:
            value = float(raw)
        except ValueError:
            skipped += 1
            continue
        kernel = row[k_at].strip() if k_at is not None else '(unnamed)'
        out.setdefault(kernel, {})[row[m_at].strip()] = value
    note = f'{skipped} non-numeric values skipped' if skipped else ''
    return out, note


def read_wide_csv(text: str) -> Tuple[Dict[str, Dict[str, float]], str]:
    """The same, from a *wide* CSV: one row per launch, one column per metric.

    Which shape a profiler writes is a property of its version, not of a flag
    anyone chose: `ncu --csv --page raw` emitted the long form for years and
    emits this one now, so the reader has to take both.  Columns whose header
    is not a metric -- the process, the stream, the device -- are carried into
    `vendor` like any other and simply never match a requested name.
    """
    rows = list(csv.reader(io.StringIO(text)))
    header_at = next((i for i, r in enumerate(rows[:40])
                      if _pick(r, _KERNEL_COLUMNS) is not None
                      and len(r) > 3), None)
    if header_at is None:
        return {}, 'no header row naming a kernel'
    header = [h.strip() for h in rows[header_at]]
    k_at = _pick(header, _KERNEL_COLUMNS)

    out: Dict[str, Dict[str, float]] = {}
    for row in rows[header_at + 1:]:
        if len(row) != len(header) or not row[k_at].strip():
            continue        # the units row, and anything ragged
        kernel = row[k_at].strip()
        values = out.setdefault(kernel, {})
        for name, cell in zip(header, row):
            cell = cell.strip().replace(',', '')
            if not cell or name == header[k_at]:
                continue
            try:
                value = float(cell)
            except ValueError:
                continue
            # Several launches of one kernel: the last one wins, as the long
            # reader's repeated rows do.
            values[name] = value
    if not any(out.values()):
        return {}, 'no numeric columns in the wide CSV'
    return out, ''


def read_metric_csv(text: str) -> Tuple[Dict[str, Dict[str, float]], str]:
    """Whichever shape the file is in."""
    per_kernel, note = read_long_csv(text)
    if per_kernel:
        return per_kernel, note
    return read_wide_csv(text)


def normalize(per_kernel: Dict[str, Dict[str, float]],
              metrics: Sequence[Metric]) -> List[Dict]:
    """Vendor metric names to the common set, keeping the rest verbatim.

    Alternative spellings map too.  `validate` falls back to one where the
    installed profiler does not offer the preferred name, so a table keyed by
    `expr` alone would drop exactly the column that fallback went to collect
    -- silently, because an absent key reads the same as an absent metric.
    """
    by_expr = {m.expr: m for m in metrics}
    for m in metrics:
        for alt in m.alternatives:
            by_expr.setdefault(alt, m)
    out = []
    for kernel, values in sorted(per_kernel.items()):
        row: Dict[str, object] = {'kernel': kernel, 'vendor': dict(values)}
        for expr, value in values.items():
            metric = by_expr.get(expr)
            if metric is not None:
                row[metric.key] = value * metric.scale
        out.append(row)
    return out


def asked_metrics(names: Optional[str],
                  defaults: Sequence[Metric]) -> Tuple[Metric, ...]:
    """The metrics `--metrics` asks for by their vendor names: instead of the
    tool's default set, or with it where the list starts with a `+`.  One the
    default set has keeps its normalized key and its scale, so that the
    figures made of it are there as they are without the option."""
    if not names:
        return tuple(defaults)
    adds = names.startswith('+')
    known = {expr: m for m in defaults for expr in (m.expr, *m.alternatives)}
    out = list(defaults) if adds else []
    for expr in names[adds:].split(','):
        metric = known.get(expr) or Metric(key=expr, expr=expr)
        if metric not in out:
            out.append(metric)
    return tuple(out)


# ----------------------------------------------------------------------
# VTune's summary
# ----------------------------------------------------------------------

#: The sub-table inside the summary that names kernels.  Its header row is
#: the marker; the rows under it are the tasks.
_VTUNE_TASK_HEADER = 'Computing Task'


def read_vtune_summary(text: str) -> Tuple[Dict[str, Dict[str, float]], str]:
    """`vtune -report summary -format csv` into the same shape as the others.

    Not the long format ncu and rocprofv3 emit.  VTune writes an indented
    document flattened into CSV: a hierarchy level, then either a
    `name,value` pair or the header of a nested table followed by its rows.

        Hierarchy Level,Metric Name,Metric Value
        0,Elapsed Time,4.979711
        1,GPU Time,0.009750
        1,Occupancy,8.4
        2,Computing Task,Total Time,Occupancy(%),SIMD Utilization(%)
        2,"kernel_kernel_70ff80f1...",0.003859,5.5,12.5

    Two things come out of that.  The run-level pairs are the metrics, and
    they are the *workload's* because `profile.py` gives one invocation one
    workload -- there is no other kernel in the run to confuse them with.
    The nested task table supplies the kernel's own name and its own
    occupancy, which is the figure to prefer: the run-level one is averaged
    over an interval that includes the launch gaps.

    What this mode does not carry is memory traffic in bytes, so no traffic
    amplification comes out of it.  `characterization-mode=global-local-accesses`
    is where those live and it refused to collect on this stack; Advisor is
    the tool that has them, and `profile.py` does not wrap it.
    """
    rows: Dict[str, Dict[str, float]] = {}
    run: Dict[str, float] = {}
    task_columns: List[str] = []
    for fields in csv.reader(io.StringIO(text)):
        if len(fields) < 2 or fields[0] == 'Hierarchy Level':
            continue
        if fields[1] == _VTUNE_TASK_HEADER:
            task_columns = fields[2:]
            continue
        if task_columns and len(fields) == len(task_columns) + 2:
            kernel = fields[1]
            values: Dict[str, float] = {}
            for name, raw in zip(task_columns, fields[2:]):
                try:
                    values[name] = float(raw)
                except ValueError:
                    pass
            rows.setdefault(kernel, {}).update(values)
            continue
        if len(fields) == 3 and fields[2]:
            try:
                run[fields[1]] = float(fields[2])
            except ValueError:
                pass
    if not rows:
        # No task table: the run-level figures are all there is, and they
        # still describe the one workload this invocation ran.
        return ({'(the run)': run}, '') if run else (
            {}, 'vtune summary carried neither a task table nor a metric')
    for values in rows.values():
        for name, value in run.items():
            values.setdefault(name, value)
    return rows, ''


# ----------------------------------------------------------------------
# Adapters
# ----------------------------------------------------------------------

@dataclass
class Profiler:
    name: str
    env: str
    default: str
    metrics: Tuple[Metric, ...]
    #: Whether the tool can be told which kernel to collect at collection time.
    #: Where it cannot, the narrowing comes from the invocation instead: the
    #: driver runs one workload per process, so one kernel is dispatched
    #: whatever the binary holds. The filter is a second line and not the
    #: first.
    kernel_filter: bool = True

    def binary(self) -> Optional[str]:
        return os.environ.get(self.env) or shutil.which(self.default)

    def invocation(self) -> str:
        """The path to run, or the bare name when the tool is not installed.

        A dry run has to print something a reader can check, and it is most
        often run on a machine that has neither the profiler nor the compiler.
        """
        return self.binary() or self.default

    def version(self) -> str:
        exe = self.binary()
        if exe is None:
            return ''
        proc = subprocess.run([exe, '--version'], capture_output=True,
                              text=True, check=False)
        lines = (proc.stdout or proc.stderr).strip().splitlines()
        return lines[0] if lines else ''

    def validate(self, metrics: Sequence[Metric]
                 ) -> Tuple[List[Metric], List[str]]:
        """Split the metric set into what this installation knows and what not.

        The default answer is "all of them, unverified": a profiler that ships
        no enumerator gets the benefit of the doubt, and a metric it rejects
        surfaces as a failed command with the tool's own message, which is
        more useful than a guess made here.
        """
        return list(metrics), []

    def commands(self, exe: Path, workload: str, batch: int, iters: int,
                 warmup: int, symbol: Optional[str], outdir: Path,
                 metrics: Sequence[Metric]) -> List[List[str]]:
        """The invocations to run, in order.

        A list rather than one command because not every tool collects in a
        single step: VTune collects and then reports, and `rocprof-compute`
        adds a roofline pass beside the counter pass. A caller runs them in
        sequence and stops at the first failure.
        """
        raise NotImplementedError

    def collect(self, outdir: Path,
                metrics: Sequence[Metric]) -> Tuple[List[Dict], List[str], str]:
        raise NotImplementedError


class NsightCompute(Profiler):
    """`ncu`.

    Counter collection needs permission: without `CAP_PERFMON`, or with the
    driver's `NVreg_RestrictProfilingToAdminUsers` left at its default, `ncu`
    reports `ERR_NVGPUCTRPERM` and collects nothing. That is a machine
    configuration and not something a flag here can work around, which is the
    reason `run.py` exists as a path that never needs it.

    Kernel replay is the default and re-runs a kernel once per pass. A
    cooperative launch cannot be replayed that way, so the barrier cases need
    `--replay-mode application`, which `commands` does not pass.
    """

    def commands(self, exe, workload, batch, iters, warmup, symbol, outdir,
                 metrics):
        args = [self.invocation(), '--csv', '--page', 'raw',
                '--target-processes', 'all',
                '--metrics', ','.join(m.expr for m in metrics),
                '--launch-skip', str(warmup), '--launch-count', str(iters),
                '--log-file', str(outdir / 'ncu.csv')]
        if symbol:
            args += ['--kernel-name', f'regex:{symbol}']
        return [args + [str(exe), 'profile', workload, str(batch), str(iters),
                        str(warmup), '0']]

    #: Families `--query-metrics` never lists because they are not hardware
    #: counters.  They are collected perfectly well; checking them against
    #: that list reported `launch__grid_size` as missing on a driver that
    #: returns it.
    NOT_COUNTERS = ('launch__',)

    def validate(self, metrics):
        exe = self.binary()
        if exe is None:
            return list(metrics), []
        proc = subprocess.run([exe, '--query-metrics'], capture_output=True,
                              text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return list(metrics), []
        known = proc.stdout

        def offered(expr):
            return expr.split('.')[0] in known

        good, dropped = [], []
        for m in metrics:
            if m.expr.startswith(self.NOT_COUNTERS) or offered(m.expr):
                good.append(m)
                continue
            # The name moved between releases; take the first spelling this
            # installation has rather than reporting the metric as absent.
            alt = next((a for a in m.alternatives if offered(a)), None)
            if alt is not None:
                good.append(replace(m, expr=alt))
                dropped.append(f'{m.expr}: not offered, using {alt}')
            else:
                dropped.append(f'{m.expr}: not offered by this ncu')
        return good, dropped

    def collect(self, outdir, metrics):
        path = outdir / 'ncu.csv'
        if not path.exists():
            return [], [], 'ncu wrote no CSV'
        per_kernel, note = read_metric_csv(path.read_text())
        return normalize(per_kernel, metrics), [str(path)], note


class RocprofV3(Profiler):
    """`rocprofv3`.

    `--kernel-iteration-range` is what makes the warm-up skippable: the driver
    dispatches `warmup + iters` times and the range names the tail, so the
    launch that pays for the occupancy query and `hipFuncSetAttribute` is not
    in the sample.

    Counters are collected in passes and the hardware has room for only so many
    at once, so a large `--pmc` set silently becomes several application runs.
    `rocprofv3-avail pmc-check` is asked first, which is the vendor's own answer
    to whether a set fits.
    """

    def commands(self, exe, workload, batch, iters, warmup, symbol, outdir,
                 metrics):
        # One command per pass.  `validate` decides how the metrics are
        # grouped: one group where they fit together, one per counter where
        # the agent's slots do not hold them at once.
        groups = getattr(self, '_passes', None) or ([list(metrics)] if metrics
                                                    else [[]])
        out = []
        for i, group in enumerate(groups):
            tag = 'rocprof' if len(groups) == 1 else f'rocprof{i}'
            args = [self.invocation(), '--kernel-trace', '--stats',
                    '--output-format', 'csv', '-d', str(outdir), '-o', tag]
            if group:
                args += ['--pmc', *[m.expr for m in group]]
            if symbol:
                args += ['--kernel-include-regex', symbol]
            # 1-based and inclusive: the first `warmup` dispatches are skipped.
            args += ['--kernel-iteration-range',
                     f'{warmup + 1}-{warmup + iters}']
            out.append(args + ['--', str(exe), 'profile', workload, str(batch),
                               str(iters), str(warmup), '0'])
        return out

    def validate(self, metrics):
        """What this agent can collect, and in how many passes.

        `pmc-check` answers for a *set*, and a rejection says the set does not
        fit the hardware's counter slots -- not that the counters are absent.
        On gfx1150 the three defaults are each collectable alone and none of
        them together, so asking once and believing the answer reported
        "0 of 3 accepted" for an agent that has all three.

        So a rejected set is re-asked one metric at a time, and what survives
        is collected in one pass per metric (`commands` splits them).  That
        costs a run of the application per counter, which is the price the
        hardware sets; reporting the counters as missing does not avoid it,
        it just loses them.
        """
        # The kernel summary's columns are not counters: they cost no pass
        # and `pmc-check` does not know them.
        summary = [m for m in metrics if m.expr in self.SUMMARY_COLUMNS]
        metrics = [m for m in metrics if m not in summary]

        exe = shutil.which('rocprofv3-avail')
        if exe is None or not metrics:
            self._passes = [list(metrics)] if metrics else []
            return summary + list(metrics), []

        def fits(subset):
            proc = subprocess.run(
                [exe, 'pmc-check', *[m.expr for m in subset]],
                capture_output=True, text=True, check=False)
            # `pmc-check` says "Fatal error: ... not collected on agent" and
            # still exits 0, so the text decides rather than the status.
            text = proc.stdout + proc.stderr
            return proc.returncode == 0 and 'not collected' not in text

        if fits(metrics):
            self._passes = [list(metrics)]
            return summary + list(metrics), []

        good = [m for m in metrics if fits([m])]
        dropped = [f'{m.expr}: not collectable on this agent'
                   for m in metrics if m not in good]
        if good and len(good) > 1:
            dropped.append(
                f'the {len(good)} counters do not fit one pass; '
                f'collecting them in {len(good)} passes')
        self._passes = [[m] for m in good] if len(good) > 1 else (
            [good] if good else [])
        if not good:
            dropped.append('no default counter is collectable here; '
                           'run `rocprofv3-avail list --pmc` on this agent')
        return summary + good, dropped

    #: What rocprofv3 writes beside the counters.  Reading them as counter
    #: files produced a line of "no header row carrying a metric and a value
    #: column" per file per pass -- twelve notes saying nothing, for files
    #: that were never counter files.
    COUNTERS = '_counter_collection.csv'
    TIMING = '_kernel_stats.csv'
    #: Columns of the kernel summary, which is written by every pass.
    SUMMARY_COLUMNS = ('AverageNs', 'TotalDurationNs', 'MinNs', 'MaxNs')

    def collect(self, outdir, metrics):
        raw, rows, notes = [], {}, []
        for path in sorted(outdir.rglob('*' + self.COUNTERS)):
            raw.append(str(path))
            per_kernel, note = read_long_csv(path.read_text())
            if note:
                notes.append(f'{path.name}: {note}')
            for kernel, values in per_kernel.items():
                rows.setdefault(kernel, {}).update(values)

        # The duration is not a counter and is not in the counter file: it is
        # in the kernel summary, which every pass writes.  Without it the
        # table showed a kernel that took no time and achieved no FLOP/s,
        # beside traffic figures that were right.
        for path in sorted(outdir.rglob('*' + self.TIMING)):
            raw.append(str(path))
            per_kernel, _ = read_wide_csv(path.read_text())
            for kernel, values in per_kernel.items():
                if 'AverageNs' in values:
                    rows.setdefault(kernel, {}).setdefault(
                        'AverageNs', values['AverageNs'])

        if not rows:
            return [], raw, 'rocprofv3 wrote no counter rows'
        return normalize(rows, metrics), raw, '; '.join(notes)


class Unitrace(Profiler):
    """`unitrace`, from intel/pti-gpu.

    Level Zero metrics rather than a counter file: the tool writes its own
    report, and what is normalized out of it is the kernel timing. The deeper
    memory counters on this stack come from VTune (`gpu-hotspots`) and the
    roofline from Advisor, both of which are separate programs with their own
    output formats -- so this adapter collects what unitrace gives and names
    the other two rather than pretending to wrap them.

    An ahead-of-time build matters here more than elsewhere: a JIT build spends
    its first launch inside IGC, and no warm-up count reaches that because the
    compilation happens once per process rather than once per launcher.
    `build.py` passes `-fsycl-targets=spir64_gen` for this reason.
    """

    def commands(self, exe, workload, batch, iters, warmup, symbol, outdir,
                 metrics):
        args = [self.invocation(), '--device-timing',
                '--chrome-kernel-logging',
                '--output', str(outdir / 'unitrace')]
        if symbol:
            args += ['--include-kernels', symbol]
        return [args + ['--', str(exe), 'profile', workload, str(batch),
                        str(iters), str(warmup), '0']]

    def collect(self, outdir, metrics):
        raw = [str(p) for p in sorted(outdir.rglob('unitrace*'))]
        if not raw:
            return [], [], 'unitrace wrote no report'
        # Its CSV, where it produces one, is the same long shape; its text
        # report is not, and is kept rather than guessed at.
        rows: Dict[str, Dict[str, float]] = {}
        for path in sorted(outdir.rglob('*.csv')):
            per_kernel, _ = read_long_csv(Path(path).read_text())
            for kernel, values in per_kernel.items():
                rows.setdefault(kernel, {}).update(values)
        if not rows:
            return [], raw, ('kernel timings are in the unitrace report, '
                             'which is kept verbatim; no CSV to normalize')
        return normalize(rows, metrics), raw, ''


class Vtune(Profiler):
    """`vtune -collect gpu-hotspots`, then `vtune -report` into CSV.

    The Intel counterpart of the counter half. `unitrace` is the timing tool on
    this stack and reports its own text; the memory events that make a traffic
    amplification computable come from VTune, and they come out of a second
    invocation -- collection writes a result directory, reporting turns it into
    a table. Hence two commands rather than one.

    A roofline on Intel is Advisor's (`advisor --collect=roofline
    --profile-gpu`), not this one and not a reimplementation: it runs its own
    calibration and knows the stack's own ceilings. Named here rather than
    wrapped, because a wrapper that got the calibration wrong would produce a
    plot that looks like Advisor's and is not.
    """

    def commands(self, exe, workload, batch, iters, warmup, symbol, outdir,
                 metrics):
        result = outdir / 'vtune'
        program = [str(exe), 'profile', workload, str(batch), str(iters),
                   str(warmup), '0']
        # `characterization-mode=overview`, and the report is `summary`.
        # Measured on a Data Center GPU Max 1550, oneAPI 2025.0.1, one
        # collection read three ways: `-report hw-events` writes a header row
        # and nothing under it, `-report gpu-hotspots` writes nothing at all,
        # and `-report summary` writes 60 rows under overview against 28
        # under the source analysis.  A wrong pair produces an empty table on
        # every kernel, which reads as "the profiler found nothing" rather
        # than as "the wrong report was asked for".
        collect = [self.invocation(), '-collect', 'gpu-hotspots',
                   '-knob', 'characterization-mode=overview',
                   '-result-dir', str(result), '--', *program]
        report = [self.invocation(), '-report', 'summary',
                  '-result-dir', str(result), '-format', 'csv',
                  '-csv-delimiter', 'comma',
                  '-report-output', str(outdir / 'vtune.csv')]
        return [collect, report]

    def collect(self, outdir, metrics):
        path = outdir / 'vtune.csv'
        if not path.exists():
            return [], [], 'vtune wrote no CSV report'
        per_kernel, note = read_vtune_summary(path.read_text())
        return normalize(per_kernel, metrics), [str(path)], note


#: Metric sets, per vendor.  These are the names to check first on a new
#: driver or ROCm release -- `--dry-run` prints the command they build, and
#: `probe` asks the installed tool which of them it knows.
PROFILERS: Dict[str, Profiler] = {
    'ncu': NsightCompute('ncu', 'TF_NCU', 'ncu', (
        Metric('duration_ns', 'gpu__time_duration.sum'),
        # `dram__bytes_op_read` on current Nsight, `dram__bytes_read` on
        # older ones.  The wrong one is *accepted* and reports `n/a`, which
        # is why `validate` picks between them rather than letting the run
        # produce an empty traffic column.
        Metric('dram_read_bytes', 'dram__bytes_op_read.sum',
               alternatives=('dram__bytes_read.sum',)),
        Metric('dram_write_bytes', 'dram__bytes_op_write.sum',
               alternatives=('dram__bytes_write.sum',)),
        Metric('l2_bytes', 'lts__t_bytes.sum'),
        Metric('occupancy',
               'sm__warps_active.avg.pct_of_peak_sustained_active',
               scale=0.01, note='reported as a percentage'),
        Metric('grid_size', 'launch__grid_size'),
        Metric('block_size', 'launch__block_size'),
    )),
    'rocprofv3': RocprofV3('rocprofv3', 'TF_ROCPROFV3', 'rocprofv3', (
        # From the kernel summary rather than the counter file, which is why
        # it is not subject to `pmc-check` and costs no pass of its own.
        Metric('duration_ns', 'AverageNs'),
        Metric('dram_read_bytes', 'FETCH_SIZE', scale=1024.0,
               note='ROCm reports kilobytes'),
        Metric('dram_write_bytes', 'WRITE_SIZE', scale=1024.0,
               note='ROCm reports kilobytes'),
        Metric('occupancy', 'OccupancyPercent', scale=0.01),
    )),
    'unitrace': Unitrace('unitrace', 'TF_UNITRACE', 'unitrace', (
        # unitrace's own CSV, where it emits one, names the kernel duration
        # this way.  The deeper counters are VTune's; see the class docstring.
        Metric('duration_ns', 'Kernel Time (ns)'),
    )),
    'vtune': Vtune('vtune', 'TF_VTUNE', 'vtune', kernel_filter=False,
                   metrics=(
        # The task table's own column, not the run's `GPU Time`: the latter
        # is the whole invocation including the warm-up launches.
        Metric('duration_ns', 'Total Time', scale=1e9,
               note='VTune reports seconds'),
        Metric('occupancy', 'Occupancy(%)', scale=0.01,
               note='reported as a percentage'),
        Metric('simd_utilization', 'SIMD Utilization(%)', scale=0.01,
               note='reported as a percentage'),
        # No bytes: see `read_vtune_summary` on why this mode has none.
    )),
}

#: Which profiler answers for which device vendor, when none was named.
#: Intel has two and the default is the one that needs no license; `--tool
#: vtune` is the way to the memory counters.
BY_VENDOR = {'nvidia': 'ncu', 'amd': 'rocprofv3', 'intel': 'unitrace'}

#: What a vendor's run reaches for where its default is not installed.
#: VTune comes with oneAPI's base toolkit and unitrace only where somebody
#: built it -- BEAST's PVC nodes have the one and not the other -- and a
#: profile with the kernel's time and occupancy is worth more than none.
FALLBACK = {'intel': ('vtune',)}


def choose_tool(vendor: str, named: Optional[str] = None) -> Optional[str]:
    """The profiler for a device of `vendor`: the one `named`, else the
    vendor's default (`BY_VENDOR`), else, where that is not installed, the
    first of its others that is (`FALLBACK`).  Where none is, the default --
    whose absence the caller reports."""
    if named:
        return named
    tool = BY_VENDOR.get(vendor)
    if tool is None or PROFILERS[tool].binary() is not None:
        return tool
    for other in FALLBACK.get(vendor, ()):
        if PROFILERS[other].binary() is not None:
            return other
    return tool


# ----------------------------------------------------------------------
# Driving one suite
# ----------------------------------------------------------------------

def profile_unit(unit_build: bench_build.UnitBuild,
                 device: bench_run.Device, profiler: Profiler,
                 metrics: Sequence[Metric], args) -> List[Collection]:
    out: List[Collection] = []
    by_name = {w.name: w for w in unit_build.unit.workloads}
    # A dry run reports on everything that *generated*, which needs no
    # compiler: the point of printing a command without running it is to check
    # it on a machine that has the profiler, which is rarely the machine that
    # has the toolchain.
    exe = unit_build.exe or Path('<unbuilt>')
    for record in unit_build.workloads:
        if record.launches > 1:
            # The adapters select one kernel by its symbol and skip a number
            # of its launches; a workload of several launches is several
            # kernels, and its symbol names none of them.
            continue
        if args.dry_run:
            if record.symbol is None:
                continue
        elif not record.ok:
            continue
        outdir = (args.out / unit_build.unit.label /
                  bench_build.driver_bench.slug(record.name))
        if not args.dry_run:
            outdir.mkdir(parents=True, exist_ok=True)
        commands = profiler.commands(
            exe, record.name, args.batch, args.iters, args.warmup,
            record.symbol, outdir, metrics)
        collection = Collection(workload=record.name, symbol=record.symbol,
                                commands=commands, outdir=outdir,
                                config=unit_build.unit.config.label)
        if args.dry_run:
            out.append(collection)
            continue

        env = os.environ.copy()
        if device.vendor == 'nvidia':
            env['CUDA_VISIBLE_DEVICES'] = str(device.index)
        elif device.vendor == 'amd':
            env['HIP_VISIBLE_DEVICES'] = str(device.index)
        # The profilers format their CSV in the caller's locale: under a
        # German one `ncu` writes `121.985.536` for the byte count and
        # `16,39` for the percentage, which a reader taking `.` for a decimal
        # point turns into nothing at all -- the traffic column came out
        # empty and the amplification read 0.00.  Asked for in the
        # environment rather than repaired in the parser, because a thousands
        # separator that is also a decimal point cannot be undone afterwards.
        env['LC_ALL'] = 'C'
        env['LANG'] = 'C'
        log = []
        for step, command in enumerate(commands):
            try:
                proc = subprocess.run(command, capture_output=True, text=True,
                                      timeout=args.timeout, check=False,
                                      env=env)
            except subprocess.TimeoutExpired:
                collection.error = (f'step {step + 1} timed out after '
                                    f'{args.timeout}s')
                break
            log.append(' '.join(command) + '\n\n' + proc.stdout + '\n'
                       + proc.stderr)
            if proc.returncode != 0:
                tail = (proc.stderr.strip().splitlines()
                        or ['(no output)'])[-2:]
                collection.error = (f'step {step + 1} exited '
                                    f'{proc.returncode}: ' + ' / '.join(tail))
                break
        (outdir / 'tool.log').write_text('\n\n'.join(log))

        rows, raw, note = profiler.collect(outdir, metrics)
        collection.rows, collection.raw = rows, [*raw, str(outdir / 'tool.log')]
        if note:
            collection.dropped.append(note)

        # The join that makes the counters mean something: measured bytes
        # against the bytes the operation could not avoid.
        cost = list_cost(by_name[record.name].descrs(), batch=args.batch,
                         datatype=unit_build.unit.datatype)
        for row in rows:
            row['compulsory_bytes'] = cost.bytes
            row['flops'] = cost.flops
            measured = ((row.get('dram_read_bytes') or 0.0)
                        + (row.get('dram_write_bytes') or 0.0))
            if cost.bytes and measured:
                row['traffic_amplification'] = measured / cost.bytes
            if row.get('duration_ns'):
                row['gflops'] = cost.flops / row['duration_ns']
        out.append(collection)
    return out


def report(collections: Sequence[Collection], dry_run: bool,
           metrics: Sequence[Metric] = ()) -> None:
    """The normalized figures of every kernel, and those of `metrics` that
    are none of them in a table of their own."""
    if dry_run:
        for c in collections:
            print(f'# {c.workload}')
            for command in c.commands:
                print('  ' + ' '.join(command))
        return

    good = [(c, r) for c in collections for r in c.rows]
    # The configuration only where there are several to tell apart.
    wide = max((len(c.config) for c, _ in good), default=0)
    if len({c.config for c, _ in good}) < 2:
        wide = 0

    def name(c):
        return f'{c.workload[:28]:28s} ' + (f'{c.config:{wide}s} '
                                            if wide else '')

    if good:
        config = f'{"config":{wide}s} ' if wide else ''
        head = (f'{"workload":28s} {config}{"kernel":22s} {"dur ns":>10s} '
                f'{"DRAM MB":>9s} {"compulsory MB":>14s} {"x":>6s} '
                f'{"GFLOP/s":>9s} {"occ":>5s}')
        print(head)
        print('-' * len(head))
        for c, r in good:
            measured = ((r.get('dram_read_bytes') or 0.0)
                        + (r.get('dram_write_bytes') or 0.0))
            print(f'{name(c)}{str(r["kernel"])[:22]:22s} '
                  f'{(r.get("duration_ns") or 0):10.1f} '
                  f'{measured / 1e6:9.2f} '
                  f'{(r.get("compulsory_bytes") or 0) / 1e6:14.2f} '
                  f'{(r.get("traffic_amplification") or 0):6.2f} '
                  f'{(r.get("gflops") or 0):9.1f} '
                  f'{(r.get("occupancy") or 0):5.2f}')

    own = [m for m in metrics if m.key not in NORMALIZED]
    if good and own:
        print()
        for n, m in enumerate(own, 1):
            print(f'[{n}] {m.expr}')
        head = (f'{"workload":28s} ' + (f'{"config":{wide}s} ' if wide else '')
                + ' '.join(f'{f"[{n}]":>12s}'
                           for n in range(1, len(own) + 1)))
        print(head)
        print('-' * len(head))
        for c, r in good:
            print(name(c) + ' '.join(
                f'{r[m.key]:12.6g}' if m.key in r else f'{"-":>12s}'
                for m in own))

    failed = [c for c in collections if c.error]
    if failed:
        print(f'\n{len(failed)} collections failed:')
        for c in failed:
            print(f'  {c.workload}: {c.error}')
    notes = {n for c in collections for n in c.dropped}
    for note in sorted(notes):
        print(f'note: {note}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('suite', type=Path, nargs='?')
    ap.add_argument('--tool', choices=sorted(PROFILERS), default=None)
    ap.add_argument('--probe', action='store_true',
                    help='report which profilers are here and which metrics '
                         'they know, and run nothing')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the command lines without running them')
    ap.add_argument('--backend', default=None)
    ap.add_argument('--arch', default=None)
    ap.add_argument('--workloads', default='*')
    ap.add_argument('--configs', default=None,
                    help='comma-separated configurations: the suite\'s, or '
                         'any other suite.CONFIGS names; a leading + adds '
                         'them to the suite\'s')
    ap.add_argument('--batch', type=int, default=65536)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--metrics', default=None,
                    help='comma-separated vendor metric names, replacing the '
                         'default set for the chosen tool; a leading + adds '
                         'them to it')
    ap.add_argument('--timeout', type=float, default=1800.0)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out', type=Path, default=Path('profile-out'))
    args = ap.parse_args()

    devices = bench_run.detect_devices(args.backend, args.arch)

    if args.probe:
        for name, profiler in sorted(PROFILERS.items()):
            exe = profiler.binary()
            if exe is None:
                print(f'{name:11s} not found (set ${profiler.env})')
                continue
            good, dropped = profiler.validate(profiler.metrics)
            print(f'{name:11s} {exe}')
            print(f'            {profiler.version()}')
            print(f'            {len(good)}/{len(profiler.metrics)} '
                  f'default metrics accepted')
            for message in dropped:
                print(f'            - {message}')
        for device in devices:
            print(f'device      {device.vendor} {device.spec.arch} '
                  f'({device.name}) -> {BY_VENDOR.get(device.vendor, "?")}')
        return 0

    if args.suite is None:
        ap.error('a suite is required unless --probe is given')

    if not devices and not args.dry_run:
        print('no device detected; pass --arch to build, --dry-run to look',
              file=sys.stderr)
        return 2
    device = devices[0] if devices else bench_run.Device(
        suite_mod.TargetSpec(args.backend or 'cuda', args.arch or 'sm_80'),
        'nvidia', 0, 'none')

    tool = choose_tool(device.vendor, args.tool)
    if tool != (args.tool or BY_VENDOR.get(device.vendor)):
        print(f'note: {BY_VENDOR.get(device.vendor)} not found; {tool} '
              f'instead', file=sys.stderr)
    profiler = PROFILERS.get(tool)
    if profiler is None:
        print(f'no profiler for vendor {device.vendor!r}; pass --tool',
              file=sys.stderr)
        return 2
    if profiler.binary() is None and not args.dry_run:
        print(f'{profiler.default} not found; set ${profiler.env}, or use '
              f'tools/bench/run.py, which needs no profiler', file=sys.stderr)
        return 2

    metrics = asked_metrics(args.metrics, profiler.metrics)
    dropped: List[str] = []
    if not args.dry_run:
        metrics, dropped = profiler.validate(metrics)
    for message in dropped:
        print(f'note: {message}', file=sys.stderr)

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
    if not spec.workloads or not spec.configs:
        print('nothing left after filtering', file=sys.stderr)
        return 2

    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
    collections: List[Collection] = []
    for unit in suite_mod.expand(spec, [device.spec]):
        built = bench_build.build(unit, jobs=args.jobs)
        if built.exe is None and not args.dry_run:
            print(f'{unit.label}: {built.error or "no binary"}',
                  file=sys.stderr)
            continue
        collections.extend(
            profile_unit(built, device, profiler, metrics, args))

    report(collections, args.dry_run, metrics)

    if not args.dry_run:
        blob = {
            'tool': profiler.name,
            'version': profiler.version(),
            'device': asdict(device),
            'batch': args.batch, 'iters': args.iters, 'warmup': args.warmup,
            'metrics': [asdict(m) for m in metrics],
            'dropped': dropped,
            'collections': [
                {**{k: v for k, v in asdict(c).items() if k != 'outdir'},
                 'outdir': str(c.outdir)}
                for c in collections],
        }
        (args.out / 'profile.json').write_text(
            json.dumps(blob, indent=2, default=str))
        print(f'\nwritten: {args.out / "profile.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The profiler adapters build the command they meant to build.

None of this needs a GPU, a profiler or a toolchain, which is the point: the
machines that have `ncu` are not the machines anyone edits this on, and a flag
that is wrong is otherwise discovered by a queued job failing in half an hour.
What can be checked here is the part that is arithmetic and structure -- which
dispatches the sample window names, that the two vendors' ways of spelling that
window mean the same window, that the driver arguments are in the order the
driver reads them, and that a unit conversion happens where the vendor's unit
differs from the normalized one.

What cannot be checked here is whether `dram__bytes_read.sum` is still a metric
name. `--probe` asks the installed tool that, and `--dry-run` prints the
command for someone to read on a machine that has it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import places

TOOLS = places.ROOT / "tools"
for extra in (str(TOOLS / "bench"), str(TOOLS)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import profile as bench_profile  # noqa: E402


WARMUP, ITERS, BATCH = 5, 3, 65536
SYMBOL = "kernel_kernel_deadbeef"


def _commands(tool: str, tmp_path: Path):
    profiler = bench_profile.PROFILERS[tool]
    return profiler.commands(Path("/bin/bench"), "gemm_square_16", BATCH,
                             ITERS, WARMUP, SYMBOL, tmp_path,
                             profiler.metrics)


def _collecting(tool: str, tmp_path: Path):
    """The step that runs the program.

    Not always the only step: VTune collects and then reports, and only the
    first of those carries the driver.
    """
    for command in _commands(tool, tmp_path):
        if "/bin/bench" in command:
            return command
    raise AssertionError(f"{tool}: no step invokes the program")


# -- the driver's own arguments --------------------------------------------- #

@pytest.mark.parametrize("tool", sorted(bench_profile.PROFILERS))
def test_the_driver_is_invoked_in_profile_mode_with_the_arguments_it_reads(
        tool, tmp_path):
    """`driver_bench` reads argv as mode, workload, batch, iters, warmup,
    device. Getting the order wrong here does not fail: the driver parses
    `atoll` of a workload name as zero, runs no iterations, and the profiler
    dutifully reports on nothing."""
    cmd = _collecting(tool, tmp_path)
    tail = cmd[cmd.index("/bin/bench"):]
    assert tail == ["/bin/bench", "profile", "gemm_square_16", str(BATCH),
                    str(ITERS), str(WARMUP), "0"]


@pytest.mark.parametrize("tool", sorted(bench_profile.PROFILERS))
def test_the_tool_and_the_program_are_separated_the_way_that_tool_wants(
        tool, tmp_path):
    """`rocprofv3` and `unitrace` need `--`; `ncu` takes the program bare and
    would treat `--` as a file name."""
    cmd = _collecting(tool, tmp_path)
    if tool == "ncu":
        assert "--" not in cmd
    else:
        assert cmd[cmd.index("/bin/bench") - 1] == "--"


# -- the sample window ------------------------------------------------------ #

def test_both_vendors_name_the_same_dispatches(tmp_path):
    """The driver dispatches `warmup + iters` times and the sample is the tail.

    Nsight counts skipped launches, ROCm names a one-based inclusive range, and
    the two spellings have to pick out the same launches or a comparison
    between a CUDA and a ROCm collection is comparing a warm kernel with a cold
    one. Pinned together, in one test, because the invariant is the agreement
    and not either arithmetic on its own.
    """
    ncu = _collecting("ncu", tmp_path)
    assert ncu[ncu.index("--launch-skip") + 1] == str(WARMUP)
    assert ncu[ncu.index("--launch-count") + 1] == str(ITERS)

    roc = _collecting("rocprofv3", tmp_path)
    lo, hi = roc[roc.index("--kernel-iteration-range") + 1].split("-")
    # one-based and inclusive: dispatches WARMUP+1 .. WARMUP+ITERS
    assert int(lo) == WARMUP + 1
    assert int(hi) == WARMUP + ITERS
    assert int(hi) - int(lo) + 1 == ITERS


def test_the_warm_up_launch_is_never_in_the_sample(tmp_path):
    """The launcher does its occupancy query and `cudaFuncSetAttribute` on the
    first call only, so dispatch one is a different measurement from the rest.
    A zero warm-up is the caller's business; that the window starts after
    whatever warm-up was asked for is not."""
    for warmup in (0, 1, 17):
        roc = bench_profile.PROFILERS["rocprofv3"].commands(
            Path("/bin/bench"), "w", BATCH, ITERS, warmup, SYMBOL, tmp_path,
            ())[0]
        lo = int(roc[roc.index("--kernel-iteration-range") + 1].split("-")[0])
        assert lo == warmup + 1


@pytest.mark.parametrize("tool", sorted(bench_profile.PROFILERS))
def test_the_symbol_filter_is_used_wherever_the_tool_has_one(tool, tmp_path):
    """A binary holds every workload of its configuration.

    What keeps a collection to one kernel is the invocation -- the driver runs
    one workload per process -- and the filter is a second line, excluding the
    runtime's own dispatches. VTune has no collection-time filter and relies on
    the first line alone, which is why the capability is declared rather than
    assumed: a tool silently not filtering looks exactly like a tool filtering
    correctly until the day the binary dispatches twice.
    """
    profiler = bench_profile.PROFILERS[tool]
    cmd = _collecting(tool, tmp_path)
    if profiler.kernel_filter:
        assert any(SYMBOL in part for part in cmd)
    else:
        assert cmd[cmd.index("/bin/bench") + 1] == "profile"
        assert cmd[cmd.index("/bin/bench") + 2] == "gemm_square_16"


def test_a_command_is_printable_without_the_tool_installed(tmp_path):
    """`--dry-run` exists to be read on a machine that has the profiler, which
    is rarely the machine that has the compiler. A `None` in the argv makes the
    printing itself fail."""
    for tool in bench_profile.PROFILERS:
        for cmd in _commands(tool, tmp_path):
            assert all(isinstance(part, str) for part in cmd)
            assert " ".join(cmd)


# -- reading what comes back ------------------------------------------------ #

NCU_CSV = '''==PROF== Connected to process 4711
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","kernel_kernel_deadbeef","gpu__time_duration.sum","ns","12,345.60"
"0","kernel_kernel_deadbeef","dram__bytes_read.sum","byte","1048576"
"0","kernel_kernel_deadbeef","launch__grid_size","","108"
"0","kernel_kernel_deadbeef","sm__throughput.avg.pct_of_peak","%","n/a"
'''

ROCPROF_CSV = '''"Correlation_Id","Dispatch_Id","Kernel_Name","Grid_Size","Counter_Name","Counter_Value"
"1","6","kernel_kernel_deadbeef","65536","FETCH_SIZE","2048"
"1","6","kernel_kernel_deadbeef","65536","WRITE_SIZE","1024"
'''


def test_both_vendors_csv_is_the_same_long_shape():
    """One row per kernel per metric, with the headings spelled differently.
    Two readers would be two places for the same tolerance to be missing from
    one of them."""
    ncu, _ = bench_profile.read_long_csv(NCU_CSV)
    roc, _ = bench_profile.read_long_csv(ROCPROF_CSV)
    assert ncu["kernel_kernel_deadbeef"]["dram__bytes_read.sum"] == 1048576
    assert roc["kernel_kernel_deadbeef"]["FETCH_SIZE"] == 2048


def test_a_banner_before_the_header_is_skipped():
    """`ncu` writes progress lines above its CSV. Refusing the file over them
    throws away a collection nobody can repeat without the machine."""
    per_kernel, _ = bench_profile.read_long_csv(NCU_CSV)
    assert per_kernel


def test_thousands_separators_and_unavailable_values_survive():
    """A value of `n/a` is one metric missing, not a broken file."""
    per_kernel, note = bench_profile.read_long_csv(NCU_CSV)
    values = per_kernel["kernel_kernel_deadbeef"]
    assert values["gpu__time_duration.sum"] == pytest.approx(12345.6)
    assert "sm__throughput.avg.pct_of_peak" not in values
    assert "skipped" in note


def test_a_file_with_no_metric_column_says_so_rather_than_returning_nothing():
    rows, note = bench_profile.read_long_csv("a,b\n1,2\n")
    assert rows == {}
    assert "header" in note


# -- units ------------------------------------------------------------------ #

def test_kilobytes_become_bytes_and_percent_becomes_a_fraction():
    """ROCm reports `FETCH_SIZE` in kilobytes and Nsight `dram__bytes_read.sum`
    in bytes. Mixing them silently is a factor of 1024 in a column nobody
    re-derives."""
    roc, _ = bench_profile.read_long_csv(ROCPROF_CSV)
    rows = bench_profile.normalize(
        roc, bench_profile.PROFILERS["rocprofv3"].metrics)
    assert rows[0]["dram_read_bytes"] == 2048 * 1024
    assert rows[0]["dram_write_bytes"] == 1024 * 1024

    ncu, _ = bench_profile.read_long_csv(NCU_CSV)
    rows = bench_profile.normalize(ncu,
                                   bench_profile.PROFILERS["ncu"].metrics)
    assert rows[0]["dram_read_bytes"] == 1048576


def test_the_vendor_row_is_kept_whole():
    """Only a short set is normalized; everything else stays under `vendor` so
    a metric this does not understand is still in the report."""
    ncu, _ = bench_profile.read_long_csv(NCU_CSV)
    row = bench_profile.normalize(ncu,
                                  bench_profile.PROFILERS["ncu"].metrics)[0]
    assert "launch__grid_size" in row["vendor"]
    assert row["grid_size"] == 108


def test_every_normalized_key_a_metric_claims_is_in_the_declared_set():
    """`NORMALIZED` is what a consumer may rely on. A metric normalizing to a
    key outside it is a column that appears in one vendor's rows and no
    other's, which is the shape of an accidental cross-vendor comparison."""
    for name, profiler in bench_profile.PROFILERS.items():
        for metric in profiler.metrics:
            assert metric.key in bench_profile.NORMALIZED, (
                f"{name}: {metric.expr} normalizes to {metric.key!r}")


# -- metrics of one's own ---------------------------------------------------- #

STAGE = "l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed"


def test_a_metric_asked_for_by_name_keeps_its_place_in_the_table():
    """`--metrics` names the vendor's metrics.  One that the default set has,
    under either of its spellings, is still the normalized quantity: without
    that the time and the bytes read 0.0 beside the counter asked for."""
    ncu = bench_profile.PROFILERS["ncu"].metrics
    time, reads, own = bench_profile.asked_metrics(
        f"gpu__time_duration.sum,dram__bytes_read.sum,{STAGE}", ncu)
    assert (time, reads) == tuple(
        m for m in ncu if m.key in ("duration_ns", "dram_read_bytes"))
    assert own == bench_profile.Metric(STAGE, STAGE)


def test_a_plus_adds_to_the_default_set_and_repeats_none_of_it():
    ncu = bench_profile.PROFILERS["ncu"].metrics
    asked = bench_profile.asked_metrics(f"+{STAGE},lts__t_bytes.sum", ncu)
    assert asked == (*ncu, bench_profile.Metric(STAGE, STAGE))
    for nothing in (None, ""):
        assert bench_profile.asked_metrics(nothing, ncu) == ncu


def _collection(workload, config, **row):
    return bench_profile.Collection(
        workload=workload, symbol="k", commands=[], outdir=Path("out"),
        rows=[{"kernel": "kernel_1", **row}], config=config)


def test_the_metrics_asked_for_are_printed_beside_the_normalized_ones(capsys):
    """In a table of their own, by number, as their names are longer than
    their values; a kernel that has none of one says so."""
    metrics = bench_profile.asked_metrics(
        f"+{STAGE},sm__inst_issued.sum",
        bench_profile.PROFILERS["ncu"].metrics)
    bench_profile.report(
        [_collection("volume", "one-element", duration_ns=2.0, **{
            STAGE: 86.31, "sm__inst_issued.sum": 1234567.0}),
         _collection("volume", "multi-element", duration_ns=1.0,
                     **{STAGE: 72.76})], False, metrics)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:4] == ["workload", "config", "kernel", "dur"]
    assert lines[2].split()[:4] == ["volume", "one-element", "kernel_1",
                                    "2.0"]
    assert lines[5:7] == [f"[1] {STAGE}", "[2] sm__inst_issued.sum"]
    assert lines[7].split() == ["workload", "config", "[1]", "[2]"]
    assert [line.split() for line in lines[9:]] == [
        ["volume", "one-element", "86.31", "1.23457e+06"],
        ["volume", "multi-element", "72.76", "-"]]


def test_one_configuration_needs_no_column_and_the_default_set_no_table(
        capsys):
    bench_profile.report([_collection("volume", "baseline", duration_ns=2.0)],
                         False, bench_profile.PROFILERS["ncu"].metrics)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and "config" not in lines[0]
    assert "baseline" not in lines[2]


def test_a_run_collects_and_prints_what_it_was_asked_for(
        monkeypatch, tmp_path, capsys):
    ncu = type(bench_profile.PROFILERS["ncu"])
    monkeypatch.setattr(ncu, "binary", lambda self: "ncu")
    monkeypatch.setattr(ncu, "version", lambda self: "")
    monkeypatch.setattr(ncu, "validate", lambda self, metrics: (metrics, []))
    monkeypatch.setattr(bench_profile.bench_run, "detect_devices",
                        lambda *a: [bench_profile.bench_run.Device(
                            bench_profile.suite_mod.TargetSpec(
                                "cuda", "sm_90"), "nvidia", 0, "GH200")])
    monkeypatch.setattr(bench_profile.bench_build, "build",
                        lambda unit, jobs: SimpleNamespace(exe="bench"))
    monkeypatch.setattr(
        bench_profile, "profile_unit",
        lambda built, device, profiler, metrics, args: [_collection(
            "volume", "baseline", **{m.key: 7.0 for m in metrics})])
    monkeypatch.setattr(sys, "argv", [
        "profile.py", str(TOOLS / "bench" / "suites" / "corpus.py"),
        "--configs", "baseline", "--metrics", STAGE, "--out", str(tmp_path)])
    assert bench_profile.main() == 0
    out = capsys.readouterr().out
    assert f"[1] {STAGE}" in out
    volume = [line.split() for line in out.splitlines()
              if line.startswith("volume")]
    # A line a unit of the suite in the first table and in the second.
    assert volume[0][2] == "0.0" and volume[-1] == ["volume", "7"]


def test_a_collection_says_which_configuration_it_is_of(tmp_path):
    unit = SimpleNamespace(workloads=(), label="unit",
                           config=SimpleNamespace(label="one-element"))
    built = SimpleNamespace(unit=unit, exe=None, workloads=[
        SimpleNamespace(name="volume", symbol="k", launches=1)])
    args = SimpleNamespace(dry_run=True, out=tmp_path, batch=BATCH,
                           iters=ITERS, warmup=WARMUP)
    ncu = bench_profile.PROFILERS["ncu"]
    found, = bench_profile.profile_unit(built, None, ncu, ncu.metrics, args)
    assert found.config == "one-element"


def test_each_vendor_has_a_profiler_and_each_profiler_a_metric_set():
    assert set(bench_profile.BY_VENDOR) == {"nvidia", "amd", "intel"}
    for vendor, tool in bench_profile.BY_VENDOR.items():
        assert tool in bench_profile.PROFILERS, vendor
    for name, profiler in bench_profile.PROFILERS.items():
        assert profiler.metrics, f"{name} normalizes nothing"


def test_a_multi_step_tool_runs_the_program_once():
    """VTune collects and then reports. A second step that also carried the
    driver would run the workload twice and report on the second run's
    directory, which the first step's counters are not in."""
    steps = _commands("vtune", Path("/tmp"))
    assert len(steps) == 2
    assert sum("/bin/bench" in step for step in steps) == 1
    assert "-report" in steps[1]


def test_the_intel_default_needs_no_license():
    """`unitrace` is free and `vtune` is not, so an unqualified Intel run
    reaches for the one that is there. The memory counters are behind
    `--tool vtune`, and that is a choice the caller makes knowingly."""
    assert bench_profile.BY_VENDOR["intel"] == "unitrace"


def test_an_intel_run_without_unitrace_takes_vtune(monkeypatch, tmp_path):
    """BEAST's PVC nodes have VTune with oneAPI and no unitrace: the default
    not being there is no reason to profile nothing.  A tool named stays the
    tool, and with neither installed the default is kept for the caller to
    report."""
    vtune = tmp_path / "vtune"
    vtune.write_text("")
    monkeypatch.delenv("TF_UNITRACE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("TF_VTUNE", str(vtune))
    assert bench_profile.choose_tool("intel") == "vtune"
    assert bench_profile.choose_tool("intel", "unitrace") == "unitrace"
    monkeypatch.delenv("TF_VTUNE")
    assert bench_profile.choose_tool("intel") == "unitrace"

def test_the_vtune_summary_is_read_as_a_table_and_not_as_long_format():
    """VTune does not write the long format ncu and rocprofv3 do.  It writes
    an indented document flattened into CSV, and the kernel's own figures are
    in a nested table inside it."""
    text = (
        "Hierarchy Level,Metric Name,Metric Value\n"
        "0,Elapsed Time,4.979711\n"
        "1,GPU Time,0.009750\n"
        "1,Occupancy,8.4\n"
        "2,Computing Task,Total Time,Occupancy(%),SIMD Utilization(%)\n"
        '2,"kernel_kernel_70ff80f1(sycl::queue*)",0.003859,5.5,12.5\n'
        "0,Collection and Platform Info,\n"
        "1,Computer Name,sap4\n")
    rows, note = bench_profile.read_vtune_summary(text)
    assert note == ""
    (kernel, values), = rows.items()
    assert kernel.startswith("kernel_kernel_70ff80f1")
    assert values["Total Time"] == pytest.approx(0.003859)
    assert values["Occupancy(%)"] == pytest.approx(5.5)


def test_the_task_occupancy_wins_over_the_runs():
    """The run-level figure is averaged over an interval that includes the
    gaps between launches; the task's is the kernel's own."""
    text = (
        "Hierarchy Level,Metric Name,Metric Value\n"
        "1,Occupancy,8.4\n"
        "2,Computing Task,Total Time,Occupancy(%)\n"
        "2,k,0.001,5.5\n")
    rows, _ = bench_profile.read_vtune_summary(text)
    assert rows["k"]["Occupancy(%)"] == pytest.approx(5.5)
    assert rows["k"]["Occupancy"] == pytest.approx(8.4)   # kept, not confused
    normalized, = bench_profile.normalize(
        rows, bench_profile.PROFILERS["vtune"].metrics)
    assert normalized["occupancy"] == pytest.approx(0.055)


def test_a_summary_with_no_task_table_still_carries_the_runs_figures():
    """One invocation runs one workload, so the run-level metrics are that
    workload's -- reporting nothing would throw away a measurement that was
    taken."""
    rows, note = bench_profile.read_vtune_summary(
        "Hierarchy Level,Metric Name,Metric Value\n1,GPU Time,0.5\n")
    assert note == ""
    assert rows["(the run)"]["GPU Time"] == pytest.approx(0.5)


def test_a_summary_with_nothing_in_it_says_so():
    rows, note = bench_profile.read_vtune_summary("Hierarchy Level,x,y\n")
    assert not rows and "neither" in note


def test_vtune_collects_in_the_mode_whose_report_has_rows():
    """`profiling-mode=source-analysis` with `-report hw-events` writes a
    header row and nothing under it, on every kernel."""
    steps = _commands("vtune", Path("/tmp"))
    assert "characterization-mode=overview" in steps[0]
    assert "summary" in steps[1]

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Turn a build unit into one binary, and say what the compiler said about it.

Deliberately not `tests/harness/toolchain.py`. That one compiles with no
optimization flag at all, which is right where the question is whether the
numbers come out correct and wrong where the question is how long they take:
under `hipcc` and `icpx` it means `-O0`, and a measurement of `-O0` code is a
measurement of nothing anybody runs. `tools/register_usage.py` already passes
`-O3` itself for the same reason.

`-DNDEBUG` comes with it, which turns `CHECK_ERR` into a no-op -- so a binary
from this path checks nothing, and correctness has to have been established on
the harness path before a number from here means anything.

## One object per workload, dropped on failure

A corpus contains cases a given toolchain refuses;
`tests/kernels/test_corpus.py` lists some per backend. Compiling each workload
separately and linking the survivors keeps one refusal from costing every other
measurement, and records which refused and why -- which is a result rather than
an accident, and is the same arrangement `lanes.search` uses for a candidate
that does not build.

## What the compiler is asked on the way past

The resource remarks cost nothing extra: `-Xptxas=-v`, ROCm's
`-Rpass-analysis=kernel-resource-usage`, IGC's spill warnings. They are read
by `tensorforge.toolchain`, the parsers every caller of a compiler shares, so
registers, spills and occupancy land in the manifest beside the timings
without a second compilation.

## What making a kernel costs

Generating each workload and compiling its translation unit are timed, and
the object and the code the emitter laid down are sized -- the second against
the target's instruction cache (`analysis.icache`).  A production build makes
every kernel of a configuration, so what one costs is part of what a
generator is, and a cache hit reads back what its compilation cost when it ran.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / 'src', ROOT / 'tests', ROOT / 'tools'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from harness import driver_bench, whole_files                   # noqa: E402
from tensorforge import toolchain                               # noqa: E402
from tensorforge.analysis.cost import (Cost, list_cost,         # noqa: E402
                                       sequence_cost)
from tensorforge.analysis.icache import code_bytes              # noqa: E402
from tensorforge.analysis.pipeline import executed_flops        # noqa: E402
from tensorforge.common.context import Context, Options         # noqa: E402
from tensorforge.common.options import of_a_kernel              # noqa: E402
from tensorforge.generators import lanes                        # noqa: E402
from tensorforge.frontend.yateto import DescriptionReader       # noqa: E402
from tensorforge.generators.generator import Generator          # noqa: E402

import suite                                                    # noqa: E402
from capture import operations_of                               # noqa: E402
from suite import BuildUnit, Config, Workload                   # noqa: E402

INCLUDE = ROOT / 'src' / 'tensorforge' / 'include'

#: Where built binaries live.  Per user and content-addressed, so a rerun of an
#: unchanged unit skips the compilation entirely -- which matters because a
#: configuration sweep rebuilds the same workloads at every point that did not
#: change.
CACHE = Path(os.environ.get(
    'TF_BENCH_CACHE', Path.home() / '.cache' / 'tensorforge-bench'))


@dataclass(frozen=True)
class Compiler:
    """How the benchmark builds with one compiler of `toolchain.COMPILERS`.

    What the entry says -- the binary, the target, the report flags, the
    runtime translation unit -- plus what a measurement needs on top: `-O3`
    and `-DNDEBUG`, and the line information a profiler maps back to source.
    """
    entry: toolchain.Compiler
    extra: Tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.entry.backend

    @property
    def aux(self) -> str:
        return self.entry.aux

    def parse(self, log: str, functions: Sequence[str] = ()
              ) -> Dict[str, int]:
        """What the compiler said about `functions`, or about all of the file
        where it names none of them: a file holds others besides the
        workload's own -- the kernel of a small batch, the function of a
        large one, whose registers and spills are not its figures."""
        if self.entry.backend == 'cuda':
            log = toolchain.ptxas_entries(log, tuple(functions)) or log
        return toolchain.report_fields(self.entry.backend, log)

    def compile_flags(self, arch: str) -> List[str]:
        return [*self.entry.language_flags(), '-O3', '-DNDEBUG',
                *self.entry.target_flags(arch), *self.entry.report_flags(),
                *self.extra]

    def link_flags(self, arch: str) -> List[str]:
        return self.compile_flags(arch)

    def source_suffix(self) -> str:
        return self.entry.suffix


#: Keyed by the *generator* backend, since that is what a `TargetSpec` carries.
#: `esimd` and `oneapi` are one toolchain and two code generators, which is
#: exactly why they are separate build units: the binaries differ, the compiler
#: does not.  Ahead of time for `icpx` (`toolchain.Icpx`): a JIT build never
#: reaches IGC, so it reports nothing about registers or spills, and it moves
#: the first launch's compilation into the measurement, where a warm-up cannot
#: reach it because the compilation happens once per process and not once per
#: launcher.
COMPILERS: Dict[str, Compiler] = {
    'cuda': Compiler(toolchain.COMPILERS['cuda'], ('-lineinfo',)),
    'hip': Compiler(toolchain.COMPILERS['hip'], ('-g1',)),
    'oneapi': Compiler(toolchain.COMPILERS['oneapi']),
    'esimd': Compiler(toolchain.COMPILERS['esimd']),
    'acpp': Compiler(toolchain.COMPILERS['acpp']),
}


def compiler_binary(compiler: Compiler) -> Optional[str]:
    return compiler.entry.find()


@dataclass
class WorkloadBuild:
    """What became of one workload in one unit."""
    name: str
    origin: str
    symbol: Optional[str] = None
    obj: Optional[Path] = None
    #: Registers, spills, occupancy -- whatever the toolchain volunteered.
    static: Dict[str, int] = field(default_factory=dict)
    cost: Optional[object] = None
    #: Flops the built kernel performs per element, counted off the emitted
    #: program rather than off the operation (`analysis.pipeline`).  `None`
    #: where the emitter could not say.  The third figure beside `cost.flops`
    #: and `cost.nonzero_flops`, and the only one that includes the lanes a
    #: padded destination computes on and nobody reads.
    executed_flops: Optional[int] = None
    lanes: Optional[int] = None
    #: What the workload cost to make, and what it came to: seconds spent
    #: generating it (the lane deduction and any tuning included) and
    #: compiling its translation unit, the size of its object, and the code
    #: the emitter laid down as the instruction cache sees it
    #: (`analysis.icache`) beside that cache's capacity on the target.
    #: `None` where a figure was not taken: a generation that failed has no
    #: code, and a compilation nobody timed has no time rather than zero.
    generate_s: Optional[float] = None
    compile_s: Optional[float] = None
    object_bytes: Optional[int] = None
    code_bytes: Optional[int] = None
    icache_bytes: Optional[int] = None
    #: How many launches the workload is, and the kernel each one runs, in
    #: order: one and the workload's own kernel unless the configuration cuts
    #: it (`Config.partition`).
    launches: int = 1
    kernels: List[str] = field(default_factory=list)
    #: The functions those are in the file (`Generator.entry_functions`),
    #: which the compiler's report is read for; none where that is all of it.
    functions: List[str] = field(default_factory=list)
    error: str = ''

    def cost_fields(self) -> Dict[str, Optional[float]]:
        """The figures above, as a row and a manifest carry them."""
        return {'generate_s': self.generate_s, 'compile_s': self.compile_s,
                'object_bytes': self.object_bytes,
                'code_bytes': self.code_bytes,
                'icache_bytes': self.icache_bytes}

    @property
    def ok(self) -> bool:
        return self.obj is not None and not self.error


@dataclass
class UnitBuild:
    unit: BuildUnit
    exe: Optional[Path]
    workloads: List[WorkloadBuild]
    error: str = ''

    @property
    def usable(self) -> List[WorkloadBuild]:
        return [w for w in self.workloads if w.ok]


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------

def regions_of(description: Optional[Dict]
               ) -> Optional[Dict[str, driver_bench.Region]]:
    """The outputs of an exported kernel and the box each is written over
    (`driver_bench.Region`), which the checksum reads: every tensor an
    operation writes that is no temporary, over the hull of the boxes
    written, in the storage the export lays it out in.  An output stored
    other than as a box, or written through a window, is left out -- a
    checksum that reads less is still one that two builds have to agree on.
    `None` without a description: the checksum then reads every buffer a
    kernel writes, whole."""
    if description is None:
        return None
    tensors = {t['name']: t for t in description['tensors']}
    boxes: Dict[str, List] = {}
    windowed = set()
    for op in operations_of(description):
        result = op['result']
        tensor = tensors[result['name']]
        if (tensor.get('flags', {}).get('temporary')
                or tensor['storage'].get('type') != 'bbox'
                or not result.get('bbox')):
            continue
        if (result.get('sliced') or result.get('offset_from')
                or any(result.get('offset') or ())):
            windowed.add(result['name'])
        boxes.setdefault(result['name'], []).append(result['bbox'])
    out: Dict[str, driver_bench.Region] = {}
    for name, found in boxes.items():
        if name in windowed:
            continue
        storage = tensors[name]['storage']
        starts = tuple(storage.get('start') or [0] * len(storage['shape']))
        sizes = tuple(storage.get('sizes') or storage['shape'])
        rank = len(found[0][0])
        lo = tuple(min(b[0][d] for b in found) for d in range(rank))
        hi = tuple(max(b[1][d] for b in found) for d in range(rank))
        if rank != len(starts) or any(
                lo[d] < starts[d] or hi[d] > starts[d] + sizes[d]
                for d in range(rank)):
            continue
        out[name] = driver_bench.Region(name, starts, sizes, lo, hi)
    return out


def pieces(workload: Workload, config: Config
           ) -> List[Tuple[suite.Launch, Dict]]:
    """The launches `config` cuts `workload` into, each with the description
    it is built from (`suite.split_description`)."""
    if config.partition not in suite.PARTITIONS:
        raise ValueError(f'no partition {config.partition!r}; there are '
                         f'{sorted(suite.PARTITIONS)}')
    if workload.description is None:
        raise ValueError(f'only an exported kernel can be cut into launches '
                         f'({config.partition!r}); {workload.name} has no '
                         f'description')
    launches = suite.PARTITIONS[config.partition](workload.description)
    return list(zip(launches, suite.split_description(workload.description,
                                                      launches)))


def _read(description: Dict) -> List:
    return DescriptionReader(arch=None).read(description)[0]


def workload_cost(workload: Workload, config: Config, batch: int,
                  datatype) -> Cost:
    """What the operation costs as `config` launches it: the kernel's own
    arithmetic, and the traffic of every launch added up where it is cut
    into several (`analysis.cost.sequence_cost`) -- a temporary passed
    between two launches written by one and read by the other, the
    operators fetched once per launch."""
    if config.partition == 'whole' or workload.description is None:
        return list_cost(workload.descrs(), batch=batch, datatype=datatype)
    return sequence_cost([list_cost(_read(piece), batch=batch,
                                    datatype=datatype)
                          for _, piece in pieces(workload, config)])


def _tensorforge(descrs: List, workload: Workload, unit: BuildUnit,
                 ctx: Context) -> Generator:
    """One kernel built by TensorForge, at the lanes the configuration asks
    for, generated."""
    # `Options.lanes_per_mult` first: the generator takes an explicit
    # `lanes` over the option (`Generator` builds with `self._lanes or
    # lanes.requested(...)`), so passing only the deduction here would
    # build every lane-count configuration at the deduced count.
    #
    # And only what the configuration asked for is passed: a geometry
    # given here is one the tuner holds fixed, so handing it the deduction
    # -- which is the generator's own answer, not the caller's -- takes
    # the lane count out of the space for every build this harness does.
    #
    # A stated ceiling counts as asked; the default one does not.  Every
    # `Config` carries `lane_ceiling`, and it is `DEFAULT_LANE_CEILING`
    # unless the configuration says otherwise -- so testing it for
    # truthiness would pin every build, which is the whole of what this
    # is here to stop.
    #
    # So is a count the target gives by default (`Preferences.
    # lanes_per_mult`, sixteen under DPC++): the generator applies it
    # unasked, through the same `lanes.requested`, and handed over from
    # here it would be pinned -- `autotune=lanes` on the Max 1550 could
    # then turn merging and nothing else.
    ceiling = unit.config.lane_ceiling
    stated = unit.config.wave_wide or ceiling != lanes.DEFAULT_LANE_CEILING
    pinned = stated or 'lanes_per_mult' in ctx.get_user_options().delta()
    asked = ((lanes.requested(descrs, ctx) if pinned else None)
             or (lanes.deduce(descrs, ctx, ceiling=ceiling)
                 if stated else None))
    gen = Generator(descrs, ctx, attrs=workload.attrs, lanes=asked)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen


def generate(workload: Workload, unit: BuildUnit) -> Tuple[Optional[str],
                                                           WorkloadBuild]:
    """`(translation unit source, record)` for one workload in one unit.

    Generation is not thread-safe -- the lane deduction reaches into module
    state -- so callers run this serially and parallelize the compilation,
    which is the slow part anyway.
    """
    record = WorkloadBuild(name=workload.name, origin=workload.origin)
    config = unit.config
    options = Options(**{
        **of_a_kernel((workload.description or {}).get('options', {})).asked(),
        **(config.options or Options()).asked()})
    regions = regions_of(workload.description)
    started = time.perf_counter()
    try:
        ctx = Context(arch=unit.target.arch, backend=unit.target.backend,
                      fp_type=unit.datatype, options=options)
        if config.generator == 'tensorforge' and config.partition == 'whole':
            gens = [_tensorforge(workload.descrs(), workload, unit, ctx)]
            # The generator's: the PVC table may build it with options of its
            # own (`pvc_table`), whose headers this context does not name.
            headers = list(gens[0].get_target_headers()) + list(
                gens[0].get_helper_headers())
            includes = '\n'.join(f'#include "{h}"' for h in headers)
            src = driver_bench.emit_workload_tu(
                gens[0], unit.target.backend, workload.name, includes,
                regions)
            record.symbol = f'kernel_{gens[0].get_base_name()}'
        elif config.generator == 'tensorforge':
            gens = [_tensorforge(_read(piece), workload, unit, ctx)
                    for _, piece in pieces(workload, config)]
            headers = list(ctx.target.headers())
            for gen in gens:
                headers += [h for h in (list(gen.get_target_headers())
                                        + list(gen.get_helper_headers()))
                            if h not in headers]
            includes = '\n'.join(f'#include "{h}"' for h in headers)
            src, record.symbol = driver_bench.emit_sequence_tu(
                gens, unit.target.backend, workload.name, includes, regions)
        elif config.generator in suite.GENERATORS:
            import forge
            built = forge.build(pieces(workload, config), workload, unit,
                                regions)
            record.generate_s = time.perf_counter() - started
            record.symbol = built.symbol
            record.launches = len(built.kernels)
            record.kernels = list(built.kernels)
            record.cost = workload_cost(workload, config, 1, unit.datatype)
            return built.source, record
        else:
            raise ValueError(f'no generator {config.generator!r}; there are '
                             f'{list(suite.GENERATORS)}')
    except Exception as exc:                      # noqa: BLE001
        record.error = f'{type(exc).__name__}: {exc}'
        return None, record

    record.generate_s = time.perf_counter() - started
    record.launches = len(gens)
    record.kernels = [f'kernel_{gen.get_base_name()}' for gen in gens]
    record.functions = [name for gen in gens
                        for name in gen.entry_functions()]
    # What it was built at, which with nothing asked for is what the generator
    # deduced or the tuner picked -- the widest launch's, for several.
    record.lanes = max(gen.lanes.num_threads for gen in gens)
    hw = ctx.target.hw
    # The instruction cache holds one kernel at a time; a sequence's code is
    # its largest kernel's as far as the cache is concerned.
    record.code_bytes = max(code_bytes(gen.metrics.code_units, hw)
                            for gen in gens)
    record.icache_bytes = getattr(hw, 'icache_size', None)
    record.cost = workload_cost(workload, config, 1, unit.datatype)
    counted = [executed_flops(gen) for gen in gens]
    record.executed_flops = (sum(counted) if all(c is not None
                                                for c in counted) else None)
    return src, record


# ----------------------------------------------------------------------
# Compilation
# ----------------------------------------------------------------------

def _digest(unit: BuildUnit, sources: Dict[str, str], driver: str) -> str:
    h = hashlib.sha256()
    h.update(unit.label.encode())
    # The flags too: the same source compiled differently is another binary,
    # and a cache keyed on the text alone hands back the first one.
    compiler = COMPILERS.get(unit.target.backend)
    if compiler is not None:
        h.update(' '.join(compiler.compile_flags(unit.target.arch)).encode())
    for name in sorted(sources):
        h.update(name.encode())
        h.update(sources[name].encode())
    h.update(driver.encode())
    # The runtime the sources include, which they name and do not hold: keyed
    # on the text alone, a corrected `hip.h` builds nothing new.
    h.update(toolchain.runtime_digest(str(INCLUDE)).encode())
    return h.hexdigest()[:16]


def _restore_compile_cost(record: WorkloadBuild, path: Path) -> None:
    """What compiling a cached object cost when it was compiled."""
    try:
        stored = json.loads(path.read_text())
    except (OSError, ValueError):
        stored = {}
    record.compile_s = stored.get('compile_s')
    record.object_bytes = (stored.get('object_bytes')
                           or (record.obj.stat().st_size
                               if record.obj and record.obj.exists()
                               else None))


def _compile_one(cc: str, compiler: Compiler, arch: str, src: Path,
                 obj: Path) -> Tuple[bool, str]:
    proc = whole_files.make(
        [cc, *compiler.compile_flags(arch), '-c', '-I', str(INCLUDE),
         '-I', str(src.parent), str(src)], obj)
    if proc.returncode != 0:
        (src.with_suffix('.log')).write_text(
            ' '.join(proc.args) + '\n\n' + proc.stdout + '\n' + proc.stderr)
        head = [ln for ln in proc.stderr.splitlines() if 'error' in ln.lower()]
        return False, '\n'.join(head[:3]) or 'compile failed'
    return True, proc.stderr


def build(unit: BuildUnit, cache: Path = CACHE,
          jobs: Optional[int] = None) -> UnitBuild:
    """Generate, compile, link.  Returns what exists, and what did not.

    A unit whose workloads all refuse is not an error either -- it comes back
    with `exe=None` and every refusal recorded, because "this configuration
    does not build on this target" is a finding and a traceback is not.
    """
    compiler = COMPILERS.get(unit.target.backend)
    if compiler is None:
        return UnitBuild(unit, None, [], f'no recipe for backend '
                                        f'{unit.target.backend!r}')

    # Generation first, and the compiler looked up only after. Which workloads
    # generate is a fact about the generator, and a caller that has no
    # toolchain -- a dry run printing profiler command lines, a check that a
    # configuration still produces code -- has a use for it. Returning early on
    # a missing compiler would make that answer unavailable for the same reason
    # the answer is wanted.
    sources: Dict[str, str] = {}
    records: List[WorkloadBuild] = []
    first: Dict[str, str] = {}
    for workload in unit.workloads:
        src, record = generate(workload, unit)
        records.append(record)
        if src is None:
            continue
        # Two workloads can generate the same kernel -- a pointwise operation
        # does not change with the order, say -- and then carry the same
        # symbol, which hashes the source.  One binary cannot define it twice:
        # the second translation unit would take the whole unit down at the
        # link.  The first one's number is the second one's.
        if record.symbol in first:
            record.error = f'same kernel as {first[record.symbol]}'
            continue
        first[record.symbol] = workload.name
        sources[workload.name] = src

    cc = compiler_binary(compiler)
    if cc is None:
        return UnitBuild(unit, None, records,
                         f'{compiler.entry.binary} not found; set '
                         f'${compiler.entry.env[0]}')

    if not sources:
        return UnitBuild(unit, None, records, 'nothing generated')

    driver = driver_bench.emit_driver(sorted(sources), unit.target.backend)
    out = cache / unit.label / _digest(unit, sources, driver)
    exe = out / 'bench'
    if exe.exists():
        # The cache is keyed on the source text, so a hit is the same binary.
        # The static figures are re-read from the stored logs rather than
        # recompiled: they are what the compiler said about this exact source.
        # A workload that did not compile then has no remarks, and it has to
        # come back refused with a reason, as it did the first time: without
        # one it is neither measured nor reported as a failure.
        for record in records:
            tag = driver_bench.slug(record.name)
            log = out / f'{tag}.remarks'
            if log.exists():
                record.static = compiler.parse(log.read_text(),
                                               record.functions)
                record.obj = out / f'{tag}.o'
                _restore_compile_cost(record, out / f'{tag}.cost.json')
            elif not record.error:
                record.error = f'did not compile; see {out / (tag + ".log")}'
        return UnitBuild(unit, exe, records)

    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for name, src in sources.items():
        path = out / f'{driver_bench.slug(name)}{compiler.source_suffix()}'
        whole_files.put(path, src)
        paths[name] = path

    by_name = {r.name: r for r in records}

    def compile_workload(item):
        name, path = item
        obj = path.with_suffix('.o')
        started = time.perf_counter()
        ok, message = _compile_one(cc, compiler, unit.target.arch, path, obj)
        return name, obj, ok, message, time.perf_counter() - started

    with ThreadPoolExecutor(max_workers=jobs or (os.cpu_count() or 1)) as pool:
        for name, obj, ok, message, seconds in pool.map(
                compile_workload, sorted(paths.items())):
            record = by_name[name]
            if not ok:
                record.error = message
                continue
            record.obj = obj
            record.static = compiler.parse(message, record.functions)
            # Seconds of one translation unit while others compile beside
            # it: what the workload costs a build, not the build's wall time.
            record.compile_s = seconds
            record.object_bytes = obj.stat().st_size
            tag = driver_bench.slug(name)
            whole_files.put(out / f'{tag}.remarks', message)
            # Beside the remarks, so that a cache hit, which compiles
            # nothing, still says what the compilation cost.
            whole_files.put(out / f'{tag}.cost.json', json.dumps(
                {'compile_s': seconds, 'object_bytes': record.object_bytes}))

    objects = [str(r.obj) for r in records if r.ok]
    if not objects:
        return UnitBuild(unit, None, records, 'every workload refused to build')

    # The driver names the survivors only: a symbol declared in the table but
    # never defined is a link error, and losing the whole binary to one
    # workload is exactly what compiling them apart is there to avoid.
    driver_path = out / f'driver{compiler.source_suffix()}'
    whole_files.put(driver_path,
                    driver_bench.emit_driver([r.name for r in records if r.ok],
                                             unit.target.backend))

    # The driver and the auxiliary are compiled first and the link is given
    # objects only.  Mixing the two kinds on one command line is what a
    # language flag is applied across: `hipcc` puts `-x hip` in front of every
    # input it is handed, so the workload objects arrived at the frontend as
    # HIP source and clang reported `chain_five_multiplies.o:1:103: source
    # file is not valid UTF-8`.  Separating the steps needs no per-compiler
    # exception -- there is no language left to get wrong at a pure link.
    for src in (driver_path, INCLUDE / compiler.aux):
        obj = out / f'{src.stem}.o'
        ok, message = _compile_one(cc, compiler, unit.target.arch, src, obj)
        if not ok:
            (out / 'link.log').write_text(f'{src.name}: {message}')
            return UnitBuild(unit, None, records,
                             f'{src.name} failed to compile; '
                             f'see {out / "link.log"}')
        objects.append(str(obj))

    proc = whole_files.make(
        [cc, *compiler.link_flags(unit.target.arch), *objects], exe, keep=True)
    if proc.returncode != 0:
        (out / 'link.log').write_text(
            ' '.join(proc.args) + '\n\n' + proc.stdout + '\n' + proc.stderr)
        return UnitBuild(unit, None, records,
                         f'link failed; see {out / "link.log"}')
    return UnitBuild(unit, exe, records)

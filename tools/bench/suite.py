# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What to measure: a suite, and how one expands into things to build and run.

A suite is a Python module, the same shape a test case is, for the same reason:
the corpus it draws from is Python, the descriptor lists it may inline are
Python objects, and a YAML spec would have ended up carrying Python expressions
as strings.  A suite module defines `NAME` and `workloads()`, optionally
`TARGETS`, `BATCHES` and `CONFIGS`.

## Why a workload carries a factory and not a list

`MultilinearDescr.__init__` calls `set_data_flow_direction` on every operand,
so a descriptor list is not inert: building from one twice is fine, but handing
the same objects to two configurations and comparing them is not obviously
fine, and `lanes.search` already refuses lists for this reason.  A factory
makes the repetition explicit at the call site that does it.

## The build unit is a configuration

The emitted symbol is `kernel_kernel_<digest>`, a digest of the generated
source, and the source records the options it was built with.  So a symbol
names one kernel under one configuration: two configurations of a workload
never share one, and two workloads that generate the same kernel under one
configuration always do (`build.build` reports the second as the first).

The unit is one binary per `(target, datatype, options, lane ceiling,
partition, generator)`, holding every workload in the suite.  Within a
binary the configuration is fixed; across binaries the configuration is the
binary's identity and is recorded in the manifest.  The batch is a runtime
argument and needs no rebuild.
"""

from __future__ import annotations

import contextlib
import fnmatch
import importlib.util
import io
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from tensorforge.common.basic_types import Addressing, Datatype  # noqa: E402
from tensorforge.common.context import Options  # noqa: E402
from tensorforge.common.matrix.boundingbox import BoundingBox  # noqa: E402
from tensorforge.common.matrix.tensor import SubTensor, Tensor  # noqa: E402
from tensorforge.generators import lanes  # noqa: E402
from tensorforge.generators.descriptions import MultilinearDescr  # noqa: E402
from tensorforge.frontend.yateto import DescriptionReader  # noqa: E402

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import (Capture, Piece, capture_name,  # noqa: E402
                     read_capture)

#: Where the case corpus lives.  `TF_TESTS` overrides, so a suite can be run
#: against the corpus of another checkout.
CASES = Path(os.environ.get('TF_TESTS', ROOT / 'tests')) / 'cases'


# -- the pieces ------------------------------------------------------------- #

@dataclass(frozen=True)
class Workload:
    """One kernel to build, and the shapes it runs at.

    `attrs` is the kernel attribute dict a frontend would pass.  `None` and
    `{}` are different: `None` is what a frontend without attributes gets and
    produces a flag mask with a null check, `{}` produces no mask at all.  The
    distinction reaches the kernel name through the flag mode, so it is part of
    the workload's identity and not a detail.
    """
    name: str
    descrs: Callable[[], List]
    datatype: Datatype
    attrs: Optional[dict] = None
    #: Free-form, carried into the manifest: where this came from.
    origin: str = ''
    #: The SeisSol configuration a captured kernel was exported at, where
    #: the capture says.  Part of what the kernel *is*: the name alone is
    #: shared by every order, precision and equation (`capture.py`).
    capture: Optional[Capture] = None
    #: The exported description the descriptors are read from, where there
    #: is one.  What a configuration cuts into launches (`Config.partition`)
    #: and what another generator builds from: both read the export, not
    #: TensorForge's reading of it.  Not part of the identity -- the name and
    #: the capture are -- and a dictionary has no hash.
    description: Optional[Dict] = field(default=None, compare=False,
                                        repr=False)

    def __post_init__(self):
        if not callable(self.descrs):
            raise TypeError(
                f'workload {self.name!r}: descrs must be a factory returning a '
                f'fresh descriptor list, not a list -- see the module docstring')


@dataclass(frozen=True)
class Config:
    """One code-generation configuration, and the binary it identifies."""
    label: str
    options: Optional[Options] = None
    #: `lanes.DEFAULT_LANE_CEILING`, `None` for the wave width, or an integer.
    lane_ceiling: Optional[int] = lanes.DEFAULT_LANE_CEILING
    #: True where `lane_ceiling` is meant as "the wave width", which `None`
    #: also spells; the two are told apart so a manifest can say which.
    wave_wide: bool = False
    #: How a kernel is cut into launches (`PARTITIONS`): `whole`, one;
    #: `chains`, the launches gemmforge-chainforge makes of it; `ops`, one per
    #: operation; `kernels`, one per kernel a combined description was made
    #: of (`kernels_partition`).  Anything but `whole` needs an exported kernel
    #: (`Workload.description`) and is timed as the sequence of its launches,
    #: one after the other on one stream, the way SeisSol issues them.
    partition: str = 'whole'
    #: What builds the launches (`GENERATORS`): `tensorforge`, or
    #: `gemmforge-chainforge`, the generators SeisSol used before it, spelled
    #: as its `--device_codegen` spells them (`forge.py`).
    generator: str = 'tensorforge'


#: What builds a configuration's launches.
GENERATORS = ('tensorforge', 'gemmforge-chainforge')


@dataclass(frozen=True)
class TargetSpec:
    """A build target, before it is joined with a detected device."""
    backend: str            # cuda | hip | oneapi | acpp | esimd
    arch: str


@dataclass(frozen=True)
class Suite:
    name: str
    workloads: Tuple[Workload, ...]
    batches: Tuple[int, ...]
    configs: Tuple[Config, ...]
    targets: Optional[Tuple[TargetSpec, ...]]   # None: detect at run time
    datatypes: Tuple[Datatype, ...]
    description: str = ''
    #: Whether a run holds every exported workload's outputs against NumPy's
    #: before it times it (`run.check_units`).
    check: bool = True


@dataclass(frozen=True)
class BuildUnit:
    """Everything that goes into one binary, plus the batches it runs at."""
    suite: str
    target: TargetSpec
    datatype: Datatype
    config: Config
    workloads: Tuple[Workload, ...]
    batches: Tuple[int, ...]

    @property
    def label(self) -> str:
        return (f'{self.suite}-{self.target.backend}-{self.target.arch}-'
                f'{self.datatype.name.lower()}-{self.config.label}')


# -- named configurations --------------------------------------------------- #

#: The configurations worth sweeping, named once so a report and a command line
#: agree on the spelling.  Each is a single axis away from `baseline`, because a
#: comparison between two configurations differing in three things measures
#: nothing.
CONFIGS: Dict[str, Config] = {
    'baseline': Config('baseline'),
    'wave': Config('wave', lane_ceiling=None, wave_wide=True),
    'wrap1': Config('wrap1', Options(enable_wrap_loads=True, move_distance=1)),
    'wrap2': Config('wrap2', Options(enable_wrap_loads=True, move_distance=2)),
    # One axis away from `wrap1` rather than from `baseline`: the second
    # stage is something a moved transfer gets, so the question it answers
    # is what the stage buys over the move alone.
    'multibuffer': Config('multibuffer',
                          Options(enable_wrap_loads=True, move_distance=1,
                                  enable_multibuffer=True)),
    # The two sides of the prologue question.  Named rather than left to the
    # vendor default so a run states which one it measured: `preload` stages
    # every batch-constant operand into shared memory once per block,
    # `no-preload` reads it from global inside the batch loop.
    'preload': Config('preload', Options(preload_globals=True)),
    'no-preload': Config('no-preload', Options(preload_globals=False)),
    # Whether the backend may re-encode a batch-constant operand for the
    # instruction that reads it.  Paired with `no-preload` because the two
    # answer the same question in opposite directions -- preloading stages the
    # operand into shared memory once per block, preparing removes the reason
    # to stage it at all -- and a run that does not say which it measured has
    # measured neither.
    'prepare': Config('prepare', Options(preload_globals=False,
                                         prepare_operands=True)),
    # `enable_move_loads` is on by default and has no other way to be turned
    # off, so this config is how its contribution gets a number rather than a
    # belief.
    'no-move-loads': Config('no-move-loads', Options(enable_move_loads=False)),
    # The prefetch hint, at both levels it can ask for.  Two entries because
    # the level is the open question: L1 is closer and smaller, so a hint
    # issued a whole loop body ahead may be evicted before its use, and which
    # way that falls is the measurement the option's doc defers.
    'prefetch': Config('prefetch', Options(enable_prefetch=True)),
    'prefetch-l1': Config('prefetch-l1', Options(enable_prefetch=True,
                                                 prefetch_level='l1')),
    # Blackwell's hardware work queue against the grid-stride loop.  Depth 1
    # hides the queue's own latency behind the body; depth 2 is the first at
    # which the *next* element's index is known at the top of the iteration,
    # and both are listed because the interesting comparison is between them
    # rather than against the baseline alone.
    'launchctrl': Config('launchctrl', Options(launch_control=True)),
    'launchctrl2': Config('launchctrl2', Options(launch_control=True,
                                                 launch_control_depth=2)),
    # The tensor memory accelerator against `cp.async`, which is the
    # measurement `Options.bulk_copies` defers ("off until measured").  One
    # thread issues the window as one `cp.async.bulk` completing on an
    # mbarrier, where `cp.async` has every thread move sixteen bytes and count
    # groups.  Only a minority of windows qualify -- on an elastic order-4
    # capture, 15 kernels of 119 and two copies each -- so read the row count
    # before the ratio: a kernel with no bulk copy in it is the same binary
    # twice and belongs in the comparison as a control, not as a result.
    'bulk': Config('bulk', Options(bulk_copies=True)),
    # Storing a batch-constant operand without the box cells its numbers
    # never fill.  Three entries because the three forms differ in what a
    # read costs and not only in how much they save: `rows` is a shorter
    # stride and a lane predicate, `runs` the same with a start per column,
    # and `bits` a masked population count on every read.  The corpus
    # figures are 20627 cells against 13963, 12341 and 11545, so the
    # question the measurement settles is whether the last two points of
    # that are worth the arithmetic.
    'pack-rows': Config('pack-rows', Options(pack_operands='rows')),
    'pack-runs': Config('pack-runs', Options(pack_operands='runs')),
    'pack-bits': Config('pack-bits', Options(pack_operands='bits')),
    # The same against preloading, which is what the saving is *for*: an
    # operand that does not fit in shared memory is read from global on
    # every element.  `fit` picks the loosest form that leaves room, so this
    # row says what the preference is worth where `preload` alone has to
    # give up.
    'pack-fit': Config('pack-fit', Options(pack_operands='fit',
                                           preload_globals=True)),
    # `prepare_operands` on its own, against the target's own defaults for
    # everything else.  The existing `prepare` row pairs it with
    # `no-preload`, which answers a different question: that one asks
    # whether preparing replaces staging, this one whether preparing is
    # worth having at all -- which is what a default would be deciding.
    'prepare-only': Config('prepare-only', Options(prepare_operands=True)),
    # Where a packing's column table lives when a rolled reduction needs one
    # (`Options.pack_tables`).  The two homes are not obviously ranked: the
    # argument space is a constant bank read with `LDC`, free and broadcast,
    # but it is 4 kB on sm_86 and 2 kB on PVC; a namespace-scope array is
    # read with `LDG` through L1, bounded by nothing and uniform, and the
    # read is hoisted out of everything but the reduction loop.  `auto`
    # takes the first and falls back to the second, which is only the right
    # order if the first is actually cheaper.
    'pack-param': Config('pack-param', Options(pack_operands='runs',
                                               pack_tables='param')),
    'pack-module': Config('pack-module', Options(pack_operands='runs',
                                                 pack_tables='module')),
    # The matrix units, where a backend reads the option: NVIDIA's
    # `mma.sync`, DMMA in double, and Intel's DPAS, which takes FP32 at
    # sixteen lanes only.  Off by default (`primitives.nvidia.ENABLED`), so
    # this row is what the paths are worth against the vector FMAs.  Over
    # the time-step kernels of the exports in `data/`, it changes NVIDIA's
    # builds of one simulation from order 4 on, the viscoelastic ones from
    # order 3 -- two to four kernels of five or six, in both precisions --
    # and Intel's ESIMD builds in single precision at order 3; nothing with
    # eight simulations, no SPMD build for PVC, and nothing on AMD, whose
    # ranking chooses its matrix path whatever the option says.  Where it
    # changes nothing, the row times `baseline`'s code again.
    'tensor-cores': Config('tensor-cores', Options(tensor_cores=True)),
    # The lane count and merging `autotune=lanes` chooses per kernel
    # (`tuning.lanes_rule`): the fewest instructions an element executes,
    # with the compiler's spilling and the code past the instruction cache
    # priced in -- on AMD the pipe bound instead.  It needs the target's
    # compiler at generation and was measured on NVIDIA, MI300A, MI210 and,
    # under DPC++, the Max 1550; elsewhere the rule declines with a warning
    # and the row times `baseline`'s code again.  Its build compiles several
    # candidates a kernel, so the row's build time is the rule's as well.
    'lanes': Config('lanes', Options(autotune='lanes')),
    # What a thread block computes under CUDA: one element, or several side
    # by side, each on a slot of a few lanes.  `baseline` takes one or the
    # other per kernel and size of launch, by the tables measured on sm_90 and
    # sm_100 (`Options.multi_element` `auto`), and one element everywhere
    # else; these two build the form they are named for wherever it exists.
    # Where it does not, the row times `baseline`'s code again.
    'one-element': Config('one-element', Options(multi_element='off')),
    'multi-element': Config('multi-element', Options(
        multi_element='force', multi_element_fma='slots')),
    # The launches the generators before TensorForge made of a kernel, built
    # by TensorForge and by them, as a ladder of single steps.  `chains` cuts
    # the kernel where gemmforge-chainforge does and changes nothing else, so
    # against `baseline` it is what fusing the whole kernel is worth;
    # `gemmforge-chainforge` builds the same launches with those generators,
    # so against `chains` it is what the code is worth.  `ops` and
    # `gemmforge` are the same pair at one launch per operation: what yateto
    # makes of the kernel where chainforge cannot be imported.  Only an
    # exported kernel can be cut (`split_description`).
    'chains': Config('chains', partition='chains'),
    'gemmforge-chainforge': Config('gemmforge-chainforge', partition='chains',
                                   generator='gemmforge-chainforge'),
    'ops': Config('ops', partition='ops'),
    'gemmforge': Config('gemmforge', partition='ops',
                        generator='gemmforge-chainforge'),
    # A second `baseline` under another name, and the only row here that is
    # not a question about the generator.  It builds the same kernel on
    # every target, so the gap between the two is the machine moving under
    # the measurement and nothing else -- which is worth a row, because a
    # run that cannot say that has been read wrongly here before: on an
    # integrated part sharing its package with a busy CPU, two identical
    # kernels came out 48 % apart.
    'control': Config('control', Options()),
}


def select_configs(spec: Suite, labels: Optional[str]) -> Suite:
    """`spec` measured in the configurations a command line names
    (`--configs a,b`): the suite's own by their labels, and any other
    `CONFIGS` holds -- so that a campaign can time one the suite does not
    list, the matrix units where a machine has them, without a suite of its
    own.  A leading `+` adds the named ones to the suite's (`+tensor-cores`).
    A label that names neither is an error, not a run of nothing."""
    if not labels:
        return spec
    own = {c.label: c for c in spec.configs}
    chosen: Dict[str, Config] = {}
    if labels.startswith('+'):
        chosen.update(own)
        labels = labels[1:]
    for label in (t.strip() for t in labels.split(',')):
        if not label:
            continue
        config = own.get(label) or CONFIGS.get(label)
        if config is None:
            raise ValueError(
                f'unknown configuration {label!r}: the suite has '
                f'{sorted(own)}, and further ones are {sorted(CONFIGS)}')
        chosen.setdefault(label, config)
    return replace(spec, configs=tuple(chosen.values()))


# -- workload sources ------------------------------------------------------- #

def from_cases(pattern: str = '*', root: Optional[Path] = None
               ) -> List[Workload]:
    """Workloads from the correctness corpus, matched on `NAME`.

    The corpus is the right source of *shapes* and the wrong source of *load*:
    every case runs at a `BATCH` between two and 96, and the launcher sizes its
    grid as `min(occupancy_gridsize, numElements0)`, so at those batches a run
    measures launch overhead and nothing else.  The case's own `BATCH` is
    therefore dropped here rather than carried; the suite says what to run at.

    A case whose descriptors refuse to construct is skipped, not raised: a
    benchmark that stops on one measures nothing rather than most things.
    """
    root = root or CASES
    out: List[Workload] = []
    for path in sorted(root.rglob('*.py')):
        if path.name.startswith('_'):
            continue
        spec = importlib.util.spec_from_file_location(f'suite_{path.stem}', path)
        mod = importlib.util.module_from_spec(spec)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(mod)
        except Exception:
            continue
        if not hasattr(mod, 'NAME') or not hasattr(mod, 'descr_list'):
            continue
        if not fnmatch.fnmatch(mod.NAME, pattern):
            continue
        try:
            mod.descr_list()
        except Exception:
            continue
        out.append(Workload(
            name=mod.NAME, descrs=mod.descr_list, datatype=mod.DTYPE,
            attrs=getattr(mod, 'ATTRS', None),
            origin=f'cases/{path.relative_to(root)}'))
    return out

#: What a capture's `config.precision` means.  SeisSol spells it the way its
#: own command line does.
PRECISION = {'s': Datatype.F32, 'd': Datatype.F64}


def dump_datatype(blob: dict) -> Optional[Datatype]:
    """The precision a capture was generated at, where it says.

    A capture from `tools/seissol_export.py` carries the whole configuration it
    came from, precision included, and the kernels in it are that precision's:
    an order-6 double run is a different machine problem from the same run in
    single, not the same one measured twice.
    """
    return PRECISION.get((blob.get('config') or {}).get('precision'))


#: What SeisSol asks for with a mask of the elements: the one kernel it runs
#: on some elements of a batch only.
MASKED = ('gpu_plConvertToModal',)


def kernel_attrs(blob: dict, symbol: str) -> dict:
    """The attributes yateto hands over with an exported kernel.

    They decide its interface, and with it the kernel: whether it takes a mask
    of the elements, takes none, or -- for a frontend that has no attributes,
    `None` -- takes one that may be null, which is a test around the body of
    every element and room for the pointer in every thread's registers.
    SeisSol runs no kernel of that third kind, so none is built from an export.

    An export states the attributes of its kernels (`attrs`, those that have
    any).  One recorded before it did is read as SeisSol's codegen has asked
    all along: a mask for the kernels of `MASKED`, none for any other.
    """
    stated = blob.get('attrs')
    if stated is not None:
        return dict(stated.get(symbol) or {})
    return {'flags': True} if symbol in MASKED else {}


def _names_in(node) -> List[str]:
    """Every tensor an exported operation refers to: the `name` of each
    operand reference, wherever in the operation it sits -- the result, the
    arguments, the scale of a linear update."""
    found: List[str] = []
    if isinstance(node, dict):
        if isinstance(node.get('name'), str):
            found.append(node['name'])
        for key, value in node.items():
            if key != 'name':
                found.extend(_names_in(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_names_in(value))
    return found


# -- launches --------------------------------------------------------------- #

@dataclass(frozen=True)
class Launch:
    """The operations of an exported kernel one launch computes, by their
    place in it, and what a generator before TensorForge makes of them
    (`kind`): `chain`, GEMMs chainforge runs as one kernel; `gemm` and
    `csa`, gemmforge's GEMM and copy-scale-add; `other`, an operation
    neither of them takes; `kernel`, a whole kernel."""
    kind: str
    operations: Tuple[int, ...]


def _window(ref: Dict) -> bool:
    """Whether an operand reference is a window into a larger tensor."""
    return bool(ref.get('sliced') or ref.get('offset_from')
                or any(ref.get('offset') or ()))


def is_gemm(op: Dict) -> bool:
    """A product gemmforge and chainforge take: two matrices, one index
    contracted, nothing transposed, no window, no condition --
    `C[mn] = A[mk] B[kn]`.  The products of SeisSol's elastic kernels are
    all of this shape; a transposed one, which yateto can hand them as
    well, is left to `other` rather than guessed at."""
    return (op.get('type') == 'multilinear' and len(op['args']) == 2
            and len(op['result']['indices']) == 2
            and all(len(a['indices']) == 2 for a in op['args'])
            and op.get('permute') == [[0, 1], [0, 1]]
            and op.get('target') == [[0, -1], [-1, 1]]
            and not op.get('condition')
            and not any(_window(r) for r in [op['result'], *op['args']]))


def is_csa(op: Dict) -> bool:
    """A copy-scale-add gemmforge takes: one matrix, read the way the
    result is laid out, scaled and stored or added."""
    return (op.get('type') == 'multilinear' and len(op['args']) == 1
            and len(op['result']['indices']) == 2
            and op['args'][0]['indices'] == op['result']['indices']
            and not op.get('condition')
            and not any(_window(r) for r in [op['result'], *op['args']]))


def _kind(op: Dict) -> str:
    return 'gemm' if is_gemm(op) else 'csa' if is_csa(op) else 'other'


def whole_partition(description: Dict) -> List[Launch]:
    """The kernel as one launch."""
    return [Launch('kernel', tuple(range(len(description['operations']))))]


def ops_partition(description: Dict) -> List[Launch]:
    """One launch per operation: what yateto launches through gemmforge
    where chainforge cannot be imported."""
    return [Launch(_kind(op), (i,))
            for i, op in enumerate(description['operations'])]


def chain_partition(description: Dict) -> List[Launch]:
    """The launches gemmforge-chainforge makes of a kernel: runs of GEMMs as
    chainforge chains, everything else one launch each.

    yateto's `FindFusedGemms` (`controlflow/fused_gemm_automata`), on the
    export.  A chain is what chainforge runs as one kernel, which keeps the
    chain's temporaries in its own memory and takes the factors of its last
    GEMM alone at run time.  So a GEMM starts a chain unless it reads a
    temporary or accumulates into one; it joins the chain unless the GEMM
    before it is scaled by a factor known only at run time, it accumulates
    into a temporary, or it reads a temporary the chain did not write.  A
    chain whose temporaries are read after it loses GEMMs from its end until
    none are, and those run on their own; a GEMM that cannot be in a chain
    is gemmforge's.  Checked against what yateto hands the two generators
    for SeisSol's elastic kernels at orders 3, 4 and 6, in both precisions,
    for sm_86 and gfx90a: the same launches with the same matrices.
    """
    tensors = {t['name']: t for t in description['tensors']}
    ops = description['operations']

    def temporary(name: str) -> bool:
        return bool(tensors[name].get('flags', {}).get('temporary'))

    def by_argument(op: Dict) -> bool:
        alpha = (op.get('linear') or {}).get('alpha')
        return alpha is not None and tensors[alpha['name']]['values'] is None

    def temporaries_read(op: Dict) -> set:
        return {a['name'] for a in op['args'] if temporary(a['name'])}

    def accumulates_into_temporary(op: Dict) -> bool:
        return (bool((op.get('linear') or {}).get('add'))
                and temporary(op['result']['name']))

    # Per operation, every tensor the ones after it touch.
    touched_after: List[set] = [set() for _ in ops]
    seen: set = set()
    for i in reversed(range(len(ops))):
        touched_after[i] = set(seen)
        seen |= set(_names_in(ops[i]))

    launches: List[Launch] = []
    chain: List[int] = []

    def close() -> None:
        alone: List[int] = []
        while chain:
            written = {ops[i]['result']['name'] for i in chain
                       if temporary(ops[i]['result']['name'])}
            if not written & touched_after[chain[-1]]:
                break
            alone.insert(0, chain.pop())
        if chain:
            launches.append(Launch('chain', tuple(chain)))
        launches.extend(Launch('gemm', (i,)) for i in alone)
        chain.clear()

    for i, op in enumerate(ops):
        if not is_gemm(op):
            close()
            launches.append(Launch(_kind(op), (i,)))
            continue
        if chain:
            written = {ops[j]['result']['name'] for j in chain}
            if (by_argument(ops[chain[-1]]) or accumulates_into_temporary(op)
                    or not temporaries_read(op) <= written):
                close()
        if not chain and (temporaries_read(op)
                          or accumulates_into_temporary(op)):
            launches.append(Launch('gemm', (i,)))
            continue
        chain.append(i)
    close()
    return launches


def kernels_partition(description: Dict) -> List[Launch]:
    """The launches of the kernels a description was combined from: one
    per kernel, as SeisSol launches them, where `description['parts']`
    names the kernels in order with their counts of operations
    (`suites/seissolfused.py`).  The kernel as one launch where it names
    none."""
    parts = description.get('parts')
    if not parts:
        return whole_partition(description)
    launches, start = [], 0
    for _, count in parts:
        launches.append(Launch('kernel', tuple(range(start, start + count))))
        start += count
    if start != len(description['operations']):
        raise ValueError(f'the parts take {start} operations of '
                         f'{len(description["operations"])}')
    return launches


#: How a configuration cuts a kernel into launches (`Config.partition`).
PARTITIONS: Dict[str, Callable[[Dict], List[Launch]]] = {
    'whole': whole_partition,
    'chains': chain_partition,
    'ops': ops_partition,
    'kernels': kernels_partition,
}


def split_description(description: Dict,
                      launches: Optional[Sequence[Launch]] = None
                      ) -> List[Dict]:
    """An exported kernel as one description per launch, in order -- by
    default one launch per operation, the chain a generator launches that
    does not fuse.

    A temporary that more than one launch touches becomes a global array,
    written by one launch and read by a later one, in the layout SeisSol's
    scratch allocator gives it -- strided per element (`n*N+o&`) -- with
    only the flag that let it live in registers or shared memory taken
    away; one that a single launch touches stays where that launch keeps
    it.  Nothing else changes: the operations, their operands and the
    constants are the kernel's own, so the pieces together compute what it
    computes, through memory.
    """
    tensors = description['tensors']
    operations = description['operations']
    if launches is None:
        launches = ops_partition(description)
    order = [i for launch in launches for i in launch.operations]
    if order != list(range(len(operations))):
        raise ValueError('the launches have to take every operation once and '
                         'in order')
    touched: Dict[str, set] = defaultdict(set)
    for n, launch in enumerate(launches):
        for i in launch.operations:
            for name in _names_in(operations[i]):
                touched[name].add(n)
    pieces = []
    for n, launch in enumerate(launches):
        ops = [operations[i] for i in launch.operations]
        used = set(_names_in(ops))
        kept = []
        for tensor in tensors:
            if tensor['name'] not in used:
                continue
            tensor = json.loads(json.dumps(tensor))
            if (tensor.get('flags', {}).get('temporary')
                    and touched[tensor['name']] != {n}):
                tensor['flags']['temporary'] = False
            kept.append(tensor)
        missing = used - {t['name'] for t in kept}
        if missing:
            raise ValueError(f'an operation refers to {sorted(missing)}, '
                             'which the description does not declare')
        pieces.append({**{k: v for k, v in description.items()
                          if k not in ('tensors', 'operations')},
                       'tensors': kept, 'operations': ops})
    return pieces


def from_dump(path: Path, pattern: str = '*',
              datatype: Optional[Datatype] = None,
              split: bool = False) -> List[Workload]:
    """Workloads from a `tools/host/dump_descriptors.py` capture.

    The real corpus: what yateto handed the backend on an actual SeisSol
    codegen run, so the shapes, the sparsity and the chain lengths are the
    production ones rather than a test's approximation of them.

    Tensors are shared across the descriptors of one kernel by name, which is
    what makes a chain a chain -- rebuilding each descriptor's operands
    independently would give the generator two tensors where the kernel has
    one, and no temporary would ever be recognized as such.

    The precision comes from the capture unless the caller names one.  It used
    to be `F32` whatever the capture said, so every `-d-` export in
    `tools/bench/data` was built and timed in single -- and a suite that then
    asked for `DATATYPES = (F64,)` got units with no workload in them at all,
    because `expand` admits a workload only where its own datatype matches.
    That is the shape the missing double kernels had.

    The attributes come from the capture too (`kernel_attrs`), so a kernel is
    built with the interface SeisSol builds it with: without a mask of the
    elements, but for the one that takes one.

    `split` takes each kernel apart into one workload per operation
    (`split_description`), named for the kernel and its place in the chain
    (`capture.Piece`); the export format only.

    A capture is read compressed or not, and under the name it was written
    by where only `<name>.xz` is there (`capture.stored`), as in
    `tools/bench/data`.
    """
    blob = read_capture(path)
    datatype = datatype or dump_datatype(blob) or Datatype.F32
    capture = Capture.from_config(blob.get('config'))

    out: List[Workload] = []

    if 'descriptions' in blob:
        # use yateto descriptors directly
        for symbol, description in sorted(blob['descriptions'].items()):
            if not fnmatch.fnmatch(symbol, pattern):
                continue
            attrs = kernel_attrs(blob, symbol)
            if split:
                pieces = split_description(description)
                for index, piece in enumerate(pieces):
                    def factory(piece=piece):
                        return DescriptionReader(arch=None).read(piece)[0]
                    out.append(Workload(
                        name=Piece(symbol, index, len(pieces)).name,
                        descrs=factory, datatype=datatype, attrs=dict(attrs),
                        origin=f'split:{capture_name(path)}', capture=capture,
                        description=piece))
                continue
            def factory(description=description):
                return DescriptionReader(arch=None).read(description)[0]
            out.append(Workload(name=symbol, descrs=factory, datatype=datatype,
                                attrs=attrs, origin=f'dump:{capture_name(path)}',
                                capture=capture, description=description))
        return out
    if split:
        raise ValueError(f'{path}: only an export (`descriptions`) can be '
                         'split by operation')

    # "old" method, interface yateto python
    kernels = blob['all'] if 'all' in blob else blob
    from tensorforge.common.basic_types import parse_addressing

    for symbol, rows in sorted(kernels.items()):
        if not fnmatch.fnmatch(symbol, pattern):
            continue
        if not any(r for r in rows):
            continue

        def factory(rows=rows):
            tensors: Dict[str, Tensor] = {}

            def tensor(x):
                if x['name'] not in tensors:
                    data = x['data']
                    tensors[x['name']] = Tensor(
                        x['shape'], parse_addressing(x['addressing']),
                        BoundingBox(list(x['tbbox'][0]), list(x['tbbox'][1])),
                        alias=x['name'], is_tmp=x['is_tmp'],
                        data=None if data is None else np.array(data),
                        datatype=datatype)
                return tensors[x['name']]

            def sub(x):
                return SubTensor(tensor(x),
                                 BoundingBox(list(x['bbox'][0]),
                                             list(x['bbox'][1])),
                                 list(x['offset']), sliced=x['sliced'])

            built = []
            for row in rows:
                if row is None:
                    continue
                built.append(MultilinearDescr(
                    dest=sub(row['dest']),
                    ops=[sub(o) for o in row['ops'] if o],
                    target=[list(t) for t, o in zip(row['target'], row['ops'])
                            if o],
                    permute=[list(p) for p, o in zip(row['permute'], row['ops'])
                             if o],
                    add=row['add']))
            return built

        out.append(Workload(name=symbol, descrs=factory, datatype=datatype,
                            origin=f'dump:{capture_name(path)}',
                            capture=capture))
    return out


# -- loading and expanding -------------------------------------------------- #

def load(path: Path) -> Suite:
    """Read a suite module.

    Required: `NAME`, `workloads()`.  Optional: `DESCRIPTION`, `BATCHES`,
    `CONFIGS` (labels into the table above, or `Config` objects), `TARGETS`,
    `DATATYPES`, `CHECK`.
    """
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f'tfsuite_{path.stem}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for required in ('NAME', 'workloads'):
        if not hasattr(mod, required):
            raise ValueError(f'{path}: a suite needs {required}')

    configs = []
    for entry in getattr(mod, 'CONFIGS', ['baseline']):
        if isinstance(entry, Config):
            configs.append(entry)
        elif entry in CONFIGS:
            configs.append(CONFIGS[entry])
        else:
            raise ValueError(
                f'{path}: unknown configuration {entry!r}; known are '
                f'{sorted(CONFIGS)}')

    workloads = tuple(mod.workloads())
    if not workloads:
        raise ValueError(f'{path}: workloads() returned nothing')
    seen = [w.name for w in workloads]
    if len(set(seen)) != len(seen):
        dupes = sorted({n for n in seen if seen.count(n) > 1})
        raise ValueError(
            f'{path}: workload names must be unique within a suite, they are '
            f'the report keys; repeated: {dupes}')

    targets = getattr(mod, 'TARGETS', None)
    return Suite(
        name=mod.NAME,
        workloads=workloads,
        batches=tuple(getattr(mod, 'BATCHES', (1024, 8192, 65536))),
        configs=tuple(configs),
        targets=None if targets is None else tuple(targets),
        datatypes=tuple(getattr(mod, 'DATATYPES',
                                sorted({w.datatype for w in workloads},
                                       key=lambda d: d.name))),
        description=getattr(mod, 'DESCRIPTION', ''),
        check=bool(getattr(mod, 'CHECK', True)))


def expand(suite: Suite, targets: Sequence[TargetSpec]) -> List[BuildUnit]:
    """One `BuildUnit` per binary that has to exist.

    A workload is included in a unit only when its own datatype matches the
    unit's: a suite mixing F32 and F64 workloads yields two units per
    configuration rather than one binary whose kernels disagree about the
    context's floating-point type.
    """
    units: List[BuildUnit] = []
    for target in targets:
        for datatype in suite.datatypes:
            members = tuple(w for w in suite.workloads
                            if w.datatype == datatype)
            if not members:
                continue
            for config in suite.configs:
                units.append(BuildUnit(
                    suite=suite.name, target=target, datatype=datatype,
                    config=config, workloads=members, batches=suite.batches))
    return units

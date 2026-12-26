# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SeisSol's kernels compute what their descriptions say.

The other tests of these kernels build them and read the code.  Here a build
runs, from random numbers, and every cell of every tensor it can reach is held
against NumPy's evaluation of the description (`harness.subject`).  There are
three tiers (`tests/README.md`):

* every run takes `EVERY_RUN`, on the host oracle: the kernels of the time
  stepping, from each equation system of both stores (`seissol_suite`);
* `--seissol` takes every kernel of orders 3 to 6, on the oracle.  That is
  hours: split it with xdist, and give it a file (`--seissol-results`) to go
  on from when it was stopped or when the code changed.  `--seissol-target`
  builds what runs on the oracle for another target;
* a machine with a GPU and its compiler also runs the kernels asked for on the
  device, where the compiler, the rounding and the hardware have their say.
"""

from __future__ import annotations

import functools
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Mapping, Optional, Tuple

import pytest

import conftest                                   # same directory as this file
import seissol_suite as suite
from harness import driver_emit, evaluate, ledger as ledgers, oracle
from harness.subject import NOT_READ, Subject, generated
from tensorforge.common.basic_types import Datatype
from tensorforge.generators import element_group

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src' / 'tensorforge'


@dataclass(frozen=True)
class Build:
    """One way to generate a kernel, and how the oracle runs it."""
    options: Mapping = field(default_factory=dict)
    #: The multiplications of the block that run, where the launch has as
    #: many: two have to keep out of each other's shared memory.  None for
    #: all of the launch's, where they share the work of a group.
    mults: Optional[int] = 2
    #: One element more than two multiplications take at once, so that the
    #: loop over the elements comes around, with what it has read ahead.  None
    #: for one more than a group of the build has.
    batch: Optional[int] = 3
    #: Several elements to a multiplication (`generators.element_group`).
    #: That form leaves the rows a matrix is padded with as they were, where
    #: an assignment would have zeros of them.
    grouped: bool = False


#: The first two over one element a multiplication, whatever a target's
#: default is.
BUILDS = {
    'default': Build({'multi_element': 'off'}),
    'written_out': Build({'multi_element': 'off', 'merge_variants': False}),
    'slots': Build({'multi_element': 'force', 'multi_element_fma': 'slots'},
                   mults=None, batch=None, grouped=True),
    # Of the devices at hand none has blocks of one warp by itself, whose
    # shuffles the warp's lanes have to run together.
    'lines': Build({'multi_element': 'force', 'multi_element_fma': 'slots',
                    'slot_lines': 'on'}, mults=None, batch=None,
                   grouped=True),
}

#: What the kernels on the oracle are built for, where the run names nothing
#: else (`--seissol-target`).
ARCH, BACKEND = 'sm_90', 'cuda'

#: `(system, configuration, kernel, build)`
Asked = Tuple[str, str, str, str]

#: What every run asks for, by system: configuration, kernel, builds.  Of the
#: kernels of a time step the smallest order whose code has the forms of the
#: orders above it (many loops merge from order 5 on, some already at order 3),
#: in single or in double precision, and small ones for the forms that are
#: left.  Chosen by measured time, which the largest have for the last few
#: forms; `tests/README.md` has what is left out.
_OF_THE_STEP: Mapping[str, Tuple[Tuple[str, str, str], ...]] = {
    'acoustic-linearck': (
        ('o3-s', 'gpu_volume', 'default slots'),
        ('o3-s', 'gpu_localFlux[0]', 'slots'),
        ('o4-d', 'gpu_localFluxNodal[0]', 'slots'),
        ('o4-s', 'gpu_derivative', 'slots lines'),
        ('o5-d', 'gpu_derivative', 'default'),
        ('o5-s', 'gpu_localFluxAll', 'slots'),
        ('o5-d', 'gpu_neighboringFlux[0]', 'default slots'),
        ('o5-d', 'gpu_stateToTransport', 'default'),
        ('o6-d', 'gpu_derivativeTaylorExpansion', 'default'),
    ),
    'elastic-linearck': (
        ('o3-d', 'gpu_derivative', 'lines'),
        ('o5-s', 'gpu_derivative', 'default'),
        ('o5-d', 'gpu_localFluxAll', 'default'),
        ('o5-s', 'gpu_localFluxAll', 'written_out slots'),
        ('o5-d', 'gpu_volume', 'slots'),
        ('o5-s', 'gpu_neighboringFlux[1]', 'default slots'),
    ),
    'anisotropic-linearck': (
        ('o4-s', 'gpu_derivative', 'default'),
        ('o5-d', 'gpu_derivative', 'slots'),
        ('o5-s', 'gpu_localFluxAll', 'default'),
    ),
    'viscoacoustic-linearck': (
        ('o3-d', 'gpu_localFlux[0]', 'default'),
        ('o5-s', 'gpu_derivative', 'default'),
        ('o5-d', 'gpu_localFluxAll', 'default'),
    ),
    'viscoacoustic-linearckanelastic': (
        ('o3-d', 'gpu_volumeExt', 'written_out'),
        ('o5-s', 'gpu_derivative', 'default'),
        ('o6-d', 'gpu_fluxLocalAll', 'default written_out'),
        ('o6-d', 'gpu_local', 'default'),
    ),
    'viscoelastic-linearck': (
        ('o3-d', 'gpu_localFluxAll', 'default'),
        ('o4-d', 'gpu_accumulateIntegrals', 'default'),
        ('o4-s', 'gpu_derivative', 'default'),
        ('o6-d', 'gpu_derivativeTaylorExpansion', 'default'),
        ('o6-d', 'gpu_stateToTransport', 'default'),
    ),
    'viscoelastic-linearckanelastic': (
        ('o3-d', 'gpu_fluxLocalAll', 'default'),
        ('o3-s', 'gpu_neighbor', 'default'),
        ('o3-s', 'gpu_volumeExt', 'default'),
        ('o4-s', 'gpu_derivative', 'default'),
        ('o6-d', 'gpu_local', 'default'),
    ),
    'poroelastic-stp': (
        ('o3-s', 'gpu_spaceTimePredictor', 'default'),
        ('o3-d', 'gpu_localFluxAll', 'default'),
        ('o3-d', 'gpu_neighboringFlux[1]', 'default'),
        ('o4-d', 'gpu_derivative', 'default'),
    ),
    'damage-nonlinearck': (
        ('o3-s', 'gpu_accumulateIntegrals', 'default'),
        ('o3-s', 'gpu_damageStep', 'default'),
        ('o3-s', 'gpu_stateToTransport', 'default'),
        ('o3-d', 'gpu_damageFluxSolver', 'default'),
        ('o3-d', 'gpu_damageLocalFlux[1]', 'default'),
        ('o3-d', 'gpu_damageNeighborFlux[23]', 'default'),
        ('o4-d', 'gpu_damageNeighborFlux[10]', 'default'),
        ('o4-d', 'gpu_derivative', 'default'),
        ('o5-d', 'gpu_damageNeighborFlux[12]', 'default'),
        ('o5-d', 'gpu_damageNeighborFlux[16]', 'default'),
        ('o5-s', 'gpu_damageCellIntegral', 'default'),
        ('o6-d', 'gpu_accumulateIntegrals', 'default'),
    ),
    'seissol63/cuda': (
        ('elastic-3-d-s1', 'gpu_derivative', 'slots'),
        ('elastic-3-d-s1', 'gpu_fsgKernel[3]', 'written_out'),
        ('elastic-3-d-s8', 'gpu_localFluxAll', 'default'),
        ('elastic-3-s-s8', 'gpu_derivative', 'default'),
        ('elastic-5-d-s1', 'gpu_derivative', 'default slots'),
        ('elastic-5-d-s1', 'gpu_fsgKernel[0]', 'default'),
        ('elastic-5-s-s1', 'gpu_fsgFlux[1]', 'default'),
        ('elastic-5-s-s1', 'gpu_localFluxAll', 'default written_out slots'),
        ('elastic-5-s-s1', 'gpu_neighboringFlux[1]', 'default'),
        ('elastic-6-d-s1', 'gpu_fsgFlux[0]', 'default'),
        ('viscoelastic-3-d-s1', 'gpu_fluxLocalAll', 'default'),
        ('viscoelastic-4-d-s1', 'gpu_derivative', 'default'),
        ('viscoelastic-5-d-s1', 'gpu_volumeExt', 'default'),
        ('viscoelastic-5-s-s1', 'gpu_derivative', 'default'),
        ('viscoelastic-6-d-s1', 'gpu_localFluxExt[0]', 'default'),
    ),
    'seissol63/oneapi': (
        ('elastic-4-s-s1', 'gpu_derivative', 'default'),
        ('viscoelastic-3-d-s1', 'gpu_volumeExt', 'default'),
    ),
}

EVERY_RUN: List[Asked] = [
    (system, name if system in suite.CURRENT else f'{system}-{name}', kernel,
     build)
    for system, rows in _OF_THE_STEP.items()
    for name, kernel, builds in rows for build in builds.split()]


@dataclass(frozen=True)
class Defect:
    """Something that is not repaired yet."""
    why: str
    #: What the test says of a build that has it, whole.  Anything else is a
    #: failure of its own.
    says: str
    #: The architectures it was seen on.
    archs: Tuple[str, ...]
    #: What the oracle asks and a device does not: whether two accesses are
    #: ordered.  The numbers may well be right.
    of_the_oracle: bool = False


#: The builds that do not pass today.  Expected to fail, and strictly: the
#: change that repairs one fails here until its entry is taken out.
KNOWN: Mapping[Asked, Defect] = {
    (system, config, f'gpu_fsgKernel[{face}]', 'default'): Defect(
        why='All 32 lanes read the last column of an operator with 16 rows, '
            'or 24 at order 6, and those past its rows find the window behind '
            'it there, which other lanes write.  Slots 320 to 335 of 832, or '
            '1344 to 1351 of 2880: the address stays in the arena.  What they '
            'compute of it is in rows that are not stored, so no number '
            'depends on it and nothing is owed.',
        says=r'(48 accesses that nothing orders, RAW on shared slot 320|'
             r'24 accesses that nothing orders, RAW on shared slot 1344): .*',
        archs=('gfx942',), of_the_oracle=True)
    for system, configs in (
        ('seissol63/cuda', ('elastic-4-s-s1',)),
        # Recorded for Intel; `--seissol-target` builds them for AMD as well.
        ('seissol63/oneapi', ('elastic-4-s-s1', 'elastic-6-s-s1',
                              'viscoelastic-6-s-s1')))
    for config in configs for face in range(4)}


#: AMD's, where the lanes of a wave go through the program together.
WAVES = ('gfx942', 'hip')

#: Kernels in which lanes of one wave read what others of it have stored in
#: shared memory, on `WAVES`.  The hardware keeps what a wave does in order,
#: and so no instruction is owed; but the compiler sees one lane, to which the
#: store and the load are at different addresses, and has to be told not to
#: swap them (`HipLexic.handoff_fence`).  Whether it was told no number shows,
#: only the race check.  By system and configurations, the kernels.
_WITHIN_A_WAVE: Mapping[Tuple[str, str], str] = {
    ('damage-nonlinearck', 'o3-d o3-s o4-d o4-s o5-d o5-s o6-d o6-s'):
        'gpu_damageFluxSolver gpu_stateToTransport',
    ('seissol63/cuda',
     'elastic-3-d-s8 elastic-3-s-s8 elastic-4-d-s8 elastic-4-s-s8'):
        'gpu_fsgFlux[0] gpu_fsgFlux[1] gpu_fsgFlux[2] gpu_fsgFlux[3]',
    ('seissol63/cuda', 'elastic-3-d-s8 elastic-3-s-s8 elastic-4-d-s8 '
                       'elastic-4-s-s1 elastic-4-s-s8'):
        'gpu_fsgKernel[0] gpu_fsgKernel[1] gpu_fsgKernel[2] gpu_fsgKernel[3]',
}
WITHIN_A_WAVE: List[Asked] = [
    (system, name if system in suite.CURRENT else f'{system}-{name}', kernel,
     'default')
    for (system, names), kernels in _WITHIN_A_WAVE.items()
    for name in names.split() for kernel in kernels.split()]

#: Those every run looks at, the quickest of each kind.
_QUICK = ('damage-nonlinearck-o3-s-gpu_damageFluxSolver-default',
          'damage-nonlinearck-o3-s-gpu_stateToTransport-default',
          'seissol63/cuda/elastic-3-s-s8-gpu_fsgFlux[0]-default',
          'seissol63/cuda/elastic-3-s-s8-gpu_fsgKernel[0]-default',
          'seissol63/cuda/elastic-4-s-s1-gpu_fsgKernel[0]-default')


class AsKnown(AssertionError):
    """A build does not pass, in the way `KNOWN` has it."""


def _expect(node, asked: Asked, arch: str, on_a_device=False) -> None:
    """Mark a test whose build is `KNOWN` not to pass on `arch`."""
    defect = KNOWN.get(asked)
    if (defect is not None and arch in defect.archs
            and not (on_a_device and defect.of_the_oracle)):
        node.add_marker(pytest.mark.xfail(reason=defect.why, strict=True,
                                          raises=AsKnown))


def _hold(asked: Asked, said: str) -> None:
    """Fail unless a build is right."""
    defect = KNOWN.get(asked)
    if defect is not None and re.fullmatch(defect.says, said, re.S):
        raise AsKnown(said)
    assert said == 'right', said


def _all() -> Iterator[Asked]:
    """Without the last build: `ARCH`'s `slots` have it."""
    for system, config in (*suite.configs(), *suite.current()):
        if suite.config(system, config)['order'] in range(3, 7):
            for kernel in suite.kernels(system, config):
                for build in BUILDS:
                    if build != 'lines':
                        yield system, config, kernel, build


def _id(asked: Asked) -> str:
    system, config, kernel, build = asked
    where = f'{system}/{config}' if system in suite.CURRENT else config
    return f'{where}-{kernel}-{build}'


def pytest_generate_tests(metafunc):
    if 'within_a_wave' in metafunc.fixturenames:
        within = [asked for asked in WITHIN_A_WAVE
                  if metafunc.config.getoption('--seissol')
                  or _id(asked) in _QUICK]
        metafunc.parametrize('within_a_wave', within, ids=map(_id, within))
    if 'asked' not in metafunc.fixturenames:
        return
    asked = (list(_all()) if metafunc.config.getoption('--seissol')
             else EVERY_RUN)
    if ('target' in metafunc.fixturenames
            and not conftest._discover_targets_session(metafunc.config)):
        # Without a device, one test that says so.
        asked = asked[:1]
    metafunc.parametrize('asked', asked, ids=map(_id, asked))


@pytest.fixture(scope='session')
def ledger(request) -> ledgers.Ledger:
    path = request.config.getoption('--seissol-results')
    return ledgers.Ledger(Path(path).resolve() if path else None)


@pytest.fixture(scope='session')
def built_for(request) -> Tuple[str, str]:
    """The architecture and the backend of the kernels on the oracle."""
    return request.config.getoption('--seissol-target') or (ARCH, BACKEND)


#: What of the harness has a part in what the oracle says of a kernel.
#: `subject` imports `runner` as well, which has a device's part.
JUDGES = ('buffers', 'driver_emit', 'evaluate', 'layout', 'oracle', 'subject')


@functools.lru_cache(maxsize=1)
def _code() -> Tuple[str, str]:
    """Digests of what an outcome depends on: the generator with what judges
    a kernel once it is written, and that part by itself."""
    harness = [HERE / 'sycl_oracle.py',
               *(HERE / 'harness' / f'{name}.py' for name in JUDGES)]
    return (ledgers.digest_of_files([SRC, *harness]),
            ledgers.digest_of_files([SRC / 'reference', SRC / 'frontend',
                                     SRC / 'common', *harness]))


@functools.lru_cache(maxsize=2)
def _subject(system, config, kernel, batch, functions) -> Subject:
    double = suite.config(system, config)['precision'] == 'd'
    return Subject(suite.description(system, config, kernel),
                   Datatype.F64 if double else Datatype.F32, batch,
                   evaluate.TOTAL if functions == 'total'
                   else evaluate.FUNCTIONS)


def _planned(gen) -> Tuple[str, int]:
    """The form a generator will build its kernel in and the elements of a
    group there, by the plan it makes ahead of the build
    (`Generator._deduce_num_threads`)."""
    flat = [op for d in gen._descr_list for op in d.operations()]
    plan = element_group.plan(flat, gen._context)
    return element_group.plan_form(plan), 1 if plan is None else plan.elements


def _built(asked: Asked, arch: str, backend: str, functions: str,
           batch: Optional[int] = None):
    """The numbers a build runs on, those of `batch` elements or of as many as
    its `Build` says, and its generator; or None where the form asked for
    does not take the kernel, which is known without the build."""
    system, config, kernel, how = asked
    build = BUILDS[how]
    batch = batch or build.batch
    if build.grouped:
        form, elements = _planned(
            _subject(system, config, kernel, batch or 1, functions)
            .generator(arch, backend, **build.options))
        if form != 'slots':
            return None
        batch = batch or elements + 1
    subject = _subject(system, config, kernel, batch, functions)
    gen = generated(subject.generator(arch, backend, **build.options))
    form = element_group.plan_form(gen.built._element_group)
    assert not build.grouped or form == 'slots', f'planned in slots, is {form}'
    return subject, gen


NOT_TAKEN = 'the form does not take the kernel'


def _said_by(text: str) -> str:
    """Generated code without what tells its options: the comments, and the
    digest a kernel is named by."""
    return re.sub(r'//.*|(?<=kernel_)[0-9a-f]{16}\b', '', text)


def _laid_out(gen) -> str:
    """How the host has to store a build's operands, which is the other half
    of what a build says: the text takes a packed constant for granted, and
    the same text over another packing is another kernel."""
    return str(driver_emit.collect_operands(gen))


def _outcome(asked: Asked, ledger: ledgers.Ledger, arch: str = ARCH,
             backend: str = BACKEND) -> dict:
    """What a build comes to on the oracle (`said`), and what that took.

    Looked up before anything is built under the code, and before anything
    runs under what the build came to, its text and the layout of its
    operands: a change of the generator that leaves a kernel as it was costs
    the build of it alone, and so does an option that makes nothing of it."""
    system, config, name, how = asked
    build = BUILDS[how]
    description = suite.digest(system, config, name)
    everything, judges = _code()
    keys = [ledgers.digest(description, backend, arch, build, everything)]
    known = ledger.get(keys[0])
    if known is not None:
        return known
    start = time.time()
    built = _built(asked, arch, backend, 'total')
    if built is None:
        said = NOT_TAKEN
    else:
        subject, gen = built
        # A wave's lanes are counted by the target, and not in the text, and
        # what a block can have is the target's to say.
        keys.append(ledgers.digest(
            description, judges, build.mults, subject.batch, build.grouped,
            gen._context.target.hw.vec_unit_length, oracle.refused(gen),
            _said_by(gen.get_kernel()), _said_by(gen.get_launcher()),
            _laid_out(gen)))
        known = ledger.get(keys[1])
        said = (known['said'] if known
                else subject.judged(gen, build.mults, build.grouped))
    outcome = {'id': _id(asked), 'said': said,
               'seconds': round(time.time() - start, 1)}
    ledger.put(keys, outcome)
    return outcome


def test_a_kernel_computes_what_its_description_says(asked, built_for, ledger,
                                                     request):
    _expect(request.node, asked, built_for[0])
    said = _outcome(asked, ledger, *built_for)['said']
    # The every-run tier is made of what `ARCH` has a form for.
    if (said == NOT_TAKEN and (asked not in EVERY_RUN
                               or built_for != (ARCH, BACKEND))
            or said.startswith(NOT_READ)):
        pytest.skip(said)
    _hold(asked, said)


def test_the_compiler_is_told_what_a_wave_hands_on(within_a_wave, ledger,
                                                   request):
    _expect(request.node, within_a_wave, WAVES[0])
    _hold(within_a_wave, _outcome(within_a_wave, ledger, *WAVES)['said'])


#: Enough elements for several blocks at once, and a last group that is not
#: full, whatever the launch makes of them.
ON_A_DEVICE = 67


@pytest.mark.gpu
def test_a_kernel_computes_it_on_the_device(asked, target, cache_root,
                                            tensorforge_include, request):
    _expect(request.node, asked, target.arch, on_a_device=True)
    built = _built(asked, target.arch, target.backend, 'as they are',
                   ON_A_DEVICE)
    if built is None:
        pytest.skip(NOT_TAKEN)
    subject, gen = built
    verdict = subject.on_device(gen, target, cache_root, tensorforge_include,
                                BUILDS[asked[-1]].grouped)
    _hold(asked, 'right' if verdict.right else str(verdict))

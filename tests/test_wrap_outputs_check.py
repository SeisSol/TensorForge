# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.wrap_outputs`' `auto` confirmed by the target's compiler
(`Generator._check_outputs`).

Where the static price takes an accumulated output's read ahead and a
compiler for the target is found, the kernel's twin without the read is
built and both are compiled: the read stays where the build taking it stores
at most `OUTPUT_SPILL_SLACK` bytes more spill and keeps the blocks an SM
(`OUTPUT_KEEP_BLOCKS`) where it would hold fewer than `OUTPUT_WARPS_FLOOR`
warps an SM, and the twin is the kernel otherwise.  Without a compiler the
static price decides as before; where a compilation fails, its build stands.

Held here with the compiler stood in for (`tuning.CompiledScore`): each
branch -- kept, refused for spill, refused for a block, the slack's edge and
what it weighs, the warps' floor, no compiler, a failed compilation, an error
-- with the kernel built by its generator or by a probe taken over; that each
build is read by its kernel's own entry in ptxas's report, where the file
holds another kernel besides (the compiler stood in for at its command line);
that nothing is compiled where the static price took nothing, and that the
kernel's name is its own or the one the caller gave.  And with the host's
nvcc, where it has one, that the verdict follows ptxas's figures.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import subprocess
import warnings
from types import SimpleNamespace

import pytest

from harness import machine
from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators import tuning
from tensorforge.generators.generator import Generator
from tensorforge.toolchain import Resources

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

SYSTEM = 'elastic-linearck'
FLUX = 'gpu_neighboringFlux[0]'


def _seissol(config, kernel, arch='sm_100a', name=None, **opts):
    import seissol_suite as suite
    from tensorforge.frontend.yateto import DescriptionReader
    descrs = DescriptionReader(None, {}).read(
        suite.description(SYSTEM, f'{SYSTEM}-{config}', kernel))[0]
    dtype = Datatype.F64 if config.endswith('-d') else Datatype.F32
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen = Generator(descrs, Context(arch=arch, backend='cuda',
                                        fp_type=dtype,
                                        options=Options(**opts)))
        if name is not None:
            gen.set_kernel_name(name)
        gen.generate()
    return gen


def _surfaces(gen) -> str:
    # The name hashes the options, and the options line names them.
    return re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '',
                  (gen.get_kernel() or '') + (gen.get_launcher() or '')
                  + (gen.get_header() or ''))


def _output(kernel: str) -> str:
    return re.search(r'//\s+(m\d+)\[[^\]]*\](?:@\S+)?\s*\+=', kernel).group(1)


def _ahead(gen) -> bool:
    kernel = gen.get_kernel()
    operand = _output(kernel)
    return bool(re.search(rf'\bpeel_glb_{operand}\b', kernel)
                and re.search(rf'\bwrap_glb_{operand}\b', kernel))


def _checked(gen):
    return [line for line in gen.metrics.wrap_report or ()
            if line.startswith('- outputs: compiler check:')]


def _no_compiler(monkeypatch):
    monkeypatch.setattr(tuning.CompiledScore, 'available',
                        lambda self, context: False)


def _compiler(monkeypatch, taken, held, asked=None, read=None):
    """The compiler stood in for: the build taking the reads reports `taken`,
    its twin without them `held` -- figures, None (the compilation failed) or
    an exception to raise; `asked` collects whom it was asked about, `read`
    which entry functions of each it was asked to read."""
    monkeypatch.setattr(tuning.CompiledScore, 'available',
                        lambda self, context: True)

    def resources(self, result, entries=None):
        which = result.candidate.get('wrap_outputs')
        if asked is not None:
            asked.append(which)
        if read is not None:
            read[which] = (entries, result.generator.get_base_name())
        said = taken if which == 'auto' else held
        if isinstance(said, Exception):
            raise said
        return said
    monkeypatch.setattr(tuning.CompiledScore, 'resources', resources)


def _built(monkeypatch, path):
    """The kernel built by this generator itself (`direct`), or by a probe it
    takes over (`probed`) -- as `fission='auto'` builds a kernel on NVIDIA
    that it may cut and does not (`_take_over_whole`), and the merge decision
    one it probes (`_auto_merge`)."""
    def probed(self):
        if self._fission_pieces is not None:
            return False
        self._fission_pieces = 0
        probe = self._sibling(merge_within=self._merge_within)
        probe._fission_pieces = 0
        probe.generate()
        return self._take_over(probe)
    monkeypatch.setattr(Generator, '_decide_fission',
                        probed if path == 'probed' else lambda self: False)


PATHS = pytest.mark.parametrize('path', ['direct', 'probed'])


@PATHS
def test_kept_where_the_compiler_confirms_it(monkeypatch, path):
    _built(monkeypatch, path)
    asked, read = [], {}
    _compiler(monkeypatch, Resources(230, 0, 2), Resources(226, 0, 2), asked,
              read)
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert _ahead(gen)
    assert sorted(asked) == ['auto', 'never'], 'once, about the kernel'
    assert read['auto'] == ((f'kernel_{gen.get_base_name()}',),
                            gen.get_base_name())
    assert read['never'][0] == (f'kernel_{read["never"][1]}',), \
        "each read by its kernel's own entry"
    assert _checked(gen)[-1].startswith('- outputs: compiler check: kept')
    _no_compiler(monkeypatch)
    static = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert _surfaces(gen) == _surfaces(static), \
        "the kernel kept is the static price's"


@pytest.mark.parametrize('taken,held', [
    (Resources(255, 548, 2), Resources(230, 0, 2)),     # o5 F64 nf[3]'s spill
    (Resources(144, 0, 3), Resources(110, 0, 4))],      # dirichletFlux's block
    ids=['spill', 'block'])
def test_refused_where_the_compiler_says_it_costs(monkeypatch, taken, held):
    _compiler(monkeypatch, taken, held)
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert not _ahead(gen)
    assert _checked(gen)[-1].startswith('- outputs: compiler check: refused')
    _no_compiler(monkeypatch)
    never = _seissol('o8-s', FLUX, wrap_outputs='never')
    assert _surfaces(gen) == _surfaces(never), \
        'the twin is the build without the option'
    assert gen.get_base_name() == never.get_base_name(), \
        'and named after its own source'


@pytest.mark.parametrize('more,kept', [(ai.OUTPUT_SPILL_SLACK, True),
                                       (ai.OUTPUT_SPILL_SLACK + 1, False)])
def test_the_slack_is_the_spill_a_read_may_add(monkeypatch, more, kept):
    _compiler(monkeypatch, Resources(255, 100 + more, 2),
              Resources(250, 100, 2))
    assert _ahead(_seissol('o8-s', FLUX, wrap_outputs='auto')) == kept


@pytest.mark.parametrize('held,taken,kept', [(5, 4, True), (4, 3, False),
                                             (3, 2, False)],
                         ids=['5-4', '4-3', '3-2'])
def test_a_block_may_go_above_the_warps_floor(monkeypatch, held, taken, kept):
    """A block the read costs is no loss where the build taking it keeps
    `OUTPUT_WARPS_FLOOR` warps an SM: SeisSol's order-8 F32 `dirichletFlux`,
    5 -> 4 blocks of 128 threads, ran 0.990x to 0.998x on GH200 and 0.925x
    to 0.933x on GB200 with the read, where 4 -> 3 and 3 -> 2 ran up to 1.15x
    (J-wrap16b)."""
    _compiler(monkeypatch, Resources(140, 0, taken), Resources(110, 0, held))
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    block = gen.lanes.num_threads * gen.launch_config().mults_per_block
    assert block == 128, 'the blocks stood in for are of 128 threads'
    assert _ahead(gen) == kept
    assert f'blocks an SM {held} -> {taken} ({4 * taken} warps)' in \
        _checked(gen)[-1]


def test_the_slack_weighs_the_spill_stores(monkeypatch):
    """ptxas's stores, as the slack was measured, not stores and loads:
    SeisSol's order-5 F64 `neighboringFlux[8]` stores 12 -> 44 bytes with
    the read and ran faster for it on GH200 (J-wrap16)."""
    _compiler(monkeypatch, Resources(255, 300, 2, spill_stores=44),
              Resources(255, 24, 2, spill_stores=12))
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert _ahead(gen)
    assert 'spill stores 12 -> 44 B' in _checked(gen)[-1]


def _two_entries(monkeypatch, own, other):
    """The compiler stood in for at its command line: each build's ptxas
    report names two entry functions -- its kernel's own, with `own[took]`
    (registers, spill stores) by whether the build reads the output ahead,
    and the small batches' kernel's beside it (`Options.batch_dispatch`),
    with `other` in both builds."""
    monkeypatch.setenv('TF_NVCC', '/stub/nvcc')

    def entry(name, registers, spill):
        linkage = f'_Z{len(name)}{name}PfS_i'
        return (f"ptxas info    : Compiling entry function '{linkage}' for "
                f"'sm_100a'\n"
                f"ptxas info    : Function properties for {linkage}\n"
                f"    0 bytes stack frame, {spill} bytes spill stores, "
                f"{spill} bytes spill loads\n"
                f"ptxas info    : Used {registers} registers, used 1 barriers, "
                f"384 bytes cmem[0]\n")

    def run(cmd, **kwargs):
        src = next(arg for arg in cmd
                   if os.path.basename(str(arg)).startswith('kernel.'))
        with open(src) as f:
            text = f.read()
        name = re.search(r'\b(kernel_kernel_[0-9a-f]{16})\(', text).group(1)
        took = bool(re.search(rf'\bpeel_glb_{_output(text)}\b', text))
        log = ('ptxas info    : 0 bytes gmem\n'
               + entry(name + '_small', *other) + entry(name, *own[took]))
        return subprocess.CompletedProcess(cmd, 0, '', log)
    monkeypatch.setattr(tuning, 'subprocess', SimpleNamespace(run=run))


def test_the_kernel_is_read_by_its_own_entry(monkeypatch):
    """A file holding another kernel besides -- the small batches', the same
    in both builds -- is read by the kernel's own entry in ptxas's report:
    the largest figures of the file, the other kernel's, would hide what the
    reads cost."""
    _two_entries(monkeypatch, {True: (255, 548), False: (230, 0)}, (255, 900))
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert not _ahead(gen)
    assert 'spill stores 0 -> 548 B' in _checked(gen)[-1]


def test_without_a_compiler_the_static_price_stands(monkeypatch):
    asked = []
    _compiler(monkeypatch, Resources(255, 900, 1), Resources(200, 0, 2), asked)
    _no_compiler(monkeypatch)
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert _ahead(gen), 'the static price takes the read'
    assert asked == [] and _checked(gen) == [], 'and reports as before'


@pytest.mark.parametrize('taken', [None, RuntimeError('ptxas fell over')],
                         ids=['failed', 'raised'])
def test_a_compilation_that_fails_leaves_the_static_price(monkeypatch, taken):
    _compiler(monkeypatch, taken, Resources(226, 0, 2))
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert _ahead(gen)
    assert 'the static price stands' in _checked(gen)[-1]
    _no_compiler(monkeypatch)
    static = _seissol('o8-s', FLUX, wrap_outputs='auto')
    assert _surfaces(gen) == _surfaces(static)


def test_nothing_is_compiled_where_the_static_price_took_nothing(
        monkeypatch, one_function):
    """Order 4: four blocks an SM by the estimate, the read left in its
    element by the static price; nothing for the compiler to confirm."""
    asked = []
    _compiler(monkeypatch, Resources(1, 0, 8), Resources(1, 0, 8), asked)
    gen = _seissol('o4-s', FLUX, wrap_outputs='auto')
    assert not _ahead(gen)
    assert asked == [] and _checked(gen) == []
    _seissol('o8-s', FLUX, wrap_outputs='never')
    assert asked == []


@PATHS
def test_a_name_the_caller_gave_survives_the_refusal(monkeypatch, path):
    """The kernel's name is announced once, for the build that is the kernel:
    a given name is the twin's, and no other source is registered under it
    (`KernelNameCollision` otherwise)."""
    _built(monkeypatch, path)
    _compiler(monkeypatch, Resources(255, 548, 2), Resources(230, 0, 2))
    name = f'kernel_wrap_outputs_check_{path}'
    gen = _seissol('o8-s', FLUX, wrap_outputs='auto', name=name)
    assert gen.get_base_name() == name
    assert not _ahead(gen)


@pytest.mark.toolchain
@pytest.mark.parametrize('config,kernel', [
    ('o8-s', FLUX), ('o5-d', 'gpu_neighboringFlux[3]'),
    ('o6-d', 'gpu_neighboringFlux[2]')])
def test_the_host_compiler_decides_by_its_figures(config, kernel):
    """With the host's nvcc, on SeisSol neighbor fluxes the static price
    takes on sm_90a: the verdict follows ptxas's figures, and a kernel
    refused is the build without the option."""
    machine.nvcc('sm_90a')
    gen = _seissol(config, kernel, arch='sm_90a', wrap_outputs='auto')
    said = _checked(gen)
    if not said:
        pytest.skip('the static price took no read here')
    if 'the static price stands' in said[-1]:
        pytest.skip(f'the host compiler could not build it: {said[-1]}')
    print(f'{config} {kernel}: {said[-1]}')
    m = re.search(r'spill stores (\d+) -> (\d+) B, blocks an SM (\w+) -> '
                  r'(\w+) \((\w+) warps\)', said[-1])
    assert m, said[-1]
    spill = int(m.group(2)) - int(m.group(1))
    lost = (m.group(3) != 'None' and m.group(4) != 'None'
            and int(m.group(4)) < int(m.group(3))
            and int(m.group(5)) < ai.OUTPUT_WARPS_FLOOR)
    refused = spill > ai.OUTPUT_SPILL_SLACK or lost
    assert said[-1].startswith('- outputs: compiler check: '
                               + ('refused' if refused else 'kept'))
    assert _ahead(gen) != refused
    if refused:
        never = _seissol(config, kernel, arch='sm_90a', wrap_outputs='never')
        assert _surfaces(gen) == _surfaces(never)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How much work generating a kernel is, counted and not timed.

SeisSol generates a few hundred kernels per configuration, and what a pass
asks twice or a build does for nobody adds up there to minutes nobody sees in
one kernel.  A time in a test says more about the machine than about the
generator, so these count instead: how often something runs while one kernel
is built.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import importlib.util
import io
import warnings
from types import SimpleNamespace

import pytest

from harness import places
from tensorforge.analysis import cost
from tensorforge.analysis.pipeline import executed_flops
from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.backend.instructions.abstract_instruction import (
    AbstractInstruction, _LatestBuild)
from tensorforge.backend.pir import atomics, core, passes, sink
from tensorforge.backend.writer import VarAlloc
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators import generator as generators
from tensorforge.generators import narrow
from tensorforge.generators.generator import Generator
from tensorforge.plan.descriptions import GridBarrierDescr

CASES = places.TESTS / 'cases'


def _generator(names, arch, backend, **options):
    """The generator of a case, or of several joined by a `+`, each a section
    of the kernel."""
    descrs = []
    for name in names.split('+'):
        spec = importlib.util.spec_from_file_location(
            'tf_work__' + name, next(CASES.rglob(f'{name}.py')))
        case = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(case)
        descrs += [GridBarrierDescr()] if descrs else []
        descrs += case.descr_list()
    return Generator(descrs, Context(
        arch=arch, backend=backend, fp_type=case.DTYPE,
        options=Options(**options)))


def _context(arch, backend):
    return Context(arch=arch, backend=backend, fp_type=Datatype.F32)


def _generate(generator):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        generator.generate()
    return generator


# -- the collector of reference cycles --------------------------------------- #

@pytest.fixture
def collector():
    """The collector's setting as the test found it, behind the test."""
    setting, enabled = gc.get_threshold(), gc.isenabled()
    yield
    gc.set_threshold(*setting)
    if enabled:
        gc.enable()
    else:
        gc.disable()


def _set_to(after, *older):
    """Makes the collector's setting and returns it as this Python reads it
    back: from 3.14 on the third number is zero, whatever it was given."""
    gc.set_threshold(after, *older)
    return gc.get_threshold()


def _within_a_build(monkeypatch, fails=False):
    """Generates a kernel and returns the collector's settings its builds
    ran under, and how often it started during one.  With `fails`, the build
    raises when it is done."""
    settings, started = set(), []
    build = Generator._generate_bound

    def counted(phase, info):
        if phase == 'start':
            started.append(info['generation'])

    def bound(self):
        settings.add(gc.get_threshold())
        gc.callbacks.append(counted)
        try:
            out = build(self)
        finally:
            gc.callbacks.remove(counted)
        if fails:
            raise RuntimeError('built, and then not')
        return out

    monkeypatch.setattr(Generator, '_generate_bound', bound)
    generator = _generator('square_notrans', 'gfx942', 'hip')
    if fails:
        with pytest.raises(RuntimeError, match='built, and then not'):
            _generate(generator)
    else:
        _generate(generator)
    return settings, len(started)


def test_the_collector_does_not_start_while_a_kernel_is_built(monkeypatch,
                                                              collector):
    """Nearly all a build makes is alive until a pass hands on its body, so
    the collector finds nothing: it started tens of thousands of times for one
    of SeisSol's kernels over 32 simulations, 40 % of its time."""
    gc.enable()
    _, *older = _set_to(700, 10, 10)
    settings, started = _within_a_build(monkeypatch)
    assert settings == {(generators.COLLECT_AFTER, *older)}
    assert started == 0


@pytest.mark.parametrize('fails', (False, True))
def test_the_collector_is_as_it_was_behind_a_build(monkeypatch, collector,
                                                   fails):
    """The setting is the process's, which goes on to do something else --
    whether the kernel was built or not."""
    gc.enable()
    setting = _set_to(701, 11, 12)
    _within_a_build(monkeypatch, fails)
    assert gc.get_threshold() == setting
    assert gc.isenabled()


@pytest.mark.parametrize('after', (0, 2 * generators.COLLECT_AFTER))
def test_a_rarer_collector_of_the_callers_own_stays(monkeypatch, collector,
                                                    after):
    """Zero is off."""
    setting = _set_to(after, 10, 10)
    settings, _ = _within_a_build(monkeypatch)
    assert settings == {setting}
    assert gc.get_threshold() == setting


# -- what an operation costs ------------------------------------------------- #

def test_no_decision_of_a_build_walks_an_iteration_space(monkeypatch):
    """Which runs to merge goes by the arithmetic, run by run
    (`Generator._runs_to_merge`), and that is read off the iteration spaces.
    The count of what their zeros leave is a report's: one `is_nz` per
    operand and point, up to two fifths of the time a kernel took."""
    walked, weighed = [], []
    points, flops = cost._nonzero_points, cost.list_flops
    monkeypatch.setattr(cost, '_nonzero_points', lambda *a: (
        walked.append(a), points(*a))[1])
    monkeypatch.setattr(cost, 'list_flops', lambda descrs: (
        weighed.append(len(descrs)), flops(descrs))[1])
    # A cache nothing fits in, so that every run is weighed.
    generator = _generate(_generator('local_flux', 'gfx942', 'hip',
                                     merge_icache_fraction=1e-6))
    assert generator.built is not generator, 'nothing was merged'
    assert len(weighed) > 2
    assert not walked
    # Nor whether to build a kernel on fewer lanes beside it, which goes by
    # the bytes of an element (`generators.narrow`).
    asked, no_use = [], narrow.no_use
    monkeypatch.setattr(narrow, 'no_use', lambda gen, wide: (
        asked.append(wide.stream), no_use(gen, wide))[1])
    _generate(_generator('local_flux', 'sm_100a', 'cuda',
                         multi_element='off'))
    assert len(asked) == 1 and asked[0] > 0
    assert not walked


# -- what no build does without ---------------------------------------------- #

@pytest.mark.parametrize('arch', ['sm_90', 'sm_100a'])
@pytest.mark.parametrize('name', ['square_notrans', 'local_flux',
                                  'chain_five', 'sparsity_band',
                                  'accumulate_chain'])
def test_no_build_performs_less(name, arch):
    """Than `cost.least_flops` says of its list, whatever it leaves out for a
    zero and computes once."""
    generator = _generate(_generator(name, arch, 'cuda', multi_element='off'))
    least = cost.least_flops(generator.built._descr_list)
    assert 0 < least <= executed_flops(generator)


# -- what the passes hand on ------------------------------------------------- #

@pytest.fixture(scope='module')
def finished():
    """The body of a kernel behind every pass, loops or guards in it."""
    body = _generate(_generator('local_flux', 'sm_90', 'cuda',
                                multi_element='off')).built._sections[0].body
    assert any(s.regions for s in body)
    return body


@pytest.mark.parametrize('name', ['cse', 'load_cse', 'fold', 'licm'])
def test_a_body_a_pass_changes_nothing_in_comes_back_itself(finished, name):
    """And so does every loop in it, which a pass otherwise builds anew for
    the next one to read from the start."""
    run = getattr(passes, name)
    body = run(finished)
    assert run(body) is body
    sums = tuple(
        core.Stmt('add', (core.Value((1 << 30) + i, core.INDEX),), (1, 2))
        for i in range(2))
    changed = run(body + sums)
    assert [s.op for s in changed[len(body):]] == dict(
        cse=['add'], fold=['const', 'const']).get(name, ['add', 'add'])
    assert all(a is b for a, b in zip(body, changed) if a.regions)


def test_every_field_of_a_statement_can_be_replaced():
    """`core.replace` writes the fields of a statement and of a region out,
    and one it does not name would be lost without a word."""
    one, two = (core.Value(i, core.INDEX) for i in (1, 2))
    region = core.Region((one,), (core.Stmt('add', (two,), (one, 1)),))
    read, write = (core.Access(kind, core.MemSpace.GLOBAL, one)
                   for kind in (core.Effect.READ, core.Effect.WRITE))
    statement = dict(
        op=('add', 'mul'), target=((one,), (two,)), args=((two, 1), (one, 2)),
        regions=((region,), ()), predicate=(two, one), pure=(False, True),
        movable=(False, True), effect=(read.kind, write.kind),
        accesses=((read,), (write,)), text=('here', 'there'),
        attrs=((('a', 1),), (('b', 2),)))
    for kind, given in ((core.Stmt, statement), (core.Region, dict(
            args=((one,), (two,)), body=(region.body, ())))):
        names = [f.name for f in dataclasses.fields(kind) if f.init]
        assert set(names) == set(given)
        first = kind(**{name: given[name][0] for name in names})
        for changed in names:
            got = core.replace(first, **{changed: given[changed][1]})
            assert type(got) is kind
            for name in names:
                assert getattr(got, name) is given[name][name == changed]
        with pytest.raises(TypeError, match='nothing'):
            core.replace(first, nothing=1)
    # Any other one as it always was.
    assert core.replace(one, hint='a').hint == 'a'


# -- the registers of a body ------------------------------------------------- #

def test_the_registers_of_a_body_are_counted_once(monkeypatch):
    """Whether to build it again, how to write it, what to say of it and
    whether a second kernel is worth building go by them, and each asks."""
    asked, counted = [], []
    body_pressure, pressure = ai.body_pressure, ai.pir.pressure
    monkeypatch.setattr(ai, 'body_pressure', lambda context, body, *a, **k: (
        asked.append(body), body_pressure(context, body, *a, **k))[1])
    monkeypatch.setattr(ai.pir, 'pressure', lambda body, *a, **k: (
        counted.append(body), pressure(body, *a, **k))[1])
    _generate(_generator('local_flux', 'sm_100a', 'cuda',
                         multi_element='off'))
    assert len(asked) > len(counted) > 0
    assert len({id(body) for body in counted}) == len(counted)


def test_a_count_is_of_the_body_and_the_lanes_it_was_asked_for():
    """What a wave agrees on is in the scalar registers, and of two
    multiplications side by side in one it agrees on less."""
    generator = _generate(_generator('chain_five+square_notrans', 'gfx942',
                                     'hip'))
    first, second = (s.body for s in generator.built._sections)
    ways = [(first, False, 64), (first, False, 32), (first, True, 64),
            (second, False, 64)]
    wanted = [ai.body_pressure(_context('gfx942', 'hip'), *way)
              for way in ways]
    assert not any(a == b for i, a in enumerate(wanted) for b in wanted[:i])
    context = _context('gfx942', 'hip')
    for _ in range(2):
        for way, want in zip(ways, wanted):
            total, files = ai.body_pressure(context, *way)
            assert (total, files) == want
            files.clear()           # the caller's own


# -- flows nothing hangs on -------------------------------------------------- #

@pytest.mark.parametrize('module, name, arch, runs', [
    (atomics, 'add_true', 'gfx942', True),
    # Which adds no float in global memory atomically.
    (atomics, 'add_true', 'gfx906', False),
    # Zeros go into the columns next to the ones it writes.
    (sink, 'sliced_write', 'gfx942', True),
    (sink, 'square_notrans', 'gfx942', False)])
def test_a_flow_runs_where_its_pass_has_something_to_change(
        monkeypatch, module, name, arch, runs):
    """What every lane reads and writes in every trip (`flow.Flow`) is most
    of what a pass over a body costs that asks it, and whether there is a
    statement the pass is about is seen without it."""
    ran = []
    flow = module.Flow
    monkeypatch.setattr(module, 'Flow', lambda *a, **k: (
        ran.append(1), flow(*a, **k))[1])
    _generate(_generator(name, arch, 'hip'))
    assert bool(ran) == runs


# -- builds whose outcome is known ------------------------------------------- #

def _over_budget(name, arch, backend, **options):
    """The generator of a case for a register file nothing fits in, which
    asks every body whether to read its operands again."""
    generator = _generator(name, arch, backend, **options)
    hw = generator._context.target.hw
    hw.max_reg_per_thread = 1
    if getattr(hw, 'max_scalar_reg_per_wave', None) is not None:
        hw.max_scalar_reg_per_wave = 1
    return generator


@pytest.fixture
def optimized(monkeypatch):
    """One entry for every body taken through the pipeline."""
    ran = []
    optimize = AbstractInstruction._optimize_shared_body
    monkeypatch.setattr(
        AbstractInstruction, '_optimize_shared_body',
        staticmethod(lambda *a, **k: (ran.append(1), optimize(*a, **k))[1]))
    return ran


@pytest.mark.parametrize('arch, backend', [('gfx942', 'hip'),
                                           ('sm_90', 'cuda')])
def test_a_body_that_hands_nothing_on_is_not_built_for_that_again(
        optimized, arch, backend):
    """One product has nobody to hand its operands to.  Over the registers or
    not, a build that reads them again (`_reread_if_over_budget`) comes to
    the body there is."""
    _generate(_over_budget('square_notrans', arch, backend,
                           reread_over_budget=False))
    once = len(optimized)
    _generate(_over_budget('square_notrans', arch, backend))
    assert len(optimized) == 2 * once


@pytest.mark.parametrize('name, arch, backend, again', [
    ('square_notrans', 'gfx942', 'hip', 0),
    ('square_notrans', 'sm_90', 'cuda', 0),
    # A section behind one whose body is written once more, for the
    # permutation of a window that the next build starts with ...
    ('chain_five+square_notrans', 'gfx942', 'hip', 0),
    # ... and here behind one whose products hand their operands on.
    ('chain_five+square_notrans', 'sm_90', 'cuda', 1),
    ('local_flux', 'gfx942', 'hip', 0)])
def test_a_build_left_out_moves_no_name(monkeypatch, optimized, per_element,
                                        name, arch, backend, again):
    """The values are numbered through a kernel, the bodies thrown away
    included, and the numbers are in its text: what is left out takes as many
    as it would have (`VarAlloc.skip`).  `again` bodies are built a second
    time all the same."""
    left_out = _generate(_over_budget(name, arch, backend))
    fewer = len(optimized)
    monkeypatch.setattr(_LatestBuild, 'repeats', lambda self, body: False)
    built = _generate(_over_budget(name, arch, backend))
    # Every other second one is left out, also behind a body that was written
    # again for a window it decided.
    assert len(optimized) - fewer == 2 * (fewer - again)
    assert left_out.get_kernel() == built.get_kernel()
    assert left_out.get_launcher() == built.get_launcher()


@pytest.mark.parametrize('arch, backend', [('pvc', 'oneapi'),
                                           ('gfx90a', 'hip')])
def test_a_kernel_left_whole_is_built_once(monkeypatch, optimized, arch,
                                           backend):
    """The build whose code decides whether `fission='auto'` cuts a kernel is
    the kernel where it does not (`Generator._decide_fission`)."""
    monkeypatch.setattr(generators, 'FISSION_PROBE_FLOPS', 0)
    _generate(_generator('fission_chain', arch, backend, fission=0))
    once = len(optimized)
    whole = _generate(_generator('fission_chain', arch, backend,
                                 fission='auto'))
    assert whole.built is not whole, 'nothing was probed'
    assert len(whole.built._sections) == 1
    assert len(optimized) == 2 * once


# `local_flux` stages all of its operators, and the others have none.
@pytest.mark.parametrize('name', ['square_notrans', 'local_flux',
                                  'barrier_two_gemms'])
def test_a_section_that_holds_no_shard_is_not_built_for_one(
        monkeypatch, optimized, name):
    """What the section placed without shards tells of the one with them is
    enough where that holds none (`Generator._holds_no_shard`), and the names
    are what they are behind a build of it."""
    _generate(_generator(name, 'gfx942', 'hip', preload_shards=False))
    without = len(optimized)
    del optimized[:]
    asked = _generate(_generator(name, 'gfx942', 'hip'))
    assert len(optimized) == without
    del optimized[:]
    monkeypatch.setattr(Generator, '_holds_no_shard',
                        lambda self, budget: False)
    built = _generate(_generator(name, 'gfx942', 'hip'))
    assert len(optimized) > without, 'no shard was asked for'
    assert asked.get_kernel() == built.get_kernel()
    assert asked.get_launcher() == built.get_launcher()


@pytest.mark.parametrize('build, tells', [
    (dict(), True), (dict(bodies=()), False),
    # A body the build optimized and did not keep would have been kept, or
    # not, for what it holds: every one of them is asked.
    (dict(holds='first'), False), (dict(holds='second'), False),
    # Written once more for a window it decided: the next build is not.
    (dict(decided={'window': 'xor'}), False),
    # Made for another block, which only a priced output is weighed by.
    (dict(mults=8), True), (dict(mults=8, priced=True), False)])
def test_a_placement_tells_what_the_next_one_holds(monkeypatch, build, tells):
    """Where the two would be one build up to the shards; and only where it
    tells, numbers go for the one left out."""
    monkeypatch.setattr(generators.pir, 'holds_shards',
                        lambda body, budget: body == build.get('holds'))
    monkeypatch.setattr(ai, 'output_price', lambda context, lanes, threads:
                        (lambda *_: None) if build.get('priced') else None)
    names = VarAlloc()
    names.counter = 100
    section = SimpleNamespace(
        shards=None, shard_report=[],
        shr_mem_obj=SimpleNamespace(get_mults_per_block=lambda: 4),
        unsharded=generators._Unsharded(
            build.get('bodies', ('first', 'second')), build.get('mults', 4),
            decided={}, since=(60, 0), until=(90, -1)))
    this = SimpleNamespace(
        _section=section, _names=names, _num_threads=32,
        _context=SimpleNamespace(
            swizzle_decisions=build.get('decided', {}),
            get_user_options=lambda: SimpleNamespace(ir_debug='',
                                                     ir_verify='off')),
        _shard_spec=lambda section: {'budget': section.shards})
    assert Generator._holds_no_shard(this, 512) == tells
    assert names.mark() == ((130, -1) if tells else (100, 0))
    assert section.shards is None

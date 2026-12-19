# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.form_dispatch`: where `multi_element` `auto` takes a section in the
slot form and a row of `element_group.DISPATCH_CHOICES` gives the batch below
which the per-element kernel ran faster -- GB200, SeisSol's Bernstein corrector,
nodalFlux and predictor at o6 in F32 (Horizon 141985) -- the generator builds
that kernel too, every operand stored as the form stores it, and the launcher
picks one by the launch's element count.

The kernels are the Bernstein basis' as SeisSol's nodal branch hands them over
(`fixtures/seissol/bernsteinkernels.json.xz`), the nodal corrector fixture's
standard-basis correctors and SeisSol's store beside them.  Checked: which
sections the rows name and which not; the two kernels in one launcher, the
launch at N*-1 the per-element kernel's and at N* the form's, and what
`launch_config_<kernel>` reports below N*; both kernels on the host oracle
against NumPy; the operands stored alike, and a twin stored otherwise refused;
`off`; and a kernel no row names the same text with the option either way.
CPU only."""

from __future__ import annotations

import functools
import json
import lzma
import re
from pathlib import Path

import pytest

import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
import test_slot_mapping as sm
from tensorforge.common.context import Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators import element_group as eg
from tensorforge.generators import generator as generator_module
from tensorforge.generators.generator import Generator

FIXTURE = (Path(__file__).resolve().parent / 'fixtures' / 'seissol'
           / 'bernsteinkernels.json.xz')

#: The configuration SeisSol's production runs build with (Palu): `auto`'s
#: layout, programmatic dependent launch.
PALU = (('multi_element', 'auto'), ('programmatic_launch', True))

CORRECTOR, FLUX = 'gpu_faceCorrectors', 'gpu_nodalFlux[0]'

#: The rows (Horizon 141985): (kernel, system, the batch below which the
#: per-element kernel runs) -- the predictor in the slot form by the phases
#: by data flow (`test_bernstein_predictor`).
ROWS = [(CORRECTOR, 'elastic', 1024), (CORRECTOR, 'acoustic', 2048),
        (FLUX, 'elastic', 16384), ('gpu_derivative', 'elastic', 8192),
        ('gpu_derivative', 'acoustic', 8192)]
ROW_IDS = [f'{k[4:]}-{s}' for k, s, _ in ROWS]


@functools.lru_cache(maxsize=None)
def _fixture() -> dict:
    return json.loads(lzma.decompress(FIXTURE.read_bytes()))['descriptions']


def _read(kernel, system, order=6, precision='s'):
    return DescriptionReader(None, {}).read(
        json.loads(json.dumps(_fixture()[f'{kernel}/{system}-o{order}-'
                                         f'{precision}'])))[0]


def _section(descrs):
    section, why = eg.classify(descrs)
    assert section is not None, why
    return section


def _context(arch='sm_100a', precision='s', **options):
    return me._context(arch, precision, **options)


@functools.lru_cache(maxsize=None)
def _built(kernel, system, order=6, precision='s', arch='sm_100a',
           options=PALU):
    """The kernel generated with `options` -- cached: the tests only read
    it."""
    return me._generate(_read(kernel, system, order, precision),
                        _context(arch, precision, **dict(options)))


def _name(gen):
    return gen.get_base_name()


def _branch(text, function, callee):
    """The test `function`'s body runs before it calls `callee`: `(op,
    bound)` of its `if (numElements0 <op> <bound>)`."""
    body = text[text.index(function):]
    m = re.search(r'if \(numElements0 (<=?) (\d+)\) \{\s*(?:return )?'
                  + re.escape(callee) + r'\(', body)
    assert m is not None, f'{function}: no branch to {callee}'
    return m.group(1), int(m.group(2))


def _takes(op, bound, count):
    return count <= bound if op == '<=' else count < bound


# -- which sections the rows name -------------------------------------------- #

@pytest.mark.parametrize('kernel,system,below', ROWS, ids=ROW_IDS)
def test_the_rows_name_the_measured_sections(kernel, system, below):
    """The corrector, elastic and acoustic, nodalFlux, elastic, and the
    predictor, elastic and acoustic, at o6 in F32 on GB200, in the slot form
    `auto` takes them in."""
    section = _section(_read(kernel, system))
    row = eg.dispatch_choice(section, _context(multi_element='auto'), 'slots')
    assert row is not None and row.below == below
    assert eg.plan_form(eg.plan(_read(kernel, system), _context(
        multi_element='auto'))) == 'slots'


#: Sections no row names, and why: another system, order, precision or
#: architecture than the rows were measured for -- the acoustic nodalFlux's
#: crossover the rule's power of two does not serve (Horizon 141985).
UNMEASURED = [(FLUX, 'acoustic', 6, 's', 'sm_100a'),
              (FLUX, 'elastic', 4, 's', 'sm_100a'),
              (FLUX, 'elastic', 6, 'd', 'sm_100a'),
              (CORRECTOR, 'elastic', 6, 's', 'sm_90a'),
              (CORRECTOR, 'elastic', 6, 's', 'sm_120')]


@pytest.mark.parametrize('kernel,system,order,precision,arch', UNMEASURED,
                         ids=[f'{k[4:]}-{s}-o{o}{p}-{a}'
                              for k, s, o, p, a in UNMEASURED])
def test_no_row_where_nothing_was_measured(kernel, system, order, precision,
                                           arch):
    section = _section(_read(kernel, system, order, precision))
    assert eg.dispatch_choice(section, _context(arch, precision)) is None


def test_the_standard_corrector_takes_the_rows_of_its_kind():
    """No feature of a section parts the nodal branch's standard corrector
    from the Bernstein one: the same signature, work and columns, the same
    rows -- as `FORM_CHOICES`' rows hold for every section of their kind --
    at o6 in F32 alone."""
    for system, below in (('elastic', 1024), ('acoustic', 2048)):
        section = corrector._section(corrector._description(system, 6, 's'))
        assert eg.dispatch_choice(section, _context()).below == below
        for order, precision in ((4, 's'), (8, 's'), (6, 'd')):
            other = corrector._section(corrector._description(
                system, order, precision))
            assert eg.dispatch_choice(other, _context(
                precision=precision)) is None, (system, order, precision)


def test_localfluxall_of_the_corrector_s_signature_takes_no_row():
    """SeisSol's localFluxAll at o6 has the corrector's signature, four
    mixing and eight operator products over 56 rows, and its columns -- but
    no copy into an intermediate and no operator stored sparse: not a
    section only the lanes forms take."""
    section = eg.classify(sm._seissol('gpu_localFluxAll', 6, 's'))[0]
    assert eg.slot_signature(section) == (False, 4, 8, 56, False)
    assert eg.dispatch_choice(section, _context()) is None


def test_localfluxnodal_of_nodalflux_s_signature_takes_no_row():
    """The DR's localFluxNodal has nodalFlux's signature and columns, and an
    operator work of 1176 against nodalFlux's 1848, past `WORK_SPAN`."""
    import test_form_choices as tfc
    section = _section(tfc._seissol63('elastic-6-s-s1',
                                      'gpu_localFluxNodal[0]'))
    assert eg.slot_signature(section) == (False, 1, 1, 56, False)
    assert eg.operator_work(section) == 1176
    assert eg.dispatch_choice(section, _context()) is None


def test_the_rows_hold_on_nvidia_s_cuda_alone():
    section = _section(_read(CORRECTOR, 'elastic'))
    amd = _context('gfx942', backend='hip')
    assert eg.dispatch_choice(section, amd) is None
    assert eg.dispatch_rows(amd) == ()
    assert len(eg.dispatch_rows(_context())) == len(eg.DISPATCH_CHOICES)


# -- the two kernels and the launcher ----------------------------------------- #

def test_auto_builds_both_kernels_in_one_launcher():
    """The slot form, then the per-element kernel under the form's name and
    `_element`; the header the form's alone; the record of both."""
    gen = _built(CORRECTOR, 'elastic')
    built = gen.built
    assert eg.plan_form(built._element_group) == 'slots'
    twin = built._small
    assert twin is not None and twin._element_group is None
    name = _name(gen)
    kernel, launcher, header = (gen.get_kernel(), gen.get_launcher(),
                                gen.get_header())
    assert f'kernel_{name}(' in kernel and f'kernel_{name}_element(' in kernel
    assert kernel.count('__global__') == 2
    assert f'void launcher_{name}_element(' in launcher
    assert '_element' not in header
    info = gen.kernel_info()['dispatch']
    assert info['below'] == 1024 and info['small'] == 'element'
    assert info['launch'] == twin._launch.to_dict()
    assert ('// form_dispatch: below 1024 elements the per-element kernel'
            in kernel)


@pytest.mark.parametrize('kernel,system,below', ROWS, ids=ROW_IDS)
def test_the_launcher_hands_a_batch_below_n_star_to_the_per_element_kernel(
        kernel, system, below):
    """N*-1 to the per-element kernel, N* to the form."""
    gen = _built(kernel, system)
    name = _name(gen)
    op, bound = _branch(gen.get_launcher(), f'void launcher_{name}(',
                        f'launcher_{name}_element')
    assert _takes(op, bound, below - 1) and not _takes(op, bound, below)


def test_the_test_holds_below_the_row_s_batch_alone():
    """The launcher's test of a row (`_dispatch_test`): the count below the
    row's batch, a literal -- N*-1 the per-element kernel's, N* not."""
    stub = type('Stub', (), {'_dispatch_row': eg.DISPATCH_CHOICES[0]})()
    test = Generator._dispatch_test(stub, ['numElements0'])
    m = re.fullmatch(r'numElements0 (<=?) (\d+)', test)
    assert m is not None, test
    op, bound = m.group(1), int(m.group(2))
    assert bound == eg.DISPATCH_CHOICES[0].below
    assert _takes(op, bound, bound - 1) and not _takes(op, bound, bound)


#: The caller's options besides PALU that store every operand of the
#: per-element kernel as the form does already.
BARE = PALU + (('pack_operands', 'off'), ('prepare_operands', False))


@pytest.mark.parametrize('options', [PALU, BARE], ids=['palu', 'bare'])
@pytest.mark.parametrize('kernel,system,below', ROWS, ids=ROW_IDS)
def test_launch_config_reports_the_per_element_launch_below_n_star(
        kernel, system, below, options):
    """What host code asks of the launch is the launch that happens: below
    N* the per-element kernel's configuration, far above it the form's --
    with the caller's options as SeisSol's runs give them, and with the
    operands' packing and interleave asked off besides."""
    gen = _built(kernel, system, options=options)
    name = _name(gen)
    op, bound = _branch(gen.get_launcher(),
                        f'tensorforge::LaunchConfig launch_config_{name}(',
                        f'launch_config_{name}_element')
    assert _takes(op, bound, below - 1) and not _takes(op, bound, 2 * below)


def test_a_programmatic_launch_launches_both_kernels_so():
    """Both kernels built under the caller's programmatic launch: each waits
    for the grid ahead of it, each launcher launches its kernel as that
    grid's dependent."""
    gen = _built(CORRECTOR, 'elastic')
    kernel, launcher = gen.get_kernel(), gen.get_launcher()
    assert kernel.count('tensorforge::gridDependencyWait();') == 2
    assert launcher.count('tensorforge::launchProgrammatic(') == 2
    assert '<<<' not in launcher


def test_the_per_element_kernel_stores_every_operand_as_the_form():
    """Built per element, packing and the operators' interleave off: the
    slot form takes the operators' nonzeros as literals and stores none
    packed, and the host fills one buffer per operand -- where d, built
    alone, packs the lift (`traceLift`)."""
    gen = _built(CORRECTOR, 'elastic')
    twin = gen.built._small
    asked = twin._context.get_asked_options().asked()
    assert all(asked[k] == v
               for k, v in generator_module.ELEMENT_OPTIONS.items())
    assert asked['programmatic_launch'] is True
    lift = {t.alias: t for t, _ in twin._stored_operands().values()}
    assert lift['traceLift(0)'].storage_order is None
    d = _built(CORRECTOR, 'elastic', options=(('programmatic_launch', True),))
    alone = {t.alias: t for t, _ in d.built._stored_operands().values()}
    assert alone['traceLift(0)'].packing is not None


def test_a_per_element_kernel_stored_otherwise_is_refused(monkeypatch):
    """Built with the packing on, the per-element kernel stores the lift
    packed where the form does not: no dispatch, and why on record."""
    monkeypatch.setattr(generator_module, 'ELEMENT_OPTIONS',
                        {'multi_element': 'off'})
    gen = me._generate(_read(CORRECTOR, 'elastic'), _context(**dict(PALU)))
    assert gen.built._small is None
    info = gen.kernel_info()['dispatch']
    assert info['below'] == 1024 and info['refused'].startswith(
        'storage of traceLift(')
    assert (f'{_name(gen)}_element'
            not in gen.get_kernel() + gen.get_launcher())


def test_a_launch_boundary_or_a_grid_barrier_is_refused():
    """One launch over one count, not cooperative: each of the others would
    want a branch of its own."""

    class Stub:
        def __init__(self, heads=1, groups=1, cooperative=False):
            self._heads, self._groups = heads, groups
            self._launch = type('L', (), {'cooperative': cooperative})()

        def count_heads(self):
            return [0] * self._heads

        def _launch_groups(self):
            return [[0]] * self._groups

    refusal = Generator._launch_refusal
    assert refusal(Stub()) is None
    assert refusal(Stub(heads=2)) == 'counts'
    assert refusal(Stub(groups=2)) == 'launches'
    assert refusal(Stub(cooperative=True)) == 'cooperative'


# -- both kernels on the oracle ------------------------------------------------ #

@pytest.mark.parametrize('kernel', [CORRECTOR, FLUX], ids=['corrector', 'flux'])
def test_both_kernels_against_numpy_on_the_oracle(kernel):
    """The form and the per-element kernel of one launcher, each on the
    oracle from one memory, every output the description writes against
    NumPy and against each other, the cells it writes.  The form as `off`
    builds it, its kernel alone in its file: the same kernel
    (`test_off_builds_the_form_alone_and_the_same_form`)."""
    import numpy as np
    twin = _built(kernel, 'elastic').built._small
    form = _built(kernel, 'elastic', options=PALU + (('form_dispatch', 'off'),))
    count = form.built._element_group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(form, count)
    t_tensors, t_inputs, t_scalars, t_after = me._on_the_oracle(twin, count)
    assert sorted(inputs) == sorted(t_inputs) and scalars == t_scalars
    assert all(np.array_equal(inputs[a], t_inputs[a]) for a in inputs)
    descrs = _read(kernel, 'elastic')
    want = me._reference_all(descrs)(inputs, scalars)
    masks = npo._written(descrs)
    for alias in want:
        got, theirs = after(tensors[alias]), t_after(t_tensors[alias])
        for e in range(count):
            ref = want[alias][e][masks[alias]]
            scale = np.abs(ref).max() or 1.0
            for name, value in (('form', got[e]), ('element', theirs[e])):
                error = np.abs(value[masks[alias]] - ref).max() / scale
                assert error <= 1e-6, (alias, e, name, error)


# -- off, and every kernel no row names --------------------------------------- #

def _stripped(text, name):
    """`text` without the kernel's name, the lines the dispatch adds to its
    comment and the options' line."""
    return '\n'.join(line for line in text.replace(name, 'K').splitlines()
                     if not line.lstrip().startswith(
                         ('// form_dispatch:', '// tensorforge-meta:',
                          '// options:')))


def test_off_builds_the_form_alone_and_the_same_form():
    """`off`: one kernel, no branch, no record -- the form's kernel as with
    the dispatch, but for the dispatch's own comment lines and the name."""
    on = _built(CORRECTOR, 'elastic')
    off = _built(CORRECTOR, 'elastic',
                 options=PALU + (('form_dispatch', 'off'),))
    assert off.built._small is None and off.built._dispatch_row is None
    assert 'dispatch' not in off.kernel_info()
    assert (f'{_name(off)}_element'
            not in off.get_kernel() + off.get_launcher())
    assert off.get_kernel().count('__global__') == 1
    assert _stripped(on.get_kernel(), _name(on)).startswith(
        _stripped(off.get_kernel(), _name(off)))
    assert (on.get_header().replace(_name(on), 'K')
            == off.get_header().replace(_name(off), 'K'))


def test_off_is_no_part_of_the_options_line(monkeypatch):
    """Asked for, `off` leaves the options' delta empty (`codegen`): the
    kernels no row names keep their names.  `TF_FORM_DISPATCH` sets it, and
    takes `auto` and `off` alone."""
    target = _context().target
    resolved = Options(form_dispatch='off').resolve(target)
    assert resolved.form_dispatch == 'off' and resolved.delta() == {}
    monkeypatch.setenv('TF_FORM_DISPATCH', 'OFF')
    assert Options().resolve(target).form_dispatch == 'off'
    monkeypatch.setenv('TF_FORM_DISPATCH', 'on')
    with pytest.raises(ValueError):
        Options().resolve(target)


#: Kernels no row names, under `auto`: the same text with the dispatch on
#: and off.
WITHOUT = [(FLUX, 'acoustic', 6, 's', 'sm_100a'),
           (FLUX, 'elastic', 6, 'd', 'sm_100a'),
           (CORRECTOR, 'elastic', 6, 's', 'sm_90a'),
           ('gpu_derivative', 'elastic', 6, 'd', 'sm_100a')]


@pytest.mark.parametrize('kernel,system,order,precision,arch', WITHOUT,
                         ids=[f'{k[4:]}-{s}-o{o}{p}-{a}'
                              for k, s, o, p, a in WITHOUT])
def test_a_kernel_no_row_names_is_the_same_either_way(kernel, system, order,
                                                      precision, arch):
    on = _built(kernel, system, order, precision, arch)
    off = _built(kernel, system, order, precision, arch,
                 options=PALU + (('form_dispatch', 'off'),))
    assert on.built._dispatch_row is None and on.built._element_twin is None
    assert _name(on) == _name(off)
    assert on.get_kernel() == off.get_kernel()
    assert on.get_launcher() == off.get_launcher()
    assert on.get_header() == off.get_header()

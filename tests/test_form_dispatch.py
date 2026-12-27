# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.form_dispatch`: where `multi_element` `auto` takes a section in the
slot form and a row of `element_group.DISPATCH_CHOICES`, or of
`LANES_ONLY_CHOICES` for a section only the lanes forms take, gives the rounds
of the per-element kernel up to which that one ran faster on GB200 and on
GH200, the generator builds that kernel too, with tables of its own for the
operators, and the launcher picks one by the launch's element count.

The kernels are the Bernstein basis' as SeisSol's nodal branch hands them over
(`fixtures/seissol/bernsteinkernels.json.xz`), the nodal corrector fixture's
standard-basis correctors, and SeisSol's own beside them.  Checked: the rounds
each section gets, and what a row's keys part; the two kernels in one
launcher, whose host side, compiled against a stand-in for the runtime, takes
the per-element kernel for the last element of the row's last round and the
form for the next one, on devices of several sizes; what
`launch_config_<kernel>` reports; both kernels on the host oracle against
NumPy; the operators in tables, or every operand stored alike where one can
have none, and a twin stored otherwise refused; `off`; and a kernel of one
form at every batch the same text with the option either way.  CPU only."""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import json
import lzma
import re
import subprocess
from pathlib import Path

import pytest

import test_form_choices as tfc
import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
from harness import syntax
from harness.element_group import every
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators import element_group as eg
from tensorforge.generators import generator as generator_module
from tensorforge.generators.generator import Generator
from test_form_choices import lookups                          # noqa: F401

FIXTURE = (Path(__file__).resolve().parent / 'fixtures' / 'seissol'
           / 'bernsteinkernels.json.xz')

#: The configuration SeisSol's production runs build with (Palu): `auto`'s
#: layout, programmatic dependent launch.  Each form in one function: which of
#: two a batch gets (`Options.ceiling_dispatch`) is asked behind the choice of
#: the form.
PALU = (('multi_element', 'auto'), ('programmatic_launch', True),
        ('ceiling_dispatch', 'off'))

CORRECTOR, FLUX = 'gpu_faceCorrectors', 'gpu_nodalFlux[0]'

#: The nodal branch's kernels in the Bernstein basis at o6 in F32 on GB200:
#: (kernel, system, the rounds of the per-element kernel it runs up to) -- the
#: predictor in the slot form by the phases by data flow
#: (`test_bernstein_predictor`).  The elastic nodalFlux runs per element at
#: every batch, the elastic corrector in the slot form.
ROWS = [(CORRECTOR, 'acoustic', 1), (FLUX, 'acoustic', 2),
        ('gpu_derivative', 'acoustic', 1)]
ROW_IDS = [f'{k[4:]}-{s}' for k, s, _ in ROWS]


@functools.lru_cache(maxsize=None)
def _fixture() -> dict:
    return json.loads(lzma.decompress(FIXTURE.read_bytes()))['descriptions']


def _read(kernel, system, order=6, precision='s'):
    """A kernel of the Bernstein fixture, or else SeisSol's of the store."""
    name = f'{kernel}/{system}-o{order}-{precision}'
    if name not in _fixture():
        return tfc._kernel(kernel, order, precision, system)
    return DescriptionReader(None, {}).read(copy.deepcopy(
        _fixture()[name]))[0]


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


def _definition(text, head):
    """The definition of the function whose text starts with `head`."""
    at = re.search(re.escape(head) + r'\([^;{]*\)\s*\{', text)
    assert at is not None, f'no definition of {head}'
    depth = 0
    for i in range(at.end() - 1, len(text)):
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        if depth == 0:
            return text[at.start():i + 1]
    raise AssertionError(f'{head}: no end')


#: What the launcher's host side asks of the CUDA runtime, answered for a
#: device of `multiprocessors`, each holding `blocks` of any kernel at once;
#: and, for every count of the command line, whether `launch_config_NAME`
#: reports the per-element kernel's launch.
HOST_SIDE = r'''
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#define CHECK_ERR
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a, unsigned b, unsigned c) : x(a), y(b), z(c) {}
};
enum { cudaDevAttrMultiProcessorCount,
       cudaFuncAttributeMaxDynamicSharedMemorySize };
static int multiprocessors, blocks;
static bool taken;
static void cudaGetDevice(int *device) { *device = 0; }
static void cudaDeviceGetAttribute(int *value, int, int) {
  *value = multiprocessors;
}
static void cudaFuncSetAttribute(void (*)(), int, std::size_t) {}
static void cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *held, void (*)(), unsigned, std::size_t) { *held = blocks; }
static void kernel_NAME() {}
static void kernel_NAME_element() {}
TYPES
ELEMENT
BELOW
#define launch_config_NAME_element(...) \
  (taken = true, launch_config_NAME_element(__VA_ARGS__))
FORM
int main(int argc, char **argv) {
  (void)kernel_NAME;
  multiprocessors = std::atoi(argv[1]);
  blocks = std::atoi(argv[2]);
  for (int i = 3; i < argc; ++i) {
    taken = false;
    launch_config_NAME(std::strtoull(argv[i], nullptr, 10), nullptr);
    std::printf("%d\n", taken);
  }
}
'''


@pytest.fixture(scope='module')
def host_side(tmp_path_factory):
    """`(kernel, system, options)` to `(multiprocessors, blocks, counts)` to
    whether the launcher takes the per-element kernel at each count: the
    launcher's own functions compiled into `HOST_SIDE`, once a kernel."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    programs = {}

    def of(kernel, system, options=PALU):
        key = (kernel, system, options)
        if key not in programs:
            gen = _built(kernel, system, options=options)
            text, name = gen.get_launcher(), _name(gen)
            config = 'tensorforge::LaunchConfig launch_config_'
            types = text.index('#ifndef TENSORFORGE_LAUNCH_TYPES')
            source = HOST_SIDE
            for part, own in (
                    ('TYPES', text[types:text.index('#endif', types) + 6]),
                    ('ELEMENT', _definition(text, f'{config}{name}_element')),
                    ('BELOW', _definition(
                        text, f'static std::size_t dispatch_below_{name}')),
                    ('FORM', _definition(text, f'{config}{name}'))):
                source = source.replace(f'\n{part}\n', f'\n{own}\n')
            where = tmp_path_factory.mktemp('host_side')
            (where / 'host.cpp').write_text(source.replace('NAME', name))
            built = subprocess.run(
                [syntax.compiler(), '-std=c++17', str(where / 'host.cpp'),
                 '-o', str(where / 'host')],
                capture_output=True, text=True, timeout=120)
            assert built.returncode == 0, built.stderr
            programs[key] = where / 'host'

        def taken(multiprocessors, blocks, counts):
            ran = subprocess.run(
                [str(programs[key]), str(multiprocessors), str(blocks),
                 *map(str, counts)],
                capture_output=True, text=True, timeout=60)
            assert ran.returncode == 0, ran.stderr
            return [line == '1' for line in ran.stdout.split()]
        return taken
    return of


# -- which sections the rows name -------------------------------------------- #

def _rounds(section, precision='s', arch='sm_100a'):
    """The rounds the slot form of `section` is dispatched by, or None for
    the form at every batch."""
    row = eg.dispatch_choice(section, _context(arch, precision), 'slots')
    return None if row is None else row.rounds


@pytest.mark.parametrize('kernel,system,rounds', ROWS, ids=ROW_IDS)
def test_the_rows_name_the_measured_sections(kernel, system, rounds):
    """The corrector, nodalFlux and the predictor at o6 in F32 on GB200, in
    the slot form `auto` takes them in."""
    assert _rounds(_section(_read(kernel, system))) == rounds
    assert eg.plan_form(eg.plan(_read(kernel, system), _context(
        multi_element='auto'))) == 'slots'


def test_gh200_s_own_forms():
    """The acoustic corrector at o6 by one round on GH200 as on GB200, and
    the Bernstein predictor in the slot form too; the acoustic nodalFlux,
    whose slot form ran slower there, per element."""
    for (kernel, system, _), form in zip(ROWS, ('slots', 'element',
                                                'slots')):
        assert eg.plan_form(eg.plan(_read(kernel, system), _context(
            'sm_90a', multi_element='auto'))) == form, (kernel, system)
    assert _rounds(_section(_read(CORRECTOR, 'acoustic')), arch='sm_90a') == 1


#: SeisSol's kernels of its master, by kernel, order and precision: the rounds
#: elastic and acoustic on GB200, then on GH200, None the form at every batch
#: -- or the per-element kernel at every one, where `FORM_CHOICES` says so: on
#: GH200 most fluxes of one face from o6 on.  `Pre`, the fluxes premultiplied
#: (`test_form_choices._master`), the others the store's -- localFlux in the
#: place of neighboringFlux in two factors, whose signature it has.
MASTER = {
    ('gpu_volume', '', 4, 's'): ((None, 1), (None, None)),
    ('gpu_volume', '', 4, 'd'): ((None, 1), (None, None)),
    ('gpu_volume', '', 6, 'd'): ((1, 1), (1, 1)),
    ('gpu_volume', '', 6, 's'): ((None, 1), (None, 1)),
    ('gpu_volume', '', 8, 's'): ((1, 1), (1, 1)),
    ('gpu_volume', '', 5, 'd'): ((None, 1), (None, None)),
    ('gpu_volume', '', 8, 'd'): ((1, 1), (1, 1)),
    ('gpu_derivative', '', 4, 's'): ((None, None), (None, None)),
    ('gpu_derivative', '', 5, 'd'): ((None, None), (None, None)),
    ('gpu_derivative', '', 6, 'd'): ((None, 1), (None, 1)),
    ('gpu_derivative', '', 8, 'd'): ((None, 1), (None, 1)),
    ('gpu_localFluxAll', '', 4, 's'): ((None, None), (None, None)),
    ('gpu_localFluxAll', '', 6, 'd'): ((None, None), (None, 1)),
    ('gpu_localFluxAll', '', 8, 's'): ((1, 1), (1, 2)),
    ('gpu_localFluxAll', 'Pre', 5, 's'): ((None, None), (None, None)),
    ('gpu_localFluxAll', 'Pre', 5, 'd'): ((None, None), (None, None)),
    ('gpu_localFluxAll', 'Pre', 6, 's'): ((1, 1), (1, 1)),
    ('gpu_localFluxAll', 'Pre', 7, 's'): ((1, 2), (1, 1)),
    ('gpu_localFluxAll', 'Pre', 8, 's'): ((1, 2), (1, 2)),
    ('gpu_localFluxAll', 'Pre', 8, 'd'): ((1, 2), (1, 2)),
    ('gpu_localFlux[0]', '', 5, 's'): ((None, None), (None, None)),
    ('gpu_localFlux[0]', '', 5, 'd'): ((None, None), (None, None)),
    ('gpu_localFlux[0]', '', 6, 's'): ((None, 1), (4, None)),
    ('gpu_localFlux[0]', '', 6, 'd'): ((1, 1), (None, None)),
    ('gpu_localFlux[0]', '', 7, 's'): ((None, 1), (None, None)),
    ('gpu_localFlux[0]', '', 8, 's'): ((None, 1), (None, None)),
    ('gpu_localFlux[0]', '', 8, 'd'): ((2, 2), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 4, 's'): ((None, None), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 4, 'd'): ((1, 1), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 5, 's'): ((1, 1), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 6, 's'): ((2, 2), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 7, 's'): ((2, 2), (None, 12)),
    ('gpu_neighboringFlux[0]', 'Pre', 7, 'd'): ((2, 2), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 8, 's'): ((2, 2), (None, None)),
    ('gpu_neighboringFlux[0]', 'Pre', 8, 'd'): ((2, 2), (None, None))}

#: nodalFlux where its dispatch rows part GB200's least orders, by order and
#: precision: the rounds elastic and acoustic there.
NODAL = {(2, 's'): (None, None), (2, 'd'): (None, None),
         (3, 's'): (None, None), (3, 'd'): (1, 1), (4, 's'): (None, None),
         (5, 's'): (1, 1)}


def _seissol(kernel, pre, order, precision, system):
    build = tfc._master if pre else tfc._kernel
    return build(kernel, order, precision, system)


@pytest.mark.parametrize('arch', ['sm_100a', 'sm_90a'])
@pytest.mark.parametrize('kernel,pre,order,precision', MASTER,
                         ids=[f'{k[4:]}{pre}-o{o}{p}'
                              for k, pre, o, p in MASTER])
def test_seissols_kernels_run_per_element_up_to_their_rounds(
        kernel, pre, order, precision, arch):
    assert tuple(_rounds(_section(_seissol(kernel, pre, order, precision,
                                           system)), precision, arch)
                 for system in ('elastic', 'acoustic')
                 ) == MASTER[kernel, pre, order, precision][arch == 'sm_90a']


def test_nodalflux_of_the_least_orders_takes_the_form_at_every_batch(lookups):   # noqa: F811,E501
    """Its rows the 4 to 35 values of the element: on GB200 the slot form at
    every batch at o2, and in F32 up to o4; from there on behind a round of
    the per-element kernel."""
    _, choice = lookups
    for (order, precision), rounds in NODAL.items():
        rows = order * (order + 1) * (order + 2) // 6
        dtype = Datatype.F32 if precision == 's' else Datatype.F64
        got = [choice(tfc.Section((False, 1, 1, rows, False), dtype,
                                  columns=columns), 'sm_100a')
               for columns in (9, 4)]
        assert tuple(None if row is None else row.rounds
                     for row in got) == rounds, (order, precision)


@pytest.mark.parametrize('order,precision,rounds', [
    (3, 's', None), (3, 'd', None), (4, 's', 1), (4, 'd', 1), (5, 's', 2),
    (5, 'd', 2), (6, 's', 2)])
def test_the_plasticity_s_projection_by_order(order, precision, rounds):
    """plConvertToNodal on GB200: the slot form at every batch at o3, from
    there on behind rounds of the per-element kernel -- at o6 in F64 that one
    alone (`FORM_CHOICES`)."""
    section = _section(tfc._seissol63(f'elastic-{order}-{precision}-s1',
                                      'gpu_plConvertToNodal'))
    assert _rounds(section, precision) == rounds


@pytest.mark.parametrize('kernel,order,rounds', [
    ('gpu_plConvertToNodal', 3, None), ('gpu_plConvertToNodal', 4, 1),
    ('gpu_plConvertToNodal', 6, 1),
    ('gpu_plConvertToModal', 4, None), ('gpu_plConvertToModal', 6, 1)])
def test_the_plasticity_s_projections_on_gh200(kernel, order, rounds):
    """In F32 the slot form at every batch at the least orders, behind a
    round of the per-element kernel from o4 and from o5 on."""
    section = _section(tfc._seissol63(f'elastic-{order}-s-s1', kernel))
    assert _rounds(section, arch='sm_90a') == rounds


def test_the_standard_corrector_takes_the_rows_of_its_kind():
    """No feature of a section parts the nodal branch's standard corrector
    from the Bernstein one: the same kind, rows and columns, the same rows of
    the table -- a round at o6 and none at o4, but for the elastic one in F32,
    which has none at either."""
    for order, precision in itertools.product((4, 6), 'sd'):
        for arch in ('sm_100a', 'sm_90a'):
            got = tuple(_rounds(corrector._section(corrector._description(
                system, order, precision)), precision, arch)
                for system in ('elastic', 'acoustic'))
            one = 1 if order == 6 else None
            elastic = None if precision == 's' else one
            assert got == (elastic, one), (order, precision, arch)


def test_localfluxall_of_the_corrector_s_signature_takes_its_own_row():
    """SeisSol's localFluxAll at o8 has the corrector's signature, four
    mixing and eight operator products over 120 rows, and its columns -- but
    no copy into an intermediate and no operator stored sparse: not a
    section only the lanes forms take, on GH200 two rounds where the
    corrector gets one."""
    flux = _section(tfc._kernel('gpu_localFluxAll', 8, 's', 'acoustic'))
    lift = corrector._section(corrector._description('acoustic', 8, 's'))
    assert eg.slot_signature(flux) == eg.slot_signature(lift) == (
        False, 4, 8, 120, False)
    assert eg.lanes_only(flux) is None and eg.lanes_only(lift) is not None
    assert [_rounds(s, arch='sm_90a') for s in (flux, lift)] == [2, 1]


def test_the_rows_hold_on_cuda_gh200_s_where_nothing_was_measured():
    """GB200's rows on GB200, GH200's on GH200 and on every other NVIDIA
    target, each at its element types, and those measured with whole lines
    where the form writes them; none under HIP."""
    section = corrector._section(corrector._description('acoustic', 8, 's'))
    amd = _context('gfx942', backend='hip')
    assert eg.dispatch_choice(section, amd) is None
    assert eg.dispatch_rows(amd) == ()
    gh200 = eg.dispatch_choice(section, _context('sm_90a'))
    assert gh200.rounds == 1
    for arch in ('sm_80', 'sm_86', 'sm_120'):
        assert eg.dispatch_choice(section, _context(arch)) is gh200
    for arch, own in (('sm_100a', 'sm_100'), ('sm_90a', 'sm_90'),
                      ('sm_80', 'sm_90'), ('sm_120', 'sm_90')):
        for precision, dtype in (('s', Datatype.F32), ('d', Datatype.F64)):
            assert eg.dispatch_rows(_context(arch, precision)) == tuple(
                row for row in eg.DISPATCH_CHOICES
                if dtype in row.dtypes and own in row.archs
                and (arch == 'sm_90a' or not row.lines))


#: Any section at all, on GH200 too: what `STATED` leaves.
ANY = eg.DispatchChoice((None,) * 5, (Datatype.F32, Datatype.F64),
                        ('sm_100', 'sm_90'), 'slots', 5, 'any')
#: A row that states every key.
STATED = eg.DispatchChoice((False, 1, None, None, False), (Datatype.F32,),
                           ('sm_100',), 'slots', 3, 'stated', columns=(2, 4),
                           rows=56)


def test_a_row_holds_for_what_it_states(monkeypatch, lookups):   # noqa: F811
    """Of a section's signature the parts a row states, its columns from
    their least to their most, its rows up to the row's, its element type and
    the architecture: a section past one of them takes a later row.  On a
    target that was not measured the row that names it, then GH200's."""
    _, choice = lookups
    monkeypatch.setattr(every, 'DISPATCH_CHOICES', (STATED, ANY))
    here = tfc.Section((False, 1, 1, 56, False), columns=4)
    assert choice(here, 'sm_100a') is STATED
    for keys in ({'signature': (False, 1, 7, 20, False)}, {'columns': 2}):
        assert choice(dataclasses.replace(here, **keys),
                      'sm_100a') is STATED, keys
    for keys in ({'signature': (True, 1, 1, 56, False)},
                 {'signature': (False, 2, 1, 56, False)},
                 {'signature': (False, 1, 1, 57, False)},
                 {'signature': (False, 1, 1, 56, True)},
                 {'columns': 1}, {'columns': 5}, {'dtype': Datatype.F64}):
        assert choice(dataclasses.replace(here, **keys),
                      'sm_100a') is ANY, keys
    assert choice(here, 'sm_90a') is ANY
    assert choice(here, 'sm_86') is ANY
    own = dataclasses.replace(ANY, archs=('sm_86',))
    monkeypatch.setattr(every, 'DISPATCH_CHOICES', (STATED, ANY, own))
    assert choice(here, 'sm_86') is own and choice(here, 'sm_80') is ANY


def test_a_row_of_no_rounds_is_the_form_at_every_batch(
        monkeypatch, lookups):                                   # noqa: F811
    """`rounds` 0: no second kernel, and no later row's either."""
    _, choice = lookups
    monkeypatch.setattr(every, 'DISPATCH_CHOICES', (
        dataclasses.replace(STATED, rounds=0), ANY))
    here = tfc.Section((False, 1, 1, 56, False), columns=4)
    assert choice(here, 'sm_100a') is None
    assert choice(dataclasses.replace(here, columns=5), 'sm_100a') is ANY


def test_no_dispatch_row_hides_behind_the_earlier_ones(
        monkeypatch, lookups):                                   # noqa: F811
    """Each row is the first that matches some section: of the values it
    states, and any of the parts it leaves."""
    _, choice = lookups
    table = tuple(dataclasses.replace(row, rounds=at + 1)
                  for at, row in enumerate(eg.DISPATCH_CHOICES))
    monkeypatch.setattr(every, 'DISPATCH_CHOICES', table)
    some = ((False, True), (0, 7), (1, 99), (4, 10, 20, 35, 56, 84, 120),
            (False, True))
    for row in table:
        signatures = itertools.product(*(
            free if stated is None else (stated,)
            for stated, free in zip(row.signature, some)))
        assert any(choice(tfc.Section(signature, dtype, columns=columns),
                          f'{row.archs[0]}a') is row
                   for signature in signatures for dtype in row.dtypes
                   for columns in (4, 9, 15)), row.why


# -- the two kernels and the launcher ----------------------------------------- #

def test_auto_builds_both_kernels_in_one_launcher():
    """The slot form, then the per-element kernel under the form's name and
    `_element`; the header the form's alone; the record of both."""
    gen = _built(CORRECTOR, 'acoustic')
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
    assert info['rounds'] == 1 and info['small'] == 'element'
    assert info['launch'] == twin._launch.to_dict()
    assert f'// form_dispatch: the per-element kernel {name}_element (' in kernel
    assert (') up to 1 round of what the device holds of it, the slot form '
            'past that (LANES_ONLY_CHOICES: ') in kernel


@pytest.mark.parametrize('kernel,pre,order,precision,system', [
    ('gpu_volume', '', 4, 's', 'acoustic'),
    ('gpu_derivative', '', 6, 'd', 'acoustic'),
    ('gpu_localFluxAll', 'Pre', 6, 's', 'acoustic'),
    ('gpu_neighboringFlux[0]', 'Pre', 4, 'd', 'elastic')],
    ids=['volume', 'derivative', 'localFluxAll', 'neighboringFlux'])
def test_seissols_own_kernels_get_their_per_element_kernel(
        kernel, pre, order, precision, system):
    """Built, each kind of kernel of the master stores its operands alike in
    both forms: the per-element kernel stands beside the slot form."""
    gen = me._generate(_seissol(kernel, pre, order, precision, system),
                       _context(precision=precision, **dict(PALU)))
    built = gen.built
    assert eg.plan_form(built._element_group) == 'slots'
    assert built._small is not None, built._small_refused
    assert gen.get_kernel().count('__global__') == 2


def test_the_launcher_and_its_report_take_the_same_test():
    """`launcher_<kernel>` hands the batch over, and `launch_config_<kernel>`
    reports it, below what `dispatch_below_<kernel>` answers."""
    gen = _built(CORRECTOR, 'acoustic')
    name, launcher = _name(gen), gen.get_launcher()
    test = re.escape(f'if (numElements0 < dispatch_below_{name}()) {{')
    assert re.search(test + rf'\s*launcher_{name}_element\(', launcher)
    assert re.search(test + rf'\s*return launch_config_{name}_element\(',
                     launcher)


#: Devices: multiprocessors, and the blocks each holds of a kernel at once.
DEVICES = [(152, 2), (132, 2), (70, 1)]

#: The caller's options besides PALU that store every operand of the
#: per-element kernel as the form does already.
BARE = PALU + (('pack_operands', 'off'), ('prepare_operands', False))


@pytest.mark.parametrize('options', [PALU, BARE], ids=['palu', 'bare'])
@pytest.mark.parametrize('kernel,system,rounds', ROWS, ids=ROW_IDS)
def test_the_per_element_kernel_takes_its_rounds_and_the_form_the_rest(
        host_side, kernel, system, rounds, options):
    """Up to the last element of the row's last round of the per-element
    kernel -- as many as the device holds of it, asked of the runtime -- the
    launch is that kernel's, and from the next element on the form's: with
    the caller's options as SeisSol's runs give them, and with the operands'
    packing and interleave asked off besides."""
    twin = _built(kernel, system, options=options).built._small
    taken = host_side(kernel, system, options)
    for multiprocessors, blocks in DEVICES:
        held = multiprocessors * blocks * twin._launch.mults_per_block
        assert taken(multiprocessors, blocks, (
            1, rounds * held, rounds * held + 1, 100 * rounds * held)) == [
                True, True, False, False], (multiprocessors, blocks)


def test_a_per_element_kernel_whose_grid_covers_the_batch_is_refused():
    """One round over any batch (`one_round_grid`): its grid says nothing of
    what the device holds, which the row's rounds are of."""
    gen = me._generate(_read(CORRECTOR, 'acoustic'),
                       _context(**dict(PALU), one_round_grid=True))
    assert gen.built._small is None
    assert (gen.kernel_info()['dispatch']['refused']
            == 'the per-element kernel\'s grid')


def test_a_programmatic_launch_launches_both_kernels_so():
    """Both kernels built under the caller's programmatic launch: each waits
    for the grid ahead of it, each launcher launches its kernel as that
    grid's dependent."""
    gen = _built(CORRECTOR, 'acoustic')
    kernel, launcher = gen.get_kernel(), gen.get_launcher()
    assert kernel.count('tensorforge::gridDependencyWait();') == 2
    assert launcher.count('tensorforge::launchProgrammatic(') == 2
    assert '<<<' not in launcher


def _lift(built):
    """The corrector's lift as `built` stores it."""
    return next(t for t, _ in built._stored_operands().values()
                if t.alias == 'traceLift(0)')


@pytest.mark.usefixtures('per_element')
def test_the_per_element_kernel_has_tables_of_its_own_for_the_operators():
    """Built with nothing but the caller's options and per element: the slot
    form takes the operators' nonzeros as literals and stores none in an
    order of its own, and the host fills one buffer per operand; the
    per-element kernel packs the lift (`traceLift`) as it does built alone,
    and reads it from a table of the file, whatever the caller passes."""
    gen = _built(CORRECTOR, 'acoustic')
    form, twin = gen.built, gen.built._small
    asked = twin._context.get_asked_options().asked()
    assert asked['multi_element'] == 'off'
    assert asked['programmatic_launch'] is True
    assert not {'pack_operands', 'prepare_operands'} & set(asked)
    alone = _built(CORRECTOR, 'acoustic',
                   options=(('programmatic_launch', True),)).built
    assert _lift(form).storage_order is None
    assert _lift(alone).storage_order is not None
    assert _lift(twin).storage_order == _lift(alone).storage_order
    kernel = gen.get_kernel()
    assert (f'// form_dispatch: the per-element kernel {_name(gen)}_element '
            f'(multi_element=off: with tables of its own for the operators) '
            f'up to 1 round of ') in kernel
    body = kernel[kernel.index(f'kernel_{_name(gen)}_element('):]
    lifts = [twin._own_tables[id(t)]
             for t, _ in twin._stored_operands().values()
             if t.alias.startswith('traceLift(')]
    assert len(lifts) == 4
    for name in lifts:
        assert re.search(rf'\*const \w+ = {name};', body)
        assert re.search(rf'\b{name}\[\d+\] = \{{', kernel)


@pytest.mark.usefixtures('per_element')
def test_a_table_nobody_reads_is_not_in_the_file():
    """The per-element corrector has the few numbers of `traceReflection` in
    its statements: no table for them, and each of the others read."""
    gen = _built(CORRECTOR, 'acoustic')
    twin, kernel = gen.built._small, gen.get_kernel()
    spare, = (twin._own_names[id(t)]
              for t, _ in twin._stored_operands().values()
              if t.alias == 'traceReflection')
    assert spare not in kernel
    tables = re.findall(r'\b(tf_op_\w+)\[\d+\] = \{', kernel)
    assert len(tables) == 4
    for name in tables:
        assert re.search(rf'= {name};', kernel)


def _without_tables(monkeypatch):
    """The corrector with an operator no table can hold."""
    monkeypatch.setattr(generator_module, '_tabled',
                        lambda tensor: tensor.alias != 'traceLift(0)')
    return me._generate(_read(CORRECTOR, 'acoustic'), _context(**dict(PALU)))


def test_without_a_table_every_operand_is_stored_as_the_form_stores_it(
        monkeypatch):
    """The packing and the operators' interleave off, no table at all."""
    gen = _without_tables(monkeypatch)
    twin = gen.built._small
    asked = twin._context.get_asked_options().asked()
    assert all(asked[k] == v
               for k, v in generator_module.ELEMENT_STORED.items())
    assert _lift(twin).storage_order is None and not twin._own_tables
    assert (f'{_name(gen)}_element (multi_element=off, pack_operands=off, '
            f'prepare_operands=0: every operand as this kernel stores it) up '
            f'to 1 round of ') in gen.get_kernel()


def test_a_per_element_kernel_stored_otherwise_is_refused(monkeypatch):
    """Built with the packing on and no tables, the per-element kernel stores
    the lift packed where the form does not: no dispatch, and why on
    record."""
    monkeypatch.setattr(generator_module, 'ELEMENT_STORED',
                        generator_module.ELEMENT_OPTIONS)
    gen = _without_tables(monkeypatch)
    assert gen.built._small is None
    info = gen.kernel_info()['dispatch']
    assert info['rounds'] == 1 and info['refused'].startswith(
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

@pytest.mark.oracle
@pytest.mark.parametrize('kernel', [CORRECTOR, FLUX], ids=['corrector', 'flux'])
def test_both_kernels_against_numpy_on_the_oracle(kernel):
    """The form and the per-element kernel of one launcher, each on the
    oracle from one memory, every output the description writes against
    NumPy and against each other, the cells it writes.  The form as `off`
    builds it, its kernel alone in its file: the same kernel
    (`test_off_builds_the_form_alone_and_the_same_form`)."""
    import numpy as np
    system = 'acoustic'
    twin = _built(kernel, system).built._small
    form = _built(kernel, system, options=PALU + (('form_dispatch', 'off'),))
    count = form.built._element_group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(form, count)
    t_tensors, t_inputs, t_scalars, t_after = me._on_the_oracle(twin, count)
    assert sorted(inputs) == sorted(t_inputs) and scalars == t_scalars
    assert all(np.array_equal(inputs[a], t_inputs[a]) for a in inputs)
    descrs = _read(kernel, system)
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
    on = _built(CORRECTOR, 'acoustic')
    off = _built(CORRECTOR, 'acoustic',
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


#: Kernels of one form at every batch, under `auto` -- the elastic nodalFlux
#: in F64 and GH200's predictor per element, the elastic volume and corrector,
#: whose rows give the slot form every batch: the same text with the dispatch
#: on and off.
WITHOUT = [(FLUX, 'elastic', 6, 'd', 'sm_100a'),
           ('gpu_derivative', 'elastic', 6, 'd', 'sm_90a'),
           ('gpu_volume', 'elastic', 4, 's', 'sm_100a'),
           (CORRECTOR, 'elastic', 6, 's', 'sm_86')]


@pytest.mark.parametrize('kernel,system,order,precision,arch', WITHOUT,
                         ids=[f'{k[4:]}-{s}-o{o}{p}-{a}'
                              for k, s, o, p, a in WITHOUT])
def test_a_kernel_of_one_form_is_the_same_either_way(kernel, system, order,
                                                      precision, arch):
    on = _built(kernel, system, order, precision, arch)
    off = _built(kernel, system, order, precision, arch,
                 options=PALU + (('form_dispatch', 'off'),))
    assert on.built._dispatch_row is None and on.built._small is None
    assert _name(on) == _name(off)
    assert on.get_kernel() == off.get_kernel()
    assert on.get_launcher() == off.get_launcher()
    assert on.get_header() == off.get_header()

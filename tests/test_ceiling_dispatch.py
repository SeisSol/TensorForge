# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.ceiling_dispatch`: a kernel's body written a second time under
launch bounds that leave a thread fewer registers, and the launcher that takes
the second function for large batches.

Checked: the registers a number of blocks leaves a thread and the number a
body's need asks for (`generators.ceiling`); which of SeisSol's kernels get a
second function and what its bounds say, on three GPUs, per element and in the
slot form, and what a chained section gets whose code is longer than the
instruction cache; the second function the first one to the letter but for its
name and its bounds, and the first one the text it has without the option; the
launcher, compiled against a stand-in for the runtime, on devices of several
sizes: the second function where the device needs fewer rounds of it, and the
first for every batch where the compiler spilled for the second or an SM holds
no more of its blocks; what keeps a kernel to one function; and both functions
on the host oracle against NumPy.  CPU only."""

from __future__ import annotations

import functools
import re
import subprocess
import warnings
from types import SimpleNamespace

import pytest

import seissol_suite
from harness import syntax
from harness.subject import Subject
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.options import parse_ceiling_dispatch
from tensorforge.generators import ceiling
from tensorforge.reference import kernel_eval

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

#: The kernels: (kernel, order, architecture) of SeisSol's elastic ones in
#: single precision, and the blocks an SM and the registers a thread of the
#: second function, None where there is none: on sm_86 it was measured to
#: lose.
KERNELS = {
    ('gpu_plConvertToModal', 4, 'sm_100a'): (5, 96),
    ('gpu_neighboringFlux[0]', 4, 'sm_100a'): (4, 128),
    ('gpu_volume', 4, 'sm_100a'): (4, 128),
    ('gpu_derivative', 4, 'sm_100a'): (3, 168),
    ('gpu_volume', 4, 'sm_86'): None,
    ('gpu_neighboringFlux[0]', 6, 'sm_90a'): (4, 128),
    ('gpu_derivative', 4, 'sm_90a'): (3, 168),
}
IDS = [f'{k[4:]}-o{o}-{a}' for k, o, a in KERNELS]

VOLUME = ('gpu_volume', 4, 'sm_100a')

#: The slot form by itself, and two kernels it writes a second function for:
#: on GB200 the elastic flux over an element's own faces in double precision,
#: on GH200 a volume kernel in single precision.
SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots',
         'form_dispatch': 'off'}
SLOT_FLUX = ('gpu_localFluxAll', 4, 'sm_100a', 'd')
SLOT_VOLUME = ('gpu_volume', 7, 'sm_90a')


@functools.lru_cache(maxsize=None)
def _subject(kernel, order, precision='s'):
    return Subject(
        seissol_suite.description('seissol63/cuda',
                                  f'elastic-{order}-{precision}-s1', kernel),
        Datatype.F64 if precision == 'd' else Datatype.F32)


@functools.lru_cache(maxsize=None)
def _built(kernel=VOLUME, backend='cuda', **options):
    """The kernel generated with `options` -- cached: the tests only read
    it."""
    name, order, arch, *precision = kernel
    options.setdefault('ceiling_dispatch', 'auto')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _subject(name, order, *precision).build(arch, backend,
                                                       **options)


def _function(text, name):
    """`(launch bounds, parameters, body)` of the kernel `name`."""
    at = re.search(r'__launch_bounds__\((?P<bounds>[^)]*)\)\s*'
                   + re.escape(name) + r'\((?P<params>[^{]*)\)\s*\{', text)
    assert at is not None, f'no {name}'
    depth = 0
    for i in range(at.end() - 1, len(text)):
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        if depth == 0:
            return at.group('bounds'), at.group('params'), text[at.end():i]
    raise AssertionError(f'{name}: no end')


def _lines(body):
    """The body's lines without its comments and the namespace they are read
    in."""
    return [line for line in body.splitlines()
            if line.strip() and not line.strip().startswith('//')
            and line.strip() != 'using namespace tensorforge::literals;']


def _names(gen):
    name = f'kernel_{gen.get_base_name()}'
    return name, f'{name}_large'


# -- the rule ---------------------------------------------------------------- #

def _hardware(arch):
    return Context(arch=arch, backend='cuda', fp_type=Datatype.F32).target.hw


@pytest.mark.parametrize('arch', ['sm_80', 'sm_86', 'sm_90a', 'sm_100a',
                                  'sm_120'])
def test_the_registers_a_number_of_blocks_leaves_a_thread(arch):
    """512 registers a lane in each of the four parts, over the warps of the
    fullest part and in eights: what ptxas takes as the bound for as many
    blocks, and what a thread can name where the blocks leave more."""
    hw = _hardware(arch)
    assert [ceiling.registers(hw, 128, n) for n in range(1, 7)] == [
        255, 255, 168, 128, 96, 80]
    # two warps a block: eight blocks are four warps a part
    assert [ceiling.registers(hw, 64, n) for n in (4, 6, 8)] == [
        255, 168, 128]
    # three warps a block: four of them are three warps a part, five are 3.75
    assert [ceiling.registers(hw, 96, n) for n in (2, 4, 5)] == [
        255, 168, 128]


@pytest.mark.parametrize('need,want', [
    (83, None), (84, (5, 96)), (96, (5, 96)), (97, (4, 128)),
    (178, (4, 128)), (179, (3, 168)), (6000, (3, 168))])
def test_the_blocks_follow_the_estimate(need, want):
    """Five, four and three, the fewer the more registers a body is expected
    to need, and none for one smaller than what was measured."""
    assert ceiling.LEAST == 84
    got = ceiling.choose(_hardware('sm_100a'), 128, need)
    assert got == (None if want is None else ceiling.Ceiling(*want))


def test_the_estimate_asks_for_warps_whatever_the_block_holds():
    """Blocks of two warps, twice as many for as many registers; of eight,
    two where four warps share a part, and none for a body that wants
    three."""
    hw = _hardware('sm_100a')
    assert [ceiling.choose(hw, 64, need) for need in (90, 150, 250)] == [
        ceiling.Ceiling(10, 96), ceiling.Ceiling(8, 128),
        ceiling.Ceiling(6, 168)]
    assert [ceiling.choose(hw, 256, need) for need in (150, 250)] == [
        ceiling.Ceiling(2, 128), None]


def test_a_ceiling_makes_no_room_in_shared_memory():
    """Of a kernel whose shared memory leaves room for three blocks an SM,
    no more than three are asked for; and of two none, which is what an SM
    holds anyway."""
    hw = _hardware('sm_100a')
    assert ceiling.choose(hw, 128, 100, held=3) == ceiling.Ceiling(3, 168)
    assert ceiling.choose(hw, 128, 100, held=2) is None
    assert ceiling.choose(hw, 128, 100, held=9) == ceiling.Ceiling(4, 128)


def test_a_number_names_the_blocks_whatever_the_need():
    hw = _hardware('sm_100a')
    assert ceiling.choose(hw, 128, 250, blocks=4) == ceiling.Ceiling(4, 128)
    assert ceiling.choose(hw, 128, 10, blocks=6) == ceiling.Ceiling(6, 80)
    assert ceiling.choose(hw, 128, 10, held=4, blocks=6) == ceiling.Ceiling(
        4, 128)
    assert ceiling.choose(hw, 128, 10, blocks=2) is None


def test_the_slot_form_s_least_estimate():
    """The per-element kernels' on GB200; on GH200 more in single precision,
    and none of another element type."""
    types = Datatype.F32, Datatype.F64, Datatype.F16
    never = float('inf')
    for arch, want in (('sm_100a', [84, 84, 84]),
                       ('sm_90a', [240, never, never])):
        assert [ceiling.slot_least(_hardware(arch), kind)
                for kind in types] == want, arch
    hw = _hardware('sm_90a')
    assert ceiling.choose(hw, 128, 239, least=240) is None
    assert ceiling.choose(hw, 128, 240, least=240) == ceiling.Ceiling(3, 168)


def _statements(op, count):
    return (SimpleNamespace(op=op, attr={}.get, regions=()),) * count


def test_long_chained_code_asks_for_its_own_warps(monkeypatch):
    """The phases of a chained section whose code is longer than the
    instruction cache on GB200: four warps a part in F32 and three in F64,
    whatever the estimate says, and what each may spill.  Shorter code, code
    of other sections, other element types and other GPUs go by the estimate,
    and spill nothing."""
    monkeypatch.setattr(ceiling, 'walk_stmts', _walk)
    hw, other = _hardware('sm_100a'), _hardware('sm_90a')
    fits = int(hw.icache_size / hw.instruction_bytes / ceiling.A_STATEMENT)
    short = [_statements('fma', fits), _statements('const', fits)]
    long = [_statements('fma', fits), _statements('load', 1)]
    single, double, half = Datatype.F32, Datatype.F64, Datatype.F16
    assert ceiling.slot_rule(hw, 128, single, True, long) == dict(
        blocks=4, spill=512)
    assert ceiling.slot_rule(hw, 128, double, True, long) == dict(
        blocks=3, spill=2048)
    assert ceiling.slot_rule(hw, 64, single, True, long)['blocks'] == 8
    for gpu, kind, chained, bodies in (
            (hw, single, True, short), (hw, double, True, short),
            (hw, single, False, long), (hw, half, True, long),
            (other, single, True, long * 2)):
        assert ceiling.slot_rule(gpu, 128, kind, chained, bodies) == dict(
            least=ceiling.slot_least(gpu, kind), spill=0)
    assert ceiling.choose(hw, 128, 10, blocks=4, spill=512
                          ) == ceiling.Ceiling(4, 128, 512)


def test_the_option_takes_auto_off_or_two_blocks_and_more():
    assert [parse_ceiling_dispatch(x) for x in ('auto', ' OFF', '3', 2)] == [
        'auto', 'off', 3, 2]
    for wrong in ('1', '0', 'on'):
        with pytest.raises(ValueError):
            parse_ceiling_dispatch(wrong)


# -- the two functions ------------------------------------------------------- #

@pytest.mark.parametrize('kernel', KERNELS, ids=IDS)
def test_which_kernels_get_a_second_function(kernel):
    gen, want = _built(kernel), KERNELS[kernel]
    name, large = _names(gen)
    text = gen.get_kernel()
    assert _function(text, name)[0] == '128, 1'
    if want is None:
        assert large not in text and large not in gen.get_launcher()
        assert 'ceiling' not in gen.kernel_info()
        return
    blocks, registers = want
    assert _function(text, large)[0] == f'128, {blocks}'
    said, = (line for line in text.splitlines()
             if '// ceiling_dispatch' in line)
    assert (f'fewer rounds of it than of this function, {large}, the same '
            f'body in at most {registers} registers ') in said
    assert gen.kernel_info()['ceiling'] == dict(
        blocks=blocks, registers=registers, spill=64)


@pytest.mark.parametrize('kernel,blocks', [
    (SLOT_FLUX, 3), (('gpu_volume', 4, 'sm_100a', 'd'), 4),
    (('gpu_localFluxAll', 4, 'sm_90a', 'd'), None), (SLOT_VOLUME, 3),
    (('gpu_volume', 4, 'sm_90a'), None),
    (('gpu_localFluxAll', 4, 'sm_86', 'd'), None)],
    ids=lambda x: f'{x[0][4:]}-{x[2]}' if isinstance(x, tuple) else '')
def test_which_kernels_in_the_slot_form_get_one(kernel, blocks):
    """By the estimate, on GH200 in single precision alone, and there large
    bodies alone; and what the kernel's comment and its metadata say of it:
    none that spills more."""
    gen = _built(kernel, **SLOTS)
    name, large = _names(gen)
    text = gen.get_kernel()
    assert _function(text, name)[0] == '128, 1'
    if blocks is None:
        assert large not in text and large not in gen.get_launcher()
        return
    assert _function(text, large)[0] == f'128, {blocks}'
    said, = (line for line in text.splitlines()
             if '// ceiling_dispatch' in line)
    assert f'fewer rounds of it than of this function, {large}, ' in said
    assert gen.kernel_info()['ceiling'] == dict(
        blocks=blocks, registers={3: 168, 4: 128}[blocks], spill=0)


@pytest.mark.parametrize('precision,blocks,spill', [('s', 4, 512),
                                                    ('d', 3, 2048)])
def test_a_long_predictor_s_second_function(precision, blocks, spill,
                                            monkeypatch):
    """What the rule says of it reaches the launch bounds, the launcher and
    the metadata; a kernel of one phase keeps its own, however long."""
    monkeypatch.setattr(ceiling, 'A_STATEMENT', 100.0)

    def build(kernel):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return _subject(kernel, 4, precision).build(
                'sm_100a', 'cuda', ceiling_dispatch='auto', **SLOTS)
    gen = build('gpu_derivative')
    text, (_, large) = gen.get_kernel(), _names(gen)
    assert _function(text, large)[0] == f'128, {blocks}'
    assert f'spills no more than {spill} B a thread' in text
    assert f'localLarge <= local + {spill}' in gen.get_launcher()
    assert gen.kernel_info()['ceiling']['spill'] == spill
    assert build('gpu_volume').kernel_info()['ceiling']['spill'] == 0


@pytest.mark.parametrize('kernel,options', [(VOLUME, {}), (SLOT_FLUX, SLOTS)],
                         ids=['element', 'slots'])
def test_the_second_function_is_the_first_one_to_the_letter(kernel, options):
    gen = _built(kernel, **options)
    text = gen.get_kernel()
    (_, params, body), (_, own_params, own) = (
        _function(text, name) for name in _names(gen))
    assert params == own_params
    assert len(_lines(body)) > 100
    assert _lines(body) == _lines(own)


def test_the_first_function_is_the_one_without_the_option():
    """The second one comes behind it: up to there the file is the one of a
    kernel that has no other, but for the name, which is made of the options
    too, and what the comment and the metadata say of the second."""
    gen, alone = _built(), _built(ceiling_dispatch='off')
    assert _names(alone)[1] not in alone.get_kernel() + alone.get_launcher()
    both, one = (x.get_kernel().replace(x.get_base_name(), 'NAME').rstrip()
                 .split('\n') for x in (gen, alone))
    both = [re.sub(r'"ceiling":\{[^}]*\},', '', line) for line in both
            if '// ceiling_dispatch' not in line]
    assert len(both) > 1.5 * len(one)
    assert both[:len(one)] == one


def test_a_number_asks_for_as_many_blocks():
    """Where `auto` takes more, and where it takes none, for the
    architecture."""
    for kernel in (VOLUME, ('gpu_volume', 4, 'sm_86')):
        gen = _built(kernel, ceiling_dispatch=3)
        assert _function(gen.get_kernel(), _names(gen)[1])[0] == '128, 3'


# -- the launcher ------------------------------------------------------------ #

#: What the launcher asks of the CUDA runtime, answered for a device of
#: `multiprocessors`, each holding `held[0]` blocks of the kernel and `held[1]`
#: of its second function at once, a thread of which takes `local` bytes of
#: local memory; and, for every count of the command line, which function the
#: launcher launches over how many blocks.  An SM holds no block of a kernel
#: that was not allowed the shared memory it is asked about, as CUDA has it
#: past 48 KB.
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
using cudaStream_t = int *;
struct cudaFuncAttributes { std::size_t localSizeBytes; };
enum { cudaDevAttrMultiProcessorCount,
       cudaFuncAttributeMaxDynamicSharedMemorySize };
static int multiprocessors, held[2];
static std::size_t local[2], allowed[2];
static void NAME() {}
static void NAME_large() { std::abort(); }
static int which(void (*kernel)()) { return kernel == NAME_large; }
static void cudaGetDevice(int *device) { *device = 0; }
static void cudaDeviceGetAttribute(int *value, int, int) {
  *value = multiprocessors;
}
static void cudaFuncSetAttribute(void (*kernel)(), int, std::size_t bytes) {
  allowed[which(kernel)] = bytes;
}
static void cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *blocks, void (*kernel)(), unsigned, std::size_t bytes) {
  *blocks = allowed[which(kernel)] == bytes ? held[which(kernel)] : 0;
}
static void cudaFuncGetAttributes(cudaFuncAttributes *attributes,
                                  void (*kernel)()) {
  attributes->localSizeBytes = local[which(kernel)];
}
namespace tensorforge {
template <typename... Arguments>
void launchProgrammatic(void (*kernel)(), dim3 grid, dim3, std::size_t,
                        cudaStream_t, Arguments...) {
  std::printf("%d %u\n", which(kernel), grid.x);
}
}
LAUNCHER
int main(int argc, char **argv) {
  multiprocessors = std::atoi(argv[1]);
  for (int i = 0; i < 2; ++i) {
    held[i] = std::atoi(argv[2 + i]);
    local[i] = std::atoi(argv[4 + i]);
  }
  for (int i = 6; i < argc; ++i) {
    const std::size_t count = std::strtoull(argv[i], nullptr, 10);
    CALL;
  }
}
'''


def _launches(gen, where):
    """`(multiprocessors, blocks an SM of the first and of the second
    function, bytes of local memory of each, counts)` to `(whether the second
    one is launched, the grid)` at each count, by `gen`'s launcher."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    text, (name, _) = gen.get_launcher(), _names(gen)
    launcher = 'launcher_' + name.removeprefix('kernel_')
    params = re.search(rf'void {launcher}\(([^)]*)\)', text).group(1)
    call = ', '.join('count' if p.split()[-1] == 'numElements0' else '{}'
                     for p in params.split(','))
    (where / 'host.cpp').write_text(
        HOST_SIDE.replace('LAUNCHER', text).replace(
            'CALL', f'{launcher}({call})').replace('NAME', name))
    built = subprocess.run(
        [syntax.compiler(), '-std=c++17', str(where / 'host.cpp'), '-o',
         str(where / 'host')], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr

    def of(multiprocessors, held, local, counts):
        ran = subprocess.run(
            [str(where / 'host'), *map(str, (multiprocessors, *held, *local,
                                             *counts))],
            capture_output=True, text=True, timeout=60)
        assert ran.returncode == 0, ran.stderr
        return [tuple(map(int, line.split()))
                for line in ran.stdout.splitlines()]
    return of


@pytest.fixture(
    scope='module', ids=['element', 'slots-sm_90a', 'slots-sm_100a'],
    # Built ahead of `per_element`, which holds for a test's own time.
    params=[(VOLUME, {'multi_element': 'off'}, 4), (SLOT_VOLUME, SLOTS, 12),
            (SLOT_FLUX, SLOTS, 12)])
def launched(request, tmp_path_factory):
    """`_launches` of a kernel; the elements its block takes at once; and
    whether its blocks loop over the batch: the per-element kernel's and those
    of the slot form for GB200 are no more than the device holds, of the one
    for GH200 there are as many as the batch fills."""
    kernel, options, elements = request.param
    gen = _built(kernel, programmatic_launch=True, **options)
    group = gen.built._element_group
    assert elements == (gen.launch_config().mults_per_block if group is None
                        else group.elements)
    loops = gen.launch_config().persistent
    assert loops is (kernel != SLOT_VOLUME)
    return (_launches(gen, tmp_path_factory.mktemp('launched')), elements,
            loops, 64 if group is None else 0)


@pytest.mark.parametrize('multiprocessors,held,takes', [
    # a round of the first, in blocks, and of the second: 304 and 456
    (152, (2, 3), {304: 0, 304.1: 1, 456: 1, 456.1: 0, 608: 0, 608.1: 1,
                   30400: 1}),
    # 304 and 760
    (152, (2, 5), {304: 0, 304.1: 1, 760: 1, 760.1: 1, 30400: 1}),
    # 396 and 528
    (132, (3, 4), {396: 0, 396.1: 1, 528: 1, 528.1: 0, 792: 0, 792.1: 1}),
    # one and two: half the rounds, wherever there are two
    (1, (1, 2), {1: 0, 1.1: 1, 2: 1, 2.1: 1, 100: 1})])
def test_the_launcher_takes_the_second_function_where_it_saves_a_round(
        launched, multiprocessors, held, takes):
    """The device runs as many blocks at once as its SMs hold.  The second
    function is launched for a batch it needs fewer rounds for, and the first
    for one that is a single round, or two of either -- to the element past a
    whole number of blocks (`.1`); each over the blocks the batch fills, and
    where they loop over no more than the device holds."""
    run, elements, loops, _ = launched
    counts = {int(at) * elements + (at != int(at)): large
              for at, large in takes.items()}
    assert run(multiprocessors, held, (0, 0), (1, *counts)) == [(0, 1)] + [
        (large, min(-(-count // elements), multiprocessors * held[large]
                    if loops else count))
        for count, large in counts.items()]


@pytest.mark.parametrize('held,local,over,taken', [
    ((2, 5), 0, 0, True), ((2, 5), 0, 1, False), ((2, 5), 200, 0, True),
    ((2, 5), 200, 1, False), ((2, 5), 200, -1, True), ((2, 2), 0, 0, False),
    ((3, 2), 0, 0, False), ((0, 0), 0, 0, False)])
def test_a_second_function_that_gains_nothing_is_not_launched(
        launched, held, local, over, taken):
    """One the compiler spilled for, more than 64 bytes a thread on top of
    what the first takes per element and any in the slot form, or of which an
    SM holds no more; at a batch just past the first round and at one of
    many."""
    run, elements, _, spill = launched
    assert [large for large, _ in run(
        152, held, (local, local + spill + over),
        (304 * elements + 1, 10**6))] == [int(taken)] * 2


def test_the_launch_config_is_the_second_function_s_where_that_runs():
    """`launch_config_<kernel>` answers for the function the launcher takes,
    which asks it for its grid."""
    gen = _built()
    text, name = gen.get_launcher(), gen.get_base_name()
    head = f'tensorforge::LaunchConfig launch_config_{name}('
    body = text[text.index(head):]
    assert re.match(
        re.escape(head) + r'[^)]*\) \{\s*if \(fewer_rounds_' + name
        + r'\(numElements0\)\) \{\s*return launch_config_' + name
        + r'_large\(numElements0, streamPtr\);\s*\}', body)
    # and is a function of the launcher's file alone
    assert f'static tensorforge::LaunchConfig launch_config_{name}_large(' \
        in text
    assert '_large' not in gen.get_header()


# -- one function ------------------------------------------------------------ #

@pytest.mark.parametrize('options,reason', [
    (dict(min_blocks_per_sm=3), 'min_blocks_per_sm=3'),
    (dict(min_blocks_per_sm=0), 'min_blocks_per_sm=0'),
    (dict(multi_element='force', multi_element_fma='lanes'),
     'a multi-element form'),
    (dict(k_unroll_max=4), 'a loop inside of the element\'s body'),
    (dict(resident_grid=8), 'grid'),
    (dict(ceiling_dispatch=2), 'no ceiling')],
    ids=lambda x: x if isinstance(x, str) else '')
def test_what_keeps_a_kernel_to_one_function(options, reason):
    """Each with the reason in the kernel's comment where a number of blocks
    is asked for, and without a word under `auto`."""
    asked = {'ceiling_dispatch': 3, **options}
    gen = _built(**asked)
    assert _names(gen)[1] not in gen.get_kernel() + gen.get_launcher()
    line, = [x for x in gen.get_kernel().splitlines()
             if '// ceiling_dispatch:' in x]
    assert f'one function ({reason}' in line
    if 'ceiling_dispatch' not in options:
        gen = _built(**{**asked, 'ceiling_dispatch': 'auto'})
        assert _names(gen)[1] not in gen.get_kernel() + gen.get_launcher()
        assert '// ceiling_dispatch' not in gen.get_kernel()


@pytest.mark.parametrize('arch,backend', [('gfx942', 'hip'),
                                          ('pvc', 'oneapi')])
def test_other_backends_write_one_function(arch, backend):
    gen = _built(('gpu_volume', 4, arch), backend, ceiling_dispatch=3)
    assert '_large' not in gen.get_kernel() + gen.get_launcher()


def test_a_build_that_is_asked_about_is_one_function():
    """The compiler is asked for the registers and the spills of a candidate
    (`Generator.trial`): of a second function they would be the ceiling's."""
    from tensorforge.generators.generator import Generator
    from tensorforge.generators.lanes import LaneConfig
    subject = _subject(*VOLUME[:2])
    gen = Generator.trial(subject.descrs(), Context(
        arch='sm_100a', backend='cuda', fp_type=Datatype.F32,
        options=Options(ceiling_dispatch=3)), LaneConfig(32, 32, 1))
    assert gen.get_kernel().count('__launch_bounds__') == 1


def test_the_kernel_of_small_batches_is_one_function():
    """The twin a form of several elements hands a round to
    (`Options.form_dispatch`) runs no more than that.  The launcher asks for
    it first, and then which of the form's own functions the batch wants."""
    gen = _built(('gpu_volume', 6, 'sm_90a'), multi_element='auto',
                 ceiling_dispatch=3)
    text, (name, large) = gen.get_kernel(), _names(gen)
    assert _function(text, f'{name}_element')[0] == '128, 1'
    assert _function(text, large)[0] == '128, 3'
    assert text.count('__launch_bounds__') == 3
    assert f'{name}_element_large' not in text
    launcher = gen.get_launcher()
    base = gen.get_base_name()
    body = launcher[launcher.index(f'void launcher_{base}('):]
    twin, second = (body.index(f'if ({test}') for test in (
        'numElements0 < dispatch_below_', 'fewer_rounds_'))
    assert twin < second < body.index(f'{large}<<<')


def _loop(op, **attrs):
    return SimpleNamespace(op=op, attr=attrs.get, regions=())


def test_a_loop_the_source_unrolls_is_none_inside_of_the_body(monkeypatch):
    """The transfers write a loop with a pragma that unrolls it; a rolled
    reduction does not.  Loops ahead of the one over the batch -- the copy
    of an operator into shared memory, a loop in a loop -- are none of the
    element's."""
    from tensorforge.backend.pir.core import Op
    monkeypatch.setattr(ceiling, 'walk_stmts', _walk)
    transfer = _loop(Op.FOR, unroll=True)
    rolled = _loop(Op.FOR, unroll=8)
    other = SimpleNamespace(op=Op.LOAD, attr={}.get, regions=())

    def batch(*body, **attrs):
        return SimpleNamespace(
            op=Op.WHILE, attr={'next': 'n', **attrs}.get,
            regions=(SimpleNamespace(body=body),))
    assert not ceiling.rolled((batch(transfer, other),))
    assert ceiling.rolled((batch(transfer, rolled),))
    assert not ceiling.rolled((rolled, batch(transfer)))
    ahead = SimpleNamespace(op=Op.FOR, attr={}.get,
                            regions=(SimpleNamespace(body=(rolled,)),))
    assert not ceiling.rolled((ahead, batch(transfer)))
    text = SimpleNamespace(op=Op.RAWBLOCK, attr={'batch': True}.get,
                           regions=(SimpleNamespace(body=(rolled,)),))
    assert ceiling.rolled((text,))


def _walk(body):
    for stmt in body:
        yield stmt
        for region in stmt.regions:
            yield from _walk(region.body)


# -- both functions on the oracle -------------------------------------------- #

def test_both_functions_compute_what_numpy_does():
    """Each by its own text: the oracle reads a file's first kernel."""
    subject, gen = _subject(*VOLUME[:2]), _built()
    assert subject.judged(gen) == 'right'
    text = gen.get_kernel()
    second = text[text.rindex('__global__'):]
    assert _names(gen)[1] in second
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    runs = [kernel_eval.evaluate_wave(source, lanes, seed=3, mults=mults,
                                      block=True, elements=2,
                                      globals_only=True)
            for source in (text, second)]
    assert runs[0] == runs[1] and runs[0]


def test_the_oracle_reads_the_first_kernel_alone():
    first = '''__global__ void one(float *m0) {
  m0[0] = 1.0f;
}'''
    second = '''__global__ void two(float *const *m0) {
  m0[0][0] = 2.0f;
}'''
    memory = kernel_eval.evaluate(f'{first}\n{second}\n', globals_only=True)
    assert memory == {('m0', 0): 1.0}

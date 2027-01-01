# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.lanes_dispatch`: a per-element kernel built a second time on eight
lanes an element, and the launcher that hands it the batches past one round of
the first, or those among them that move more than half of the cache.

Checked: what a build is taken to cost, and what the wide and the narrow build
may need for there to be a narrow one, and from how many elements on
(`generators.narrow`); which of SeisSol's kernels get one; the first kernel
the one it is without the option,
and the narrow one the build on eight lanes to the letter, but for the
operators, which it reads from tables of the file in its own order; which of
the two has a second function for large batches; the launcher, compiled
against a stand-in for the runtime, on devices of several sizes and where the
compiler spilled; what keeps a kernel to one build; and both kernels on the
host oracle against NumPy.  CPU only."""

from __future__ import annotations

import copy
import functools
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import seissol_suite
from harness import launcher, syntax
from harness.subject import Subject
from tensorforge.analysis import pipeline
from tensorforge.analysis.icache import code_bytes
from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.backend.pir import pipeline as passes
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators import generator as generators
from tensorforge.generators import narrow, tuning
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig
from test_ceiling_dispatch import _function, _lines
from test_operand_packing import _band, _multiplied
from test_rolling import gemm, make

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

GRAVITY = ('gpu_fsgKernel[0]', 3, 's')
VOLUME = ('gpu_volume', 4, 's')
ROTATION = ('gpu_rotateFaceDisplacement', 6, 's')
#: Its elements stack (`Options.stack_elements`).
FLUX = ('gpu_dirichletFlux[0]', 4, 's')
#: Kernels that the memory binds as well.
SURFACE = ('gpu_fsgFlux[0]', 4, 's')
TURN = ('gpu_rotateFaceDisplacement', 4, 's')

#: The kernels: (kernel, order, precision) of SeisSol's elastic ones on GB200,
#: and why there is no narrow one, None where there is.
KERNELS = {
    GRAVITY: None,
    ('gpu_nodalFlux[0]', 4, 'd'): None,
    ('gpu_plConvertToModal', 6, 's'): None,
    VOLUME: None,
    # no operator among its operands
    ROTATION: None,
    # for the launches alone that move more than half of the cache
    SURFACE: None,
    TURN: None,
    ('gpu_plConvertToNodal', 3, 's'): 'the memory binds it',
    ('gpu_projectNodalToVtkFace[1]', 3, 's'): 'lanes',
    ('gpu_plConvertToModal', 6, 'd'): r'\d+ blocks an SM',
    ('gpu_projectToDR[0]', 3, 's'): 'the narrow kernel: the cost',
    ('gpu_localFluxNodal[1]', 6, 'd'):
        'the narrow kernel: over 310 registers a thread',
}
#: GH200's, where the instructions need but 0.30 of the cost, a store counts
#: ten times what it does on GB200 and a read nothing.
HOPPER = {
    GRAVITY: None,
    # 0.39 of the cost
    FLUX: None,
    # few instructions beside the elements a warp would write one by one
    TURN: 'the narrow kernel: the cost',
    ('gpu_plConvertToNodal', 3, 's'): 'the memory binds it',
}
CASES = [('sm_100a', *kernel, reason) for kernel, reason in KERNELS.items()
         ] + [('sm_90a', *kernel, reason)
              for kernel, reason in HOPPER.items()]
LATE = {('sm_100a', *SURFACE), ('sm_100a', *TURN), ('sm_90a', *FLUX)}


def _ids(kernels):
    return [f'{k[4:]}-o{o}{p}' for k, o, p in kernels]


NARROW = [kernel for kernel, reason in KERNELS.items() if reason is None]
OWNING = [kernel for kernel in NARROW if kernel not in (ROTATION, TURN)]


@functools.lru_cache(maxsize=None)
def _subject(kernel, order, precision):
    return Subject(
        seissol_suite.description('seissol63/cuda',
                                  f'elastic-{order}-{precision}-s1', kernel),
        Datatype.F64 if precision == 'd' else Datatype.F32)


@functools.lru_cache(maxsize=None)
def _built(kernel=GRAVITY, arch='sm_100a', backend='cuda', **options):
    """The kernel generated with `options` -- cached: the tests only read
    it."""
    options.setdefault('multi_element', 'off')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _subject(*kernel).build(arch, backend, **options)


def _functions(text):
    """The functions of a file, in order."""
    return re.findall(r'__launch_bounds__\([^)]*\)\s*(\w+)\(', text)


@pytest.fixture
def any_kernel(monkeypatch):
    """Every kernel worth a narrow one, and every narrow one taken."""
    for rule in ('no_use', 'refusal'):
        monkeypatch.setattr(narrow, rule, lambda gen, wide: None)


def _file(gen):
    """The kernels, the launcher and the header, without the name, which is
    made of all they say."""
    return [text.replace(gen.get_base_name(), 'NAME') for text in (
        gen.get_kernel(), gen.get_launcher(), gen.get_header())]


def _tables(text):
    """The numbers of the tables of operators the file defines, by name."""
    return {name: [float(x.rstrip('f')) for x in values.split(',')]
            for name, values in re.findall(
                r'const (?:float|double) (tf_op_\w+)\[\d+\] = \{([^}]*)\};',
                text)}


def _bindings(body):
    """The operands a function reads from a table: name to table."""
    return dict(re.findall(
        r'^ *const (?:float|double) \*const (\w+) = (tf_op_\w+);$', body,
        re.M))


# -- the rule ---------------------------------------------------------------- #

def _context(arch='sm_100a', backend='cuda', fp_type=Datatype.F32, **options):
    return Context(arch=arch, backend=backend, fp_type=fp_type,
                   options=Options(**options))


def test_the_rates_are_of_what_was_measured():
    """GH200's and GB200's, by the bytes of a number."""
    rates = [narrow.rates(_context(arch, fp_type=kind))
             for arch in ('sm_90a', 'sm_100a')
             for kind in (Datatype.F32, Datatype.F64)]
    assert all(rates) and len(set(rates)) == 4
    for arch in ('sm_86', 'sm_120'):
        assert narrow.rates(_context(arch)) is None
    # and what the cache holds of every one, and where its memory binds
    assert (narrow.RATES.keys() == narrow.CACHE.keys()
            == narrow.FAR_ISSUE.keys())


def _counted(lanes, mix, stream=1000, monkeypatch=None, context=None):
    """A build on `lanes` lanes whose emitter counted `mix`, a statement one
    instruction, for elements of `stream` bytes."""
    monkeypatch.setattr(pipeline, 'instructions_per_element',
                        lambda issued, hw, on: {
                            what: n * on / hw.vec_unit_length
                            for what, (n, _) in issued.items()})
    monkeypatch.setattr(pipeline, 'stream_bytes', lambda given, kind: stream)
    return SimpleNamespace(
        _context=context or _context(), _num_threads=lanes, _given=(),
        _metrics=SimpleNamespace(issue_mix=mix))


@pytest.mark.parametrize('arch', ['sm_100a', 'sm_90a'])
def test_what_an_element_costs(monkeypatch, arch):
    """A warp's instructions and accesses are an element's share of it: a warp
    of eight lanes an element serves four, whose data lie apart, so that each
    of its accesses counts four times.  Reads and stores have rates of their
    own."""
    issue, kilobyte, read, store = narrow.rates(_context(arch))
    assert (read == store) is (arch == 'sm_100a')
    wide = narrow.cost(_counted(32, {'fp32': (300, 0), 'global.load': (40, 0),
                                     'global.store': (10, 0)},
                                context=_context(arch),
                                monkeypatch=monkeypatch))
    assert wide.issue == pytest.approx(350 * issue)
    assert wide.stream == pytest.approx(kilobyte)
    assert wide.accesses == pytest.approx(40 * read + 10 * store)
    assert wide.total == wide.issue + wide.stream + wide.accesses
    # four times the statements a lane, on a quarter of the lanes
    eight = _counted(8, {'fp32': (1200, 0), 'global.load': (160, 0),
                         'global.store': (40, 0)}, context=_context(arch),
                     monkeypatch=monkeypatch)
    slim = narrow.cost(eight)
    assert slim.issue == pytest.approx(wide.issue)
    assert slim.stream == pytest.approx(wide.stream)
    assert slim.accesses == pytest.approx(4 * wide.accesses)
    # the bytes are taken as given where they are known
    assert narrow.cost(eight, 0.25).stream == 0.25
    # nothing measured, or nothing counted
    assert narrow.cost(_counted(32, {'fp32': (1, 0)}, context=_context(
        'sm_120'), monkeypatch=monkeypatch)) is None
    assert narrow.cost(_counted(32, {}, monkeypatch=monkeypatch)) is None


def _asked(monkeypatch, need, blocks, lanes=32, mults=4, total=1.0,
           arch='sm_100a'):
    """A build whose bodies need `need` registers and of which an SM holds
    `blocks`, and which costs `total`."""
    monkeypatch.setattr(narrow, '_need', lambda gen: need)
    monkeypatch.setattr(narrow, 'cost', lambda gen, stream=None: (
        None if total is None else narrow.Cost(total - stream, stream, 0.0)))
    return SimpleNamespace(
        _context=_context(arch), _num_threads=lanes,
        _launch=SimpleNamespace(mults_per_block=mults),
        _resident_blocks=lambda: blocks)


def test_when_a_narrow_build_is_not_worth_its_time(monkeypatch):
    """Where the memory binds the wide kernel, where that needs so many
    registers that the narrow one has no chance, and where its shared memory
    leaves an SM fewer blocks than its threads would."""
    most, less = narrow.Cost(0.40, 0.50, 0.1), narrow.Cost(0.39, 0.51, 0.1)
    assert narrow.no_use(_asked(monkeypatch, 230, 16), most) is None
    assert narrow.no_use(_asked(monkeypatch, 230, 16),
                         less) == 'the memory binds it'
    # from 0.30 on where it was measured to pay
    for issue, reason in ((3.0, None), (2.9, 'the memory binds it')):
        assert narrow.no_use(_asked(monkeypatch, 230, 16, arch='sm_90a'),
                             narrow.Cost(issue, 6.0, 1.0)) == reason
    assert narrow.no_use(_asked(monkeypatch, 231, 16),
                         most) == '231 registers a thread'
    assert narrow.no_use(_asked(monkeypatch, 90, 15),
                         most) == '15 blocks an SM'
    # sixteen of 128 threads, thirty-two of 64, and no more than an SM takes
    takes = _context().target.hw.max_block_per_sm
    for mults, blocks in ((2, min(32, takes)), (1, takes)):
        assert narrow.no_use(_asked(monkeypatch, 90, blocks, mults=mults),
                             most) is None
        assert narrow.no_use(_asked(monkeypatch, 90, blocks - 1, mults=mults),
                             most) == f'{blocks - 1} blocks an SM'


def test_which_narrow_build_is_taken(monkeypatch):
    """One that costs no more than the wide one and whose registers are there:
    all of them and some, by the estimate, where it costs 0.90 of it or less,
    and with room to spare where it gains less."""
    wide = narrow.Cost(0.8, 0.2, 0.0)
    for total, most in ((0.5, 310), (0.90, 310), (0.91, 220), (1.0, 220)):
        assert narrow.refusal(_asked(monkeypatch, most, 1, total=total),
                              wide) is None
        assert narrow.refusal(
            _asked(monkeypatch, most + 1, 16, total=total),
            wide) == f'{most + 1} registers a thread'
    for total in (1.01, None):
        assert narrow.refusal(_asked(monkeypatch, 100, 16, total=total),
                              wide) == 'the cost'


def test_from_how_many_elements_on(monkeypatch):
    """Past a round alone where the instructions are 0.55 of the wide kernel's
    cost, the narrow one is at 0.85 of it, and an SM holds six blocks of it;
    else from as many on as fill half of the cache."""
    monkeypatch.setattr(pipeline, 'stream_bytes', lambda given, kind: 1001)

    def least(blocks=6, issue=0.55, total=0.85, arch='sm_100a'):
        gen = _asked(monkeypatch, 100, blocks, total=total, arch=arch)
        gen._given = ()
        return narrow.least(gen, narrow.Cost(issue, 0.2, 0.8 - issue))
    assert least() == least(16, 0.7, 0.5) == 0
    late = -(-narrow.CACHE['sm_100'] // 2002)
    assert least(blocks=5) == least(issue=0.54) == least(total=0.86) == late
    assert late == 62938
    assert least(blocks=5, arch='sm_90a') == 24976


# -- which kernels, and what their files hold --------------------------------- #

@pytest.mark.parametrize(
    'arch,kernel,order,precision,reason', CASES,
    ids=[f'{a}-{_ids([k])[0]}' for a, *k, _ in CASES])
def test_which_kernels_get_a_narrow_one(arch, kernel, order, precision,
                                        reason):
    """The file, its comment and its metadata say so, and the header does
    not: the launcher is the caller's one entry."""
    kernel = (kernel, order, precision)
    gen = _built(kernel, arch)
    name, text = gen.get_base_name(), gen.get_kernel()
    if reason is not None:
        assert re.fullmatch(reason, gen.built._narrow_refused)
        assert f'{name}_narrow' not in text + gen.get_launcher()
        assert '// lanes_dispatch:' not in text
        assert 'narrow' not in gen.kernel_info()
        return
    slim = gen.built._narrow
    assert gen.built._narrow_refused is None
    first, second = ([which, f'{which}_large'][:1 + (x._ceiling is not None)]
                     for which, x in ((f'kernel_{name}', gen.built),
                                      (f'kernel_{name}_narrow', slim)))
    assert _functions(text) == first + second
    # a function for large batches is the one kernel's or the other's
    assert len(first if arch == 'sm_100a' else second) == 1
    said, = (line.strip() for line in text.splitlines()
             if '// lanes_dispatch:' in line)
    least = gen.built._narrow_least
    assert (least > 0) is ((arch, *kernel) in LATE)
    if least:
        moved = pipeline.stream_bytes(gen.built._given,
                                      _subject(*kernel).datatype)
        half = {'sm_100a': 63e6, 'sm_90a': 25e6}[arch]
        assert (least - 1) * moved < half <= least * moved
    far = (f' and past {least} elements, whose data fill half of its cache'
           if least else '')
    assert said == (
        f'// lanes_dispatch: past 1 round of what the device holds of this '
        f'kernel{far}, {name}_narrow, on 8 lanes instead of '
        f'{gen.launch_config().block[0]} and with tables of its own for the '
        f'operators -- where that spills no more than 48 B a thread on top of '
        f'this one')
    assert gen.kernel_info()['narrow'] == dict(
        rounds=1, least=least, spill=48, launch=slim._launch.to_dict())
    assert '_narrow' not in gen.get_header()


@pytest.mark.parametrize('kernel', NARROW, ids=_ids(NARROW))
def test_the_first_kernel_is_the_one_without_the_option(kernel):
    """And what the host stores for it: the record of every operand.  Only
    its second function is gone (`Options.ceiling_dispatch`), whose batches
    are the narrow kernel's."""
    gen, alone = _built(kernel), _built(kernel, lanes_dispatch='off')
    (bounds, params, body), own = (
        _function(x.get_kernel(), f'kernel_{x.get_base_name()}')
        for x in (gen, alone))
    assert (bounds, params) == own[:2]
    assert len(_lines(body)) > 20 and _lines(body) == _lines(own[2])
    assert _file(gen)[2] == _file(alone)[2]
    assert gen.launch_config() == alone.launch_config()
    info, was = gen.kernel_info(), alone.kernel_info()
    assert ('ceiling' in was) == (len(_functions(alone.get_kernel())) == 2)
    was.pop('ceiling', None)
    assert 'ceiling' not in info and info.pop('narrow')
    assert info == was
    assert gen.metrics.issue_mix == alone.metrics.issue_mix
    assert gen.metrics.memory_bytes == alone.metrics.memory_bytes


@pytest.mark.parametrize('kernel', NARROW, ids=_ids(NARROW))
def test_the_narrow_kernel_is_the_build_on_eight_lanes(kernel):
    """Each of its functions, to the letter, but for the operators: they are
    no parameters, and their names are bound to the file's tables ahead of
    the body."""
    gen, eight = _built(kernel), _built(kernel, lanes_per_mult=8)
    assert gen.built._narrow._launch == eight.built._launch
    names, own_names = (_functions(x.get_kernel()) for x in (gen, eight))
    assert len(names) == len(own_names) + 1
    tables = _tables(gen.get_kernel())
    for name, own_name in zip(names[1:], own_names):
        (bounds, params, body), (own_bounds, own_params, own) = (
            _function(x.get_kernel(), which)
            for x, which in ((gen, name), (eight, own_name)))
        assert bounds == own_bounds
        bound = _bindings(body)
        assert set(bound.values()) <= set(tables)
        assert [p.strip() for p in params.split(',')] == [
            p.strip() for p in own_params.split(',')
            if p.split()[-1] not in bound]
        assert len(_lines(own)) > 20
        assert [line for line in _lines(body)
                if not _bindings(line)] == _lines(own)
        # ahead of everything the body computes
        first, = (i for i, line in enumerate(_lines(body))
                  if '=' in line and '=' not in ''.join(_lines(body)[:i]))
        assert all(_bindings(line)
                   for line in _lines(body)[first:first + len(bound)])


@pytest.mark.parametrize('kernel', OWNING, ids=_ids(OWNING))
def test_the_tables_hold_the_operators_as_the_narrow_kernel_reads_them(kernel):
    """Every operator the kernel reads from memory has one -- the few numbers
    of a short vector stand in its statements --, in the order of the narrow
    build and with zeros behind it, which a lane past the last row reads.  The
    launcher takes the host's pointers all the same and hands them on."""
    gen = _built(kernel)
    slim, text = gen.built._narrow, gen.get_kernel()
    tables = _tables(text)
    body = _function(text, f'kernel_{gen.get_base_name()}_narrow')[2]
    bound = _bindings(body)
    operators = {
        symbol.name: symbol.obj
        for symbol in slim._scopes.get_global_scope().values()
        if getattr(symbol.obj, 'addressing', None) == Addressing.NONE}
    assert set(operators) <= {row['name']
                              for row in slim.kernel_info()['operands']}
    code = '\n'.join(_lines(body))
    operators = {name: tensor for name, tensor in operators.items()
                 if re.search(rf'\b{name}\b', code)}
    assert bound and set(bound) == set(operators)
    fp_type = _subject(*kernel).datatype
    for name, tensor in operators.items():
        numbers = np.asarray(tensor.storage_values(), dtype=np.float64)
        held = np.asarray(tables[bound[name]])
        assert len(held) == len(numbers) + Generator.COPY_TAIL
        kind = np.float32 if fp_type is Datatype.F32 else np.float64
        assert np.array_equal(held[:len(numbers)].astype(kind),
                              numbers.astype(kind))
        assert not held[len(numbers):].any()
    # which its own metadata says of them
    assert {row['name'] for row in slim.kernel_info()['operands']
            if row.get('residence') == 'module'} == set(operators)
    # the caller's launcher and the narrow one take the same arguments
    calls = gen.get_launcher()
    base = gen.get_base_name()
    given, own = (re.search(rf'void launcher_{which}\(([^)]*)\)',
                            calls).group(1)
                  for which in (base, f'{base}_narrow'))
    assert given == own and set(operators) <= {
        p.split()[-1] for p in given.split(',')}
    handed = re.search(rf'  launcher_{base}_narrow\(([^)]*)\);', calls)
    assert handed.group(1).split(', ') == [p.split()[-1]
                                           for p in given.split(',')]


def test_the_narrow_kernel_stores_an_operator_in_an_order_of_its_own():
    """Which is why it does not read the host's."""
    gen = _built(VOLUME)
    theirs, own = ({
        symbol.obj.alias: tuple(symbol.obj.storage_values())
        for symbol in build._scopes.get_global_scope().values()
        if getattr(symbol.obj, 'addressing', None) == Addressing.NONE}
        for build in (gen.built, gen.built._narrow))
    assert theirs.keys() == own.keys()
    assert all(theirs[alias] != own[alias] for alias in own)


@pytest.mark.parametrize('rows,count,options', [
    (20, 3, dict(merge_variants=True)), (41, 3, dict(merge_variants=True)),
    (64, 4, dict(merge_variants=True)),
    # by itself, which builds a sibling and takes that over
    (41, 3, dict(merge_icache_fraction=1e-6))],
    ids=['20', '41', '64', 'auto'])
def test_a_merged_run_reads_the_file_s_tables(any_kernel, rows, count,
                                              options):
    """Of one loop over the products with several operators, each trip the
    next one's table."""
    values = [_band(rows=rows, cols=7, seed=i,
                    runs=[(c, min(rows - 1, c + 12 + i)) for c in range(7)])
              for i in range(count)]
    seen = []

    def slim(gen):
        seen.append(gen.built._narrow)
        return seen[0]
    *_, right = _multiplied(values, lanes_dispatch='auto', kernel=slim,
                            **options)
    kernel, = seen
    assert right and len(kernel._own_tables) == count
    body = _function(kernel.get_kernel(),
                     f'kernel_{kernel.get_base_name()}')[2]
    assert len(_bindings(body)) == count
    assert len(kernel._descr_list) < count


def test_a_table_is_read_by_the_name_of_any_operator_it_holds(any_kernel):
    """An operator the bodies read in another form, its numbers in the
    statements, has no declaration in the function, and its table is one
    that nothing reads -- unless an operator of the same numbers, which has
    the same table, is read under its own name."""
    value = _band(rows=20, cols=7, seed=1)
    seen = []

    def slim(gen):
        seen.append(gen.built._narrow)
        return seen[0]
    *_, right = _multiplied([value, value], lanes_dispatch='auto',
                            merge_variants=False, kernel=slim)
    kernel, = seen
    names = [symbol.name
             for symbol in kernel._scopes.get_global_scope().values()
             if id(symbol.obj) in kernel._own_tables]
    table, = set(kernel._own_names.values())
    assert right and len(names) == 2
    for read, lines in ((set(names), 2), (None, 2), ({names[1]}, 1),
                        ({'x'}, 0)):
        kernel._own_unread = {table}
        assert len(kernel._own_bindings(read)) == lines
        assert kernel._own_unread == (set() if lines else {table})


@pytest.mark.parametrize('kernel', [GRAVITY, VOLUME],
                         ids=_ids([GRAVITY, VOLUME]))
def test_the_file_is_well_formed(kernel):
    """Both kernels in one, each definition once."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    result = syntax.check_kernel(_built(kernel).get_kernel(), 'cuda',
                                 kernel[0])
    assert result.ok, result.errors()


def test_a_definition_that_several_kernels_hold_is_in_the_file_once():
    def kernel(name, *definitions):
        return SimpleNamespace(
            _kernel='\n'.join([*definitions, name]),
            _definitions=lambda: tuple(definitions))
    gen = kernel('wide', 'table a', 'table b')
    gen._beside = lambda: [kernel('small', 'table b', 'table c'),
                           kernel('narrow', 'table a', 'table c', 'table d')]
    Generator._append_kernels_beside(gen)
    assert gen._kernel.split() == (
        'table a table b wide table c small table d narrow'.split())


def test_what_the_narrow_kernel_includes_the_file_does():
    gen = _subject(*GRAVITY).build('sm_100a', 'cuda')
    gen.built._narrow.get_helper_headers = lambda: ['of_the_narrow.h']
    assert 'of_the_narrow.h' in gen.get_helper_headers()


def test_the_first_kernel_is_written_twice_and_said_once(monkeypatch):
    """Its comment names the narrow one, which its first writing decided: a
    warning of the second is one the caller has seen, and what a body names
    while it is written it names alike."""
    written, write, first = [], Generator._generate_kernel, []

    def warning(self):
        written.append(self._base_kernel_name)
        first.append(self._names.counter)
        warnings.warn(f'writing {self._base_kernel_name}')
        write(self)
        self._names.next_index()
    monkeypatch.setattr(Generator, '_generate_kernel', warning)
    gen = _subject(*GRAVITY).generator('sm_100a', 'cuda')
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter('always')
        gen.generate()
    wide, slim = written[0], f'{written[0]}_narrow'
    assert written == [wide, slim, wide] and first[0] == first[2]
    assert [str(x.message) for x in said
            if 'writing' in str(x.message)] == [f'writing {wide}',
                                                f'writing {slim}']


# -- the launcher ------------------------------------------------------------ #

@pytest.fixture(scope='module', params=[GRAVITY, VOLUME],
                ids=_ids([GRAVITY, VOLUME]))
def launched(request, tmp_path_factory):
    """`harness.launcher.launches` of a kernel and its narrow one's two
    functions, and the elements a block of each kernel takes at once."""
    gen = _built(request.param, programmatic_launch=True)
    name = f'kernel_{gen.get_base_name()}'
    return (launcher.launches(gen, _functions(gen.get_kernel()),
                              tmp_path_factory.mktemp(name)),
            gen.launch_config().mults_per_block,
            gen.built._narrow._launch.mults_per_block)


@pytest.mark.parametrize('multiprocessors,held', [(152, 16), (152, 5),
                                                  (132, 14), (1, 1)])
def test_the_launcher_hands_on_what_is_past_a_round_of_the_first_kernel(
        launched, multiprocessors, held):
    """A round is what the device holds of it at once, asked of the runtime:
    up to its last element the launch is the first kernel's, over the blocks
    the batch fills, and from the next one on the narrow kernel's, over as
    many as it fills of those or the device holds.
    `launch_config_<kernel>` says the same of every count."""
    run, wide, slim = launched
    assert wide < slim == 16
    whole = multiprocessors * held * wide
    counts = (1, whole, whole + 1, 100 * whole)
    assert run(multiprocessors, (held, 9, 9), (0, 0, 0), counts) == [
        (0, 1), (0, multiprocessors * held),
        *((1, min(-(-n // slim), multiprocessors * 9)) for n in counts[2:])]


def test_the_launcher_waits_for_a_batch_that_fills_the_cache(tmp_path):
    """Where the narrow kernel gains but there: a device that is through with
    a round before leaves the first kernel the batches between, and one that
    holds more elements than that hands on past its round, as ever."""
    gen = _built(SURFACE, programmatic_launch=True)
    run = launcher.launches(gen, _functions(gen.get_kernel()), tmp_path)
    wide = gen.launch_config().mults_per_block
    slim = gen.built._narrow._launch.mults_per_block
    least = gen.built._narrow_least
    whole = 152 * 6 * wide
    assert 1 < whole < least
    held = (6,) * len(_functions(gen.get_kernel()))
    spilled = (0,) * len(held)
    assert run(152, held, spilled, (whole, whole + 1, least, least + 1)) == [
        *((0, 152 * 6) for _ in range(3)),
        (1, min(-(-(least + 1) // slim), 152 * 6))]
    many = -(-least // (6 * wide)) + 1
    whole = many * 6 * wide
    assert run(many, held, spilled, (least + 1, whole, whole + 1)) == [
        (0, -(-(least + 1) // wide)), (0, many * 6),
        (1, min(-(-(whole + 1) // slim), many * 6))]


def test_the_narrow_kernel_s_own_second_function(launched):
    """Taken where the device holds more blocks of it and the batch wants
    fewer rounds, as a kernel's own is (`Options.ceiling_dispatch`)."""
    run, wide, slim = launched
    held, whole = (16, 3, 6), 16 * 152 * wide
    assert run(152, held, (0, 0, 0), (whole, whole + 1, 10**6)) == [
        (0, 16 * 152), (2, min(-(-(whole + 1) // slim), 6 * 152)),
        (2, 6 * 152)]
    # and not where the compiler spilled for it
    assert run(152, held, (0, 0, 10**4), (10**6,)) == [(1, 3 * 152)]


def test_the_launcher_leaves_out_a_narrow_kernel_that_spills(launched):
    """Every batch is the first kernel's where the compiler gave the narrow
    one more local memory than it, by more than `narrow.SPILL`: the estimate
    that lets the narrow one be built does not see a spill coming."""
    run, wide, _ = launched
    whole, held = 152 * 16 * wide, (16, 9, 9)
    for own in (0, 32):
        for more, which in ((48, 1), (49, 0)):
            ran = run(152, held, (own, own + more, own),
                      (whole, whole + 1, 10**6))
            assert [index for index, _ in ran] == [0, which, which]


@pytest.mark.parametrize('kernel', [GRAVITY, FLUX], ids=_ids([GRAVITY, FLUX]))
def test_the_first_kernel_keeps_its_second_function_on_gh200(kernel, tmp_path):
    """It runs what the narrow kernel does not: the batches short of the one
    that fills half of the cache, and all of them where the compiler spilled
    for that one."""
    gen = _built(kernel, 'sm_90a', programmatic_launch=True)
    alone = _built(kernel, 'sm_90a', programmatic_launch=True,
                   lanes_dispatch='off')
    names, own = (_functions(x.get_kernel()) for x in (gen, alone))
    assert [name.replace(gen.get_base_name(), '') for name in names] == [
        'kernel_', 'kernel__large', 'kernel__narrow']
    for name, its in zip(names, own):
        (bounds, params, body), (own_bounds, own_params, own_body) = (
            _function(x.get_kernel(), which)
            for x, which in ((gen, name), (alone, its)))
        assert (bounds, params) == (own_bounds, own_params)
        assert _lines(body) == _lines(own_body)
    assert gen.kernel_info()['ceiling'] == alone.kernel_info()['ceiling']

    run = launcher.launches(gen, names, tmp_path)
    wide = gen.launch_config().mults_per_block
    slim = gen.built._narrow._launch.mults_per_block
    least = gen.built._narrow_least
    assert (least > 0) is (kernel == FLUX)
    whole, held = 152 * 8 * wide, (8, 12, 5)
    past = max(whole, least)
    counts = (1, whole, whole + 1, past, past + 1)
    assert run(152, held, (0, 0, 0), counts) == [
        (0, -(-n // wide)) if n <= whole else
        (1, min(-(-n // wide), 152 * 12)) if n <= past else
        (2, min(-(-n // slim), 152 * 5)) for n in counts]
    # past a round of the first function, one less of the second
    assert run(152, held, (0, 0, 49), (whole, whole + 1, 10**7)) == [
        (0, 152 * 8), (1, -(-(whole + 1) // wide)), (1, 152 * 12)]
    # which is asked for its local memory as well
    assert run(152, held, (0, 65, 49), (whole + 1,)) == [(0, 152 * 8)]


def test_a_device_that_holds_no_block_of_the_first_kernel(launched):
    """The launch of a single element says so, and a larger batch does not
    wait for it."""
    assert launched[0](152, (0, 2, 2), (0, 0, 0), (1, 2)) == [(0, 1), (1, 1)]


# -- one build ---------------------------------------------------------------- #

@pytest.mark.parametrize('arch,backend,options', [
    ('sm_100a', 'cuda', dict(lanes_dispatch='off')),
    # the lanes the caller's, though they are the ones it would have
    ('sm_100a', 'cuda', dict(lanes_per_mult=32)),
    ('sm_100a', 'cuda', dict(stack_elements=2)),
    # a runtime it is not written for, and devices without rates
    ('sm_100a', 'acpp', {}),
    ('sm_86', 'cuda', {}), ('sm_120', 'cuda', {}),
    ('gfx942', 'hip', {}), ('pvc', 'oneapi', {})],
    ids=lambda x: (x if isinstance(x, str) else '-'.join(x) or 'default'))
def test_where_no_narrow_kernel_is_considered(arch, backend, options):
    gen = _built(FLUX, arch, backend, **options)
    assert gen.built._narrow_twin is None
    assert gen.built._narrow is gen.built._narrow_refused is None
    assert '_narrow' not in gen.get_kernel() + gen.get_launcher()


@pytest.mark.parametrize('lanes', [None, LaneConfig(16, 16, 1)],
                         ids=['deduced', 'given'])
def test_a_build_the_tuner_picked_has_none(monkeypatch, lanes):
    """Whether the pick states the lanes or leaves them to the generator."""
    monkeypatch.setattr(tuning, 'autotune', lambda *args, **kwargs:
                        tuning.Candidate(lanes=lanes))
    gen = _subject(*GRAVITY).build('sm_100a', 'cuda', autotune='static')
    assert gen.built._tuned is not None and gen.built._narrow_twin is None
    assert '_narrow' not in gen.get_kernel() + gen.get_launcher()


def test_a_multi_element_kernel_has_none():
    """Not where the form takes the section, nor beside the one that is built
    for a single round (`Options.form_dispatch`)."""
    gen = _built(VOLUME, multi_element='force', multi_element_fma='lanes')
    assert gen.built._element_group is not None
    assert gen.built._narrow_twin is None


def test_a_build_that_is_asked_about_has_none():
    """The candidates of a search, whose registers the compiler is asked for,
    and a build on lanes that were given."""
    subject = _subject(*GRAVITY)
    lanes = LaneConfig(32, 32, 1)
    for gen in (Generator.trial(subject.descrs(), _context()),
                Generator(subject.descrs(), _context(), lanes=lanes)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            gen.generate()
        assert gen.built._narrow_twin is None
        assert '_narrow' not in gen.get_kernel()


@pytest.mark.parametrize('options', [dict(resident_grid=8),
                                     dict(one_round_grid=True)],
                         ids=lambda x: '-'.join(x))
def test_a_kernel_whose_grid_is_not_the_device_s_has_none(options):
    """The rounds are counted in what the device holds of it."""
    gen = _built(GRAVITY, **options)
    assert gen.built._narrow is None
    assert gen.built._narrow_refused == 'grid'


@pytest.mark.parametrize('what,refused,reason', [
    ('_launch_refusal', lambda gen: 'launches', 'launches'),
    ('_launch_refusal',
     lambda gen: 'counts' if gen._owns_operators else None,
     'the narrow kernel: counts'),
    ('_adoption', lambda self, small, memo: ('storage of Q', None),
     'storage of Q')], ids=['launch', 'narrow-launch', 'storage'])
def test_what_the_launcher_cannot_hand_over(monkeypatch, what, refused,
                                            reason):
    """More than a launch over one count, of either kernel, and an operand
    the two would want stored otherwise: one kernel, and it is written with
    the second function it would have."""
    monkeypatch.setattr(Generator, what,
                        staticmethod(refused) if what == '_launch_refusal'
                        else refused)
    gen, alone = (_subject(*GRAVITY).build('sm_100a', 'cuda', **options)
                  for options in ({}, dict(lanes_dispatch='off')))
    assert gen.built._narrow is None
    assert gen.built._narrow_refused == reason
    assert _file(gen) == _file(alone)


def test_a_narrow_build_that_fails_leaves_one_kernel(monkeypatch):
    generate = Generator.generate

    def failing(self):
        if self._owns_operators:
            raise ValueError('no way to build it')
        return generate(self)
    monkeypatch.setattr(Generator, 'generate', failing)
    gen = _subject(*GRAVITY).generator('sm_100a', 'cuda')
    with pytest.warns(UserWarning, match='lanes_dispatch: the build on 8 '
                      'lanes failed, one kernel instead: no way to build it'):
        gen.generate()
    assert gen.built._narrow_refused == 'the build failed'
    assert _file(gen) == _file(_built(GRAVITY, lanes_dispatch='off'))


def test_the_builds_of_a_kernel_share_the_narrow_one(any_kernel, monkeypatch):
    """A kernel is built more than once where a pass is tried out, and each
    build asks for its narrow one: the first makes it, itself of more than
    one build, each with tables of its own for the operators."""
    asked = []
    monkeypatch.setattr(narrow, 'refusal',
                        lambda gen, wide: asked.append(gen))
    gen = _subject('gpu_projectToDR[0]', 3, 's').build('sm_100a', 'cuda')
    assert len(asked) == 2 and asked[0] is asked[1]
    assert gen.built._narrow is asked[0]
    assert len(asked[0]._own_tables) == 1


# -- a narrow build past help ------------------------------------------------- #

@pytest.fixture
def twice(monkeypatch):
    """Every body over its registers by as much as a build of it that reads
    its operands again, so that each is built twice and stays the first one.
    The lanes of every body built, in order."""
    monkeypatch.setattr(ai, '_register_excess',
                        lambda context, body, lanes=None: 1)
    monkeypatch.setattr(ai._LatestBuild, 'repeats', lambda self, body: False)
    built, optimize = [], ai.AbstractInstruction._optimize_shared_body
    monkeypatch.setattr(
        ai.AbstractInstruction, '_optimize_shared_body',
        staticmethod(lambda *args, **kwargs: (
            built.append(kwargs['lanes']), optimize(*args, **kwargs))[1]))
    return built


def test_a_narrow_build_past_help_is_built_once(twice, monkeypatch):
    """Where it needs more registers than a narrow kernel may: a build again
    would be refused as this one is.  SeisSol's order-8 `faceCorrectors` took
    19 s for two of them."""
    gen = _subject(*VOLUME).build('sm_100a', 'cuda')
    assert twice == [32, 32, 8, 8] and gen.built._narrow is not None
    del twice[:]
    monkeypatch.setattr(narrow, 'NEED', 80)
    refused = _subject(*VOLUME).build('sm_100a', 'cuda')
    assert twice == [32, 32, 8]
    assert (refused.built._narrow_refused
            == 'the narrow kernel: over 80 registers a thread')
    alone = _subject(*VOLUME).build('sm_100a', 'cuda', lanes_dispatch='off')
    assert _file(refused) == _file(alone)


def test_a_body_past_help_as_its_loads_are_issued_is_forwarded_no_further(
        twice, monkeypatch):
    """Nor built again.  What the passes behind make of it needs no fewer
    registers, and they took most of the time of a build that was refused:
    SeisSol's order-6 `projectToDR`.  The first kernel is taken whatever it
    needs."""
    asked, ran = [], []
    past_help, forward = ai._past_help, passes.forward_memory
    monkeypatch.setattr(ai, '_past_help', lambda context, body, lanes: (
        asked.append(ai.registers_needed(context, body, lanes)),
        past_help(context, body, lanes))[1])
    monkeypatch.setattr(passes, 'forward_memory', lambda *args, **options: (
        ran.append(options['threads']), forward(*args, **options))[1])
    gen = _subject(*GRAVITY).build('sm_100a', 'cuda')
    moved, need = asked[0], narrow._need(gen.built._narrow)
    assert len(asked) == 2 and need > moved
    for most, builds, reason in (
            (moved, 2, f'{need:.0f}'), (moved - 1, 1, f'over {moved - 1}')):
        del ran[:], twice[:]
        monkeypatch.setattr(narrow, 'NEED', most)
        gen = _subject(*GRAVITY).build('sm_100a', 'cuda')
        assert twice == [16] * 2 + [8] * builds
        # of memory and of registers, in each build
        assert ran == [16] * 4 + [8] * (4 if builds == 2 else 0)
        assert (gen.built._narrow_refused
                == f'the narrow kernel: {reason} registers a thread')


@pytest.mark.oracle
@pytest.mark.parametrize('kernel', (GRAVITY, VOLUME), ids=_ids((GRAVITY,
                                                                VOLUME)))
def test_a_build_cut_short_is_a_whole_one(any_kernel, monkeypatch, kernel):
    """Left without the passes that save most, not without one it needs: how
    long it is may be asked of it."""
    monkeypatch.setattr(narrow, 'NEED', 0)
    subject = _subject(*kernel)
    gen = subject.build('sm_100a', 'cuda')
    assert gen.built._narrow._context.cut_short
    assert subject.judged(gen) == 'right'


def _contributions(count=8, others=0):
    """`C += A_i B`, which merge into one loop, and ahead of them as many
    `E += F_i B` as `others` says, which merge into another."""
    make.pool = {}
    runs = (('E', 'F', 9, others), ('C', 'A', 16, count))
    return [gemm(make(f'{name}{i}', [rows, 7]), make('B', [7, 5]),
                 make(into, [rows, 5]), add=True)
            for into, name, rows, trips in runs for i in range(trips)]


def _sized(others=0, **options):
    gen = Generator(_contributions(others=others), _context(**options))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def _fractions():
    """What the code of `_contributions` is held to, as a share of the
    instruction cache (`Options.merge_icache_fraction`): where its run is
    merged by the code it has then (`merged`), and, where that does not say,
    where the list is too long written out (`over`) and where it is not
    (`fits`)."""
    whole, merged = (_sized(lanes_per_mult=8, merge_variants=merge).built
                     for merge in (False, True))
    hw = whole._context.target.hw
    size, below, least, above = (code_bytes(units, hw) for units in (
        whole.metrics.code_units, merged.metrics.code_units,
        whole._least_written_out(merged),
        merged.metrics.written_code_units))
    assert max(below, least) < size < above < hw.icache_size
    return {'merged': 1e-6, 'fits': (size + above) / 2 / hw.icache_size,
            'over': (max(below, least) + size) / 2 / hw.icache_size}


#: How long a list is expected to be written out, over what its merged build
#: says (`Generator.WRITTEN_OUT_LEAST`): past any cache, and not at all.
LONG, SHORT = 10, 0


@pytest.mark.parametrize('side,expected,builds,past_help', [
    # of the list with its run merged: it is the kernel, and refused
    ('merged', LONG, 2, 1),
    # that one says nothing, and is built in full; the list written out once
    # where it is too long as it is, and where it may fit in full as well
    ('over', LONG, 3, 4), ('fits', LONG, 5, 6),
    # and in full at once where it is not expected to be too long
    ('over', SHORT, 4, 5), ('fits', SHORT, 4, 5), ('fits', None, 4, 5)])
def test_a_probe_past_help_decides_nothing_else(
        any_kernel, twice, monkeypatch, side, expected, builds, past_help):
    """Which runs are merged goes by the code of a build in full.  A narrow
    build past help, taken here all the same, is what it would have been."""
    if expected is not None:
        monkeypatch.setattr(Generator, 'WRITTEN_OUT_LEAST', expected)
    fraction, files = _fractions()[side], []
    for need, count in ((narrow.NEED, builds), (0, past_help)):
        del twice[:]
        monkeypatch.setattr(narrow, 'NEED', need)
        gen = _sized(merge_icache_fraction=fraction)
        assert twice.count(8) == count
        assert (len(gen.built._narrow._descr_list) == 1) is (side != 'fits')
        files.append(_file(gen))
    # Taken, a build past help is not the one in full.
    assert files[0] == files[1] or side == 'merged'


@pytest.mark.parametrize('expected,builds', [
    # every run merged; written out, and that in full; the longer run merged
    (LONG, 2 + 1 + 2 + 2), (SHORT, 2 + 2 + 2)])
def test_a_list_merged_in_part_is_built_in_full(any_kernel, twice, monkeypatch,
                                                expected, builds):
    """Which of its runs are merged goes by the list written out in full, and
    so does the build of that."""
    monkeypatch.setattr(Generator, 'WRITTEN_OUT_LEAST', expected)
    whole = _sized(others=3, lanes_per_mult=8, merge_variants=False).built
    hw = whole._context.target.hw
    size = code_bytes(whole.metrics.code_units, hw)
    budget = next(most for most in range(int(size), 0, -64)
                  if len(whole._runs_to_merge(most, size)) == 4)
    del twice[:]
    gen = _sized(others=3, merge_icache_fraction=budget / hw.icache_size)
    assert len(gen.built._narrow._descr_list) == 4
    assert twice.count(8) == builds


@pytest.mark.parametrize('fails,builds', [
    # ahead of a build, and behind one that was cut short
    ('merging', 2), ('merged', 1 + 2),
    # the run merged, cut short and then in full, and the kernel
    ('written out', 1 + 2 + 2)])
def test_a_list_whose_size_is_asked_for_is_built_in_full(
        any_kernel, twice, monkeypatch, fails, builds):
    """Where merging its runs fails, the list written out alone says what it
    comes to; where that cannot be had, it is the kernel."""
    monkeypatch.setattr(Generator, 'WRITTEN_OUT_LEAST', LONG)
    fraction = _fractions()['over']
    bound, beside = Generator._generate_bound, Generator._build_beside

    def merging(self):
        every = self._merge_within == Generator.EVERY_RUN
        built = None if every and fails == 'merging' else bound(self)
        if every and fails != 'written out':
            raise ValueError('no way to merge it')
        return built

    def written_out(self, probe):
        if self._context.size_alone:
            raise ValueError('no way to say how long it is')
        return beside(self, probe)
    monkeypatch.setattr(Generator, '_generate_bound', merging)
    monkeypatch.setattr(Generator, '_build_beside', written_out)
    monkeypatch.setattr(narrow, 'NEED', 0)
    del twice[:]
    gen = _sized(**(dict(merge_icache_fraction=fraction)
                    if fails == 'written out' else {}))
    assert twice.count(8) == builds
    assert not gen.built._narrow._context.cut_short


def test_a_kernel_that_may_be_cut_is_built_in_full(any_kernel, twice,
                                                   monkeypatch):
    """What its code comes to decides whether it is (`fission='auto'`), and
    each of the pieces may need fewer registers than the whole."""
    monkeypatch.setattr(generators, 'FISSION_PROBE_FLOPS', 0)
    monkeypatch.setattr(narrow, 'NEED', 0)
    make.pool = {}
    chain = [make(f'Q{i}', [41, 7]) for i in range(4)]
    descrs = [gemm(left, make(f'S{i}', [7, 7]), right)
              for i, (left, right) in enumerate(zip(chain, chain[1:]))]
    assert generators.fission_cuts(descrs) == [1, 2]
    gen = Generator(descrs, _context(merge_variants=False))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    assert gen.built._narrow is not None and twice.count(8) == 2


# -- the option --------------------------------------------------------------- #

def test_the_option_takes_auto_and_off(monkeypatch):
    """And is no part of a kernel's options line (`codegen`)."""
    target = _context().target
    default = Options().resolve(target)
    assert default.lanes_dispatch == 'auto'
    resolved = Options(lanes_dispatch='off').resolve(target)
    assert resolved.lanes_dispatch == 'off'
    assert resolved.delta() == default.delta()
    monkeypatch.setenv('TF_LANES_DISPATCH', ' OFF')
    assert Options().resolve(target).lanes_dispatch == 'off'
    monkeypatch.setenv('TF_LANES_DISPATCH', '8')
    with pytest.raises(ValueError):
        Options().resolve(target)


def test_a_kernel_without_a_narrow_one_is_the_same_either_way():
    """The name with it."""
    for kernel in (k for k, reason in KERNELS.items() if reason is not None):
        on, off = _built(kernel), _built(kernel, lanes_dispatch='off')
        assert on.get_base_name() == off.get_base_name(), kernel
        assert _file(on) == _file(off), kernel


# -- both kernels on the oracle ----------------------------------------------- #

@pytest.mark.oracle
@pytest.mark.parametrize('kernel', NARROW, ids=_ids(NARROW))
def test_both_kernels_compute_what_numpy_does(kernel):
    """And the narrow one whatever the caller stores for the operators, of
    which the first one reads every number."""
    gen, subject = _built(kernel), _subject(*kernel)
    slim = gen.built._narrow
    # of every kernel in the file (`Subject.judged`)
    assert subject.judged(gen) == 'right'
    other = copy.copy(subject)
    other.before = {
        alias: 3 * box + 7 if subject.tensors[alias].addressing.kind
        is Addressing.NONE else box for alias, box in subject.before.items()}
    assert other.judged(slim) == 'right'
    assert (other.judged(gen) == 'right') is (kernel in (ROTATION, TURN))

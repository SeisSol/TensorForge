# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a kernel reads of an operand is what the host is told to store.

A build stores the batch's constants as it wants to read them -- an order, a
packing, an interleave -- and states it on the caller's tensors, by which the
host lays them out once the kernel is there (`Tensor.storage_values`, the
frontend's `layout_offerings`).  Neither the text nor the tensors show where
the two part, and there is room for it:

* several generators build one list -- the probes of `merge_variants='auto'`
  and of `fission='auto'`, the list written out, the one with some runs
  merged -- each on the same tensors, and one of them is the kernel;
* a merged run's body reads its members through a stand-in, a tensor of its
  own, and the host stores the members.

SeisSol's order-6 `fluxLocalAll` of the viscoacoustic anelastic system came
out wrong in every value on sm_90, sm_100 and sm_120, its operators read as
the merged build had packed them and stored as the list written out had.

Here small lists take every path to a kernel, on the host oracle, which lays
the constants out as the tensors say (`tools/host/corpus_check.py`), against
NumPy; then what a merged run asks of its members' storage, and what the
generator refuses once a kernel is built (`Generator._check_storage`).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import re
import sys
import warnings

import pytest

from harness.compare import normwise
from tensorforge.analysis import antiunify, families
from tensorforge.analysis.icache import code_bytes
from tensorforge.backend.instructions import abstract_instruction
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.exceptions import GenerationError, InternalError
from tensorforge.common.matrix import keys
from tensorforge.common.matrix.packing import Packing
from tensorforge.common.matrix.spp import BoundingBoxSPP
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators import generator as generator_mod
from tensorforge.generators import rolling
from tensorforge.generators.generator import Generator
from tensorforge.generators.rolling import ForDescr, roll
from tensorforge.reference import kernel_eval
from tensorforge.toolchain import Resources

import seissol_suite
import test_form_dispatch as fd
import test_row_blocks as rb
import test_wrap_outputs_check as woc
from small_lists import N, Operations
from test_merged_rotation import HOST, _wrong
from test_mma_oracle import TOLERANCE

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

ARCH = 'sm_90'

#: The rows of an operator of each family and its columns; the columns of each
#: input it is applied to, and the rows of the one that is applied to it.
ROWS, INNER, COLUMNS, LEFT = ({'F': 12, 'G': 10, 'H': 40}, 8,
                              {'x': 4, 'y': 3}, 6)

#: The first row with a number in column `c` of member `i`: the same for every
#: member, so that one packing fits all; later in later members, which then
#: are packed smaller each by itself than together; and full in the first
#: one, with which no packing saves anything.
PATTERNS = {'alike': lambda c, i: c,
            'some': lambda c, i: min(c, 2 + i),
            'apart': lambda c, i: min(c, 2 * i)}


# --- the lists, as yateto describes them ------------------------------------


@pytest.fixture(autouse=True)
def columns_of_their_own_length(monkeypatch):
    """What this file is about is operators stored each in its own way: a
    column ends where its numbers do, whatever the target's default
    (`Options.pack_reads`)."""
    monkeypatch.setenv('TF_PACK_READS', 'held')


def _tensor(name, box, values=None, shape=None):
    return {'name': name, 'addressing': 'n&+o&' if values is None else '&',
            'residence': 'memory', 'datatype': 'f64',
            'storage': {'shape': list(shape or box), 'type': 'bbox',
                        'start': [0] * len(box), 'sizes': list(box)},
            'values': values, 'alignment': 0,
            'flags': {'temporary': False, 'constant': values is not None}}


def _ref(name, indices, rows, columns):
    return {'name': name, 'indices': indices,
            'bbox': [[0, 0], [rows, columns]], 'offset': [0, 0],
            'offset_from': None, 'sliced': False}


def _numbers(member, rows, first):
    return {'kind': 'entries', 'data': [
        [[r, c], 0.25 + ((7 * r + 3 * c + 5 * member) % 11) / 8]
        for c in range(INNER) for r in range(first(c, member), rows)]}


def described(products, pattern='some', stored=None):
    """`dest += operator(i) source` for every `(dest, operator, i, source)`,
    and `dest += source operator(i)` where the source is a `z`.

    `stored` says how many rows more than a product names are stored of its
    destination, operator and source, by member."""
    tensors, ops = {}, []
    for n, (dest, family, i, source) in enumerate(products):
        operator, one = f'{family}({i})', f'_one{n}'
        rows = ROWS[family]
        left, right = (
            ((source, LEFT, rows), (operator, rows, INNER))
            if source[0] == 'z' else
            ((operator, rows, INNER), (source, INNER, COLUMNS[source[0]])))
        result = (dest, left[1], right[2])
        more = dict(zip((dest, operator, source),
                        stored(i) if stored else (0, 0, 0)))
        for name, extent, columns in (result, left, right):
            extent += more[name]
            tensors[name] = _tensor(
                name, [extent, columns],
                _numbers(i, extent, PATTERNS[pattern])
                if name == operator else None,
                [64, INNER] if stored else None)
        tensors[one] = {'name': one, 'addressing': '', 'residence': 'argument',
                        'datatype': 'f64',
                        'storage': {'shape': [], 'type': 'full'},
                        'alignment': 0,
                        'values': {'kind': 'entries', 'data': [[[], 1.0]]},
                        'flags': {'temporary': False, 'constant': True}}
        ops.append({
            'type': 'multilinear',
            'result': _ref(dest, ['a', 'b'], *result[1:]),
            'args': [_ref(left[0], ['a', 'k'], *left[1:]),
                     _ref(right[0], ['k', 'b'], *right[1:])],
            'condition': [], 'permute': [[0, 1], [0, 1]],
            'target': [[0, -1], [-1, 1]],
            'linear': {'alpha': {'name': one, 'indices': [], 'bbox': None,
                                 'offset': None, 'offset_from': None,
                                 'sliced': False},
                       'add': [0, 1]}})
    return {'version': 7, 'tensors': list(tensors.values()),
            'operations': ops}


def _run(dest, family, members, source):
    return [(dest, family, i, source) for i in members]


def _kernel(products, pattern='some', stored=None):
    return HOST.Kernel(described(products, pattern, stored), Datatype.F64,
                       ARCH)


@pytest.fixture
def builds(monkeypatch):
    """Every generator that builds a body, in turn, and behind them the one
    asked for the kernel: `(built, asked)`."""
    built, asked = [], []
    bound, make = Generator._generate_bound, HOST.Generator

    def recorded(self):
        built.append(self)
        return bound(self)

    def handed(*args, **kwargs):
        asked.append(make(*args, **kwargs))
        return asked[-1]

    monkeypatch.setattr(Generator, '_generate_bound', recorded)
    monkeypatch.setattr(HOST, 'Generator', handed)
    return built, asked


def _runs(gen):
    return sum(isinstance(d, ForDescr) for d in gen._descr_list)


# --- every path to a kernel -------------------------------------------------

#: Two runs that are not one, the first with more to save.
TWO_RUNS = _run('p', 'F', range(5), 'x0') + _run('q', 'G', range(4), 'x1')

#: Where `merge_variants='auto'` has its budget among the sizes it asks for --
#: the list merged, written out, and the merged build with every trip counted
#: (`Generator._auto_merge`) -- and what it then builds: the merged runs of
#: every build, and a star at the one that is the kernel.
PATHS = {
    'merged_at_once': (lambda merged, out, above: 0.3 * merged, '2*'),
    'merged_after_written_out': (lambda merged, out, above:
                                 0.52 * (merged + out) / 2, '2* 0'),
    'one_run_merged': (lambda merged, out, above: 0.76 * out, '2 0 1*'),
    'written_out_by_a_probe': (lambda merged, out, above:
                               (out + above) / 2, '2 0*'),
    'written_out': (lambda merged, out, above: 2 * above, '2 0*'),
}


#: No second kernel of eight lanes: it merges by a budget of its own, and its
#: builds would stand among those that are counted.
ONE_KERNEL = {'lanes_dispatch': 'off'}


def _generated(descrs, **options):
    gen = Generator(descrs, Context(arch=ARCH, backend='cuda',
                                    fp_type=Datatype.F64,
                                    options=Options(**ONE_KERNEL, **options)))
    gen.generate()
    return gen


def _made(pattern, **options):
    return _generated(_kernel(TWO_RUNS, pattern).descrs(), **options)


@functools.lru_cache(maxsize=None)
def _sizes(pattern):
    """The bytes of code `PATHS` chooses a budget by."""
    hw = Context(arch=ARCH, backend='cuda', fp_type=Datatype.F64).target.hw
    merged, out = (_made(pattern, merge_variants=merge).metrics
                   for merge in (True, False))
    return hw.icache_size, [code_bytes(units, hw) for units in (
        merged.code_units, out.code_units, merged.written_code_units)]


def _fraction(path, pattern):
    """The `merge_icache_fraction` that takes `path` with `TWO_RUNS`."""
    capacity, sizes = _sizes(pattern)
    return PATHS[path][0](*sizes) / capacity


@pytest.mark.parametrize('pattern', ['some', 'apart'])
@pytest.mark.parametrize('path, probed', [(path, False) for path in PATHS]
                         + [('merged_after_written_out', True),
                            ('one_run_merged', True)])
def test_every_path_to_a_kernel_computes_what_numpy_does(
        monkeypatch, builds, path, probed, pattern):
    """`probed`, every generator hands its build to the probe `fission='auto'`
    builds whole, which it does not ask for a list this small."""
    if probed:
        monkeypatch.setattr(generator_mod, 'FISSION_PROBE_FLOPS', 0)
    fraction = _fraction(path, pattern)
    built, asked = builds
    built.clear()
    wrong = _wrong(_kernel(TWO_RUNS, pattern),
                   {'merge_icache_fraction': fraction, **ONE_KERNEL})
    gen, = asked
    trace = ' '.join(f'{_runs(b)}{"*" * (b is gen.built)}' for b in built)
    assert trace == PATHS[path][1]
    assert wrong == (0, _runs(gen.built))


def _text(gen):
    """A kernel but for its name and the line of the options asked for."""
    text = re.sub(r'kernel_kernel_[0-9a-f]+', 'K', gen.get_kernel())
    return re.sub(r'\n *// options:[^\n]*', '', text)


@pytest.mark.parametrize('pattern', ['some', 'apart'])
@pytest.mark.parametrize('path', ['merged_after_written_out', 'written_out',
                                  'written_out_by_a_probe'])
def test_a_build_behind_others_is_the_build_that_is_asked_for(path, pattern):
    """Whatever was built before it on the same tensors, it packs them as it
    would have alone."""
    def built(**options):
        gen = _made(pattern, **options)
        return _text(gen), {t.alias: t.storage_map()
                            for d in gen.descr_list for op in d.operations()
                            for t in [view.tensor for view in op.reads()]
                            if t.has_values()}

    by_auto = built(merge_icache_fraction=_fraction(path, pattern))
    merged = path.startswith('merged')
    assert by_auto == built(merge_variants=merged)
    assert (any(order is not None for order in by_auto[1].values())
            == (not merged or pattern == 'some'))


#: A vendor's matrix path that asks for its operator in an order, of single
#: rows in fragments or of quads.
MATRIX = pytest.mark.parametrize('backend, arch, options', [
    ('cuda', 'sm_90', {'tensor_cores': True, 'prepare_operands': True}),
    ('hip', 'gfx90a', {}), ('hip', 'gfx942', {})],
    ids=['sm_90', 'gfx90a', 'gfx942'])


@pytest.fixture
def one_operator(monkeypatch):
    """`p_i += F x_i` for five inputs and one operator, 16 by 16 by 16
    numbers in single precision, the least each of `MATRIX` takes; made for a
    target."""
    monkeypatch.setattr(sys.modules[__name__], 'INNER', 16)
    monkeypatch.setitem(ROWS, 'F', 16)
    monkeypatch.setitem(COLUMNS, 'x', 16)

    def kernel(arch):
        description = described([(f'p{i}', 'F', 0, f'x{i}') for i in range(5)],
                                'apart')
        for tensor in description['tensors']:
            tensor['datatype'] = 'f32'
        return HOST.Kernel(description, Datatype.F32, arch)
    return kernel


def _ordered(kernel, backend, arch, options, **more):
    """A build of `kernel`, and the order its operator is stored in."""
    descrs = kernel(arch).descrs()
    gen = Generator(descrs, Context(
        arch=arch, backend=backend, fp_type=Datatype.F32,
        options=Options(**options, **more)))
    gen.generate()
    return gen.built, descrs[0].ops[0].tensor.storage_order


@MATRIX
def test_the_list_written_out_reads_an_operator_as_the_run_stores_it(
        one_operator, backend, arch, options):
    """An order is offered for the one operation that reads a constant, which
    the run's body is and a product written out, one of five, is not.  It is
    right for all of them, and they keep it."""
    alone, merged, by_auto = (
        _ordered(one_operator, backend, arch, options, merge_variants=merge)
        for merge in (False, True, 'auto'))
    assert [_runs(gen) for gen, _ in (alone, merged, by_auto)] == [0, 1, 0]
    assert alone[1] is None
    assert merged[1] is not None
    assert by_auto[1] == merged[1]


def test_the_list_written_out_computes_with_the_order_of_the_run(one_operator):
    kernel = one_operator('sm_90')
    got, runs = kernel.run({'tensor_cores': True, 'prepare_operands': True})
    errors = normwise(got, kernel.expected())
    assert runs == 0
    assert len(errors) == 5 and max(errors.values()) <= TOLERANCE['s']


@MATRIX
def test_a_list_that_does_not_build_in_the_order_of_the_run(
        monkeypatch, one_operator, backend, arch, options):
    """It is built from the caller's storage, as without the merge decision:
    no default breaks a kernel that builds without it."""
    merged, _ = _ordered(one_operator, backend, arch, options,
                         merge_variants=True)
    hw = merged._context.target.hw
    between = sum(code_bytes(units, hw) for units in (
        merged.metrics.code_units, merged.metrics.written_code_units)) / 2
    bound, refused = Generator._generate_bound, []

    def plain_alone(self):
        if not _runs(self) and self._descr_list[0].ops[0].tensor.storage_order:
            refused.append(self)
            raise InternalError('an order this list has no use for')
        return bound(self)

    monkeypatch.setattr(Generator, '_generate_bound', plain_alone)
    gen, order = _ordered(one_operator, backend, arch, options,
                          merge_icache_fraction=between / hw.icache_size)
    assert len(refused) == 1
    assert _runs(gen) == 0
    assert order is None


def test_the_twin_without_the_reads_ahead_starts_where_the_kernel_did(
        monkeypatch):
    """`Options.wrap_outputs`, its reads taken and refused by a compiler that
    is stood in for: the kernel is the twin built then, with stand-ins of its
    own, made of members that are stored as the caller has them again."""
    kernel = _kernel(_run('p', 'F', range(4), 'x')
                     + [('q', 'G', 0, 'y'), ('r', 'H', 0, 'x')])
    monkeypatch.setattr(abstract_instruction, 'output_price',
                        lambda *args: lambda body, image: None)
    woc._compiler(monkeypatch, Resources(255, 548, 2), Resources(230, 0, 2))
    refused, never = (_generated(kernel.descrs(), merge_variants=True,
                                 wrap_outputs=how) for how in ('auto', 'never'))
    assert 'refused' in woc._checked(refused)[-1]
    assert _runs(refused.built) == 1
    assert _text(refused) == _text(never)
    assert _wrong(kernel, {'merge_variants': True,
                           'wrap_outputs': 'auto'}) == (0, 1)


def test_a_section_built_again_reads_what_is_stored(monkeypatch):
    """A tighter packing (`Generator._tighten_packing`), and then none of the
    operators in shared memory: a section is built once per form, and the
    operands are stored for the one that is kept."""
    place, tried = Generator._place_section, []

    def refuse_preloaded(self, index):
        tried.append(self._pack_level)
        return not self._section.preload and place(self, index)

    monkeypatch.setattr(Generator, '_place_section', refuse_preloaded)
    # The tightest form counts bits, which the oracle has no function for.
    monkeypatch.setitem(kernel_eval._GLOBALS, '__popc',
                        lambda word: int(word).bit_count())
    assert _wrong(_kernel(TWO_RUNS), {
        'merge_variants': False, 'pack_operands': 'fit',
        'preload_globals': True}) == (0, 0)
    assert len(set(tried)) > 1


def test_the_kernel_small_batches_run_reads_what_the_other_stores(monkeypatch):
    """`Options.form_dispatch`: built beside the multi-element form from
    copies of the operands.  Its own generator holds its text to the copies,
    and `Generator._adoption` those to the operands -- but the operators,
    which it reads from tables of its own: the lift packed, where the form
    has its nonzeros in the text."""
    check, asked = Generator._check_storage, []

    def recorded(self):
        asked.append(self.built)
        return check(self)

    monkeypatch.setattr(Generator, '_check_storage', recorded)
    gen = fd.me._generate(fd._read(fd.CORRECTOR, 'acoustic'),
                          fd._context(**dict(fd.PALU)))
    small = gen.built._small
    assert small in asked and asked[-1] is gen.built
    stored = {tensor.alias: state
              for tensor, state in gen.built._stored_operands().values()}
    read = {tensor.alias: state for section in small._sections
            for tensor, state in section.stored.values()}
    own = {tensor.alias for tensor, _ in small._stored_operands().values()
           if id(tensor) in small._own_tables}
    assert read['traceLift(0)'] != stored['traceLift(0)']
    assert 'traceLift(0)' in own
    passed = (read.keys() & stored.keys()) - own
    assert passed and all(stored[name] == read[name] for name in passed)


@pytest.mark.slow
@pytest.mark.parametrize('arch', ['sm_90', 'sm_120'])
@pytest.mark.parametrize('precision', ['d', 's'])
def test_the_viscoacoustic_flux_computes_what_numpy_does(precision, arch):
    """SeisSol's `fluxLocalAll` at order 6, by its defaults: the merged build
    handed on by the probe that made it, and taken over behind the list
    written out."""
    system = 'viscoacoustic-linearckanelastic'
    kernel = HOST.Kernel(seissol_suite.description(
        system, f'{system}-o6-{precision}', 'gpu_fluxLocalAll'),
        rb._dtype(precision), arch)
    assert _wrong(kernel, {}) == (0, 1)


# --- what a merged run reads its members as ---------------------------------

#: Two runs over the same operators, or one and a product that stands alone:
#: neither sees what the other's readers do with them.
SHARED = {
    'the_same': _run('p', 'F', range(4), 'x') + _run('q', 'F', range(4), 'y'),
    'fewer': _run('p', 'F', range(5), 'x') + _run('q', 'F', range(1, 4), 'y'),
    'more': _run('q', 'F', range(1, 4), 'y') + _run('p', 'F', range(5), 'x'),
    'one_ahead': _run('q', 'F', [2], 'y') + _run('p', 'F', range(4), 'x'),
    'one_behind': _run('p', 'F', range(4), 'x') + _run('q', 'F', [2], 'y'),
    # a reader for which no order of the rows is of use
    'one_from_the_left': _run('p', 'H', range(4), 'x') + [('q', 'H', 2, 'z')],
}


@pytest.mark.parametrize('pattern, options', [
    ('alike', {}), ('some', {}), ('apart', {}), ('some', {'fission': 2}),
    ('some', {'prepare_operands': True})],
    ids=['alike', 'some', 'apart', 'cut', 'prepared'])
@pytest.mark.parametrize('name', sorted(SHARED))
def test_a_constant_read_under_two_names_is_stored_for_both(name, pattern,
                                                            options):
    runs = 1 if name.startswith('one') else 2
    assert _wrong(_kernel(SHARED[name], pattern),
                  {'merge_variants': True, **options}) == (0, runs)


@pytest.mark.parametrize('options', [{}, {'prepare_operands': True}],
                         ids=['packed', 'interleaved'])
def test_a_run_alone_with_its_operators_stores_them(builds, options):
    """What its members are stored as, the stand-in is read as: the packing
    or the interleave, without the order that comes with it."""
    kernel = _kernel(_run('p', 'H' if options else 'F', range(4), 'x'))
    assert _wrong(kernel, {'merge_variants': True, **options}) == (0, 1)
    gen, = builds[1]
    loop, = [d for d in gen.descr_list if isinstance(d, ForDescr)]
    stand_in, = [v.stand_in.tensor for v in loop.variants()]
    how = 'simt_interleave' if options else 'packing'
    assert getattr(stand_in, how) is not None
    assert stand_in.storage_order is None
    for member in stand_in.variant_members:
        assert getattr(member, how) == getattr(stand_in, how)
        assert member.storage_order is not None


def _in_blocks(precision, count=3):
    """`count` stacks of face traces, `C_i[m,q,f] = A_i[m,f,k] I[k,q]`, each
    one a product of its own over the same input: `legalize` restates every
    one with the output in blocks of rows."""
    tensors, ops = {}, []
    for i in range(count):
        one = copy.deepcopy(rb._description(2, precision))
        names = {'faceTracesBlock': f'C({i})', 'rTStack': f'A({i})'}
        for t in one['tensors']:
            t['name'] = names.get(t['name'], t['name'])
            if t['name'].startswith('A'):
                t['values']['data'] = [[[v * (1 + i) for v in row]
                                        for row in face]
                                       for face in t['values']['data']]
            tensors[t['name']] = t
        op, = one['operations']
        for view in [op['result'], *op['args']]:
            view['name'] = names.get(view['name'], view['name'])
        ops.append(op)
    return HOST.Kernel({'version': 8, 'tensors': list(tensors.values()),
                        'operations': ops}, rb._dtype(precision), ARCH)


@pytest.fixture
def small_faces(monkeypatch):
    monkeypatch.setitem(rb.ORDERS, 2, (3, 4))


@pytest.mark.parametrize('merge', [True, False])
@pytest.mark.parametrize('precision', ['d', 's'])
def test_a_run_writes_its_members_in_the_blocks_they_are_stored_in(
        small_faces, precision, merge):
    assert _wrong(_in_blocks(precision), {'merge_variants': merge}) == \
        (0, int(merge))


#: Rows a member has stored beyond the ones that are named, by what they are
#: of: the destination, the operator and the source.
STORED = {'destination': lambda i: (2 * i, 0, 0),
          'operator': lambda i: (0, 2 * i, 0),
          'source': lambda i: (0, 0, 2 * i),
          'every_one_alike': lambda i: (2, 4, 6)}


@pytest.mark.parametrize('merge', [True, False])
@pytest.mark.parametrize('name', sorted(STORED))
def test_members_stored_over_boxes_of_their_own_are_no_run(name, merge):
    """Read over one window and addressed over the box it is a part of."""
    products = [(f'p{i}', 'F', i, f'x{i}') for i in range(4)]
    alike = name == 'every_one_alike'
    assert _wrong(_kernel(products, 'alike', STORED[name]),
                  {'merge_variants': merge}) == (0, int(merge and alike))


#: A storage a caller may have given the members, or a build before this one
#: that nobody undid.  The order leaves out the first row's cell of column 1,
#: zero in every member, which a stand-in has no numbers to prove.
STATED = {
    'storage_parts': 2, 'storage_planar': True,
    'storage_order': tuple(c for c in reversed(range(12 * INNER)) if c != 12),
    'simt_interleave': (4, 2, 16), 'slot_major': (4, INNER),
    'storage_surface': (64, 32),
    'packing': Packing('rows', 12, INNER, [0] * INNER, [12] * INNER,
                       [12 * c for c in range(INNER)]),
    'packing_table': 'numbers', 'packing_table_param': False,
    'row_blocks': (6, INNER)}


@pytest.mark.parametrize('field', keys.STORAGE_FIELDS)
def test_a_stand_in_is_stored_as_every_member_or_there_is_none(field):
    def products(stated):
        """Six of them, the operators of `stated` stored so."""
        descrs = DescriptionReader(None, {}).read(
            described(_run('p', 'F', range(6), 'x')))[0]
        for i in stated:
            setattr(descrs[i].ops[0].tensor, field, STATED[field])
        return descrs

    alike, = roll(products(range(6)), min_count=3)
    stand_in, = alike.stand_ins()
    assert getattr(stand_in.tensor, field) == STATED[field]
    assert [d.iterations for d in roll(products(range(3)), min_count=3)] == \
        [3, 3]
    assert not any(isinstance(d, ForDescr)
                   for d in roll(products([1, 2, 4]), min_count=3))
    apart = antiunify.anti_unify([[d] for d in products([1])[:2]])
    assert apart.where == 'operand.stored'


def test_a_run_that_is_written_out_is_read_by_its_members(monkeypatch):
    """A list handed in rolled, to a generator that emits no loop: nobody
    reads the stand-in, whatever its members are stored as."""
    kernel = _kernel(_run('p', 'F', range(5), 'x'))
    rolled = roll(kernel.descrs())
    loop, = rolled
    stand_in, = loop.stand_ins()
    monkeypatch.setattr(kernel, 'descrs', lambda: rolled)
    assert _wrong(kernel, {'merge_variants': False}) == (0, 1)
    assert stand_in.tensor.storage_order is None
    assert None not in {member.storage_order
                        for member in stand_in.tensor.variant_members}


# --- what is refused --------------------------------------------------------

#: What `Generator._check_storage` says, ahead of the fields.
APART = 'stored otherwise than the host is told to store it '


def _refused(kernel, options, what):
    """A build that is stopped for what it names."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(InternalError, match=f'{APART}.*{what}'):
            kernel.run(options)


@pytest.mark.parametrize('merge', [True, False])
@pytest.mark.parametrize('field', keys.STORAGE_FIELDS)
def test_an_operand_stored_anew_behind_the_build_is_refused(field, merge):
    """Read by its own name and as a member of a run, whose stand-in goes on
    saying what the body reads."""
    descrs = _kernel(_run('p', 'F', range(4), 'x')).descrs()
    operator = descrs[2].ops[0].tensor
    gen = _generated(descrs, merge_variants=merge, pack_operands='off')
    assert _runs(gen) == merge
    gen._check_storage()
    setattr(operator, field, STATED[field])
    with pytest.raises(InternalError, match=(
            re.escape(f'reads {operator.alias} ')
            + 'as a member of a merged run ' * merge
            + re.escape(f'{APART}({field})'))):
        gen._check_storage()


def test_a_kernel_taken_over_without_its_storage_is_refused(monkeypatch):
    fraction = _fraction('written_out_by_a_probe', 'some')
    monkeypatch.setattr(Generator, '_restore_storage', lambda self: None)
    _refused(_kernel(TWO_RUNS), {'merge_icache_fraction': fraction},
             'packing')


def test_a_build_on_what_another_stored_is_refused(monkeypatch):
    """What the list written out leaves on the members of the one run that is
    merged behind it, with a stand-in that knows nothing of it: built
    written out, as wherever merging by default fails."""
    fraction = _fraction('one_run_merged', 'apart')
    monkeypatch.setattr(Generator, '_build_beside',
                        lambda self, other: other.generate())
    monkeypatch.setattr(keys, 'STORAGE_FIELDS', ())
    monkeypatch.setattr(rolling, 'STORAGE_FIELDS', ())
    with pytest.warns(generator_mod.MergeFallbackWarning,
                      match='stored otherwise than the host'):
        assert _wrong(_kernel(TWO_RUNS, 'apart'),
                      {'merge_icache_fraction': fraction}) == (0, 0)


def test_two_names_storing_a_constant_each_for_itself_are_refused(
        monkeypatch):
    monkeypatch.setattr(generator_mod, 'read_by_names', lambda descrs: {})
    _refused(_kernel(SHARED['fewer']), {'merge_variants': True}, 'packing')


def test_a_stand_in_that_knows_nothing_of_the_blocks_is_refused(
        monkeypatch, small_faces):
    monkeypatch.setattr(rolling, 'STORAGE_FIELDS', ())
    _refused(_in_blocks('d'), {'merge_variants': True}, 'row_blocks')


def test_a_run_over_members_of_different_boxes_is_refused(monkeypatch):
    key = antiunify.operand_key

    def by_the_window_alone(view):
        return dataclasses.replace(key(view), stored=())

    monkeypatch.setattr(antiunify, 'operand_key', by_the_window_alone)
    monkeypatch.setattr(families, 'operand_key', by_the_window_alone)
    products = [(f'p{i}', 'F', i, f'x{i}') for i in range(4)]
    for name in ('destination', 'operator', 'source'):
        _refused(_kernel(products, 'alike', STORED[name]),
                 {'merge_variants': True}, 'bbox')


# --- what is written ---------------------------------------------------------

#: Three to five cells a column, the others zero.
BAND = [(i, j) for j in range(N) for i in range(N) if abs(i - j) <= 2]


def _added(ops):
    ops.product('Y', 'T', 'B', add=True)


def _a_slice(ops):
    ops.product('Y', 'T', 'B', at=(1, 1, 5, 4))


#: Each reads the temporary `T` and leaves something in `Y`.
RESULTS = {'a_product': lambda ops: ops.product('Y', 'T', 'B'),
           'a_sum': _added, 'a_slice': _a_slice,
           'a_maximum': lambda ops: ops.maximum('Y', 'T', 'B')}


def _written(result='a_product', **kwargs):
    """`T = A X`, and a result `Y` of it."""
    ops = Operations(temporaries='T', **kwargs)
    ops.product('T', 'A', 'X')
    RESULTS[result](ops)
    return ops


@pytest.mark.parametrize('arch, backend', [
    ('sm_90', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi')])
@pytest.mark.parametrize('name, result', [
    *(('Y', result) for result in sorted(RESULTS)), ('T', 'a_product')])
def test_no_result_goes_into_a_tensor_stored_by_some_cells(name, result,
                                                           arch, backend):
    """The caller's and the kernel's own."""
    with pytest.raises(GenerationError, match=(
            f'^{name}: a result cannot go into a tensor that is stored by '
            f'{len(BAND)} of its cells alone')):
        _written(result, cells={name: BAND}).build(arch, backend=backend)


@pytest.mark.parametrize('field, value, how', [
    ('storage_order', tuple(reversed(range(N * N))), 'in an order of its own'),
    ('storage_parts', 2, 'with 2 numbers an element'),
    ('packing', Packing('rows', N, N, [0] * N, [N] * N,
                        [N * c for c in range(N)]), 'packed')])
def test_no_result_goes_into_a_tensor_stored_for_a_reader(field, value, how):
    ops = _written()
    setattr(ops.tensors['Y'], field, value)
    with pytest.raises(GenerationError, match=(
            f'^Y: a result cannot go into a tensor that is stored {how};')):
        ops.build()


@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_a_pattern_that_is_the_box_is_stored_as_the_box(arch):
    """The rows 2 to 6 of `Y` by the pattern as by the box, and the cells of
    an operand by the pattern alone."""
    ops = _written(stored={'Y': ([2, 0], [7, N])}, cells={'X': BAND})
    tensor = ops.tensors['Y']
    tensor.spp = BoundingBoxSPP(tensor.get_bbox())
    assert not tensor.is_dense() and tensor.stored_otherwise() is None
    assert ops.tensors['X'].stored_otherwise() is not None
    assert ops.wrong(arch) == {}


# --- what the kernel's own context says --------------------------------------


def test_a_file_takes_the_headers_of_the_kernel_it_holds():
    """Which may be another generator's, with options of its own
    (`Generator._autotune`): on PVC a DPAS or a block read needs a header the
    caller's options do not."""
    descrs = _kernel(_run('p', 'F', range(3), 'x')).descrs()

    def made(**options):
        return Generator(descrs, Context(
            arch='pvc', backend='oneapi', fp_type=Datatype.F64,
            options=Options(**options)))

    plain = {'sycl_split_broadcast': 0, 'spmd_block_runs': False,
             'crosslane_pins': 'none'}
    asked, pick = made(**plain), made(**plain, sycl_dpas=True)
    alone = asked.get_target_headers()
    asked._hand_over(pick)
    assert asked.get_target_headers() == pick._context.target.headers()
    assert asked.get_target_headers() != alone

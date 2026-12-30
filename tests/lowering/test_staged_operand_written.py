# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A tensor of the caller's that an operation reads staged in shared memory,
and a later operation of the section writes: the write reaches the tensor.

NVIDIA reads an operand without the destination's lead index staged in
shared memory, and so does the explicit vector
(`placement.legal_operand_placements`: shared memory alone where the
vendor's `broadcast_without_staging` is off), and from then on the copy
stands for the tensor in the scope
(`MultilinearBuilder._make_loader_and_symbol`), so that what reads it again
finds it there.  A later accumulation into the tensor found its destination
through the scope as well (`_get_target_symbol`, `_make_store`) and wrote
the copy -- which nothing writes back.  SeisSol's curvilinear derivative
reads `Q` so (`kDivMT(d) Q`, the nodal branch's `--curvilinear`) and adds
`materialProject volumeAtPoints` into it last: the caller's `Q` came back as
it went in, on every NVIDIA target and under the explicit vector, and the
fused viscoelastic derivative's under the explicit vector.  The two
operations alone (`READ_THEN_ADDED`) do the same.

The result now goes to the tensor's storage, and into the copy as well: a
read behind the write in the section finds the new value there (`AFTER`),
where a read of global memory would follow other lanes' stores that nothing
within a section orders.

AMD's targets read such an operand across the lanes, from registers each
operation loads for itself or where it lies, and store the tensor alone: the
same kernels, the same numbers.

The same holds of whatever writes the tensor: a pointwise operation and a
reduction, which stored their result into the copy alone, and an operation
that writes a part of it, whose cells have to land where the copy has them --
in the tensor's coordinates, which are not the accumulator's where that part
begins past the origin -- with the zeros an assignment owes past what it
computes (`PARTS`).

And of a merged run, which writes through a pointer that a table picks for the
trip (`RUNS`).  The table took the copy of a tensor staged ahead of the run
for the tensor, and an operand that a trip staged for itself had its copy
bound in the place of that pointer.  The result stayed in shared memory
either way.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import lzma
import re
import sys
import warnings
from unittest import mock

import pytest

from harness import places
from small_lists import Operations
from harness.compare import apart
from tensorforge.backend.instructions.ptr_manip import VariantLoop
from tensorforge.backend.symbol import SymbolType
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator

ROOT = places.ROOT
HOST = ROOT / 'tools' / 'host'
if str(HOST) not in sys.path:
    sys.path.insert(0, str(HOST))
import corpus_check  # noqa: E402

F64 = Datatype.F64
NVIDIA = ('sm_80', 'sm_90a', 'sm_100a', 'sm_120')
AMD = ('gfx90a', 'gfx942', 'gfx950', 'gfx1100', 'gfx1150', 'gfx1201',
       'gfx1250', 'gfx1251')
N = 8
# No hyphen: seissol_suite takes every `*-*.json.xz` there for a system's.
FIXTURE = (places.TESTS / 'fixtures' / 'seissol'
           / 'stagedreads.json.xz')


def _tensor(name, shape, kind='in'):
    return {'name': name, 'addressing': 'n*N+o&' if kind == 'tmp' else 'n&+o&',
            'residence': 'memory', 'datatype': 'f64',
            'storage': {'shape': shape, 'type': 'bbox',
                        'start': [0] * len(shape), 'sizes': shape},
            'values': None, 'alignment': 0,
            'flags': {'temporary': kind == 'tmp', 'constant': False}}


def _scalar(name):
    return {'name': name, 'addressing': '', 'residence': 'argument',
            'datatype': 'f64', 'storage': {'shape': [], 'type': 'full'},
            'alignment': 0, 'values': {'kind': 'entries', 'data': [[[], 1.0]]},
            'flags': {'temporary': False, 'constant': True}}


def _ref(name, upper, offset=None):
    offset = offset or [0, 0]
    return {'name': name, 'indices': None, 'bbox': [[0, 0], upper],
            'offset': offset, 'offset_from': None, 'sliced': any(offset)}


def _product(dest, a, b, alpha, add):
    """`dest[i, j] (+)= a[i, k] b[k, j]`."""
    dest, a, b = dict(dest), dict(a), dict(b)
    dest['indices'], a['indices'], b['indices'] = ['i', 'j'], ['i', 'k'], \
        ['k', 'j']
    return {'type': 'multilinear', 'result': dest, 'args': [a, b],
            'condition': [], 'permute': [[0, 1], [0, 1]],
            'target': [[0, -1], [-1, 1]],
            'linear': {'alpha': {'name': alpha, 'indices': [], 'bbox': None,
                                 'offset': None, 'offset_from': None,
                                 'sliced': False}, 'add': add}}


def _two_operations(after=False, slices=False):
    """`T = A X`, then `X += B T`: `X` read without the lead index -- the
    second operand -- and added into later.  `after`: `Y = C X` behind,
    which reads `X` again; `slices`: the add in two slices of rows."""
    tensors = [_tensor('A', [N, N]), _tensor('X', [N, N]),
               _tensor('T', [N, N], 'tmp'), _scalar('_scalar0'),
               _scalar('_scalar1'), _scalar('_scalar2')]
    whole = [N, N]
    operations = [_product(_ref('T', whole), _ref('A', whole), _ref('X', whole),
                           '_scalar0', False)]
    if slices:
        half = N // 2
        tensors += [_tensor('B', [half, N]), _tensor('D', [half, N])]
        operations += [
            _product(_ref('X', [half, N]), _ref('B', [half, N]),
                     _ref('T', whole), '_scalar1', True),
            _product(_ref('X', [half, N], [half, 0]), _ref('D', [half, N]),
                     _ref('T', whole), '_scalar2', True)]
    else:
        tensors.append(_tensor('B', [N, N]))
        operations.append(_product(_ref('X', whole), _ref('B', whole),
                                   _ref('T', whole), '_scalar1', True))
    if after:
        tensors += [_tensor('C', [N, N]), _tensor('Y', [N, N])]
        operations.append(_product(_ref('Y', whole), _ref('C', whole),
                                   _ref('X', whole), '_scalar2', False))
    return {'version': 7, 'tensors': tensors, 'operations': operations}


READ_THEN_ADDED = _two_operations()
AFTER = _two_operations(after=True)
SLICES = _two_operations(slices=True)


def _single(description):
    """The same operations over tensors in single precision."""
    return json.loads(json.dumps(description).replace('"f64"', '"f32"'))


@functools.lru_cache(maxsize=None)
def _blob():
    return json.loads(lzma.open(FIXTURE, 'rt').read())


def _captured(capture):
    """The capture's derivative and its precision."""
    entry = _blob()['captures'][capture]
    dtype = Datatype.F64 if entry['config']['precision'] == 'd' else \
        Datatype.F32
    return entry['descriptions']['gpu_derivative'], dtype


def _backend(arch):
    return 'hip' if arch in AMD else 'cuda'


@contextlib.contextmanager
def _runs_on(arch):
    """`corpus_check.Kernel` builds for CUDA and has the oracle's lanes in one
    warp.  For AMD's targets the build names HIP, and the lanes are in waves
    of the target's."""
    context, evaluate = corpus_check.Context, corpus_check.kernel_eval
    if _backend(arch) == 'cuda':
        yield
        return
    wave = Context(arch=arch, backend='hip',
                   fp_type=F64).target.hw.vec_unit_length
    with mock.patch.object(
            corpus_check, 'Context',
            lambda **asked: context(**{**asked, 'backend': 'hip'})), \
        mock.patch.object(
            evaluate, 'evaluate_wave',
            functools.partial(evaluate.evaluate_wave, wave=wave)):
        yield


def _right(description, dtype, arch, only=None, **options):
    """Every output of the build on the host oracle NumPy's -- or the one
    named `only` -- from the same memory (`corpus_check.Kernel`)."""
    kernel = corpus_check.Kernel(copy.deepcopy(description), dtype, arch)
    assert kernel.unevaluable is None
    want = kernel.expected()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        with _runs_on(arch):
            got, _ = kernel.run(options)
    for alias in sorted({a for a, _ in want if only in (None, a)}):
        keys = [k for k in want if k[0] == alias]
        scale = max(abs(want[k]) for k in keys) or 1.0
        wrong = [k for k in keys if apart(got[k], want[k]) > 1e-9 * scale]
        assert not wrong, (alias, len(wrong), len(keys), wrong[:3])


def _built(description, dtype, arch, backend):
    """The build and the names of the tensors' buffers, by alias."""
    descrs = DescriptionReader(None, {}).read(copy.deepcopy(description))[0]
    generator = Generator(descrs, Context(arch=arch, backend=backend,
                                          fp_type=dtype, options=Options()))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        generator.generate()
    names = {m.tensor.alias: m.tensor.name for d in generator.descr_list
             for op in d.operations() for m in op.matrix_list()
             if hasattr(m, 'tensor')}
    return generator.get_kernel(), names


def _stores_to(kernel, name):
    """The statements of `kernel` that store into tensor `name`'s buffer
    through a binding of it: an element assigned or added to, a vector
    copied there (`copy_to`, the explicit vector), an atomic, a bulk or
    asynchronous store."""
    bindings = set(re.findall(r'\b(\w+)\s*=\s*[^;=]*&' + re.escape(name)
                              + r'\[', kernel)) | {name}
    out = []
    for line in kernel.splitlines():
        s = line.strip()
        if s.startswith('//'):
            continue
        for b in bindings:
            b = re.escape(b)
            if (re.search(r'\b' + b + r'\[[^\]]*\]\s*(=|\+=)[^=]', s)
                    or re.search(r'\.copy_to\(\s*' + b + r'\b', s)
                    or re.search(r'atomic\w*\(\s*&\s*' + b + r'\[', s)
                    or re.search(r'(bulk|async|store|scatter)\w*'
                                 r'(<[^>]*>)?\(\s*&?\s*' + b + r'\b', s,
                                 re.I)):
                out.append(s)
                break
    return out


@pytest.mark.parametrize('arch', NVIDIA + AMD)
def test_the_two_operations_write_the_tensor(arch):
    """`X` is NumPy's `X + B A X` on the oracle -- not `X` as it went in --
    and the kernel stores into its buffer."""
    _right(READ_THEN_ADDED, F64, arch)
    kernel, names = _built(READ_THEN_ADDED, F64, arch, _backend(arch))
    assert _stores_to(kernel, names['X'])


def test_the_two_operations_without_tensor_cores():
    _right(READ_THEN_ADDED, F64, 'sm_100a', tensor_cores=False)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a', *AMD])
def test_a_read_behind_the_write_finds_the_new_value(arch):
    """`Y = C X` behind the add reads `X` where the scope has it, the copy,
    which the add wrote as well: `Y` is NumPy's, from the new `X`.  `Y`
    alone: that `X` itself is NumPy's the other tests say."""
    _right(AFTER, F64, arch, only='Y')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a', *AMD])
def test_an_add_in_slices_writes_every_slice(arch):
    """The add into `X` in two slices of rows, each into its place in the
    copy (`SectionPlan.written_in_slices`), and each into `X`."""
    _right(SLICES, F64, arch)


@pytest.mark.parametrize('description', [READ_THEN_ADDED, AFTER, SLICES],
                         ids=['added', 'read again', 'slices'])
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx950'])
def test_through_the_matrix_instructions(arch, description):
    """The three lists in single precision, where CDNA multiplies with MFMAs:
    each reads its operand from the registers of the lanes that loaded it."""
    description = _single(description)
    _right(description, Datatype.F32, arch)
    kernel, _ = _built(description, Datatype.F32, arch, 'hip')
    assert '__builtin_amdgcn_mfma_f32' in kernel


@pytest.mark.oracle
@pytest.mark.parametrize('arch', NVIDIA + AMD)
def test_the_curvilinear_derivative(arch):
    """SeisSol's curvilinear derivative (nodal branch, order 4, single):
    `Q` NumPy's after `Q += materialProject volumeAtPoints` -- not `Q` as it
    went in -- and `I` and `dQ` NumPy's as before."""
    description, dtype = _captured('curv-elastic-o4-s')
    _right(description, dtype, arch)


@pytest.mark.parametrize('capture', ['curv-elastic-o4-s',
                                     'viscfused-viscoelastic-o6-s',
                                     'READ_THEN_ADDED'])
def test_the_explicit_vector_stores_the_tensor(capture):
    """Under the explicit vector, which the host oracle does not run: the
    tensor added into -- `Q` of the two derivatives, `X` of the two
    operations -- is stored into its own buffer, not into the copy alone."""
    if capture == 'READ_THEN_ADDED':
        description, dtype, alias = READ_THEN_ADDED, F64, 'X'
    else:
        (description, dtype), alias = _captured(capture), 'Q'
    kernel, names = _built(description, dtype, 'pvc', 'esimd')
    assert _stores_to(kernel, names[alias])


# -- other operations than a contraction ------------------------------------- #

#: A slice: four rows from the third on, six columns from the second on.
PART = (2, 1, 4, 6)


def _by_a_pointwise_operation(ops):
    ops.product('D', 'A', 'X')
    ops.maximum('X', 'X', 'Y')
    ops.product('E', 'A', 'X')


def _by_a_pointwise_operation_last(ops):
    ops.product('D', 'A', 'X')
    ops.maximum('X', 'X', 'Y')


def _by_a_pointwise_operation_in_a_slice(ops):
    ops.product('D', 'A', 'X')
    ops.maximum('X', 'X', 'Y', at=PART)
    ops.product('E', 'A', 'X')


def _by_a_reduction(ops):
    ops.product('y', 'A', 'x')
    ops.largest('x', 'B')
    ops.product('z', 'A', 'x')


ELEMENTWISE = [_by_a_pointwise_operation, _by_a_pointwise_operation_last,
               _by_a_pointwise_operation_in_a_slice, _by_a_reduction]


# -- and parts of a tensor --------------------------------------------------- #

def _staged_and_written_over_a_slice(ops):
    ops.product('D', 'F', 'X', of=PART)
    ops.product('X', 'B', 'Y', at=PART)
    ops.product('E', 'F', 'X', of=PART)


def _staged_over_a_slice_and_written_whole(ops):
    ops.product('D', 'F', 'X', of=PART)
    ops.product('X', 'B', 'Y')
    ops.product('E', 'A', 'X')


def _staged_whole_and_written_over_a_slice(ops):
    ops.product('D', 'A', 'X')
    ops.product('X', 'B', 'Y', at=PART)
    ops.product('E', 'A', 'X')


def _written_in_fewer_rows_than_it_has(ops):
    """`G` holds four rows, and the assignment owes `X` zeros in the rest."""
    ops.product('D', 'A', 'X')
    ops.product('X', 'G', 'Y')
    ops.product('E', 'A', 'X')


def _stored_over_a_box_of_its_own(ops):
    ops.product('D', 'A', 'S')
    ops.product('S', 'B', 'Y')
    ops.product('E', 'A', 'S')


def _a_temporary_over_a_slice(ops):
    """`W` has its buffer alone, which its reader addresses as `W`."""
    ops.product('W', 'B', 'Y', at=PART)
    ops.product('E', 'F', 'W', of=PART)


def _a_temporary_over_a_slice_by_a_pointwise_operation(ops):
    ops.maximum('W', 'B', 'Y', at=PART)
    ops.product('E', 'F', 'W', of=PART)


PARTS = [_staged_and_written_over_a_slice,
         _staged_over_a_slice_and_written_whole,
         _staged_whole_and_written_over_a_slice,
         _written_in_fewer_rows_than_it_has, _stored_over_a_box_of_its_own,
         _a_temporary_over_a_slice,
         _a_temporary_over_a_slice_by_a_pointwise_operation]


def _operations(stated):
    ops = Operations(temporaries='W', shapes={'F': (N, PART[2])},
                     stored={'G': ([0, 0], [4, N]), 'S': ([1, 2], [7, 8])})
    stated(ops)
    return ops


@pytest.mark.parametrize('stated', ELEMENTWISE + PARTS,
                         ids=lambda f: f.__name__[1:])
def test_what_is_written_is_what_the_tensor_and_its_readers_see(stated):
    assert _operations(stated).wrong('sm_90') == {}


@pytest.mark.parametrize('arch', ['sm_80', 'sm_100', 'sm_120'])
@pytest.mark.parametrize('stated', [_by_a_pointwise_operation,
                                    _staged_and_written_over_a_slice],
                         ids=lambda f: f.__name__[1:])
def test_so_it_is_on_the_other_parts(stated, arch):
    assert _operations(stated).wrong(arch) == {}


@pytest.mark.parametrize('options', [
    {'tensor_cores': True, 'mma_fragment_ld': True}, {'stage_row_bytes': 128}],
    ids=['rows a store pads', 'rows both pad'])
def test_the_rest_of_the_copy_stays_where_its_transfer_put_it(options):
    """A store that defines a buffer lays it out, and pads its rows for the
    matrix instructions, which the transfer into a copy does not.  One that
    writes a slice of a copy goes by the rows the copy has."""
    ops = _operations(_staged_whole_and_written_over_a_slice)
    assert ops.wrong('sm_90a', **options) == {}


@pytest.mark.parametrize('stated,written', [
    (_by_a_pointwise_operation, 'X'), (_by_a_reduction, 'x')],
    ids=lambda v: v.__name__[1:] if callable(v) else v)
def test_the_explicit_vector_stores_it_too(stated, written):
    ops = _operations(stated)
    kernel = ops.build('pvc', 'esimd').get_kernel()
    assert _stores_to(kernel, ops.tensors[written].name)


# -- and by a merged run ------------------------------------------------------ #

def _a_run_writes_it(ops):
    """The first operation stages `Z`.  The three behind it differ in their
    operands alone: a loop, which writes `Z`, `V` and `D` through the pointer
    that a table picks for the trip."""
    ops.product('U', 'A', 'Z', add=True)
    ops.product('Z', 'B', 'X')
    ops.product('V', 'B', 'U')
    ops.product('D', 'A', 'V')


def _a_run_adds_to_it(ops):
    ops.product('U', 'A', 'Z')
    ops.product('Z', 'B', 'X', add=True)
    ops.product('V', 'B', 'U', add=True)
    ops.product('D', 'A', 'V', add=True)


def _a_run_writes_it_and_it_is_read_again(ops):
    _a_run_writes_it(ops)
    ops.product('E', 'A', 'Z', add=True)


def _a_run_reads_it_and_writes_it(ops):
    """The first trip reads `Z` and the second writes it."""
    ops.product('U', 'A', 'Z', add=True)
    ops.product('V', 'B', 'Z')
    ops.product('Z', 'B', 'X')
    ops.product('D', 'A', 'V')


def _a_run_of_pointwise_operations_writes_it(ops):
    ops.product('U', 'A', 'Z', add=True)
    ops.maximum('Z', 'X', 'Y')
    ops.maximum('V', 'X', 'U')
    ops.maximum('D', 'U', 'Y')


def _a_trip_adds_to_what_it_has_read(ops):
    """Every trip stages the operand its pointer is at, and adds to it."""
    for dest, own, other in ('UZX', 'EVY', 'RDX'):
        ops.product(dest, 'A', own)
        ops.product(own, 'B', other, add=True)


def _a_trip_replaces_what_it_has_read(ops):
    for dest, own, other in ('UZX', 'EVY', 'RDX'):
        ops.product(dest, 'A', own)
        ops.maximum(own, own, other)


RUNS = [_a_run_writes_it, _a_run_adds_to_it,
        _a_run_writes_it_and_it_is_read_again, _a_run_reads_it_and_writes_it,
        _a_run_of_pointwise_operations_writes_it,
        _a_trip_adds_to_what_it_has_read, _a_trip_replaces_what_it_has_read]


def _loop(generator):
    """The merged run of the kernel's section."""
    section, = generator.built._sections
    loop, = [i for i in section.ir if isinstance(i, VariantLoop)]
    return loop


@pytest.mark.parametrize('arch', ['sm_90', 'sm_120'])
@pytest.mark.parametrize('stated', RUNS, ids=lambda f: f.__name__[1:])
def test_what_a_merged_run_writes_reaches_the_tensors(stated, arch):
    """And in time for whoever reads them next, a later trip among them."""
    assert _loop(_operations(stated).build(arch, merge_variants=True))
    races = []
    assert _operations(stated).wrong(arch, races=races,
                                     merge_variants=True) == {}
    assert races == []


@pytest.mark.parametrize('arch', ['sm_86', 'sm_90', 'sm_100'])
def test_a_write_waits_for_the_copies_of_the_other_lanes(arch):
    """`V` is read by nobody, so nobody reads the copy of `Y` staged for it,
    and no read has the lanes meet between the copy and what `Y` is given: a
    lane's copy that came late would put the old value over the new one, which
    `X` reads."""
    ops = Operations(temporaries='T U V', constants='A', shapes={
        'A': (20, 20), **dict.fromkeys('BCTUVXY', (20, 9))})
    ops.product('T', 'A', 'B')
    ops.product('U', 'A', 'C')
    ops.product('V', 'A', 'Y')
    ops.product('Y', 'A', 'T')
    ops.product('X', 'A', 'Y')
    races = []
    assert ops.wrong(arch, races=races, multi_element='off') == {}
    assert races == []


def test_a_run_reads_the_copy_of_what_it_does_not_write():
    """The first trip finds `Z` where the operation ahead of the run staged
    it."""
    ops = Operations()
    ops.product('U', 'A', 'Z', add=True)
    ops.product('V', 'B', 'Z')
    ops.product('D', 'B', 'X')
    ops.product('E', 'A', 'V')
    loop = _loop(ops.build(merge_variants=True))
    assert [m.stype for table in loop.tables for m in table.reachable()
            if m.obj is ops.tensors['Z']] == [SymbolType.SharedMem]


@pytest.mark.parametrize('stated', RUNS, ids=lambda f: f.__name__[1:])
def test_what_a_merged_run_of_the_explicit_vector_writes(stated):
    """The kernel stores through the pointer a trip picks, and what a table
    picks from is the caller's memory."""
    kernel = _operations(stated).build(
        'pvc', 'esimd', merge_variants=True).get_kernel()
    assert not re.search(r'Table = .*\bs\d+\b', kernel)
    written = re.findall(r'^ *double \*const (v\d+)Table = ', kernel, re.M)
    assert written
    for hole in written:
        assert _stores_to(kernel, f'glb_{hole}')

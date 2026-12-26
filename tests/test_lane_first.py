# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where the address of an access with a cache hint puts its lane.

`__ldcg` and `__stcg` are inline asm in CUDA's headers (`ld.global.cg.f32 %0,
[%1];`), and so are the accesses under an L2 policy in `cuda.h`.  The address
is an operand of the asm, from which nvcc moves nothing into the instruction.
An index is the lane and a column's rows, the column a number once its loop is
unrolled: every column's sum was lifted out of the loop over the elements and
held in a pair of registers there, 222 of them for SeisSol's Taylor expansion
of order 6 in single precision.  With the lane on the pointer and the column
behind it (`Emitter._plan_addresses`) it takes 108.

Held here: which accesses are spelled so and which addends go where; that a
sum no access reads by its name any more is not declared; that the numbers
are the ones they were; and the registers.
"""

from __future__ import annotations

import functools
import re
import subprocess

import pytest

import seissol_suite
from harness import machine
from harness.accesses import access
from harness.subject import Subject
from tensorforge import toolchain
from tensorforge.backend.pir import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Op,
                                          ScalarType, Uniformity, replace)
from tensorforge.backend.pir.emit import Emitter
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.target import Target
from test_pir_engines import _Sink

F32, F64 = Datatype.F32, Datatype.F64

#: The per-element kernel alone, with one function: the other form reads
#: whole columns, without a hint.
ALONE = {'multi_element': 'off', 'form_dispatch': 'off',
         'ceiling_dispatch': 'off', 'lanes_dispatch': 'off'}
TAYLOR = 'gpu_derivativeTaylorExpansion'

#: An access with a hint: a load's address up to its bracket, or a store's.
HINTED = re.compile(r'(?:__(?:ld|st)c[gs]|tensorforge::(?:ld|st)L2<[\w:]+>)'
                    r'\(&(\(?[^\[]*)\[')


# -- by hand ------------------------------------------------------------------ #

def _text(write, arch='sm_90', backend='cuda', change=lambda s: s):
    """What the emitter makes of the body `write` builds from the lane, two
    numbers the lanes agree on, a global buffer to read and one to write.
    `change` makes of a statement another before it is written."""
    ctx = Context(arch=arch, backend=backend, fp_type=F32)
    b = IRBuilder(fptype=F32, context=ctx, arena='arena')
    source, sink = (b.alloc(F32, (4096,), MemSpace.GLOBAL, hint=name,
                            extern=name) for name in ('m1', 'm0'))
    row, column = (b.rawexpr(name, type_=INDEX, uniform=Uniformity.GRID,
                             pure=True) for name in ('row', 'column'))
    write(b, b.thread_id('x'), row, column, source, sink)
    out = _Sink()
    Emitter(out, ctx).run(tuple(change(s) for s in b.finish()), whole=True)
    return '\n'.join(line for line in out.lines if '[4096]' not in line)


def _read(index, **how):
    """A body that reads one place, the index `index` makes, and stores it
    plainly to the lane's own."""
    def write(b, lane, row, column, source, sink):
        value = b.load(source, index(b, lane, row, column),
                       **{'nontemporal': 'cg', **how})
        b.store(sink, value, lane)
    return write


def _nested(b, lane, row, column):
    """`(lane + 32 row) + 48 column`, as a loader writes it."""
    return b.op('add', INDEX, b.op('add', INDEX, lane,
                                   b.op('mul', INDEX, row, 32)),
                b.op('mul', INDEX, column, 48))


def test_the_lane_goes_to_the_pointer_and_the_rest_behind_it():
    text = _text(_read(_nested))
    assert '__ldcg(&(m1 + threadIdx.x)[(row * 32) + (column * 48)])' in text


@pytest.mark.parametrize('index,spelled', [
    # A row the lanes agree on ahead of the lane's column: the lane still
    # goes to the pointer.
    (lambda b, lane, row, column: b.op(
        'add', INDEX, row, b.op('mul', INDEX, lane, 48)),
     '(m1 + (threadIdx.x * 48))[row]'),
    (lambda b, lane, row, column: b.op('add', INDEX, lane, 32),
     '(m1 + threadIdx.x)[32'),
    # Two addends the lanes differ in, and one they agree on.
    (lambda b, lane, row, column: b.op(
        'add', INDEX, b.op('add', INDEX, lane, column),
        b.op('mul', INDEX, lane, 8)),
     '(m1 + threadIdx.x + (threadIdx.x * 8))[column]')])
def test_what_the_lanes_differ_in_is_the_pointers(index, spelled):
    assert f'__ldcg(&{spelled}' in _text(_read(index))


@pytest.mark.parametrize('index,spelled', [
    (lambda b, lane, row, column: lane, 'm1[threadIdx.x]'),
    (lambda b, lane, row, column: b.op('mul', INDEX, lane, 2),
     'm1[(threadIdx.x * 2)]'),
    (lambda b, lane, row, column: b.op('add', INDEX, row, column),
     'm1[(row + column)]'),
    (lambda b, lane, row, column: b.op(
        'add', INDEX, lane, b.op('mul', INDEX, lane, 8)),
     'm1[(threadIdx.x + (threadIdx.x * 8))]')])
def test_an_index_that_is_no_sum_of_the_two_stays(index, spelled):
    """No sum, one of numbers the lanes agree on alone, one of addends they
    all differ in: nothing to tell apart."""
    assert f'__ldcg(&{spelled})' in _text(_read(index))


def test_a_sum_that_holds_for_some_lanes_is_not_taken_apart():
    """Under a predicate the sum is a select, zero in the other lanes."""
    few = []

    def index(b, lane, row, column):
        few.append(b.op('lt', BOOL, lane, 8))
        return b.op('add', INDEX, lane, column)

    def change(s):
        return replace(s, predicate=few[-1]) if s.op == 'add' else s
    assert '(m1 + threadIdx.x)[column]' in _text(_read(index))
    text = _text(_read(index), change=change)
    assert '__ldcg(&m1[' in text and '(m1 +' not in text


@pytest.mark.parametrize('how,arch,backend,spelled', [
    ({'nontemporal': 'cs'}, 'sm_90', 'cuda', '__ldcs(&(m1 + threadIdx.x)['),
    ({'nontemporal': 'evict_last'}, 'sm_90', 'cuda',
     'L2Evict::Last>(&(m1 + threadIdx.x)['),
    # Without a hint the access is one the compiler addresses itself, and so
    # is a hint of AMD's, which is an attribute of the load.
    ({'nontemporal': False}, 'sm_90', 'cuda', '= m1[((threadIdx.x + '),
    ({}, 'gfx942', 'hip',
     '__builtin_nontemporal_load(&m1[((threadIdx.x + '),
    ({}, 'pvc', 'oneapi', '= m1[((')])
def test_only_an_access_that_is_an_asm(how, arch, backend, spelled):
    assert spelled in _text(_read(_nested, **how), arch, backend)


def test_a_store_with_a_hint_is_one_too():
    def write(hint):
        def body(b, lane, row, column, source, sink):
            b.store(sink, b.load(source, lane), _nested(b, lane, row, column),
                    nontemporal=hint)
        return body
    assert ('__stcg(&(m0 + threadIdx.x)[(row * 32) + (column * 48)], '
            in _text(write('cg')))
    assert ('m0[((threadIdx.x + (row * 32)) + (column * 48))] = '
            in _text(write(False)))


def test_a_store_to_shared_memory_has_no_hint():
    def write(b, lane, row, column, source, sink):
        shared = b.alloc(F32, (1024,), MemSpace.SHARED, hint='s', offset=0)
        b.store(shared, b.load(source, lane), _nested(b, lane, row, column),
                nontemporal='cg')
    assert re.search(r'^v\d+_s\[\(\(threadIdx.x \+ \(row \* 32\)\) \+ '
                     r'\(column \* 48\)\)\] = ', _text(write), re.M)


def test_a_pinned_load_under_a_predicate_keeps_its_clamped_index():
    """It reads in every lane, the first element where the predicate does not
    hold: the select is around the whole index."""
    def write(b, lane, row, column, source, sink):
        few = b.op('lt', BOOL, lane, 8)
        value = b.load(source, _nested(b, lane, row, column), predicate=few,
                       nontemporal='cg')
        b.store(sink, value, lane)

    def change(s):
        return s.with_attr('pinned', True) if s.op == Op.LOAD else s
    assert ('(threadIdx.x < 8) ? (__ldcg(&(m1 + threadIdx.x)['
            in _text(write))
    assert ('__ldcg(&m1[(threadIdx.x < 8) ? (((threadIdx.x + '
            in _text(write, change=change))


def test_a_sum_no_access_names_is_not_declared():
    """Two hinted reads of one sum, which had a name for that: neither spells
    it.  A plain read beside them does, and the sum stays."""
    def write(plain):
        def body(b, lane, row, column, source, sink):
            index = b.op('add', INDEX, lane, b.op('mul', INDEX, column, 48),
                         hint='both')
            twice = [b.load(source, index, nontemporal='cg'),
                     b.load(sink, index, nontemporal='cg')]
            if plain:
                twice.append(b.load(sink, index))
            total = twice[0]
            for value in twice[1:]:
                total = b.op('add', ScalarType(F32), total, value)
            b.store(sink, total, lane)
        return body
    without, beside = _text(write(False)), _text(write(True))
    for text in (without, beside):
        assert '(m1 + threadIdx.x)[(column * 48)]' in text
        assert '(m0 + threadIdx.x)[(column * 48)]' in text
    assert '_both' not in without
    assert len(re.findall(r'_both\b', beside)) == 2


# -- SeisSol's Taylor expansion ------------------------------------------------ #

@functools.lru_cache(maxsize=None)
def _subject(kernel=TAYLOR, order=6, precision='s'):
    return Subject(seissol_suite.description(
        'seissol63/cuda', f'elastic-{order}-{precision}-s1', kernel),
        F64 if precision == 'd' else F32)


@functools.lru_cache(maxsize=None)
def _built(kernel=TAYLOR, order=6, precision='s', **options):
    return _subject(kernel, order, precision).build(
        'sm_90', 'cuda', **{**ALONE, **options})


@pytest.mark.parametrize('kernel', [TAYLOR, 'gpu_neighboringFlux[0]'])
def test_every_hinted_access_of_a_kernel_counts_from_its_lane(kernel):
    """Each operand by one pointer: its own and the lane, no more."""
    pointers = HINTED.findall(_built(kernel).get_kernel())
    assert len(pointers) > 1
    for pointer in pointers:
        assert re.fullmatch(r'\((?:peel_|wrap_)?glb_m\d+ \+ v\d+_lead\)',
                            pointer), pointer


@pytest.mark.parametrize('kernel,order,precision', [
    (TAYLOR, 6, 's'), (TAYLOR, 4, 'd'), ('gpu_localFluxAll', 4, 's')])
@pytest.mark.parametrize('hint', ['cg', 'cs'])
def test_the_numbers_are_numpys(kernel, order, precision, hint):
    gen = _built(kernel, order, precision, cache_hints=hint,
                 hint_outputs=True)
    assert HINTED.search(gen.get_kernel())
    assert _subject(kernel, order, precision).judged(gen) == 'right'


def test_an_atomic_add_keeps_its_index():
    """It has no hint, whatever the store it was asked for."""
    kernel = 'gpu_localFluxAll', 4, 's'
    gen = _built(*kernel, hint_outputs=True, atomic_accumulation=True)
    adds = re.findall(r'red\.global\.add\..*?&\s*(\(?\w+)', gen.get_kernel())
    assert adds and not any(base.startswith('(') for base in adds)
    assert _subject(*kernel).judged(gen) == 'right'


@pytest.mark.toolchain
def test_the_registers_of_the_taylor_expansion(tmp_path):
    """Five operands of up to 56 rows and 9 columns: one address each and not
    one a column, with which it took 168.  Without a store ahead of the
    others' loads (`Options.closing_zeros`) ptxas reads all of them at once,
    and takes more for that."""
    gen, source = _built(closing_zeros=False), tmp_path / 'taylor.cu'
    source.write_text('\n'.join(
        f'#include "{header}"' for header in
        [*Target('sm_90', 'cuda').headers(), *gen.get_helper_headers()])
        + '\n' + gen.get_kernel())
    command, _ = toolchain.COMPILERS['cuda'].report_build(
        machine.nvcc('sm_90'), str(source), str(tmp_path), 'sm_90',
        toolchain.include_dir())
    run = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-4000:]
    said = toolchain.resources('cuda', run.stdout + run.stderr)
    assert said.registers < 140 and not said.spill_bytes


def test_the_pattern_for_an_access_knows_both_forms():
    """What tests look for accesses with (`harness.accesses`)."""
    here = re.compile(access('glb_m1'))
    for text in ('= glb_m1[v3_a];', '__ldcg(&glb_m1[v3_a])',
                 '__ldcg(&(glb_m1 + v2_lead)[v3_a * 56])',
                 '__stcg(&(glb_m1 + v2_z + (v2_lead % 4))[0], v4_x);'):
        assert here.search(text), text
    for text in ('= peel_glb_m1[v3_a];', '&(peel_glb_m1 + v2_lead)[v3_a]',
                 '= glb_m12[v3_a];', '&(glb_m12 + v2_lead)[v3_a]',
                 'glb_m1 = &m1[v3_a];', '(glb_m1 + v2_lead) + v3_a'):
        assert not here.search(text), text

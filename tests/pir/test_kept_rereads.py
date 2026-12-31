# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a body reads twice on purpose, the compiler is kept from reading once.

A section's body that does not fit its registers is built again with every
operation reading its operands itself (`Options.reread_over_budget`,
test_reread_over_budget.py).  nvcc undoes that: two loads of one address with
no write between them are one value to NVVM, held from the first to the last.
Guarded, each load is a basic block of its own and none is merged; read
without a guard (`Options.pack_reads`), an operator's loads all stand in one.
So a statement the compiler has to take for a write of any memory goes ahead
of a load whose buffer another operation has read before
(`Emitter._keep_reread`).  ptxas behind it merges such loads as well, over the
whole body, and nothing but a rendezvous stops it: where all lanes of the
multiplication are here, the statement is one.
"""

from __future__ import annotations

import re
import subprocess

import pytest

import test_reread_over_budget as over
from harness import machine
from tensorforge import toolchain
from tensorforge.backend.pir import IRBuilder
from tensorforge.backend.pir.core import BOOL, MemSpace
from tensorforge.backend.pir.emit import Emitter
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from test_pir_engines import _Commented

F64 = Datatype.F64
#: What nvcc takes for a write of any memory, and is no instruction.
FENCE = 'asm volatile("" ::: "memory");'
#: What ptxas takes no read across.
RENDEZVOUS = '__syncwarp();'


def _lines(write, arch='sm_100a', backend='cuda', again=True, **asked):
    """The text of the body `write` puts together from two operators, `opA`
    and `opB`, and a flag no lane shares.  `again` is whether every operation
    reads its operands anew; `asked` goes onto the context the emitter
    reads."""
    ctx = Context(arch=arch, backend=backend, fp_type=F64, options=Options())
    ctx.reread_per_operation = again
    for name, value in asked.items():
        setattr(ctx, name, value)
    b = IRBuilder(fptype=F64, context=ctx)
    one, other = (b.alloc(F64, (64,), MemSpace.GLOBAL, hint=name, extern=name)
                  for name in ('opA', 'opB'))
    few = b.op('lt', BOOL, b.thread_id('x'), 8, hint='few')
    write(b, one, other, few)
    sink = _Commented()
    Emitter(sink, ctx).run(b.finish())
    return [line for line in sink.lines if '[64]' not in line]


def _written(write, **how):
    """What of it reads or keeps reads apart: `A`, `B`, `if` and the fences,
    in order."""
    spelled = {'asm volatile(': 'fence', '__syncwarp': 'syncwarp',
               'if (': 'if', 'sched_barrier': 'barrier',
               'opA[': 'A', 'opB[': 'B'}
    return [word for line in _lines(write, **how)
            for text, word in spelled.items() if text in line]


def _products(b, *reads, force=False):
    """One operation for each of `reads`, which loads two numbers of every
    operator it names."""
    for operators in reads:
        b.begin_operation(force=force)
        for operator in operators:
            b.load(operator, 0, hint='u')
            b.load(operator, 1, hint='u')


def test_the_next_operation_s_read_is_fenced():
    """One fence, ahead of the first load of the second operation's: what is
    read behind it is read behind it whole."""
    assert _written(lambda b, one, other, few: _products(
        b, [one], [one])) == ['A', 'A', 'fence', 'A', 'A']
    assert _written(lambda b, one, other, few: _products(
        b, [one, other], [one, other])) == [
            'A', 'A', 'B', 'B', 'fence', 'A', 'A', 'B', 'B']


def test_what_no_other_operation_has_read_is_not():
    """An operation shares its loads with itself, and with one that reads
    another operand there is nothing to share."""
    assert _written(lambda b, one, other, few: _products(
        b, [one], [other])) == ['A', 'A', 'B', 'B']
    assert _written(lambda b, one, other, few: _products(
        b, [one], [other], [one])) == [
            'A', 'A', 'B', 'B', 'fence', 'A', 'A']


def test_a_body_that_is_not_built_again_has_none():
    """The first build, whose loads every operation may share, and the
    operations of a group of elements, which begin anew for their addresses'
    sake (`begin_operation(force=True)`)."""
    for force in (False, True):
        assert _written(lambda b, one, other, few: _products(
            b, [one], [one], force=force), again=False) == ['A'] * 4


def test_a_fence_that_may_not_have_run_counts_for_nothing():
    """The second operation reads under a condition and has its fence there;
    the lanes that went past still hold what the first one read."""
    def body(b, one, other, few):
        b.begin_operation()
        b.load(one, 0, hint='u')
        b.load(other, 0, hint='u')
        b.begin_operation()
        with b.if_(few):
            b.load(one, 0, hint='u')
        b.begin_operation()
        b.load(other, 0, hint='u')

    assert _written(body) == ['A', 'B', 'if', 'fence', 'A', 'fence', 'B']


@pytest.mark.parametrize('lanes, between', [
    (32, 'syncwarp'), (64, 'syncwarp'), (16, 'syncwarp'), (48, 'fence'),
    (24, 'fence'), (12, 'fence')])
def test_where_all_lanes_are_here_the_fence_is_a_rendezvous(lanes, between):
    """Of the warp, or of the part of it that is the multiplication's; one
    over a warp and a half has no such rendezvous, nor one whose lanes lie in
    two warps, and is told as a lane under a condition is."""
    def body(b, one, other, few):
        _products(b, [one], [one])
        b.begin_operation()
        with b.if_(few):
            b.load(one, 0, hint='u')

    assert _written(body, mult_lanes=lanes) == [
        'A', 'A', between, 'A', 'A', 'if', 'fence', 'A']
    text = '\n'.join(_lines(body, mult_lanes=lanes))
    if lanes == 16:
        assert '__syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));' in text
    assert ('__syncwarp();' in text) == (not lanes % 32)


def test_what_a_region_reads_is_read_behind_it():
    def body(b, one, other, few):
        b.begin_operation()
        with b.if_(few):
            b.load(one, 0, hint='u')
        b.begin_operation()
        b.load(one, 0, hint='u')

    assert _written(body) == ['if', 'A', 'fence', 'A']


def test_a_rendezvous_is_a_fence_as_well():
    """`Options.pin_loads`: no value is carried across a `__syncwarp()`."""
    assert _written(lambda b, one, other, few: _products(
        b, [one], [one]), pin_loads=1) == ['syncwarp', 'A'] * 4
    assert _written(lambda b, one, other, few: _products(
        b, [one], [one]), pin_loads=2) == [
            'A', 'syncwarp', 'A', 'fence', 'A', 'syncwarp', 'A']


@pytest.mark.parametrize('arch,backend', [
    ('gfx942', 'hip'), ('gfx1150', 'hip'), ('pvc', 'oneapi')])
def test_none_but_nvcc_is_told(arch, backend):
    """AMD's compiler merges such loads as well, and holds fewer registers
    left to it (`HipLexic.reread_fence`); IGC drops an empty assembly text."""
    assert _written(lambda b, one, other, few: _products(
        b, [one], [one]), arch=arch, backend=backend) == ['A', 'A', 'A', 'A']


def test_nvcc_under_hip_is_told():
    assert _written(lambda b, one, other, few: _products(
        b, [one], [one]), backend='hip') == ['A', 'A', 'fence', 'A', 'A']


def test_a_kernel_has_them_where_it_was_built_again():
    """The chain of test_reread_over_budget.py, whose operands do not fit
    held: with room for them, or not built again, it has no fence."""
    def fences(gen):
        return gen.get_kernel().count(RENDEZVOUS)
    again, _ = over._build()
    assert again.lanes.num_threads % 32 == 0
    held, _ = over._build(reread_over_budget=False)
    assert fences(again) > fences(held)
    for gen in (held, over._build(budget=1 << 30)[0], again):
        assert FENCE not in gen.get_kernel()


@pytest.mark.toolchain
@pytest.mark.parametrize('lanes, ptx, sass', [
    (None, 2, 1), (32, 2, 2), ('none', 1, 1)],
    ids=['a statement', 'a rendezvous', 'nothing'])
def test_compiled_the_operand_is_read_twice(lanes, ptx, sass, tmp_path):
    """The reads left in what the compiler in front of ptxas writes, and in
    what ptxas makes of it.  If a text without a fence ever has both twice,
    nothing needs the fence any more."""
    def body(b, one, other, few):
        b.begin_operation()
        first = b.load(one, 0, hint='u')
        b.begin_operation()
        second = b.load(one, 0, hint='u')
        b.store(other, b.op('mul', first.type, first, second, hint='w'), 0)

    asked = {'mult_lanes': lanes} if lanes == 32 else {}
    lines = [line for line in _lines(body, arch='sm_86', **asked)
             if lanes != 'none' or line != FENCE]
    assert (FENCE in lines, RENDEZVOUS in lines) == (lanes is None,
                                                     lanes == 32)
    nvcc, cuda = machine.nvcc('sm_86'), toolchain.COMPILERS['cuda']
    src = tmp_path / 'body.cu'
    src.write_text('__global__ void body(const double *opA, double *opB) {\n'
                   + '\n'.join(lines) + '\n}\n')
    for kind, suffix in (('-ptx', 'ptx'), ('-cubin', 'cubin')):
        run = subprocess.run(
            [nvcc, kind, *cuda.language_flags(),
             *cuda.target_flags('sm_86'), '-o',
             str(tmp_path / f'body.{suffix}'), str(src)],
            capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stderr[-4000:]
    text = (tmp_path / 'body.ptx').read_text()
    assert len(re.findall(r'\bld\.global\.f64\b', text)) == ptx
    listing = machine.cuobjdump(tmp_path / 'body.cubin')
    assert len(re.findall(r'\bLDG\b', listing)) == sass

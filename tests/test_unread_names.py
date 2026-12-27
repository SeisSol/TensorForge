# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""No name is declared that nothing reads.

A compiler says so of every one (`-Wunused-variable`), and whoever builds a
solver reads it for some hundred kernels.  The passes leave such names behind:
a load that becomes a part of a block read keeps the index it had, `forward`
takes the loads and stores of a register array away and leaves the array, the
loop names the element ahead for a prefetch that then asks for nothing.  The
emitter leaves their declarations out (`passes.unread`), behind the last pass,
and the kernel's own names with them that its bodies do not spell.

Held here: that the host's compiler finds no such name in any case of the
corpus; that a text differs from the one with every declaration by whole lines
alone, each of a name nothing else in its scope spells; and what keeps a
declaration -- a reader of any kind, an effect, the lanes that run it, a
condition.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import importlib
import os
import re
import subprocess
import tempfile
import warnings

import pytest

import seissol_suite
from harness import corpus, syntax
from harness.element_group import every
from harness.subject import Subject
from small_lists import Operations
from tensorforge.backend.pir import unread
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Op,
                                          walk_stmts)
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.generators import element_group

F32 = Datatype.F32
EMIT = importlib.import_module('tensorforge.backend.pir.emit')

#: Not the explicit vector's, which has an emitter of its own.
BACKENDS = [b for b, _ in corpus.BACKENDS if b != 'esimd']

#: What the host's compiler alone speaks of: an `extern` within a function.
EXTERNAL = {'totalShrMemPtr'}

#: What the lanes of a group do together, which stays whoever reads it.
TOGETHER = re.compile(r'broadcast|select_from_group')

#: The cases with an `if` around a loop that came to hold nothing.  The writer
#: leaves both out (`Writer.speculate`); that something reads the condition is
#: still what the instructions say.
EMPTIED = {('ell_after_packed', 'hip'), ('temp_reassign_narrower', 'hip')}


# -- what a compiler finds ---------------------------------------------------- #

def _unused(kernel, backend):
    """`(name, line)` of the variables the host's compiler finds unused."""
    text = syntax.translation_unit(kernel, syntax.shim_for(backend))
    with tempfile.NamedTemporaryFile('w', suffix='.cpp', delete=False) as f:
        f.write(text)
    try:
        said = subprocess.run(
            [syntax.compiler(), '-fsyntax-only', '-std=c++17',
             '-Wunused-variable', f.name], capture_output=True, text=True,
            env={**os.environ, 'LC_ALL': 'C'}).stderr
    finally:
        os.unlink(f.name)
    lines = text.splitlines()
    return [(name, lines[int(number) - 1].strip()) for number, name in
            re.findall(r":(\d+):\d+: warning: unused variable '(\w+)'", said)]


@pytest.mark.skipif(syntax.compiler() is None, reason='no host C++ compiler')
@pytest.mark.parametrize('backend', BACKENDS)
def test_the_hosts_compiler_finds_no_unread_name(any_case, backend, sources):
    source = sources(any_case, backend)
    if source.refused:
        pytest.skip(source.refused)
    left = [line for name, line in _unused(source.kernel, backend)
            if name not in EXTERNAL and not TOGETHER.search(line)]
    if (any_case.NAME, backend) in EMPTIED:
        assert len(left) == 1 and re.match(r'bool \w+ = ', left[0])
    else:
        assert left == []


# -- what goes, and nothing else ---------------------------------------------- #

def _whole(monkeypatch):
    """Every declaration written."""
    monkeypatch.setattr(EMIT, 'unread', lambda *_: (frozenset(), None))


#: Kernels of SeisSol, and what goes from each, by the letters of the names:
#: a register array (`r`, `ir`), the window of shared memory
#: (`localShrMem`), the element ahead (`ahead`, `batchId`), the place a load
#: of its own had (`off`), an operand's binding (`glb_m`), the name of a table
#: of the kernel's own (`m`) and, where the lane went to the pointer
#: (`pir.lane_bases`), what it was added to and the sum (`lead`, `a`).
KERNELS = {
    ('oneapi', 'pvc', 'seissol63/oneapi', 'gpu_fsgFlux[0]'):
        {'a', 'ahead', 'batchId', 'ir', 'lead', 'localShrMem', 'off', 'r'},
    ('oneapi', 'skl', 'seissol63/oneapi', 'gpu_plConvertToModal'):
        {'a', 'ahead', 'batchId', 'lead', 'localShrMem', 'off'},
    ('hip', 'gfx942', 'seissol63/cuda', 'gpu_plConvertToModal'):
        {'ahead', 'batchId', 'localShrMem', 'r'},
    ('cuda', 'sm_100a', 'seissol63/cuda', 'gpu_fsgFlux[0]'): {'ir', 'r'},
    ('cuda', 'sm_90a', 'seissol63/cuda', 'gpu_localFlux[1]'): {'glb_m', 'm'},
}


def _built(backend, arch, system, kernel, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        subject = Subject(seissol_suite.description(system, 'elastic-4-s-s1',
                                                    kernel), F32)
        return subject.build(arch, backend, **options).get_kernel()


def _scopes(text):
    """The names of each line, those of a comment not, with the scopes it
    stands in, outermost first."""
    scopes, out, opened = [0], [], 0
    for line in re.sub(r'//.*', '', text).splitlines():
        out.append((tuple(scopes), set(re.findall(r'[A-Za-z_]\w*', line))))
        for mark in re.findall(r'[{}]', line):
            if mark == '{':
                opened += 1
                scopes.append(opened)
            else:
                scopes.pop()
    return out


@pytest.mark.parametrize('kernel', KERNELS, ids='-'.join)
def test_only_whole_lines_go_each_of_a_name_nothing_spells(kernel,
                                                           monkeypatch):
    """Nothing in the scope of the declaration that went, that is: another
    loop may declare the same name and read it.  And with the last name of a
    table of the kernel's own the table, wherever it is defined: on sm_90a
    the slot form behind the per-element kernel, which has its own."""
    if kernel[1] == 'sm_90a':
        monkeypatch.setattr(every, 'DISPATCH_CHOICES', (
            element_group.DispatchChoice((None,) * 5, (F32,), ('sm_90',),
                                         'slots', 8, 'stated'),))
    # Which kernels go through the lanes' places by themselves is up to the
    # compiler at hand.
    options = {'lane_bases': True} if kernel[0] == 'oneapi' else {}
    text = _built(*kernel, **options)
    _whole(monkeypatch)
    whole = re.sub(r'#ifndef TENSORFORGE_TABLE_(\w+)\n.*?\n#endif\n',
                   lambda table: (table[0] if table[1].lower() in text
                                  else ''), _built(*kernel, **options),
                   flags=re.S)
    new, old = ([line for line in lines.splitlines() if line]
                for lines in (text, whole))

    # The kernel's name is made of its text.
    def plain(line):
        return re.sub(r'\bkernel_\w+', 'kernel', line)
    gone, at = [], 0
    for number, line in enumerate(old):
        if at < len(new) and plain(new[at]) == plain(line):
            at += 1
        else:
            gone.append(number)
    assert at == len(new), f'a line of its own: {new[at]}'

    names = _scopes('\n'.join(old))
    left = set(gone)
    kinds = set()
    for number in gone:
        declared = re.search(
            r'(\w+)(?:\[[^\]=;]*\])?(?: = .*|\{.*\}|\(.*\))?;$',
            old[number].strip())
        assert declared, old[number]
        name, scope = declared[1], names[number][0]
        readers = [old[k].strip() for k in range(len(old))
                   if k not in left and name in names[k][1]
                   and names[k][0][:len(scope)] == scope]
        assert readers == [], name
        kinds.add(re.sub(r'^v\d+_|\d+\w*$', '', name))
    assert kinds == KERNELS[kernel]


# -- the names of the kernel's own tables ------------------------------------- #

def test_an_operators_table_has_its_name_where_a_body_spells_it(monkeypatch):
    """The kernel of eight lanes owns the operator it reads, in both of the
    forms it is written in, and says so of a name its bodies spell.  A table
    without a name is not in the file."""
    def names():
        text = _built('cuda', 'sm_100a', 'seissol63/cuda', 'gpu_fsgFlux[0]',
                      multi_element='off')
        named = re.findall(r'^ *const float \*const (\w+) = tf_op_\w+;$',
                           text, re.M)
        assert (len(re.findall(r'const float tf_op_\w+\[\d+\] = ', text))
                == len(set(named)))
        return named
    name, = set(names())
    held = len(names())

    def silent(*body):
        left, outside = unread(*body)
        assert name in outside or f'glb_{name}' in outside
        return left, frozenset()
    monkeypatch.setattr(EMIT, 'unread', silent)
    assert names() == []
    # Where nobody looked it stays.
    _whole(monkeypatch)
    assert names() == [name] * held


def test_lines_written_at_a_mark_stand_ahead_of_what_came_since():
    writer = Writer()
    writer('first;')
    with writer.Block('if (a)'):
        writer('second;')
        mark = writer.mark()
        writer('fourth;')
        with writer.Block('for (;;)'):
            writer('fifth;')
        writer.insert(mark, ['third;', 'and;'])
        writer('last;')
    assert writer.get_src() == ('first;\nif (a) {\n  second;\n  third;\n'
                                '  and;\n  fourth;\n  for (;;) {\n'
                                '    fifth;\n  }\n  last;\n}\n')


# -- what a name is read by --------------------------------------------------- #

def _left_out(build):
    """The names `unread` leaves out of the body `build` makes, as their
    letters, and the names from around it."""
    b = IRBuilder(fptype=F32)
    build(b)
    body = b.finish()
    ids, outside = unread(body)
    left = [s for s in walk_stmts(body) if id(s) in ids]
    assert len(left) == len(ids)
    return sorted(re.sub(r'^v\d+_', '', str(s.attr('extern') or s.target[0]))
                  for s in left), outside


def _index(b, escapes=False, **attrs):
    return b.op('add', INDEX, b.thread_id('x'), 4, hint='idx',
                escapes=escapes, attrs=tuple(attrs.items()))


def test_what_only_unread_names_read_is_unread():
    def chain(b):
        b.op('mul', INDEX, b.op('add', INDEX, _index(b), 1, hint='two'), 8,
             hint='three')
    assert _left_out(chain)[0] == ['idx', 'three', 'two']

    def read(b):
        out = b.alloc(F32, (64,), MemSpace.GLOBAL, extern='m0')
        b.store(out, 1.0, b.op('mul', INDEX, _index(b), 8, hint='three'))
    assert _left_out(read)[0] == []


def test_an_array_stays_where_a_statement_writes_it():
    def written(b):
        b.store(b.alloc(F32, (4,), MemSpace.REGISTER, extern='r7'), 1.0, 0)
    assert _left_out(written)[0] == []

    def untouched(b):
        b.alloc(F32, (4,), MemSpace.REGISTER, extern='r7')
    assert _left_out(untouched)[0] == ['r7']


def test_raw_text_reads_what_it_spells_and_a_comment_nothing():
    def array(text):
        def build(b):
            b.alloc(F32, (4,), MemSpace.REGISTER, extern='r7')
            b(text)
        return build
    assert _left_out(array('zero(r7);')) == ([], {'zero'})
    assert _left_out(array('zero(r70);')) == (['r7'], {'zero', 'r70'})
    assert _left_out(array('// r7 = r3 + r4')) == (['r7'], set())

    def marked(b):
        b.mark('defines', b.alloc(F32, (4,), MemSpace.REGISTER, extern='r7'))
    assert _left_out(marked)[0] == ['r7']


def test_a_binding_is_read_by_its_name():
    """The text of a binding names another, whose value it does not take."""
    def build(spelled):
        def body(b):
            for name, text in (('glb_m1', '&m1[batchId0]'),
                               ('row', spelled)):
                b.decl_expr(f'const float *const {name}', text, F32, None,
                            extern=name)
            b('take(row);')
        return body
    left, outside = _left_out(build('glb_m1 + 8'))
    assert left == [] and {'m1', 'batchId0', 'take'} <= outside
    # and what goes reads nothing
    left, outside = _left_out(build('m2 + 8'))
    assert left == ['glb_m1'] and {'m2', 'take'} <= outside
    assert not outside & {'glb_m1', 'm1', 'batchId0'}


def test_a_name_is_read_within_the_region_that_declares_it():
    """The arms of a condition have an array each under the same name, and
    one ahead of them is read in either."""
    def body(first, second, ahead=False):
        def build(b):
            def array(there):
                if there:
                    b.alloc(F32, (4,), MemSpace.REGISTER, extern='r7')
            array(ahead)
            arms = b.if_else(b.op('lt', BOOL, b.thread_id('x'), 3,
                                  hint='guard'), ())
            with arms.then():
                array(first[0])
                b(f'zero({first[1]});')
            with arms.otherwise():
                array(second[0])
                b(f'zero({second[1]});')
        left, outside = _left_out(build)
        return left, outside - {'zero', 'thread_idx_x'}
    assert body((True, 'r7'), (True, 'r7')) == ([], set())
    for arms in (((True, 'r7'), (True, 'r8')), ((True, 'r8'), (True, 'r7'))):
        assert body(*arms) == (['r7'], {'r8'})
    # not the other arm's, so from around both
    assert body((True, 'r7'), (False, 'r7')) == ([], {'r7'})
    for arms in (((False, 'r7'), (False, 'r8')),
                 ((False, 'r8'), (False, 'r7'))):
        assert body(*arms, ahead=True) == ([], {'r8'})
    assert body((False, 'r8'), (False, 'r8'), ahead=True) == (['r7'], {'r8'})


class _Symbol:
    """What the macro layer hands on for a buffer."""
    name = 'r7'


def test_a_symbol_and_an_attribute_read_a_name():
    def symbol(b):
        b.alloc(F32, (4,), MemSpace.REGISTER, extern='r7')
        b.rawexpr('first({0})', _Symbol(), hint='x')
    assert _left_out(symbol)[0] == []

    def held(**attrs):
        def build(b):
            idx = _index(b)
            b.rawexpr('get()', hint='x', attrs=tuple(
                (key, value(idx)) for key, value in attrs.items()))
        return build
    assert _left_out(held(resource=lambda v: v))[0] == []
    assert _left_out(held(tables=lambda v: (1, ('a', v))))[0] == []
    # The element ahead, which a loop names for its passes.
    assert _left_out(held(next=lambda v: v))[0] == ['idx']


def test_what_does_more_than_name_a_value_stays():
    def load(b):
        b.load(b.alloc(F32, (64,), MemSpace.GLOBAL, extern='m0'), 3)
    assert _left_out(load)[0] == []

    def effect(b):
        b.rawexpr('take_one()', hint='x', attrs=(('decl', 'int x'),
                                                 ('extern', 'x')))
    assert _left_out(effect)[0] == []

    def pure(**attrs):
        def build(b):
            b.rawexpr('threadIdx.x', hint='x', pure=True,
                      attrs=(('decl', 'int x'), ('extern', 'x'))
                      + tuple(attrs.items()))
        return build
    assert _left_out(pure())[0] == ['x']
    assert _left_out(pure(crosslane=True))[0] == []

    def across(b):
        b.op('add', INDEX, b.thread_id('x'), 4, hint='idx',
             attrs=(('crosslane', True),))
    assert _left_out(across)[0] == []

    def called(b):
        b.call('sycl::any_of_group', BOOL, _index(b), hint='any')
    assert _left_out(called)[0] == []


def test_a_declaration_under_a_condition_stays():
    """The emitter writes an `if` around it."""
    b = IRBuilder(fptype=F32)
    guard = b.op('lt', BOOL, b.thread_id('x'), 3, hint='guard')
    _index(b)
    *ahead, index = b.finish()
    assert id(index) in unread((*ahead, index))[0]
    index = dataclasses.replace(index, predicate=guard)
    assert not unread((*ahead, index))[0]


@functools.lru_cache(maxsize=None)
def _numbers(arch):
    ops = Operations(shapes={'A': (8, 8), 'B': (8, 8)})
    ops.product('C', 'A', 'B')
    ops.product('D', 'C', 'B', add=True)
    return ops.wrong(arch)


@pytest.mark.parametrize('arch', ['sm_90', 'gfx942'])
def test_the_numbers_stand(arch):
    assert not _numbers(arch)


def test_the_kinds_of_names_are_told_apart():
    """The test above reads a name's letters."""
    assert [re.sub(r'^v\d+_|\d+\w*$', '', name) for name in
            ('v12_a', 'r7', 'ir3', 'localShrMem0', 'v3_batchId1', 'glb_m4',
             'm4', 'v9_batchIdGroup0First')] == [
                 'a', 'r', 'ir', 'localShrMem', 'batchId', 'glb_m', 'm',
                 'batchIdGroup']
    assert collections.Counter(BACKENDS) == {
        'cuda': 1, 'hip': 1, 'acpp': 1, 'oneapi': 1}

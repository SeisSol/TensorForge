# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a body says of itself holds, and the verifier takes it for what it is.

A value says how far the threads agree on it and how it is spread over the
lanes, an access how wide it is and what its address is aligned to, a copy
which wait retires it.  `passes.verify` holds these claims against each other,
and it is of use only where a finding is a fault: the claims below were wrong,
or were taken for wrong, without any kernel computing something else.

`Options.ir_verify` makes a finding an error, and the suite runs with it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from small_lists import Operations
from tensorforge.backend.instructions import abstract_instruction
from tensorforge.backend.passmanager import PassManager
from tensorforge.backend.pir import BrokenRule, insist
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, RELAXED, SCALAR_LAYOUT,
                                          SIZE, Access, BufferType, Effect,
                                          LaneAxis, MemSpace, Op,
                                          Participants, RegisterLayout,
                                          ScalarType, Uniformity, replace,
                                          walk_stmts)
from tensorforge.backend.pir.engines import kept_facts
from tensorforge.backend.pir.passes import verify
from tensorforge.backend.pir.pipeline import BodyContext, Rewrite
from tensorforge.backend.pir.wrap import wrap_loads
from tensorforge.backend.symbol import Symbol
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.options import Options
from test_pir_wrap import DST, SRC, _binding, _loop

F32 = Datatype.F32
ONE, PAIR = ScalarType(F32), ScalarType(F32, 2)


def _builder():
    return IRBuilder(fptype=F32, arena='shrMem')


def _array(b, space=MemSpace.SHARED, type_=F32):
    return b.alloc(type_, (64,), space, hint='s')


# --------------------------------------------------------------------------- #
# Braces
# --------------------------------------------------------------------------- #

def _in_a_block(block, declared=None):
    """A barrier in `block`, and a value made in it that is read behind it."""
    b = _builder()
    buffer = _array(b)
    with block(b):
        if declared is not None:
            b(declared, accesses=())
        at = b.op('add', INDEX, b.thread_id('x'), 1, hint='a')
        b.barrier(Participants.MULT, threads=32)
    b.store(buffer, 1.0, at)
    return verify(b.finish(), strict=False)


def test_whoever_comes_to_a_pair_of_braces_enters_it():
    """The loaders write their transfers into braces of their own, with the
    barriers in them, and `flatten_scopes` takes the braces away: what stands
    in them stands around them as well."""
    assert _in_a_block(lambda b: b.Scope()) == []


def test_braces_that_a_name_keeps_are_there():
    found, = _in_a_block(lambda b: b.Scope(), 'int32_t t = 0;')
    assert 'used before definition' in found


def test_a_head_that_nobody_reads_may_leave_lanes_out():
    first, *rest = _in_a_block(lambda b: b.Block('if (x)'))
    assert 'only reached uniformly at lane level' in first
    assert ['used before definition' in f for f in rest] == [True]


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #

def _handed_out(result, value):
    """An arm that hands a `value` to a `result`."""
    b = _builder()
    x = b.load(_array(b, type_=value), 0, type_=ScalarType(value))
    pick = b.if_else(b.op('lt', BOOL, b.thread_id('x'), 4),
                     (ScalarType(result),))
    with pick.then():
        pick.yield_(x)
    with pick.otherwise():
        pick.yield_(b.const(0, ScalarType(result)))
    return verify(b.finish(), strict=False)


def test_a_truth_value_is_a_number():
    """The fold of a mask's sum hands out the flags that it read."""
    assert _handed_out(Datatype.I32, Datatype.BOOL) == []
    assert _handed_out(F32, Datatype.BOOL) == []


def test_no_number_becomes_another_unseen():
    for result, value in [(F32, Datatype.F64), (Datatype.BOOL, F32),
                          (Datatype.I32, F32)]:
        found, = _handed_out(result, value)
        assert 'does not match results' in found, (result, value)


def _width(statement):
    return statement.attr('width')


def test_a_scalar_is_as_wide_as_what_the_buffer_holds():
    """It converts on its way, so what a lane moves is the buffer's."""
    b = _builder()
    floats, flags = _array(b), _array(b, type_=Datatype.BOOL)
    b.store(floats, b.op('lt', BOOL, b.thread_id('x'), 4), 0)
    b.load(flags, 0, type_=INDEX)
    b.store(floats, 1.0, 1)
    b.load(floats, 0, type_=PAIR, align=8)
    body = b.finish()
    assert [_width(s) for s in walk_stmts(body)
            if s.op in (Op.LOAD, Op.STORE)] == [4, 1, 4, 8]
    assert verify(body, strict=False) == []


# --------------------------------------------------------------------------- #
# How the lanes agree
# --------------------------------------------------------------------------- #

def _alike(make, lanes=None):
    """What the verifier says of the value that `make` makes and a store
    takes."""
    b = _builder()
    buffer = _array(b)
    b.store(buffer, make(b, buffer), 0)
    return verify(b.finish(), strict=False, lanes=lanes)


def _own_place(b, buffer):
    """Each lane's element, said to be one that they all have."""
    return b.load(buffer, b.thread_id('x'), layout=SCALAR_LAYOUT)


def _of_one_lane(b, buffer, **kw):
    value = b.load(buffer, b.thread_id('x'),
                   layout=RegisterLayout((LaneAxis(32),)))
    return b.rawexpr('first({0})', value, layout=SCALAR_LAYOUT, pure=True,
                     **kw)


def test_a_lane_s_own_is_not_what_all_of_them_hold():
    found, = _alike(_own_place)
    assert 'its layout says every lane holds the same' in found
    # Where the text does not say that it reads another lane's registers,
    # nobody can know.
    found, = _alike(_of_one_lane)
    assert 'its layout says every lane holds the same' in found


def test_one_lane_has_none_to_differ_from():
    assert _alike(_own_place, lanes=1) == []
    assert _alike(_own_place, lanes=32) != []


def test_what_one_lane_hands_to_all_is_the_same_in_each():
    """Its uniformity is the operand's, which a caller may narrow and never
    widen, and so is that of what is computed from it."""
    assert _alike(lambda b, s: _of_one_lane(b, s, crosslane=True)) == []

    def squared(b, buffer):
        one = _of_one_lane(b, buffer, crosslane=True)
        return b.op('mul', ONE, one, one)
    assert _alike(squared) == []


def test_a_fault_is_reported_where_it_is_made():
    def squared(b, buffer):
        one = _own_place(b, buffer)
        return b.op('mul', ONE, one, one)
    found, = _alike(squared)
    assert found.startswith('load')


def test_a_text_that_reads_the_lane_has_no_place_all_of_them_share():
    """`table[{0}]`, each lane its element of a run: the operand is one
    number and what the text makes of it is not."""
    b = _builder()
    first = b.const(8, INDEX)
    each = b.rawexpr('table[{0} + lane]', first, type_=ONE,
                     uniform=Uniformity.LANE)
    same = b.rawexpr('table[{0}]', first, type_=ONE)
    assert first.layout == same.layout == SCALAR_LAYOUT
    assert each.layout is None


def test_nor_has_a_read_that_a_lane_moves():
    this = SimpleNamespace(num_threads=32)
    b = _builder()
    own, all_ = b.thread_id('x'), b.const(8, INDEX)
    assert Symbol._read_layout(this, [0, 1], None, all_) == SCALAR_LAYOUT
    assert Symbol._read_layout(this, [0, 1], None, own) is None
    assert Symbol._read_layout(this, [0, 1], own, None) is None


# --------------------------------------------------------------------------- #
# What an address is aligned to
# --------------------------------------------------------------------------- #

def _accesses(space, **kw):
    b = _builder()
    buffer = _array(b, space)
    b.store(buffer, b.load(buffer, 0, type_=PAIR, **kw), 2, **kw)
    body = b.finish()
    return ([s.attr('align') for s in walk_stmts(body)
             if s.op in (Op.LOAD, Op.STORE)], verify(body, strict=False))


def test_registers_are_aligned_to_an_element():
    """An array of them has no more, and a wide access that claims nothing
    of it says so."""
    assert _accesses(MemSpace.REGISTER) == ([RELAXED, RELAXED], [])


def test_what_a_pass_points_at_registers_claims_no_more():
    """Whatever memory proved of its address."""
    b = _builder()
    buffer = _array(b)
    b.store(buffer, b.load(buffer, 0, type_=PAIR, align=8), 2, align=8)
    b.store(buffer, b.load(buffer, 4), 5)
    kept = [dict(kept_facts(s)) for s in walk_stmts(b.finish())
            if s.op in (Op.LOAD, Op.STORE)]
    assert kept == 2 * [{'width': 8, 'align': RELAXED}] + 2 * [{'width': 4}]


def test_of_memory_somebody_has_to_say_it():
    claims, found = _accesses(MemSpace.SHARED)
    assert claims == [None, None]
    assert ['no alignment claim' in f for f in found] == [True, True]
    assert _accesses(MemSpace.SHARED, align=8) == ([8, 8], [])


def test_a_message_is_no_cast():
    """What a block read asks of its address is the engine's to say."""
    b = _builder()
    source = b.extern_value('m0', BufferType(F32, (4096,), MemSpace.GLOBAL),
                            hint='m0')
    v = b.value(ScalarType(F32, 8), hint='blk', uniform=Uniformity.LANE)
    read = b._emit_op(Op.LOAD, (v,), (source, 0), pure=False,
                      effect=Effect.READ,
                      accesses=(Access(Effect.READ, MemSpace.GLOBAL, source),),
                      attrs=(('width', 32),))
    found = verify((read,), strict=False)
    assert any('no alignment claim' in f for f in found)
    message = replace(read, attrs=read.attrs + (('engine', 'block2d'),))
    assert not any('no alignment claim' in f
                   for f in verify((message,), strict=False))


# --------------------------------------------------------------------------- #
# The wait behind a loop
# --------------------------------------------------------------------------- #

def _two_copies(distance, stages=1):
    """A loop over the elements that copies two operands of each and waits
    for both at once, with the copies of the next element issued ahead for
    `distance` of them: the loop, and what stands behind it."""
    b = _builder()
    count = b.extern_value('numElements0', SIZE, hint='count')
    start = b.extern_value('start', SIZE, uniform=Uniformity.MULT,
                           hint='start')
    inside = b.op('lt', BOOL, start, count, hint='inside')
    first = b.op('select', SIZE, inside, start, 0, hint='batchId1',
                 escapes=True)
    windows = [b.alloc(F32, (64,), MemSpace.SHARED, hint='s', extern=f's{j}')
               for j in range(2)]
    with b.for_('start', count, 'stride', hint='batchId0', index_type=SIZE,
                peel_index=first, uniform=Uniformity.MULT) as f:
        ahead = b.op('add', SIZE, f.induction, 'stride', hint='ahead1')
        fits = b.op('lt', BOOL, ahead, count, hint='inbatch1')
        f._next_index = b.op('select', SIZE, fits, ahead, f.induction,
                             hint='batchId1', escapes=True)
        sources = [_binding(b, f.induction, base=f'{SRC}{j}',
                            name=f'glb_m0_{j}') for j in range(2)]
        out = _binding(b, f.induction, base=DST, name='glb_m1', writable=True)
        lane, tokens = b.thread_id('x'), []
        for window, source in zip(windows, sources):
            b.mark('defines', window)
            tokens.append(b.copy_async(window, source, dst_index=(lane,),
                                       src_index=(lane,)))
        b.store(out, 0.0, 1)
        b.wait(*tokens)
        for j, window in enumerate(windows):
            b.store(out, b.load(window, lane, hint='u'),
                    b.op('add', INDEX, lane, 32 * j))
        b.barrier(Participants.MULT, threads=32)
    body = b.finish()
    assert verify(body, strict=False) == []
    report = []
    out = wrap_loads(body, b.scratch, distance=distance, stages=stages,
                     report=report)
    moved = [line for line in report if line.startswith('+')]
    assert len(moved) == distance, report
    loop = _loop(out)
    return out, loop, out[out.index(loop) + 1:]


@pytest.mark.parametrize('stages', [1, 2])
@pytest.mark.parametrize('distance', [1, 2])
def test_behind_a_loop_it_waits_for_what_the_loop_leaves(distance, stages):
    """The copies of the element after the last one: those that the loop
    issues ahead and nothing else.  A copy that a trip issues for itself is
    waited for in the trip, and named behind the loop as well it was consumed
    twice -- or was no value there at all."""
    out, loop, behind = _two_copies(distance, stages)
    held = [t for t in loop.target if 'token' in repr(t)]
    assert len(held) == distance
    waits = [s for s in behind if s.op is Op.WAIT]
    assert [list(w.args) for w in waits] == [held]
    assert verify(out, strict=False) == []


@pytest.mark.parametrize('distance', [1, 2])
def test_in_the_loop_it_waits_for_both(distance):
    """Of each transfer the copy that the trip came in with, or its own."""
    out, loop, _ = _two_copies(distance)
    wait, = [s for s in walk_stmts(loop.regions[0].body) if s.op is Op.WAIT]
    given = {t.id for t in loop.regions[0].args}
    own = {t.id for s in loop.regions[0].body if s.op is Op.COPY_ASYNC
           for t in s.target}
    names = [a.id for a in wait.args]
    assert len(names) == 2
    assert sum(n in given for n in names) == distance
    assert sum(n in own for n in names) == 2 - distance


def test_the_window_behind_the_loop_is_the_one_ahead_of_it():
    """With two stages a trip reads a window of its own, which is none any
    more behind the loop."""
    out, loop, behind = _two_copies(2, stages=2)
    inside = {s.target[0].id for s in walk_stmts(loop.regions[0].body)
              if s.op is Op.ALLOC}
    wait, = [s for s in behind if s.op is Op.WAIT]
    named = {a.base.id for a in wait.accesses if hasattr(a.base, 'id')}
    assert len(inside) == 4 and not named & inside, (inside, named)


# --------------------------------------------------------------------------- #
# A finding is an error
# --------------------------------------------------------------------------- #

def _sound():
    b = _builder()
    at = b.op('add', INDEX, b.thread_id('x'), 1, hint='a')
    b.store(_array(b), 1.0, at)
    return b.finish()


def _run(body, verify, passes=()):
    pm = PassManager(verify=verify)
    for name, fn in passes:
        pm.add(Rewrite(name, fn))
    pc = BodyContext(body, where='test')
    pm.run(pc)
    return pc.body


def _drop_the_sum(body):
    return tuple(s for s in body if s.op != 'add')


def test_a_body_is_looked_at_as_it_is_built():
    broken = _drop_the_sum(_sound())
    assert _run(broken, 'off') == broken
    for verify_ in ('ends', 'passes'):
        with pytest.raises(BrokenRule, match='^test: store: operand'):
            _run(broken, verify_)


def test_between_the_passes_it_names_the_one():
    passes = [('keeps', lambda body: body), ('drops', _drop_the_sum)]
    assert _run(_sound(), 'off', passes)
    assert _run(_sound(), 'ends', passes)
    with pytest.raises(BrokenRule, match='^test after drops: store: operand'):
        _run(_sound(), 'passes', passes)


def _product():
    ops = Operations(shapes={'A': (4, 4), 'B': (4, 4), 'C': (4, 4)})
    ops.product('C', 'A', 'B')
    return ops


def test_a_kernel_of_one_lane_a_multiplication():
    """The one for a device that nobody named: what its transfers read is
    said to be the same in every lane, of which there is one."""
    _product().build('generic', backend='acpp', ir_verify='ends')


def _without_one(body):
    """`body` less one of its statements, however deep that stands."""
    for k, s in enumerate(body):
        yield body[:k] + body[k + 1:]
        for i, r in enumerate(s.regions):
            for inner in _without_one(r.body):
                regions = list(s.regions)
                regions[i] = replace(r, body=inner)
                yield (body[:k] + (replace(s, regions=tuple(regions)),)
                       + body[k + 1:])


def _bodies_broken(monkeypatch, which):
    """Has the bodies of the numbers `which` built without a statement that
    something in them needs.  Returns the lanes each body was built for."""
    whole = abstract_instruction.AbstractInstruction._optimize_shared_body
    built = []

    def broken(*args, **kw):
        body = whole(*args, **kw)
        built.append(kw.get('lanes'))
        if len(built) - 1 not in which:
            return body
        return next(b for b in _without_one(body) if verify(b, strict=False))
    monkeypatch.setattr(abstract_instruction.AbstractInstruction,
                        '_optimize_shared_body', staticmethod(broken))
    return built


def test_the_body_that_is_emitted_is_the_last_to_be_looked_at(monkeypatch):
    """What follows the passes -- resources, descriptors, the lanes' bases --
    is under the check too."""
    _product().build(ir_verify='ends')
    built = _bodies_broken(monkeypatch, {0})
    with pytest.raises(BrokenRule, match='^shared body as emitted: '):
        _product().build(ir_verify='ends')
    assert built and None not in built


def test_a_finding_comes_out_of_a_build_that_is_only_tried(monkeypatch):
    """Alike products are merged on trial, and a trial that fails is dropped:
    the kernel would be built another way, and nobody would know."""
    ops = Operations(shapes={f'{m}{i}': (4, 4) for m in 'ABC'
                             for i in range(4)})
    for i in range(4):
        ops.product(f'C{i}', f'A{i}', f'B{i}')

    def build():
        ops.build('gfx942', backend='hip', ir_verify='ends')
    with monkeypatch.context() as patch:
        built = _bodies_broken(patch, ())
        build()
    assert len(built) == 2, 'the trial, and what it was given up for'
    built = _bodies_broken(monkeypatch, {0})
    with pytest.raises(BrokenRule, match='^shared body as emitted: '):
        build()
    assert len(built) == 1


def test_the_option_takes_three_words(monkeypatch):
    target = Context(arch='sm_90', backend='cuda', fp_type=F32).target

    def asked(**options):
        resolved = Options(**options).resolve(target)
        # No kernel is another for being looked at (`codegen`).
        assert 'ir_verify' not in resolved.delta()
        return resolved.ir_verify
    for text in ('off', 'ends', ' Passes'):
        monkeypatch.setenv('TF_IR_VERIFY', text)
        assert asked() == text.strip().lower()
        assert asked(ir_verify='off') == 'off'
    monkeypatch.setenv('TF_IR_VERIFY', 'always')
    with pytest.raises(ValueError, match='off, ends or passes'):
        asked()


def test_insisting_says_which_body_it_was():
    insist(_sound(), 'mine')
    with pytest.raises(BrokenRule, match='^mine: '):
        insist(_drop_the_sum(_sound()), 'mine')

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Reads of a register written in place are never shared, merged or hoisted
across the write.

The IR names a value by its id, and a value written in place -- `declare`,
then `assign`, `accumulate`, a call or an asm statement writing it -- keeps
its id across the write.  Every layer that reuses a pure computation by the
ids of its operands therefore took a read behind a write for the read ahead
of it: the builder's sharing (`IRBuilder._shared`), `passes.cse`, and
`passes.licm` and `passes.converge_crosslane`, which move a pure statement
whose operands no statement of the region defines.  The live instance was
step 8's `_WgmmaBig.drain` and `meet` written as sums of the registers: every
drain took the first drain's sum, and a pass's meeting the pass before's.

What is checked: in the builder, a read behind a write is its own, a read
ahead of a loop that writes the operand behind a read of it in the body is
refused where the loop closes -- every loop the builder opens, structured or
raw -- a result written in place since is not shared again, and a discarded
attempt leaves the keys as they were; in `cse`, a read behind a write, in a
loop that writes it, or behind a branch that does, is kept, and ESIMD's DPAS
written back into its accumulator stays one product a statement; `licm`
and `converge_crosslane` leave a read of what their region writes where it
stands.  Every share there was stays.  And `_WgmmaBig` with the sums again:
each drain and meeting its own sum, and the oracle's numbers right.
"""

from __future__ import annotations

import re

import pytest

from tensorforge.backend.pir import passes
from tensorforge.backend.pir.build import IRBuilder, _cons_key
from tensorforge.backend.pir.core import (BOOL, IRError, Op, ScalarType, Stmt,
                                          Uniformity, dump, walk_stmts)
from tensorforge.common.basic_types import Datatype

F32 = ScalarType(Datatype.F32)


def _builder():
    return IRBuilder(fptype=Datatype.F32)


def _operands(b, *hints):
    return [b.declare(hint=h) for h in hints]


class _Boom(Exception):
    """An exception of the caller's, on its way out of a loop."""


#: Every loop the builder opens: structured, and raw, whose head the
#: builder reads (`build._LOOP_HEAD`).
LOOPS = {
    'for_': lambda b: b.for_(0, 4),
    'while_': lambda b: b.while_(0),
    'For': lambda b: b.For('int i = 0; i < 4; ++i'),
    'For unrolled': lambda b: b.For('int i = 0; i < 4; ++i', unroll=True),
    'For unrolled by 2': lambda b: b.For('int i = 0; i < 4; ++i', unroll=2),
    'While': lambda b: b.While('true'),
}


# -- the builder ----------------------------------------------------------------- #

def test_a_read_behind_a_write_is_its_own():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s, hint='x')
    write = b.assign(r, b.const(1.0))
    y = b.op('add', F32, r, s, hint='y')
    assert y is not x
    body = b.finish()
    adds = [i for i, st in enumerate(body) if st.op == 'add']
    assert [body[i].target[0] for i in adds] == [x, y]
    # The second sum reads `r` behind the write.
    assert adds[0] < body.index(write) < adds[1]


def test_two_reads_with_no_write_between_are_one():
    """Every share there was: another value written between, or none, and
    two reads behind the same write."""
    b = _builder()
    r, s, q = _operands(b, 'r', 's', 'q')
    x = b.op('add', F32, r, s)
    assert b.op('add', F32, r, s) is x
    b.assign(q, b.const(1.0))
    assert b.op('add', F32, r, s) is x
    b.assign(r, b.const(2.0))
    y = b.op('add', F32, r, s)
    assert b.op('add', F32, r, s) is y is not x
    b.finish()


def test_a_write_in_a_branch_counts_behind_it():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    with b.if_(b.op('lt', BOOL, b.thread_id('x'), 6)):
        # Ahead of the write in the branch: the read ahead of it.
        assert b.op('add', F32, r, s) is x
        b.assign(r, b.const(1.0))
    assert b.op('add', F32, r, s) is not x
    b.finish()


@pytest.mark.parametrize('loop', sorted(LOOPS))
def test_a_read_shared_from_ahead_of_a_loop_that_writes_it_is_refused(loop):
    """The key cannot see a write behind the read, so the loop's close
    refuses it: every trip after the first would read the first trip's
    sum."""
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    with pytest.raises(IRError, match='shared from ahead of a loop'):
        with LOOPS[loop](b):
            assert b.op('add', F32, r, s) is x
            b.assign(r, b.const(1.0))


def test_a_write_in_an_inner_loop_refuses_the_outer_one():
    """The read in the outer loop's body, the write in an inner loop behind
    it: still behind the read on the outer loop's next trip."""
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    with pytest.raises(IRError, match='shared from ahead of a loop'):
        with b.for_(0, 4):
            assert b.op('add', F32, r, s) is x
            with b.for_(0, 2):
                b.accumulate(r, b.const(1.0))


@pytest.mark.parametrize('loop', sorted(LOOPS))
def test_a_read_behind_the_loop_s_write_is_neither_shared_nor_refused(loop):
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    with LOOPS[loop](b):
        b.assign(r, b.const(1.0))
        assert b.op('add', F32, r, s) is not x
    b.finish()


@pytest.mark.parametrize('loop', sorted(LOOPS))
def test_a_loop_that_writes_other_values_keeps_the_share(loop):
    b = _builder()
    r, s, q = _operands(b, 'r', 's', 'q')
    x = b.op('add', F32, r, s)
    with LOOPS[loop](b):
        assert b.op('add', F32, r, s) is x
        b.assign(q, b.const(1.0))
    b.finish()


@pytest.mark.parametrize('block', ['If', 'Scope', 'Block'])
def test_a_raw_block_that_does_not_iterate_keeps_the_share(block):
    """A raw block runs its region once where its head is no loop: a write
    behind the read in it does not reach the read."""
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    opened = {'If': lambda: b.If('c'), 'Scope': b.Scope,
              'Block': lambda: b.Block('')}[block]()
    with opened:
        assert b.op('add', F32, r, s) is x
        b.assign(r, b.const(1.0))
    assert b.op('add', F32, r, s) is not x
    b.finish()


def test_a_shared_result_written_in_place_is_not_shared_again():
    """What the result holds behind the write is no longer the sum."""
    b = _builder()
    u, w = _operands(b, 'u', 'w')
    a = b.op('add', F32, u, w, hint='a')
    b.call_stmt('tensorforge::pin', a, writes=(a,))
    assert b.op('add', F32, u, w) is not a
    b.finish()


def test_a_shared_result_the_loop_writes_in_place_is_refused():
    b = _builder()
    u, w = _operands(b, 'u', 'w')
    a = b.op('add', F32, u, w, hint='a')
    with pytest.raises(IRError, match='shared from ahead of a loop'):
        with b.for_(0, 4):
            assert b.op('add', F32, u, w) is a
            b.call_stmt('tensorforge::pin', a, writes=(a,))


def test_an_exception_in_the_loop_is_not_turned_into_a_refusal():
    """The loop's close checks nothing while the caller's exception is on
    its way out: a refusal in its place would hide it."""
    b = _builder()
    r, s = _operands(b, 'r', 's')
    b.op('add', F32, r, s)
    with pytest.raises(_Boom):
        with b.for_(0, 4):
            b.op('add', F32, r, s)
            b.assign(r, b.const(1.0))
            raise _Boom()


def _ahead_of_an_attempt(b):
    """A statement of no consequence between a shared result and the attempt
    behind it.

    `IRBuilder._rollback` keeps what was shared ahead of an attempt by the
    body index each entry recorded -- `len(body)` once its producer was in,
    one past the producer -- and drops every entry at the attempt's mark or
    past it.  So a result produced as the last statement ahead of an attempt
    goes with the attempt: a share lost, never a wrong one.  That off-by-one
    is older than the guard and stays as it is, since mending it would
    change kernel text; the tests behind this ask what the guard owns."""
    b.declare(hint='q')


def test_a_discarded_write_leaves_the_keys_as_they_were():
    """A discarded attempt wrote nothing: the writes counted and the reads
    recorded are what they were (`_version`, `_carry_seq`), the key of a
    read behind the attempt is the key without it, and what is shared behind
    it, and the body, are what they are without it.  A statement stands
    between the shared result and the attempt (`_ahead_of_an_attempt`: the
    rollback's off-by-one drops a result produced right ahead of one)."""
    def build(attempt):
        b = _builder()
        r, s = _operands(b, 'r', 's')
        x = b.op('add', F32, r, s)
        _ahead_of_an_attempt(b)
        before = (dict(b._version), b._carry_seq)
        if attempt:
            with b.speculative() as spec:
                b.assign(r, b.const(1.0))
                spec.discard()
        assert (b._version, b._carry_seq) == before
        key = _cons_key('add', F32, (r, s))
        assert b._versioned(key) is key
        shared = b.op('add', F32, r, s) is x
        return shared, dump(b.finish())
    with_attempt, without = build(True), build(False)
    assert with_attempt == without
    assert with_attempt[0]


def test_an_attempt_that_raises_leaves_the_keys_as_they_were():
    """As a discarded attempt does, the statement between the shared result
    and the attempt as there (`_ahead_of_an_attempt`)."""
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    _ahead_of_an_attempt(b)
    before = (dict(b._version), b._carry_seq)
    with pytest.raises(_Boom):
        with b.speculative():
            b.assign(r, b.const(1.0))
            raise _Boom()
    assert (b._version, b._carry_seq) == before
    assert b.op('add', F32, r, s) is x
    b.finish()


def test_a_discarded_share_in_a_loop_is_not_held_against_it():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    x = b.op('add', F32, r, s)
    with b.for_(0, 4):
        with b.speculative() as spec:
            assert b.op('add', F32, r, s) is x
            spec.discard()
        b.assign(r, b.const(1.0))
    b.finish()


# -- cse ------------------------------------------------------------------------- #
#
# The sums emitted as statements of their own, past the builder's sharing,
# for `cse` alone to merge.

def _sum(b, r, s, hint):
    v = b.value(F32, hint=hint)
    b.emit(Stmt(op='add', target=(v,), args=(r, s)))
    return v


def _count(body, op='add'):
    return sum(1 for st in walk_stmts(body) if st.op == op)


def test_cse_keeps_a_read_behind_a_write():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    _sum(b, r, s, 'x')
    b.assign(r, b.const(1.0))
    _sum(b, r, s, 'y')
    assert _count(passes.cse(b.finish())) == 2


def test_cse_merges_reads_with_no_write_between():
    b = _builder()
    r, s, q = _operands(b, 'r', 's', 'q')
    _sum(b, r, s, 'x')
    b.assign(q, b.const(1.0))
    _sum(b, r, s, 'y')
    b.assign(r, b.const(2.0))
    _sum(b, r, s, 'z')
    _sum(b, r, s, 'w')
    assert _count(passes.cse(b.finish())) == 2


@pytest.mark.parametrize('loop', sorted(LOOPS))
def test_cse_keeps_a_read_in_a_loop_that_writes_it_behind(loop):
    b = _builder()
    r, s = _operands(b, 'r', 's')
    _sum(b, r, s, 'x')
    with LOOPS[loop](b):
        _sum(b, r, s, 'y')
        b.assign(r, b.const(1.0))
    assert _count(passes.cse(b.finish())) == 2


@pytest.mark.parametrize('loop', sorted(LOOPS))
def test_cse_merges_into_a_loop_that_writes_other_values(loop):
    b = _builder()
    r, s, q = _operands(b, 'r', 's', 'q')
    _sum(b, r, s, 'x')
    with LOOPS[loop](b):
        _sum(b, r, s, 'y')
        b.assign(q, b.const(1.0))
    assert _count(passes.cse(b.finish())) == 1


def test_cse_merges_two_reads_of_a_trip_ahead_of_its_write():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    with b.for_(0, 4):
        _sum(b, r, s, 'y')
        _sum(b, r, s, 'z')
        b.assign(r, b.const(1.0))
        _sum(b, r, s, 'w')
    assert _count(passes.cse(b.finish())) == 2


def test_cse_keeps_a_read_behind_a_branch_that_writes():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    _sum(b, r, s, 'x')
    with b.if_(b.op('lt', BOOL, b.thread_id('x'), 6)):
        _sum(b, r, s, 'y')
        b.assign(r, b.const(1.0))
    _sum(b, r, s, 'z')
    body = passes.cse(b.finish())
    # The branch's read ahead of its write is the one ahead of the branch.
    assert _count(body) == 2
    (branch,) = [st for st in body if st.op == Op.IF]
    assert _count(branch.regions[0].body) == 0


def test_cse_takes_nothing_from_a_scope_that_has_ended():
    """What a branch or a loop computed for itself nothing behind it has."""
    b = _builder()
    r, s = _operands(b, 'r', 's')
    cond = b.op('lt', BOOL, b.thread_id('x'), 6)
    with b.if_(cond):
        _sum(b, r, s, 'x')
    with b.for_(0, 4):
        _sum(b, r, s, 'y')
        with b.if_(cond):
            _sum(b, r, s, 'z')
        _sum(b, r, s, 'w')
    _sum(b, r, s, 'v')
    with b.if_(cond):
        _sum(b, r, s, 'u')
    body = passes.cse(b.finish())
    # One each in the branch, in the loop and behind it.
    assert [_count((st,)) for st in body
            if st.regions or st.op == 'add'] == [1, 1, 1, 0]


def test_cse_keeps_each_dpas_written_back_into_its_accumulator():
    """ESIMD's DPAS (`intel.dpas_matmul`): D written into the assignment to
    the accumulator, a pure matrix op over A, B and the accumulator.  The
    same A and B twice, the accumulator written between: two products."""
    from tensorforge.backend.instructions.compute.primitives import intel
    from tensorforge.backend.pir.core import join_layout
    b = _builder()
    acc = b.declare(ScalarType(Datatype.F32, 8), hint='dacc')
    af = b.declare(ScalarType(Datatype.TF32, 4), hint='ahi')
    bf = b.declare(ScalarType(Datatype.TF32, 8), hint='bhi')
    q, p = intel.TF32_PLAN.products[0]
    for _ in range(2):
        b.assign(acc, b.matrix_mac(
            'dpas_esimd', (8, 16, 8),
            (Datatype.TF32, Datatype.TF32, Datatype.F32, Datatype.F32),
            (af,), (bf,), (acc,), result=acc.type, hint='dp',
            layout=join_layout((acc, bf, af)), materialize=False,
            term=(q, p), modifiers=(('depth', 8),), plan=intel.TF32_PLAN))
    body = passes.cse(b.finish())
    assert _count(body, Op.MATRIX_MAC) == 2
    assigned = [st.args[1] for st in body if st.attr('assign')]
    assert len(set(v.id for v in assigned)) == 2


# -- licm and converge_crosslane ------------------------------------------------- #

def _loop_body(body):
    (loop,) = [st for st in body if st.op == Op.FOR]
    return loop.regions[0].body


def test_licm_keeps_a_read_of_what_the_loop_writes():
    b = _builder()
    r, s = _operands(b, 'r', 's')
    with b.for_(0, 4):
        y = _sum(b, r, s, 'y')
        b.assign(r, y)
    body = passes.licm(b.finish())
    assert _count(_loop_body(body)) == 1


def test_licm_hoists_a_read_of_what_the_loop_does_not_write():
    b = _builder()
    r, s, q = _operands(b, 'r', 's', 'q')
    with b.for_(0, 4):
        y = _sum(b, r, s, 'y')
        b.assign(q, y)
    body = passes.licm(b.finish())
    assert _count(_loop_body(body)) == 0


def test_licm_keeps_a_result_the_loop_writes_in_place():
    b = _builder()
    u, w = _operands(b, 'u', 'w')
    with b.for_(0, 4):
        a = _sum(b, u, w, 'a')
        b.call_stmt('tensorforge::pin', a, writes=(a,))
    body = passes.licm(b.finish())
    assert _count(_loop_body(body)) == 1


def _crosslane(write_first):
    b = _builder()
    r = b.declare(hint='r', uniform=Uniformity.LANE)
    with b.if_(b.op('lt', BOOL, b.thread_id('x'), 6)):
        if write_first:
            b.assign(r, b.const(1.0))
        b.rawexpr('__shfl_sync(0xffffffff, {0}, 0)', r, type_=F32,
                  pure=True, crosslane=True, hint='bc')
        if not write_first:
            b.assign(r, b.const(1.0))
    body = passes.converge_crosslane(b.finish())
    (guard,) = [st for st in body if st.op == Op.IF]
    return ([st for st in body if st.attr('crosslane')],
            [st for st in guard.regions[0].body if st.attr('crosslane')])


def test_a_crosslane_read_of_what_its_guard_wrote_stays_in_the_guard():
    ahead, inside = _crosslane(write_first=True)
    assert (len(ahead), len(inside)) == (0, 1)


def test_a_crosslane_read_ahead_of_its_guard_s_write_leaves_the_guard():
    ahead, inside = _crosslane(write_first=False)
    assert (len(ahead), len(inside)) == (1, 0)


# -- `_WgmmaBig` with the sums of step 8'' ---------------------------------------- #

def _drain_as_sums(self, b, fp):
    """`_WgmmaBig.drain` as step 8'' wrote it: D big added into its total as
    a sum of the two registers, assigned."""
    for total, acc in zip(self.totals, self.bigs):
        b.assign(total, b.op('add', fp, total, acc, hint='ct'))
        b.assign(acc, b.const(0.0, fp))


def _meet_as_sums(self, b, fp, accs):
    """`_WgmmaBig.meet` as step 8'' wrote it: D = (total + D big) + D, the
    sums as values, assigned."""
    for acc, total, lead in zip(accs, self.totals, self.bigs):
        b.assign(acc, b.op('add', fp, b.op('add', fp, total, lead,
                                           hint='ct'), acc, hint='c'))


@pytest.fixture
def as_sums(monkeypatch):
    from tensorforge.backend.instructions.compute import multi_element
    monkeypatch.setattr(multi_element._WgmmaBig, 'drain', _drain_as_sums)
    monkeypatch.setattr(multi_element._WgmmaBig, 'meet', _meet_as_sums)


@pytest.mark.parametrize('groups', ['unrolled', 'loop'])
def test_every_drain_and_meeting_as_a_sum_is_its_own(as_sums, groups):
    """o8 under `6xbf16/2` on wgmma, two passes over N, D big drained every
    block, its drains and meetings as sums of the registers: each its own
    sum, as many as `test_hiorder_tile`'s `+=` count -- where by ids alone
    every drain took the first drain's sum, and the second pass's meeting
    the first pass's (12-12)."""
    import test_hiorder_tile as hot
    from tensorforge.generators import element_group as eg
    gen = hot._kernel(8, 'sm_90a', matrix_groups=groups, **hot.BF2)
    section = gen.built._element_group.section
    tile = section.tile
    assert (tile.split, tile.passes, tile.restart) == ('6xbf16/2', 2, 1)
    (step,) = [s for s in section.steps if s.lowering == 'wgmma']
    src = gen.get_kernel()
    sets = len(re.findall(r'\bfloat v\d+_cb\{\};', src))
    assert sets == len(re.findall(r'\bfloat v\d+_ct\{\};', src)) > 0
    drains = sum(count - 1 if groups == 'unrolled' else 1
                 for _, count in eg.tile_pass_chunks(section, step))
    assert len(re.findall(r'\bv\d+_ct \+ v\d+_cb\b', src)) == sets * (
        drains + tile.passes)


@pytest.mark.oracle
def test_the_drains_as_sums_compute_on_the_oracle(as_sums):
    """o6 under `6xbf16/2` on wgmma, its blocks written out, D big drained
    after each, the drains as sums: right against NumPy -- the case step
    8'' failed (`test_6xbf16_of_two_accumulators_on_the_oracle[1-sm_90a]`),
    every drain but the first taking the first drain's sum."""
    import test_hiorder_tile as hot
    gen, _ = hot._on_the_oracle('sm_90a', 6, 17, matrix_groups='unrolled',
                                matrix_split_restart=1, **hot.BF2)
    tile = gen.built._element_group.section.tile
    assert (tile.split, tile.restart, tile.groups) == ('6xbf16/2', 1,
                                                       'unrolled')

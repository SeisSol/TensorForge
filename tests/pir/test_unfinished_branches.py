# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a body is asked to hold and would not.

A branch joins the body with its second arm, a block that is split into roles
with the last of them.  Left without that, all that the parts before it do was
gone from the kernel without a word, and a second arm alone stood under the
condition of the first.  An access to an operand that nobody has bound was
written as one to `None[...]`.
"""

from __future__ import annotations

import pytest

from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, IRError, MemSpace, Op,
                                          walk_stmts)
from tensorforge.backend.pir.emit import Emitter
from tensorforge.backend.pir.roles import Role, RoleSplit
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context

F32 = Datatype.F32
CONTEXT = Context(arch='sm_90', backend='cuda', fp_type=F32)


@pytest.fixture
def b():
    return IRBuilder(fptype=F32, context=CONTEXT)


def _branch(b, roles):
    cond = b.op('lt', BOOL, b.thread_id('x'), 3, hint='c')
    if roles:
        return b.roles(cond, Role('first', 32), Role('second', 32))
    return b.if_else(cond, types=())


@pytest.mark.parametrize('roles', [False, True])
def test_a_branch_without_its_second_arm_is_an_error(b, roles):
    out = b.alloc(F32, (4,), MemSpace.GLOBAL, hint='o', extern='m0')
    with _branch(b, roles).then():
        b.store(out, 1.0, 0)
    with pytest.raises(IRError, match='waits for .*second'):
        b.finish()


def test_so_is_a_block_that_lacks_one_of_its_roles(b):
    names = ('first', 'second', 'third')
    roles = b.split_roles(RoleSplit(
        tuple(Role(n, 32, warps=(i, 1)) for i, n in enumerate(names)),
        first=13))
    for name in names[:2]:
        with roles.role(name):
            pass
    with pytest.raises(IRError, match='waits for the role third'):
        b.finish()


def test_in_a_loop_it_is_one_where_the_loop_ends(b):
    out = b.alloc(F32, (4,), MemSpace.GLOBAL, hint='o', extern='m0')
    with pytest.raises(IRError, match='waits for .*second'):
        with b.for_(0, 4) as loop:
            with _branch(b, False).then():
                b.store(out, 1.0, loop.induction)


@pytest.mark.parametrize('roles', [False, True])
def test_nor_is_the_second_arm_the_first(b, roles):
    with pytest.raises(IRError, match='built ahead of the first'):
        with _branch(b, roles).otherwise():
            pass


@pytest.mark.parametrize('around', ['loop', 'guard'])
def test_an_error_ahead_of_the_second_arm_is_the_one_that_is_told(b, around):
    cond = b.op('lt', BOOL, b.thread_id('y'), 1)
    with pytest.raises(KeyError):
        with b.for_(0, 4) if around == 'loop' else b.if_(cond):
            with _branch(b, False).then():
                pass
            raise KeyError


def test_an_attempt_that_is_given_up_leaves_no_half(b):
    """Nor takes one along that waits around it."""
    around = _branch(b, False)
    with around.then():
        pass
    with b.speculative() as attempt:
        with _branch(b, False).then():
            pass
        attempt.discard()
    with pytest.raises(IRError, match='waits for its second arm'):
        b.finish()
    with around.otherwise():
        pass
    assert [s.op for s in walk_stmts(b.finish())].count(Op.IF) == 1


def test_an_access_to_no_buffer_is_an_error(b):
    b.load(None, 0, hint='x')
    with pytest.raises(IRError, match='no binding of the operand'):
        Emitter(Writer(), CONTEXT).run(b.finish())

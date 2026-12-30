# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A buffer that is bound where something first asks for it
(`IRBuilder.bind_late`).

What an operation under a condition reads or writes may be reached by a
pointer of the element's own.  Bound at the head of a trip, the pointer is
read for every element of the batch, and most of them have nothing there.

Checked: that nothing is bound before something asks; that a region and those
in it share one binding, and two that stand side by side have one each; that
one made ahead of a region serves it; and that an attempt that is discarded
leaves none behind."""

from __future__ import annotations

import pytest

from tensorforge.backend.pir import IRBuilder, MemSpace, dump
from tensorforge.backend.pir.core import BOOL
from tensorforge.common.basic_types import Datatype


class _Late:
    """A builder with a buffer `m` that is bound late, and what bound it."""

    def __init__(self):
        self.builder = IRBuilder(fptype=Datatype.F32)
        self.made = []
        self.builder.bind_late('m', self._make)

    def _make(self, builder):
        self.made.append(builder.alloc(Datatype.F32, (4,), MemSpace.REGISTER,
                                       hint='m'))
        builder.bind_buffer('m', self.made[-1])

    def ask(self):
        return self.builder.bound_buffer('m')

    def condition(self):
        b = self.builder
        return b.op('lt', BOOL, b.thread_id('x'), 6)


@pytest.fixture
def late():
    return _Late()


def test_nothing_is_bound_before_something_asks(late):
    b = late.builder
    other = b.alloc(Datatype.F32, (4,), MemSpace.REGISTER, hint='n')
    b.bind_buffer('n', other)
    assert b.bound_buffer('n') is other and b.bound_buffer('o') is None
    assert b.bound_buffer(None) is None
    assert late.made == []
    first = late.ask()
    assert late.made == [first] and late.ask() is first
    assert late.made == [first]


def test_a_region_and_those_in_it_share_one(late):
    b, live = late.builder, late.condition()
    with b.if_(live):
        first = late.ask()
        with b.if_(live):
            assert late.ask() is first
    with b.if_(live):
        second = late.ask()
        assert second is not first and late.ask() is second
    assert late.ask() not in (first, second)
    assert len(late.made) == 3


def test_an_inner_region_s_is_not_the_outer_one_s(late):
    """It stands behind a condition that the outer one's reads do not."""
    b, live = late.builder, late.condition()
    with b.if_(live):
        with b.if_(live):
            inner = late.ask()
        assert late.ask() is not inner


def test_one_made_ahead_of_a_region_serves_it(late):
    b, live = late.builder, late.condition()
    first = late.ask()
    with b.if_(live):
        assert late.ask() is first


def test_statements_that_are_put_in_later_bind_their_own(late):
    """A pass builds them apart (`IRBuilder.scratch`): nothing says that they
    stand behind what this body has bound."""
    first = late.ask()
    other = late.builder.scratch()
    second = other.bound_buffer('m')
    assert late.made == [first, second] and second is not first
    assert other.bound_buffer('m') is second
    assert late.ask() is first


def test_a_discarded_attempt_binds_nothing(late):
    b = late.builder
    with b.speculative() as spec:
        dropped = late.ask()
        spec.discard()
    kept = late.ask()
    assert kept is not dropped and late.ask() is kept
    with b.speculative() as spec:
        assert late.ask() is kept
        spec.discard()
    assert late.ask() is kept
    assert dump(b.finish()).count('alloc') == 1

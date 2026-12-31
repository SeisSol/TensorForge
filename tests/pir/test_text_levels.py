# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How many expressions the emitter writes one inside the other.

A value that has one reader becomes a part of that reader's expression, in
brackets of its own.  A sum of 720 numbers, each of whose parts is read by the
next one alone, had 720 pairs of them one inside the other so, and clang, which
compiles HIP and SYCL, reads 256."""

from __future__ import annotations

import re

import pytest

import test_amd_oracle as oracle
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import MemSpace, ScalarType
from tensorforge.backend.pir.emit import MOST_LEVELS, Emitter
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context

F32 = ScalarType(Datatype.F32)


def _text(state) -> str:
    """The body that stores what `state(b, number)` makes of the numbers
    `number(i)` in memory."""
    context = Context(arch='gfx942', backend='hip', fp_type=Datatype.F32)
    b = IRBuilder(fptype=Datatype.F32, context=context)
    held, out = (b.alloc(Datatype.F32, (1024,), MemSpace.GLOBAL, hint=hint,
                         extern=extern)
                 for hint, extern in (('i', 'm0'), ('o', 'm1')))
    b.store(out, state(b, lambda i: b.load(held, i, hint='v')), 0)
    writer = Writer()
    Emitter(writer, context).run(b.finish())
    return re.sub(r'(?m)^\s*float m[01]\[\d+\];\n', '', writer.get_src())


def _levels(text: str) -> int:
    """How many brackets are open at most."""
    depth = most = 0
    for char in text:
        depth += (char in '([{') - (char in ')]}')
        most = max(most, depth)
    return most


def _sum(terms):
    def state(b, number):
        total = number(0)
        for i in range(1, terms):
            total = b.op('add', F32, total, number(i), hint='s')
        return total
    return state


@pytest.mark.parametrize('terms,names', [
    (2, 0), (MOST_LEVELS, 0), (MOST_LEVELS + 1, 1), (720, 11)])
def test_a_long_sum_gets_names(terms, names):
    """What the store reads is the sum of the last ones and of one with a
    name, which is that of the 64 ahead of them and of another such one."""
    text = _text(_sum(terms))
    named = re.findall(r'(?m)^\s*float (\w+_s) = ', text)
    assert len(named) == names, text
    assert _levels(text) <= MOST_LEVELS + 2
    assert oracle._run([text], range(terms), 1)[0] == sum(range(terms))


def test_the_deeper_of_two_counts():
    """A product of two sums, a short one and one of as many numbers as go
    into it without a name."""
    def state(b, number):
        long, short = _sum(MOST_LEVELS)(b, number), _sum(3)(b, number)
        both = b.op('mul', F32, long, short, hint='p')
        return b.op('add', F32, both, number(1), hint='q')
    text = _text(state)
    assert len(re.findall(r'(?m)^\s*float \w+_p = ', text)) == 1, text
    assert not re.findall(r'(?m)^\s*float \w+_[sq] = ', text), text
    assert _levels(text) <= MOST_LEVELS + 2

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Inline assembly whose operands are values, not baked-in names.

An instruction with no intrinsic is written as assembly.  That does not make
it opaque.  What the statement reads and writes is exactly as knowable as for
any other vendor primitive --- the operands go in as values, the ones with a
read-write or write-only constraint go in as declared register accesses, and
two statements on different registers then provably do not conflict.
`mma.sync`, the instruction this was written for, is a matrix op now
(`Op.MATRIX_MAC`, `tests/pir/test_matrix_mac.py`), written as the same
assembly.

Raw text with the operand names interpolated would have two consequences
beyond the opacity count: the values it named would have no use edge, so
whatever produced them would be reachable by nothing and removable, and the
operand *numbering* would be maintained by hand in two places at once.

Numbering is the part worth checking mechanically.  Outputs and inputs share
one sequence, `%0` onward, so folding the accumulator into a single `"+f"`
operand shifts every input down by the number of accumulator registers.  Get
that wrong and the assembler reads different registers than intended and the
kernel still compiles --- no warning, no crash, wrong numbers.
"""

from __future__ import annotations

import pytest

from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (Effect, IRError, MemSpace, Op,
                                          ScalarType, walk)
from tensorforge.backend.pir.emit import Emitter
from tensorforge.common.basic_types import Datatype


def builder():
    return IRBuilder(fptype=Datatype.F32)


def emitted(body):
    lines = []
    Emitter(lines.append).run(body)
    return "\n".join(lines)


def test_the_operands_are_rendered_from_values():
    b = builder()
    c, x, y = (b.declare(hint=h) for h in 'cxy')
    b.asm_stmt('"mma "\n"{%0}, {%1}, {%2}, {%0};"',
               [('+f', c), ('r', x), ('r', y)])
    text = emitted(b.finish())
    assert f'"+f"({c})' in text
    assert f'"r"({x}), "r"({y})' in text


def test_a_written_operand_becomes_a_register_access():
    """The point of not being raw text.  `Effect.UNKNOWN` can never say that
    two of these do not conflict; a declared access on the accumulator can."""
    b = builder()
    c, x = b.declare(hint='c'), b.declare(hint='x')
    stmt = b.asm_stmt('"mma "\n"{%0}, {%1};"', [('+f', c), ('r', x)])
    assert stmt.effect == Effect.WRITE
    bases = {a.base for a in stmt.accesses}
    assert bases == {c}
    assert all(a.space == MemSpace.REGISTER for a in stmt.accesses)


def test_the_read_operands_are_uses():
    """Without a use edge the statement that produced a fragment is reachable
    by nothing, and `dce` is right to remove it."""
    b = builder()
    c, x = b.declare(hint='c'), b.declare(hint='x')
    stmt = b.asm_stmt('"mma "\n"{%0}, {%1};"', [('+f', c), ('r', x)])
    assert x in stmt.args and c in stmt.args


def test_a_numbering_mismatch_is_refused():
    """The failure that compiles cleanly and computes the wrong thing."""
    b = builder()
    c, x = b.declare(hint='c'), b.declare(hint='x')
    with pytest.raises(IRError, match="operands were given"):
        b.asm_stmt('"mma "\n"{%0}, {%1}, {%2};"', [('+f', c), ('r', x)])


def test_a_gap_in_the_numbering_is_refused():
    b = builder()
    c, x = b.declare(hint='c'), b.declare(hint='x')
    with pytest.raises(IRError, match="operands were given"):
        b.asm_stmt('"mma "\n"{%0}, {%2};"', [('+f', c), ('r', x)])


def test_an_output_after_an_input_is_refused():
    """Not a style rule: the assembler numbers outputs first, so an output
    listed later is numbered as though it were earlier."""
    b = builder()
    c, x = b.declare(hint='c'), b.declare(hint='x')
    with pytest.raises(IRError, match="outputs have to come first"):
        b.asm_stmt('"mma "\n"{%0}, {%1};"', [('r', x), ('+f', c)])


def test_a_written_operand_must_have_an_address():
    """A constraint that writes needs an lvalue; a literal or an expression
    would be written nowhere."""
    b = builder()
    with pytest.raises(IRError, match="not a value|address"):
        b.asm_stmt('"mma "\n"{%0};"', [('+f', 'v58[0][0]')])


def test_write_only_and_read_write_both_count_as_outputs():
    b = builder()
    d, c, x = (b.declare(hint=h) for h in 'dcx')
    stmt = b.asm_stmt('"mma "\n"{%0}, {%1}, {%2};"',
                      [('=f', d), ('+f', c), ('r', x)])
    assert {a.base for a in stmt.accesses} == {d, c}


def test_the_statement_is_pinned():
    """It is still assembly.  Nothing here can reason about the text, so it
    must not be hoisted or folded even though its memory effects are known."""
    b = builder()
    c = b.declare(hint='c')
    stmt = b.asm_stmt('"mma "\n"{%0};"', [('+f', c)])
    assert not stmt.movable
    assert not stmt.pure


def test_it_is_not_a_second_op():
    """`Op.CALL`, so the passes have one set of rules to know rather than two
    that must agree -- and not the matrix op either, which is an engine's
    instruction and states it: assembly is only text with operands."""
    b = builder()
    c = b.declare(hint='c')
    b.asm_stmt('"mma "\n"{%0};"', [('+f', c)])
    ops = {s.op for s, _ in walk(b.finish())}
    assert Op.CALL in ops and Op.MATRIX_MAC not in ops


def test_assembly_is_no_matrix_work():
    """The issue category and the work of a matrix instruction are read off
    the matrix op; assembly is text, and counts as other code."""
    from tensorforge.backend.pir.emit import Emitter as _Emitter
    b = builder()
    c = b.declare(hint='c')
    stmt = b.asm_stmt('"mma "\n"{%0};"', [('+f', c)])
    emitter = _Emitter(lambda line: None)
    assert emitter._mix_category(stmt)[0] == 'other'
    assert emitter._issues(stmt) == 1


# --------------------------------------------------------------------------- #
# The type the vendor signature forces
# --------------------------------------------------------------------------- #

def test_u32_exists_because_a_reference_parameter_demands_it():
    """`splitFloatTF32(uint32_t &, uint32_t &, float)`.

    An `I32` there does not bind to the reference and the kernel does not
    compile.  Nothing in the generator computes with this type.
    """
    assert Datatype.U32.ctype() == 'uint32_t'
    assert Datatype.U32.size() == Datatype.I32.size()
    assert Datatype.str2enum('uint32_t') is Datatype.U32
    assert Datatype.U32.literal(7) == '7u'


def test_a_u32_value_declares_as_uint32():
    b = builder()
    b.declare(ScalarType(Datatype.U32), hint='u')
    assert 'uint32_t' in emitted(b.finish())


# --------------------------------------------------------------------------- #
# Writing to a value that is not an SSA producer
# --------------------------------------------------------------------------- #

def test_assign_writes_a_declared_value():
    """The write a declared value needs, and no other verb states.

    A declared value exists precisely because something writes it through a
    reference or across a guard, so the write cannot be its definition and has
    to be a statement of its own.  As raw text, each such write in the NVIDIA
    epilogue would name two values the IR already knows.
    """
    b = builder()
    target = b.declare(hint='c')
    value = b.rawexpr('1.0f', hint='d')
    stmt = b.assign(target, value)
    assert f'{target} = {value};' in emitted(b.finish())
    assert target in stmt.args and value in stmt.args


def test_assign_declares_a_register_access_on_its_target():
    """Which is the point: two assignments to different values provably do not
    conflict, and `Effect.UNKNOWN` on a raw statement can never say that."""
    b = builder()
    x, y = b.declare(hint='x'), b.declare(hint='y')
    v = b.rawexpr('1.0f', hint='d')
    sx, sy = b.assign(x, v), b.assign(y, v)
    assert {a.base for a in sx.accesses} == {x}
    assert {a.base for a in sy.accesses} == {y}
    assert sx.effect == Effect.WRITE


def test_assign_refuses_a_target_without_an_address():
    b = builder()
    with pytest.raises(IRError, match="not a value|address"):
        b.assign('v58[0][0]', b.rawexpr('1.0f', hint='d'))


def test_assign_is_pinned():
    """A value whose name is assigned to has to keep that name; folding it into
    a consumer would land the assignment nowhere."""
    b = builder()
    t = b.declare(hint='c')
    stmt = b.assign(t, b.rawexpr('1.0f', hint='d'))
    assert not stmt.movable and not stmt.pure


# --------------------------------------------------------------------------- #
# A pure operation with more than one result
# --------------------------------------------------------------------------- #

def test_a_two_result_op_is_hash_consed():
    """`splitFloatTF32` is a function: one input, two halves, deterministic.

    Modeled as a call that writes through references, it would be
    side-effecting, and CSE skips those -- so the corpus would split the same
    value twice in 15% of cases, with no store and no reload in between, just
    a second `kk` block asking for the same fragment.  The reference-out
    spelling is the vendor's signature, not a property of the operation, and
    it belongs in the emitter.
    """
    from tensorforge.backend.pir import passes

    b = builder()
    x = b.rawexpr('operand', hint='b')
    t = ScalarType(Datatype.U32)
    first = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                       hints=('u', 'l'))
    second = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                        hints=('u', 'l'))
    b(f'use({first[0]}, {second[0]});', *first, *second, accesses=())
    text = emitted(passes.cse(b.finish()))
    assert text.count('splitFloatTF32') == 1, text


def test_both_results_follow_the_survivor():
    """`cse` zips `s.target` against what it recorded, so both halves have to
    be redirected, not just the first.

    The consumer here is an ordinary op rather than an `asm_stmt`, and the
    difference is the point of the next test: `asm_stmt` pins its write
    operands, and a pinned producer escapes, which takes it out of CSE
    altogether.
    """
    from tensorforge.backend.pir import passes

    b = builder()
    x = b.rawexpr('operand', hint='b')
    t = ScalarType(Datatype.U32)
    u1, l1 = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                        hints=('u', 'l'))
    u2, l2 = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                        hints=('u', 'l'))
    b.op('add', t, u2, l2, hint='sum')
    body = passes.cse(b.finish())
    add = [s for s, _ in walk(body) if str(s.op) == 'add'][0]
    assert list(add.args) == [u1, l1], (
        f'only some results followed the survivor: {add.args}')
    assert sum(1 for s, _ in walk(body)
               if s.attr('callee') == 'tensorforge::splitFloatTF32') == 1


def test_a_pinned_result_keeps_its_own_split():
    """Which is why the saving is smaller than the duplicate count suggests.

    `asm_stmt` pins its write operands -- the accumulator has to keep the name
    the template spells -- and a pinned producer is marked as escaping, which
    CSE skips.  So a split feeding an `mma.sync` is never merged, and the 13%
    the corpus does save comes from the splits that feed something else.
    """
    from tensorforge.backend.pir import passes

    b = builder()
    x = b.rawexpr('operand', hint='b')
    t = ScalarType(Datatype.U32)
    b.split_op('tensorforge::splitFloatTF32', (t, t), x, hints=('u', 'l'))
    u2, l2 = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                        hints=('u', 'l'))
    b.asm_stmt('"use "\n"{%0}, {%1};"', [('+r', u2), ('r', l2)])
    body = passes.cse(b.finish())
    assert sum(1 for s, _ in walk(body)
               if s.attr('callee') == 'tensorforge::splitFloatTF32') == 2


def test_a_different_operand_is_not_merged():
    from tensorforge.backend.pir import passes

    b = builder()
    t = ScalarType(Datatype.U32)
    for name in ('a', 'b'):
        x = b.rawexpr(name, hint=name)
        r = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                       hints=('u', 'l'))
        b(f'use({r[0]});', *r, accesses=())
    assert emitted(passes.cse(b.finish())).count('splitFloatTF32') == 2


def test_the_emitter_declares_every_result():
    """A reference parameter needs something with an address, so each half is
    a declaration of its own before the call."""
    b = builder()
    x = b.rawexpr('operand', hint='b')
    t = ScalarType(Datatype.U32)
    u, l = b.split_op('tensorforge::splitFloatTF32', (t, t), x,
                      hints=('u', 'l'))
    text = emitted(b.finish())
    assert f'uint32_t {u}{{}};' in text and f'uint32_t {l}{{}};' in text
    assert f'splitFloatTF32({u}, {l}, ' in text

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where the dereference is an operation, and where it is deliberately not.

`Symbol.load` and `Symbol.store` emit `Op.LOAD` and `Op.STORE`, with the
address as an operand. Handed to the IR as text -- `f'{name}[{addr}]'` -- the
address would have to be pinned so folding could not rewrite a value the
string still refers to by name, and a pass could see neither the def-use edge
to the address nor that two accesses touch the same place.

What stays text does so for a reason of its own, and each case is one careless
generalization away from being wrong:

  * a **scalar** is not a subscripted access at all --- `access` returns the
    bare name, so `Op.LOAD` would invent a `[0]` that never existed
  * an **atomic** store --- `atomic_store` returns an expression rather than
    a statement, and takes operands the op has no place for
  * a **broadcast** is a load wrapped in a vendor intrinsic; the load is an
    `Op.LOAD`, and only the intrinsic around it is text

`access_equiv.py` checks that a change moves names and not memory. This file
pins the shape of that memory traffic --- and the exceptions, which no
corpus-wide equivalence check can speak to, because keeping an access text
changes no address.

Not pinned here, because it cannot be stated from the emitted text: address
sharing stops at instruction boundaries. `through_pir` builds one IR body per
instruction, so the emitter never sees two instructions at once and cannot
fold an address computed in both. `chain_five_multiplies` recomputes 57 of
them. Checking that would need the claim "these two accesses are in the same
region", which the generated source does not say.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator

CASES = Path(__file__).parent / "cases"


def _generate(name, backend="cuda", arch="sm_86", **options):
    path = next(iter(sorted(CASES.rglob(f"{name}.py"))), CASES / f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"tf_access__{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Context(arch=arch, backend=backend, fp_type=getattr(mod, "DTYPE", None),
                  options=Options(**options))
    gen = Generator(mod.descr_list(), ctx)
    gen.generate()
    return gen.get_kernel() or ""


ADDR = re.compile(r'^\s*int32_t (v\d+_a) = (.+?);\s*$', re.M)


def _uses(src, name):
    """Lines mentioning `name` other than its definition."""
    return [l for l in src.splitlines()
            if re.search(rf'\b{name}\b', l)
            and not re.match(rf'\s*int32_t {name} = ', l)]


# ---------------------------------------------------------------------- #
# the structured shape
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_a_register_store_takes_its_address_as_an_operand(backend, arch):
    """`r1[v560_n1] = v563_data;` --- the loop variable directly.

    With the address pinned, the same store would read `r1[v564_a]` with
    `v564_a = 0 + v560_n1` above it: arithmetic nothing may fold, for a name,
    because a string cannot hold a value.
    """
    src = _generate("accumulate_chain", backend, arch)
    stores = re.findall(r'^\s*(r\d+)\[([^\]]+)\] = (v\d+_\w+);\s*$', src, re.M)
    assert stores, "expected register stores in this case"
    # No store may address through a name that is a bare copy of another, a
    # zero added to it or not.
    copies = {m.group(1) for m in re.finditer(
        r'^\s*int32_t (v\d+_a) = (?:0 \+ )?v\d+_\w+;\s*$', src, re.M)}
    through_copy = [s for s in stores if s[1] in copies]
    assert not through_copy, f'stores addressing through a copy: {through_copy}'


def test_a_value_without_axes_is_stored_structurally_too():
    """A cross-lane reduction writes one value per lane and no index at all.

    `Symbol.store` resolves the lead index to decide whether the address may
    be an operand, and a value without axes has none to resolve -- so it fell
    through to the text path and named its buffer in a raw statement, beside
    a structured read of the same buffer two lines down.  Having nothing to
    resolve is not the same as having something unresolvable: the value sits
    in slot zero of every lane.

    What that cost was the register model, which has to take an array named
    in raw text as live for the whole body, and the buffer's name, which the
    allocation then has to be forced to match.
    """
    from tensorforge.backend import pir as pirmod
    from tensorforge.backend.pir.core import Op, walk_stmts

    seen = []
    original = pirmod.emit

    def watch(body, writer, context=None, metrics=None):
        for s in walk_stmts(body):
            if s.op == Op.STORE and 'r1' in str(s.args[0]):
                seen.append('store')
        return original(body, writer, context, metrics)

    pirmod.emit = watch
    try:
        # Without the forwarding: the value's one reader takes it where the
        # reduction computed it, and the store into `r1` goes (`pir.forward`).
        # What is asked here is how the store is written.
        _generate("red_scalar_then_ew", "cuda", "sm_120", forward_memory=False)
    finally:
        pirmod.emit = original

    assert 'store' in seen, 'the reduction still writes its result as text'


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx942")])
def test_a_value_without_axes_in_shared_memory_is_stored_structurally(backend,
                                                                     arch):
    """The same value handed on through memory (`memory_semantics`): its
    buffer is shared, and every lane writes it into element zero.

    Written as text, the store would name its buffer, and that would be all
    a pass learns of it: not what it writes, nor where.  No read of the
    buffer would find the store that reaches it (`pir.flow`), so none could
    take the value from the register it is in, and a second store of the
    same value into the same element would stay beside the first.
    """
    from tensorforge.backend import pir as pirmod
    from tensorforge.backend.pir.core import Effect, MemSpace, Op, walk_stmts
    from tensorforge.backend.symbol import SymbolType

    stores, texts = [], []
    original = pirmod.emit

    def watch(body, writer, context=None, metrics=None):
        for s in walk_stmts(body):
            if (s.op == Op.STORE
                    and getattr(s.args[0], 'stype', None) == SymbolType.SharedMem
                    and not s.args[0].lead_dims):
                stores.append(s)
            elif s.op == Op.RAWSTMT and any(
                    a.kind & Effect.WRITE and a.space == MemSpace.SHARED
                    for a in s.accesses or ()):
                texts.append(s.text)
        return original(body, writer, context, metrics)

    pirmod.emit = watch
    try:
        # Without the forwarding, as above: asked is how the store is written.
        _generate("red_scalar_then_ew", backend, arch, forward_memory=False)
    finally:
        pirmod.emit = original

    assert stores, 'the value without axes is not stored to shared memory'
    assert not texts, f'shared memory written as text: {texts}'


@pytest.mark.parametrize("case_name", ["chain_three", "accumulate_then_read"])
def test_one_address_serves_every_access_at_that_index(case_name):
    """`ir1[v1348_a]` read and `r1[v1348_a]` written, computed once.

    With the address pinned that would be impossible: the pin exists so
    folding cannot rewrite a value the surrounding string still refers to by
    name, and the price is that two accesses at the same index are two
    unrelated computations with no edge between them. Sharing is the thing the
    structured form buys, so its absence should fail rather than merely cost.
    """
    # Without the forwarding, which reads the image the copy read and drops
    # the copy (`pir.forward`): what is asked here is how two accesses at one
    # index are addressed.
    src = _generate(case_name, forward_memory=False)
    shared = [n for n, _ in ADDR.findall(src) if len(_uses(src, n)) > 1]
    assert shared, 'no address is shared between two accesses'


# ---------------------------------------------------------------------- #
# the deliberate exceptions
# ---------------------------------------------------------------------- #

@pytest.mark.parametrize("name", [None, "a"], ids=["value", "named"])
def test_a_scalar_load_gains_no_subscript(name):
    """`float v_data = alpha;`, never `alpha[0]` -- nor where the load is
    asked for under a name of its caller's.

    A scalar's `access` returns the bare name, so `Op.LOAD` would build a
    subscript out of an empty index list. `[0]` on a scalar is not a slower
    way to be right --- it does not compile.

    Built directly rather than generated, so that it does not depend on a
    corpus case reaching this path: a corpus-driven version of this test
    would pass without executing anything wherever none does.
    """
    from tensorforge.backend.pir import emit as pir_emit
    from tensorforge.backend.pir.build import IRBuilder
    from tensorforge.backend.symbol import DataView, Symbol, SymbolType
    from tensorforge.backend.writer import Writer
    from tensorforge.common.basic_types import Addressing, Datatype
    from tensorforge.common.matrix.tensor import Tensor
    from tensorforge.common.target import Target

    obj = Tensor([1], Addressing.SCALAR, alias="alpha", datatype=Datatype.F32)
    sym = Symbol("alpha", SymbolType.Scalar, obj)
    sym.datatype = Datatype.F32
    sym.data_view = DataView([1], None)
    sym.num_threads = 32

    ctx = Context(arch="sm_86", backend="cuda", fp_type=Datatype.F32)
    builder = IRBuilder(fptype=Datatype.F32, context=ctx)
    assert sym.load(builder, ctx, name, [0], False) is not None

    writer = Writer()
    pir_emit(builder.finish(), writer, Target("sm_86", "cuda"))
    src = writer.get_src()
    assert "alpha" in src, src
    assert "alpha[" not in src, f"a scalar was given a subscript:\n{src}"


@pytest.mark.parametrize("backend,arch", [("hip", "gfx90a")])
def test_a_broadcast_reads_a_value_and_not_a_named_buffer(backend, arch):
    """The load is structured; only the intrinsic around it is text.

    Spelled whole -- `broadcast<16, 1, 0>(r1[0])` -- the buffer would be named
    inside a string, which keeps a register tile's name alive for every
    contraction that reads one lane of it.  Split, the read is an ordinary
    `Op.LOAD` and the intrinsic takes its value as an operand.

    The reason is not tidiness.  Four broadcasts of four *different* lanes of
    one tile are four reads of the same place, and with the read inside the
    string no pass could see that; split, CSE shares the load.
    """
    src = _generate("chain_three", backend, arch)
    calls = re.findall(r'(?:__shfl\w*|tensorforge::(?:readlane|broadcast<[^>]*>))'
                       r'\(([^;]+)\)', src)
    assert calls, "the corpus stopped exercising the broadcast path"
    for call in calls:
        assert '[' not in call, (
            f"a broadcast still subscripts a named buffer: {call}")


# ---------------------------------------------------------------------- #
# nodes not built at all
# ---------------------------------------------------------------------- #

def test_the_innermost_loop_body_opens_no_scope():
    """`write_loops` does not wrap the innermost body in `writer.Scope()`.

    `flatten_scopes` would remove every such scope, because a textless
    `Op.RAWBLOCK` lowers to nothing: the writer speculates the brace and drops
    it when the region turns out to declare nothing. So a scope per body costs
    a constructed node and buys no text.

    It would not be free before the pass ran, either --- a region boundary
    constrains inlining and code motion, and every pass ordered ahead of
    `flatten_scopes` sees it.
    """
    from tensorforge.backend.pir import build as pirbuild
    from tensorforge.backend.pir.core import Op

    seen = []
    original = pirbuild.IRBuilder.emit

    def counting(self, stmt):
        if stmt.op == Op.RAWBLOCK and not stmt.text:
            seen.append(stmt)
        return original(self, stmt)

    pirbuild.IRBuilder.emit = counting
    try:
        _generate("chain_three")
    finally:
        pirbuild.IRBuilder.emit = original

    # `allocate.py` and friends open a few; the loop nests must not.
    assert len(seen) < 200, (
        f'{len(seen)} textless scopes constructed -- write_loops is opening '
        f'them again')

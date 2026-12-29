# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""No output element is computed twice.

`matmul32` splits the N columns between two instruction paths: whole blocks of
four through MFMA, and whatever is left through DPP.  The handoff point is
stated once, by the plan, and each path covers its own span.  Recomputed as
`(N // 4) * 4` instead, it would agree with what the MFMA path covered only
when the tail is 0 or 1 columns wide; at `N % 4 >= 2` the MFMA path pads the
last block and does the tail as well, and both paths would compute the same
elements.

The result would stay correct -- the stores overwrite rather than accumulate,
so whichever lands last wins -- which is why no numerical check can see it.
What it would cost is a full padded MFMA block of dead work per tail, at every
one of the operator widths where `N % 4` lands on 2 or 3.  N=18 is one; it is
not exotic.

The property is asserted over a range of N rather than on the corpus cases
that reach it, because "no case in the corpus has N % 4 == 2" would be a fact
about the corpus, not about the generator.
"""

from __future__ import annotations

import inspect
from collections import Counter

import pytest

from tensorforge.backend.instructions.compute.primitives import amd
from tensorforge.common.basic_types import Datatype
from tensorforge.backend.instructions.compute.matmul import MatmulOperands
from tensorforge.backend.instructions.compute.strategy import (
    ComputeShape, Span, Strategy, choose_strategy, covers,
    legal_strategies)


class _Recorder:
    """Stands in for the C store callback and records what it is asked to write.

    Which arrangement wrote a given element is read off the stack rather than
    passed in, so one recorder can be handed to a whole plan and still tell
    the spans apart -- which is what makes an overlap between two of them
    visible as an overlap rather than as a doubled count.
    """

    def __init__(self):
        self.stores = []

    def __call__(self, writer, var, i, j):
        frames = {f.function for f in inspect.stack()[:6]}
        self.stores.append(("mfma" if "write_matmul" in frames else "dpp", i, j))
        return True

    @property
    def duplicates(self):
        counts = Counter((i, j) for _, i, j in self.stores)
        return {k: v for k, v in counts.items() if v > 1}

    @property
    def covered(self):
        return {(i, j) for _, i, j in self.stores}


class _FakeCtx:
    """Just enough context for the architecture predicates."""

    class _Descr:
        def __init__(self, model):
            self.model = model

    class _Target:
        def __init__(self, model):
            self.hw = _FakeCtx._Descr(model)

    def __init__(self, model="gfx90a"):
        self.target = _FakeCtx._Target(model)


def _operand(writer, var, *idx):
    """A loader that always succeeds, returning something truthy and non-None."""
    return writer.declare(hint="op") if var is None else True


def ops_shape(ops):
    return ComputeShape(threads=ops.threads, accumulator=ops.accumulator,
                        sparse=bool(ops.sparse), explicit_simd=False)


def _run(M, N, K, threads=32, arch="gfx90a"):
    from tensorforge.backend.pir.build import IRBuilder

    writer = IRBuilder(Datatype.F32)
    rec = _Recorder()
    ops = MatmulOperands(A=_operand, B=_operand, C=rec, sparse=None,
                         lead_slots=M, lead_elements=M * threads,
                         n=N, k=K, kx=0,
                         threads=threads, a=Datatype.F32,
                         b=Datatype.F32, accumulator=Datatype.F32)
    ctx = _FakeCtx(arch)
    # The routing the dispatch performs, run here rather than restated: what
    # these tests are about is the tiling `matmul` emits for the plan it is
    # given, and laying that plan out by hand would let the test keep passing
    # for a shape the dispatch has stopped sending here.
    for span in _plan(ops, ctx):
        amd.matmul(writer, ops, ctx, span)
    return rec


def _plan(ops, ctx):
    shape = ops_shape(ops)
    chosen = choose_strategy(legal_strategies(amd.strategies(shape, ctx)),
                             amd.ORDER)
    plan = amd.plan(chosen, shape, ops.n, ctx)
    assert covers(plan, ops.n), plan
    return plan


@pytest.mark.parametrize("N", range(1, 25))
@pytest.mark.parametrize("M", [1, 2, 3])
def test_no_element_is_computed_twice(M, N):
    rec = _run(M, N, K=8)
    assert not rec.duplicates, (
        f"M={M} N={N} (N%4={N % 4}): {len(rec.duplicates)} elements computed "
        f"twice, e.g. {sorted(rec.duplicates)[:3]}")


@pytest.mark.parametrize("N", range(1, 25))
@pytest.mark.parametrize("M", [1, 2, 3])
def test_every_element_is_computed_once(M, N):
    """The other half: fixing an overlap by narrowing too far would leave a
    gap, and a missing column is a worse bug than a duplicated one."""
    rec = _run(M, N, K=8)
    expected = {(i, j) for i in range(M) for j in range(N)}
    assert rec.covered == expected, (
        f"M={M} N={N}: missing {sorted(expected - rec.covered)[:4]}, "
        f"extra {sorted(rec.covered - expected)[:4]}")


@pytest.mark.parametrize("N", [2, 3, 6, 7, 18, 19, 22, 23])
def test_the_tail_goes_to_one_path_only(N):
    """At `N % 4 >= 2` the tail belongs to the padded MFMA block, and the DPP
    path must not see it at all -- that split is the point of
    `tiling.boundary`."""
    rec = _run(M=2, N=N, K=8)
    tail = set(range((N // 4) * 4, N))
    dpp_cols = {j for path, _, j in rec.stores if path == "dpp"}
    mfma_cols = {j for path, _, j in rec.stores if path == "mfma"}
    assert not (dpp_cols & mfma_cols), \
        f"N={N}: columns handled by both paths: {sorted(dpp_cols & mfma_cols)}"
    assert tail <= mfma_cols, f"N={N}: tail {sorted(tail)} not in the MFMA path"


@pytest.mark.parametrize("N", [4, 8, 16, 20])
def test_exact_multiples_leave_nothing_for_the_dpp_path(N):
    rec = _run(M=2, N=N, K=8)
    assert not [s for s in rec.stores if s[0] == "dpp"], \
        f"N={N} divides by 4; the DPP path should have had nothing to do"


# --------------------------------------------------------------------------
# the same two properties, asked of the plan instead of the emitted stores
# --------------------------------------------------------------------------

def _plan_for(N, threads=32, arch="gfx90a"):
    ops = MatmulOperands(A=_operand, B=_operand, C=None, sparse=None,
                         lead_slots=2, lead_elements=2 * threads,
                         n=N, k=8, kx=0,
                         threads=threads, a=Datatype.F32,
                         b=Datatype.F32, accumulator=Datatype.F32)
    return _plan(ops, _FakeCtx(arch))


@pytest.mark.parametrize("N", [2, 3, 6, 7, 18, 19, 22, 23])
def test_the_plan_gives_the_padded_tail_to_the_matrix_span(N):
    """At `N % 4 >= 2` the tail is cheaper as one padded MFMA block, so the
    plan is a single span reaching the end rather than two."""
    plan = _plan_for(N)
    assert [span.strategy for span in plan] == [Strategy.MATRIX]
    assert plan[-1].stop == N


@pytest.mark.parametrize("N", [5, 9, 21])
def test_a_short_tail_becomes_a_second_span(N):
    """One column does not repay padding a block of four, so it goes to the
    chain -- and the boundary is where the block loop actually stopped."""
    plan = _plan_for(N)
    assert [span.strategy for span in plan][-1] is Strategy.DPP
    assert plan[-1].start == (N // 4) * 4


@pytest.mark.parametrize("N", [4, 8, 16, 20])
def test_exact_multiples_are_one_span(N):
    assert _plan_for(N) == (Span(Strategy.MATRIX, 0, N),)


@pytest.mark.parametrize("N", [1])
def test_fewer_columns_than_a_block_leave_no_matrix_span(N):
    """Not an empty span: a plan names the arrangements that run, and one
    covering no columns is a claim that something happens there."""
    assert _plan_for(N) == (Span(Strategy.DPP, 0, N),)


def test_only_the_lane_batched_scheme_leaves_a_tail():
    """The others pad a partial block in the emitter, and write back the
    columns there are: the matrix span is all of `n`, whatever is left over."""
    from types import SimpleNamespace

    from tensorforge.backend.instructions.compute.primitives.amd import tiling
    counts = [15, 16, 17, 33]
    for scheme in tiling.Scheme:
        fit = tiling.Fit(scheme, SimpleNamespace(m=16))
        assert [tiling.boundary(fit, n) for n in counts] == (
            [15, 16, 16, 32] if scheme is tiling.Scheme.LANE_BATCHED
            else counts), scheme

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The accuracy of the split products at physical magnitudes, by engine and
by the model of how it adds a product's terms up (`reference.accumulation`).

SeisSol's elastic volume (`physical_fixture`) under the plans an engine
issues -- 3xTF32 where it has it, 6xBF16 into one accumulator, and into two,
the leading one restarted every block -- on the host
(`accumulation.evaluate`), and where the engine has the high-order tile of
BF16 products, the tile's kernel on the oracle with the engine's model
(`kernel_eval.ACCUMULATION`).

What is checked: 6xBF16 of two accumulators below 0.75 of FFMA's error from
o6 on every engine's model, and below FFMA's at o4 on NVIDIA's; on the
oracle each plan's error within 0.5 to 2 of its host model's over the same
operands -- the oracle mixes I's star products in double and rounds A to F32
once, where the split reads it (`physical_fixture.rounded_once`), and adds
the drains of D big in double, a little better than the device -- and its
6xBF16 of two accumulators below 0.75 of the FFMA bar from o6 as well.  The
engines: NVIDIA's tcgen05 and wgmma (tz2, their oracle entries), Intel's DPAS
through the SPMD builtins (pvc) and AMD's MFMA (rn, the ideal: no model of
its adding up is measured) on the host -- an engine's oracle entry where its
tile exists (`ORACLE`), Intel's to come unchanged.  CPU only.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

import physical_fixture as pf
from tensorforge.backend.instructions.compute.primitives import (
    intel_spmd, nvidia)
from tensorforge.backend.instructions.compute.primitives.amd import stacked
from tensorforge.backend.pir import terms
from tensorforge.generators import element_group as eg
from tensorforge.reference import accumulation as acc

#: Each engine's model of adding up (`accumulation.MODELS`, `tz<g>`).
ENGINES = {'tcgen05': 'tz2', 'wgmma': 'tz2', 'dpas_spmd': 'pvc',
           'mfma': 'rn'}

#: The engines whose high-order tile of BF16 products runs on the oracle, by
#: the target that builds it.
ORACLE = {'tcgen05': 'sm_100a', 'wgmma': 'sm_90a'}


def _plans(engine):
    """The plans `engine` issues, by split (`Options.matrix_split`): each
    with its instruction's K -- TF32's eight, BF16's sixteen."""
    if engine in ('tcgen05', 'wgmma'):
        return {'3xtf32': (nvidia.TF32_PLAN, 8),
                '6xbf16': (eg.BF16X6_PLAN, 16),
                '6xbf16/2': (eg.bf16x6_2_plan(1), 16)}
    if engine == 'dpas_spmd':
        return {'3xtf32': (intel_spmd.PLAN, 8),
                '6xbf16': (terms.bf16x6(major='b'), 16),
                '6xbf16/2': (terms.bf16x6(major='b', accumulators=2,
                                          restart=1), 16)}
    return {'6xbf16': (stacked.BF16X6, 16),
            '6xbf16/2': (terms.bf16x6(accumulators=2, restart=1), 16)}


@pytest.mark.parametrize('engine', sorted(ENGINES))
@pytest.mark.parametrize('order', [4, 6, 8])
def test_6xbf16_of_two_accumulators_is_below_the_ffma_bar(engine, order):
    """6xBF16 into two accumulators, the leading one drained every block,
    on the engine's model: below 0.75 of FFMA's error from o6 -- the class
    `better` (`pir.terms.ACCURACY`) -- and on NVIDIA's below FFMA's at o4,
    one block of K."""
    fixture = pf.volume(order)
    plan, depth = _plans(engine)['6xbf16/2']
    ratio = pf.error(fixture, plan, ENGINES[engine], depth) \
        / fixture.ffma_error
    if order >= 6:
        assert ratio < 0.75, ratio
    elif ENGINES[engine] == 'tz2':
        assert ratio < 1.0, ratio


def test_the_fixture_is_the_design_runs():
    """The fixture the design runs measured on: o6's FFMA bar and NVIDIA's
    plans at four elements, seed 11, to their printed digits."""
    fixture = pf.volume(6)
    assert fixture.ffma_error == pytest.approx(2.4223993e-07, rel=1e-6)
    plans = _plans('tcgen05')
    for split, want in (('3xtf32', 1.1553601e-06), ('6xbf16', 1.0192417e-06),
                        ('6xbf16/2', 1.1936583e-07)):
        plan, depth = plans[split]
        assert pf.error(fixture, plan, 'tz2', depth) == pytest.approx(
            want, rel=1e-6), split


def _oracle_error(engine, order, split):
    """The high-order tile's kernel on `engine` under `split` on the oracle
    over the fixture's elements -- I and the star matrices theirs, Q zero
    ahead of the kernel's sum into it -- its error against the reference.
    The caller sets the oracle's model of the engine."""
    import test_hiorder_tile as hot
    import test_multi_element as me
    import test_multi_element_async as tma
    from tensorforge.common.basic_types import Addressing
    from tensorforge.reference import kernel_eval
    fixture = pf.volume(order)
    gen = tma._kernel(ORACLE[engine], 'volume', order, 's',
                      **{**hot.HIGH, 'matrix_split': split})
    assert gen.built._element_group.section.tile.split == split
    tensors = {}
    for outer in gen.descr_list:
        for d in outer.operations():
            for m in d.matrix_list():
                t = getattr(m, 'tensor', m)
                tensors.setdefault(t.alias, t)

    def box(t):
        return [(int(lo), int(hi)) for lo, hi in zip(t.bbox.lower(),
                                                      t.bbox.upper())]
    preset = {t.name: [float(v) for v in t.storage_values()]
              for t in tensors.values()
              if not t.is_tmp and t.addressing.kind is Addressing.NONE}
    (i0, i1), (j0, j1) = box(tensors['I'])
    (q0, q1), (p0, p1) = box(tensors['Q'])
    for e, (i_, star) in enumerate(fixture.elements):
        # Column-major in its box, as the oracle's arrays are laid.
        preset[f'{tensors["I"].name}@{e}'] = [
            float(i_[j, i]) if i < i_.shape[1] else 0.0
            for j in range(j0, j1) for i in range(i0, i1)]
        for d in range(3):
            s = tensors[f'star({d})']
            (s0, s1), (t0, t1) = box(s)
            preset[f'{s.name}@{e}'] = [float(star[d, q, p])
                                       for p in range(t0, t1)
                                       for q in range(s0, s1)]
        preset[f'{tensors["Q"].name}@{e}'] = [0.0] * ((q1 - q0) * (p1 - p0))
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    races = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mem = kernel_eval.evaluate_wave(
            gen.get_kernel(), lanes, seed=me.SEED, globals_only=True,
            mults=mults, block=True, preset=preset,
            elements=len(fixture.elements), races=races)
    assert not races, races[:3]
    name = tensors['Q'].name
    got = []
    for e in range(len(fixture.elements)):
        out = np.zeros((pf.basis(order), 9))
        for p in range(p0, p1):
            for q in range(q0, min(q1, out.shape[0])):
                out[q, p] = mem.get((f'{name}@{e}',
                                     (q - q0) + (p - p0) * (q1 - q0)), 0.0)
        got.append(out)
    return acc.normwise(np.concatenate([g.T for g in got]),
                        fixture.reference)


@pytest.mark.oracle
@pytest.mark.parametrize('engine', sorted(ORACLE))
@pytest.mark.parametrize('order', [4, 6])
def test_each_split_and_two_accumulators_on_the_oracle(engine, order,
                                                       monkeypatch):
    """The high-order tile in each split on the oracle with the engine's
    model: its error within 0.5 to 2 of the host model's over the operands
    the oracle reads (A rounded once), and 6xBF16 of two accumulators below
    0.75 of the FFMA bar from o6."""
    from tensorforge.reference import kernel_eval
    model = ENGINES[engine]
    monkeypatch.setitem(kernel_eval.ACCUMULATION, engine, model)
    fixture = pf.volume(order)
    once = pf.rounded_once(fixture)
    for split, (plan, depth) in _plans(engine).items():
        host = pf.error(once, plan, model, depth)
        got = _oracle_error(engine, order, split)
        assert 0.5 <= got / host <= 2.0, (split, got, host)
        if split == '6xbf16/2' and order >= 6:
            assert got < 0.75 * fixture.ffma_error, (got,
                                                     fixture.ffma_error)


@pytest.mark.parametrize('order', [6, 8])
def test_6xbf16_of_one_accumulator_a_block_is_r1_s_class(order):
    """6xBF16 of one accumulator a block (`6xbf16/block`) on NVIDIA's model:
    below 0.75 of FFMA's error and within 1.15 of two accumulators drained
    every block, issued term by term over the members as the plan says
    (`TermPlan.across`) -- yet relaxed's class, its error's sign larger than
    theirs (`pir.terms.ACCURACY`); member by member the same products are
    past 0.75, a member's small products truncated at the scale of the
    leading one before them."""
    fixture = pf.volume(order)
    block = pf.error(fixture, eg.BF16X6_BLOCK_PLAN, 'tz2', 16)
    two = pf.error(fixture, eg.bf16x6_2_plan(1), 'tz2', 16)
    assert block / fixture.ffma_error < 0.75
    assert block / two < 1.15
    assert terms.product_accuracy(eg.BF16X6_BLOCK_PLAN, 'nvidia') == 'relaxed'
    members = dataclasses.replace(eg.BF16X6_BLOCK_PLAN, across='member')
    assert pf.error(fixture, members, 'tz2', 16) / fixture.ffma_error > 0.75
    restarted = dataclasses.replace(eg.BF16X6_BLOCK_PLAN, restart=(2,))
    assert terms.product_accuracy(restarted, 'nvidia') == 'relaxed'


@pytest.mark.oracle
@pytest.mark.parametrize('order', [8, 10, 12])
def test_one_accumulator_a_block_on_the_oracle(order, monkeypatch):
    """tcgen05's tile in `6xbf16/block` on the oracle with NVIDIA's model
    (tz2), D drained every block in two halves of N: its error within 0.5
    to 2 of the host model's over the operands the oracle reads (A rounded
    once) and below 0.75 of the FFMA bar -- at o8 on SeisSol's operators,
    at o10 and o12 on the tile fixture's seeded ones of their magnitudes
    (`physical_fixture.operator`)."""
    from tensorforge.reference import kernel_eval
    monkeypatch.setitem(kernel_eval.ACCUMULATION, 'tcgen05', 'tz2')
    fixture = pf.volume(order)
    host = pf.error(pf.rounded_once(fixture), eg.BF16X6_BLOCK_PLAN, 'tz2', 16)
    got = _oracle_error('tcgen05', order, '6xbf16/block')
    assert 0.5 <= got / host <= 2.0, (got, host)
    assert got < 0.75 * fixture.ffma_error, (got, fixture.ffma_error)

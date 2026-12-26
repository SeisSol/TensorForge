# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a kernel's statements occupy, and the least time that takes.

The emitter sorts every statement it lays down by the pipe it occupies and
counts the bytes a lane moves through each memory space (`pir.emit`,
`BuildMetrics.record_mix`, `BuildMetrics.record_bytes`); `analysis.pipeline`
turns that into the least clocks per element of one SM or CU and says which
pipe binds.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import warnings
from pathlib import Path

import pytest

from tensorforge.analysis import pipeline
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator

CASES = Path(__file__).resolve().parent / 'cases'


def _built(name, arch, backend, **options):
    spec = importlib.util.spec_from_file_location(
        'tf_mix__' + name, next(CASES.rglob(f'{name}.py')))
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    gen = Generator(case.descr_list(), Context(
        arch=arch, backend=backend, fp_type=case.DTYPE,
        options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


@pytest.mark.parametrize('arch,backend', [('sm_120', 'cuda'),
                                          ('gfx942', 'hip'),
                                          ('gfx1150', 'hip')])
def test_a_build_reports_its_mix_and_what_it_moves(arch, backend):
    gen = _built('local_flux', arch, backend)
    assert set(gen.metrics.issue_mix) <= set(pipeline.CATEGORIES)
    issued = {c: v[0] for c, v in gen.metrics.issue_mix.items()}
    # the contraction is the bulk of it, however it is spelled
    arithmetic = (issued.get('fp', 0) + issued.get('matrix', 0)
                  + sum(n for c, n in issued.items() if c.startswith('mfma.')))
    assert arithmetic > issued.get('int', 0)
    assert gen.metrics.memory_bytes.get('global.read', 0) > 0
    assert gen.metrics.memory_bytes.get('global.write', 0) > 0


def test_a_dpp_fma_is_arithmetic_and_a_matrix_builtin_is_a_matrix_op():
    """On RDNA the contraction is FMAs with a DPP operand, on CDNA MFMAs:
    counted as a move between lanes and as nothing, they would leave `fp`
    empty.  An MFMA counts under its shape, which decides how long it holds
    the SIMD (`pipeline.MFMA_CLOCKS`)."""
    rdna = {c: v[0] for c, v in _built('local_flux', 'gfx1150', 'hip')
            .metrics.issue_mix.items()}
    cdna = {c: v[0] for c, v in _built('local_flux', 'gfx942', 'hip')
            .metrics.issue_mix.items()}
    assert rdna['fp'] > rdna.get('xlane', 0)
    assert cdna.get('mfma.f32_4x4x1f32', 0) > 0
    assert 'other' not in rdna or rdna['other'] < rdna['fp'] / 100


def test_an_mfma_holds_the_simd_the_valu_issues_to():
    """gfx942 runs an F32 MFMA and the VALU one after the other, so the two
    share a pipe, each MFMA at the clocks it holds the SIMD in units of a
    wave64 VALU instruction (four).  A BF16 one of the multi-block shapes is
    no faster per instruction than the F32 one, and a single-block one twice
    as fast per MAC."""
    hw = Context(arch='gfx942', backend='hip', fp_type=Datatype.F32).target.hw
    alone = pipeline.bound({'fp': [100, 100]}, None, hw, 64)
    beside = pipeline.bound({'fp': [100, 100],
                             'mfma.f32_4x4x1f32': [40, 40]}, None, hw, 64)
    assert beside.binding == 'valu'
    assert beside.per_resource['valu'] == pytest.approx(
        alone.per_resource['valu'] + 40 * 10.0 / 4)
    macs = lambda shape, n: n / pipeline.MFMA_CLOCKS[shape]
    assert macs('f32_4x4x4bf16_1k', 1024) < 2 * macs('f32_4x4x1f32', 256) * 2.5
    assert macs('f32_16x16x16bf16_1k', 4096) > 2 * macs('f32_4x4x4bf16_1k', 1024)


def test_a_move_across_the_rows_of_a_wave_waits_for_the_lds_pipe_on_cdna():
    """DPP reaches within a 16-lane row; across rows CDNA moves values with
    `ds_swizzle` and `ds_bpermute`, LDS instructions.  Elsewhere the same move
    is priced as before, which is why the factor is the one `xlane` has."""
    from tensorforge.backend.pir.emit import _crosslane_category
    assert _crosslane_category('tensorforge::broadcast<16, 1, 3>') == 'xlane'
    assert _crosslane_category('tensorforge::broadcast<32, 16, 0>') == 'xlane.wide'
    assert _crosslane_category('tensorforge::broadcast<64, 32, 1>') == 'xlane.wide'
    assert _crosslane_category('tensorforge::swap<16>') == 'xlane'
    assert _crosslane_category('tensorforge::swap<64>') == 'xlane.wide'
    assert _crosslane_category('tensorforge::gather<16>') == 'xlane.wide'
    assert _crosslane_category('tensorforge::movdpp16<3>') == 'xlane'
    cdna = Context(arch='gfx942', backend='hip', fp_type=Datatype.F32).target.hw
    b = pipeline.bound({'xlane.wide': [64, 64]}, None, cdna, 64)
    assert set(b.per_resource) == {'lds'}
    for arch, backend in (('sm_120', 'cuda'), ('gfx1150', 'hip')):
        hw = Context(arch=arch, backend=backend, fp_type=Datatype.F32).target.hw
        wide = pipeline.bound({'xlane.wide': [64, 64]}, None, hw, 32)
        row = pipeline.bound({'xlane': [64, 64]}, None, hw, 32)
        assert wide.per_resource == row.per_resource


def test_the_16_wide_gather_is_counted_as_moves():
    """The 16-wide tile gathers its columns with `swap<32>` and `swap<64>`,
    which the mix used to count as integer arithmetic."""
    mix = {c: v[0] for c, v in _built('square_notrans', 'gfx942', 'hip',
                                      matrix_columns=16)
           .metrics.issue_mix.items()}
    assert mix.get('mfma.f32_16x16x1f32', 0) > 0
    assert mix.get('xlane.wide', 0) > 0


def test_rolling_a_reduction_keeps_what_is_issued_and_shrinks_the_code():
    """Issued follows the trip counts, copies the code: rolling moves only
    the second -- and adds the loop's counter, test and branch.

    Up to the identities the unrolled form folds and the rolled one cannot:
    the first fold into a zeroed accumulator is an assignment where `fold`
    can see that nothing has written the slot, and inside a loop body --
    walked once, run many times -- it cannot (`passes.fold`).  Seventy-two
    statements here against nine thousand, so the figures are still the same
    figure; an invariant written as equality would say the two differ in
    what they compute, which they do not.
    """
    unrolled = _built('local_flux', 'sm_120', 'cuda', merge_variants=False)
    rolled = _built('local_flux', 'sm_120', 'cuda', merge_variants=False,
                    k_roll=8)
    fp = lambda g, i: g.metrics.issue_mix['fp'][i]
    assert fp(unrolled, 0) <= fp(rolled, 0) <= fp(unrolled, 0) * 1.02
    assert fp(rolled, 1) < fp(unrolled, 1)
    assert (rolled.metrics.issue_mix['branch'][0]
            > unrolled.metrics.issue_mix['branch'][0])


def test_executed_flops_counts_the_lanes_the_kernel_runs_on():
    """The third figure beside what the operation needs and what a dense
    implementation of it performs: what the built kernel performs.

    It is above the other two and has to be -- the destination is padded to
    the lanes, and the arithmetic on the padding is arithmetic the machine
    does.  Measured against `ncu` on sm_120 it is an upper bound, exact for
    `gpu_localFluxAll` and up to 53 % over where a guarded tail reaches
    fewer lanes than its bounds claim.
    """
    from tensorforge.analysis.cost import list_cost

    gen = _built('local_flux', 'sm_120', 'cuda')
    built = pipeline.executed_flops(gen)
    assert built is not None and built > 0
    assert gen.metrics.emitted_flops_exact

    cost = list_cost(gen._given, batch=1)
    assert built >= cost.flops >= cost.nonzero_flops

    # Per lane and scaled by them, so a build at half the lanes performs the
    # same arithmetic for the element: the figure is of the element, not of
    # the wave.
    assert pipeline.executed_flops(gen) == (
        round(gen.metrics.emitted_flops * gen.built._num_threads))


def _exported(kernel, export, arch, backend):
    """A kernel of a SeisSol export (`tools/bench/data`), built."""
    from tensorforge.frontend.yateto import DescriptionReader
    bench = Path(__file__).resolve().parents[1] / 'tools' / 'bench'
    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))
    from capture import read_capture
    blob = read_capture(bench / 'data' / f'{export}.json')
    descrs = DescriptionReader(arch=None).read(
        blob['descriptions'][kernel])[0]
    dtype = {'s': Datatype.F32, 'd': Datatype.F64}[
        blob['config']['precision']]
    gen = Generator(descrs, Context(arch=arch, backend=backend,
                                    fp_type=dtype, options=Options()))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def test_a_multiply_add_through_dpp_is_arithmetic_too(monkeypatch):
    """CDNA builds its double-precision contractions from `fmacdpp`, a call
    and not an `fma`, and the count saw none of them: `gpu_localFluxAll` at
    elastic order 4 issued 540 flops per element on gfx90a against 90 396
    once counted -- below even what the operation needs -- while claiming
    to be exact.  The calls written as blocks (`amd.dpp_block`) did it again:
    a block counted their code but not their flops, 540 once more, and
    SeisSol's F64 rates on CDNA in paper-1106 a two-hundredth of what they
    were.  So: the count is the operation's at least, and the same with the
    calls as blocks and one by one.  (Against the same kernel on a warp of
    32, as this once read, no longer: the guards there now count a tail at
    the lanes it reaches, 66 384.)"""
    from tensorforge.analysis.cost import list_cost
    from tensorforge.backend.instructions.compute.primitives.amd import (
        dpp_block)

    amd = _exported('gpu_localFluxAll', 'elastic-4-d-s1', 'gfx90a', 'hip')
    text = amd.get_kernel()
    assert 'fmacdpp' in text or 'v_fmac_f64_dpp' in text
    issued = pipeline.executed_flops(amd)
    assert issued is not None and amd.metrics.emitted_flops_exact
    assert issued >= list_cost(amd._given, batch=1).flops
    monkeypatch.setattr(dpp_block, 'ENABLED', False)
    calls = _exported('gpu_localFluxAll', 'elastic-4-d-s1', 'gfx90a', 'hip')
    assert 'fmacdpp' in calls.get_kernel()
    assert pipeline.executed_flops(calls) == issued


def test_a_matrix_builtin_leaves_the_count_open_rather_than_short():
    """An MFMA is one call over a tile the emitter is not told.  Reached as
    a builtin it was not counted at all and the figure stayed `exact`: the
    single-precision local flux reported 34 792 flops per element on
    gfx942, against 259 560 the operation needs.  None says what is known."""
    gen = _built('local_flux', 'gfx942', 'hip')
    assert '__builtin_amdgcn_mfma' in gen.get_kernel()
    assert not gen.metrics.emitted_flops_exact
    assert pipeline.executed_flops(gen) is None


def test_a_guarded_tail_is_not_charged_to_every_lane():
    """A statement under a lane guard issues once and does its arithmetic on
    the lanes the bounds admit.  Charging the whole wave for it would report
    arithmetic no thread performs -- and it is what separated the count from
    `ncu` by a factor of two on `derivativeTaylorExpansion`."""
    gen = _built('local_flux', 'sm_120', 'cuda')
    # Fractional only because a guard's share is: an integer count would mean
    # the lane scale had been dropped somewhere.
    assert gen.metrics.emitted_flops <= gen.metrics.emitted_work * 2
    assert gen.metrics.emitted_flops > 0


def test_the_bound_names_its_pipe_and_is_the_largest_of_them():
    gen = _built('local_flux', 'sm_120', 'cuda')
    b = pipeline.of(gen)
    assert b.binding in pipeline.resources(
        gen.built._context.target.hw)
    assert b.cycles == max(b.per_resource.values())
    assert b.share(b.binding) == 1.0


def test_the_bound_is_per_element_and_falls_with_the_lanes_it_shares():
    """At fewer lanes a warp serves more elements with one instruction."""
    wide = _built('local_flux', 'sm_120', 'cuda', lanes_per_mult=32,
                  merge_variants=False)
    narrow = _built('local_flux', 'sm_120', 'cuda', lanes_per_mult=16,
                    merge_variants=False)
    hw = wide._context.target.hw
    per = lambda g: pipeline.instructions_per_element(
        g.metrics.issue_mix, hw, g._num_threads)['fp']
    # the same FMAs in total, each warp instruction covering twice the rows
    assert per(narrow) == pytest.approx(per(wide), rel=0.2)


def test_consumer_fp64_is_a_sixteenth_and_data_center_fp64_is_half():
    from tensorforge.common.basic_types import Datatype

    def hw(arch):
        return Context(arch=arch, backend='cuda',
                       fp_type=Datatype.F64).target.hw
    consumer = pipeline.resources(hw('sm_120'))
    center = pipeline.resources(hw('sm_90'))
    assert consumer['fp64'].rate == pytest.approx(consumer['fp32'].rate / 64)
    assert center['fp64'].rate == pytest.approx(center['fp32'].rate / 4)


def test_persistent_rounds_quantize_the_last_one():
    # 100 slots: 250 elements take three rounds, the last half full
    assert pipeline.persistent_efficiency(250, 10, 2, 5) == pytest.approx(
        250 / 300)
    assert pipeline.persistent_efficiency(300, 10, 2, 5) == 1.0
    assert pipeline.persistent_efficiency(0, 10, 2, 5) == 1.0


def test_dram_is_what_an_element_streams_and_binds_when_scarce():
    """The compulsory bytes, not the counted loads: the operators are read
    once for the batch, so they are not in it, and a bandwidth low enough
    makes DRAM the binding pipe."""
    gen = _built('local_flux', 'sm_120', 'cuda')
    stream = pipeline.stream_bytes(gen.built._given)
    from tensorforge.analysis.cost import list_cost
    assert 0 < stream <= list_cost(gen.built._given, batch=1).bytes
    scarce = pipeline.of(gen, dram_bytes_per_clock=1e-3)
    assert scarce.binding == 'dram'
    assert 'dram' not in pipeline.of(gen).per_resource


def test_intel_is_calibrated_and_its_cross_lane_row_is_zero():
    """81 kernels of the case set, compiled ahead of time and counted.

    Without a row for Intel, every statement would count one -- a message over
    the send unit like a `mad`.  The entry worth naming is `xlane`: 16938
    cross-lane statements emitted and not one instruction compiled, because
    the broadcast is a region on the reading instruction there.
    """
    for table in (pipeline.INSTRUCTIONS_PER_STATEMENT,
                  pipeline.INSTRUCTIONS_PER_STATEMENT_P10):
        intel = table['intel']
        assert intel, 'Intel is fitted now'
        assert intel['xlane'] == 0.0
        assert 0.3 < intel['fp'] < 1.0, 'an FP statement folds into a mad'
    gen = _built('local_flux', 'pvc', 'oneapi')
    assert pipeline.of(gen).cycles > 0


def test_spilling_is_traffic_and_not_a_tier_of_its_own():
    """A spill costs a store, a load back and the bytes of both.

    Written into the same tables as every other access, so that it is weighed
    against the issue count instead of ranked before it: more spilling is a
    higher bound, and the pipes it loads are the ones a local access uses.
    """
    gen = _built('local_flux', 'sm_120', 'cuda')
    plain = pipeline.of(gen)
    little = pipeline.of(gen, spill_bytes=32)
    lots = pipeline.of(gen, spill_bytes=1024)
    assert plain.cycles < little.cycles < lots.cycles
    # the LSU carries the local accesses, and the L1 path their bytes
    assert lots.per_resource['lsu'] > plain.per_resource['lsu']
    assert lots.per_resource['l1_bytes'] > plain.per_resource['l1_bytes']
    # and nothing is charged where nothing spilled
    assert pipeline.of(gen, spill_bytes=0).cycles == plain.cycles

    mix, moved = pipeline.spilled({'fp': [10, 10]}, {'global.read': 8}, 64)
    assert mix['local.store'] == mix['local.load'] == [8, 8]
    assert moved['local.write'] == moved['local.read'] == 32
    assert moved['global.read'] == 8


def test_a_measured_search_skips_what_cannot_win():
    """Once a candidate is measured, one whose least time is already longer
    is not run: a proof, not a guess."""
    from types import SimpleNamespace

    from tensorforge.generators.tuning import MeasuredScore

    gen = _built('local_flux', 'sm_120', 'cuda')
    ran = []

    def run(result):
        ran.append(result.candidate)
        return 1e-9 if result.candidate == 'fast' else 1.0

    score = MeasuredScore(run, sms=48, clock_ghz=2.5, batch=262144)
    fast = SimpleNamespace(ok=True, candidate='fast', generator=gen)
    slow = SimpleNamespace(ok=True, candidate='slow', generator=gen)
    assert score(fast) == 1e-9
    # the same kernel's least time is far above a nanosecond
    assert score(slow) == float('inf')
    assert ran == ['fast'] and score.pruned == ['slow']


def test_without_the_device_every_candidate_is_measured():
    from types import SimpleNamespace

    from tensorforge.generators.tuning import MeasuredScore

    gen = _built('local_flux', 'sm_120', 'cuda')
    score = MeasuredScore(lambda result: 1e-9)
    for name in ('a', 'b'):
        assert score(SimpleNamespace(ok=True, candidate=name,
                                     generator=gen)) == 1e-9
    assert score.pruned == []


def test_the_least_time_scales_with_the_batch_and_the_sms():
    b = pipeline.Bound(1000.0, 'fp32', {'fp32': 1000.0})
    one = pipeline.least_seconds(b, 1000, 10, 2.0)
    assert pipeline.least_seconds(b, 2000, 10, 2.0) == pytest.approx(2 * one)
    assert pipeline.least_seconds(b, 1000, 20, 2.0) == pytest.approx(one / 2)
    assert pipeline.least_seconds(b, 1000, 10, 2.0, 0.5) == pytest.approx(
        2 * one)

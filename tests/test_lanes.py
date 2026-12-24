# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The lane count, as a choice rather than a constant.

By default the lane count is capped at 32 (`lanes.DEFAULT_LANE_CEILING`).
Read as a hardware fact the cap is wrong: NVIDIA and Intel report 32 and 16,
so it does nothing there, and it bites on AMD alone, where the wave is 64.
Read as a measurement it is right, and that is what it is: the full wave halves
the per-lane register footprint and has been slower on some kernels.

`lanes` says which of the two it is, and `ceiling` asks for the other answer.
These tests hold both halves: the default stays under the ceiling, and the
override actually reaches the generated code.

The second half is the one that matters going forward.  A search over
configurations -- lane count, lead width, k-width, pipeline depth -- cannot
start from a constant.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators import lanes
from tensorforge.common.exceptions import GenerationError
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators import elementwise as ew


def _t(shape, alias, dt=Datatype.F32):
    return SubTensor(Tensor(list(shape), Addressing.STRIDED,
                            BoundingBox([0] * len(shape), list(shape)),
                            alias=alias, datatype=dt))


def _gemm(m, n, k, dt=Datatype.F32):
    return [GemmDescr(False, False, a=_t([m, k], 'A', dt),
                      b=_t([k, n], 'B', dt), c=_t([m, n], 'C', dt))]


def _ctx(arch, backend, dt=Datatype.F32):
    return Context(arch=arch, backend=backend, fp_type=dt)


def _crafted(trial, peak, blocks):
    """A `generate` for `lanes.search` that builds, and reports `peak(config)`
    and `blocks(config)` in place of what the build measured."""
    def generate(descrs, context, config):
        gen = trial(descrs, context, config)
        return SimpleNamespace(
            metrics=SimpleNamespace(peak_pressure=peak(config),
                                    emitted_work=gen.metrics.emitted_work),
            resident_blocks=blocks(config))
    return generate


def _register_slots(src: str) -> int:
    return sum(int(n) for _, n in
               re.findall(r'\b(?:double|float)\s+(r\d+)\[(\d+)\]', src))


# ----------------------------------------------------------------------
# the default and its ceiling
# ----------------------------------------------------------------------

@pytest.mark.parametrize("backend,arch,wave", [
    ("cuda", "sm_86", 32),
    ("hip", "gfx90a", 64),
    ("acpp", "pvc", 16),
])
def test_the_ceiling_is_a_number_and_the_wave_is_another(backend, arch, wave):
    """The two are unrelated, and the default only ever consults one of them.

    `ceiling=None` asks for the wave, and which direction that moves depends on
    the target: wider on AMD, where the default halves a 64-lane wave, and
    *narrower* on Intel, whose vector unit is 16.

    The narrowing is the more interesting half.  The default leaves an Intel
    section at 32 lanes -- wider than a wave -- which is why a barrier inside
    its batch loop comes out at group scope, and why `verify` refuses kernels
    for a group barrier under a simd-uniform trip count.  Clamping to the wave
    makes them generate.  That is a lead, not a settled change, so
    `deduce` keeps the ceiling there as well and this test records the
    discrepancy rather than closing it.
    """
    ctx = _ctx(arch, backend, Datatype.F64)
    assert ctx.target.hw.vec_unit_length == wave

    default = lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx)
    at_wave = lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx, ceiling=None)

    assert default.num_threads == min(lanes.DEFAULT_LANE_CEILING,
                                      default.num_threads)
    assert at_wave.num_threads <= wave
    if wave > lanes.DEFAULT_LANE_CEILING:
        assert at_wave.num_threads > default.num_threads
    elif wave < lanes.DEFAULT_LANE_CEILING:
        assert at_wave.num_threads < default.num_threads


def test_an_elementwise_descriptor_alone_takes_the_vector_unit_under_the_ceiling():
    """Nothing else asks, so it does -- and like every other request, the
    ceiling caps it: waiving that would give a contraction beside it more
    lanes than a wave."""
    ctx = _ctx("gfx90a", "hip")
    a, c = _t([64, 64], 'A'), _t([64, 64], 'C')
    assert lanes.deduce([ew.abs(c, a)], ctx).num_threads == min(
        ctx.target.hw.vec_unit_length,
        lanes.DEFAULT_LANE_CEILING)


@pytest.mark.parametrize("arch,backend", [("gfx90a", "hip"),
                                          ("gfx1150", "hip"),
                                          ("pvc", "oneapi")])
def test_an_elementwise_descriptor_does_not_raise_a_contraction_s_lanes(
        arch, backend):
    """It runs at whatever count it is given, so beside a contraction it takes
    the contraction's rather than its own."""
    ctx = _ctx(arch, backend)
    a, b, c = _t([16, 16], 'A'), _t([16, 16], 'B'), _t([16, 16], 'C')
    x, y = _t([64, 64], 'X'), _t([64, 64], 'Y')
    gemm = GemmDescr(False, False, a=a, b=b, c=c)
    alone = lanes.deduce([gemm], ctx).num_threads
    assert lanes.deduce([gemm, ew.abs(y, x)], ctx).num_threads == alone


def test_the_width_is_a_minimum_where_the_lane_count_is_a_maximum():
    """One register image is shared across the section.

    So a width one descriptor cannot take is a width none may take, while a
    lane count one descriptor needs is one they all must have.  Stating the
    asymmetry, because it reads like a typo and is not.
    """
    import inspect
    src = inspect.getsource(lanes.deduce)
    assert 'max(threads, num_threads)' in src
    assert 'min(widths)' in src


# ----------------------------------------------------------------------
# and it can be chosen
# ----------------------------------------------------------------------

def test_an_explicit_config_reaches_the_generated_code():
    """The override is not decoration: the lane count changes the kernel."""
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    descrs = _gemm(56, 9, 56, Datatype.F64)
    deduced = lanes.deduce(descrs, ctx)

    wide = lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx, ceiling=None)
    assert wide.num_threads > deduced.num_threads, (
        "this case is chosen because the ceiling binds on it")

    g = Generator(_gemm(56, 9, 56, Datatype.F64), ctx, lanes=wide)
    g.generate()
    assert g._num_threads == wide.num_threads


def test_the_wider_configuration_halves_the_per_lane_register_footprint():
    """The reason the lane count is worth being able to choose.

    A register array is sized `extent / lanes` along the distributed axis, so
    the lane count scales every array in the section at once -- where a
    placement decision only says which arrays exist.  Order 6 in double is the
    case that shows it, and it is the one that runs out of registers at 32.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)

    def slots(config):
        g = Generator(_gemm(56, 9, 56, Datatype.F64), ctx, lanes=config)
        g.generate()
        return _register_slots(g.get_kernel())

    narrow = slots(lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx))
    wide = slots(lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx,
                              ceiling=None))
    assert wide * 2 <= narrow + 2, (
        f"expected roughly half the slots per lane at the full wave, "
        f"got {narrow} -> {wide}")


def test_the_default_is_a_measurement_and_says_so():
    """A bare `min(32, ...)` reads as a hardware fact and is not one.

    Running the full wave on gfx90a has measured slower on some kernels, so
    the ceiling records a result. That belongs next to the number, because the
    next person to see it halving the lane count on a 64-wide wave will
    otherwise take it for an oversight and remove it.
    """
    assert lanes.DEFAULT_LANE_CEILING == 32
    import inspect
    src = inspect.getsource(lanes)
    assert 'slower' in src, (
        'the ceiling no longer records why it is 32')


# ----------------------------------------------------------------------
# and it can be searched over
# ----------------------------------------------------------------------

def test_the_ceiling_alone_leaves_nothing_to_choose_on_a_32_wide_wave():
    """Which is why the widths below are offered as well: both ceilings land
    on 32 there, so what the ceiling contributes is a single candidate."""
    for arch, backend in (("sm_86", "cuda"), ("gfx1150", "hip")):
        ctx = _ctx(arch, backend, Datatype.F64)
        pair = {lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx,
                             ceiling=ceiling).num_threads
                for ceiling in (None, lanes.DEFAULT_LANE_CEILING)}
        assert pair == {32}


def test_the_candidates_are_the_widths_a_multiplication_can_take():
    """The divisors of the lead extent -- those cover the rows without padding
    -- and the powers of two, each only where its group fits a block."""
    ctx = _ctx("sm_86", "cuda", Datatype.F64)
    widths = [c.num_threads for c in
              lanes.candidates(_gemm(56, 9, 56, Datatype.F64), ctx)]
    assert widths == sorted(widths, reverse=True), "widest first"
    assert widths[0] == 56 and 32 in widths
    assert 28 in widths, "224 threads is a group a block holds"
    assert 35 not in widths, "lcm(32, 35) is 1120 threads and no block holds it"


def test_a_wave64_target_offers_the_wave_and_the_ceiling_widest_first():
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    widths = [c.num_threads for c in
              lanes.candidates(_gemm(56, 9, 56, Datatype.F64), ctx)]
    assert widths == sorted(widths, reverse=True)
    assert {64, 32} <= set(widths)


def test_the_search_measures_nothing_when_there_is_nothing_to_choose():
    """One candidate means no build, so no figure and no cost.

    Reported as None rather than as a number, because a caller that reads a
    score has to be able to tell "not measured" from "measured zero".
    """
    ctx = _ctx("sm_86", "cuda", Datatype.F64)
    only = lanes.candidates(_gemm(56, 9, 56, Datatype.F64), ctx)[:1]
    config, scores = lanes.search(
        lambda: _gemm(56, 9, 56, Datatype.F64), ctx, options=only,
        generate=Generator.trial)
    assert scores == {config.num_threads: None}


def test_the_search_picks_the_configuration_with_the_lower_footprint(trial):
    """And on the case that runs out of registers, it picks the wide one.

    `chain_five`-shaped: a contraction whose lead dimension takes the full
    wave.  At 32 lanes hipcc gives it 256 VGPRs and 108 AGPRs on gfx90a, which
    is the ceiling, and an occupancy of 1; at 64 lanes 207 and 16, and an
    occupancy of 2.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    # The two the ceiling contributes, stated rather than searched: what this
    # holds is the ranking, and the candidate set is another test's subject.
    pair = [c for c in lanes.candidates(_gemm(56, 9, 56, Datatype.F64), ctx)
            if c.num_threads in (32, 64)]
    config, scores = lanes.search(
        lambda: _gemm(56, 9, 56, Datatype.F64), ctx, options=pair,
        generate=trial)

    assert set(scores) == {32, 64}
    assert scores[64] < scores[32]
    assert config.num_threads == 64


def test_the_search_measures_its_own_builds_and_no_other(trial):
    """It costs a liveness walk per body, so a build the search did not make
    does not pay for it, whatever context it shares."""
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    lanes.search(lambda: _gemm(56, 9, 56, Datatype.F64), ctx, generate=trial)
    after = Generator(_gemm(56, 9, 56, Datatype.F64), ctx)
    after.generate()
    assert after.metrics.peak_pressure is None


def test_a_generator_reports_its_own_peak_and_not_a_previous_one():
    """A context outlives a generator; a search builds several against one.

    A maximum never falls back on its own, so a figure left from the previous
    build would be attributed to the next one -- and the next one is the
    narrower configuration exactly when the search is worth running.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    wide = Generator(_gemm(56, 9, 56, Datatype.F64), ctx,
                     lanes=lanes.deduce(_gemm(56, 9, 56, Datatype.F64),
                                        ctx, ceiling=None),
                     measure_pressure=True)
    wide.generate()
    narrow = Generator(_gemm(56, 9, 56, Datatype.F64), ctx,
                       lanes=lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx),
                       measure_pressure=True)
    narrow.generate()

    wide, narrow = wide.metrics.peak_pressure, narrow.metrics.peak_pressure
    assert wide < narrow, (
        f"the second build reported {narrow}, which is the first build's "
        f"{wide} carried over")


def test_generating_without_the_flag_reports_nothing():
    """The default path pays nothing for a figure nobody asked for."""
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    g = Generator(_gemm(56, 9, 56, Datatype.F64), ctx)
    g.generate()
    assert g.metrics.peak_pressure is None

def test_a_candidate_that_does_not_build_is_not_a_candidate():
    """And on Intel the one that fails is the *default* one.

    The two candidates there are 32 and the 16-wide vector unit, and the wider
    one leaves a barrier inside a batch loop at group scope, which `verify`
    refuses for a trip count that is only simd-uniform.  A search that
    propagated the failure would be unusable on precisely the target where the
    narrower option is what makes the kernel generate at all.  The search
    fails only where neither width builds.
    """
    ctx = _ctx("pvc", "acpp", Datatype.F64)
    pair = [c for c in lanes.candidates(_gemm(56, 9, 56, Datatype.F64), ctx)
            if c.num_threads in (16, 32)]
    assert [c.num_threads for c in pair] == [32, 16]

    calls = []

    def flaky(descrs, context, config):
        # the wider candidate refuses, the narrower one builds
        calls.append(config.num_threads)
        if config.num_threads > 16:
            raise GenerationError("group barrier under a simd-uniform loop")
        return Generator.trial(descrs, context, config)

    config, scores = lanes.search(
        lambda: _gemm(56, 9, 56, Datatype.F64), ctx, options=pair,
        generate=flaky)

    assert len(calls) == 2, "both candidates should have been tried"
    assert config.num_threads == 16
    assert isinstance(scores[32], GenerationError)


def test_a_kernel_that_builds_at_no_width_still_raises():
    """An empty result and an ungeneratable kernel are different situations.

    The caller needs the second one to look like one, rather than getting back
    a configuration that was never shown to work.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)

    def always_fails(descrs, context, config):
        raise GenerationError("nope")

    with pytest.raises(GenerationError, match="nope"):
        lanes.search(lambda: _gemm(56, 9, 56, Datatype.F64), ctx,
                     generate=always_fails)


# ----------------------------------------------------------------------
# what is known exactly, and what is only modeled
# ----------------------------------------------------------------------

def test_the_resident_block_count_uses_only_what_is_known():
    """Shared memory per block and threads per block, against their budgets.

    Neither is an estimate: the first is what the allocator laid out and the
    second is the launch geometry.  The register limit is left out even though
    the budget for it exists, because applying it would need the register
    count -- which is the one thing that is not known.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    hw = ctx.target.hw

    g = Generator(_gemm(56, 9, 56, Datatype.F64), ctx)
    g.generate()

    shr = g._section.shr_mem_obj
    per_block = shr.get_total_size() * ctx.fp_type.size()
    threads = g._num_threads * shr.get_mults_per_block()
    expected = min([hw.max_block_per_sm]
                   + ([hw.max_local_mem_size_per_block // per_block]
                      if per_block else [])
                   + ([hw.max_threads_per_sm // threads] if threads else []))
    assert g.resident_blocks == expected


def test_the_lane_count_moves_the_block_shape_as_well():
    """Which is why the two resources have to be told apart.

    `mults_per_block` is threads-per-block over lanes-per-mult, so doubling
    the lanes halves it -- and with it the shared memory the block needs.
    Every contested case in the corpus changes both at once, so a single
    combined figure would never say which of the two moved.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)

    def shape(ceiling):
        cfg = lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx,
                           ceiling=ceiling)
        g = Generator(_gemm(56, 9, 56, Datatype.F64), ctx, lanes=cfg)
        g.generate()
        shr = g._section.shr_mem_obj
        return cfg.num_threads, shr.get_mults_per_block(), shr.get_total_size()

    narrow = shape(lanes.DEFAULT_LANE_CEILING)
    wide = shape(None)
    assert wide[0] == 2 * narrow[0]
    assert wide[1] * 2 == narrow[1], "mults per block should have halved"


def test_a_tie_keeps_the_configuration_the_descriptors_asked_for(trial):
    """The model seeing no difference is not a reason to change anything.

    Changing it anyway is exactly where "the wider one measured slower" would
    bite: a tie moved for no modeled reason is a chance to lose and none to
    win.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    default = lanes.deduce(_gemm(56, 9, 56, Datatype.F64), ctx)
    # identical for both candidates
    flat = _crafted(trial, peak=lambda config: 1000,
                    blocks=lambda config: 10)
    config, scores = lanes.search(lambda: _gemm(56, 9, 56, Datatype.F64), ctx,
                                  generate=flat)

    assert scores[32] == scores[64]
    assert config.num_threads == default.num_threads


def test_the_exact_bound_outranks_the_model_where_it_speaks(trial):
    """A fact before a guess.

    Where both speak, the exact term and the model point the same way.  Stated
    as an ordering anyway, because the reason to prefer the exact term is not
    that they agree.
    """
    ctx = _ctx("gfx90a", "hip", Datatype.F64)
    # the model prefers the wide one; the exact bound prefers the narrow
    crafted = _crafted(
        trial, peak=lambda config: 100 if config.num_threads == 64 else 900,
        blocks=lambda config: 2 if config.num_threads == 64 else 8)
    config, _ = lanes.search(lambda: _gemm(56, 9, 56, Datatype.F64), ctx,
                             generate=crafted)

    assert config.num_threads == 32, (
        "the modeled figure won against a measured block count")


# ----------------------------------------------------------------------
# narrower lane counts, and asking for one
# ----------------------------------------------------------------------

def test_narrower_halves_down_to_eight_and_keeps_the_rows():
    """Powers of two below the deduction; the row count travels unchanged."""
    ctx = _ctx("sm_86", "cuda")
    options = lanes.narrower(_gemm(56, 9, 56), ctx)
    assert [c.num_threads for c in options] == [16, 8]
    assert {c.num_active_threads for c in options} == {56}


def test_a_section_already_at_the_floor_has_nothing_narrower():
    ctx = _ctx("sm_86", "cuda")
    assert lanes.narrower(_gemm(8, 8, 8), ctx) == []


def _block(gen) -> str:
    return re.search(r"block \(([^)]*)\)", gen.get_launcher()).group(1)


def test_lanes_per_mult_builds_the_narrower_section(monkeypatch):
    """Eight lanes over 56 rows: seven rows a lane, 16 multiplications a block."""
    monkeypatch.setenv("TF_LANES", "8")
    ctx = _ctx("sm_86", "cuda")
    gen = Generator(_gemm(56, 9, 56), ctx)
    gen.generate()
    assert _block(gen).startswith("8,")


def test_lanes_per_mult_takes_a_width_the_hardware_can_hold(monkeypatch):
    """A width that neither divides the wave nor is a multiple of it is taken
    where its group fits a block, and the launch is then in units of
    `gcd(width, wave)` lanes (`MultLayout`): 48 lanes are three waves holding
    two multiplications, 16 lanes of each per wave."""
    for want, unit in (("48", "16,"), ("12", "4,"), ("64", "64,")):
        monkeypatch.setenv("TF_LANES", want)
        ctx = _ctx("sm_86", "cuda")
        gen = Generator(_gemm(56, 9, 56), ctx)
        gen.generate()
        assert _block(gen).startswith(unit), want


def test_lanes_per_mult_leaves_a_count_with_no_group(monkeypatch):
    """`lcm(32, 35)` is 1120 threads and no block holds that, so there is no
    arrangement to take -- and the deduction stands rather than being forced."""
    for want in ("35", "33"):
        monkeypatch.setenv("TF_LANES", want)
        ctx = _ctx("sm_86", "cuda")
        gen = Generator(_gemm(56, 9, 56), ctx)
        gen.generate()
        assert _block(gen).startswith("32,"), want


def test_an_amd_multiplication_wider_than_the_wave_is_refused(monkeypatch):
    """The register broadcast of the AMD SIMT path ends at the wave.

    64 lanes over gfx1150's 32-wide waves put half of the broadcast operand in
    a wave the exchange cannot reach; built anyway, the kernel would come out
    wrong with no error and no spill.  On a 64-wide wave the same width is one
    wave and builds.
    """
    monkeypatch.setenv("TF_LANES", "64")
    with pytest.raises(GenerationError):
        Generator(_gemm(56, 9, 56), _ctx("gfx1150", "hip")).generate()
    Generator(_gemm(56, 9, 56), _ctx("gfx942", "hip")).generate()


@pytest.mark.parametrize("arch,backend,lanes_", [
    ("pvc", "oneapi", 16), ("pvc", "esimd", 32), ("pvc", "acpp", 32),
    ("sm_86", "cuda", 32), ("gfx942", "hip", 32)])
def test_intels_spmd_lowering_spreads_a_multiplication_over_sixteen_lanes(
        arch, backend, lanes_):
    """A sub-group of 16 gives a lane twice the registers one of 32 has: on
    a Max 1550 the SeisSol elastic kernels spilled half as much and ran in
    0.76x the time (`Preferences.lanes_per_mult`).  The explicit vector,
    AdaptiveCpp's lowering of the same device and the other vendors keep the
    deduction, 32 for 56 rows."""
    gen = Generator(_gemm(56, 9, 56), _ctx(arch, backend))
    gen.generate()
    assert gen._num_threads == lanes_


def _lanes_of(rows, arch, backend, **options):
    gen = Generator(_gemm(rows, 9, rows), Context(
        arch=arch, backend=backend, fp_type=Datatype.F32,
        options=Options(**options)))
    gen.generate()
    return gen._num_threads


def test_the_default_count_caps_the_lanes_and_adds_none():
    """Eight rows deduce eight lanes, and the target's sixteen does not widen
    them.  Asked for, sixteen is the same configuration there -- the same
    identity, so the same kernel -- while where it is not the default it
    widens them as it always did."""
    assert _lanes_of(8, "pvc", "oneapi") == 8
    assert _lanes_of(8, "pvc", "oneapi", lanes_per_mult=16) == 8
    assert _lanes_of(8, "sm_86", "cuda", lanes_per_mult=16) == 16
    assert _lanes_of(56, "pvc", "oneapi", lanes_per_mult=8) == 8


def test_a_default_count_leaves_the_tuner_free_and_an_asked_one_pins_it():
    """Only a count the caller asked for is part of the configuration's
    identity, and only that one is pinned for `autotune`."""
    from tensorforge.common.target import Target
    resolved = Options().resolve(Target("pvc", "oneapi"))
    assert resolved.lanes_per_mult == 16
    assert "lanes_per_mult" not in resolved.delta()
    asked = Options(lanes_per_mult=8).resolve(Target("pvc", "oneapi"))
    assert asked.delta()["lanes_per_mult"] == 8

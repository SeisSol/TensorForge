# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How the matrix engines add up (`reference.accumulation`), a term plan's D
on them, and the 6xBF16 family's accuracy classes (`pir.terms.ACCURACY`).

* One instruction (`mma`), each model on sums that say what it does:
  NVIDIA's truncation two bits below the largest addend's ulp and toward
  zero after it, DPAS's two chains rounded to nearest, a stage of BF16
  products, a block shorter than the instruction's K.
* A plan's D (`evaluate`) is the loop of the design runs that measured the
  family -- written out here a second time, the products of each
  accumulator in their order, the drains every so many blocks, the meeting
  -- bit for bit.
* SeisSol's volume at orders 6 and 8 with physical inputs, the operators
  SeisSol's own: the design runs' errors to their last digit, and each
  6xBF16 plan's class in `ACCURACY` what its error against FFMA's says.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from tensorforge.backend.instructions.compute.primitives import nvidia
from tensorforge.backend.pir import terms
from tensorforge.common.matrix import forms
from tensorforge.reference import accumulation as acc

L = np.longdouble
U = 2.0 ** -23     # F32's ulp at one


def _one(products, model, depth=None, start=1.0):
    """One instruction on one row: `start` plus `products`."""
    out = acc.mma(np.array([start]), np.array([products], dtype=np.float64),
                  model, depth)
    return float(np.asarray(out, dtype=np.float64)[0])


# -- one instruction -------------------------------------------------------- #

def test_exact_and_rounded_once():
    assert _one([U / 2, U / 2], 'exact') == 1 + U
    assert _one([U / 2], 'rn') == 1.0            # a tie, to even
    assert _one([U / 2, U / 4], 'rn') == 1 + U


def test_nvidias_addends_truncated_two_bits_below_the_largest_ones_ulp():
    """tz2: eight addends of a quarter of the ulp below it are each cut to
    nothing; two bits below it they are kept; tz0 keeps none of them."""
    assert _one([U / 8] * 8, 'tz2') == 1.0
    assert _one([U / 8] * 8, 'rn') == 1 + U
    assert _one([U / 4] * 4, 'tz2') == 1 + U
    assert _one([U / 4] * 4, 'tz0') == 1.0


def test_nvidias_sum_truncated_toward_zero():
    """1 + 1.5 ulp: to nearest even 1 + 2 ulp, the engine 1 + 1 ulp, for
    either sign."""
    assert _one([1.5 * U], 'rn') == 1 + 2 * U
    assert _one([1.5 * U], 'tz2') == 1 + U
    assert _one([-1.5 * U], 'tz2', start=-1.0) == -(1 + U)


def test_dpas_tf32_adds_in_two_chains_rounded_to_nearest():
    """K 8: the even products on the accumulator's chain, the odd on the
    other.  Two half ulps on the accumulator's chain are each rounded away
    (ties to even); on the other they add up to an ulp first."""
    assert _one([U / 2, 0, U / 2, 0], 'pvc', 8) == 1.0
    assert _one([0, U / 2, 0, U / 2], 'pvc', 8) == 1 + U
    assert _one([U / 2, 0, U / 2, 0], 'rn') == 1 + U


def test_dpas_bf16_adds_stages_of_two_products():
    """K 16: a stage rounds its three addends to nearest two bits below the
    largest's ulp.  Sixteen eighths of an ulp: the accumulator's chain
    loses its eight, the other chain keeps its eight whole."""
    assert _one([U / 8] * 16, 'pvc', 16) == 1 + U
    assert _one([U / 8] * 16, 'rn') == 1 + 2 * U
    assert _one([U / 8] * 16, 'tz2') == 1.0
    # A quarter and a half of an ulp in one stage: kept, 1 + 0.75 ulp,
    # which rounds up; rounded at the ulp itself they were gone.
    assert _one([U / 4, U / 2], 'pvc', 16) == 1 + U


def test_a_short_block_is_the_instruction_on_zeros():
    rng = np.random.default_rng(4)
    start = rng.uniform(-1, 1, 64)
    p = rng.uniform(-1, 1, (64, 5)) * 2.0 ** -12
    padded = np.concatenate([p, np.zeros((64, 11))], axis=1)
    for model, depth in (('pvc', 16), ('pvc', 8), ('tz2', None), ('rn', None)):
        assert np.array_equal(acc.mma(start, p, model, depth),
                              acc.mma(start, padded[:, :depth or 16], model,
                                      depth or 16))


def test_truncation_is_biased_and_rounding_is_not():
    """Positive sums: NVIDIA's never above the exact sum, DPAS's on both
    sides of it."""
    rng = np.random.default_rng(5)
    start = acc.f32(rng.uniform(0.5, 1, 4096))
    p = acc.f32(rng.uniform(0, 1, (4096, 16))) * acc.f32(
        rng.uniform(0, 1, (4096, 16)))
    exact = np.asarray(acc.mma(start, p, 'exact'), dtype=L)
    tz = np.asarray(acc.mma(start, p, 'tz2', 16), dtype=L)
    pvc = np.asarray(acc.mma(start, p, 'pvc', 16), dtype=L)
    assert (tz <= exact).all() and (tz < exact).any()
    assert (pvc > exact).any() and (pvc < exact).any()


@pytest.mark.parametrize('bad', [
    dict(model='tzz'), dict(model='pvc', depth=4), dict(model='rz')])
def test_a_model_it_does_not_know_is_refused(bad):
    with pytest.raises(ValueError):
        acc.mma(np.zeros(1), np.zeros((1, 8)), bad['model'], bad.get('depth'))


def test_more_products_than_the_instruction_takes_is_refused():
    with pytest.raises(ValueError):
        acc.mma(np.zeros(1), np.zeros((1, 17)), 'pvc', 16)


# -- a plan's D: the design runs' loop, written out a second time ----------- #

def _by_hand(schedule, restart, chain, model, depth):
    """The design runs' loop: per block of K, per member, `schedule` --
    `(A's term, B's term, accumulator)` in their order -- each an
    instruction into its accumulator; accumulator 0 drained into a total
    after every `restart` blocks and after the last; D the total plus
    accumulator 0, then plus accumulator 1."""
    rows, steps = chain[0][0][0].shape
    columns = chain[0][1][0].shape[1]
    n = rows * columns
    two = max(a for _, _, a in schedule) == 1
    accs, total = [np.zeros(n), np.zeros(n)], np.zeros(n)
    blocks = (steps + depth - 1) // depth
    for g in range(blocks):
        k0, k1 = depth * g, min(steps, depth * g + depth)
        for a_terms, b_terms in chain:
            for i, j, to in schedule:
                pr = (np.asarray(a_terms[i], np.float64)[:, None, k0:k1]
                      * np.asarray(b_terms[j], np.float64)[k0:k1, :].T[None]
                      ).reshape(n, -1)
                accs[to] = acc.mma(accs[to], pr, model, depth)
        if restart and ((g + 1) % restart == 0 or g == blocks - 1):
            total = acc.f32(total.astype(L) + accs[0])
            accs[0] = np.zeros(n)
    if not two:
        return acc.f32(accs[0]).reshape(rows, columns)
    lead = acc.f32(total.astype(L) + accs[0])
    return acc.f32(lead.astype(L) + accs[1]).reshape(rows, columns)


def _chain(members=3, rows=6, steps=40, columns=10, seed=9):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(members):
        a = rng.uniform(-1, 1, (rows, steps)).astype(np.float32)
        b = (rng.uniform(-1, 1, (steps, columns))
             * 2.0 ** rng.integers(-6, 6, (steps, columns))).astype(np.float32)
        out.append(([p.reshape(rows, steps) for p in
                     forms.BF16_TRIPLE.derive(a)],
                    [p.reshape(steps, columns) for p in
                     forms.BF16_TRIPLE.derive(b)]))
    return out


@pytest.mark.parametrize('model', ['tz2', 'pvc'])
@pytest.mark.parametrize('order,major', [('largest', 'a'), ('smallest', 'b')])
@pytest.mark.parametrize('accumulators,restart', [(1, 0), (2, 0), (2, 1),
                                                  (2, 2), (2, 3)])
def test_a_plans_d_is_the_design_runs_loop(model, order, major, accumulators,
                                           restart):
    plan = terms.bf16x6(order, major, accumulators, restart)
    schedule = [(i, j, 0 if accumulators == 1 or (i, j) == (0, 0) else 1)
                for i, j in plan.products]
    chain = _chain()
    got = acc.evaluate(plan, chain, model, 16)
    assert np.array_equal(got, _by_hand(schedule, restart, chain, model, 16))


def test_a_restart_as_long_as_k_is_none():
    """Three blocks of K, a drain every three: the total is the one partial
    as it was, and D is the plan's without a restart."""
    chain = _chain(steps=48)
    plain = terms.bf16x6('largest', accumulators=2)
    long = terms.bf16x6('largest', accumulators=2, restart=3)
    every = terms.bf16x6('largest', accumulators=2, restart=1)
    assert np.array_equal(acc.evaluate(long, chain, 'tz2', 16),
                          acc.evaluate(plain, chain, 'tz2', 16))
    assert not np.array_equal(acc.evaluate(every, chain, 'tz2', 16),
                              acc.evaluate(plain, chain, 'tz2', 16))


def test_exact_arithmetic_leaves_the_dropped_products_alone():
    """Under `exact` the six products' D is the exact sum of the kept
    products, rounded once at the end -- nothing of the order or the
    accumulators shows."""
    chain = _chain(members=1)
    a_terms, b_terms = chain[0]
    kept = sum(np.asarray(a_terms[i], L) @ np.asarray(b_terms[j], L)
               for i in range(3) for j in range(3) if i + j < 3)
    for plan in (terms.bf16x6('largest'), terms.bf16x6(major='b'),
                 terms.bf16x6('largest', accumulators=2)):
        got = acc.evaluate(plan, chain, 'exact', 16)
        assert np.allclose(got, acc.f32(kept), rtol=2.0 ** -23, atol=0)


def test_a_chain_of_unlike_members_is_refused():
    chain = _chain(members=2)
    chain[1] = (chain[1][0], [t[:, :5] for t in chain[1][1]])
    with pytest.raises(ValueError):
        acc.evaluate(terms.bf16x6(), chain, 'tz2', 16)
    with pytest.raises(ValueError):
        acc.evaluate(terms.bf16x6(), [(chain[0][0][:2], chain[0][1])], 'tz2',
                     16)


# -- SeisSol's volume with physical inputs ---------------------------------- #
#
# The design runs: the element data as SeisSol's elastic volume has it --
# material, an element of 50 to 2000 m, its Jacobian's star matrices, I of a
# stress's and a velocity's amplitude decaying with the mode's degree -- mixed
# into X_d = I star_d in F32 as the kernels do, and Q = sum_d kDivM_d X_d
# computed under each scheme against a long-double reference from the
# double-precision operators.  Four elements, seed 11.

def _basis(order):
    return order * (order + 1) * (order + 2) // 6


def _degree(i):
    p = 0
    while _basis(p + 1) <= i:
        p += 1
    return p


def _element(rng, order, nb):
    rho = 2700 * (0.9 + 0.2 * rng.random())
    vp = 6000 * (0.9 + 0.2 * rng.random())
    vs = 3464 * (0.9 + 0.2 * rng.random())
    mu = rho * vs * vs
    lam = rho * vp * vp - 2 * mu
    h = 50 + 1950 * rng.random() ** 2
    base = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.8660254037844386, 0],
                     [0.5, 0.28867513459481287, 0.816496580927726]])
    v = h * (base + 0.15 * (2 * rng.random((4, 3)) - 1))
    ji = np.linalg.inv((v[1:] - v[0]).T)
    at = np.zeros((3, 9, 9))
    l2m, ri = lam + 2 * mu, 1 / rho
    for d, (row, cols, mus, ris) in enumerate((
            (6, (0, 1, 2), ((7, 3), (8, 5)), ((0, 6), (3, 7), (5, 8))),
            (7, (0, 1, 2), ((6, 3), (8, 4)), ((3, 6), (1, 7), (4, 8))),
            (8, (0, 1, 2), ((7, 4), (6, 5)), ((5, 6), (4, 7), (2, 8))))):
        for c in cols:
            at[d][row, c] = -(l2m if c == d else lam)
        for r, c in mus:
            at[d][r, c] = -mu
        for r, c in ris:
            at[d][r, c] = -ri
    star = np.einsum('dj,jqp->dqp', ji, at)
    dt = 0.5 * h / (vp * (2 * order - 1))
    decay = np.array([0.4 ** _degree(i) for i in range(nb)])
    amp = np.array([rho * vp] * 6 + [1.0] * 3)
    i_ = amp[:, None] * dt * decay[None, :] * rng.standard_normal((9, nb))
    return i_.astype(np.float32), star.astype(np.float32)


def _operator(order, precision):
    """SeisSol's kDivM(0..2) at `order`, rows the basis, columns the basis
    a degree lower."""
    import seissol_suite as fx
    nb, lk = _basis(order), _basis(order - 1)
    desc = fx.description('elastic-linearck',
                          f'elastic-linearck-o{order}-{precision}',
                          'gpu_volume')
    out = []
    for d in range(3):
        t = next(t for t in desc['tensors'] if t['name'] == f'kDivM({d})')
        m = np.zeros(t['storage']['shape'])
        for (i, j), value in t['values']['data']:
            m[i, j] = value
        out.append(m[:nb, :lk])
    return np.stack(out)


def _tf32_rn(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000).astype(
        np.uint32).view(np.float32)


#: The schemes: the plan, the model, the instruction's K.  The design runs
#: issued NVIDIA's order on both engines; Intel issues its own.
SCHEMES = {
    '3xtf32/tz2': (nvidia.TF32_PLAN, 'tz2', 8),
    'b1/tz2': (terms.bf16x6('largest'), 'tz2', 16),
    'b2/tz2': (terms.bf16x6('largest', accumulators=2, restart=1), 'tz2', 16),
    'b2r2/tz2': (terms.bf16x6('largest', accumulators=2, restart=2), 'tz2',
                 16),
    'b2r3/tz2': (terms.bf16x6('largest', accumulators=2, restart=3), 'tz2',
                 16),
    'b2n/tz2': (terms.bf16x6('largest', accumulators=2), 'tz2', 16),
    '3xtf32/pvc': (nvidia.TF32_PLAN, 'pvc', 8),
    'b1/pvc': (terms.bf16x6('largest'), 'pvc', 16),
    'b2/pvc': (terms.bf16x6('largest', accumulators=2, restart=1), 'pvc', 16),
    'b2n/pvc': (terms.bf16x6('largest', accumulators=2), 'pvc', 16),
    'intel/bf1': (terms.bf16x6(major='b'), 'pvc', 16),
    'intel/b2n': (terms.bf16x6(major='b', accumulators=2), 'pvc', 16),
    'intel/bf2': (terms.bf16x6(major='b', accumulators=2, restart=1), 'pvc',
                  16),
    'intel/bf2r2': (terms.bf16x6(major='b', accumulators=2, restart=2),
                    'pvc', 16),
}

#: The design runs' normwise errors at four elements (bfacc.py; a block
#: shorter than 16 on DPAS zero-padded), to their last printed digit.
DESIGN_RUNS = {
    6: {'f32': 2.4223993e-07, '3xtf32/tz2': 1.1553601e-06,
        'b1/tz2': 1.0192417e-06, 'b2/tz2': 1.1936583e-07,
        'b2r2/tz2': 1.7922826e-07, 'b2r3/tz2': 2.2324256e-07,
        'b2n/tz2': 2.2324256e-07, '3xtf32/pvc': 2.8996807e-07,
        'b1/pvc': 2.5931781e-07, 'b2/pvc': 1.0822762e-07,
        'b2n/pvc': 1.4669647e-07},
    8: {'f32': 3.2062736e-07, '3xtf32/tz2': 1.9351788e-06,
        'b1/tz2': 1.6780395e-06, 'b2/tz2': 1.1750773e-07,
        'b2r2/tz2': 1.7109254e-07, 'b2r3/tz2': 2.4432087e-07,
        'b2n/tz2': 4.2383587e-07, '3xtf32/pvc': 3.4378696e-07,
        'b1/pvc': 3.7022173e-07, 'b2/pvc': 1.0826276e-07,
        'b2n/pvc': 1.7252808e-07},
}


@functools.lru_cache(maxsize=None)
def _volume(order, elements=4, seed=11):
    """Every scheme's normwise error on the volume at `order`, and FFMA's
    (`'f32'`: the kernel's sequential FMAs over the directions and K)."""
    nb, lk = _basis(order), _basis(order - 1)
    k32 = _operator(order, 's').astype(np.float32)
    kex = _operator(order, 'd')
    rng = np.random.default_rng(seed)
    xs, refs, ffma = [], [], []
    for _ in range(elements):
        i_, star = _element(rng, order, nb)
        x = np.zeros((3, lk, 9))
        for d in range(3):
            mixed = np.zeros((lk, 9))
            for q in range(9):
                mixed = acc.f32(mixed + i_[q, :lk, None].astype(np.float64)
                                * star[d, q, None, :].astype(np.float64))
            x[d] = mixed
        x = x.astype(np.float32)
        xl = np.einsum('dqp,ql->dlp', star.astype(L), i_[:, :lk].astype(L))
        refs.append(np.einsum('dkl,dlp->kp', kex.astype(L), xl))
        f = np.zeros((nb, 9))
        for d in range(3):
            for k in range(lk):
                f = acc.f32(f + k32[d, :, k, None].astype(np.float64)
                            * x[d, k, None, :].astype(np.float64))
        ffma.append(f)
        xs.append(x)
    ref = np.concatenate([r.T for r in refs])           # elements' rows
    errors = {'f32': acc.normwise(np.concatenate([f.T for f in ffma]), ref)}
    for name, (plan, model, depth) in SCHEMES.items():
        chain = []
        for d in range(3):
            a = np.concatenate([x[d].T for x in xs])      # [elements 9, lk]
            b = k32[d].T                                  # [lk, nb]
            if plan.a.element.name == 'TF32':
                ah, bh = _tf32_rn(a), _tf32_rn(b)
                chain.append(([ah, _tf32_rn(a - ah)], [bh, _tf32_rn(b - bh)]))
            else:
                chain.append(([p.reshape(a.shape) for p in
                               forms.BF16_TRIPLE.derive(a)],
                              [p.reshape(b.shape) for p in
                               forms.BF16_TRIPLE.derive(b)]))
        errors[name] = acc.normwise(acc.evaluate(plan, chain, model, depth),
                                    ref)
    return errors


def test_the_volume_as_the_design_runs_measured_it():
    for order, runs in DESIGN_RUNS.items():
        got = _volume(order)
        for name, want in runs.items():
            assert got[name] == pytest.approx(want, rel=1e-6), (order, name)


def _class(vendor, ratios):
    """A plan's class by its error against FFMA's at o6 and o8: below 0.75x
    at both, `better`.  NVIDIA's engines truncate, and their error grows
    with K: past FFMA's at o8, `relaxed`.  DPAS rounds to nearest: within
    1.6x of FFMA's, `ffma` (Intel's 3xTF32, 1.0x to 1.2x here)."""
    if max(ratios) <= 0.75:
        return 'better'
    if vendor == 'nvidia':
        return 'relaxed' if ratios[-1] > 1.0 else 'ffma'
    return 'relaxed' if max(ratios) > 1.6 else 'ffma'


#: The 6xBF16 plans `ACCURACY` names, by the vendor whose engine adds up.
CLASSED = (('b1/tz2', 'nvidia'), ('b2/tz2', 'nvidia'), ('b2r2/tz2', 'nvidia'),
           ('b2r3/tz2', 'nvidia'), ('b2n/tz2', 'nvidia'),
           ('intel/bf1', 'intel'), ('intel/b2n', 'intel'),
           ('intel/bf2', 'intel'), ('intel/bf2r2', 'intel'))


def test_each_6xbf16_plans_class_is_what_its_error_says():
    for name, vendor in CLASSED:
        ratios = [_volume(order)[name] / _volume(order)['f32']
                  for order in (6, 8)]
        plan = SCHEMES[name][0]
        want = _class(vendor, ratios)
        assert terms.product_accuracy(plan, vendor) == want, (name, ratios)
        assert terms.product_accuracy(plan.each(), vendor) == want, name


def test_a_restart_nobody_measured_is_relaxed():
    """The classes are measured ones: a restart the models were not run at,
    or a family member on an engine they were not run on, counts as
    3xTF32's on NVIDIA."""
    assert terms.product_accuracy(
        terms.bf16x6('largest', accumulators=2, restart=4), 'nvidia') == \
        'relaxed'
    assert terms.product_accuracy(
        terms.bf16x6(major='b', accumulators=2, restart=3), 'intel') == \
        'relaxed'
    assert terms.product_accuracy(terms.bf16x6('largest', restart=1),
                                  'nvidia') == 'relaxed'
    assert terms.product_accuracy(
        terms.bf16x6(accumulators=2, restart=1), 'amd') == 'relaxed'


def test_the_vendors_models_are_the_ones_the_classes_were_read_off():
    assert acc.VENDOR_MODELS == {'nvidia': 'tz2', 'intel': 'pvc'}
    assert {v for (_, v, *_) in terms.ACCURACY} >= set(acc.VENDOR_MODELS)

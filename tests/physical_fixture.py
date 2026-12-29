# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SeisSol's elastic volume at physical magnitudes: what the accuracy of the
split products is measured on, on the host (`reference.accumulation`) and on
the oracle (`tests/plan/test_split_accuracy.py`) alike.

The element data as SeisSol's volume has it -- material, an element of 50 to
2000 m, its Jacobian's star matrices, I of a stress's and a velocity's
amplitude decaying with the mode's degree -- mixed into X_d = I star_d in F32
as the kernels do (`mixed`), and Q = sum_d kDivM_d X_d (`reference`: in long
double from the double-precision operators); SeisSol's own operators at o4
to o8 (`operator`, the recordings of `seissol_suite`); and the FFMA bar
(`ffma`): the F32 kernel's FMAs in their order -- over the directions, then
K -- each rounded to F32.  `volume` holds them for a few elements of one
seed (four, seed 11: the design runs')."""

from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np

from tensorforge.reference import accumulation as acc

L = np.longdouble


def basis(order):
    """The basis functions of `order`: its modes of degree below it."""
    return order * (order + 1) * (order + 2) // 6


def degree(i):
    """The degree of basis function `i`."""
    p = 0
    while basis(p + 1) <= i:
        p += 1
    return p


def element(rng, order, nb):
    """An element's I (`[9, nb]`, F32) and its star matrices (`[3, 9, 9]`,
    F32): a rock of 2700 kg/m^3, 6000 and 3464 m/s within 10 %, an edge of
    50 to 2000 m, its tetrahedron jittered by 15 %; I a stress's and a
    velocity's amplitude over a time step, decaying 0.4 a degree."""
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
    decay = np.array([0.4 ** degree(i) for i in range(nb)])
    amp = np.array([rho * vp] * 6 + [1.0] * 3)
    i_ = amp[:, None] * dt * decay[None, :] * rng.standard_normal((9, nb))
    return i_.astype(np.float32), star.astype(np.float32)


def operator(order, precision):
    """SeisSol's kDivM(0..2) at `order` (`[3, nb, lk]`), rows the basis,
    columns the basis a degree lower: the recordings' numbers, in F32 for
    `s` and F64 for `d` -- at o10 and o12, past the recordings, the
    high-order tile's fixture's: SeisSol's patterns, seeded values of its
    magnitudes (`hiorder_fixture`), the numbers the kernels there read."""
    import hiorder_fixture
    import seissol_suite as fx
    nb, lk = basis(order), basis(order - 1)
    if order in hiorder_fixture.ORDERS:
        desc = hiorder_fixture.description(order, precision)
    else:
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


def mixed(i_, star, lk):
    """X_d = I star_d (`[3, lk, 9]`, F32) as the kernels mix it: the
    quantities in turn, each FMA rounded to F32."""
    x = np.zeros((3, lk, 9))
    for d in range(3):
        out = np.zeros((lk, 9))
        for q in range(9):
            out = acc.f32(out + i_[q, :lk, None].astype(np.float64)
                          * star[d, q, None, :].astype(np.float64))
        x[d] = out
    return x.astype(np.float32)


def reference(i_, star, kex, lk):
    """Q (`[nb, 9]`) in long double from the double-precision operators
    and the element's own F32 data, I's star products exact."""
    xl = np.einsum('dqp,ql->dlp', star.astype(L), i_[:, :lk].astype(L))
    return np.einsum('dkl,dlp->kp', kex.astype(L), xl)


def ffma(x, k32):
    """The FFMA bar's Q (`[nb, 9]`): the F32 kernel's FMAs over the
    directions and K in turn, each rounded to F32."""
    nb, lk = k32.shape[1], k32.shape[2]
    f = np.zeros((nb, 9))
    for d in range(3):
        for k in range(lk):
            f = acc.f32(f + k32[d, :, k, None].astype(np.float64)
                        * x[d, k, None, :].astype(np.float64))
    return f


class Volume(NamedTuple):
    """`volume`'s: each element's I and star matrices, its mixed X and its
    reference Q; the operators in F32 and F64; the FFMA bar's Q of every
    element and its normwise error."""
    elements: tuple
    xs: tuple
    refs: tuple
    k32: np.ndarray
    kex: np.ndarray
    ffma: tuple
    ffma_error: float

    @property
    def reference(self) -> np.ndarray:
        """Every element's reference Q, an element's rows after another's,
        transposed (`[elements 9, nb]`): what an error is taken against."""
        return np.concatenate([r.T for r in self.refs])


@functools.lru_cache(maxsize=None)
def volume(order, elements=4, seed=11) -> Volume:
    """The volume at `order` over `elements` elements of `seed`."""
    nb, lk = basis(order), basis(order - 1)
    k32 = operator(order, 's').astype(np.float32)
    kex = operator(order, 'd')
    rng = np.random.default_rng(seed)
    data, xs, refs, bar = [], [], [], []
    for _ in range(elements):
        i_, star = element(rng, order, nb)
        x = mixed(i_, star, lk)
        data.append((i_, star))
        xs.append(x)
        refs.append(reference(i_, star, kex, lk))
        bar.append(ffma(x, k32))
    ref = np.concatenate([r.T for r in refs])
    return Volume(tuple(data), tuple(xs), tuple(refs), k32, kex, tuple(bar),
                  acc.normwise(np.concatenate([f.T for f in bar]), ref))


def rounded_once(fixture: Volume) -> Volume:
    """The fixture with X_d as the oracle mixes it (`reference.kernel_eval`):
    I star_d in double, rounded to F32 once, where the split reads it --
    the kernels' FMA roundings over the quantities left out.  What a host
    model is compared with the oracle on; the FFMA bar stays the kernels'."""
    lk = fixture.k32.shape[2]
    xs = tuple(np.einsum('dqp,ql->dlp', star.astype(np.float64),
                         i_[:, :lk].astype(np.float64)).astype(np.float32)
               for i_, star in fixture.elements)
    return fixture._replace(xs=xs)


def chain(fixture: Volume, plan):
    """The volume's products into one D as `accumulation.evaluate` takes
    them under `plan`: a member a direction, A the elements' X_d (`[elements
    9, lk]`) and B the operator's transpose (`[lk, nb]`), each in the plan's
    terms -- TF32 halves to nearest, or BF16's three terms
    (`forms.BF16_TRIPLE`)."""
    from tensorforge.common.matrix import forms
    out = []
    for d in range(3):
        a = np.concatenate([x[d].T for x in fixture.xs])
        b = fixture.k32[d].T
        if plan.a.element.name == 'TF32':
            ah, bh = tf32_rn(a), tf32_rn(b)
            out.append(([ah, tf32_rn(a - ah)], [bh, tf32_rn(b - bh)]))
        else:
            out.append(([p.reshape(a.shape) for p in
                         forms.BF16_TRIPLE.derive(a)],
                        [p.reshape(b.shape) for p in
                         forms.BF16_TRIPLE.derive(b)]))
    return out


def tf32_rn(x):
    """`x` rounded to TF32 to nearest, ties to even."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000).astype(
        np.uint32).view(np.float32)


def error(fixture: Volume, plan, model: str, depth: int) -> float:
    """The normwise error of the volume under `plan`, its instructions of K
    `depth` added up as `model` does (`accumulation.evaluate`)."""
    return acc.normwise(acc.evaluate(plan, chain(fixture, plan), model,
                                     depth), fixture.reference)

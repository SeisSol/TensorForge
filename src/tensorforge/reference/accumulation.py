# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How a matrix engine adds a product's terms up, and a term plan's D.

An emulated F32 product is exact in its terms -- the product of two TF32
halves or two BF16 terms is exact in double -- and loses its accuracy where
the engine adds them up: into an accumulator, an instruction's K products at
a time, rounded as the engine rounds.  How the engine rounds and how the plan
spreads the products over accumulators (`plan.terms.TermPlan`: which
products, into which partial, restarted how often) decide how accurate D
is.  This is that arithmetic on the host: the accuracy classes are read off
it (`plan.terms.ACCURACY`), and an oracle can compute with it the D the
hardware computes rather than a sum in double.

One instruction (`mma`), each model as measured instruction by instruction:

* `exact` -- no rounding: what the representation and the dropped products
  cost alone.
* `rn` -- the exact sum rounded once to F32, to nearest even.
* `tz<g>` -- NVIDIA's engines (`mma.sync` from sm_80 to sm_120, wgmma,
  tcgen05; TF32 and BF16 alike): the addends -- the accumulator and the K
  products -- aligned to the largest one's exponent, each truncated `g` bits
  below its ulp, and their sum truncated to 24 significant bits: toward
  zero, no sticky bit.  `tz2` is the hardware's (`VENDOR_MODELS`).
* `pvc` -- Intel's DPAS on the Max 1550: two interleaved chains, each step
  rounded to nearest even, so unbiased.  TF32 (K 8): chain A the
  accumulator and the even products, chain B the odd, a product a step.
  BF16 (K 16): stages of two products, the even stages on A, the odd on B,
  each stage's three addends aligned to the largest, rounded to nearest even
  two bits below its ulp, summed exactly and rounded to F32.  D the chains'
  sum, rounded to nearest.  A block shorter than the instruction's K is the
  instruction on zeros past it, as a kernel pads it.

A plan's D (`evaluate`): a chain of products into one D -- SeisSol's
volume is three, one a direction -- block by block of the instruction's K,
member by member, the plan's products in its order, each into its partial;
after a block, a restarted partial whose period is up is drained into a
total of its own and starts from nothing; at the end the partials meet by
the plan's epilogue.  A drain and a meeting are each an F32 addition rounded
to nearest, as the FADDs that make them are.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

#: The models `mma` knows besides the truncating `tz<g>` family.
MODELS = ('exact', 'rn', 'pvc')

#: The model of the engines of a vendor whose accumulation is measured, by
#: the vendors `plan.terms.ACCURACY` names: NVIDIA's three engines alike, on
#: sm_120, GH200 and GB200; Intel's DPAS on the Max 1550, through ESIMD and
#: the SPMD builtins alike.
VENDOR_MODELS = {'nvidia': 'tz2', 'intel': 'pvc'}

#: The instruction's K the pvc model takes: TF32's eight, BF16's sixteen.
PVC_DEPTHS = (8, 16)


def f32(x) -> np.ndarray:
    """`x` rounded to F32, to nearest even, held in double."""
    return np.asarray(x).astype(np.float32).astype(np.float64)


def _exponent(m) -> np.ndarray:
    """The binary exponent of each of `m` (nonnegative): `e` with
    2^e <= m < 2^(e + 1); 0 where `m` is zero."""
    m = np.asarray(m, dtype=np.float64)
    return np.where(m > 0, np.frexp(m)[1] - 1, 0).astype(np.float64)


def _truncating(adds: np.ndarray, guard: int) -> np.ndarray:
    """`tz<guard>` on the rows of `adds`, the accumulator first."""
    unit = np.exp2(_exponent(np.abs(adds).max(axis=1)) - 23 - guard)
    q = np.trunc(adds / unit[:, None]) * unit[:, None]
    s = q.sum(axis=1)
    us = np.exp2(_exponent(np.abs(s)) - 23)
    return np.trunc(s / us) * us


def _stage(x: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A BF16 stage of the pvc model: `x` plus the products `p` and `q`,
    each aligned to the largest of the three and rounded to nearest even
    two bits below its ulp, the exact sum rounded to F32."""
    m = np.maximum(np.maximum(np.abs(x), np.abs(p)), np.abs(q))
    g = np.exp2(_exponent(m) - 25)
    return f32(np.round(x / g) * g + np.round(p / g) * g + np.round(q / g) * g)


def mma(acc, products, model: str, depth: Optional[int] = None
        ) -> np.ndarray:
    """One instruction: `acc` -- an accumulator a row, F32 numbers held in
    double -- plus each row of `products` (`[rows, k]`, the exact products
    of the instruction's terms), added up as `model` does.  `depth`, the
    instruction's K, is the pvc model's (`PVC_DEPTHS`); the products are
    that many past which there are zeros.  The `exact` model keeps the sum
    in long double."""
    p = np.asarray(products, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f'products [rows, k], not of shape {p.shape}')
    if model == 'exact':
        return (np.asarray(acc).astype(np.longdouble)
                + p.astype(np.longdouble).sum(axis=1))
    if model == 'rn':
        return f32(np.asarray(acc).astype(np.longdouble)
                   + p.astype(np.longdouble).sum(axis=1))
    if model == 'pvc':
        if depth not in PVC_DEPTHS:
            raise ValueError(f'the pvc model takes an instruction of K '
                             f'{PVC_DEPTHS}, not {depth!r}')
        if p.shape[1] > depth:
            raise ValueError(f'{p.shape[1]} products for an instruction of '
                             f'K {depth}')
        p = np.concatenate([p, np.zeros((p.shape[0], depth - p.shape[1]))],
                           axis=1)
        a = np.asarray(acc, dtype=np.float64).copy()
        b = np.zeros_like(a)
        if depth == 8:
            for j in range(depth):
                if j % 2 == 0:
                    a = f32(a.astype(np.longdouble) + p[:, j])
                else:
                    b = f32(b.astype(np.longdouble) + p[:, j])
        else:
            for s in range(depth // 2):
                if s % 2 == 0:
                    a = _stage(a, p[:, 2 * s], p[:, 2 * s + 1])
                else:
                    b = _stage(b, p[:, 2 * s], p[:, 2 * s + 1])
        return f32(a.astype(np.longdouble) + b)
    if model.startswith('tz') and model[2:].isdigit():
        adds = np.concatenate([np.asarray(acc, dtype=np.float64)[:, None], p],
                              axis=1)
        return _truncating(adds, int(model[2:]))
    raise ValueError(f'an accumulation model of {MODELS} or tz<guard bits>, '
                     f'not {model!r}')


def evaluate(plan, chain: Sequence[Tuple[Sequence, Sequence]], model: str,
             depth: int) -> np.ndarray:
    """D of `chain` under `plan` (`plan.terms.TermPlan`), its instructions
    added up as `model` does (`mma`), `depth` their K.

    `chain`: the products into one D, each `(A's terms, B's terms)` --
    `plan.a.count` arrays `[M, K]` and `plan.b.count` arrays `[K, N]`, the
    terms as the engine reads them, every member's K alike.  Block by block
    of `depth` along K, member by member, the plan's products in its order
    (`TermPlan.steps`) -- or term by term over the members where the plan is
    issued so (`TermPlan.across`) -- each instruction into its partial.
    After every `TermPlan.restarted` blocks a restarted partial is added
    into its total and starts from nothing; at the end it is that total
    plus what it holds.
    The partials meet as the plan's epilogue says (`TermPlan.close`).  The
    drains and the meeting are F32 additions rounded to nearest.  D `[M,
    N]`, F32 numbers in double."""
    members = []
    for a_terms, b_terms in chain:
        a = [np.asarray(t, dtype=np.float64) for t in a_terms]
        b = [np.asarray(t, dtype=np.float64) for t in b_terms]
        if len(a) != plan.a.count or len(b) != plan.b.count:
            raise ValueError(f'{plan.name}: {len(a)} and {len(b)} terms for '
                             f'{plan.a!r} by {plan.b!r}')
        members.append((a, b))
    if not members:
        raise ValueError(f'{plan.name}: a chain of no products')
    rows, steps = members[0][0][0].shape
    columns = members[0][1][0].shape[1]
    for a, b in members:
        if any(t.shape != (rows, steps) for t in a) or any(
                t.shape != (steps, columns) for t in b):
            raise ValueError(f'{plan.name}: the members of a chain are each '
                             f'[{rows}, {steps}] by [{steps}, {columns}]')
    n = rows * columns

    def fadd(x, y):
        return f32(np.asarray(x).astype(np.longdouble) + y)

    accs = [np.zeros(n) for _ in range(plan.count)]
    totals = [np.zeros(n) if plan.restarted(p) else None
              for p in range(plan.count)]
    # Member by member, each member's products in the plan's order; or term
    # by term, each product over every member (`TermPlan.across`).
    if plan.across == 'term':
        order = [(step, member) for step in plan.steps()
                 for member in members]
    else:
        order = [(step, member) for member in members
                 for step in plan.steps()]
    for block in range(-(-steps // depth)):
        k0, k1 = block * depth, min(steps, (block + 1) * depth)
        for (_, (i, j), partial), (a, b) in order:
            products = (a[i][:, None, k0:k1]
                        * b[j][k0:k1, :].T[None, :, :]).reshape(n, -1)
            accs[partial] = mma(accs[partial], products, model, depth)
        for partial in range(plan.count):
            period = plan.restarted(partial)
            if period and (block + 1) % period == 0:
                totals[partial] = fadd(totals[partial], accs[partial])
                accs[partial] = np.zeros(n)
    values = [acc if total is None else fadd(total, acc)
              for acc, total in zip(accs, totals)]
    return f32(plan.close(fadd, values)).reshape(rows, columns)


def normwise(d, reference) -> float:
    """`d`'s error against `reference`, normwise: the Frobenius norm of the
    difference over the reference's."""
    ref = np.asarray(reference, dtype=np.longdouble)
    err = np.asarray(d, dtype=np.longdouble) - ref
    return float(np.sqrt(np.sum(err * err) / np.sum(ref * ref)))


__all__ = ['MODELS', 'PVC_DEPTHS', 'VENDOR_MODELS', 'evaluate', 'f32', 'mma',
           'normwise']

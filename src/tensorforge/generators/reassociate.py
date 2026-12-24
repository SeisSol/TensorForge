# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The operator product ahead of the small product it feeds
(`Options.reassociate_products`).

yateto writes SeisSol's kernels with the per-element product first:

    T = X S          X 56x9 per element, S 9x9 per element (a star matrix)
    Q (+)= A T       A the operator: 56x56, 24x56 for a face

which is ``Q (+)= (A X) S`` as well.  In the second order:

* the small product runs over the rows the operator has rather than the rows
  of X -- 24 behind a face matrix instead of 56, and behind the derivative's
  ``kDivMT`` only the rows of its box;
* the operator products of one step all read the same X, the element's data,
  where in the first each reads a T of its own -- which is what lets a kernel
  share the operand between them.

The number of products is the same, and where S is square so is the
operator's work: ``A`` is multiplied with a matrix of as many columns either
way.  Elsewhere it is not.  A neighbor's face trace may be stated as
``fP (rT I)``, I the element's data, and ``(fP rT) I`` multiplies two
operators of 21 and 56 columns in every element where the data has 9.  The
order with fewer multiplications stays (`_needs_more`).

Taken where it is a plain matrix product on both sides -- two operands, the
contraction over the inner axis, no permutation -- T a temporary that one
later product reads and nothing else touches, and only where the small
product does not grow: the operator has no more rows in its box than X has.
That last condition also keeps a chain from being taken twice the wrong way
round: behind a face matrix, ``rDivM (U S)`` would become ``(rDivM U) S``,
the small product back on 56 rows.

Each of the two new products runs under the guard of the one it stands in for
(`OperationDescription.condition`), and a pair is taken only where the later
one's guard contains the earlier one's: in an element the earlier one leaves
out, what the later one reads of T is another definition's.

And only where T holds all that the two new ones run over.  ``T = X S`` may be
written over a window, or T be stored in part, and the second product then
reads zeros in the rest: ``T1 = D T`` of the first 32 rows of ``T = D Z`` is
not ``(D D) Z``, whose sum runs over all of them.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor

from .descriptions import MultilinearDescr

#: ``C[i, j] = sum_k L[i, k] R[k, j]`` in the descriptions' notation.
MATMUL = [[0, -1], [-1, 1]]
IDENTITY = [[0, 1], [0, 1]]


def _is_matmul(d) -> bool:
    return (isinstance(d, MultilinearDescr) and len(d.ops) == 2
            and [list(t) for t in d.target] == MATMUL
            and [list(p) for p in d.permute] == IDENTITY
            and d.add_dims in (None, [0, 1])
            and len(d.dest.tensor.shape) == 2
            and all(len(o.tensor.shape) == 2 for o in d.ops)
            and not d.dest.sliced and not any(o.sliced for o in d.ops))


def _touches(d, tensor) -> bool:
    reads = getattr(d, 'reads', None)
    writes = getattr(d, 'writes', None)
    if reads is None or writes is None:
        # Something that does not say what it touches touches everything.
        return True
    w = writes()
    return (any(getattr(r, 'tensor', r) is tensor for r in (reads() or ()))
            or (w is not None and getattr(w, 'tensor', w) is tensor))


def _writes(d, tensor) -> bool:
    writes = getattr(d, 'writes', None)
    if writes is None:
        return True
    w = writes()
    return w is not None and getattr(w, 'tensor', w) is tensor


def _same_view(a: SubTensor, b: SubTensor) -> bool:
    """Whether two views of one tensor cover the same box at the same
    offset."""
    return (list(a.bbox.lower()) == list(b.bbox.lower())
            and list(a.bbox.upper()) == list(b.bbox.upper())
            and list(getattr(a, 'offset', None) or [])
            == list(getattr(b, 'offset', None) or []))


def _rows(view: SubTensor):
    box = view.bbox
    return box.lower()[0], box.upper()[0]


def _columns(view: SubTensor):
    box = view.bbox
    return box.lower()[1], box.upper()[1]


def _common(one, other) -> Tuple[int, int]:
    lo, hi = max(one[0], other[0]), min(one[1], other[1])
    return lo, max(lo, hi)


def _holds(held, one, other) -> bool:
    """Whether what the ranges `one` and `other` have in common lies in the
    range `held`."""
    lo, hi = _common(one, other)
    return lo == hi or (held[0] <= lo and hi <= held[1])


def _guard(d) -> set:
    """The literals `d` runs under, all of which have to hold."""
    return {literal.key() for literal in (d.condition or ())}


def _numbers(view: SubTensor, rows, columns) -> np.ndarray:
    """The cells of `view` among `rows` and `columns` that may hold a number:
    all but the zeros its tensor is known to have (`nonzero_pattern`)."""
    pattern = view.tensor.nonzero_pattern
    sizes = rows[1] - rows[0], columns[1] - columns[0]
    mask = getattr(pattern, 'mask', None)
    if mask is not None:
        return mask[slice(*rows), slice(*columns)]
    if view.tensor.is_dense():
        return np.ones(sizes, dtype=bool)
    return np.array([pattern.is_nz((i, j)) for i in range(*rows)
                     for j in range(*columns)], dtype=bool).reshape(sizes)


def _work(left: np.ndarray, right: np.ndarray) -> int:
    """The multiplications of a product: each number in a column of `left`
    with each in the same row of `right`."""
    return int(left.sum(axis=0) @ right.sum(axis=1))


def _needs_more(first, second) -> bool:
    """Whether ``(A X) S`` has more multiplications than ``A (X S)``: by the
    boxes of the operands and the zeros they are known to have, T and what
    comes in its place counted in full.

    What a lane executes is another count, and not known here: the rows of
    one round of the lanes take the time of one, and a path that reads whole
    columns multiplies their zeros, too."""
    (x, s), t = first.ops, first.dest
    a, d = second.ops[0], second.dest

    def full(rows, columns):
        return np.ones((rows[1] - rows[0], columns[1] - columns[0]),
                       dtype=bool)
    inner = _common(_columns(x), _rows(s))
    out = _common(_rows(a), _rows(d))
    steps = _common(_columns(a), _rows(t))
    given = (_work(_numbers(x, _common(_rows(x), _rows(t)), inner),
                   _numbers(s, inner, _common(_columns(s), _columns(t))))
             + _work(_numbers(a, out, steps),
                     full(steps, _common(_columns(t), _columns(d)))))
    steps = _common(_columns(a), _rows(x))
    rewritten = (_work(_numbers(a, _rows(a), steps),
                       _numbers(x, steps, _columns(x)))
                 + _work(full(out, inner),
                         _numbers(s, inner,
                                  _common(_columns(s), _columns(d)))))
    return rewritten > given


def _pair(descrs: Sequence, i: int) -> Optional[int]:
    """The index of the product the product at `i` feeds, where the two may
    be reassociated."""
    first = descrs[i]
    if not _is_matmul(first) or first.add or not first.dest.tensor.is_tmp:
        return None
    t = first.dest.tensor
    users = [j for j in range(i + 1, len(descrs)) if _touches(descrs[j], t)]
    if len(users) != 1:
        return None
    j = users[0]
    second = descrs[j]
    if (not _is_matmul(second) or second.ops[1].tensor is not t
            or second.ops[0].tensor is t or second.dest.tensor is t):
        return None
    if not _guard(first) <= _guard(second):
        return None
    # What the second reads of T is what the first wrote, no more and no
    # less: a temporary written narrower than it is read back holds zeros
    # (or another writer's numbers) in the rest, which ``(A X) S`` would
    # replace by products.  `temp_partial_write` writes six of twelve columns.
    if not _same_view(first.dest, second.ops[1]):
        return None
    x, s = first.ops
    a = second.ops[0]
    # Nor may T hold less than the two products run over: what its window, the
    # box or the cells it is stored by leave out is zero to the second one.
    # ``A X`` would sum over the rows of X left out, ``U S`` fill the columns.
    if not (t.is_dense()
            and _holds(_rows(first.dest), _rows(x), _columns(a))
            and _holds(_columns(first.dest), _columns(s),
                       _columns(second.dest))):
        return None
    if any(_writes(descrs[k], v.tensor) for k in range(i + 1, j)
           for v in (x, s, a)):
        return None
    # The small product must not grow: rows of A's box against rows of X's.
    a_lo, a_hi = _rows(a)
    x_lo, x_hi = _rows(x)
    if a_hi - a_lo > x_hi - x_lo:
        return None
    if _needs_more(first, second):
        return None
    return j


def _temporary(like: Tensor, rows: int, cols: int, box: BoundingBox,
               alias: str) -> Tensor:
    return Tensor([rows, cols], like.addressing, box, alias=alias,
                  is_tmp=True, datatype=like.datatype,
                  alignment=like.alignment, residence=like.residence)


def reassociate(descrs: Sequence) -> List:
    """`descrs` with every reassociable pair rewritten, in place of the two
    it replaces; the rest as it was."""
    out = list(descrs)
    for i in range(len(out)):
        j = _pair(out, i)
        if j is None:
            continue
        first, second = out[i], out[j]
        x, s = first.ops
        a = second.ops[0]
        t = first.dest.tensor
        a_lo, a_hi = _rows(a)
        x_box = x.bbox
        box = BoundingBox([a_lo, x_box.lower()[1]], [a_hi, x_box.upper()[1]])
        u = _temporary(t, a.tensor.shape[0], x.tensor.shape[1], box,
                       f'{t.alias}_ax')
        out[i] = MultilinearDescr(dest=SubTensor(u),
                                  ops=[SubTensor(a.tensor, a.bbox, a.offset),
                                       SubTensor(x.tensor, x.bbox, x.offset)],
                                  target=[list(r) for r in MATMUL],
                                  permute=[list(r) for r in IDENTITY],
                                  add=False)
        out[j] = MultilinearDescr(dest=second.dest,
                                  ops=[SubTensor(u),
                                       SubTensor(s.tensor, s.bbox, s.offset)],
                                  target=[list(r) for r in MATMUL],
                                  permute=[list(r) for r in IDENTITY],
                                  add=(list(second.add_dims)
                                       if second.add_dims is not None
                                       else second.add))
        out[i].condition = first.condition
        out[j].condition = second.condition
    return out

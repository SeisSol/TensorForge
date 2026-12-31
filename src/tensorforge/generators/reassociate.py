# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The operator product ahead of the small product it feeds
(`Options.reassociate_products`), and behind it (`fewest`).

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

The other way round, a small product behind its operator,

    T = A X          A the operator: 56x21, lifting a face
    Q (+)= T S       S 9x15 per element

runs ahead of it as ``Q (+)= A (X S)``, over X's rows rather than the
operator's.  With S wider than X, as a viscoelastic flux's, the operator then
multiplies more columns -- in the multi-element slot form no more work, each
lane having its column either way, where the shuffles of the small product are
what a kernel spends its time on.  That form's lists are searched for the
order that takes the fewest (`fewest`), pairs exchanged in both directions.
"""

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor

from tensorforge.plan.descriptions import MultilinearDescr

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
    if reads is None:
        # Something that does not say what it touches touches everything.
        return True
    return (any(getattr(r, 'tensor', r) is tensor for r in (reads() or ()))
            or _writes(d, tensor))


def _writes(d, tensor) -> bool:
    """Whether `d` writes `tensor`, or an operation in it does."""
    operations = getattr(d, 'operations', None)
    if operations is None:
        return True
    written = [op.writes() for op in operations()]
    return any(getattr(w, 'tensor', w) is tensor for w in written
               if w is not None)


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


def _reader(descrs: Sequence, i: int, side: int) -> Optional[int]:
    """The index of the product that takes as its operand `side` what the
    product at `i` writes, where nothing keeps the two from being exchanged
    but what T leaves out of either: T a temporary only the two touch, and
    none of their operands written in between."""
    first = descrs[i]
    if not _is_matmul(first) or first.add or not first.dest.tensor.is_tmp:
        return None
    t = first.dest.tensor
    users = [j for j in range(i + 1, len(descrs)) if _touches(descrs[j], t)]
    if len(users) != 1:
        return None
    j = users[0]
    second = descrs[j]
    if (not _is_matmul(second) or second.ops[side].tensor is not t
            or second.ops[1 - side].tensor is t or second.dest.tensor is t):
        return None
    if not _guard(first) <= _guard(second):
        return None
    # What the second reads of T is what the first wrote, no more and no
    # less: a temporary written narrower than it is read back holds zeros
    # (or another writer's numbers) in the rest, which ``(A X) S`` would
    # replace by products.  `temp_partial_write` writes six of twelve columns.
    if not t.is_dense() or not _same_view(first.dest, second.ops[side]):
        return None
    if any(_writes(descrs[k], v.tensor) for k in range(i + 1, j)
           for v in (*first.ops, second.ops[1 - side])):
        return None
    return j


def _span(ends: Tuple[int, int]) -> int:
    return ends[1] - ends[0]


def _pair(descrs: Sequence, i: int) -> Optional[int]:
    """The index of the product the product at `i` feeds, where the two may
    be reassociated: ``A (X S)`` as ``(A X) S``."""
    j = _reader(descrs, i, 1)
    if j is None:
        return None
    first, second = descrs[i], descrs[j]
    x, s = first.ops
    a = second.ops[0]
    # Nor may T hold less than the two products run over: what its window, the
    # box or the cells it is stored by leave out is zero to the second one.
    # ``A X`` would sum over the rows of X left out, ``U S`` fill the columns.
    if not (_holds(_rows(first.dest), _rows(x), _columns(a))
            and _holds(_columns(first.dest), _columns(s),
                       _columns(second.dest))):
        return None
    # The small product must not grow: rows of A's box against rows of X's.
    if _span(_rows(a)) > _span(_rows(x)) or _needs_more(first, second):
        return None
    return j


def _pair_behind(descrs: Sequence, i: int) -> Optional[int]:
    """The index of the product the product at `i` feeds, where the two may
    be reassociated the other way, ``(A X) S`` as ``A (X S)``, and the small
    product runs over fewer rows so."""
    j = _reader(descrs, i, 0)
    if j is None:
        return None
    first, second = descrs[i], descrs[j]
    a, x = first.ops
    s = second.ops[1]
    # As above: ``X S`` would sum over the columns of X that T leaves out,
    # ``A U`` fill its rows.
    if not (_holds(_columns(first.dest), _columns(x), _rows(s))
            and _holds(_rows(first.dest), _rows(a), _rows(second.dest))):
        return None
    return j if _span(_rows(x)) < _span(_rows(a)) else None


def _temporary(like: Tensor, rows: int, cols: int, box: BoundingBox,
               alias: str) -> Tensor:
    return Tensor([rows, cols], like.addressing, box, alias=alias,
                  is_tmp=True, datatype=like.datatype,
                  alignment=like.alignment, residence=like.residence)


def _exchanged(descrs: Sequence, i: int, j: int, side: int = 1) -> List:
    """`descrs` with the pair of `i` and `j` rewritten, T the operand `side`
    of the second: ``U = A X``, ``Q = U S`` for `_pair`'s, ``U = X S``,
    ``Q = A U`` for `_pair_behind`'s."""
    out = list(descrs)
    first, second = out[i], out[j]
    t = first.dest.tensor

    def view(o):
        return SubTensor(o.tensor, o.bbox, o.offset)

    def product(dest, ops, add):
        return MultilinearDescr(dest=dest, ops=ops,
                                target=[list(r) for r in MATMUL],
                                permute=[list(r) for r in IDENTITY], add=add)
    if side:
        left, right = second.ops[0], first.ops[0]
        rest, alias = first.ops[1], f'{t.alias}_ax'
    else:
        left, right = first.ops[1], second.ops[1]
        rest, alias = first.ops[0], f'{t.alias}_xs'
    rows, columns = _rows(left), _columns(right)
    u = _temporary(t, left.tensor.shape[0], right.tensor.shape[1],
                   BoundingBox([rows[0], columns[0]], [rows[1], columns[1]]),
                   alias)
    out[i] = product(SubTensor(u), [view(left), view(right)], False)
    out[j] = product(second.dest, [SubTensor(u), view(rest)] if side
                     else [view(rest), SubTensor(u)],
                     list(second.add_dims) if second.add_dims is not None
                     else second.add)
    out[i].condition = first.condition
    out[j].condition = second.condition
    return out


def reassociate(descrs: Sequence) -> List:
    """`descrs` with every reassociable pair rewritten, in place of the two
    it replaces; the rest as it was."""
    out = list(descrs)
    for i in range(len(out)):
        j = _pair(out, i)
        if j is not None:
            out = _exchanged(out, i, j)
    return out


def fewest(descrs: Sequence,
           count: Callable[[Sequence], Optional[int]]) -> List:
    """`descrs` with pairs exchanged, in either direction, as long as `count`
    of the list falls -- None for a list it has no number for, `descrs`
    itself among them: that stays as it is.  Not asked where there is no
    pair."""
    out, least, fewer = list(descrs), None, True
    while fewer:
        fewer = False
        for i in range(len(out)):
            for side, pair in ((1, _pair), (0, _pair_behind)):
                j = pair(out, i)
                if j is None:
                    continue
                if least is None:
                    least = count(out)
                if least is None:
                    return out
                other = _exchanged(out, i, j, side)
                n = count(other)
                if n is not None and n < least:
                    out, least, fewer = other, n, True
    return out

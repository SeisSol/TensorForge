# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""One order for the terms of a sum, whichever a description states.

The corrected field of an element that the next orders are made of is what it
was and the faces' contributions, `F = Q + A0 X0 + A1 X1 + ...`.  A frontend
has several ways to say so: `Q` first or behind the products; these gathered in
an intermediate that is copied, or added to `Q` where the element has it, if
the kernel assigns that further on; or a field that takes one more term once
others have read it, and is copied then.  The forms over several elements take
one of them: what the sum starts from, then its products, and every value
written before anything reads it (`reading.classify`).  What is stated another
way is brought to it here, as far as nothing between the terms reads or writes
what they are moved past; else it stays, and `classify` says what it is.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Sequence

from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.plan.element_group.model import (
    Kind, Product, _covers, _range, condition, unstored)


def _reads(product: Product, tensor) -> bool:
    return any(sub.tensor is tensor for sub in product.operands)


def _touches(product: Product, tensor) -> bool:
    return product.dest.tensor is tensor or _reads(product, tensor)


def _bare(copied: Product) -> bool:
    """Whether a copy is one of every element, at the columns it reads."""
    return not copied.when and not copied.shift


def _inside(view, window) -> bool:
    """Whether the rows and columns of `view` are among those of `window`."""
    return all(_covers(_range(window, axis), _range(view, axis))
               for axis in (0, 1))


def _next(products, start, tensor) -> int:
    """The place of the first product from `start` on that reads or writes
    `tensor`, or behind the last one."""
    return next((n for n in range(start, len(products))
                 if _touches(products[n], tensor)), len(products))


def _into(product: Product, before, tensor) -> Product:
    """`product` with its result in `tensor` where that was `before`."""
    if product.dest.tensor is not before:
        return product
    return dataclasses.replace(product, dest=SubTensor(
        tensor, product.dest.bbox))


def _copied_first(products: List[Product], begin: int, place: int) -> None:
    """The copy at `place` moved to `begin`, and what the products from there
    to it add to its source added to its result instead."""
    copied = products[place]
    source, dest = copied.first.tensor, copied.dest.tensor
    products[begin:place + 1] = [copied] + [
        _into(p, source, dest) for p in products[begin:place]]


def formed_in_the_result(products: Sequence[Product]) -> List[Product]:
    """`products` with a sum that is formed in a tensor of the element's,
    copied into an intermediate and lost -- `Q += A X; F = Q; ...; Q = ...`,
    `Q` assigned as a whole before anything else reads it -- formed in the
    intermediate: `F = Q; F += A X`.  So yateto saves a temporary."""
    out = list(products)
    for n, copied in enumerate(products):
        held, dest = copied.first.tensor, copied.dest.tensor
        if (copied.kind is not Kind.SCALE or copied.add
                or copied.second is not None or held.is_tmp
                or not dest.is_tmp or not _bare(copied)):
            continue
        written = [m for m in range(n) if out[m].dest.tensor is held]
        behind = _next(out, n + 1, held)
        if (not written or behind == len(out) or out[behind].add
                or _reads(out[behind], held)
                or not _inside(SubTensor(held), out[behind].dest)):
            continue
        between = out[written[0]:n]
        if (all(out[m].add and not out[m].shift
                and _inside(out[m].dest, copied.first) for m in written)
                and not any(_reads(p, held) or _touches(p, dest)
                            for p in between)):
            _copied_first(out, written[0], n)
    return out


def ended_in_memory(products: Sequence[Product]) -> List[Product]:
    """`products` with the terms that an order takes once it has been read,
    to be copied into a tensor of the element's then -- `F += A X; Q = F` --,
    taken by that tensor: `Q = F; Q += A X`."""
    out = list(products)
    for n, copied in enumerate(products):
        held, dest = copied.first.tensor, copied.dest.tensor
        if (copied.kind is not Kind.SCALE or copied.second is not None
                or not unstored(held) or dest.is_tmp or not _bare(copied)):
            continue
        read = next(m for m in range(n + 1) if _reads(out[m], held))
        late = [m for m in range(read, n) if out[m].dest.tensor is held]
        if (late and _next(out, n + 1, held) == len(out)
                and all(_inside(out[m].dest, copied.first) for m in late)
                and not any(_reads(p, held) or _touches(p, dest)
                            for p in out[late[0]:n])):
            _copied_first(out, late[0], n)
    return out


def _gathering(products, place) -> Optional[int]:
    """Where the sum begins that the copy at `place` hands to what is no
    intermediate, or None where it is no such copy."""
    copied = products[place]
    if (copied.kind is not Kind.SCALE or not copied.first.tensor.is_tmp
            or copied.dest.tensor.is_tmp or not _bare(copied)):
        return None
    return next((m for m in reversed(range(place))
                 if products[m].dest.tensor is copied.first.tensor
                 and not products[m].add), None)


def computed_by_each(products: Sequence[Product]) -> List[Product]:
    """`products` with what operators compute under a condition, for copies
    into tensors of the element's alone, computed by each of these: `D = R X;
    B = p D; C = q D` as `B = p R X; C = q R X`.  So a face is given its
    traces at several times, each a sum over the derivatives' traces.  Under a
    condition nothing holds these from one output to the next, and the rows an
    operator adds up for one are few in the bases that need it: a trace is
    some of the modes in the Bernstein basis."""
    out = list(products)
    for n, begun in enumerate(products):
        held = begun.dest.tensor
        if (not begun.when or begun.add or not held.is_tmp
                or begun.kind is not Kind.OPERATOR):
            continue
        end = next((m for m in range(n + 1, len(products))
                    if products[m].dest.tensor is held
                    and not products[m].add), len(products))
        terms = [m for m in range(n, end)
                 if products[m].dest.tensor is held]
        copies = [m for m in range(n, end) if _reads(products[m], held)]
        if copies and all(_is_term(products[m], begun) for m in terms) and all(
                _is_copy(products, m, terms) for m in copies):
            for m in copies:
                out[m] = _terms_of(products[m], [products[t] for t in terms])
    return [p for each in out for p in (
        each if isinstance(each, list) else [each])]


def _is_term(product: Product, begun: Product) -> bool:
    """Whether an operator computes `product` over all of what the one that
    `begun` the sum assigns, and by no number that a copy's would have to be
    multiplied by."""
    return (product.kind is Kind.OPERATOR and product.scalar is None
            and not product.shift
            and condition(product.when) == condition(begun.when)
            and _inside(product.dest, begun.dest)
            and _inside(begun.dest, product.dest))


def _is_copy(products, place: int, terms: Sequence[int]) -> bool:
    """Whether the product at `place`, which has their condition, copies all
    of the sum of those at `terms` into a tensor of the element's, with
    nothing in between that writes what they read."""
    copied, begun = products[place], products[terms[0]]
    return (copied.kind is Kind.SCALE and not copied.dest.tensor.is_tmp
            and terms[-1] < place
            and _inside(copied.first, begun.dest)
            and _inside(begun.dest, copied.first)
            and not any(_reads(products[t], p.dest.tensor) for t in terms
                        for p in products[t + 1:place]))


def _terms_of(copied: Product, terms: Sequence[Product]) -> List[Product]:
    """The sum of `terms` in the stead of the copy of it."""
    return [dataclasses.replace(
        term, descr=copied.descr, dest=copied.dest, scalar=copied.second,
        add=copied.add or n > 0, shift=copied.shift)
            for n, term in enumerate(terms)]


def begun_by_what_was(products: Sequence[Product]) -> List[Product]:
    """`products` with the other terms of a sum ahead of the products that an
    intermediate gathers for it: `T = A0 X0; T += A1 X1; F = Q; F += T` as
    `F = Q; T = A0 X0; ...`, and so `T = A0 X0; ...; F = T; F += Q`, where the
    first of the products leaves cells of `F`, which it cannot assign then."""
    out = list(products)
    n = 0
    while n < len(out):
        copied, place, begin = out[n], n, _gathering(out, n)
        n += 1
        if begin is None:
            continue
        dest = copied.dest.tensor
        ahead = [m for m in range(begin, place) if _touches(out[m], dest)]
        rest = [m for m in range(begin, place) if m not in ahead]
        if any(_waits(out[m], out[p]) for m in ahead for p in rest if p < m):
            continue
        out[begin:place] = [out[m] for m in ahead + rest]
        begin = _gathering(out, place)
        if (copied.add or _inside(copied.dest, out[begin].dest)
                or any(_touches(p, dest) for p in out[begin:place])):
            continue
        # The term that has all of them, from the copy's other side.
        base = _next(out, n, dest)
        if (base < len(out) and _starts(out[base], copied) and not any(
                _reads(out[base], p.dest.tensor) for p in out[begin:base])):
            term = out.pop(base)
            out[place] = dataclasses.replace(copied, add=True)
            out.insert(begin, dataclasses.replace(term, add=False))
            n += 1
    return out


def _starts(product: Product, copied: Product) -> bool:
    """Whether `product` adds, where `copied` assigns, what an element's
    tensor or an order holds."""
    return (product.kind is Kind.SCALE and product.add and _bare(product)
            and product.dest.tensor is copied.dest.tensor
            and not product.first.tensor.is_tmp
            and _inside(product.first, copied.first)
            and _inside(copied.first, product.first))


def _waits(product: Product, earlier: Product) -> bool:
    """Whether `product` cannot run ahead of `earlier`: it reads what that
    writes, or writes what that reads or writes."""
    return (_reads(product, earlier.dest.tensor)
            or _touches(earlier, product.dest.tensor))

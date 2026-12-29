# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Pseudo-IR: a body's emulated products against their term plans.

A `MATRIX_MAC` carries the plan it is a product of and the pair of terms it
multiplies (`plan.terms.TermPlan`, `IRBuilder.matrix_mac`).  `check_plans`
reads the plans back off a body: an accumulator that misses a product of its
plan, takes one twice or in another order, or multiplies a term in another
format than the plan's, is a finding.  The rest says which class of accuracy
a kernel's bodies are of (`plan.terms.ACCURACY`), and whether a product of
them splits its operands at all, which `Options.accuracy` is held against.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from tensorforge.plan.terms import (ACCURACY_CLASSES, TermPlan,
                                    product_accuracy)

from .core import Op, Stmt, Value


def _lists(body: Sequence[Stmt]) -> Iterator[Sequence[Stmt]]:
    """Every statement list of `body`: itself, and each region's body, at
    every depth."""
    yield body
    for s in body:
        for region in s.regions:
            yield from _lists(region.body)


def _ids(values) -> Tuple:
    return tuple(v.id if isinstance(v, Value) else ('c', repr(v))
                 for v in values)


def _chain(s: Stmt, produced: Dict[int, Tuple]) -> Tuple:
    """The accumulator `s` adds into: its C where the engine writes it in
    place -- with the columns of tensor memory D starts at -- or, where it
    returns D, the chain C belongs to: D of a product before it in the same
    list, or C itself -- a value, or a variable each product's D is written
    back into."""
    from .engines import fragments
    c = fragments(s)[2]
    if s.attr('in_place'):
        return ('in place', _ids(c), s.attr('d_column'))
    found = (produced.get(c[0].id) if len(c) == 1 and isinstance(c[0], Value)
             else None)
    key = found if found is not None else ('from', _ids(c))
    for d in s.target:
        produced[d.id] = key
    return key


def check_plans(body: Sequence[Stmt]) -> List[str]:
    """What a body's emulated products do that their plans do not say.

    Every `MATRIX_MAC` that carries a plan (`TermPlan`) is a term of it and
    adds into an accumulator (`_chain`); each accumulator of a statement
    list has to receive its partial's products (`TermPlan.sequence`) in the
    plan's order, in whole runs -- a step of the contraction after another
    -- each of one plan, and multiply its terms in the plan's formats.  A
    product dropped, taken twice or out of its order, a product into
    another partial's accumulator, or a term the engine reads in another
    format than the plan states, is a finding.  Per statement list: a
    product of a run is never apart from the others of its run in a body,
    the term-major paths interleaving accumulators but not lists."""
    findings: List[str] = []
    for stmts in _lists(body):
        produced: Dict[int, Tuple] = {}
        chains: Dict[Tuple, List] = {}
        order: List[Tuple] = []
        for s in stmts:
            if s.op != Op.MATRIX_MAC:
                continue
            plan_ = s.attr('plan')
            if plan_ is None:
                continue
            term = s.attr('term')
            key = _chain(s, produced)
            if not isinstance(plan_, TermPlan):
                findings.append(f'a matrix op carries {plan_!r} as its plan')
                continue
            if term not in plan_.products:
                findings.append(f'{plan_.name}: a product of the term '
                                f'{term!r}, which it does not have')
                continue
            types = s.attr('types') or ()
            if (len(types) == 4 and (types[0], types[1], types[3]) != (
                    plan_.a.element, plan_.b.element, plan_.accumulator)):
                findings.append(
                    f'{plan_.name}: {s.attr("engine")} multiplies '
                    f'{types[0].name} by {types[1].name} into '
                    f'{types[3].name}, where the plan has '
                    f'{plan_.a.element.name} by {plan_.b.element.name} into '
                    f'{plan_.accumulator.name}')
            if key not in chains:
                chains[key] = [plan_, []]
                order.append(key)
            elif chains[key][0] != plan_:
                findings.append(f'one accumulator takes the products of '
                                f'{chains[key][0].name} and {plan_.name}')
                continue
            chains[key][1].append(term)
        for key in order:
            plan_, terms = chains[key]
            partial = plan_.partial(plan_.products.index(terms[0]))
            want = plan_.sequence(partial)
            if plan_.across == 'term':
                # Term by term over the members (`TermPlan.across`): each
                # term a run of every member's product -- as many a run --
                # the runs in the plan's order.
                runs = []
                for term in terms:
                    if runs and runs[-1][0] == term:
                        runs[-1][1] += 1
                    else:
                        runs.append([term, 1])
                if len({count for _, count in runs}) == 1:
                    terms = [term for term, _ in runs]
            whole = len(terms) // len(want)
            if (len(terms) % len(want) or tuple(terms) != want * whole):
                got = ' '.join(f'({i},{j})' for i, j in terms)
                findings.append(
                    f'{plan_.name}: an accumulator of partial {partial} '
                    f'takes {got}, where its runs are '
                    + ' '.join(f'({i},{j})' for i, j in want))
    return findings


def body_accuracy(bodies: Sequence[Sequence[Stmt]], vendor: Optional[str]
                  ) -> Tuple[str, Optional[TermPlan]]:
    """The least accurate class of the matrix products of `bodies`
    (`product_accuracy` of each `MATRIX_MAC`'s plan), and the plan that sets
    it; FFMA's, and None, where they have no such product."""
    from .core import walk_stmts
    worst, by = 'ffma', None
    for body in bodies:
        for s in walk_stmts(tuple(body)):
            if s.op != Op.MATRIX_MAC:
                continue
            plan_ = s.attr('plan')
            level = product_accuracy(plan_, vendor)
            if (ACCURACY_CLASSES.index(level)
                    > ACCURACY_CLASSES.index(worst)):
                worst, by = level, plan_
    return worst, by


def body_split(bodies: Sequence[Sequence[Stmt]]) -> Optional[TermPlan]:
    """The plan of the first matrix product of `bodies` that splits its
    operands into terms -- a `MATRIX_MAC` with a plan -- or None where every
    one multiplies whole: what `Options.accuracy` `ffma-strict` refuses."""
    from .core import walk_stmts
    for body in bodies:
        for s in walk_stmts(tuple(body)):
            if s.op == Op.MATRIX_MAC and s.attr('plan') is not None:
                return s.attr('plan')
    return None


def body_better(bodies: Sequence[Sequence[Stmt]],
                vendor: Optional[str]) -> bool:
    """Whether a matrix product of `bodies` is of the better class
    (`product_accuracy`) -- the 6xBF16 tile of two accumulators restarted
    every block: what `Options.accuracy` `better` takes where the target
    builds it."""
    from .core import walk_stmts
    return any(product_accuracy(s.attr('plan'), vendor) == 'better'
               for body in bodies for s in walk_stmts(tuple(body))
               if s.op == Op.MATRIX_MAC)


__all__ = ['body_accuracy', 'body_better', 'body_split', 'check_plans']

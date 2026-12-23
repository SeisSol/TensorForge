# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: a sum's numbers are made ones its instructions hold.

An operator's nonzero written into the code is an operand of the multiply-add
that reads it, where the instruction holds the number (`Target.
holds_number`): any number in an FFMA, but in a DFMA only a double whose
lower half is zero, 21 significant bits.  Every other double is moved into
registers ahead of its use, a move a half: about 1.3 a use, since numbers
share halves.

What a row of an operator holds is often integers of a few bits but for one
factor -- the stiffness matrices of SeisSol's modal basis, whose rows are a
square root times integers.  Such a sum

    c1 x1 + c2 x2 + ... + cn xn + y,        ci = s zi

is formed with the integers, from nothing, and the factor is applied once, in
the addition of `y`:

    t = z1 x1 + z2 x2 + ... + zn xn,        s t + y

A sum no one factor serves is cut into the longest runs that have one, and
what is summed so far is multiplied by the quotient of two runs' factors
between them.

What it costs in accuracy: no number moves by more than `SLACK` of itself,
the order of the last digit it is stored with; the factor, and every quotient
between two runs, is one more rounding of the sum.

Asked of the statements of every list: a sum is a chain of `mul` and `fma` of
one number each, every link read by the next one alone (`_Sums.chains`).  A
sum takes a statement more for every link between two of its runs, and one
where no addition takes the factor: it is rewritten where each of them spares
more than `SPARED` numbers the instruction does not hold.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from .core import Op, Operand, ScalarType, Stmt, Value, walk_stmts
from .passes import _written, dce

#: The numbers the instruction does not hold that every statement more of a
#: sum has to spare, and more.  By count one would do: SeisSol's acoustic
#: corrector of order 6 in the modal basis took 2574 moves for 1927 such
#: uses on sm_100a, and 153 for the 114 this pass leaves.  But a move waits
#: for no result, and a statement more is a value more to hold.  Asked to
#: spare more than one, two, four or eight, 38 of SeisSol's kernels of order
#: 4 to 8 took 0.87 of the time without the pass on GB200, whichever it was
#: (geometric mean); the volume integral of order 8, which spills, 0.35 at
#: eight and 0.38 to 0.40 at fewer (Horizon 150340).
SPARED = 8

#: The most a number moves, of itself: eight units of 2^-53.  The numbers of
#: SeisSol's operators of order 4 to 8 that are integers times a factor are
#: given back to 5 of the 8, the premultiplied ones among them.
SLACK = 2.0 ** -50

#: The largest denominator of the quotient of two numbers of one sum.
DENOMINATOR = 100000

#: The most a number is of the smallest one of its sum, and the largest
#: common denominator of the sum's quotients: past it, what is found is the
#: digits of the numbers and no factor of theirs.
LARGEST = 10 ** 12


class Run(NamedTuple):
    """Numbers of a sum that are integers but for one factor, the integers as
    the doubles they are written with."""

    integers: Tuple[float, ...]
    factor: float


@lru_cache(maxsize=8192)
def common_factor(numbers: Tuple[float, ...]) -> Optional[Run]:
    """`numbers` as integers without a common divisor times one factor, each
    given back to `SLACK` of itself, or None."""
    pivot = min(numbers, key=abs)
    quotients: List[Fraction] = []
    # The smallest number's integer: its quotient is one, so no divisor is
    # common to all of them.
    common = 1
    for n in numbers:
        if abs(n) > LARGEST * abs(pivot):
            return None
        q = Fraction(n / pivot).limit_denominator(DENOMINATOR)
        common = math.lcm(common, q.denominator)
        if common > LARGEST:
            return None
        quotients.append(q)
    integers = tuple(float(q * common) for q in quotients)
    # The factor of the largest number: a quotient of two doubles, rounded
    # once.
    at = max(range(len(numbers)), key=lambda i: abs(numbers[i]))
    factor = numbers[at] / integers[at]
    if any(abs(Fraction(factor) * Fraction(z) - Fraction(n)) > SLACK * abs(n)
           for n, z in zip(numbers, integers)):
        return None
    return Run(integers, factor)


def runs(numbers: Tuple[float, ...],
         holds: Callable[[float], bool]) -> Optional[List[Run]]:
    """`numbers`, in their order, cut into the longest runs of integers the
    instruction holds times one factor, or None where it does not hold the
    integer of a number alone, one."""
    def run(first: int, last: int) -> Optional[Run]:
        got = common_factor(numbers[first:last])
        return got if got and all(map(holds, got.integers)) else None

    found: List[Run] = []
    at, end = 0, len(numbers)
    while at < end:
        got = run(at, end)
        if got is None:
            # The longest that is one: up to `low`, and none up to `high`.
            low, high = at + 1, end
            got = run(at, low)
            if got is None:
                return None
            while high - low > 1:
                half = (low + high) // 2
                part = run(at, half)
                if part is None:
                    high = half
                else:
                    low, got = half, part
        found.append(got)
        at += len(got.integers)
    return found


class Term(NamedTuple):
    """A `mul` or `fma` of one number: the statement, the number, the place
    the number has among its operands, and what the product is added to."""

    stmt: Stmt
    number: float
    place: int
    base: Optional[Operand]


def scale_sums(body: Tuple[Stmt, ...], scratch, *, holds,
               report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with its sums' numbers made ones the instruction holds (see the
    module).  `holds(datatype, number)` says which those are
    (`Target.holds_number`), `scratch` makes the builder the constants and
    the values added are built with (`IRBuilder.scratch`)."""
    sums = _Sums(body, scratch, holds)
    out = sums.list(tuple(body))
    if not sums.scaled:
        return body
    if report is not None:
        report.append(f'numbers: {sums.scaled} sums scaled, {sums.gone} '
                      f'numbers the instruction does not hold gone for '
                      f'{sums.added} statements, {sums.left} left')
    # The numbers of before, which nothing reads any more.
    return dce(out)


class _Sums:

    def __init__(self, body: Tuple[Stmt, ...], scratch, holds):
        self.scratch = scratch
        self._holds = holds
        #: The numbers the body's constants hold, by their values' ids.
        self.numbers: Dict[int, object] = {}
        #: How often each value is read.
        self.reads: Counter = Counter()
        #: The values the body writes in place: one read further down than
        #: it was may be another number there.
        self.written: Set[int] = set()
        for s in walk_stmts(body):
            if s.op == Op.CONST and s.target:
                self.numbers[s.target[0].id] = s.attr('value')
            self.reads.update(v.id for v in s.operands())
            self.written.update(_written(s.accesses))
        #: How many sums are scaled, how many of the numbers the instruction
        #: does not hold went with it and how many the scaled sums keep, and
        #: the statements added.
        self.scaled = self.gone = self.left = self.added = 0

    def list(self, stmts: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        plan = self.plan(stmts)
        out: List[Stmt] = []
        for s in stmts:
            if s.regions:
                s = replace(s, regions=tuple(
                    replace(r, body=self.list(tuple(r.body)))
                    for r in s.regions))
            out.extend(plan.get(id(s), (s,)))
        return tuple(out)

    # -- the sums of a list ------------------------------------------------ #

    def number(self, x: Operand) -> Optional[float]:
        """The number `x` is, where it is one a sum is scaled by."""
        if isinstance(x, Value):
            x = self.numbers.get(x.id)
        if (isinstance(x, bool) or not isinstance(x, (int, float))
                or not math.isfinite(x) or x == 0):
            return None
        return float(x)

    @staticmethod
    def plain(s: Stmt) -> bool:
        """Whether `s` computes one number of its operands and no more, in
        every lane that reaches it."""
        return (len(s.target) == 1 and s.pure and s.predicate is None
                and not s.has_side_effects and not s.accesses
                and isinstance(s.target[0].type, ScalarType)
                and not s.target[0].type.is_vector)

    def term(self, s: Stmt) -> Optional[Term]:
        if s.op not in ('mul', 'fma') or not self.plain(s):
            return None
        first, second = (self.number(x) for x in s.args[:2])
        if (first is None) == (second is None):
            return None
        base = s.args[2] if s.op == 'fma' else None
        if isinstance(base, Value) and base.id in self.written:
            # Read where the sum begins, and it would be where it ends.
            return None
        if first is not None:
            return Term(s, first, 0, base)
        return Term(s, second, 1, base)

    def chains(self, stmts: Tuple[Stmt, ...]) -> List[List[Term]]:
        """The sums of the list: terms, each added to by the next alone."""
        terms: Dict[int, Term] = {}
        chains: Dict[int, List[Term]] = {}      # by the last link's value
        for s in stmts:
            t = self.term(s)
            if t is None:
                continue
            chain: List[Term] = []
            base = t.base.id if isinstance(t.base, Value) else None
            if (base in chains and self.reads[base] == 1
                    and not terms[base].stmt.attr('escapes')):
                chain = chains.pop(base)
            chain.append(t)
            terms[s.target[0].id] = t
            chains[s.target[0].id] = chain
        return list(chains.values())

    # -- one sum ----------------------------------------------------------- #

    def plan(self, stmts: Tuple[Stmt, ...]) -> Dict[int, Tuple[Stmt, ...]]:
        """What stands in the place of the statements of the list that a
        scaled sum changes, by their identity."""
        plan: Dict[int, Tuple[Stmt, ...]] = {}
        chains = [c for c in self.chains(stmts) if len(c) > 1]
        if not chains:
            return plan
        reader = {v.id: s for s in stmts for v in s.operands()}
        for chain in chains:
            last = chain[-1].stmt
            total = None
            if (chain[0].base is None and not last.attr('escapes')
                    and self.reads[last.target[0].id] == 1):
                total = reader.get(last.target[0].id)
                if (total is not None
                        and (total.op != 'add' or id(total) in plan
                             or not self.plain(total))):
                    total = None
            self.scale(chain, total, plan)
        return plan

    def scale(self, chain: List[Term], total: Optional[Stmt],
              plan: Dict[int, Tuple[Stmt, ...]]) -> None:
        """The sum of `chain` with numbers the instruction holds, where that
        pays (`SPARED`): into `plan`.  `total` is the addition that reads
        the sum, alone, and takes its factor."""
        last = chain[-1].stmt
        value = last.target[0]
        type_ = value.type

        def holds(number: float) -> bool:
            return self._holds(type_.base, number)

        numbers = tuple(t.number for t in chain)
        before = sum(not holds(n) for n in numbers)
        if not before:
            return
        found = runs(numbers, holds)
        if found is None:
            return
        links = [a.factor / b.factor for a, b in zip(found, found[1:])]
        factor = found[-1].factor
        after = sum(not holds(n) for n in (*links, factor))
        added = len(links) + (total is None)
        if before - after <= SPARED * added:
            return
        self.scaled += 1
        self.gone += before - after
        self.left += after
        self.added += added

        b = self.scratch()
        integers = [b.const(z, type_) for r in found for z in r.integers]
        scales = [b.const(n, type_) for n in (*links, factor)]
        #: The constants, each to stand ahead of the first that reads it.
        made = {s.target[0].id: s for s in b.finish()}

        def numbered(*stmts: Stmt) -> Tuple[Stmt, ...]:
            out: List[Stmt] = []
            for s in stmts:
                out.extend(made.pop(v.id) for v in s.operands()
                           if v.id in made)
                out.append(s)
            return tuple(out)

        # The sum, from nothing.  Its links are the values they were, but
        # for the last where a statement behind it makes what that was.
        begins = set()
        for r in found[:-1]:
            begins.add(len(r.integers) + max(begins, default=0))
        step = iter(scales)
        prior: Optional[Value] = None
        for i, (term, integer) in enumerate(zip(chain, integers)):
            s = term.stmt
            stands: Tuple[Stmt, ...] = ()
            if i in begins:
                scaled = self.like(b, value)
                stands = (self.arithmetic(last, 'mul', scaled, next(step),
                                          prior),)
                prior = scaled
            target = s.target[0]
            if s is last and total is None:
                target = self.like(b, value)
            product = ((integer, s.args[1]) if term.place == 0
                       else (s.args[0], integer))
            stands += (self.arithmetic(s, 'mul', target, *product)
                       if prior is None else
                       self.arithmetic(s, 'fma', target, *product, prior),)
            plan[id(s)] = numbered(*stands)
            prior = target
        scale = next(step)
        if total is not None:
            other = next(x for x in total.args if x is not value)
            fused = (('fused', True),) if last.attr('fused') else ()
            plan[id(total)] = numbered(replace(
                total, op='fma', args=(scale, prior, other),
                attrs=total.attrs + fused))
            return
        base = chain[0].base
        plan[id(last)] += numbered(
            self.arithmetic(last, 'mul', value, scale, prior) if base is None
            else self.arithmetic(last, 'fma', value, scale, prior, base))

    @staticmethod
    def like(b, value: Value) -> Value:
        """A new value of `value`'s kind."""
        return b.value(value.type, hint=value.hint,
                       uniform=value.uniformity, layout=value.layout)

    @staticmethod
    def arithmetic(s: Stmt, op: str, target: Value, *args: Operand) -> Stmt:
        """`s`, a link of the sum, as `op` of `args` into `target`.  Text
        that names the sum's value (`escapes`) names it where it is made,
        and a product alone is no fused operation."""
        drop = {'fused'} if op == 'mul' else set()
        if target is not s.target[0]:
            drop.add('escapes')
        return replace(s, op=op, target=(target,), args=args,
                       attrs=tuple(a for a in s.attrs if a[0] not in drop))

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Pseudo-IR: an emulated product as the matrix ops of its terms.

A matrix engine that multiplies in TF32 or BF16 still reaches F32 -- and,
with the integer kinds to come, F64 -- where the operands are taken apart
into terms whose sum is the operand (`split`), the terms are multiplied
pairwise on the engine, and the products are added up.  Which terms, which
of their products, in which order and into which accumulator is arithmetic
and not hardware, and until here every path wrote its own: NVIDIA's three
3xTF32 products as a literal, largest first; the AMD paths' six BF16 ones
from `split.products`, smallest first; Intel's from the same function
iterated the other way round; the asynchronous engines' from a function of
the stage.  Three orders, each stated where it was issued and nowhere else.

A `TermPlan` is that statement, once.  How each side is taken apart
(`Form`); the products, as `(A's term, B's term)` in the order they are
issued; which accumulator each adds into (`partials`), and how the partials
become D (`Epilogue`) -- one accumulator that is D, or several summed
behind the products (NVIDIA's chains below `CHAINS_MIN`, where each product
gets an accumulator of its own so that the next does not wait for it).  The
scaled sum of Ozaki's slices and the CRT of its residues are further
epilogues of the same shape, and further term kinds (`Kind`).

The products are `MATRIX_MAC`s of whatever engine the path issues on, each
carrying its plan and its term (`IRBuilder.matrix_mac`'s `plan`, `term`),
and an engine lowers them as it lowers any product: nothing here spells an
instruction.  Where the products interleave across accumulators -- term by
term over a step's tiles, which hides the latency of one HMMA behind the
others -- is the path's schedule and stays the path's (`TermPlan.steps`);
what each accumulator receives, and in what order, is the plan's, and
`check_plans` reads it back off a body: an accumulator that misses a
product of its plan, takes one twice or in another order, or multiplies a
term in another format than the plan's, is a finding.

What is not here is how a term comes about: the split at run time is each
target's routine, written as its registers want it, and the derived form an
operator is prepared in at generation is `common.matrix.forms`'.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import (Callable, Dict, Iterator, List, Optional, Sequence,
                    Tuple)

from tensorforge.common.basic_types import Datatype

from .core import Op, Stmt, Value


class Kind(Enum):
    """What a side's terms are.

    `FLOAT`: values of a narrower float format whose sum is the operand --
    TF32 halves, BF16 terms -- multiplied by the engine as such and added in
    the accumulator's format.  The integer slices of Ozaki's first scheme
    (a power-of-two scale a row or column) and the residues of its second
    (the CRT behind the products) are kinds of their own, and come with the
    epilogues that undo them."""

    FLOAT = 'float'


@dataclass(frozen=True)
class Form:
    """How one side of an emulated product reaches the engine: `count`
    terms of `kind`, each multiplied in `element` -- the engine's operand
    format, `Datatype.TF32` for a TF32 half although the register holds a
    float (`split.MANTISSA` keeps the difference)."""

    element: Datatype
    count: int = 1
    kind: Kind = Kind.FLOAT

    def __post_init__(self):
        if self.count < 1:
            raise ValueError(f'a side of {self.count} terms')

    @property
    def significand(self) -> int:
        """Significand bits a term carries (`split.MANTISSA`)."""
        from tensorforge.backend.instructions.compute import split
        return split.MANTISSA[self.element]

    @property
    def covered(self) -> int:
        """Significand bits the terms carry together (`split.covered`)."""
        from tensorforge.backend.instructions.compute import split
        return split.covered(self.significand, self.count)

    def __repr__(self):
        return f'{self.count}x{self.element.name}'


class Epilogue(Enum):
    """How a plan's partials become D.

    `NONE`: one partial, which is D.  `SUM`: the partials added behind the
    products -- the corrections first, the partials past the leading one in
    their order, then that sum onto the leading partial (`TermPlan.close`):
    the small ones meet before the large one rounds them off, which is the
    order NVIDIA's chains below `CHAINS_MIN` sum them in."""

    NONE = 'none'
    SUM = 'sum'


#: How a path issues a block's products over a chain's members
#: (`TermPlan.across`): member by member, or term by term.
ACROSS = ('member', 'term')


@dataclass(frozen=True)
class TermPlan:
    """An emulated product: D = A B as the products of A's and B's terms.

    `products` are `(A's term, B's term)`, in the order they are issued;
    `partials` the accumulator each adds into, 0 the leading one, one entry
    a product; `epilogue` how the partials become D; `accumulator` the
    format they hold.  `name` says which plan it is where a body is read.

    `restart`, one entry a partial where any is restarted: the blocks of K
    -- an instruction's K a block, all of a chain's members over it -- a
    partial lives before it is drained into a total of its own, F32 rounded
    to nearest, and starts again from nothing; 0 for one that lives over the
    whole contraction, which is every partial where `restart` is empty.  At
    the end a restarted partial is its total plus what it holds.  The
    drain is no product, and no part of a body `check_plans` reads: it is
    the path's (`reference.accumulation.evaluate` states it).

    `across`, how a path issues a block's products over a chain's members --
    the products one D adds up, a direction each in SeisSol's volume:
    `member`, member by member, each member's in the plan's order (every
    plan but one); `term`, term by term, each product over every member
    before the next (`bf16x6_block`, whose one partial must take every
    member's small products before any member's leading one).

    Frozen and hashable: a `MATRIX_MAC` carries it as an attribute
    (`IRBuilder.matrix_mac`'s `plan`), and the attributes of a statement are
    part of its identity to the passes."""

    name: str
    a: Form
    b: Form
    products: Tuple[Tuple[int, int], ...]
    partials: Tuple[int, ...]
    epilogue: Epilogue = Epilogue.NONE
    accumulator: Datatype = Datatype.F32
    restart: Tuple[int, ...] = ()
    across: str = 'member'

    def __post_init__(self):
        if self.across not in ACROSS:
            raise ValueError(f'{self.name}: products issued across a chain '
                             f'{ACROSS}, not {self.across!r}')
        self._check()
        if self.restart:
            if len(self.restart) != self.count:
                raise ValueError(f'{self.name}: a restart for '
                                 f'{len(self.restart)} partials of '
                                 f'{self.count}')
            if any(not isinstance(r, int) or isinstance(r, bool) or r < 0
                   for r in self.restart):
                raise ValueError(f'{self.name}: restart {self.restart}: '
                                 f'blocks of K, 0 for none')
            if not any(self.restart):
                # No partial restarted is no restart: one plan, one value.
                object.__setattr__(self, 'restart', ())

    def _check(self):
        if not self.products:
            raise ValueError(f'{self.name}: a plan of no products')
        if len(set(self.products)) != len(self.products):
            raise ValueError(f'{self.name}: a product issued twice')
        for i, j in self.products:
            if not (0 <= i < self.a.count and 0 <= j < self.b.count):
                raise ValueError(f'{self.name}: the product {(i, j)} of '
                                 f'{self.a!r} by {self.b!r}')
        if len(self.partials) != len(self.products):
            raise ValueError(f'{self.name}: {len(self.partials)} partials '
                             f'for {len(self.products)} products')
        if sorted(set(self.partials)) != list(range(self.count)):
            raise ValueError(f'{self.name}: partials {self.partials} are '
                             f'not 0 to {self.count - 1}, each taken')
        if (self.count == 1) != (self.epilogue is Epilogue.NONE):
            raise ValueError(f'{self.name}: {self.count} partial(s) under '
                             f'the epilogue {self.epilogue.value}')

    @property
    def count(self) -> int:
        """The partial accumulators the plan adds into."""
        return max(self.partials) + 1

    def term(self, index: int) -> Tuple[int, int]:
        """`(A's term, B's term)` of product `index`."""
        return self.products[index]

    def partial(self, index: int) -> int:
        """The accumulator product `index` adds into."""
        return self.partials[index]

    def sequence(self, partial: int) -> Tuple[Tuple[int, int], ...]:
        """The products accumulator `partial` receives, in their order: what
        `check_plans` holds each accumulator of a body to."""
        return tuple(t for t, p in zip(self.products, self.partials)
                     if p == partial)

    def restarted(self, partial: int) -> int:
        """The blocks of K partial `partial` lives between two drains
        (`restart`); 0 for one over the whole contraction."""
        return self.restart[partial] if self.restart else 0

    @property
    def period(self) -> int:
        """The longest a restarted partial lives, in blocks of K, 0 where
        none is restarted: what a plan's class is read by besides its name
        (`product_accuracy`)."""
        return max(self.restart, default=0)

    def steps(self) -> Iterator[Tuple[int, Tuple[int, int], int]]:
        """`(index, term, partial)` of every product, in the plan's order:
        for a path that interleaves the products of several accumulators,
        term by term over them, and issues each itself."""
        for index, (term, partial) in enumerate(zip(self.products,
                                                     self.partials)):
            yield index, term, partial

    def each(self) -> 'TermPlan':
        """The same products, each into an accumulator of its own and
        summed behind them (`Epilogue.SUM`): what NVIDIA's `mma.sync`
        issues where a step has too few independent chains to hide an
        HMMA's latency (`nvidia.CHAINS_MIN`).  A product of a restarted
        partial keeps its partial's restart in its own."""
        if self.count == len(self.products):
            return self
        return TermPlan(f'{self.name}/each', self.a, self.b, self.products,
                        tuple(range(len(self.products))), Epilogue.SUM,
                        self.accumulator,
                        tuple(self.restarted(p) for p in self.partials),
                        self.across)

    def issue(self, mac: Callable, a_terms: Sequence, b_terms: Sequence,
              accs: Sequence) -> List:
        """Every product of the plan, once, in its order, through `mac(a, b,
        c, term)`: A's term `a_terms[i]`, B's `b_terms[j]`, `c` the partial
        the product adds into (`accs[partial]`) and `term` its `(i, j)`.
        `mac` returns the new partial -- D, where the engine returns one --
        or None where it writes C in place.  Returns the partials."""
        accs = list(accs)
        if len(accs) != self.count:
            raise ValueError(f'{self.name}: {len(accs)} accumulators for '
                             f'{self.count} partials')
        for _, (i, j), p in self.steps():
            out = mac(a_terms[i], b_terms[j], accs[p], (i, j))
            if out is not None:
                accs[p] = out
        return accs

    def close(self, add: Callable, partials: Sequence):
        """D out of the partials, by the epilogue: the one partial under
        `NONE`; under `SUM` the corrections added in their order and that
        sum onto the leading partial, through `add(x, y)`."""
        partials = list(partials)
        if len(partials) != self.count:
            raise ValueError(f'{self.name}: {len(partials)} partials for '
                             f'{self.count}')
        if self.epilogue is Epilogue.NONE:
            return partials[0]
        correction = partials[1]
        for more in partials[2:]:
            correction = add(correction, more)
        return add(partials[0], correction)

    def __repr__(self):
        terms = ' '.join(f'({i},{j})' for i, j in self.products)
        if self.count == 1:
            where = 'one accumulator'
        else:
            where = (f'partials {"".join(str(p) for p in self.partials)}, '
                     f'{self.epilogue.value}')
        if self.restart:
            where += '; restart ' + ','.join(str(r) for r in self.restart)
        if self.across != 'member':
            where += f'; across the members by {self.across}'
        return (f'TermPlan({self.name}: {self.a!r} by {self.b!r} into '
                f'{self.accumulator.name}: {terms}; {where})')


def plan(name: str, a: Form, b: Form, *, keep: Optional[int] = None,
         order: str = 'smallest', major: str = 'a',
         accumulator: Datatype = Datatype.F32) -> TermPlan:
    """The plan of `a` by `b` whose products `split.products` prescribes --
    those above the accumulator's rounding (`keep`), in `order`, a tie
    broken by `major`'s term -- all into one accumulator.  `TermPlan.each`
    gives each its own."""
    from tensorforge.backend.instructions.compute import split
    pairs = split.products(max(a.count, b.count), keep,
                           counts=(a.count, b.count), order=order,
                           major=major)
    return TermPlan(name, a, b, pairs, (0,) * len(pairs), Epilogue.NONE,
                    accumulator)


#: An F32 operand as the 6xBF16 plans take it: three BF16 terms, each
#: rounded to nearest even and the remainder carried, whose sum is the value
#: (`split.terms`; `common.matrix.forms.BF16_TRIPLE` makes them).
BF16X3 = Form(Datatype.BF16, 3)


def bf16x6(order: str = 'smallest', major: str = 'a', accumulators: int = 1,
           restart: int = 0) -> TermPlan:
    """The 6xBF16 family: A and B in three BF16 terms each
    (`BF16X3`), the six products above F32's rounding (`split.products`),
    in `order`, a tie broken by `major`'s term.

    One accumulator (`6xbf16`): the six into D.  Two (`6xbf16/2`): the
    leading product, (0,0), into partial 0 and issued last -- so that where
    that partial is drained, the drain runs under the next block's other
    products -- and the other five into partial 1, the two added behind
    them (`Epilogue.SUM`).  `restart`: the blocks of K partial 0 lives
    between two drains (`TermPlan.restart`), 0 for all of K.  NVIDIA's
    engines truncate every sum they make, and it is the restart that puts
    the plan below FFMA's error there; DPAS rounds each step to nearest,
    and the second accumulator alone does it (`ACCURACY`).

    NVIDIA issues the products largest first (`order='largest'`), Intel
    smallest first with B's term breaking a tie (`major='b'`, the plan named
    `/b` as Intel's `3xtf32/b`), AMD's stacked scheme smallest first
    (`stacked.BF16X6`, this with the defaults)."""
    if accumulators not in (1, 2):
        raise ValueError(f'a 6xBF16 plan of one or two accumulators, not '
                         f'{accumulators!r}')
    if not isinstance(restart, int) or isinstance(restart, bool) \
            or restart < 0:
        raise ValueError(f'a restart of {restart!r}: blocks of K, 0 for none')
    name = ('6xbf16' + ('/2' if accumulators == 2 else '')
            + ('/b' if major == 'b' else ''))
    pairs = plan(name, BF16X3, BF16X3, order=order, major=major).products
    if accumulators == 1:
        return TermPlan(name, BF16X3, BF16X3, pairs, (0,) * len(pairs),
                        Epilogue.NONE, Datatype.F32,
                        (restart,) if restart else ())
    lead = (0, 0)
    products = tuple(t for t in pairs if t != lead) + (lead,)
    return TermPlan(name, BF16X3, BF16X3, products,
                    tuple(0 if t == lead else 1 for t in products),
                    Epilogue.SUM, Datatype.F32,
                    (restart, 0) if restart else ())


def bf16x6_block() -> TermPlan:
    """6xBF16 of one accumulator a block of K (`6xbf16/block`): the six
    products above F32's rounding into one partial that starts from
    nothing every block and is drained into its total -- F32 rounded to
    nearest -- every block (restart 1), issued term by term over a chain's
    members (`TermPlan.across`): the five below the leading one first, in
    `6xbf16/2`'s order, every member's, then every member's leading (0,0).
    A block's small products so add up at their own magnitude, and the
    leading ones then truncate their partial once (`reference.accumulation`'s
    tz2): on SeisSol's volume 1.03 to 1.12 of `6xbf16/2` drained every block
    from o6 to o12 -- but with more of a sign, relaxed's class (`ACCURACY`).
    Member by member, a member's small products
    would add into a partial holding the member before's leading one, at its
    scale: 1.1 to 2x the FFMA bar, which is why the order is the plan's."""
    pairs = plan('6xbf16/block', BF16X3, BF16X3, order='largest').products
    lead = (0, 0)
    products = tuple(t for t in pairs if t != lead) + (lead,)
    return TermPlan('6xbf16/block', BF16X3, BF16X3, products,
                    (0,) * len(products), Epilogue.NONE, Datatype.F32, (1,),
                    'term')


# --------------------------------------------------------------------------- #
# Reading the plans back off a body
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# How accurate a plan's products are
# --------------------------------------------------------------------------- #

#: The classes of a kernel's arithmetic, the most accurate first
#: (`Options.accuracy`, which asks for them and for `ffma-strict`:
#: `admits`): below FFMA's error (`better`: the 6xBF16 tile of two
#: accumulators restarted every block), FFMA's (`ffma`), 3xTF32's on NVIDIA
#: (`relaxed`).  Against the F64 reference, normwise, on SeisSol's volume;
#: the bar is TensorForge's own FFMA kernel at the order, 1.2e-7 at o4 to
#: 7.4e-7 at o16.  A kernel's normwise error is not the whole of it: on
#: NVIDIA it has a sign (`ACCURACY`).
ACCURACY_CLASSES = ('better', 'ffma', 'relaxed')

#: A plan's class by its name and the vendor whose engine adds its products
#: up (`product_accuracy`).  NVIDIA's engines (mma.sync, wgmma, tcgen05)
#: align an MMA's addends to the largest and truncate them two bits below
#: its ulp, the sum truncated to 24 bits (RZ): 3xTF32 there is 4.1x (o4) to
#: 9.4x (o14) FFMA's error -- 1.94e-6 at o8 against 3.08e-7, measured on
#: GH200 at o12 as modeled, 4.29e-6 -- and A's TF32 halves by B whole in
#: TF32 (`Options.matrix_tf32_operands`) about 2^-11 a product, worse.
#: Intel's DPAS adds in two interleaved chains, each step rounded to nearest:
#: 3xTF32 0.87x to 1.44x FFMA's error, 3.45e-7 and 5.13e-7 measured at o6
#: and o8.  AMD's stacked 6xBF16, 1e-7 measured on SeisSol's kernels.
#:
#: The 6xBF16 family (`bf16x6()`) -- a plan with a restarted partial by the
#: blocks of K it lives too (`TermPlan.period`, the key's third member) --
#: by the models of those engines (`reference.accumulation`'s tz2 and pvc)
#: on SeisSol's volume, o6 to o16, against FFMA's error at the order: on
#: NVIDIA one accumulator 4.4x to 7.2x; two, (0,0)'s restarted every block
#: 0.25x to 0.46x, every two 0.34x to 0.74x, every three 0.46x to 1.0x,
#: never 1.0x (o6) to 3.1x (o16).  On Intel one accumulator 0.88x to 1.53x
#: (o4 on), two 0.57x to 0.60x, restarted every block 0.23x to 0.42x, every
#: two 0.20x to 0.52x.  On the hardware: two accumulators restarted every
#: block 1.14e-7 at o8 on GH200, as modeled; on PVC 0.97e-7 and 1.03e-7 at
#: o6 and o8, and without the restart 1.4e-7 against 3xTF32's 6.4e-7 on a
#: dense 56 x 56 chain of eight.  One accumulator a block issued term by
#: term (`bf16x6_block`) on tz2 at physical magnitudes: 0.51, 0.40, 0.34
#: and 0.27 of the FFMA bar at o6, o8, o10 and o12 -- 1.03x to 1.12x two
#: accumulators drained every block.
#:
#: The norm is not the whole of NVIDIA's error.  Truncating toward zero,
#: the engines leave it a sign: along the result (beta, the error's part
#: along it) the tz2 model puts SeisSol's o8 bulk kernels at -2.6e-8 with
#: two accumulators drained every block, -6.4e-8 every two, -1e-7 every
#: three, -2.2e-7 never, -4.8e-8 one accumulator a block, and 3xTF32 far
#: past them -- where FFMA's rounding to nearest, and the same plans
#: rounded so, are at 0.  A sign adds up over a run's time steps: on
#: GB200 3xTF32 on the tensor cores failed SeisSol's verification (tpv16
#: and ttpv1 at o6, the receivers 30x to 170x ffma's distance from F64 at
#: o8; Horizon 136015), and two accumulators drained every block, a
#: kernel at 0.4 to 0.8 of FFMA's error, ran near ffma's distance at o8
#: but 40 times it in tpv16's rupture velocity at o6 (Horizon 135230,
#: 135913).  So better is that one plan alone, the least of the sign; the
#: rest of NVIDIA's are relaxed, and none is FFMA's (`Options.accuracy`).
#: Intel's DPAS and AMD's stacked scheme add rounding to nearest, as their
#: models (`reference.accumulation`'s pvc) and every measurement have it:
#: their classes stand.
ACCURACY: Dict[tuple, str] = {
    ('3xtf32', 'nvidia'): 'relaxed',
    ('2xtf32', 'nvidia'): 'relaxed',
    ('3xtf32/b', 'intel'): 'ffma',
    ('6xbf16', 'amd'): 'ffma',
    ('6xbf16', 'nvidia'): 'relaxed',
    ('6xbf16/2', 'nvidia'): 'relaxed',
    ('6xbf16/2', 'nvidia', 1): 'better',
    ('6xbf16/2', 'nvidia', 2): 'relaxed',
    ('6xbf16/2', 'nvidia', 3): 'relaxed',
    ('6xbf16/block', 'nvidia'): 'relaxed',
    ('6xbf16/block', 'nvidia', 1): 'relaxed',
    ('6xbf16/b', 'intel'): 'ffma',
    ('6xbf16/2/b', 'intel'): 'better',
    ('6xbf16/2/b', 'intel', 1): 'better',
    ('6xbf16/2/b', 'intel', 2): 'better',
}


def product_accuracy(plan: Optional[TermPlan], vendor: Optional[str]) -> str:
    """The class of a product computed by `plan` on `vendor`'s engine
    (`ACCURACY`): FFMA's for a product in full -- DFMA, DMMA, an MFMA on
    whole operands -- and a plan's own, one into an accumulator a product
    (`/each`) as its whole; `relaxed` for a plan the table does not name,
    whose rounding nobody measured.  A plan with a restarted partial by its
    period too (`TermPlan.period`): one the table does not name, `relaxed`
    as well."""
    if plan is None:
        return 'ffma'
    if plan.period:
        return _restarted_accuracy(plan, vendor)
    name = plan.name[:-len('/each')] if plan.name.endswith('/each') \
        else plan.name
    return ACCURACY.get((name, vendor), 'relaxed')


def _restarted_accuracy(plan: TermPlan, vendor: Optional[str]) -> str:
    """`product_accuracy` of a plan with a restarted partial: by its name
    (one an accumulator a product as its whole), the vendor and its
    period."""
    name = plan.name[:-len('/each')] if plan.name.endswith('/each') \
        else plan.name
    return ACCURACY.get((name, vendor, plan.period), 'relaxed')


def admits(asked: str, level: str, split: bool = False) -> bool:
    """Whether what `Options.accuracy` asks for admits arithmetic of class
    `level`, a split plan's where `split`: `relaxed` every class; `ffma`
    FFMA's and better; `better` the same -- it takes the better class where
    the target builds it (`element_group.accuracy_split`), FFMA's elsewhere;
    `ffma-strict` FFMA's and better but no split arithmetic, the products in
    the data's own precision."""
    if asked == 'ffma-strict':
        if split:
            return False
        asked = 'ffma'
    elif asked == 'better':
        asked = 'ffma'
    return ACCURACY_CLASSES.index(level) <= ACCURACY_CLASSES.index(asked)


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


__all__ = ['ACCURACY', 'ACCURACY_CLASSES', 'ACROSS', 'BF16X3', 'Epilogue',
           'Form', 'Kind', 'TermPlan', 'admits', 'bf16x6', 'bf16x6_block',
           'body_accuracy',
           'body_better', 'body_split', 'check_plans', 'plan',
           'product_accuracy']

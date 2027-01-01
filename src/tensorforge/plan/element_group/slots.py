# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The slot form of the FMA units (`Options.multi_element_fma` `slots`): a
lane one column of its element, the other columns of a mixing product brought
by shuffles that are planned at generation (`SlotMapping`, `plan_exchange`,
`slots_plan`), and what decides how its operands are read, its columns held
and its outputs written."""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (TYPE_CHECKING, Container, Dict, FrozenSet, List, Mapping,
                    NamedTuple, Optional, Sequence, Set, Tuple)

from tensorforge.common.basic_types import Datatype
from tensorforge.plan.element_group.lanes import (
    Lanes, blocked_output, copied_columns, copy_refusal, lane_elements,
    lane_literal_cap, lane_literals, lane_values, lanes_only, phase_refusal)
from tensorforge.plan.element_group.measured import FEW, MANY, SLOT_AHEAD
from tensorforge.plan.element_group.model import (
    Alike, Cones, GroupSection, Kind, Product, Range, condition,
    mixed_projections, operator_numbers, output_columns, _range, _union,
    slot_signature, unread, unstored, why_unread)
from tensorforge.plan.element_group.series import Series, series_of

if TYPE_CHECKING:
    from tensorforge.plan.element_group.tile import ElementGroup


#: The targets the slot form (`Options.multi_element_fma` `slots`) is written
#: for, whose shuffle takes its source lane a lane (the `shfl` relayout of
#: `pir.engines`, `tensorforge::gather`): CUDA on NVIDIA (`SHFL.IDX`) and
#: HIP on AMD (`ds_bpermute`, over the whole wave on CDNA's 64 lanes and in
#: a wave of 32).  The lead wraps over the target's wave (`slot_width`).
SLOT_TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'))

#: The most output rows the slot form takes by vendor, where
#: `Options.slot_rows` leaves it to the rule (`slot_rows`): on AMD o6's 56,
#: until a measurement says more.  Its code is a column's walk over every
#: nonzero of the operators, each FMA a dword of literal: SeisSol's o6
#: volume in F32 compiles to 24.3 kB for gfx90a, whose instruction cache is
#: 32 kB a pair of CUs, where o8's operators have 4.7 times the nonzeros
#: (8112 against 1708) -- past the cache of every AMD part, and unmeasured.
#: Elsewhere none.
SLOT_ROWS: Dict[str, int] = {'amd': 56}

#: The warps of a block of the slot form, each a group of its own elements:
#: the lanes prototype's four, 128 threads a block -- three blocks an SM
#: capped it at 168 registers
#: (`Options.min_blocks_per_sm`), 11-12 % faster at o6 F32 on GH200.
SLOT_WARPS = 4

#: The same by architecture, by prefix, where another count is the faster one.
#: GB200 takes a warp a block: over 267 kernels the form then takes 0.88, 0.90,
#: 0.90, 0.97, 0.98 and 0.99 of the time of four warps a block at 512, 1024,
#: 2048, 4096, 8192 and more elements (Horizon 157282); two warps lie between
#: them, eight take longer than four (157271).  An SM holds as many warps
#: either way.  A small launch's spread over the SMs one at a time -- 2048
#: elastic elements in blocks of twelve are one block for most of the 152 SMs
#: and two for some of them, whose elements the launch waits for -- and at a
#: large one the warps of a block no longer run in step.  So does GH200: over
#: 164 kernels 0.72, 0.79, 0.87, 0.99 and 1.00 of four warps' time at 512,
#: 1024, 2048, 4096 and more elements, two warps between them (Vista 1270699).
SLOT_WARPS_ARCH: Dict[str, int] = {'sm_100': 1, 'sm_90': 1}

#: Up to how many 32-bit words a lane holds by the plan's estimate
#: (`slot_registers`) a block has `SLOT_WARPS` warps on every architecture.
#: An SM runs 32 blocks at a time (`max_block_per_sm`): of one warp each they
#: take half of its 64 warps, and a body this light, 64 registers at most as
#: ptxas builds it, leaves room for more.  On GB200 the kernels of o2 and the
#: Taylor expansion at o3 took 1.1 to 1.9 times as long in blocks of one warp
#: from 8192 elements on, the heavier ones 0.97 (Horizon 157282); on GH200
#: such bodies 1.1 to 1.2 times as long at 4096 to 16384 elements (Vista
#: 1270699).
SLOT_LIGHT = 32


def slot_warps(context, elements: int, registers: int) -> int:
    """The warps of a block of the slot form on the context's target
    (`SLOT_WARPS_ARCH`, else `SLOT_WARPS`, and that where a lane holds no
    more than `SLOT_LIGHT` words, `registers` the plan's estimate), each of
    `elements` elements: two at least where that is one -- more columns than
    half the warp's lanes -- as a block's group is of several.  One on every
    architecture where whole lines are asked for (`Options.slot_lines` `on`):
    they are of a block that is a warp (`slot_areas`)."""
    model = str(context.target.hw.model)
    asked = (context.target.backend == 'cuda'
             and context.get_user_options().slot_lines == 'on')
    warps = next((count for arch, count in SLOT_WARPS_ARCH.items()
                  if model.startswith(arch)), 1 if asked else SLOT_WARPS)
    if registers <= SLOT_LIGHT:
        warps = SLOT_WARPS
    return max(warps, 2) if elements == 1 else warps


@dataclass(frozen=True)
class SlotMapping:
    """The slot form's lead (`Options.multi_element_fma` `slots`; the
    integration plan's step 5): a warp's `elements` elements and their
    `quantities` columns as one index over (element, quantity) items,
    wrapped over the warp's `width` lanes -- `lane = i mod width`, `slot =
    i div width` -- each slot of a lane a column of its element's operands.

    `items` says where each item is held: `(lane, slot, element,
    quantity)`.  Two families (the lanes prototypes', `split_mapping`,
    `wrapped_mapping`):

    * split, `lanes` lanes an element: an element on consecutive lanes,
      quantity `q` on lane `q mod lanes` of them at slot `q div lanes` --
      the order `(q div lanes, e, q mod lanes)`, the inner two padded to the
      warp.  As many lanes as quantities is one slot a lane, element-outer
      and unpadded: L9 for SeisSol's nine, three elements a warp, 27 of 32
      lanes.  One lane is a lane an element, its columns in its slots.
    * wrapped, `lanes` 0: `i = Qp e + q` (element-outer) or `i = E q + e`
      (element-fastest) over the quantities padded to `Qp`, wrapped -- seven
      elements fill 63 of 64 slots of two a lane.

    Pad or wrap is a family and its numbers (integration plan, part D 5);
    the fill rule takes one slot a lane on NVIDIA (`slots_plan`)."""

    name: str
    width: int
    elements: int
    quantities: int
    slots: int
    lanes: int
    items: Tuple[Tuple[int, int, int, int], ...]

    def item(self, lane: int, slot: int) -> Optional[Tuple[int, int]]:
        """The `(element, quantity)` at `slot` of `lane`, None where the slot
        holds none."""
        for at, s, element, quantity in self.items:
            if at == lane and s == slot:
                return element, quantity
        return None

    def place(self, element: int, quantity: int) -> Tuple[int, int]:
        """The `(lane, slot)` holding the item."""
        for lane, slot, e, q in self.items:
            if e == element and q == quantity:
                return lane, slot
        raise KeyError((element, quantity))

    @property
    def busy(self) -> int:
        """The lanes holding an item."""
        return len({lane for lane, _, _, _ in self.items})

    def one_element(self) -> bool:
        """Whether every lane's slots hold one element's columns: what a lane
        then binds as its element (`Trip.LANE_GROUP`)."""
        seen: Dict[int, int] = {}
        return all(seen.setdefault(lane, e) == e
                   for lane, _, e, _ in self.items)


def slot_width(context) -> int:
    """The lanes the slot form's lead wraps over on the context's target:
    its warp or wave (`lane_elements`) -- 32 on CUDA, 64 on CDNA, 32 on RDNA
    and gfx125x."""
    return lane_elements(context)


def slot_rows(context) -> Optional[int]:
    """The most output rows the slot form takes on the context's target,
    None for no bound (`Options.slot_rows`, `SLOT_ROWS`)."""
    asked = context.get_user_options().slot_rows
    if asked != 'auto':
        return int(asked) or None
    return SLOT_ROWS.get(getattr(context.target.hw, 'vendor', None))


def split_mapping(lanes: int, quantities: int, width: int) -> SlotMapping:
    """An element on `lanes` consecutive lanes, `width // lanes` elements a
    warp (`SlotMapping`, split)."""
    elements = width // lanes
    items = tuple(sorted((lanes * e + q % lanes, q // lanes, e, q)
                         for e in range(elements) for q in range(quantities)))
    return SlotMapping(f'L{lanes}', width, elements, quantities,
                       -(-quantities // lanes), lanes, items)


def wrapped_mapping(elements: int, quantities: int, width: int,
                    order: str = 'element-outer',
                    padded: Optional[int] = None) -> SlotMapping:
    """`elements` elements' items flattened element-outer or element-fastest
    over the quantities padded to `padded`, wrapped (`SlotMapping`,
    wrapped)."""
    padded = padded or quantities
    items = []
    for e in range(elements):
        for q in range(quantities):
            i = (padded * e + q if order == 'element-outer'
                 else elements * q + e)
            items.append((i % width, i // width, e, q))
    count = (elements * padded if order == 'element-outer'
             else elements * quantities)
    tag = 'eo' if order == 'element-outer' else 'ef'
    return SlotMapping(f'E{elements}{tag}', width, elements, quantities,
                       -(-count // width), 0, tuple(sorted(items)))


@dataclass(frozen=True)
class Exchange:
    """The slot form's mixing as a cross-lane exchange, planned at
    generation (`plan_exchange`): the shuffles a row of a mixed operand,
    each moving one register a lane -- lane `l` reads lane `sources[k][l]`
    -- and what each lane receives by it, `received[k][l]`, a quantity of
    its element, or -1 where nothing: the lane reads itself, and its term's
    coefficient is zero (`slot_terms`).  `kinds[k]` the pattern: `xor`
    where every receiving lane reads at one distance in bits, `segment`
    where each reads the same lane of its aligned run of a power of two,
    `lanes` where the sources are a lane's own, a table's (the prototype's
    registers of source lanes).  `bound` is the fewest shuffles a row: the
    most quantities a lane needs from others.  `broadcast`: shuffle k brings
    quantity k to every lane of its element, its own included -- from the
    element's first lane plus k, a lane's term k its column's entry k
    (`plan_exchange`, `BROADCASTS`)."""

    sources: Tuple[Tuple[int, ...], ...]
    received: Tuple[Tuple[int, ...], ...]
    kinds: Tuple[str, ...]
    bound: int
    broadcast: bool = False

    @property
    def count(self) -> int:
        return len(self.sources)

    def full(self, shuffle: int, mapping: SlotMapping) -> bool:
        """Whether every lane that holds an item receives by the shuffle."""
        return all(self.received[shuffle][lane] >= 0
                   for lane, _, _, _ in mapping.items)


def _shuffle_kind(width: int, sources: Sequence[int],
                  received: Sequence[int]) -> str:
    """A shuffle's pattern (`Exchange.kinds`)."""
    lanes = [lane for lane in range(width) if received[lane] >= 0]
    if len({sources[lane] ^ lane for lane in lanes}) == 1:
        return 'xor'
    run = 2
    while run < width:
        if (len({sources[lane] % run for lane in lanes}) == 1
                and all(sources[lane] // run == lane // run
                        for lane in lanes)):
            return 'segment'
        run *= 2
    return 'lanes'


#: Whether `plan_exchange` plans a dense exchange as broadcasts: where every
#: lane needs every other quantity of its element -- a dense small operand,
#: the star as the bench's captures store it, an anisotropic material's --
#: shuffle k brings quantity k to every lane of the element, its own
#: included, from the element's first lane plus k.  One shuffle a row more
#: than the needs take (nine against eight), and in return a lane's
#: coefficient of term k is its column's entry k, at an offset of the
#: column's own that is the same in every lane: an immediate of the load,
#: where the needs' rotation put it at an offset of the lane's and every
#: coefficient read took a 64-bit address add.  The L9 volume compiled for
#: sm_90a with nvcc 13.4, instructions a trip of three elements, needs
#: against broadcasts (the lanes prototype's L9 in brackets): o4 F32 864 /
#: 736 (712), o4 F64 1072 / 960 (936), o6 F32 3296 / 3200 (3176), o6 F64
#: 5184 / 5136 (5112) -- the integer ones at o4 F32 from 182 to 66, ten
#: SHFL more -- and o6 F64's spill from 148 to 104 B; the form is issue
#: bound at two to three warps a scheduler.  Where lanes need fewer --
#: SeisSol's sparse star, two or three of the eight -- the needs take
#: three shuffles against nine, and the needs it is.
BROADCASTS = True


def _tables_apart(needs: Dict[int, Set[int]], count: int,
                  apart: Sequence[Dict[int, Set[int]]]
                  ) -> Dict[int, Dict[int, int]]:
    """By lane, the shuffle of `count` that brings each quantity it needs,
    where the products mix operands of their own (`apart`, each one's needs):
    an operand is shuffled by every one that brings some lane a quantity of
    it, so that those of one operand are to share theirs.  Operand by
    operand, the lanes that have the fewest shuffles left first, each into
    one its operand has already where the lane has that one free."""
    taken: Dict[int, Dict[int, int]] = {lane: {} for lane in needs}
    for mine in apart:
        used: Set[int] = {taken[lane][x] for lane, xs in mine.items()
                          for x in xs if x in taken[lane]}
        for lane in sorted(mine, key=lambda lane: (
                -len(taken[lane]) - len(mine[lane]), lane)):
            for x in sorted(mine[lane]):
                if x in taken[lane]:
                    continue
                free = [k for k in range(count)
                        if k not in taken[lane].values()]
                k = next((k for k in free if k in used), free[0])
                taken[lane][x] = k
                used.add(k)
    return taken


def plan_exchange(mapping: SlotMapping, needs: Dict[int, Set[int]],
                  depth: Optional[int] = None,
                  apart: Sequence[Dict[int, Set[int]]] = ()) -> Exchange:
    """The shuffles that bring every lane the quantities of its element it
    needs from other lanes (`needs`, by lane), one slot a lane: as many as
    the most a lane needs -- a provider hands its one register to whoever
    reads it, so no two readers contend -- each lane taking its needs in
    the order after its own quantity (`(x - q) mod Q`); or, where every
    lane needs every other quantity, broadcasts (`BROADCASTS`) -- every other
    one of the first `depth`, where the operands mixed have no more columns
    than those.  Several
    slots a lane would want a provider's select where its readers take
    different slots of it: not built."""
    if mapping.slots != 1:
        raise ValueError(f'an exchange of {mapping.slots} slots a lane')
    width, quantities = mapping.width, mapping.quantities
    depth = quantities if depth is None else depth
    if BROADCASTS and quantities > 1 and all(
            len(needs.get(lane, ())) == depth - (quantity < depth)
            for lane, _, _, quantity in mapping.items):
        return _broadcasts(mapping, depth)
    count = max((len(n) for n in needs.values()), default=0)
    sources = [list(range(width)) for _ in range(count)]
    received = [[-1] * width for _ in range(count)]
    tables = {lane: {x: k for k, x in enumerate(sorted(
        needs.get(lane, ()), key=lambda x: ((x - quantity) % quantities, x)))}
        for lane, _, _, quantity in mapping.items}

    def shuffles(tables):
        return sum(len({tables[lane][x] for lane, xs in mine.items()
                        for x in xs}) for mine in apart)

    if len(apart) > 1:
        other = _tables_apart(needs, count, apart)
        if shuffles(other) < shuffles(tables):
            tables = other
    for lane, _, element, _ in mapping.items:
        for x, k in tables[lane].items():
            sources[k][lane] = mapping.place(element, x)[0]
            received[k][lane] = x
    kinds = tuple(_shuffle_kind(width, s, r)
                  for s, r in zip(sources, received))
    return Exchange(tuple(tuple(s) for s in sources),
                    tuple(tuple(r) for r in received), kinds, count)


def _broadcasts(mapping: SlotMapping, depth: int) -> Exchange:
    """The exchange as broadcasts (`BROADCASTS`): shuffle k brings quantity k,
    of the first `depth`, to every lane of its element -- the lane holding it
    reads itself."""
    width, quantities = mapping.width, mapping.quantities
    sources = [list(range(width)) for _ in range(depth)]
    received = [[-1] * width for _ in range(depth)]
    for lane, _, element, _ in mapping.items:
        for k in range(depth):
            sources[k][lane] = mapping.place(element, k)[0]
            received[k][lane] = k
    kinds = tuple(_shuffle_kind(width, s, r)
                  for s, r in zip(sources, received))
    return Exchange(tuple(tuple(s) for s in sources),
                    tuple(tuple(r) for r in received), kinds,
                    quantities - 1, broadcast=True)


def _possible(tensor, row: int, col: int) -> bool:
    """Whether cell `(row, col)` of an element's small operand may be
    nonzero: inside its box, and stored where it is stored sparse
    (SeisSol's GPU layout keeps 24 of a star's 81 cells)."""
    lower = [int(x) for x in tensor.bbox.lower()]
    upper = [int(x) for x in tensor.bbox.upper()]
    if not (lower[0] <= row < upper[0] and lower[1] <= col < upper[1]):
        return False
    return tensor.is_dense() or bool(tensor.spp.is_nz((row, col)))


def slot_needs(section: GroupSection, mapping: SlotMapping, first: int,
               operand=None) -> Dict[int, Set[int]]:
    """By lane, the quantities its output column's mixing products read
    from other lanes: each contraction index whose cell of the small
    operand may be nonzero at the lane's column, `first` the output's first
    column -- every one for a dense star, two or three for SeisSol's
    sparse one.  `operand`: of the products alone that mix this tensor."""
    needs: Dict[int, Set[int]] = {}
    for lane, _, _, quantity in mapping.items:
        mine = needs.setdefault(lane, set())
        col = first + quantity
        for step in section.steps:
            for p in step.products:
                if p.kind is not Kind.MIXING or not (
                        p.cols[0] <= col < p.cols[1]):
                    continue
                if operand is not None and p.first.tensor is not operand:
                    continue
                for k in range(*p.depth):
                    if k != col and _possible(p.second.tensor, k, col):
                        mine.add(k - first)
    return needs


def slot_terms(plan: 'Lanes', product: Product, first: int) -> List[int]:
    """The terms a mixing product sums at a lane in the slot form, in its
    order: -1, the lane's own column, where some lane's coefficient for it
    may be nonzero and the exchange is no broadcast; then each shuffle that
    brings some lane a quantity whose coefficient may be (`Exchange`)."""
    mapping, exchange = plan.mapping, plan.exchange

    def taken(row, q):
        return (product.cols[0] <= first + q < product.cols[1]
                and product.depth[0] <= first + row < product.depth[1]
                and _possible(product.second.tensor, first + row, first + q))

    terms = []
    # Under broadcasts a lane's own column is one of them: no term of its own.
    if not exchange.broadcast and any(taken(q, q)
                                      for _, _, _, q in mapping.items):
        terms.append(-1)
    for k in range(exchange.count):
        if any(exchange.received[k][lane] >= 0
               and taken(exchange.received[k][lane], q)
               for lane, _, _, q in mapping.items):
            terms.append(k)
    return terms


def slot_leaves(plan: 'Lanes', product: Product, first: int,
                term: int) -> bool:
    """Whether `term` (`slot_terms`) is a column for some lane that the
    mixing `product` leaves out of its sum: its own past the columns of an
    operand of fewer than the output, or one that a shuffle brings it for
    another product.  A lane that a shuffle brings nothing reads itself, and
    the coefficient of its own column, which nothing takes from it: no less
    a row that the small operand must have, of the lanes without an item
    too."""
    mapping, exchange = plan.mapping, plan.exchange
    if term >= 0 and exchange.broadcast:
        return False  # the term's column, the same for each
    brought = exchange.received[term] if term >= 0 else (-1,) * mapping.width
    return any(first + (q if q >= 0 else lane % mapping.lanes)
               >= product.depth[1] for lane, q in enumerate(brought))


def _mixing(section: GroupSection, plan: 'Lanes') -> Set[tuple]:
    """What a trip of the slot form multiplies where it mixes columns: at each
    row a mixing product reads of its operand each term of it (`slot_terms`),
    `(walk, operand, row, term, product)`, for every walk over the rows that
    computes it."""
    cones = Cones(section)
    first, need = cones.cols[0], cones.need(range(*cones.rows))
    found = set()

    def mixes(step, rows, walk):
        for p in step.products:
            of = id(walk), id(p.first.tensor)
            terms = slot_terms(plan, p, first)
            found.update((*of, k, t, id(p)) for k in rows for t in terms)

    for step in section.steps:
        rows = need.get(id(step), ())
        if step.kind is Kind.MIXING and not step.dest.is_tmp:
            mixes(step, rows, step)
        for p in step.products:
            source = cones.source(p)
            if (p.kind is not Kind.OPERATOR or source is None
                    or source.kind is not Kind.MIXING):
                continue
            mixes(source, {k for i in rows if p.rows[0] <= i < p.rows[1]
                           for k, _ in cones.nonzeros[id(p)].get(i, ())},
                  step)
    return found


def _shuffled(mixed: Set[tuple]) -> int:
    """The shuffles among what `_mixing` finds: one brings a column to all
    the products that read it at a row."""
    return len({each[:4] for each in mixed if each[3] >= 0})


def slot_shuffles(section: GroupSection, plan: 'Lanes') -> int:
    """The shuffles a trip of the slot form makes: at each row a mixing
    product reads of its operand one for every other column it takes
    (`slot_terms`), once for all the products that a walk over the rows
    computes together -- a volume's three stars, two fluxes of one projected
    face."""
    return _shuffled(_mixing(section, plan))


def slot_code(section: GroupSection, plans: Sequence[Optional['Lanes']]
              ) -> int:
    """How long the code of a chained section is with each of its phases
    written out, `plans` one for each (`Lanes.phases`): the multiply-adds by
    the operators' numbers and of the mixing, and a shuffle for each register
    of a number that another lane has."""
    count = 0
    for phase, plan in zip(section.phases(), plans):
        if plan is not None:
            part = section.phase_section(phase)
            mixed = _mixing(part, plan)
            count += (operator_numbers(part) + len(mixed)
                      + part.dtype.size() // 4 * _shuffled(mixed))
    return count


def slot_registers(section: GroupSection, plan: 'Lanes',
                   part: int = 0) -> int:
    """The plan's estimate of what a lane of the slot form holds, in 32-bit
    words: its output column's rows, the mixing products' coefficients, a
    row's shuffled values and own tile, the column it holds of an
    intermediate it mixes (`Cones.mixed_rows`: the corrector's jump of a
    face, 21 rows at o6), a source lane a shuffle, and a few
    temporaries -- not a value it keeps for several products
    (`multi_element._LaneTrip.kept`).  Where it computes the intermediates
    `part` rows at a time (`slot_part`), those rows of them, and the column
    of the element's they are formed from; where it writes the output so as
    well (`at_once`), of both what a row takes."""
    cones = Cones(section)
    first = cones.cols[0]
    size = 2 if section.dtype is Datatype.F64 else 1
    coefficients = sum(len(slot_terms(plan, p, first))
                       for step in section.steps for p in step.products
                       if p.kind is Kind.MIXING)
    tile = max(1, 16 // section.dtype.size())
    rows = cones.rows[1] - cones.rows[0]
    held = rows + coefficients + plan.exchange.count + tile
    if part:
        lo, hi = cones.rows
        held += max(cones.mixed_rows(cones.need(range(i, min(i + part, hi))))
                    for i in range(lo, hi, part))
        if at_once(section):
            held += part + tile - rows
        else:
            held += sum(map(len, rows_read(section, cones,
                                           range(lo, hi)).values()))
    else:
        held += cones.mixed_rows()
    return held * size + plan.exchange.count + 8


def slots_plan(section: GroupSection,
               context) -> Tuple[Optional[Lanes], str]:
    """The slot form's plan for `section` (`Lanes` with a `mapping`), or
    None and why not.

    The lanes form's walk, its lanes laid out by the plan's lead: a lane
    holds one column of its element -- the output's, and the same quantity
    of the operands its products mix -- and a mixing product's other
    columns come by shuffles, planned here (`plan_exchange`) from the small
    operands' cells that may be nonzero (`slot_needs`).  One slot a lane on
    the target's warp (`slot_width`): as many lanes an element as the output
    has columns, `width // that` elements a warp (`split_mapping`) --
    SeisSol's L9, 27 of 32 lanes on CUDA, on RDNA and on gfx125x, 63 of 64
    on CDNA -- and `slot_warps` warps a block, each its own elements.  An
    output of more rows than the target's bound is refused (`slot_rows`).

    It takes what the lanes form takes: one output, or a chained section
    a phase at a time (`_chained_slots`); mixing products of the element's
    own operands, whose columns are the output's -- and of an intermediate
    a scaled copy computes, whose column each lane holds for the shuffles
    (`Cones.mixed_rows`): the nodal branch's corrector mixes the jump of a
    face's two traces so.  An operand mixed may have fewer columns than the
    output, the first of its (a trace of the characteristics that enter the
    element): the lanes past them hold none, and the shuffles bring every
    lane the columns there are.  Operators that carry their numbers, as
    literals or read from memory (`lane_values`; not the `table`, read a
    warp's width at a time as a lane's element).  Not an output in blocks of
    more rows than one (`blocked_output`)."""
    blocked = blocked_output(section, 1)
    if blocked is not None:
        return None, blocked
    target = context.target
    vendor = getattr(target.hw, 'vendor', None)
    if (target.backend, vendor) not in SLOT_TARGETS:
        return None, (f'the slot form is written for CUDA on NVIDIA and HIP '
                      f'on AMD, whose shuffles take a source lane a lane, '
                      f'not {target.backend} on {vendor}')
    if lane_values(context) == 'table':
        return None, ('the slot form reads no table of numbers a warp\'s '
                      'width at a time (`multi_element_values`)')
    if section.chained:
        return _chained_slots(section, context)
    plan, why = _slots_plan(section, context)
    if plan is None or section.rows is None:
        return plan, why
    if slot_handed(section, [plan], context) is None:
        return None, _NO_ROOM
    return dataclasses.replace(plan, units=1), ''


#: Why a section whose lanes take a part of it by rows has no plan.
_NO_ROOM = ('what the lanes hand on between rows and columns has no room in '
            'the warp\'s shared memory (`slot_handed`)')


def _chained_slots(section: GroupSection,
                   context) -> Tuple[Optional[Lanes], str]:
    """The slot form's plan of a chained section: every phase's own
    (`_slots_plan`), the phases one after another in each warp -- a lane
    reads back the column of the order before as it wrote it, and the
    other columns from the lanes that wrote them, by the phase's shuffles
    -- the copies alone of a phase each lane its columns of.  One lead for
    every phase: their outputs' columns are one quantity axis, of which one
    may have a part (`_lead`).  Not a phase that reads another's intermediate
    (`phase_refusal`), nor a copy of other columns than its phase's
    (`copied_columns`), nor what is written at other columns than the lanes
    hold (`Product.shift`) and taken up again: other lanes have it."""
    copied = copied_columns(section)
    if copied is not None:
        return None, copied
    for step in section.steps:
        if step.shift and (
                any(t is step.dest for s in section.steps for t in s.reads())
                or any(s.dest is step.dest and s.shift != step.shift
                       for s in section.steps)):
            return None, (f'{step.dest.alias} is written as a slice, at '
                          f'other columns than the lanes hold, and taken up '
                          f'again')
    some = {id(step.dest) for step in section.steps if step.when} - {
        id(t) for step in section.steps if not step.when
        for t in (step.dest, *step.reads())}
    for step in section.steps:
        if step.when and step.kind is not Kind.SCALE:
            left = next((t for t in step.reads() if id(t) in some
                         and t.addressing.kind.by_pointer()), None)
            if left is not None:
                return None, (f'{left.alias} is written under one condition '
                              f'and multiplied under another, and an element '
                              f'may have none')
    lead = _lead(section)
    plans: List[Optional[Lanes]] = []
    alone: Set[int] = set()         # the columns of the copies alone
    for phase in section.phases():
        if not phase.main:
            plans.append(None)
            alone.add(phase.scales[-1].cols[1] - phase.scales[-1].cols[0])
            continue
        why = phase_refusal(section, phase)
        if why is not None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plan, why = _slots_plan(section.phase_section(phase), context, True,
                                lead)
        if plan is None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plans.append(plan)
    taken = [p for p in plans if p is not None]
    if not taken:
        return None, 'a chained section of copies alone'
    if (len({p.mapping for p in taken}) > 1
            or alone - {taken[0].mapping.quantities}):
        return None, ('phases of other columns, which no one lead lays '
                      'out')
    first = taken[0]
    why = _crowded(section, plans)
    if why is not None:
        return None, why
    series = slot_series(section, plans, context)
    carry = slot_carry(section, plans, context, series)
    if slot_handed(section, plans, context) is None:
        return None, _NO_ROOM
    lost = _lost_orders(section, plans, carry)
    if lost and slot_orders(section, plans, carry, context) is None:
        return None, (f'{why_unread(lost[0])}, and neither the registers a lane '
                      f'may hold across the phases (`Options.slot_carry`) '
                      f'nor the warp\'s shared memory take it '
                      f'(`slot_orders`)')
    registers = (max(p.registers for p in (
        slot_passes(section, plans) if section.alike else taken))
        if carry is None else carry.registers)
    warps = (1 if lost or section.by_rows else
             slot_warps(context, first.mapping.elements, registers))
    return Lanes(1, first.ranges, registers, 1, tuple(plans),
                 first.mapping, first.exchange, warps, carry,
                 series=series), ''


def _crowded(section: GroupSection, plans: Sequence[Optional[Lanes]]
             ) -> Optional[str]:
    """Why the lanes cannot go through the members of a family one after the
    other (`GroupSection.alike`), or None: what its phases read of the tensors
    that all members do is one column of a lane's, and in registers for as
    long as they take it (`_take_turns`)."""
    for turn, _ in enumerate(section.alike):
        mine = [each for each in slot_passes(section, plans)
                if each.turn == turn]
        if len({each.first for each in mine}) > 1:
            return 'the phases of a family hold different columns'
        most = max(each.registers for each in mine)
        if most > SLOT_UNSTORED:
            return (f'the members of a family read more of what they share '
                    f'than registers hold ({most})')
    return None


def _lead(section: GroupSection) -> Optional[Range]:
    """The columns the lanes of a chained section are laid out for, where its
    phases compute different numbers of them: all that any does.  None where
    each computes as many."""
    spans = [phase.main[-1].cols for phase in section.phases() if phase.main]
    if len({last - first for first, last in spans}) < 2:
        return None
    return _union(spans)


#: The registers a lane of the slot form may hold in a pass of a chained
#: section, what it carries from others among them, where
#: `Options.slot_carry` is `auto`: by architecture, by prefix, and by the
#: bytes of an element of the tensors.  On GB200, over 30 of SeisSol's
#: predictors of orders 3 to 8, elastic and acoustic, a launch of 65536
#: elements took 0.80 of the time without in F32, where 130 and 250 registers
#: took 0.84 and 0.82, and 0.82 in F64, where 170 and 400 took 0.85 (Horizon
#: 156369).  On GH200 30 of them took 0.79 in F32 and 0.89 in F64, and 0.81
#: and 0.86 over all batches from 256 to 131072 elements, where 250 registers
#: took 0.82 in F32 and 170 took 0.89 in F64 (Vista 1269748).  Where it writes
#: whole lines (`SLOT_LINES`), 40 chained kernels took 0.99 to 1.01 of the time
#: with 200, 215 and 230 registers in both, and 1.08 to 1.28 without (Vista
#: 1274446).  Elsewhere every pass reads the element's memory: not measured.
SLOT_CARRY = {'sm_100': {4: 170, 8: 250}, 'sm_90': {4: 170, 8: 250}}

#: The registers a pass may come to for the orders no memory holds
#: (`unread`), where `Options.slot_carry` is `auto` and that is more: those
#: that find no room lie in the warp's shared memory (`slot_orders`).  On
#: GH200 29 of SeisSol's predictors and joined kernels of orders 4 to 8, made
#: without stored orders, took 0.99, 1.02 and 1.03 of the time with 170
#: registers at 256, 4096 and 65536 elements, 1.02, 1.08 and 1.10 with 130,
#: and 1.10, 1.24 and 1.26 where registers hold nothing of another pass
#: (Vista 1274454).
SLOT_UNSTORED = 250

#: From how much code on, its phases written out (`slot_code`), the slot form
#: has the series of a chained section in a loop where `Options.slot_series`
#: is `auto`: by architecture, by prefix.  What a loop spares is the wait for
#: code that the instruction cache does not hold: 8,192 instructions, and a
#: predictor has some 1,000 besides those that `slot_code` counts.  On GH200
#: SeisSol's thirteen with more, all of orders 7 and 8 and one of order 6
#: whose star matrices are dense, took 0.83, 0.68, 0.62 and 0.57 of the time
#: at 256, 4096, 16384 and 131072 elements, 1.12 the worst; nineteen with less
#: 1.01, 0.96, 1.04 and 1.00, 1.29 the worst (Vista 1294744).  On GB200 the
#: twelve of orders 7 and 8, whose code is 8,671 long at least, took 0.90,
#: 0.88, 0.74 and 0.69 of the time at 512, 4096, 16384 and 262144 elements,
#: 1.22 the worst; that of order 6, 7,424 long, 1.03 to 1.14, and the eleven
#: with less 1.00, 1.04, 1.04 and 1.06 (Vista 1294741).
SLOT_SERIES: Dict[str, int] = {'sm_100': 8000, 'sm_90': 7000}

#: How many blocks of one warp an SM is to have shared memory for at least
#: where that holds what nothing else does (`slot_orders`).
SLOT_ORDER_BLOCKS = 4

#: The architectures, by prefix, on which the slot form stores a tile it
#: assigns in part by halves and asks L2 for the sectors of its columns ahead
#: (`slot_halves`, `slot_asks`).  On GH200 the predictors in F32 whose columns
#: are held in registers took 1.03 of the time without at 131072 elements, and
#: 0.78 with their stores by halves (Vista 1269748).
SLOT_HALVES = ('sm_100', 'sm_90')

#: The architectures, by prefix, on which a warp of the slot form writes what
#: a section assigns out of shared memory, whole lines at a time
#: (`slot_lines`), where `Options.slot_lines` is `auto`.  On GH200 107 of
#: SeisSol's kernels took 1.09, 0.94, 0.74, 0.68 and 0.67 of the time without
#: at 256, 1024, 4096, 16384 and 65536 elements in the mean, the elastic
#: derivative of order 6 0.44 in F32 and 0.47 in F64 at the last.  With star
#: matrices stored dense that in F64 took 1.11: the compiler spills more for
#: it (Vista 1274166, 1274446).
#:
#: And for each the part of the sectors a lane's own stores go to that none of
#: them fills alone (`_broken`) from which on an output is written so; 0,
#: whatever they fill.  On GB200 that decides: over 121 kernels the time with
#: whole lines was 0.71 to 0.96 of that without where a lane stores sixteen
#: bytes at a time, and 1.03 to 1.84 where it stores 32, but for outputs with
#: a quarter or more of their sectors filled in part, 0.80 to 0.96 (Vista
#: 1274323).
SLOT_LINES = {'sm_100': 0.25, 'sm_90': 0.0}

#: How many blocks of the slot form an SM is to have shared memory for, by
#: prefix of the architecture and on others eight (`slot_areas`): as many of
#: one warp as its registers hold where a lane takes all it can name.  On
#: GB200 121 of SeisSol's kernels took 1.01, 0.95, 0.91, 0.92 and 0.92 of the
#: time without whole lines at 1024, 4096, 16384, 65536 and 262144 elements
#: with room for twelve, 1.01, 0.95, 0.92, 0.92 and 0.93 with room for
#: sixteen.  Every output written so, whatever the lanes' stores fill, it was
#: 1.01, 0.95, 0.93, 0.94 and 0.94 with room for twelve, and 1.02, 0.98,
#: 0.95, 0.97 and 0.98 for eight (Vista 1289039).
SLOT_AREA_BLOCKS = {'sm_100': 12, 'sm_90': 8}

#: From how many rows on a lane of the slot form reads a column that need not
#: start on an access by those that cover it (`slot_cover`), where
#: `Options.slot_cover` is `auto`: by architecture, by prefix, and by the
#: bytes of an element of the tensors.  The nodal corrector's traces, the time
#: over that of a number an access at 4096 and 65536 elements on GB200
#: (Horizon 157147), elastic and acoustic: o6 0.84-0.94 and 0.85-0.88 in F32,
#: 0.96-1.01 and 0.95-0.98 in F64; o5 0.95-1.02 and 0.93-0.96 in F32,
#: 0.96-1.02 and 1.00-1.07 in F64; o4 in F32 0.93-0.98 and 1.01-1.06, o3
#: 0.95-1.10 and 1.06-1.13: a column of few rows costs few reads, and what
#: moves it a wait more.  On GH200, the mean from 256 to 131072 elements
#: (Vista 1272037): o6 0.96 to 0.99 in both types, o5 1.04 to 1.06 in F32 and
#: 0.98 to 1.02 in F64, and shorter columns up to 1.19.
SLOT_COVER = {'sm_100': {4: 15, 8: 21}, 'sm_90': {4: 21, 8: 21}}

#: The bytes an L2 cache fills and evicts as one (`slot_asks`).
SECTOR = 32


def _architecture(context) -> str:
    return str(getattr(context.target.hw, 'model', ''))


def _measured(table: dict, context, other):
    """What `table`, which goes by the prefix of an architecture, has for the
    context's; `other` where it has nothing."""
    return next((value for arch, value in table.items()
                 if _architecture(context).startswith(arch)), other)


def slot_budget(context, alone: bool = False) -> int:
    """The registers a lane may hold in a pass with what it carries from
    others (`Options.slot_carry`), in 32-bit words by the plan's estimate; 0
    where it carries nothing.  `alone`: with what no memory holds
    (`unread`)."""
    asked = context.get_user_options().slot_carry
    if asked == 'auto':
        most = _measured(SLOT_CARRY, context, {}).get(
            context.fp_type.size(), 0)
        return max(most, SLOT_UNSTORED) if alone and most else most
    return 0 if asked == 'off' else asked


def slot_halves(context) -> bool:
    """Whether a tile the slot form assigns in part is stored by halves, an
    access each, and what is left of it -- most often a column's padding --
    stays as it is in memory, where else it is read first for one access to
    write the tile whole.  The read is a wait in every phase of a chained
    section, and a store into a line of 128 bytes that a load is under way
    from waits for the load: on GB200 61 ps a lane where the store went out at
    once and 37 where the lane waited first (Horizon 156307).  The sectors
    come by `slot_asks` instead."""
    return _architecture(context).startswith(SLOT_HALVES)


def slot_lines(context) -> bool:
    """Whether a warp of the slot form writes what a section assigns out of
    shared memory (`Options.slot_lines`, `slot_areas`): under CUDA, whose
    shuffles hand the lanes the pointers of the warp's other elements."""
    asked = context.get_user_options().slot_lines
    if context.target.backend != 'cuda':
        return False
    return (_lines_from(context) is not None if asked == 'auto'
            else asked == 'on')


def row_lanes(context) -> str:
    """Whether the lanes of the slot form take what they can of a section by
    rows ahead of their columns and behind them (`Options.row_lanes`,
    `rowpart.split_rows`, `split_results`): `on`, `off`, or, as `auto`,
    where they do not take the section by columns alone.  Under CUDA, for
    which it is written."""
    return (context.get_user_options().row_lanes
            if context.target.backend == 'cuda' else 'off')


def _lines_from(context) -> Optional[float]:
    """The part of the sectors of an output that a lane's stores fill in part
    from which on a warp writes it in whole lines (`SLOT_LINES`); None on an
    architecture that writes none so."""
    if context.get_user_options().slot_lines == 'on':
        return 0.0
    return _measured(SLOT_LINES, context, None)


def slot_cover(context) -> int:
    """From how many rows on a lane of the slot form reads a column that need
    not start on an access by those that cover it (`Options.slot_cover`); 0
    where it reads every such column a number at a time.  21 numbers in F32
    are six reads for 21 and 43 selects, one or two a number."""
    asked = context.get_user_options().slot_cover
    if asked == 'auto':
        return _measured(SLOT_COVER, context, {}).get(
            context.fp_type.size(), 0)
    return 0 if asked == 'off' else asked


class SlotAsk(NamedTuple):
    """What each lane of the slot form asks L2 for at the head of a trip: the
    sector that holds `row` of its column of `tensor`, `first` the column of
    the lanes of quantity zero."""

    tensor: object
    first: int
    row: int


def _slot_fresh(passes: Sequence['SlotPass']
                ) -> Dict[int, Tuple[int, Set[int]]]:
    """The tensors the `passes` of a trip assign and have not read, by `id`:
    the column of the first lane and the rows assigned."""
    seen: Set[int] = set()
    fresh: Dict[int, Tuple[int, Set[int]]] = {}
    for each in passes:
        seen.update(each.reads, each.adds)
        for t, rows in each.assigns.items():
            if t not in seen:
                fresh[t] = each.first, set()
            if t in fresh:
                fresh[t][1].update(rows)
            seen.add(t)
    return fresh


def slot_tails(section: GroupSection, plans: Sequence[Optional[Lanes]],
               align, areas: Sequence['SlotArea'] = ()
               ) -> List[Tuple[Tuple[object, int], ...]]:
    """By pass of the slot form (`slot_passes`), the outputs behind whose last
    number a lane writes zeros, and how many: those the trip assigns and has
    not read, behind the last pass that writes one under the condition of the
    first, as far as the room there is the element's own (`Tensor.free_tail`).
    L2 fills a sector written in part from memory before it can write it back,
    and this one nothing else fills.  None of those the warp writes out of
    shared memory (`areas`), which have their zeros there (`SlotArea.tail`).
    `align(tensor)`: the bytes an element of it starts on."""
    tensors = {id(step.dest): step.dest for step in section.steps}
    staged = {id(area.tensor) for area in areas if area.last >= 0}
    passes = slot_passes(section, plans)
    tails: List[list] = [[] for _ in passes]
    for t in _slot_fresh(passes):
        tensor = tensors[t]
        count = (0 if tensor.is_tmp or unstored(tensor) or t in staged
                 else tensor.free_tail(align(tensor)))
        if count:
            begun = next(each.when for each in passes if t in each.assigns)
            tails[max(n for n, each in enumerate(passes)
                      if (t in each.assigns or t in each.adds)
                      and each.when == begun)].append((tensor, count))
    return [tuple(each) for each in tails]


def slot_asks(section: GroupSection, plans: Sequence[Optional[Lanes]],
              context, align, areas: Sequence['SlotArea'] = ()
              ) -> List[SlotAsk]:
    """The sectors L2 is asked for at the head of a trip of the slot form:
    those that a lane writes in part of the columns the section assigns and
    has not read -- a column's last one where it ends inside a sector, whose
    rest is padding or the next lane's, written at another time, and its
    first one likewise.  `align(tensor)`: the bytes an element of it starts
    on.  None of the tensors the warp writes in whole lines (`areas`), nor of
    those that not every element or not every lane writes (`SlotPass.loose`).

    L2 fills a sector written in part from memory before it can write it back
    or answer a read of it; asked for ahead of the first store, it is whole by
    then, and nothing waits for it.  Columns of 48 to 224 bytes with their
    last 8 left out, written into memory no cache held, took 0.50 to 0.75 of
    the time on GB200 at 65,536 elements and 0.80 to 0.88 at 4,096 (Horizon
    156307)."""
    if not slot_halves(context):
        return []
    size = section.dtype.size()
    tensors = {id(step.dest): step.dest for step in section.steps}
    columns = next(plan.mapping.lanes for plan in plans if plan is not None)
    whole = {id(area.tensor) for area in areas}
    asks = []
    passes = slot_passes(section, plans)
    whole.update(*(each.loose for each in passes))
    for t, (first, rows) in _slot_fresh(passes).items():
        tensor = tensors[t]
        if (tensor.is_tmp or unstored(tensor) or not tensor.is_dense()
                or tensor.row_blocks is not None or t in whole):
            continue
        lower = [int(x) for x in tensor.bbox.lower()]
        stride = int(tensor.bbox.sizes()[0]) * size
        low = (min(rows) - lower[0]) * size
        high = (max(rows) + 1 - lower[0]) * size
        if stride == high - low and stride <= 16:
            # A tile a column: one store writes the sector for two lanes.
            continue
        starts = [(first + c - lower[1]) * stride for c in range(columns)]
        known = align(tensor) >= SECTOR
        ends = {(s + high) % SECTOR for s in starts}
        if not known or ends != {0}:
            asks.append(SlotAsk(tensor, first, max(rows)))
        if any((s + low) % SECTOR and
               (n == 0 or (s + low) // SECTOR
                != (starts[n - 1] + high - 1) // SECTOR)
               for n, s in enumerate(starts)):
            asks.append(SlotAsk(tensor, first, min(rows)))
    return asks


class SlotArea(NamedTuple):
    """An output a warp of the slot form holds in shared memory until its
    passes are done with it, and writes from there (`slot_areas`): the lanes'
    columns one behind the other, as they lie in the elements' memory.  Or an
    order of a chain that the element's memory may not hold, for as long as
    passes read it (`slot_orders`)."""

    tensor: object
    #: The column of the lanes of quantity zero.
    first: int
    #: The rows of a column the pass that assigns it writes: the others are
    #: zero until a pass adds to them.
    rows: FrozenSet[int]
    #: The pass behind which it is written out (`slot_passes`), -1 for none.
    last: int
    #: The rows of a column in memory.
    height: int
    #: The numbers a lane writes in one store.
    width: int
    #: What the warp's shared memory holds ahead of it and what it takes
    #: there, in numbers.
    place: int = 0
    room: int = 0
    #: Whether a pass reads it there.
    read: bool = True
    #: Whether some elements leave it as it is: those that the condition of
    #: the passes that write it does not hold for.
    asked: bool = False
    #: The numbers of its column a lane reaches in one access there, where a
    #: store to the elements' memory takes fewer.
    reach: int = 1
    #: The zeros behind an element's last column that are written with it,
    #: where the room is the element's own (`Tensor.free_tail`).
    tail: int = 0

    @property
    def grain(self) -> int:
        """The numbers of the widest access to it."""
        return max(self.width, self.reach)

    @property
    def pitch(self) -> int:
        """The numbers from one lane's column to the next in shared memory:
        those of an odd number of accesses where a column is whole stores, so
        that eight lanes' accesses of one row fall into the banks of eight,
        and not all of the warp's into those of one."""
        if self.height % self.width or self.tail:
            return self.height
        return (-(-self.height // self.grain) | 1) * self.grain

    @property
    def unit(self) -> int:
        """The most numbers of its column a lane reaches in one access."""
        unit = self.grain
        while self.pitch % unit:
            unit //= 2
        return unit

    def stores(self, columns: int) -> int:
        """The stores an element of so many `columns` takes."""
        return (self.height * columns + self.tail) // self.width

    def numbers(self, stores: int) -> int:
        """The shared memory, in numbers, that so many stores read."""
        last = stores - 1
        gap = self.pitch - self.height
        return ((last + 1) * self.width
                + (last * self.width // self.height * gap if gap else 0))


def _lost_orders(section: GroupSection, plans: Sequence[Optional[Lanes]],
                 carry: Optional['Carry']) -> list:
    """The orders no memory holds (`unread`) of which a pass reads rows that
    no register does (`Carry.lost`): not a sum of several steps that one pass
    takes."""
    orders = {id(step.dest): step.dest for step in section.steps
              if unread(step.dest)}
    passes = slot_passes(section, plans) if orders else []
    return [order for t, order in orders.items()
            if (carry is None or t in carry.lost)
            and _read_back(passes, carry, order)]


def _read_back(passes: Sequence['SlotPass'], carry: Optional['Carry'],
               tensor) -> List[int]:
    """The passes that read rows of a lane's column of `tensor`, or add to
    them, which no register holds for them, behind the pass that writes it
    first."""
    t = id(tensor)
    uses = [n for n, each in enumerate(passes)
            if t in each.reads or t in each.adds or t in each.assigns]
    return [n for n in uses[1:] if {
        *passes[n].reads.get(t, ()), *passes[n].adds.get(t, ())}
        - (set() if carry is None or t in passes[n].sought
           else carry.found(n, tensor))]


def _placed(found: Sequence[Tuple[SlotArea, int, int]],
            taken: Sequence[Tuple[SlotArea, int, int]], most: int
            ) -> List[Tuple[SlotArea, int, int]]:
    """`taken` and what fits of `found` -- each with the pass that writes it
    first, -1 for what lies there ahead of them, and the one that reads it
    last -- in a warp's shared memory: the largest first, each at the lowest
    place clear of those it is held with that its stores may start at, none
    past `most` numbers.

    A pass reads all that it needs ahead of the first number it writes
    (`_slot_column`): what it reads for the last time and what it writes for
    the first may be the same bytes, and the warp meets in between."""
    taken = list(taken)
    for area, begin, end in sorted(found, key=lambda each: -each[0].room):
        at = 0
        for other, start, stop in sorted(taken, key=lambda x: x[0].place):
            if start >= end or begin >= stop:
                continue
            if at + area.room <= other.place:
                break
            at = max(at, -(-(other.place + other.room) // area.grain)
                     * area.grain)
        if at + area.room <= most:
            taken.append((area._replace(place=at), begin, end))
    return taken


def slot_handed(section: GroupSection, plans: Sequence[Optional[Lanes]],
                context) -> Optional[List[Tuple[SlotArea, int, int]]]:
    """What the lanes computed by rows (`GroupSection.rows`) in the warp's
    shared memory, column by column for the lanes of the quantities, each
    from ahead of the first pass to the last that reads it -- and what these
    leave there for the rows behind them (`GroupSection.tail`), from the pass
    that computes it on.  None where more than `SLOT_ORDER_BLOCKS` blocks of
    an SM's have no room for it."""
    if not section.by_rows:
        return []
    mapping = next(plan.mapping for plan in plans if plan is not None)
    size = section.dtype.size()
    width = max(1, 16 // size)
    passes = slot_passes(section, plans)
    found = []

    def placed(tensor, height, rows, uses, begin, end):
        first = {passes[n].first for n in uses}
        if len(first) != 1:
            return False
        area = SlotArea(tensor, first.pop(), frozenset(rows), -1,
                        -(-height // width) * width, width)
        # A lane past the elements' reads one column behind theirs.
        found.append((area._replace(room=area.pitch * min(
            mapping.elements * mapping.lanes + 1, mapping.width)),
            begin, end))
        return True

    for _, tensor in section.rows.handed if section.rows else ():
        uses = [n for n, each in enumerate(passes)
                if id(tensor) in each.reads]
        if not placed(tensor, section.rows.rows, range(section.rows.rows),
                      uses, -1, max(uses, default=0)):
            return None
    for _, tensor in section.tail.given if section.tail else ():
        uses = [n for n, each in enumerate(passes)
                if id(tensor) in each.assigns or id(tensor) in each.adds]
        if not uses or not placed(
                tensor, int(tensor.bbox.sizes()[0]),
                passes[uses[0]].assigns.get(id(tensor), ()), uses, uses[0],
                len(passes)):
            return None
    placed = _placed(found, (), context.target.hw.local_mem_size_per_sm
                     // SLOT_ORDER_BLOCKS // size)
    return placed if len(placed) == len(found) else None


def slot_orders(section: GroupSection, plans: Sequence[Optional[Lanes]],
                carry: Optional['Carry'], context
                ) -> Optional[List[Tuple[SlotArea, int, int]]]:
    """The orders of a chain that no memory holds and the registers do not
    take (`_lost_orders`) in the warp's shared memory, a lane's column whole,
    each with the pass that computes it and the last that reads a row there
    which it does not find in registers -- behind what the lanes computed by
    rows (`slot_handed`), where the section has that.  None where they have no
    place: other targets than CUDA, a lane's column another in a later pass,
    and more than leaves an SM room for `SLOT_ORDER_BLOCKS` blocks, which are
    of one warp each."""
    handed = slot_handed(section, plans, context)
    lost = _lost_orders(section, plans, carry)
    if not lost or handed is None:
        return handed
    mapping = next(plan.mapping for plan in plans if plan is not None)
    if context.target.backend != 'cuda' or mapping.elements < 2:
        return None
    size = section.dtype.size()
    width = max(1, 16 // size)
    passes = slot_passes(section, plans)
    found = []
    for tensor in lost:
        t = id(tensor)
        uses = [n for n, each in enumerate(passes)
                if t in each.reads or t in each.adds or t in each.assigns]
        first = passes[uses[0]].first
        if any(passes[n].first != first for n in uses):
            return None
        read = _read_back(passes, carry, tensor)
        if not read:
            continue
        # The next member reads it behind all that the passes write for one.
        end = max(read) + (t in passes[max(read)].sought)
        area = SlotArea(
            tensor, first, frozenset(passes[uses[0]].assigns[t]), -1,
            -(-int(tensor.bbox.sizes()[0]) // width) * width, width)
        # A lane past the elements' reads one column behind theirs.
        found.append((area._replace(room=area.pitch * min(
            mapping.elements * mapping.lanes + 1, mapping.width)),
            uses[0], end))
    placed = _placed(found, handed, context.target.hw.local_mem_size_per_sm
                     // SLOT_ORDER_BLOCKS // size)
    return placed if len(placed) == len(handed) + len(found) else None


def _broken(tensor, rows, widths: Sequence[int], size: int, start: int
            ) -> float:
    """The part of the sectors a lane's own stores of `rows` of its column of
    `tensor` go to that no store fills alone: all of them where a store is
    shorter than a sector, and those the rows take in part where it is one.
    `widths`: the rows a store may take, `start`: the bytes an element of the
    tensor starts on."""
    lower, height = int(tensor.bbox.lower()[0]), int(tensor.bbox.sizes()[0])
    whole = SECTOR // size
    if (whole not in widths or start % SECTOR
            or height * size % SECTOR):
        return 1.0
    held = Counter((row - lower) // whole for row in rows)
    return sum(n < whole for n in held.values()) / len(held)


def slot_areas(section: GroupSection, lanes: Lanes, context, align
               ) -> List[SlotArea]:
    """What a warp of the slot form holds in shared memory: the orders that
    nothing else does (`slot_orders`), and what it writes out of there
    (`slot_lines`): the outputs its trip assigns and has not read, a lane's
    store of a column into its place there, and behind the last pass that
    writes one of them the elements' columns from their first number to their
    last, the next access a lane.  `align(tensor)`: the bytes an element of it
    starts on.

    A lane's own stores lie in a line each.  L2 fills from memory what a
    store leaves out of the 64 bytes around it before it gives them back, and
    each store of sixteen bytes takes a sector of 32 on its way there: on a
    GH200 SeisSol's predictor at o6 in F32 waited for that way in 54 % of the
    cycles, and memory was read three times as much as its operands are.

    The rows no pass writes are the padding, which the assignment owes zeros
    (`SubTensor.owed_zeros`): not where the tensor is assigned as a slice,
    unless that is all of a column.  Not a column of one store, whose lanes'
    lie side by side as it is; not one whose sectors the lanes' stores fill
    but for fewer than the architecture asks for (`SLOT_LINES`); only in
    blocks of one warp, whose shared memory is the warp's; and only what
    leaves an SM room for the blocks it is to have (`SLOT_AREA_BLOCKS`), the
    largest first, each at the lowest place clear of those it is held with
    (`_placed`).  One is held from the first pass that writes it until it is
    written out, and until the last pass that reads rows of it no register
    holds (`Carry`) has read them.  An output that lies there for those
    alone, since the element's memory may not have it, is written out of the
    same place where that can grow as it takes.  One that passes write under
    a condition lies there where that is one for all of them, and no other
    pass reads it: an element that it does not hold for keeps what it had."""
    plans = lanes.phases or (lanes,)
    orders = slot_orders(section, plans, lanes.carry, context)
    if not slot_lines(context) or lanes.warps != 1:
        return [area for area, _, _ in orders]
    size, columns = section.dtype.size(), lanes.mapping.lanes
    warp, elements = lanes.mapping.width, lanes.mapping.elements
    passes = slot_passes(section, plans)
    tensors = {id(step.dest): step.dest for step in section.steps}
    sliced = {id(p.dest.tensor) for step in section.steps
              for p in step.products if getattr(p.dest, 'sliced', False)}
    found = []
    for t, (first, assigned) in _slot_fresh(passes).items():
        tensor = tensors[t]
        if (tensor.is_tmp or unstored(tensor) or not tensor.is_dense()
                or getattr(tensor, 'row_blocks', None) is not None):
            continue
        writes = [n for n, each in enumerate(passes)
                  if t in each.assigns or t in each.adds]
        if any(each.first != first for each in passes
               if t in each.reads or t in each.adds or t in each.assigns):
            continue
        asked = any(passes[n].when for n in writes)
        if any(passes[n].few for n in writes) or asked and (
                len({passes[n].when for n in writes}) > 1
                or any(t in each.reads for each in passes)):
            continue
        back = _read_back(passes, lanes.carry, tensor)
        lower = [int(x) for x in tensor.bbox.lower()]
        height = int(tensor.bbox.sizes()[0])
        box = set(range(lower[0], lower[0] + height))
        if t in sliced and assigned != box:
            continue
        widths = slot_widths(section, context)
        if assigned == box and height in widths:
            continue
        # A store as wide as the elements' starts and ends allow, down to a
        # number: the lanes' fill the line between them as well.  An element
        # ends behind the room that is its own where the lanes have its last
        # column.
        begin = (first - lower[1]) * height
        tail = (tensor.free_tail(align(tensor)) if begin + columns * height
                == int(tensor.get_actual_volume()) else 0)
        width = next(n for n in (*widths, *range(widths[-1] - 1, 0, -1))
                     if n & n - 1 == 0 and not any(
                         each % (n * size) for each in (
                             align(tensor) or size, begin * size,
                             (columns * height + tail) * size)))
        if _broken(tensor, assigned, widths, size, align(tensor)
                   ) < (_lines_from(context) or 0.0):
            continue
        rows = frozenset(next(each.assigns[t] for each in passes
                              if t in each.assigns))
        area = SlotArea(tensor, first, rows, max(writes), height, width,
                        read=bool(back), asked=asked, reach=widths[-1],
                        tail=tail)
        steps = -(-elements * area.stores(columns) // warp)
        # A lane past the elements' reads one column behind theirs.
        # Written out behind the last pass that writes it.
        found.append((area._replace(room=max(
            area.numbers(steps * warp),
            area.pitch * min(elements * columns + 1, warp)
            + elements * tail)),
            min(writes), max([max(writes) + 1, *back])))
    memory = context.target.hw.local_mem_size_per_sm // size
    taken, there = list(orders), {id(area.tensor) for area, _, _ in orders}
    for each in found:
        if id(each[0].tensor) in there:
            others = [x for x in taken if x[0].tensor is not each[0].tensor]
            grown = _placed([each], others, memory // SLOT_ORDER_BLOCKS)
            taken = grown if len(grown) > len(others) else taken
    taken = _placed([x for x in found if id(x[0].tensor) not in there], taken,
                    memory // _measured(SLOT_AREA_BLOCKS, context, 8))
    return [area for area, _, _ in sorted(taken, key=lambda x: x[1:])]


@dataclass(frozen=True)
class Carry:
    """What a lane of a chained section's slot form holds in registers past
    its passes (`slot_carry`): rows of its column of the element's tensors,
    each a cell `(number, row)`, the number the tensor's in `tensors`.  A
    phase's product steps are one pass and each scaled copy after them is
    one (`slot_passes`)."""

    #: By pass, the cells held into the next.
    keep: Tuple[FrozenSet[Tuple[int, int]], ...]
    #: Those of them the pass that reads them next adds to: what is written
    #: of them waits for it, so that memory is given each once.
    late: Tuple[FrozenSet[Tuple[int, int]], ...]
    #: The most a lane holds in a pass by the plan's estimate, in 32-bit
    #: words.
    registers: int
    tensors: tuple = field(compare=False)
    #: The `id`s of the tensors no memory holds (`unread`) of which some rows
    #: found no room.
    lost: FrozenSet[int] = field(default=frozenset(), compare=False)
    #: The cells that the trips of a series (`Lanes.series`) hand each other,
    #: but for the orders themselves: what they add to of other tensors.
    round: FrozenSet[Tuple[int, int]] = frozenset()

    def found(self, at: int, tensor) -> Set[int]:
        """The rows of a lane's column of `tensor` that pass `at` finds in
        registers."""
        return {i for n, i in (self.keep[at - 1] if at else ())
                if self.tensors[n] is tensor}


class SlotPass(NamedTuple):
    """One pass of a chained section in the slot form: the rows it reads,
    adds to and assigns of its lanes' columns, by the tensor's `id`, the
    column its first lane holds, and what a lane holds for the pass alone,
    in 32-bit words by the plan's estimate -- the rows it reads among it
    where it computes its intermediates a few rows at a time (`whole`,
    `slot_part`) --, the condition it runs under (`model.condition`),
    whether it computes for some of the lanes alone (`few`), and whether it
    is a scaled copy (`copy`).

    A pass that is there for every member of a family (`GroupSection.alike`,
    the number of it `turn`) has in `held` the rows that some of them reads of
    what they all do: read ahead of the first such pass, they are in registers
    until the last, which counts them among its reads and the others do not.
    Of the tensors `sought` the passes read a member's rows when it is at
    hand, wherever they are: any that some member reads, and until the last of
    them."""

    reads: Dict[int, Set[int]]
    adds: Dict[int, Set[int]]
    assigns: Dict[int, Set[int]]
    first: int
    registers: int
    whole: bool = False
    when: FrozenSet = frozenset()
    few: bool = False
    copy: bool = False
    turn: Optional[int] = None
    held: Mapping[int, Set[int]] = MappingProxyType({})
    sought: FrozenSet[int] = frozenset()

    @property
    def loose(self) -> Set[int]:
        """The tensors it writes for some elements or lanes alone: no lane
        holds of them in registers what its element's memory does."""
        return ({*self.adds, *self.assigns} if self.when or self.few
                else set())

    @property
    def single(self) -> bool:
        """Whether what it reads some elements or lanes alone have behind it:
        a copy each lane does for itself where it writes something."""
        return bool(self.when) or self.few and self.copy


def rows_read(section: GroupSection, cones: Cones, rows
              ) -> Dict[int, Set[int]]:
    """The rows a lane reads of its own column of each of the element's
    tensors, by the tensor's `id`, for the output's `rows`: a mixing
    product's at the rows it mixes, an operator product's at the contraction
    indices of its nonzeros."""
    need = cones.need(rows)
    reads: Dict[int, Set[int]] = {}
    for step in section.steps:
        for p in step.products:
            tensor = cones.operand(p).tensor
            if tensor.is_tmp or cones.source(p) is not None:
                continue
            here = {i for i in need.get(id(step), ())
                    if p.rows[0] <= i < p.rows[1]}
            if p.kind is Kind.OPERATOR:
                nonzeros = cones.nonzeros[id(p)]
                here = {k for i in here for k, _ in nonzeros.get(i, ())}
            elif p.kind is Kind.SCALE:
                low, high = _range(p.first, 0)
                here = {i for i in here if low <= i < high}
            reads.setdefault(id(tensor), set()).update(here)
    return reads


def slot_passes(section: GroupSection, plans: Sequence[Optional[Lanes]]
                ) -> List[SlotPass]:
    """The passes of a chained section in the slot form, in order
    (`multi_element._slots`): of each phase the steps that compute its
    output, then its scaled copies one by one, which find in registers what
    those steps and the copies ahead wrote of that output -- under the same
    condition, one right behind the other, or under none.  What is written at
    other columns than the lanes hold (`Product.shift`) no other pass takes
    up, and it is not named."""
    size = 2 if section.dtype is Datatype.F64 else 1
    passes = []
    families: Dict[int, List[int]] = {}
    for phase, plan in zip(section.phases(), plans):
        begun, family = len(passes), section.in_turn(phase)
        # The rows of the output that a pass finds, those that one under the
        # condition of the last finds, and that condition.
        output, held, mine = None, 0, set()
        here, when, few = mine, frozenset(), False
        if phase.main:
            sub = section.phase_section(phase)
            cones = Cones(sub)
            output, first = cones.outputs[0].dest, cones.cols[0]
            few = plan.first is not None
            if few:
                first = plan.first
            rows = [i for i in range(*plan.ranges[0])
                    if cones.rows[0] <= i < cones.rows[1]]
            here = set(cones.written(rows))
            written = ({} if cones.outputs[0].shift
                       else {id(output): set(here)})
            held = len(rows) * size
            assigns = cones.outputs[0].assigns
            when = condition(cones.outputs[0].when)
            mine = set() if when else here
            passes.append(SlotPass(
                rows_read(sub, cones, range(*plan.ranges[0])),
                {} if assigns else written, written if assigns else {},
                first, plan.registers, plan.part > 0 and not at_once(sub),
                when, few))
        else:
            last = phase.scales[-1].dest
            first = min(step.cols[0] for step in phase.scales
                        if step.dest is last)
        for n, step in enumerate(phase.scales):
            reads, adds, assigns = {}, {}, {}
            if condition(step.when) != when:
                when = condition(step.when)
                here = set(mine) if when else mine
            for p in step.products:
                rows = set(range(*_range(p.first, 0)))
                read = rows - (here if p.first.tensor is output else set())
                if read:
                    reads.setdefault(id(p.first.tensor), set()).update(read)
                into = adds if p.add else assigns
                if not p.shift:
                    into.setdefault(id(p.dest.tensor), set()).update(rows)
                if p.dest.tensor is output:
                    here |= rows
                    if when:
                        mine -= rows
            # The phase's output stays for the last copy of it.
            later = any(p.first.tensor is output
                        for s in phase.scales[n:] for p in s.products)
            passes.append(SlotPass(reads, adds, assigns, first,
                                   8 + (held if later else 0), when=when,
                                   few=few, copy=True))
        if family is not None:
            families.setdefault(section.alike.index(family), []).extend(
                range(begun, len(passes)))
    read = {id(t): t for step in section.steps for t in step.reads()}
    for turn, mine in families.items():
        # What a lane finds in memory, or in its place in shared memory, for
        # each member that is at hand.
        written = {t for each in passes[:mine[-1] + 1]
                   for t in (*each.adds, *each.assigns)}
        lasting = {t for t, tensor in read.items()
                   if tensor.is_dense() and tensor.row_blocks is None
                   and (unstored(tensor) or t not in written)}
        _take_turns(passes, mine, turn, section.alike[turn], size, lasting)
    return passes


def _take_turns(passes: List[SlotPass], mine: Sequence[int], turn: int,
                alike: Alike, size: int, lasting: Container[int]) -> None:
    """The passes `mine` of `passes`, those of the phases of `alike`, as they
    run for one member after the other.

    What any member reads of the tensors that all of them do is in registers
    from the first to the last, and with it what the one at hand does.  Where
    that is more than registers hold, not of all of them (`SlotPass.sought`),
    the tensor first that takes the most: a lane reads the rows of the member
    at hand then, 56 of the 121 that SeisSol's four faces read at order 6, for
    each once more.  Only of what is there for all of them (`lasting`)."""
    united = {t: alike.united(t) for t in alike.rows}
    uses = {t: [n for n in mine if t in passes[n].reads] for t in united}
    sought: Set[int] = set()

    def registers(n: int) -> int:
        each = passes[n]
        # What a pass that works a few rows at a time holds of them it has
        # counted itself (`slot_registers`).
        counted = sum(len(rows) for t, rows in each.reads.items()
                      if t in united) if each.whole else 0
        return each.registers + size * (sum(
            alike.held(t) if t not in sought else len(alike.rows[t])
            if uses[t] and uses[t][0] <= n <= uses[t][-1] else 0
            for t in united) - counted)
    while max(map(registers, mine)) > SLOT_UNSTORED:
        left = {t: alike.held(t) - len(alike.rows[t]) for t in united
                if t in lasting and t not in sought}
        if not any(left.values()):
            break
        sought.add(max(left, key=left.get))
    load = {n: registers(n) for n in mine}
    for n in mine:
        each = passes[n]
        reads = {t: rows for t, rows in each.reads.items() if t not in united}
        reads.update({t: rows for t, rows in united.items() if n == mine[-1]
                      or t in sought and n in uses[t]})
        passes[n] = each._replace(
            reads=reads, registers=load[n], whole=False, turn=turn,
            held={t: rows for t, rows in united.items() if t not in sought},
            sought=frozenset(sought))


def slot_series(section: GroupSection, plans: Sequence[Optional[Lanes]],
                context) -> Optional[Series]:
    """The phases of a chained section that the slot form has once, the trips
    of a loop (`Options.slot_series`), or None.  Not where a lane needs more
    registers for it than it can name, but for a phase that does as well."""
    asked = context.get_user_options().slot_series
    least = 0 if asked == 'on' else _measured(SLOT_SERIES, context, None)
    if (asked == 'off' or least is None
            or least and slot_code(section, plans) < least):
        return None
    series = series_of(section, plans)
    if series is None:
        return None
    passes = slot_passes(section, plans)
    most = max(SLOT_UNSTORED, *(each.registers for each in passes)) + 4
    one = _as_one(section, plans, passes, series)
    return series if one.registers <= most else None


def _in_series(section: GroupSection, series: Series) -> range:
    """The passes (`slot_passes`) of the phases of a `series`."""
    counts = [bool(phase.main) + len(phase.scales)
              for phase in section.phases()]
    first = sum(counts[:series.first])
    return range(first, first + sum(counts[n] for n in series.phases))


def _orders(section: GroupSection, series: Series) -> Set[int]:
    """The `id`s of what the phases of a `series` compute."""
    phases = section.phases()
    return {id(phases[n].main[-1].dest) for n in series.phases}


def _as_one(section: GroupSection, plans: Sequence[Optional[Lanes]],
            passes: Sequence[SlotPass], series: Series) -> SlotPass:
    """The loop over a `series` as the one pass that it is to all others,
    those of its phases among `passes`: in the registers of the first of them
    with the rows that go round (`Series.held`) and what counts the trips.
    What a trip reads of the one ahead is not named, and of what the first
    one reads the rows that go round -- where no memory has the others, those
    as well."""
    loop = _in_series(section, series)
    size = 2 if section.dtype is Datatype.F64 else 1
    head, operand = passes[loop.start], id(series.operand)
    orders = _orders(section, series)
    adds: Dict[int, Set[int]] = {}
    assigns: Dict[int, Set[int]] = {}
    for n in loop:
        for into, rows in ((adds, passes[n].adds), (assigns,
                                                    passes[n].assigns)):
            for t, mine in rows.items():
                if t not in orders:
                    into.setdefault(t, set()).update(mine)
    low, high = plans[series.first].ranges[0]
    return SlotPass(
        {operand: (set(head.reads[operand]) if unread(series.operand)
                   else set(series.rows))}, adds, assigns, head.first,
        head.registers + (series.held - (high - low)) * size + 2,
        held={operand: set(series.rows)})


def slot_carry(section: GroupSection, plans: Sequence[Optional[Lanes]],
               context, series: Optional[Series] = None) -> Optional[Carry]:
    """What the lanes of a chained section's slot form hold of one pass for a
    later one (`Options.slot_carry`), or None where each reads the element's
    memory: the rows of a column from the pass that reads or writes them to
    the next that reads them, the shortest ways first, as long as no pass
    comes to more than `slot_budget` registers, its own among them.

    What no memory holds (`unread`) goes before all others: what finds no
    room of it (`Carry.lost`) a pass reads in shared memory (`slot_orders`).

    Adding to rows of a tile reads those of the others the section has
    touched as well: the tile is then written whole.  Not a tensor the
    passes hold columns of from another first one on: a lane's column of it
    is another in each.  Nor one that a pass writes for some of the elements
    or lanes (`SlotPass.loose`), and nothing from a pass on that runs for
    some of them alone (`SlotPass.single`): what that reads or computes is
    there where it ran.

    The trips of a `series` are one pass (`_as_one`): what a lane finds in
    registers there it has for all of them, the rows first that the most of
    them add to, and what only they touch is read and written in each.  Of
    the orders each has what the one ahead computed."""
    budget = slot_budget(context)
    if not budget and series is None:
        return None
    size = 2 if section.dtype is Datatype.F64 else 1
    width = slot_widths(section, context)[0]
    every = passes = slot_passes(section, plans)
    loop = None if series is None else _in_series(section, series)
    at, orders = None, set()
    if loop is not None:
        at = loop.start
        orders = {id(series.operand), *_orders(section, series)}
        passes = [*every[:at], _as_one(section, plans, every, series),
                  *every[loop.stop:]]
    # A lane has the registers that the passes of a family take in others.
    budget = budget and max(budget, *(each.registers for each in passes
                                      if each.turn is not None), 0)
    tensors: Dict[int, object] = {}
    for step in section.steps:
        for tensor in (*(p.first.tensor for p in step.products),
                       *(p.second.tensor for p in step.products
                         if p.second is not None), step.dest):
            tensors.setdefault(id(tensor), tensor)
    first: Dict[int, Set[int]] = {}
    for each in every:
        for t in {*each.reads, *each.adds, *each.assigns}:
            first.setdefault(t, set()).add(each.first)
    loose = set().union(*(each.loose for each in every))
    held = [t for t in tensors if len(first.get(t, ())) == 1
            and t not in loose]
    number = {t: n for n, t in enumerate(held)}

    def cells(rows: Dict[int, Set[int]]) -> Set[Tuple[int, int]]:
        return {(number[t], i) for t, mine in rows.items() if t in number
                for i in mine}

    def tile(cell):
        lower = int(tensors[held[cell[0]]].bbox.lower()[0])
        return cell[0], (cell[1] - lower) // width

    # How many of a series' trips add to a tile.
    often = Counter(t for n in loop or ()
                    for t in {tile(cell) for cell in cells(every[n].adds)})
    # The way of each cell from one pass to the next that reads it, together
    # with those of its tensor that go the same -- into a series' trips, that
    # as many of them add to.
    ways: Dict[Tuple[int, int, int, int], Set[Tuple[int, int]]] = {}
    last: Dict[Tuple[int, int], int] = {}
    tiles: List[Set[tuple]] = []
    for z, each in enumerate(passes):
        adds = cells(each.adds)
        tiles.append({tile(cell) for cell in adds})
        mine = cells({t: rows for t, rows in each.reads.items()
                      if t not in each.sought}) | adds | {
            cell for cell in last if tile(cell) in tiles[z]}
        for cell in mine:
            if cell in last:
                ways.setdefault((last[cell], z, cell[0], -often[tile(cell)]
                                 if z == at else 0), set()).add(cell)
        if z == at:
            # What the trips compute of the orders, and of what else nothing
            # held ahead of them, is there in the trip.
            gone = cells(each.assigns) - mine | {
                cell for cell in last if held[cell[0]] in orders}
            last = {cell: z if cell in mine else a
                    for cell, a in last.items() if cell not in gone}
        elif not each.single:
            last.update((cell, z) for cell in mine | cells(each.assigns))
    load = [each.registers for each in passes]
    # By pass, what ways accepted so far bring it: a cell that one under a
    # condition reads goes on from where that found it.  What the members of
    # a family read is in the registers of their passes anyway.
    there: List[Set[Tuple[int, int]]] = [cells(each.held) for each in passes]
    keep: List[Set[Tuple[int, int]]] = [set() for _ in passes]
    late: List[Set[Tuple[int, int]]] = [set() for _ in passes]
    lost = {t for t, tensor in tensors.items() if unread(tensor) and (
        t not in number or any(t in each.sought for each in passes))}
    kept_alone = False
    for (a, z, n, _), way in sorted(ways.items(), key=lambda item: (
            item[0][0] == at, not unread(tensors[held[item[0][2]]]),
            item[0][1] - item[0][0], item[0][3], len(item[1]), item[0])):
        if a == at:
            # Behind a series only what the trips had in registers.
            way = way & there[at]
        # A pass that holds the rows it reads by itself has them in its own.
        within = range(a + 1, z if passes[z].whole and all(
            i in passes[z].reads.get(held[n], ()) for _, i in way) else z + 1)
        cost = {p: len(way - there[p]) * size for p in within}
        alone = unread(tensors[held[n]])
        # They come first: with one of them held, the rest may come to as
        # much as the pass that holds the most of them.
        kept_alone = kept_alone or alone
        most = (slot_budget(context, True) if alone
                else max(budget, *load) if kept_alone else budget)
        if any(load[p] + cost[p] > most for p in within
               if cost[p] or passes[p].turn is None):
            if alone:
                lost.add(held[n])
            continue
        for p in within:
            load[p] += cost[p]
            there[p] |= way
        for p in range(a, z):
            keep[p] |= way
            late[p] |= {cell for cell in way if tile(cell) in tiles[z]}
    around: Set[Tuple[int, int]] = set()
    if loop is not None:
        # The passes of the trips one by one, from the last to the first: what
        # a later one takes stays, and of an order what the next trip does.
        into = {cell for cell in keep[at - 1] if held[cell[0]] not in orders
                } if at else set()
        needed, waiting = keep[at], late[at]
        inner = []
        handed: Set[Tuple[int, int]] = set()
        for n in reversed(loop):
            each = every[n]
            inner.append((needed | handed, waiting))
            around |= needed & (cells(each.adds) | cells(each.assigns))
            added = {tile(cell) for cell in cells(each.adds)}
            behind = {cell for cell in into if tile(cell) in added}
            needed = needed | behind | into & cells(each.reads)
            waiting = waiting | behind
            if not each.copy:
                handed = cells({t: rows for t, rows in each.reads.items()
                                if t in orders})
        keep[at:at + 1] = [kept for kept, _ in reversed(inner)]
        late[at:at + 1] = [left for _, left in reversed(inner)]
        lost = {t for t, tensor in tensors.items() if unread(tensor)}
    return Carry(tuple(map(frozenset, keep)), tuple(map(frozenset, late)),
                 max(load), tuple(tensors[t] for t in held), frozenset(lost),
                 frozenset(around))


def read_again(section: GroupSection, plans: Sequence[Optional[Lanes]],
               carry: Optional[Carry]) -> Tuple[FrozenSet[int], ...]:
    """By pass (`slot_passes`), the tensors, by `id`, of which it reads rows
    of its lanes' columns in memory that a pass ahead of it has read or
    written: those that no register holds for it (`Carry`)."""
    seen: Dict[int, Set[int]] = {}
    again = []
    for at, each in enumerate(slot_passes(section, plans)):
        # A row that the lane chooses the compiler takes for no other one.
        rows = {t: set(mine) for t, mine in each.reads.items()
                if t not in each.sought}
        for t, mine in each.adds.items():
            rows.setdefault(t, set()).update(mine)
        held: Dict[int, Set[int]] = {}
        for n, i in (carry.keep[at - 1] if carry is not None and at else ()):
            held.setdefault(id(carry.tensors[n]), set()).add(i)
        again.append(frozenset(
            t for t, mine in rows.items()
            if (mine - held.get(t, set())) & seen.get(t, set())))
        for t, mine in (*rows.items(), *each.assigns.items()):
            seen.setdefault(t, set()).update(mine)
    return tuple(again)


def _slots_plan(section: GroupSection, context, chained: bool = False,
                lead: Optional[Range] = None) -> Tuple[Optional[Lanes], str]:
    """The slot form's plan of a section of one output (`slots_plan`), or of
    a phase of a `chained` one, on lanes laid out for the columns `lead`
    where that is not None: the lanes of columns that the output does not
    have compute what no element takes."""
    if len(section.outputs) != 1:
        return None, (f'the slot form writes one output, not '
                      f'{len(section.outputs)}')
    cones = Cones(section)
    first, last = cones.cols
    few = lead is not None and lead != cones.cols
    if few:
        first, last = lead
    quantities = last - first
    width = slot_width(context)
    if quantities > width:
        return None, (f'an element\'s {quantities} columns are more than '
                      f'the {width} lanes of a warp')
    bound = slot_rows(context)
    if bound is not None and cones.rows[1] > bound:
        return None, (f'an output of {cones.rows[1]} rows, more than the '
                      f'{bound} the slot form takes on '
                      f'{getattr(context.target.hw, "vendor", None)} '
                      f'(`slot_rows`): its code past the instruction cache')
    most = lane_literal_cap(context) if lane_literals(context) else None
    copied = copy_refusal(section, cones, fewer=True)
    if copied is not None:
        return None, copied
    for step in section.steps:
        for p in step.products:
            if p.kind is Kind.MIXING:
                mixed = p.first.tensor
                # An intermediate a scaled copy or an operator step computes:
                # each lane holds its column, and the shuffles bring its
                # other columns as they bring a loaded operand's
                # (`Cones.mixed_rows`) -- the corrector's jump, and the
                # element's degrees of freedom on a face.  A mixing step's
                # not: a lane computes that a row at a time.
                source = cones.source(p)
                if mixed.is_tmp:
                    if source is None or source.kind is Kind.MIXING:
                        kind = 'no' if source is None else source.kind.value
                        return None, (
                            f'{mixed.alias}, an intermediate, is mixed: the '
                            f'slot form shuffles the column a lane holds of '
                            f'a scaled copy or an operator step, not of the '
                            f'{kind} step that writes it')
                if p.depth[0] != first or p.depth[1] > last:
                    return None, (f'{mixed.alias} mixes columns {p.depth}, '
                                  f'not the first of the output\'s '
                                  f'{(first, last)}')
                continue
            if p.kind is Kind.SCALE and p.dest.tensor.is_tmp:
                continue
            if p.kind is not Kind.OPERATOR:
                return None, 'the slot form takes no scaled copy'
            operator = p.first.tensor
            if not operator.has_values():
                return None, (f'{operator.alias}: no numbers to walk the '
                              f'nonzeros of')
            if most is not None and sum(len(v) for v in cones.nonzeros[
                    id(p)].values()) > most:
                return None, (f'{operator.alias}: more nonzeros than the '
                              f'{most} literals an operator may take '
                              f'(`inline_constants`)')
    mapping = split_mapping(quantities, quantities, width)
    depth = max((p.depth[1] - first for step in section.steps
                 for p in step.products if p.kind is Kind.MIXING),
                default=quantities)
    mixed = {id(p.first.tensor): p.first.tensor for step in section.steps
             for p in step.products if p.kind is Kind.MIXING}
    exchange = plan_exchange(
        mapping, slot_needs(section, mapping, first), depth,
        [slot_needs(section, mapping, first, t) for t in mixed.values()])
    plan = Lanes(1, (cones.rows,), 0, 1, (), mapping, exchange)
    part = slot_part(section, context, chained)
    registers = slot_registers(section, plan, part)
    return dataclasses.replace(
        plan, registers=registers, part=part, first=first if few else None,
        units=slot_warps(context, mapping.elements, registers)), ''


@dataclass(frozen=True)
class SplitChoice:
    """Where `Options.accuracy` `ffma`'s `auto` takes the high-order tile in
    a split of FFMA's class or better over the tile row's fallback
    (`FORM_CHOICES`, `auto_plan`, `ffma_split`): the section
    (`slot_signature`), its element types, the architectures by prefix,
    the split (`SPLITS`), and the measurement -- the tile in the split and
    the fallback, each against its job's per-element kernel."""
    signature: Tuple[bool, int, int, int, bool]
    dtypes: Tuple[Datatype, ...]
    archs: Tuple[str, ...]
    split: str
    why: str


#: The tile rows (`FORM_CHOICES`) whose tile `accuracy=ffma` would take in a
#: split, over the row's fallback: the first row that matches.  Empty: on
#: NVIDIA no split is of FFMA's class.  The engines truncate every sum
#: toward zero, so a split's error has a sign -- the tz2 model's beta, the
#: error along the result, -2.6e-8 for the least of the tile's plans at o8
#: -- and adds up over a run's time steps where FFMA's rounding to nearest
#: does not: `better`'s tile, 0.4 to 0.8 of FFMA's error a kernel, landed
#: near ffma's distance from F64 over whole SeisSol runs at o8 but 40 times
#: it in the fault's Vr at o6 (Horizon 135230, 135913).  The rows it held
#: (the volume at o8 to o12 on GB200 in 6xbf16/block, at o10 and o12 on
#: GH200 in 6xbf16/2) did not fire on SeisSol's builds besides, whose stars
#: are stored sparse.  A row comes back with a split whose sums do not
#: truncate -- slices on a common exponent, whose K-sums the accumulator
#: holds exactly -- or with whole runs against F64 that put the split at
#: FFMA's distance, at the orders and on the targets it names.
FFMA_SPLITS: Tuple[SplitChoice, ...] = ()

#: The output's rows past which a section counts as long for the slot form's
#: grid (`slot_one_round`): o6's 56 and not o4's 20.
SLOT_AHEAD_ROWS = 32

#: The registers a column of the output takes up to which the slot form reads
#: it ahead of its walk (`slot_read`): of a chained section or one that mixes
#: on four faces, and of any other.
SLOT_HELD = (56, 84)

#: The architectures, by prefix, whose own measurement the slot form's grid
#: follows where it differs from GB200's (`slot_one_round`): GH200's.  Every
#: other target takes GB200's, measured as well, and the newer of the two.
SLOT_GH200_RULES = ('sm_90',)


def _slot_shape(section: GroupSection) -> Tuple[bool, bool]:
    """What the slot form's grid goes by (`slot_one_round`): whether a
    section holds the columns its operator steps compute -- the fluxes'
    faces, the derivative's orders, an operator step's output read by a later
    product -- and whether its output is long (`SLOT_AHEAD_ROWS`)."""
    cones = Cones(section)
    held = any((cones.source(p) is not None
                and cones.source(p).kind is Kind.OPERATOR)
               for step in section.steps for p in step.products)
    return held, cones.rows[1] > SLOT_AHEAD_ROWS


def _gh200_rules(context) -> bool:
    arch = str(getattr(context.target.hw, 'model', ''))
    return any(arch.startswith(a) for a in SLOT_GH200_RULES)


#: Where a lane's accesses of 32 bytes lose to those of 16 (`slot_widths`):
#: SeisSol's flux over an element's own four faces in one section -- a mixing
#: product each --, whose rows read stay in registers over all of them.  By
#: the operator products of a face -- one where its matrices are multiplied
#: ahead, two where they are not --, the element type and the output's
#: columns, the rows of the output from which on.  Over the time with 16 bytes
#: on GB200, in launches of 2048 to 4096, 8192 to 16384 and from 65536
#: elements on (Horizon 157672 to 157674):
SLOT_NARROW = (
    # 1.57, 2.04 and 2.27 at o6, where the compiler spills 2 kB a lane for
    # it, 0.97, 1.07 and 1.17 at o7 and 1.12, 1.02 and 0.97 at o8.
    (1, Datatype.F64, MANY, 56),
    # 1.10, 1.66 and 1.91 at o7, acoustic, and 0.90, 1.00 and 0.97 at o8.
    (1, Datatype.F64, FEW, 84),
    # 1.12, 1.27 and 1.27 at o7; at o8 0.98, 0.98 and 0.97.
    (1, Datatype.F32, MANY, 84),
    # 0.94, 1.01 and 1.06 at o7 and 1.04, 0.99 and 0.99 at o8; acoustic
    # 0.97, 1.16 and 1.43, and 1.01, 0.94 and 0.96.  At o6 0.92, 0.85 and
    # 0.81.
    (2, Datatype.F64, (1, 32), 84))


def _slot_narrow(section: GroupSection) -> bool:
    """Whether `SLOT_NARROW` has a row for the section.  The nodal branch's
    corrector mixes over four faces as well, a trace of each and not the
    element's rows (`lanes_only`): 0.91 of the time with 32 bytes at o6 in
    F64."""
    chained, mixing, operators, rows, _ = slot_signature(section)
    if chained or mixing != 4 or lanes_only(section) is not None:
        return False
    return any(operators == factors * mixing and dtype is section.dtype
               and rows >= least
               and columns[0] <= output_columns(section) <= columns[1]
               for factors, dtype, columns, least in SLOT_NARROW)


def slot_widths(section: GroupSection, context) -> Tuple[int, ...]:
    """How many rows of a column a lane of the slot form takes in one access,
    the widest first (`Options.slot_access`)."""
    size = section.dtype.size()
    asked = context.get_user_options().slot_access
    most = context.target.widest_access if asked == 'auto' else int(asked)
    if asked == 'auto' and most > 16 and _slot_narrow(section):
        most = 16
    return tuple(max(1, n // size) for n in (32, 16) if n <= most)


def slot_part(section: GroupSection, context, chained: bool = False) -> int:
    """How many rows at a time a pass of the slot form computes the
    intermediates it mixes (`Options.slot_part`), 0 for all: where every step
    into the output mixes one, and under `auto` in a phase of a `chained`
    section alone, whose later phases need the registers."""
    asked = context.get_user_options().slot_part
    if asked == 'off' or not all(
            step.kind is Kind.MIXING and all(
                p.first.tensor.is_tmp for p in step.products)
            for step in Cones(section).outputs):
        return 0
    return int(chained) if asked == 'auto' else asked


def at_once(section: GroupSection) -> bool:
    """Whether a pass that computes a few rows of its output at a time
    (`slot_part`) writes each as soon as it has it: where it assigns an output
    that a lane stores a number at a time (`Tensor.row_blocks`, `turned`),
    whose rows wait for no other of their tile."""
    steps = Cones(section).outputs
    return (len(steps) > 0 and steps[0].dest.row_blocks is not None
            and steps[0].assigns)


def rows_in_turn(section: GroupSection, cones: Cones, rows) -> List[int]:
    """The output's `rows` in the order of the rows they are computed from:
    what is read of those, a tile, is done with behind the last it goes
    into."""
    order: Dict[int, int] = {}
    turn = {}
    for i in rows:
        read = rows_read(section, cones, range(i, i + 1))
        turn[i] = min(((order.setdefault(t, len(order)), min(mine))
                       for t, mine in read.items() if mine),
                      default=(-1, -1))
    return sorted(turn, key=lambda i: (turn[i], i))


def slot_ahead(section: GroupSection, context) -> bool:
    """Whether a trip of the slot form reads the small operands of all its
    products at its head, a fence of the schedule behind the reads
    (`_SlotTrip.ahead`): a flux over several faces that mixes the element on
    each, behind the operator that takes it there (`reassociate.fewest`).
    Read where they are used they are a wait for memory a face, one behind
    the other.

    localFluxAll in two factors on GB200, elastic and acoustic, the time over
    that with the reads where they are used (Horizon 157568-157570): with a
    column of the output in up to 112 registers (`SLOT_AHEAD`) -- up to o6,
    and o7 in F32 -- 0.87 to 0.92 in launches of up to 2048 elements and 0.96
    to 1.00 in larger ones, 0.87 to 1.01 a kernel; past that 0.97 to 1.04,
    1.19 at o7 in F64.  On GH200, the mean from 256 to 131072 elements
    (Vista 1272037): 0.75 to 0.80 at o4 in F32 and 0.93 in F64, 0.92 to 0.94
    and 1.01 at o5, 0.94 to 0.98 and 0.95 at o6, where an acoustic element's
    took 1.07 in F32; past that 0.95 to 1.04."""
    most = _measured(SLOT_AHEAD, context, {}).get(section.dtype.size(), 0)
    first, last = Cones(section).rows
    return (not section.chained and last - first <= most
            and mixed_projections(section) > 1)


def slot_read(section: GroupSection, context) -> str:
    """Where the slot form reads the output it adds into
    (`Options.slot_output_read`): as asked, and under `auto` by what the
    output's column held across the walk costs the section.

    Read ahead it comes in while the lane walks, and stays in registers for
    as long: that pays as long as they reach (`SLOT_HELD`), and a flux over
    one face that mixes what its operator took there (`mixed_projections`)
    reads ahead at any length.  Ahead over masked on GB200, 435 kernels of
    SeisSol at orders 2 to 8 in launches of up to 4096 elements and in
    larger ones (Horizon 157672 to 157675, 157692 and 157693):

        registers      20        40        56        84        112       240
        four faces     .90/.95   .94/.95   .97/.99   1.02/1.03 1.06/1.12 1.07/1.07
        chained        the same text                 1.04/1.00           1.08/1.05
        one, mixed     .84/.98   .86/.97   .94/1.03  .98/1.02  .96/.87   .68/.77
        others         .89/.95   .93/.98   .94/.98   .96/.97   1.00/1.02 1.09/1.19

    The rule leaves 1.007 of the better of the two in the mean, 1.063 at the
    worst.  On GH200, over 386 kernels in blocks of one warp, on data the
    cache does not hold (Vista 1271265), it leaves 1.011 in launches of 512
    to 4096 elements and 1.020 in larger ones, the best one of its form
    fitted there 1.011 and 1.013: a flux over one face at o8 in F64, 240
    registers, wants its output masked -- which `auto` builds per element."""
    asked = context.get_user_options().slot_output_read
    if asked != 'auto':
        return asked
    chained, mixing, _, rows, _ = slot_signature(section)
    if not chained and mixing == mixed_projections(section) == 1:
        return 'ahead'
    most = SLOT_HELD[0 if chained or mixing == 4 else 1]
    return 'ahead' if rows * section.dtype.size() <= 4 * most else 'masked'


def slot_one_round(group: Optional['ElementGroup'], context) -> bool:
    """Whether a kernel's grid covers the batch in one round where nobody
    asked (`Options.one_round_grid` `auto`): where it takes the slot form --
    on GH200 (`SLOT_GH200_RULES`) always, elsewhere where its section holds
    columns or its output is long (`_slot_shape`).  The occupancy grid is
    the alternative.

    One round saved on GH200 (Vista 1161223) the derivative 5-14 %, the
    volume 2-6 % at o4 and 4-8 % at o6 read masked, localFlux 7-9 % at o4 in
    F64 -- and cost localFluxAll 4 % at o4 in F64, the sparse-star volume
    3 % at o6 in F32.  On GB200 (Horizon 102368) it saved the volume 2-6 % at
    o6, localFlux and localFluxAll in F32 7-9 % at o4, localFlux in F64 5 %,
    the derivative 5-10 % at o6 in F32 and with the stars sparse -- and cost
    the volume 5 % at o4, the sparse-star volume 2-3 % at o4 and 3 % at o6
    in F32, the derivative 5 % at o6 in F64 with the stars dense,
    localFluxAll 5 % at o4 in F64; the derivative at o4 within 2 % either
    way."""
    if group is None or group.lanes is None or group.lanes.mapping is None:
        return False
    if _gh200_rules(context):
        return True
    held, long = _slot_shape(group.section)
    return held or long

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Whether and how a section takes the layout: the fill rule (`fill`), the
rows measured for it (`measured`) and `auto` (`auto_plan`), and the plan of a
kernel (`plan`), each refusal with its reason."""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Sequence, Tuple

from tensorforge.common.basic_types import Datatype
from tensorforge.plan.element_group.alike import written_once
from tensorforge.plan.element_group.engines import (
    BF16X6_BLOCK_PLAN, BF16X6_PLAN, MMA_WARPS, OPERATOR_WARPS, PRODUCER_SLOTS,
    PRODUCER_WARPS, WARPGROUP_WARPS, bf16x6_2_plan, engine_elements, halvable,
    _halved, prefer_mma_sync, roles_asked, split_of, tf32_operands,
    tf32_refusal)
from tensorforge.plan.element_group.lanes import (
    Lanes, fma_form, lane_elements, lanes_only, lanes_plan)
from tensorforge.plan.element_group.measured import (
    AUTO_LANES, AUTO_READ_THEN_ADDED, AUTO_SLOTS, AUTO_SLOT_TARGETS,
    DISPATCH_CHOICES, FORM_CHOICES, LANES_ONLY_CHOICES, LANES_ONLY_KINDS,
    MEASURED, STAND_IN, TILE_ARCHS, WORK_SPAN, DispatchChoice, FormChoice,
    LanesOnlyChoice, _states)
from tensorforge.plan.element_group.model import (
    ASYNC_LOWERINGS, BF16X6_2, BF16X6_BLOCK, HALVES, MATRIX_LOWERINGS,
    MIN_ELEMENTS, SHARED_RESERVE, TARGETS, WARP_LANES, Cones, GroupSection,
    accuracy_asked, mixed_projections, mixes_intermediate, operator_numbers,
    operator_work, output_columns, raises_orders, read_then_added,
    separate_results, slot_signature, unstored, why_unread)
from tensorforge.plan.element_group.reading import classify
from tensorforge.plan.element_group.slots import (
    row_lanes, slot_lines, slot_passes, slots_plan)
from tensorforge.plan.element_group.tile import (
    ElementGroup, asynchronous, ffma_split, lower, output_asked, _output_twins,
    prepared, ring_asked, roles_refusal, scaled_product, shared_bytes, split,
    split_chosen, star_asked, streamed, table_elements, tile_asked, tile_plan,
    tile_refusal, tile_restart, tile_split, tiled)
from tensorforge.plan.element_group.turned import stored_as


def _halves_order(lowerings: Sequence[GroupSection]) -> List[GroupSection]:
    """`fill`'s lowerings again with A in TF32 halves (`_halved`), in its
    order of preference: the inputs' second stage first, and within each
    stage, a run of lowerings at a time, as many of A's buffers in halves as
    the run's sections hold first, each count over the run in its order --
    a section whose star step is folded (`fuse`) holds A in no buffer and
    keeps its place between the runs.  So where the fold is refused for one
    of B's tilings (`fuse_refusal`: B streamed through the converting
    ring), that tiling takes the halves in its place, behind the folded ones
    ahead of it and ahead of those behind it.  On the asynchronous engines
    a run's tilings of B in halves come before those of B whole, whatever
    the count: B whole is B in TF32 there (`multi_element._terms`), and A's
    halves spare work, not precision."""
    out: List[GroupSection] = []
    for doubled in sorted({t.doubled for t in lowerings}, reverse=True):
        run: List[GroupSection] = []

        def flush():
            parts = ([[t for t in run if split(t)],
                      [t for t in run if not split(t)]]
                     if run and asynchronous(run[0]) else [list(run)])
            for part in parts:
                most = max((len(halvable(t)) for t in part), default=0)
                out.extend(_halved(t, n) for n in range(most, -1, -1)
                           for t in part)
            run.clear()
        for t in lowerings:
            if t.doubled != doubled:
                continue
            if t.star:
                flush()
                out.append(t)
            else:
                run.append(t)
        flush()
    return out


def row_notes(group: 'ElementGroup') -> List[str]:
    """What the kernel's comment says of the parts of its section that the
    lanes take by rows (`GroupSection.rows`, `tail`): how many operations
    that are, or why there is no place for them."""
    section = group.section
    if not section.by_rows:
        return [f'none taken: {group.row_note}'] if group.row_note else []

    def said(part, where, tensors, what):
        return (f'{len(part.steps)} operations by rows {where} the lanes\' '
                f'columns, {part.rows} rows of each of a warp\'s '
                f'{group.elements} elements, and what they {what} its shared '
                f'memory: ' + ', '.join(t.alias for t, _ in tensors))
    return ([said(section.rows, 'ahead of', section.rows.handed, 'leave in')]
            if section.rows else []) + (
        [said(section.tail, 'behind', section.tail.given, 'find in')]
        if section.tail else [])


def alike_notes(group: 'ElementGroup') -> List[str]:
    """What the kernel's comment says of the phases that are there once for
    all members of a family (`GroupSection.alike`): under which conditions an
    element goes through them, and of what a lane reads the rows of the member
    that is at hand (`SlotPass.sought`)."""
    section = group.section
    if not section.alike:
        return []
    names = {id(t): t.alias for step in section.steps for t in step.reads()}
    sought = {each.turn: ', '.join(sorted(names[t] for t in each.sought))
              for each in slot_passes(section, group.lanes.phases)}

    def said(when):
        return ' '.join(
            f'{"!" if flag.negated else ""}{flag.view.tensor.alias}'
            + ('' if flag.bit is None else f'[{flag.bit}]') for flag in when)
    return [f'{each.end - each.first} operations once for '
            f'{len(each.whens)} members of a family, which an element goes '
            f'through one after the other: ' + ' | '.join(map(
                said, each.whens)) + (
                    f'; {sought[n]} by the rows of the one at hand'
                    if sought[n] else '')
            for n, each in enumerate(section.alike)]


def roles_notes(group: 'ElementGroup', context) -> List[str]:
    """What the kernel's comment says of the block's roles where the options
    ask for them (`Options.matrix_roles`): the warps each role takes and
    what it does, or why the block runs in none -- the section's refusal,
    or, where its own plan would take them, the fill rule's choice of
    another plan (`fill`)."""
    asked = roles_asked(context)
    if asked == 'off':
        return []
    section = group.section
    if section.roles:
        e = group.elements
        mma = e + OPERATOR_WARPS
        return [f'the block in three roles, meeting on the rings and on a '
                f'named barrier each: warps 0 to {e - 1} stage their '
                f'elements and compute A into the folded star\'s ring '
                f'(star), warp {e} fills B\'s prepared ring by bulk copies '
                f'(operator), warps {mma} to {mma + MMA_WARPS - 1} issue the '
                f'products and add D into the outputs (mma)']
    why = roles_refusal(dataclasses.replace(section, roles=asked), context)
    if why is None:
        why = ('the roles\' plan does not fit the group the fill rule '
               'chose, which this one does')
    return [f'matrix_roles={asked} declined: {why}']


def fill(section: GroupSection, context,
         form: Optional[str] = None) -> Tuple[Optional[ElementGroup], str]:
    """The fill rule: the group's size for `section` on the context's
    target, or None and why not.

    Only on the targets the layout is written for (`TARGETS`).  The lanes
    form where it is asked for -- `form`, else the option's (`fma_form`) --
    and the section fits it (`lanes_plan`): a group of a warp's lanes
    (`lane_elements`), an element each.  Its slot form likewise
    (`slots_plan`): a warp's elements, several lanes each, in each of the
    block's warps.  The high-order tile (`tile_plan`) where the options ask
    for it (`Options.matrix_tile` `high`), ahead of the forms below, and
    alone where `form` is `tile` -- `auto`'s table's (`FORM_CHOICES`) or
    the request's under `off` and `auto` (`plan`).
    Otherwise the size is the table's (`table_elements`) where the block
    holds it, halved while it does not -- in shared memory, in threads --
    and `MIN_ELEMENTS` the last size tried.  Each step's lowering is the
    target's (`lower`): the matrix tiling, its inputs in a second stage, A
    in TF32 halves in as many of its buffers as fit (where `HALVES` is
    on), and B in TF32 halves, at the sizes where those fit, in that order
    of preference; where no group of the tiling fits -- its padded stages
    take room the FMA forms do not -- the FMA forms'.  The group carries
    the section lowered."""
    target = context.target
    hw = target.hw
    if (target.backend, getattr(hw, 'vendor', None)) not in TARGETS:
        return None, (f'the multi-element layout is written for CUDA on '
                      f'NVIDIA, HIP on AMD and DPC++ under SPMD on Intel, '
                      f'not {target.backend} on {hw.vendor}')
    options = context.get_user_options()
    # The batch loop's `Trip.ELEMENT_GROUP` takes neither.
    if options.launch_control:
        return None, ('the launch-control work queue hands out elements, '
                      'not groups')
    if int(options.stack_elements) > 1:
        return None, (f'a trip of {options.stack_elements} stacked elements '
                      f'is no element group')
    # What the lanes forms take alone (`lanes_only`): where the form asked
    # for refuses it, its own reason.
    local = lanes_only(section)
    if (form or fma_form(context)) == 'slots':
        for each in written_once(section, context):
            slots, why = slots_plan(each, context)
            if slots is not None:
                return ElementGroup(slots.mapping.elements * slots.units,
                                    lower(each, context, lanes=True), 0,
                                    slots), ''
        if section.chained:
            return None, why
        if local is not None:
            return None, why
    if (form or fma_form(context)) == 'lanes':
        lanes, why = lanes_plan(section, context)
        if lanes is not None:
            return ElementGroup(lane_elements(context),
                                lower(section, context, lanes=True), 0,
                                lanes), ''
        if section.chained:
            return None, why
        if local is not None:
            return None, why
    if section.chained:
        # The warp form stages an element's operands ahead of its steps and
        # writes an output's tiles whole: neither reads back an output, nor
        # leaves the rest of an assigned window as it is.
        return None, ('a chained section is the lanes form\'s alone (its '
                      'phases one after another, `GroupSection.phases`)')
    if local is not None:
        return None, local
    left_out = next((t for t in section.outputs if t.optional), None)
    if left_out is not None:
        # They write an output through a table of the group's pointers, or
        # read it back to add to it.
        return None, (f'{why_unread(left_out)}, and only the lanes forms ask '
                      f'whether there is a place for it')
    budget = hw.max_local_mem_size_per_block - SHARED_RESERVE
    # The high-order tile ahead of everything where the options ask for it
    # and the section takes it (`tile_plan`); where it does not, the plans
    # below, and `plan` says why in the group (`tile_notes`).  As a form of
    # its own, the tile or why not.
    if form == 'tile' or tile_asked(context) == 'high':
        found, why = tile_plan(section, context, budget)
        if found is not None:
            return found, ''
        if form == 'tile':
            # An F64 section's steps are DMMA's: the refusal's own words
            # rather than their count.
            return None, (tile_refusal(section, context)
                          if section.dtype is not Datatype.F32 else why)
    scaled = scaled_product(section)
    if scaled is not None:
        # The lanes form and its slot form scale a product by its factor
        # (`compute.multi_element._LaneTrip`), and the high-order tile
        # (`_star_numbers`); the warp form and the matrix tilings do not
        # yet.
        return None, (f'{scaled}, a scaled product, is the lanes forms\' '
                      f'and the high-order tile\'s alone so far')
    # The matrix tiling, with B in TF32 halves where that costs no group
    # size -- the halves take twice B's room -- then the FMA forms.  An
    # asynchronous engine's tiling is followed by mma_sync's, for a group
    # it does not take.  Its halves prepared at generation where the
    # options ask (`Options.matrix_ring`) and the operators carry their
    # numbers: resident ones copied once, streamed ones through the
    # prepared ring in place of the converting one.
    asked = ring_asked(context)
    star = star_asked(context)
    output = output_asked(context)
    tilings = [lower(section, context, split=True, prepared=asked,
                     star=star, output=output)]
    if not tiled(tilings[0]):
        tilings = []
    elif split(tilings[0]):
        if asynchronous(tilings[0]):
            # B's halves streamed through a ring ahead of B whole.
            tilings.append(lower(section, context, split=True,
                                 streamed=True, prepared=asked, star=star,
                                 output=output))
            # Where the star step folded, the same tilings without the fold
            # behind them: B's halves before the fold, where only the
            # unfolded ones leave the group room -- B whole is B in TF32
            # on these engines (`multi_element._terms`), which the fold
            # does not take (`fuse_refusal`).
            tilings += [lower(section, context, split=True,
                              streamed=streamed(t), prepared=asked,
                              output=output)
                        for t in list(tilings) if t.star]
        if not asynchronous(tilings[0]) or tf32_operands(context):
            # B whole: mma_sync splits it where it reads it; the
            # asynchronous engines read it in TF32 alone, which only the
            # option lets a plan do (`tf32_refusal`).
            tilings.append(lower(section, context, star=star,
                                 output=output))
    candidates = [(tilings, None)] if tilings else []
    if tilings and asynchronous(tilings[0]):
        held = [lower(section, context, split=True, engine='mma_sync',
                      output=output)]
        if split(held[0]):
            held.append(lower(section, context, engine='mma_sync',
                              output=output))
        candidates.append((held, 'mma_sync'))
    candidates.append(([lower(section, context, matrix=False)], None))
    # Each again with the inputs in one stage, where the options ask for a
    # second: a group the second stage would halve is worth more than it.
    for lowerings, engine in candidates:
        lowerings += [lower(section, context, matrix=tiled(t),
                            split=split(t), engine=engine,
                            streamed=streamed(t), double=False,
                            prepared=prepared(t), star=t.star,
                            output=output)
                      for t in lowerings if t.doubled]
        # Each tiling on mma_sync again with A in TF32 halves (`_halved`)
        # where the layout's switch takes them (`HALVES`), in as many of its
        # buffers as fit first -- the walk reads an A tile for every tile of
        # B it keeps an M group over, so a buffer's halves spare many more
        # splits than B's -- and at each count B's halves first; the second
        # stage, where the options ask for it, before either.  An
        # asynchronous engine's where `Options.matrix_star` asks for them
        # (`_halves_order`: a folded star keeps its place, and a tiling the
        # fold was refused for takes the halves there).
        if tiled(lowerings[0]) and (
                star_asked(context) in ('halves', 'engine')
                if asynchronous(lowerings[0]) else HALVES):
            lowerings[:] = _halves_order(lowerings)
        # Ahead of all of them, the first through a producer's ring, the
        # deepest that fits first: the producer's trips run ahead of the
        # element warps' (`producer_refusal`).
        first = lowerings[0]
        keep = int(getattr(context.get_user_options(), 'element_registers',
                           0) or 0)
        rings = [lower(section, context, matrix=tiled(first),
                       split=split(first), engine=engine,
                       streamed=streamed(first), ring=slots, registers=keep,
                       prepared=prepared(first), star=first.star,
                       output=output)
                 for slots in PRODUCER_SLOTS]
        lowerings[:0] = [r for r in rings if r.ring]
        # Ahead of them, the block in its three roles where the options ask
        # and the section takes them (`roles_refusal`): B streamed through
        # the prepared ring, which the operator role fills.
        if roles_asked(context) != 'off' and asynchronous(first):
            roled = lower(section, context, split=True, streamed=True,
                          prepared=ring_asked(context), star=first.star,
                          roles=roles_asked(context))
            lowerings[:0] = [roled] if roled.roles else []
        # Each with D added by bulk reductions where the options ask
        # (`Options.matrix_output`), then as it was: the staged columns
        # take room the reductions a cell do not, and where they would cost
        # the group its size -- or another of its lowering's choices --
        # the group keeps them, and its comment says why (`output_notes`).
        lowerings[:] = [twin for t in lowerings
                        for twin in _output_twins(t)]
        # No plan that reads an operand of an F32 section in TF32 alone,
        # unless the options let it (`tf32_refusal`).
        lowerings[:] = [t for t in lowerings
                        if tf32_refusal(t, context) is None]
    candidates = [(lowerings, engine) for lowerings, engine in candidates
                  if lowerings]

    def first_fit(lowerings):
        elements = table_elements(lowerings[0])
        while True:
            for lowered in lowerings:
                if held_off_sum(lowered) is not None:
                    continue
                # The asynchronous engines' own sizes (`engine_elements`).
                taken = engine_elements(lowered, elements)
                if taken is None:
                    continue
                if lowered.registers:
                    # Whole warpgroups of element warps, as `setmaxnreg`
                    # moves a warpgroup's registers.
                    taken -= taken % WARPGROUP_WARPS
                    if not taken:
                        continue
                need = shared_bytes(lowered, taken)
                warps = taken + (0 if not lowered.ring else WARPGROUP_WARPS
                                 if lowered.registers else PRODUCER_WARPS)
                if lowered.roles:
                    warps += OPERATOR_WARPS + MMA_WARPS
                if (need <= budget
                        and 32 * warps <= hw.max_threads_per_block):
                    return ElementGroup(taken, lowered, need)
            if elements <= MIN_ELEMENTS:
                return None
            elements = max(MIN_ELEMENTS, elements // 2)

    for i, (lowerings, engine) in enumerate(candidates):
        group = first_fit(lowerings)
        if group is None:
            continue
        held = (candidates[i + 1] if i + 1 < len(candidates)
                and candidates[i + 1][1] == 'mma_sync' else None)
        if engine is None and held is not None \
                and asynchronous(group.section):
            # The target's asynchronous engine with every operand in both
            # halves, against mma_sync, which splits B where it reads it:
            # the larger group (`prefer_mma_sync`, the cost model's to
            # replace), up to the engine's own lane limit.
            other = first_fit(held[0])
            # The most the engine takes of the section in the lowering the
            # fill rule chose -- its lanes, and whole warpgroups where a
            # producer moves registers (`Options.element_registers`).
            chosen = group.section
            cap = engine_elements(chosen, table_elements(chosen)) or 0
            if chosen.registers:
                cap -= cap % WARPGROUP_WARPS
            if other is not None and prefer_mma_sync(
                    group.elements, other.elements, cap):
                engines = sorted({s.lowering for s in group.section.steps
                                  if s.lowering in ASYNC_LOWERINGS})
                note = (f'{"/".join(engines)} declined: with every operand '
                        f'in both TF32 halves it holds a group of '
                        f'{group.elements}, mma_sync -- B split where it '
                        f'reads it -- {other.elements} (prefer_mma_sync)')
                if not tf32_operands(context):
                    whole = first_fit([lower(section, context, star=star,
                                             output=output)])
                    if whole is not None and whole.elements > \
                            group.elements:
                        note += (f'; B read whole, in TF32 alone, would '
                                 f'hold {whole.elements} '
                                 f'(Options.matrix_tf32_operands)')
                return dataclasses.replace(other, section=dataclasses.replace(
                    other.section, engine_note=note)), ''
        return group, ''
    candidates = [lowerings for lowerings, _ in candidates]
    why = held_off_sum(candidates[-1][0])
    if why is not None:
        return None, why
    return None, (f'the operators and a group of {MIN_ELEMENTS} take '
                  f'{shared_bytes(candidates[-1][0], MIN_ELEMENTS)} B of '
                  f'shared memory, more than the {budget} B a block has: the '
                  f'operator needs to be streamed')


def held_off_sum(section: GroupSection) -> Optional[str]:
    """Why the warp form does not compute `section` in these lowerings, or
    None: one of its steps adds into an intermediate what another wrote, and
    not every lane comes where a lane reads its sum and stores it -- the
    barrier owed between the two has no place there.  The lanes past an FMA
    step's outputs, where those are no whole warps, are held off by a
    condition (`multi_element._chunks`); and each warp of a matrix step makes
    as many trips as it has units."""
    for step in section.steps:
        if step.assigns or not step.dest.is_tmp:
            continue
        if step.lowering in MATRIX_LOWERINGS:
            return (f'a matrix product adds into {step.dest.alias} what '
                    f'another wrote of it, each warp in trips of its own')
        if step.lowering not in ('fma', 'rows'):
            continue
        rows = (step.rows[1] - step.rows[0] if step.terms is None
                else len(step.terms.order))
        if rows * (step.cols[1] - step.cols[0]) % WARP_LANES:
            return (f'a product adds into {step.dest.alias} what another '
                    f'wrote of it, under the condition that holds the lanes '
                    f'past its outputs off')
    return None


def lanes_only_nvidia(section: GroupSection, context) -> bool:
    """Whether `section` is one only the lanes forms take (`lanes_only`) on
    a target of `auto`'s table (`AUTO_SLOT_TARGETS`): no row of
    `FORM_CHOICES` names it (`form_choice`), its own measurements decide
    (`lanes_only_decline`)."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:
        return False
    return lanes_only(section) is not None


def lanes_only_kind(section: GroupSection) -> str:
    """Which of `LANES_ONLY_KINDS` a section only the lanes forms take is."""
    if section.flags:
        return 'foreseen' if raises_orders(section) else 'guarded'
    if any(step.shift for step in section.steps):
        return 'moved'
    if any(stored_as(tensor) is not tensor for tensor in section.outputs):
        return 'turned'
    if section.by_rows:
        if section.tail is not None:
            return 'results'
        return 'evaluated' if separate_results(section) else 'rows'
    if mixes_intermediate(section):
        if not mixed_projections(section):
            return 'mixed'
        return 'joined' if section.chained else 'projected'
    if read_then_added(section) is not None:
        nowhere = any(unstored(step.dest) for step in section.steps)
        return 'summed' if nowhere else 'added'
    return 'copied' if section.chained else 'applied'


def lanes_only_row(kind: str, arch: str, dtype: Datatype, rows: int,
                   columns: int, lines: bool, numbers: int
                   ) -> Optional[LanesOnlyChoice]:
    """The first row of `LANES_ONLY_CHOICES` that holds for a section of
    `kind` on `arch` -- GH200's rows where that was not measured
    (`MEASURED`) --, in `dtype`, its output over `rows` rows and `columns`
    columns, written in whole `lines` or not, its operators of `numbers`
    nonzeros together, or None."""
    if not arch.startswith(MEASURED):
        arch = STAND_IN
    return next((row for row in LANES_ONLY_CHOICES
                 if row.kind == kind and arch.startswith(row.arch)
                 and dtype in row.dtypes and (lines or not row.lines)
                 and row.rows[0] <= rows <= row.rows[1]
                 and (row.numbers is None or numbers <= row.numbers)
                 and (row.columns is None
                      or row.columns[0] <= columns <= row.columns[1])), None)


def _rows_asked(section: GroupSection) -> int:
    """The rows of `section` that `LANES_ONLY_CHOICES` goes by: of what it
    writes last, and of a predictor in one with what a cell hands over its
    faces (`foreseen`) the orders', whatever comes last."""
    if lanes_only_kind(section) == 'foreseen':
        return max(step.rows[1] for step in section.steps
                   if not step.dest.is_tmp)
    return Cones(section).rows[1]


def lanes_only_choice(section: GroupSection,
                      context) -> Optional[LanesOnlyChoice]:
    """The row of `LANES_ONLY_CHOICES` for `section`, one only the lanes
    forms take, on the context's target, or None."""
    return lanes_only_row(lanes_only_kind(section),
                          str(getattr(context.target.hw, 'model', '')),
                          section.dtype, _rows_asked(section),
                          output_columns(section), slot_lines(context),
                          operator_numbers(section))


def lanes_only_decline(section: GroupSection, context) -> Optional[str]:
    """Why `Options.multi_element` `auto` takes no slot form of `section`,
    a section only the lanes forms take on NVIDIA (`lanes_only_nvidia`):
    no row of `LANES_ONLY_CHOICES` holds for it.  None where one does, and
    for any other section or target."""
    if (not lanes_only_nvidia(section, context)
            or lanes_only_choice(section, context) is not None):
        return None
    return (f'a section only the lanes forms take that '
            f'{LANES_ONLY_KINDS[lanes_only_kind(section)]}, in '
            f'{section.dtype.name} over {_rows_asked(section)} rows and '
            f'{output_columns(section)} columns on '
            f'{getattr(context.target.hw, "model", "")}: `auto` takes its '
            f'slot form where it was measured to win alone '
            f'(`LANES_ONLY_CHOICES`)')


def table_rows(table: Tuple, context) -> List:
    """The rows of `table` (`FORM_CHOICES`, `DISPATCH_CHOICES`) that hold on
    the context's target, in the order they are asked: those that name its
    architecture or none.  On one that was not measured (`MEASURED`) the rows
    that name it, and behind them those that hold on GH200.  Rows measured
    with whole lines hold where the form writes them (`slot_lines`)."""
    arch = str(getattr(context.target.hw, 'model', ''))
    lines = slot_lines(context)
    table = [row for row in table if lines or not row.lines]
    named = [row for row in table
             if row.archs is not None and arch.startswith(row.archs)]
    if arch.startswith(MEASURED):
        return [row for row in table if row.archs is None or row in named]
    return named + [row for row in table
                    if row.archs is None or STAND_IN.startswith(row.archs)]


def form_choice(section: GroupSection, context) -> Optional[FormChoice]:
    """The first row of `FORM_CHOICES` that names the form of `section` on
    the context's target (`table_rows`) -- its signature, its element type,
    where the row states the operator work it measured, the section's own
    within `WORK_SPAN` of that (`operator_work`), where it states the
    columns it holds for, the output's among them (`output_columns`), where
    it states the least rows of the output, no fewer of them, and where it
    states the most nonzeros, no more of them (`operator_numbers`) -- or
    None.  The table is
    NVIDIA's (`AUTO_SLOT_TARGETS`): elsewhere `auto`'s rule is the vendor's own
    (`AUTO_LANES`).  None too for a section only the lanes forms take
    (`lanes_only_nvidia`): the table's rows measured none, its own
    measurements decide (`lanes_only_decline`)."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:
        return None
    if lanes_only_nvidia(section, context):
        return None
    signature = slot_signature(section)
    work = numbers = None
    for entry in table_rows(FORM_CHOICES, context):
        if (_states(entry.signature, signature)
                and signature[3] >= (entry.least or 0)
                and section.dtype in entry.dtypes):
            if entry.work is not None:
                work = operator_work(section) if work is None else work
                if not (entry.work / WORK_SPAN <= work
                        <= entry.work * WORK_SPAN):
                    continue
            if entry.columns is not None and not (
                    entry.columns[0] <= output_columns(section)
                    <= entry.columns[1]):
                continue
            if entry.numbers is not None:
                numbers = (operator_numbers(section) if numbers is None
                           else numbers)
                if numbers > entry.numbers:
                    continue
            return entry
    return None


def slot_decline(section: GroupSection, context) -> Optional[FormChoice]:
    """The row of `FORM_CHOICES` that keeps `auto` off the slot form of
    `section` on the context's target -- the per-element kernel its form,
    or its fallback behind the tile -- or None."""
    entry = form_choice(section, context)
    if entry is not None and 'element' in (entry.form, entry.fallback):
        return entry
    return None


def dispatch_rows(context) -> Tuple[DispatchChoice, ...]:
    """The rows of `DISPATCH_CHOICES` that may hold on the context's target
    (`table_rows`) at its element type: CUDA on NVIDIA
    (`AUTO_SLOT_TARGETS`)."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:
        return ()
    return tuple(entry for entry in table_rows(DISPATCH_CHOICES, context)
                 if context.fp_type in entry.dtypes)


def dispatch_choice(section: GroupSection, context,
                    form: Optional[str] = None):
    """The first row of `DISPATCH_CHOICES` that names `section` on the
    context's target (`dispatch_rows`): its element type, the form `auto`
    took (`plan_form`), what the row states of its signature and its output's
    columns and rows -- or for a section only the lanes forms take the row
    of its own table (`lanes_only_choice`).  None where there is none, and
    where that row gives the form every batch (`rounds` 0).  `form` None
    leaves the form out: what a generator asks before it builds, to know
    whether to keep a copy of the description for the per-element kernel."""
    if lanes_only_nvidia(section, context):
        choice = lanes_only_choice(section, context)
        return (choice if choice is not None and choice.rounds
                and form in (None, choice.form) else None)
    rows = [entry for entry in dispatch_rows(context)
            if section.dtype in entry.dtypes
            and (form is None or entry.form == form)]
    if not rows:
        return None
    signature = slot_signature(section)
    columns = output_columns(section)
    for entry in rows:
        if not _states(entry.signature, signature):
            continue
        if entry.columns is not None and not (
                entry.columns[0] <= columns <= entry.columns[1]):
            continue
        if entry.rows is not None and signature[3] > entry.rows:
            continue
        return entry if entry.rounds else None
    return None


def auto_takes(section: GroupSection,
               context) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan of `section` where `Options.multi_element`
    `auto` takes it on the context's target, or None and why not.

    On NVIDIA its slot form (`AUTO_SLOTS`), chained sections included,
    unless another form is asked for (`Options.multi_element_fma`) or a
    measurement declines it (`slot_decline`) -- a section only the lanes
    forms take by its own (`lanes_only_decline`).  Elsewhere the lanes form:
    where the target's vendor takes the section's element type
    (`AUTO_LANES`), the lanes form is not declined (`Options.
    multi_element_fma` `warp`), and the plan holds the output in one row
    range -- where it cuts more, each range computes again the rows of a
    value the others need too, which nothing has measured to pay yet."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) in AUTO_SLOT_TARGETS:
        if section.dtype not in AUTO_SLOTS.get(vendor, ()):
            return None, (f'`auto` takes no {section.dtype.name} section on '
                          f'{vendor} (`AUTO_SLOTS`)')
        asked = context.get_user_options().multi_element_fma
        if asked not in ('auto', 'slots'):
            return None, (f'`auto` takes the slot form on {vendor}, and the '
                          f'{asked} form is asked for')
        decline = slot_decline(section, context)
        if decline is not None:
            return None, decline.why
        why = lanes_only_decline(section, context)
        if why is not None:
            return None, why
        return slots_plan(section, context)
    if section.chained:
        return None, ('`auto` takes no chained section: none is measured '
                      'yet')
    if section.dtype not in AUTO_LANES.get(vendor, ()):
        return None, (f'`auto` takes no {section.dtype.name} section on '
                      f'{vendor} (`AUTO_LANES`)')
    if context.get_user_options().multi_element_fma == 'warp':
        return None, ('`auto` takes the lanes form, and the warp form is '
                      'asked for')
    lanes, why = lanes_plan(section, context)
    if lanes is None:
        return None, why
    if len(lanes.ranges) > 1:
        return None, (f'the lanes form cuts the output into '
                      f'{len(lanes.ranges)} row ranges; `auto` takes one')
    return lanes, ''


#: The splits' names in the kernel's words (`auto_plan`).
SPLIT_NAMES = {'3xtf32': '3xTF32', '6xbf16': '6xBF16',
               BF16X6_2: '6xBF16 of two accumulators',
               BF16X6_BLOCK: '6xBF16 of one accumulator a block'}


def split_plan(split: str, restart: int):
    """The plan of the tile's products in `split` (`plan.terms.TermPlan`),
    as `async_plan` takes it from a stage: 3xTF32's, 6xBF16's, 6xBF16's of
    two accumulators with D big drained every `restart` blocks of K, or of
    one accumulator a block (`restart` its own, 1)."""
    from tensorforge.plan import terms
    if split == BF16X6_2:
        return bf16x6_2_plan(restart)
    if split == BF16X6_BLOCK:
        return BF16X6_BLOCK_PLAN
    return BF16X6_PLAN if split == '6xbf16' else terms.TF32_PLAN


def form_accuracy(form: str, section: GroupSection, context) -> str:
    """The class of a form's arithmetic on the context's target before it is
    lowered (`plan.terms.product_accuracy`): the high-order tile's, its split
    on the asynchronous engine (`tile_split`, `split_plan`) -- 3xTF32 but
    where the options or the accuracy class choose another; the FMA forms'
    and the per-element kernel's, FFMA's."""
    from tensorforge.plan import terms
    if form != 'tile':
        return 'ffma'
    split = tile_split(context, section)
    return terms.product_accuracy(split_plan(split, tile_restart(context,
                                                                 split)),
                                  getattr(context.target.hw, 'vendor', None))


def auto_plan(section: GroupSection, context,
              declined: Optional[str] = None
              ) -> Tuple[Optional[ElementGroup], str]:
    """`Options.multi_element` `auto`'s group of `section`, or None and why
    not.  The form the first row of `FORM_CHOICES` names (`form_choice`):
    the high-order tile where the section takes it, the row's fallback
    where it does not; the per-element kernel where the row or its fallback
    says so.  `auto`'s rule (`auto_takes`) where no row names the section,
    or the row's form or its fallback is the slot form: the slot form on
    NVIDIA, the lanes form elsewhere.  The tile's row's fallback too where
    its arithmetic is below the class the options ask for
    (`Options.accuracy`, `form_accuracy`) -- its split the class's where
    the options choose none (`accuracy_split`) -- or splits F32 at all
    under `ffma-strict`; `auto`'s rule takes FFMA's class alone.  Under
    `better` the tile in 6xbf16/2 ahead of every form the table names, on
    the architectures it runs on, where its split is of the better class --
    the options choosing none, or one of it.  `declined`: why the tile
    declined the section where the options asked for it already (`plan`),
    so that it is not planned twice.

    A section that reads a tensor and then adds into it (`read_then_added`)
    alike where `AUTO_READ_THEN_ADDED` takes it -- the nodal branch's fused
    predictor by the derivative's rows, of its signature -- and its comment
    says so; None where that is off, under every accuracy class.  A section
    only the lanes forms take on NVIDIA by no row (`lanes_only_nvidia`),
    and in the slot form only where its own measurements say
    (`lanes_only_decline`)."""
    from tensorforge.plan import terms
    added = read_then_added(section)
    if added is not None and not AUTO_READ_THEN_ADDED:
        return None, (f'`auto` takes no section that reads {added.alias} and '
                      f'then adds into it (`AUTO_READ_THEN_ADDED`)')
    asked = accuracy_asked(context)
    choice = form_choice(section, context)
    form = None if choice is None else choice.form
    arch = str(getattr(context.target.hw, 'model', ''))
    if form == 'tile' and not arch.startswith(TILE_ARCHS):
        # GH200's row on a target that has no engine for it (`MEASURED`).
        form = choice.fallback
    if (asked == 'better' and form != 'tile' and declined is None
            and section.dtype is Datatype.F32 and arch.startswith(TILE_ARCHS)
            and form_accuracy('tile', section, context) == 'better'):
        group, _ = fill(section, context, form='tile')
        if group is not None:
            named = ('' if choice is None else
                     f'; FORM_CHOICES names the {FORM_WORDS[form]}: '
                     f'{choice.why}')
            return dataclasses.replace(group, form_note=(
                f'the high-order tile in '
                f'{SPLIT_NAMES[split_of(group.section)]}, accuracy=better'
                f'{named}')), ''
    if form == 'tile':
        split = tile_split(context, section)
        level = form_accuracy('tile', section, context)
        if declined is None and asked == 'ffma-strict':
            declined = (f'its {SPLIT_NAMES[split]} on the asynchronous engine '
                        f'splits F32, and accuracy=ffma-strict takes no split '
                        f'arithmetic')
        elif declined is None and not terms.admits(asked, level, split=True):
            declined = (f'its {SPLIT_NAMES[split]} on the asynchronous engine '
                        f'is {level}, below accuracy={asked}')
        if declined is None:
            group, declined = fill(section, context, form='tile')
            if group is not None:
                by = f'FORM_CHOICES: {choice.why}'
                if split != '3xtf32' and not split_chosen(context):
                    entry = ffma_split(section, context)
                    by = (f'{SPLIT_NAMES[split]}, accuracy={asked}; {by}'
                          + ('' if asked != 'ffma' or entry is None
                             else f'; FFMA_SPLITS: {entry.why}'))
                return dataclasses.replace(group, form_note=(
                    f'the high-order tile ({by})')), ''
        declined = f'the high-order tile declined: {declined}'
        form = choice.fallback
    else:
        declined = ''
    if form == 'element':
        return None, (f'{declined}; the per-element kernel, the row\'s '
                      f'fallback' if declined else choice.why)
    taken, why = auto_takes(section, context)
    if taken is None:
        return None, f'{declined}; {why}' if declined else why
    group, why = fill(section, context, form=(
        'slots' if taken.mapping is not None else 'lanes'))
    if group is not None and declined:
        by = ('the slot form, the row\'s fallback' if choice.fallback
              else '`auto`\'s rule')
        group = dataclasses.replace(group, form_note=(
            f'{declined}; {by} (FORM_CHOICES: {choice.why})'))
    if group is not None and added is not None:
        # The rows and the rule were measured on the section without the
        # adds: SeisSol's derivative for its fused predictor.  A section only
        # the lanes forms take was measured with them, the Bernstein one.
        note = (f'{added.alias} read, then added into: the '
                f'{FORM_WORDS[plan_form(group)]} by the rows and the rule of '
                f'its signature, measured without the adds '
                f'(AUTO_READ_THEN_ADDED)')
        if lanes_only_nvidia(section, context):
            note = (f'{added.alias} read, then added into: the '
                    f'{FORM_WORDS[plan_form(group)]} where it was measured '
                    f'with the adds (LANES_ONLY_CHOICES)')
        group = dataclasses.replace(group, form_note=(
            f'{group.form_note}; {note}' if group.form_note else note))
    return group, why


def plan_form(group: Optional[ElementGroup]) -> str:
    """The form a plan takes a section in: the high-order tile, the slot
    form, the lanes form, a group of the warp form or the tilings, or none
    -- the per-element kernel."""
    if group is None:
        return 'element'
    if group.section.tile is not None:
        return 'tile'
    if group.lanes is not None:
        return 'slots' if group.lanes.mapping is not None else 'lanes'
    return 'group'


def merge_refusal(given: Sequence, merged: Sequence,
                  context) -> Optional[str]:
    """Why merging a list's repeated runs (`Options.merge_variants` `auto`,
    `rolling.roll`) would cost the multi-element plan its form, or None:
    where the layout is asked for (`Options.multi_element` `force` or
    `auto`) or the high-order tile is (`Options.matrix_tile` `high`), the
    plan of the operations `given` and of the `merged` list's do not take
    the same form (`plan_form`) -- SeisSol's premultiplied localFluxAll,
    whose faces the tile takes written out, a merged run's stand-ins
    carrying no numbers for its prepared B.  Where the merged list keeps
    the form -- L9's localFluxAll at o6 in the slot form -- merging decides
    as before.  A part by rows (`GroupSection.by_rows`) is a form of its own
    here: `planned` takes one behind the columns alone, and so it goes
    between the two lists -- of the correctors whose faces' updates are
    summed ahead of the cell, a sum that the columns take of the list as it
    is, but not of the merged one."""
    mode = context.get_user_options().multi_element
    if mode not in ('force', 'auto') and tile_asked(context) != 'high':
        return None
    mine = _form_or_rows(plan(given, context))
    if mine == 'element':
        return None
    theirs = _form_or_rows(plan(merged, context))
    if theirs == mine or (mine, theirs) == ('rows', 'slots'):
        return None
    return (f'the runs kept written out: the plan takes the list in the '
            f'{FORM_WORDS[mine]}, merged in the {FORM_WORDS[theirs]}')


def _form_or_rows(group: Optional[ElementGroup]) -> str:
    """`plan_form`, or `rows` where the lanes take a part of the section by
    rows."""
    if group is not None and group.section.by_rows:
        return 'rows'
    return plan_form(group)


#: How the kernel's comment names a plan's form (`merge_refusal`).
FORM_WORDS = {'tile': 'high-order tile', 'slots': 'slot form',
              'rows': 'slot form with a part by rows',
              'lanes': 'lanes form', 'group': 'warp form or a tiling',
              'element': 'per-element kernel'}


def plan(descrs: Sequence, context,
         masked: bool = False) -> Optional[ElementGroup]:
    """The section's multi-element plan, or None (`planned`)."""
    return planned(descrs, context, masked)[0]


def planned(descrs: Sequence, context,
            masked: bool = False) -> Tuple[Optional[ElementGroup], str]:
    """The section's multi-element plan, or None and why there is none, ''
    where the options ask for none: where
    `Options.multi_element` is `force`, every product classifies and the
    fill rule finds a group; where `auto`, the group `auto_plan` takes the
    section in -- the form `FORM_CHOICES` names, the slot form on NVIDIA,
    the lanes form elsewhere.  The high-order tile where the options ask
    for it (`Options.matrix_tile` `high`) and the section takes it, under
    `off` and `auto` as under `force`: where it does not, `off` builds per
    element and `auto` follows its table.

    `masked`: the launch takes a mask of the elements it computes, which its
    caller has to give (`FlagMode.REQUIRED`).  `auto` builds per element then:
    that kernel passes over an element the mask leaves out, where a group
    computes each of its elements and holds back the store alone.  SeisSol's
    plConvertToModal runs over every cell of a cluster, its mask the few that
    yield in the step: at o6 in F32 on GB200 the slot form takes 1.5 ns a cell
    whatever the mask says, the per-element kernel 2.4 ns with every cell in it
    (Horizon 150529).

    Where the lanes may take a part of the section by rows (`row_lanes`), the
    plan with that part; without it where there is none, and where that one
    has no place for what the part leaves (`ElementGroup.row_note`).  Under
    `auto` where the slot form does not take the section by columns alone:
    behind the other forms, but where the options ask for this one.
    """
    mode = context.get_user_options().multi_element
    asked = tile_asked(context) == 'high'
    if mode not in ('force', 'auto') and not asked:
        return None, ''
    taken = 'off' if asked else row_lanes(context)
    group, declined = None, ''
    if taken == 'on':
        group, declined = _planned_by_rows(descrs, context, masked)
        if group is not None:
            return group, ''
    section, why = classify(descrs)
    if section is not None:
        group, why = _planned(section, context, masked)
    if group is not None and declined:
        group = dataclasses.replace(group, row_note=declined)
    wanted = context.get_user_options().multi_element_fma == 'slots'
    if taken == 'auto' and (group is None or wanted) and (
            section is None or slots_plan(section, context)[0] is None):
        by_rows, _ = _planned_by_rows(descrs, context, masked)
        group = group if by_rows is None else by_rows
    return group, '' if group is not None else why


def _planned_by_rows(descrs: Sequence, context,
                     masked: bool) -> Tuple[Optional[ElementGroup], str]:
    """The plan whose lanes take a part of the section by rows, or None and
    why, '' where there is no such part (`planned`)."""
    section, _ = classify(descrs, rows=True)
    if section is None or not section.by_rows:
        return None, ''
    return _planned(section, context, masked)


def _planned(section: GroupSection, context,
             masked: bool) -> Tuple[Optional[ElementGroup], str]:
    """The plan of a section by the options' mode (`planned`)."""
    mode = context.get_user_options().multi_element
    asked = tile_asked(context) == 'high'
    if mode != 'force':
        declined = ''
        if asked:
            group, declined = fill(section, context, form='tile')
            if group is not None or mode != 'auto':
                return group, declined
        if masked:
            return None, ('the launch takes a mask of its elements, which the '
                          'per-element kernel passes over')
        group, why = auto_plan(section, context, declined if asked else None)
        if group is not None and asked:
            # Why the tile the options asked for was not taken, for the
            # kernel's comment (`tile_notes`).
            group = dataclasses.replace(group, tile_note=declined)
        return group, why
    group, why = fill(section, context)
    if (group is not None and group.section.tile is None
            and tile_asked(context) == 'high'):
        # Why the high-order tile the options asked for was not taken, for
        # the kernel's comment (`tile_notes`).
        budget = (context.target.hw.max_local_mem_size_per_block
                  - SHARED_RESERVE)
        _, declined = (tile_plan(section, context, budget)
                       if group.lanes is None
                       else (None, 'the lanes form was asked for'))
        group = dataclasses.replace(group, tile_note=declined or
                                    'the plan took another layout')
    return group, why

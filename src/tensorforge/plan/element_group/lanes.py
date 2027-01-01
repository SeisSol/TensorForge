# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The lanes form of the FMA units (`Options.multi_element_fma` `lanes`): a
lane an element, a warp's lanes the group, nothing staged (`Lanes`,
`lanes_plan`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from tensorforge.common.basic_types import Datatype
from tensorforge.plan.element_group.model import (
    Cones, GroupSection, Kind, Phase, Range, _union, taken_up, unread,
    why_unread)
from tensorforge.plan.element_group.turned import stored_as

if TYPE_CHECKING:
    from tensorforge.plan.element_group.slots import (
        Carry, Exchange, SlotMapping)


def lane_elements(context) -> int:
    """The lanes form's group on the context's target: a warp's lanes, an
    element each -- the width of the target's vector unit, a CUDA warp of
    32, a wave of 64 on CDNA and of 32 on RDNA, a sub-group of 16 on
    Xe-HPC, which the kernel states as its multiplication's width
    (`reqd_sub_group_size`).  Not wider: two of the block's warps on one
    wave would be two shares of the output, whose ranges' guards diverge."""
    return int(context.target.hw.vec_unit_length)


def lane_grf(context) -> Optional[str]:
    """The register file the lanes form's kernel asks IGC for on Intel, as
    `Options.sycl_grf` spells it: the option's where it is set, and where it
    is not the large file, 256 registers a thread -- the plan holds a
    lane's column in registers and is sized for it, as the explicit vector
    is (and the PVC prototype asked for it explicitly: IGC's own choice ran
    its chained products twice as long).  None off Intel."""
    if getattr(context.target.hw, 'vendor', None) != 'intel':
        return None
    grf = str(context.get_user_options().sycl_grf).strip()
    return '256' if grf == 'default' else grf


def lane_registers(context, elements: int) -> int:
    """Registers, in 32-bit words, the lanes form's plan lets a lane hold
    live on the context's target: `LANE_REGISTERS` of the 255 a CUDA thread
    addresses, and the same share of what a lane addresses elsewhere -- 256
    VGPRs on AMD, the ones an FMA takes as operands (CDNA's AGPRs, which
    share the file from gfx90a on, are the matrix cores' and the spills');
    on Intel the lane's share of its hardware thread's file, which the
    sub-group's `elements` lanes split: 128 words a lane at SIMD16 in the
    small file, 256 in the large one (`lane_grf`)."""
    hw = context.target.hw
    file = getattr(hw, 'max_reg_per_thread', None) or 1020
    if getattr(hw, 'vendor', None) == 'amd':
        file = min(file, 1024)
    if getattr(hw, 'vendor', None) == 'intel':
        # `max_reg_per_thread` is the small file, 128 registers of 64 bytes.
        if lane_grf(context) in ('256', 'auto'):
            file *= 2
        file //= elements
    return LANE_REGISTERS * (file // 4) // 255


#: Where the lanes form takes its operators' nonzeros from by vendor and
#: element type, where `Options.multi_element_values` is `auto`
#: (`lane_values`).  NVIDIA: literals of the code -- an FFMA holds every
#: number, and a DFMA those whose lower half is zero, which
#: `Options.short_literals` makes a sum's where they have a factor in common;
#: any other is moved into registers, 1.3 instructions a use
#: (`pir.immediates`).  From a table in a constant bank, an operand of
#: the DFMA at no instruction, SeisSol's kernels of order 6 in the modal
#: basis ran slower all the same: the corrector 1.22 and 1.28 times its time
#: with the literals, elastic and acoustic, the predictor 1.05 and 1.04
#: (GB200, Horizon 150206).  AMD: literals at F32, which a VOP2
#: `v_fmac_f32` takes as a dword of the instruction, and so does a VOP3 from
#: gfx11 on; the operator's own memory at F64, scalar loads into SGPRs --
#: gfx9 has no VOP3 literal, so a `v_fma_f64` cannot take its number from the
#: code (AMD "CDNA3 ISA", VOP3 encoding, literal constants).  Read from
#: memory at F32, the numbers were what the AMDGPU backend held: the o6 volume
#: spilled 1070 SGPRs on gfx942 and 64 on gfx1150, as literals none.  Intel:
#: an Xe `mad` takes no 32-bit immediate, and a uniform read is a message a
#: number; a table of the numbers in the order they are multiplied by is read
#: a sub-group's width at a time and each handed to the lanes from the lane
#: that holds it, which IGC makes a register region of the `mad` -- the PVC
#: prototype's operands.
LANE_VALUES: Dict[str, Dict[Datatype, str]] = {
    'nvidia': {Datatype.F32: 'literal', Datatype.F64: 'literal'},
    'amd': {Datatype.F32: 'literal', Datatype.F64: 'memory'},
    'intel': {Datatype.F32: 'table', Datatype.F64: 'table'}}

#: The vendors whose lanes form takes every nonzero of an operator as a
#: literal where its numbers are literals (`lane_literals`), and not at most
#: `Options.inline_constants`: that cap is the per-element kernels' -- 64 on
#: AMD, whose literals there are scalar registers -- and the lanes form's
#: literal on AMD is a dword of its FMA.  Elsewhere the option caps them.
LANE_LITERALS = ('amd',)

#: The vendors whose lanes form hands every value it writes through an
#: empty `asm volatile` where it writes it (`lane_holds`,
#: `Lexic.opaque_value`): AMD at F32, where one instruction does two of its
#: FMAs (`v_pk_fma_f32`, `Target.packed_fma_width`: CDNA2 and later, gfx1250
#: and gfx1251).  LLVM's SLP vectorizer starts at what a column writes --
#: four rows packed into one store, a row's sum with the output read -- and
#: pairs the FMA chains behind it into `v_pk_fma_f32`, whose numbers are
#: registers: pairs of SGPRs, gathered ahead of the pairs.  On gfx942 the o6
#: volume's literals took 852 SGPRs of spill so; on gfx1250 and gfx1251, 865
#: pairs at 1024 VGPRs and six spilled.  A held value ends the
#: vectorizer's tree, and costs what turning it off costs: the o4 volume
#: compiles for gfx942 to 428 `v_fmac_f32`, no pair, no spill and 168 VGPRs,
#: 165 with the vectorizer off; the o6 volume to 2507 at 256 VGPRs and 176
#: AGPRs, 178 off; for gfx1250 the o4 volume takes 176 VGPRs (268 paired)
#: and the o6 one 429, no spill (ROCm 10.1, clang 24).  The kernel was
#: compiled without the packed FP32 on CDNA before, by a target attribute of
#: its own, which clang
#: 24 takes to forbid inlining any function of the default features into
#: it: HIP's `threadIdx`, `blockIdx` and `gridDim`, `fma` and every function
#: of `hip.h` became calls -- 448 in the o4 volume, 2554 in the o6 one.
#: gfx125x, whose packed FP32 LLVM gates on the target rather than on
#: `packed-fp32-ops`, had neither.
LANE_HOLDS = ('amd',)

#: The vendors whose lanes form anchors what it reads to the column it reads
#: it for (`lane_anchors`): an address that does not change from column to
#: column -- an element's own rows the mixing product reads, an operator's
#: number -- is otherwise taken out of the column loop by the compiler, and
#: every one of them held across it.  On PVC the per-lane addresses of the
#: element's rows of the o6 volume were 200 registers of 64 bytes, spilled;
#: an anchor of the column -- a zero the compiler cannot see -- keeps them in
#: the loop.  And an anchor of each walk over the rows: the four faces of
#: `localFluxAll` read the same rows of the element, which LLVM read once
#: for all four under one anchor and held -- 16 to 60 kB of spill a thread at
#: o4 and o6 on PVC; none with an anchor a walk.  ptxas forms the addresses
#: where they are read.
LANE_ANCHORS = ('amd', 'intel')


def lane_values(context) -> str:
    """Where the lanes form's operator nonzeros come from on the context's
    target at its element type: `literal`, `memory` or `table`
    (`Options.multi_element_values`, `LANE_VALUES`)."""
    asked = context.get_user_options().multi_element_values
    if asked != 'auto':
        return asked
    return LANE_VALUES.get(getattr(context.target.hw, 'vendor', None),
                           {}).get(context.fp_type, 'memory')


#: The most nonzeros of an operator the lanes form takes as literals where
#: `Options.inline_constants` caps them and is not asked below the target's
#: own (`lane_literal_cap`): past its 4096 on NVIDIA, for SeisSol's
#: premultiplied fluxes at o7 and o8, whose operators hold up to 6996 nonzeros
#: in localFluxAll and up to 12482 in neighboringFlux.  At 8192 the slot form
#: of localFluxAll at o8 ran, against the faster of the two per-element
#: kernels, in 0.72 elastic and 0.87 acoustic of its time in F64 and 0.92 and
#: 0.54 in F32 on GB200 (Horizon 150378, 150379), 0.64 and 0.91 in F64 and 1.12
#: and 0.76 in F32 on GH200 (Vista 1260957, 1260958, 1261136), and that of
#: neighboringFlux[5] at o7, 6090 nonzeros, in 0.95 and 0.66 in F64 and 1.11
#: and 0.69 in F32 on GB200 (Horizon 150915): where it pays is
#: `FORM_CHOICES`' to say.
LANE_LITERAL_CAP = 8192


def lane_literal_cap(context) -> Optional[int]:
    """The most nonzeros of an operator the lanes form takes as literals on
    the context's target, None for all of them (`LANE_LITERALS`):
    `Options.inline_constants`, and at least `LANE_LITERAL_CAP` where it is
    not asked below the target's own."""
    if getattr(context.target.hw, 'vendor', None) in LANE_LITERALS:
        return None
    asked = context.get_user_options().inline_constants
    if asked < context.target.prefs.inline_constants:
        return asked
    return max(asked, LANE_LITERAL_CAP)


def lane_holds(context) -> bool:
    """Whether the lanes form hands each value it writes through the
    target's hold where it is written, on the context's target
    (`LANE_HOLDS`): AMD at F32, where one instruction does two FMAs
    (`Target.packed_fma_width`)."""
    return (getattr(context.target.hw, 'vendor', None) in LANE_HOLDS
            and context.fp_type is Datatype.F32
            and context.target.packed_fma_width(Datatype.F32) >= 2)


def lane_literals(context) -> bool:
    """Whether the lanes form's operator nonzeros are literals of the code
    on the context's target (`lane_values`)."""
    return lane_values(context) == 'literal'


def lane_anchors(context) -> bool:
    """Whether the lanes form anchors its reads to the column and the walk
    (`LANE_ANCHORS`)."""
    return getattr(context.target.hw, 'vendor', None) in LANE_ANCHORS


#: The FMA form `Options.multi_element_fma` `auto` takes, by vendor: the
#: warp form everywhere, until the measurements say otherwise.
FMA_FORMS: Dict[str, str] = {}


def fma_form(context) -> str:
    """The FMA form a section takes on the context's target, `warp`,
    `lanes` or its slot form `slots` (`Options.multi_element_fma`)."""
    asked = context.get_user_options().multi_element_fma
    if asked != 'auto':
        return asked
    return FMA_FORMS.get(getattr(context.target.hw, 'vendor', None), 'warp')


#: The lanes form's column classes: warp `w` of a group takes the output's
#: columns `c0 + w % classes + classes * i`, one after another.
LANE_CLASSES = 3

#: Registers, in 32-bit words, the lanes form's plan lets a lane hold live
#: by its estimate (`Lanes.registers`) on CUDA: the output is cut into more
#: row ranges until each fits.  Short of the 255 a CUDA thread addresses,
#: for the addresses and the compiler's own temporaries; the same share of
#: a lane's registers elsewhere (`lane_registers`).
LANE_REGISTERS = 168

#: The most row ranges the lanes form cuts an output into.
LANE_RANGES = 8

#: The most warps a block of the lanes form has: a block of more caps what
#: a thread may hold below the 255 registers on CUDA (`__launch_bounds__`
#: sizes it by the block), and the cut into ranges is exactly what was to
#: keep it there.  The column classes give way first: they add warps, no
#: room.  Eight waves of 64 are two a SIMD on CDNA, and 256 VGPRs each;
#: eight sub-groups are eight of an Xe core's 32 threads in the large file.
LANE_WARPS = 8

#: The most of a class's columns the lanes form computes in one pass
#: (`Lanes.columns`), by vendor, where the plan's registers allow it: one
#: everywhere so far.  A pass of several reads each number of the operators
#: once for all of them, and each row of the element's operands once.
LANE_COLUMNS: Dict[str, int] = {}


def lane_columns(context) -> int:
    """The most columns a pass of the lanes form takes on the context's
    target (`LANE_COLUMNS`)."""
    return LANE_COLUMNS.get(getattr(context.target.hw, 'vendor', None), 1)


@dataclass(frozen=True)
class Lanes:
    """A section with its group's elements on the lanes of a warp
    (`Options.multi_element_fma` `lanes`): E elements a group, a lane each,
    and `warps` warps that all take the same E elements, each a share of
    the one output, the last step's destination -- the columns of its
    class (`classes`), `columns` of them a pass, one pass after another,
    over its row range (`ranges`).

    What a warp computes for a column is its cone (`cone`): the output's
    rows of its range, and of every tensor upstream the rows those read.
    A mixing step's intermediate is not stored: where a product reads an
    entry of it, the entry is computed from the element's own operands.
    An operator step's intermediate is a column of registers, its needed
    rows, for as long as the product that reads it runs.  Only the
    operators' nonzeros are multiplied by (`operator_nonzeros`): literals
    of the code, the description's numbers, or read from the operator's
    memory at addresses every lane shares (`lane_literals`)."""

    classes: int
    ranges: Tuple[Range, ...]
    #: The plan's estimate of the registers a lane holds live at the
    #: costliest range, in 32-bit words.
    registers: int
    #: The class's columns a pass computes together: they share the
    #: operators' numbers and the element's rows each pass reads.  More
    #: than one only where they divide the class's columns, and every class
    #: has as many (`lanes_plan`).
    columns: int = 1
    #: A chained section's plans, a phase each (`GroupSection.phases`), None
    #: for a phase of copies alone: one warp takes every phase, all of its
    #: columns, so that a lane reads back what it wrote -- the output of the
    #: phase before, whose every column the next phase's columns read.
    phases: Tuple[Optional['Lanes'], ...] = ()
    #: The slot form's lead (`Options.multi_element_fma` `slots`,
    #: `slots_plan`): a warp's elements and their columns over its lanes,
    #: a column a slot -- None in the lanes form, a lane an element.
    mapping: Optional['SlotMapping'] = None
    #: The slot form's mixing, the shuffles a row (`plan_exchange`).
    exchange: Optional['Exchange'] = None
    #: The slot form's warps a block, each its own elements (`slot_warps`).
    units: int = 0
    #: What a lane of a chained section's slot form holds from one pass to
    #: the next (`slot_carry`), or None: each reads the element's memory.
    carry: Optional['Carry'] = None
    #: How many rows of the output the slot form computes at a time
    #: (`slot_part`), 0 for all.
    part: int = 0
    #: The column of the slot form's lanes of quantity zero, where a phase
    #: computes fewer than the lanes are laid out for; None for the output's
    #: first.
    first: Optional[int] = None
    #: The phases of a chained section that the slot form has once, the trips
    #: of a loop (`slot_series`), or None.
    series: Optional['Series'] = None

    @property
    def warps(self) -> int:
        if self.mapping is not None:
            # The slot form's: a warp is a group of its own elements.
            return self.units
        if self.phases:
            return 1
        return self.classes * len(self.ranges)


def blocked_output(section: GroupSection, rows: int = 0) -> Optional[str]:
    """Why `section` takes neither the lanes forms, nor the high-order
    tile, nor bulk reductions: an output stored in blocks of rows
    (`Tensor.row_blocks`) -- or None.  Its cells are written one at a time,
    each through `multi_element._address`, which addresses the blocks; the
    lanes forms write a tile of a column's rows as one access, a bulk
    reduction adds a span of a column, and the tile writes its D by its own
    epilogue -- each of them across the end of a block.  Not one in blocks of
    no more than `rows`: of a single row each the slot form writes a number at
    a time (`turned`)."""
    return next((why for why in (_blocks_refusal(t, rows)
                                 for t in section.outputs)
                 if why is not None), None)


def _blocks_refusal(tensor, rows: int = 0) -> Optional[str]:
    """`blocked_output`'s reason for one output, or None."""
    blocks = getattr(tensor, 'row_blocks', None)
    if blocks is None or blocks[0] <= rows:
        return None
    return (f'{tensor.alias} is stored in blocks of rows, written a cell '
            f'at a time')


def copy_refusal(section: GroupSection, cones: 'Cones',
                 fewer: bool = False) -> Optional[str]:
    """Why the lanes forms do not take a scaled copy into an intermediate
    of `section`, or a value one adds onto, or None.  A lane computes a
    value at the output's column it holds (`Cones`): a copy is of the
    output's columns -- where the form takes `fewer`, as the slot form does
    (`_SlotTrip.narrowed`), one into an intermediate that has the first of
    them alone may be of those -- and of the element's own operand or a value
    a lane holds whole, an operator step's, another copy's, not of a mixing
    step's, whose entries a lane computes a row at a time where a product
    reads them; nor does a step add onto a mixing step's (`Cones.prior`), or
    a mixing step onto another's."""
    for step in section.steps:
        prior = cones.prior(step)
        if prior is not None and prior.kind is Kind.MIXING:
            return (f'{step.dest.alias} adds onto what a mixing product '
                    f'wrote of it, which a lane computes a row at a time')
        if prior is not None and step.kind is Kind.MIXING:
            return (f'a mixing product adds into {step.dest.alias}, onto '
                    f'what a lane holds a column of: it computes the product '
                    f'a row at a time')
    for step, p in ((step, p) for step in section.steps
                    for p in step.products):
        if p.kind is not Kind.SCALE:
            continue
        few = (fewer and p.dest.tensor.is_tmp and p.cols[0] == cones.cols[0]
               and p.cols[1] <= cones.cols[1])
        if p.cols != (cones.breadth(step) if few else cones.cols):
            return (f'{p.dest.tensor.alias} copies columns {p.cols} of '
                    f'{p.first.tensor.alias}, not the output\'s '
                    f'{cones.cols}')
        source = cones.source(p)
        if source is not None and source.kind is Kind.MIXING:
            return (f'{p.dest.tensor.alias} copies {p.first.tensor.alias}, '
                    f'which a mixing product computes a row at a time')
    return None


def copied_columns(section: GroupSection) -> Optional[str]:
    """Why the lanes forms do not take the scaled copies of a chained
    `section` into the elements' tensors, or None: the lanes copy at the
    columns they hold, a phase's all of its output's, and one copies
    others."""
    for phase in section.phases():
        steps = phase.main or phase.scales
        cols = _union([step.cols for step in steps
                       if step.dest is steps[-1].dest])
        for step in phase.scales:
            for p in step.products:
                if p.cols != cols:
                    return (f'{p.dest.tensor.alias} copies columns {p.cols} '
                            f'of {p.first.tensor.alias} in a phase whose '
                            f'lanes hold {cols}')
    return None


def lanes_only(section: GroupSection) -> Optional[str]:
    """Why `section` takes the lanes forms alone -- the lanes form and its
    slot form, which compute every value of a column where it is read
    (`Cones`) and walk the operators' nonzeros -- and neither the warp form
    nor the tilings nor the high-order tile, or None: a scaled copy into an
    intermediate, which those stage in shared memory where no step of
    theirs writes it (the nodal branch's corrector, its jump of a face's
    two traces); an operator stored sparse, which they read as a box (the
    reflection that brings the neighbour's trace into the cell's
    parametrisation of the face, stored by its entries).  And what of them
    the slot form takes alone: a part by rows, a step that some of the
    elements run."""
    if section.by_rows:
        return 'what its lanes take by rows is the slot form\'s alone'
    if section.flags:
        return (f'{section.flags[0].alias}, which says for which elements a '
                f'step runs, is the slot form\'s alone')
    other = next((t for t in section.outputs if stored_as(t) is not t), None)
    if other is not None:
        return (f'{other.alias}, stored a row of what is computed behind the '
                f'other, is the slot form\'s alone')
    for p in section.products:
        if p.kind is Kind.SCALE and p.dest.tensor.is_tmp:
            return (f'{p.dest.tensor.alias} (+)= {p.first.tensor.alias}, a '
                    f'scaled copy into an intermediate, is the lanes forms\' '
                    f'alone')
        if p.kind is Kind.OPERATOR and not p.first.tensor.is_dense():
            return (f'{p.first.tensor.alias}, an operator stored sparse, is '
                    f'the lanes forms\' alone: they walk its nonzeros, the '
                    f'warp form and the tilings read an operator as a box')
    return None


def lanes_plan(section: GroupSection,
               context) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan for `section` (`Lanes`), or None and why not:
    a chained section's a phase at a time (`_chained_plan`), any other's
    whole (`_lanes_plan`) -- not of an output in blocks of rows
    (`blocked_output`)."""
    if section.by_rows:
        return None, lanes_only(section)
    blocked = blocked_output(section)
    if blocked is not None:
        return None, blocked
    if section.chained:
        return _chained_plan(section, context)
    return _lanes_plan(section, context)


def phase_refusal(section: GroupSection, phase: 'Phase') -> Optional[str]:
    """Why a phase of a chained section does not run alone (`GroupSection.
    phases`), or None: it reads an intermediate another phase computes, or
    adds into one, which no memory holds between them.  The Bernstein basis'
    derivative adds its time integral and its volume up by Horner's rule, the
    two sums' steps one after the other: phased where `_steps` closed them,
    the volume's ran with the time integral's phase, ahead of its own
    output's -- by data flow (`_feeding`) each waits for its own; a guard
    now."""
    sub = section.phase_section(phase)
    cones = Cones(sub)
    for step in sub.steps:
        for p in step.products:
            tensor = cones.operand(p).tensor
            if tensor.is_tmp and cones.source(p) is None:
                return (f'{tensor.alias}, an intermediate it reads, is '
                        f'computed in another phase')
        if (step.dest.is_tmp and not step.assigns
                and cones.prior(step) is None):
            return (f'{step.dest.alias}, an intermediate it adds into, is '
                    f'computed in another phase')
    return None


def _chained_plan(section: GroupSection,
                  context) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan of a chained section: every phase's own
    (`_lanes_plan`), each in one warp -- one class of all the output's
    columns, one range of its rows -- so that a column of a phase reads what
    the same lane wrote in the phases before, with no barrier between.  A
    phase that holds no warp's share alone the form does not take yet, nor
    one that reads another's intermediate (`phase_refusal`), nor a section
    that takes up again what no memory holds of every element (`unread`).
    Nor one with a step under a condition, for which nothing asks here, or
    one that moves the columns it writes."""
    if section.flags:
        return None, (f'{section.flags[0].alias} says for which elements a '
                      f'step runs, and the lanes form runs each for all')
    moved = next((s.dest for s in section.steps if s.shift), None)
    if moved is not None:
        return None, (f'{moved.alias} is written as a slice, at other columns '
                      f'than the lanes hold')
    lost = next((s.dest for s in section.steps if unread(s.dest)
                 and taken_up(section, s.dest)), None)
    if lost is not None:
        return None, (f'{why_unread(lost)}, and the lanes form reads the orders '
                      f'before from memory')
    copied = copied_columns(section)
    if copied is not None:
        return None, copied
    plans: List[Optional[Lanes]] = []
    for phase in section.phases():
        if not phase.main:
            plans.append(None)
            continue
        why = phase_refusal(section, phase)
        if why is not None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plan, why = _lanes_plan(section.phase_section(phase), context,
                                one_warp=True)
        if plan is None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plans.append(plan)
    taken = [p for p in plans if p is not None]
    if not taken:
        return None, 'a chained section of copies alone'
    return Lanes(1, taken[0].ranges, max(p.registers for p in taken), 1,
                 tuple(plans)), ''


def _lanes_plan(section: GroupSection, context,
                one_warp: bool = False) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan of a section of one output (`Lanes`), or
    None and why not; where `one_warp`, in one class and one range or none.

    It takes a section with one output, the last step's destination, which
    no other step reads; whose mixing products mix the element's own
    operands and not an intermediate -- which a lane would have to hold
    whole, every column of it -- and whose operators carry numbers, their
    pattern, at most `Options.inline_constants` nonzeros each where those
    are literals (`lane_literals`) and the target caps them
    (`lane_literal_cap`).  An intermediate
    written again is another value each time (`Cones`), and the steps
    into the output -- a merged run's, one a member -- add into one column
    of registers in turn.  A scaled copy into an intermediate is a value a
    lane computes at its column (`copy_refusal`).  The output is cut into
    as few row ranges as
    keep the estimate of a lane's registers within the target's budget
    (`lane_registers`), where their work adds up to the least
    (`Cones.ranges`), and has as many column classes as `LANE_CLASSES`
    allows within `LANE_WARPS` a block."""
    if len(section.outputs) != 1:
        return None, (f'the lanes form writes one output, not '
                      f'{len(section.outputs)}')
    dest = section.steps[-1].dest
    if any(t is dest for step in section.steps for t in step.reads()):
        # `T = C M; C = K T`: a pass writes a column of `C`, a lane its row,
        # and the next pass, or another lane, still reads it for `T`.
        return None, (f'{dest.alias} is read as it was by the steps that '
                      f'write it, a column pass or a lane after another')
    for step in section.steps:
        for p in step.products:
            if p.kind is Kind.MIXING:
                if p.first.tensor.is_tmp:
                    return None, (f'a mixing product of {p.first.tensor.alias}'
                                  f', which a lane would hold whole')
                continue
            if p.kind is Kind.SCALE:
                continue
            tensor = p.first.tensor
            if not tensor.has_values():
                return None, (f'{tensor.alias} carries no numbers, whose '
                              f'nonzeros the lanes form would walk')
    cones = Cones(section)
    copied = copy_refusal(section, cones)
    if copied is not None:
        return None, copied
    most = lane_literal_cap(context)
    for step in section.steps:
        for p in step.products:
            if (p.kind is not Kind.OPERATOR or not lane_literals(context)
                    or most is None):
                continue
            tensor = p.first.tensor
            count = sum(len(v) for v in cones.nonzeros[id(p)].values())
            if count > most:
                return None, (f'{tensor.alias} has {count} nonzeros, more '
                              f'than the {most} literals an operator may '
                              f'take (`inline_constants`)')
    size = 2 if section.dtype is Datatype.F64 else 1
    # A lane reads its operands' rows 16 bytes at a time
    # (`compute.multi_element._LaneTrip.own`).
    tile = max(1, 16 // section.dtype.size())
    lo, hi = cones.rows
    width = cones.cols[1] - cones.cols[0]
    classes = max(1, min(LANE_CLASSES, width))
    budget = lane_registers(context, lane_elements(context))
    if one_warp:
        classes = 1
    # The most columns a pass takes first, each at as few row ranges as
    # hold it; a pass of several only where they divide the class's
    # columns and every class has as many.
    for columns in range(1 if one_warp else lane_columns(context), 0, -1):
        for count in range(1, 2 if one_warp else
                           min(LANE_RANGES, hi - lo) + 1):
            kinds = max(1, min(classes, LANE_WARPS // count))
            trips = -(-width // kinds)
            if columns > 1 and (trips % columns or width % kinds):
                continue
            ranges = cones.ranges(count, budget // size, tile, columns)
            if ranges is not None:
                live = max(cones.live(range(*r), tile, columns)
                           for r in ranges) * size
                return Lanes(kinds, ranges, live, columns), ''
    count = 1 if one_warp else min(LANE_RANGES, hi - lo)
    live = max(cones.live(range(*r), tile) for r in cones.ranges(
        count, None, tile)) * size
    return None, (f'a lane would hold {live} registers at {count} row '
                  f'ranges, more than the {budget} the lanes form takes '
                  f'here')

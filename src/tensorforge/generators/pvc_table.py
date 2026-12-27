# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The PVC table (`Options.pvc_table`): how TensorForge builds a kind of
kernel on the Data Center GPU Max, under DPC++'s SPMD lowering (`oneapi` on
`pvc`), where the caller left the choice to it.

A row names a kind of kernel by its key (`kernel_key`: the operations, and how
every operand is stored and laid out) and its precision, and says

* the form: `fma`, the per-element kernel on the FMA path, today's; `dpas`,
  `Options.sycl_dpas`; `lanes`, `Options.multi_element` `auto`, whose rule
  takes the lanes form for the kernel;
* the FMA path's columns (`FMA_COLUMNS`): the lane anchor
  (`Options.sycl_lane_anchor`), the sub-group runs (`Options.spmd_block_runs`),
  the window loads (`Options.unguard_window_loads`) and how packed operands
  are read (`Options.pack_reads`), unset meaning today's; and the fission
  column, F32 (`FISSION`): the derivative cut before every step, a build of
  its own whose other FMA columns are not taken with it.  They apply wherever
  the kernel is built on the FMA path: an `fma` row, and a `dpas` row the gate
  or the accuracy class turns back (`resolve`);
* what its register images are and where its loads stand (`registers`,
  `REGISTER_FORMS`), beside those columns;
* the window loads of its DPAS form (`dpas_window`) and that form's register
  images (`dpas_registers`), where DPAS is taken;
* whether the lanes' own places are what its accesses to global memory are
  addressed from (`lane_bases`, `Options.lane_bases`), where the IGC at hand is
  the one the rows were timed under or a later one.  An earlier one gets what
  the option finds by itself, unless the row says not;
* where its key was taken (`kernel`) and its evidence: the jobs, the ratios,
  the IGC it was measured under, and whether it is provisional.

Each row is one measured build per path: of the single configurations a job
timed, the fastest of those 5 % or more faster than today's text by floors
and by medians (`choose`), never two of them combined where nobody timed the
combination.  Some take the lane anchor for the driver's own compiler, IGC
1.0.15468, where the reference IGC loses nothing by it (`ROWS`).

The table is static, measured offline: nothing is compiled at generation to
choose, the build is reproducible, and a kernel without a row keeps today's
text.  A caller who asked for any option a row sets (`TABLE_OPTIONS`), or for
`autotune`, gets no row: what was asked is built as asked.  Who asks for
`pack_reads` alone (`CALLERS_OWN`), for `lane_bases` or for a register image's
form (`REGISTER_OPTIONS`), gets the row without that column.

DPAS is taken only with IGC 2.42 or later (`intel_spmd.dpas_available`):
2.40.13 and 2.41.5 give one register to a value one arm of a lane-divergent
branch writes and to sub-group broadcasts the other arm reads, and compute
DPAS kernels wrong on the Max 1550 -- and whether a build meets it is a matter
of allocation, which no table can see.  Below 2.42, or with no `ocloc` to ask,
a `dpas` row is built on the FMA path with its other columns, and the
kernel's comment says why.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.spp import FullSPP, ListSPP

#: The forms a row may name.
FORMS = ('fma', 'dpas', 'lanes')

#: The FMA path's columns: the row's field and the option it sets.  Applied
#: where the kernel is built on the FMA path alone (`resolve`).  The window
#: column is `unguard_window_loads` 1 (True) or as auto writes it (None).
FMA_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ('lane_anchor', 'sycl_lane_anchor'),
    ('block_runs', 'spmd_block_runs'),
    ('window', 'unguard_window_loads'),
    ('pack_reads', 'pack_reads'),
)

#: The columns a caller may ask for otherwise and keep the row: they give way.
#: How packed operands are read is timed one way against the other in the text
#: a row gives its kernel.
CALLERS_OWN: Tuple[str, ...] = ('pack_reads',)

#: The fission column's values: the cut a row's FMA path is built with,
#: `Options.fission` 2 cut where the criterion asks (`generator.reread_cuts`)
#: -- between every two operations reading one batch-constant operator over
#: the same window (the viscoelastic derivative, SNG2 569248's and 569362's
#: `cutwin`), or over any window (the elastic derivative, 569362's `cutop`).
FISSION: Tuple[str, ...] = ('window_rereads', 'operator_rereads')

#: What a row says of the register images -- a local array of the lane, which
#: IGC places in registers or in scratch space -- and of the loads, by the
#: options that make it: the image's blocks as values (`values`); that, and a
#: store whose guard keeps nothing that is read writing every lane
#: (`unguarded`); values with loads put back where the budget is passed
#: (`reloaded`, `reloaded_unguarded`); every load written one load ahead of its
#: place (`ahead`), and that with the values unguarded (`ahead_unguarded`).
#: Which is the fastest is a matter of what IGC's allocator makes of the
#: kernel, no rule found: over the 100 kernels of SeisSol's time step each of
#: them alone takes 0.98 to 1.10 of the time in the mean, 2.7 to 4.1 for the
#: worst, the fastest of each kernel 0.91 (SNG2 582240, IGC 2.42.6); under
#: the driver's compiler, IGC 1.0.15468, 0.94 to 1.04, 1.3 to 2.3 and 0.91
#: (SNG2 582268).
REGISTER_FORMS: Dict[str, Dict[str, object]] = {
    'values': {'register_values': True},
    'unguarded': {'register_values': True, 'register_unguard': True},
    'reloaded': {'register_spill': 'remat'},
    'reloaded_unguarded': {'register_spill': 'remat',
                           'register_unguard': True},
    'ahead': {'enable_move_loads': True},
    'ahead_unguarded': {'register_values': True, 'register_unguard': True,
                        'enable_move_loads': True},
}

#: The options of `REGISTER_FORMS`.  Who asks for one of them gets the row
#: without its register column, whose options belong together.
REGISTER_OPTIONS: Tuple[str, ...] = tuple(dict.fromkeys(
    option for options in REGISTER_FORMS.values() for option in options))

#: Every option a row may set but the `CALLERS_OWN`.  A caller who asked for
#: one of them -- by keyword or by the environment -- gets no row, nor does one
#: who asked for `autotune`.
TABLE_OPTIONS: Tuple[str, ...] = ('sycl_dpas', 'multi_element') + tuple(
    option for _, option in FMA_COLUMNS
    if option not in CALLERS_OWN) + ('fission', 'fission_cut')

#: The class of a form's arithmetic (`pir.terms.ACCURACY_CLASSES`), for the
#: accuracy check (`Options.accuracy`): DPAS is 3xTF32 in two chains rounded
#: to nearest (`pir.terms.ACCURACY`, `3xtf32/b` on Intel); the lanes form and
#: the per-element kernel are FFMA's.
FORM_PLANS = {'dpas': ('3xtf32/b', 'intel')}


@dataclass(frozen=True)
class PvcRow:
    """One kind of kernel, in one precision (`kernel_key`, `dtype`)."""
    #: `kernel_key` of the kernel's operations.
    key: str
    #: `F32` or `F64`.
    dtype: str
    #: `fma`, `dpas` or `lanes` (`FORMS`).
    form: str
    #: Where the key was taken: `<capture> <kernel>`, a configuration of the
    #: SeisSol fixture store (`tests/seissol_suite.py`) or, with `bench:`, a
    #: capture of `tools/bench/data` -- the rows' own,
    #: `bench:seissol63/oneapi/<tag>`, the kernels of seissol63's PVC build.
    kernel: str
    #: The jobs, the ratios against today's text, the IGC measured under, and
    #: `provisional` where it is.
    evidence: str
    #: `Options.sycl_lane_anchor` on the FMA path; None: today's.
    lane_anchor: Optional[bool] = None
    #: `Options.spmd_block_runs` on the FMA path; None: today's.
    block_runs: Optional[bool] = None
    #: `Options.unguard_window_loads` on the FMA path (True: 1); None:
    #: today's, auto.
    window: Optional[bool] = None
    #: `Options.pack_reads` on the FMA path: `held`, or None: today's, which
    #: reads whole blocks.
    pack_reads: Optional[str] = None
    #: The register images and the loads on the FMA path (`REGISTER_FORMS`);
    #: None: today's, local arrays and every load where it is written.
    registers: Optional[str] = None
    #: `Options.unguard_window_loads` where the row's DPAS is taken; None:
    #: today's, auto.
    dpas_window: Optional[bool] = None
    #: The register images and the loads where the row's DPAS is taken
    #: (`REGISTER_FORMS`); None: today's.
    dpas_registers: Optional[str] = None
    #: `Options.lane_bases`: True for the row's form under IGC 2.42 or later,
    #: beside what the option finds by itself under an earlier one; None: that
    #: alone; False: under none, and the register file left to IGC, where the
    #: earlier one loses by either.
    lane_bases: Optional[bool] = None
    #: The cut on the FMA path, F32 (`FISSION`); None: uncut.  Where it is
    #: taken the row's other FMA columns are not: the cut was timed alone.
    fission: Optional[str] = None
    #: The cut is variant 1's alone (`CUT_FALLBACKS`): a DPAS row's FMA
    #: fallback that the cut loses under IGC 2.41.5.  Where the variant is off,
    #: the row's other FMA columns are its fallback.
    fission_variant: bool = False

    def fma_options(self) -> Dict[str, object]:
        """The FMA path's options this row sets: its cut (`FISSION`) where it
        has one and the variant takes it, else its `FMA_COLUMNS` and its
        register images' (`registers`)."""
        if self.fission is not None and (CUT_FALLBACKS
                                         or not self.fission_variant):
            return {'fission': 2, 'fission_cut': self.fission}
        columns = {option: getattr(self, field)
                   for field, option in FMA_COLUMNS
                   if getattr(self, field) is not None}
        return {**columns, **REGISTER_FORMS.get(self.registers, {})}


# --------------------------------------------------------------------------- #
# The key
# --------------------------------------------------------------------------- #

#: A family index: `kDivMT(2)`, `rDivM(3)`, `fP(1,2)`.
_FAMILY = re.compile(r'\(\d+(?:,\d+)*\)')


def _role(tensor) -> str:
    """batch-constant, per element, temporary or scalar."""
    if getattr(tensor, 'is_tmp', False):
        return 'tmp'
    addressing = getattr(tensor, 'addressing', None)
    if addressing == Addressing.NONE:
        return 'const'
    if addressing == Addressing.SCALAR:
        return 'scalar'
    return 'elem'


def _name(tensor) -> str:
    """The operand's name without its family index."""
    name = str(getattr(tensor, 'alias', None) or getattr(tensor, 'name', ''))
    return _FAMILY.sub('', name)


def _box(box) -> str:
    if box is None:
        return ''
    return f'{list(box.lower())}-{list(box.upper())}'


def _line(op) -> str:
    """One operation: its kind; its destination and every operand by role,
    name without the family index, and the box the operation covers of it
    after range narrowing (`effective_boxes`); a contraction's axes and
    whether it accumulates; an elementwise operation's or a reduction's
    operator; the tensors a guard reads.  Not `summary`, whose slices show a
    view's box as stored; how an operand is stored is `_layout`'s."""
    kind = type(op).__name__
    try:
        boxes = op.effective_boxes()
    except Exception:  # noqa: BLE001 -- a description that cannot say
        boxes = None
    reads, write = boxes if boxes is not None else ({}, None)
    dest = op.writes()
    dest_tensor = getattr(dest, 'tensor', dest)
    parts = [kind]
    if dest_tensor is not None:
        box = write if write is not None else getattr(dest, 'bbox', None)
        parts.append(f'w {_role(dest_tensor)} {_name(dest_tensor)} {_box(box)}')
    for view in op.reads():
        tensor = getattr(view, 'tensor', view)
        box = reads.get(tensor) if isinstance(reads, dict) else None
        box = box if box is not None else getattr(view, 'bbox', None)
        parts.append(f'r {_role(tensor)} {_name(tensor)} {_box(box)}')
    target = getattr(op, 'target', None)
    if isinstance(target, (list, tuple)):
        parts.append('axes ' + ';'.join(
            ','.join(str(int(a)) for a in axes) for axes in target))
    if isinstance(getattr(op, 'add', None), bool):
        parts.append(f'add {int(op.add)}')
    what = getattr(op, 'op', None)
    if what is not None:
        parts.append(f'op {getattr(what, "name", what)}')
    guard = op.condition_reads() if hasattr(op, 'condition_reads') else []
    if guard:
        parts.append('guard ' + ','.join(_name(t) for t in guard))
    return ' | '.join(parts)


def _pattern(spp) -> str:
    """Which entries an operand stores: every one of its shape (`full`), or
    the list it was described with -- the nonzeros in storage order -- by
    count and digest (`list`); a mask's cells likewise (`mask`)."""
    if spp is None or isinstance(spp, FullSPP):
        return 'full'
    if isinstance(spp, ListSPP):
        entries = ';'.join(','.join(str(int(i)) for i in entry)
                           for entry in spp.list)
        return (f'list {len(spp.list)} '
                f'{hashlib.sha256(entries.encode()).hexdigest()[:12]}')
    mask = getattr(spp, 'mask', None)
    if mask is not None:
        import numpy as np
        bits = np.asarray(mask, dtype=bool)
        digest = hashlib.sha256(bits.tobytes() + str(bits.shape).encode())
        return f'mask {int(bits.sum())} {digest.hexdigest()[:12]}'
    return type(spp).__name__


def _layout(tensor) -> str:
    """How an operand is stored, as the description states it: its storage
    shape (the leading dimensions, padding included), the box it stores, its
    alignment, where it resides, and its pattern (`_pattern`).  Not its
    values."""
    shape = 'x'.join(str(int(d)) for d in getattr(tensor, 'shape', ()))
    residence = getattr(getattr(tensor, 'residence', None), 'name', '')
    return (f'{shape} {_box(getattr(tensor, "bbox", None))} '
            f'a{int(getattr(tensor, "alignment", 0) or 0)} {residence} '
            f'{_pattern(getattr(tensor, "spp", None))}')


def _operands(descrs: Sequence) -> List:
    """Every tensor the operations write, read or guard by, once each, in the
    order they first appear."""
    seen, out = set(), []
    for descr in descrs:
        for op in descr.operations():
            dest = op.writes()
            views = ([dest] if dest is not None else []) + list(op.reads())
            if hasattr(op, 'condition_reads'):
                views += list(op.condition_reads())
            for view in views:
                tensor = getattr(view, 'tensor', view)
                if tensor is not None and id(tensor) not in seen:
                    seen.add(id(tensor))
                    out.append(tensor)
    return out


def operations(descrs: Sequence) -> str:
    """The operations of a description list, one a line (`_line`), loops
    written out (each description's `operations()`)."""
    return '\n'.join(_line(op) for descr in descrs
                     for op in descr.operations())


def layouts(descrs: Sequence) -> str:
    """Every operand of a description list, one a line, in the order the
    operations first name it: its role, its name without the family index
    and its layout (`_layout`)."""
    return '\n'.join(f'{_role(t)} {_name(t)} {_layout(t)}'
                     for t in _operands(descrs))


def canonical(descrs: Sequence) -> str:
    """The operations (`operations`) and the operands' layouts (`layouts`):
    nothing of values or options."""
    return operations(descrs) + '\n--\n' + layouts(descrs)


def kernel_key(descrs: Sequence) -> str:
    """The key a row names a kind of kernel by: a digest of `canonical`.

    With the layout and the storage: a row stands for the kernel it was
    measured on, and the same operations stored otherwise -- a star stored
    sparse where it was measured dense, a tensor padded to 32 bytes where it
    was measured at NVIDIA's 64 -- are another kernel, which IGC builds into
    other code.  Without the values, which change the numbers and not the
    code; without the family index, so that the sixteen neighbor fluxes, the
    eight projections to the fault and the four free-surface kernels of one
    configuration share their row.  A kernel built otherwise -- the neighbor
    flux premultiplied, three operations for four -- has another key too.
    """
    return hashlib.sha256(canonical(descrs).encode()).hexdigest()[:16]


def key_for(descrs: Sequence) -> str:
    """`kernel_key` of a list as a frontend hands it over: legalized first,
    as `Generator` keys it."""
    from .legalize import legalize
    return kernel_key(legalize(list(descrs)))


# --------------------------------------------------------------------------- #
# Where and when
# --------------------------------------------------------------------------- #

def serves(target) -> bool:
    """Whether the table can speak for `target`: DPC++'s SPMD lowering of the
    Data Center GPU Max (`oneapi` on `pvc`).  `Options.pvc_table`'s rule."""
    return (getattr(target, 'backend', None) == 'oneapi'
            and not getattr(target, 'explicit_simd', False)
            and str(getattr(target.hw, 'model', '')) == 'pvc')


def _asked(context) -> Dict[str, object]:
    """What the caller asked for: by keyword, and by the environment
    (`TF_OPTIONS` and an option's own variable)."""
    from tensorforge.common.options import _from_environment
    asked = dict(_from_environment())
    asked.update(context.get_asked_options().asked())
    return asked


def lookup(key: str, dtype: Datatype) -> Optional[PvcRow]:
    """The row of `key` in `dtype`, or None."""
    return _INDEX.get((key, dtype if isinstance(dtype, str) else dtype.name))


def resolve(row: PvcRow, context) -> Tuple[Dict[str, object], str]:
    """The options `row` sets for `context`'s target and toolchain, and the
    kernel's note.

    A `dpas` row takes DPAS where the accuracy class asked for admits it --
    a split, which `ffma-strict` admits in no class -- and the `ocloc` on
    PATH has IGC 2.42 or later (`intel_spmd.dpas_available`); otherwise the
    FMA path with the row's FMA columns, and the note says why.  A `lanes`
    row asks `multi_element` `auto`.  An `fma` row sets its FMA columns, but
    for what the caller asked for (`CALLERS_OWN`, `REGISTER_OPTIONS`)."""
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    from tensorforge.backend.pir import terms
    form = row.form
    said = []
    plan = FORM_PLANS.get(form)
    if plan is not None:
        level = terms.ACCURACY.get(plan, 'relaxed')
        asked = getattr(context.get_user_options(), 'accuracy', 'ffma')
        if asked == 'ffma-strict':
            said.append(f'{form} not taken: its arithmetic splits F32, and '
                        f'accuracy=ffma-strict takes no split')
            form = 'fma'
        elif not terms.admits(asked, level, split=True):
            said.append(f'{form} not taken: its arithmetic is {level}, below '
                        f'accuracy={asked}')
            form = 'fma'
    if form == 'dpas':
        model = str(getattr(context.target.hw, 'model', ''))
        taken, why = intel_spmd.dpas_available(model)
        if taken:
            options = {'sycl_dpas': True}
            if row.dpas_window is not None:
                options['unguard_window_loads'] = row.dpas_window
            options.update(REGISTER_FORMS.get(row.dpas_registers, {}))
            options = _without_asked(options, context)
            return options, _note(row, 'DPAS' + _said(options, 'sycl_dpas'),
                                  said)
        said.append(f'DPAS not taken: {why}')
        form = 'fma'
    if form == 'lanes':
        return {'multi_element': 'auto'}, _note(row, 'the lanes form', said)
    options = _without_asked(row.fma_options(), context)
    return options, _note(row, 'the FMA path' + _said(options), said)


def _addresses(row: PvcRow, chosen: Dict[str, object],
               context) -> Dict[str, object]:
    """How the kernel of `row`, built with `chosen`, is addressed
    (`Options.lane_bases`): as it was timed, under the IGC the rows were timed
    with and later ones, and a form the row does not name was not.  Under an
    earlier one the option finds it by itself, and the register file goes by
    what a thread holds (`generators.scratch`); neither for a row that says
    not.  Nothing where the caller asked."""
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    asked = _asked(context)
    if 'lane_bases' in asked:
        return {}
    if not intel_spmd.has_later_igc():
        as_timed = {'lane_bases': False, 'sycl_grf': 'auto'}
        return ({option: value for option, value in as_timed.items()
                 if option not in asked} if row.lane_bases is False else {})
    form = ('dpas' if 'sycl_dpas' in chosen else
            'lanes' if 'multi_element' in chosen else 'fma')
    return {'lane_bases': bool(row.lane_bases) and form == row.form}


def _without_asked(options: Dict[str, object], context) -> Dict[str, object]:
    """A row's options but those the caller asked for otherwise: how packed
    operands are read (`CALLERS_OWN`), and the register images' as one
    (`REGISTER_OPTIONS`)."""
    asked = _asked(context)
    if any(option in asked for option in REGISTER_OPTIONS):
        options = {option: value for option, value in options.items()
                   if option not in REGISTER_OPTIONS}
    return {option: value for option, value in options.items()
            if option not in asked}


def _said(options: Dict[str, object], *leave: str) -> str:
    return ''.join(f', {option}={value if isinstance(value, str) else int(value)}'
                   for option, value in options.items() if option not in leave)


def _note(row: PvcRow, what: str, said: List[str]) -> str:
    head = '; '.join(said + [what]) if said else what
    return f'{row.kernel} {row.dtype}: {head} ({row.evidence})'


def apply(descrs: Sequence, context):
    """`(context, note)` for a kernel of `descrs` (legalized): the context the
    generator builds with and the line its comment carries, None where no row
    speaks.  The caller's context where the table is off or cannot speak for
    the target, where the caller asked for an option a row sets or for
    `autotune`, and where no row has the kernel's key; otherwise a context of
    the caller's options and the row's (`resolve`)."""
    options = context.get_user_options()
    if not getattr(options, 'pvc_table', False) or not serves(context.target):
        return context, None
    asked = _asked(context)
    if any(name in asked for name in TABLE_OPTIONS):
        return context, None
    if asked.get('autotune', 'off') not in ('off', False, None):
        return context, None
    row = lookup(kernel_key(descrs), context.fp_type)
    if row is None:
        return context, None
    chosen, note = resolve(row, context)
    chosen = {**chosen, **_addresses(row, chosen, context)}
    if not chosen:
        return context, note
    from tensorforge.common.context import Context
    from tensorforge.common.options import Options
    explicit = dict(context.get_asked_options().asked())
    explicit.update(chosen)
    derived = Context(arch=str(context.target.hw.model),
                      backend=context.target.backend,
                      fp_type=context.fp_type,
                      options=Options(**explicit))
    return derived, note


# --------------------------------------------------------------------------- #
# The rows
# --------------------------------------------------------------------------- #

#: What a DPAS row's evidence names once it is not provisional: the device
#: check, a condition of every DPAS row -- the DPAS build against NumPy on the
#: device (`devcheck`) and its listing read for registers shared across a
#: lane branch's arms (`xlane`), under the IGC the gate admits.  A checksum
#: against the FMA path does not do: it sums every element, and a defect in a
#: few cells hides under 3xTF32's noise.
DEVICE_CHECK = ('devcheck', 'xlane')

#: How much faster than today's text, by floors and by medians, a
#: configuration must be to be a row's build (`choose`): 5 % or more.
WIN = 0.95

#: The most a column taken for the driver's compiler may cost under the
#: reference IGC, by floors and by medians: what two passes of one job differ
#: by.
NOISE = 1.01

#: The most a form of the register images may cost under one of the two
#: compilers, by floors and by medians, where both together gain by it.
LOSS = 1.03


def choose(floors: Mapping[str, float], medians: Mapping[str, float],
           today: str = 'd') -> Optional[str]:
    """The rows' rule: of the configurations a job timed for a kernel, those a
    row may take and today's text (`today`), each by its floor and its median,
    the fastest by floors of those 5 % or more faster than today's text both
    ways (`WIN`); None where none is.  The fastest by floors alone may lose by
    medians where a slower one wins both ways -- SNG2 570315's order-5
    elastic neighbor flux: DPAS with its window loads unguarded 0.895 of
    today's by floors, 0.957 by medians; DPAS 0.908 and 0.916.  Its row is
    DPAS."""
    wins = [name for name in floors
            if name != today and name in medians
            and floors[name] / floors[today] <= WIN
            and medians[name] / medians[today] <= WIN]
    return min(wins, key=lambda name: floors[name], default=None)


def check(rows: Sequence[PvcRow]) -> None:
    """Refuse a table that says what it cannot mean: an unknown form or
    precision, DPAS or the lanes form in double precision (no F64 DPAS on the
    part; the lanes form lost F64), a row that says nothing today's text does
    not, a column that is not a bool, operands read any way but `held` (blocks
    are the default, vectors were never timed), a DPAS window or DPAS's
    register images on a row without DPAS, register images that are none of
    `REGISTER_FORMS` or stand beside a cut (never timed together) or on a row
    of the lanes form, a cut that is not one of `FISSION` or is in F64 (never
    timed), a variant cut that is not a DPAS row's fallback, a DPAS row that
    is neither provisional nor names its device check (`DEVICE_CHECK`), and
    two rows for one key."""
    seen = set()
    for row in rows:
        where = f'pvc table row {row.kernel} {row.dtype}'
        if row.form not in FORMS:
            raise ValueError(f'{where}: form {row.form!r} is not one of {FORMS}')
        if row.dtype not in ('F32', 'F64'):
            raise ValueError(f'{where}: dtype {row.dtype!r}')
        if row.form != 'fma' and row.dtype != 'F32':
            raise ValueError(f'{where}: {row.form} in {row.dtype}')
        for field in [f for f, option in FMA_COLUMNS
                      if option != 'pack_reads'] + ['dpas_window',
                                                    'lane_bases']:
            value = getattr(row, field)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f'{where}: {field} {value!r} is not a bool')
        if row.pack_reads not in (None, 'held'):
            raise ValueError(f'{where}: pack_reads {row.pack_reads!r} is not '
                             f'held')
        if row.dpas_window is not None and row.form != 'dpas':
            raise ValueError(f'{where}: a DPAS window on a {row.form} row')
        for field in ('registers', 'dpas_registers'):
            value = getattr(row, field)
            if value is not None and value not in REGISTER_FORMS:
                raise ValueError(f'{where}: {field} {value!r} is not one of '
                                 f'{tuple(REGISTER_FORMS)}')
        if row.dpas_registers is not None and row.form != 'dpas':
            raise ValueError(f'{where}: DPAS\'s register images on a '
                             f'{row.form} row')
        if row.registers is not None and (row.form == 'lanes'
                                          or row.fission is not None):
            raise ValueError(f'{where}: register images on a row of the '
                             f'lanes form or beside a cut, never timed')
        if row.fission is not None and row.fission not in FISSION:
            raise ValueError(f'{where}: fission {row.fission!r} is not one '
                             f'of {FISSION}')
        if row.fission is not None and row.dtype != 'F32':
            raise ValueError(f'{where}: a cut in {row.dtype}, never timed')
        if row.fission_variant and (row.fission is None
                                    or row.form != 'dpas'):
            raise ValueError(f'{where}: a variant cut is a DPAS row\'s '
                             f'fallback')
        if row.form == 'fma' and not row.fma_options():
            raise ValueError(f'{where}: says nothing today\'s text does not')
        if (row.form == 'dpas' and 'provisional' not in row.evidence
                and not all(word in row.evidence for word in DEVICE_CHECK)):
            raise ValueError(f'{where}: a DPAS row names its device check '
                             f'({", ".join(DEVICE_CHECK)}) or is provisional')
        if not re.fullmatch(r'[0-9a-f]{16}', row.key):
            raise ValueError(f'{where}: key {row.key!r}')
        if (row.key, row.dtype) in seen:
            raise ValueError(f'{where}: a second row for key {row.key}')
        seen.add((row.key, row.dtype))


#: The fission column's variant (wl426-evaluation.txt).  True, variant 1: a
#: DPAS row's FMA fallback takes the cut where the cut is its fastest measured
#: build under IGC 2.42.6, though it loses under 2.41.5 -- the viscoelastic
#: order-4 derivative, 1.37x there.  False, the conservative variant: such a
#: fallback takes its next fastest build without the cut (`fission_variant`),
#: there the window loads unguarded (0.612 of today's under 2.42.6).  The user
#: chose the conservative variant (2026-12-02): the fallback is built where
#: DPAS is not taken -- no ocloc to ask, IGC 1.x or an IGC below 2.42 -- and
#: below 2.42 the cut loses.  This line alone decides it.  No row of `ROWS`
#: takes the variant now: seissol63's viscoelastic derivative has no legal
#: cut past its third operation, and a DPAS row's fallback never takes the
#: cut, which nobody timed under 2.41.5 on seissol63's kernels.  The switch
#: stays for a row that would.
CUT_FALLBACKS = False

#: The rows, measured on the Max 1550 (SNG2) under IGC 2.42.6, the reference
#: IGC, on the kernels SeisSol's seissol63 PVC build generates (its oneapi
#: captures, `tools/bench/data/seissol63/oneapi`: the stars stored sparse,
#: the tensors padded to 32 bytes): SNG2 570314, the kernels whose key or
#: storage had changed against seissol21's, and 570315, those padded
#: otherwise alone -- every configuration of a kernel timed in one job; each
#: row's evidence names it.  Per kernel the configuration `choose` takes --
#: the fastest by floors of those 5 % or more faster than today's text by
#: floors and by medians -- where it is of high or medium confidence.  The
#: configurations: the forms, F32 (FMA, DPAS, the lanes form), DPAS only with
#: its device check passed (`DEVICE_CHECK`); the window loads unguarded (FMA
#: and DPAS); the cut (the elastic derivative, F32: it won nowhere); the lane
#: anchor and the runs (F32 and F64).  A DPAS row's FMA fallback is what
#: `choose` takes of the FMA path's configurations, else today's text; never
#: the cut.
#:
#: In those jobs a packed operand's rows were read `held`
#: (`Options.pack_reads`).  SNG2 581727 (IGC 2.42.6) and 581728 (IGC
#: 1.0.15468, the driver's own) timed the kernels of a time step read in
#: blocks, the default since, with the lane anchor and without.  By them a row
#: asks for the anchor where the driver's compiler takes 5 % or more less time
#: with it, by floors and by medians, and the reference IGC at most 1 % more
#: (`NOISE`) or DPAS.  One of them has to: the order-8 elastic derivative in
#: double precision, which the driver's compiler computes wrong without, in
#: more than 64 KB of scratch space a thread, past which its scheduler
#: confuses two slots.  The rows that asked before keep the anchor: read in
#: blocks they take 0.92 of the time with it under 2.42.6 (19 kernels,
#: geometric mean) and 0.74 under the driver's compiler (28).
#:
#: Blocks are not every kernel's faster way.  By the same jobs a row says
#: `held` where that takes less than 0.95 (`WIN`) of the time in blocks, the
#: ratios of the two compilers multiplied, by floors and by medians, and
#: neither computes it wrong: one text serves both.  The lane anchor is the one
#: the row has in blocks; two kernels that go without it there take it with
#: `held`, by the anchor's own rule among the texts that are read so.
#:
#: SNG2 582240 (IGC 2.42.6) and 582268 (the driver's compiler) timed the
#: forms of the register images (`REGISTER_FORMS`) on the 100 kernels of a
#: time step, elastic and viscoelastic, each beside the options its row had.
#: On the FMA path a row takes the form with the least time of both compilers
#: multiplied, where that is less than 0.95 (`WIN`) in the geometric mean, by
#: floors and by medians, and neither compiler loses more than 3 % (`LOSS`);
#: of forms within 1 % of each other the one that sets fewer options.  Where
#: DPAS computes the kernel under 2.42.6, that compiler decides on DPAS's own
#: (`dpas_registers`) and the driver's on the fallback's.  A form is out where
#: either compiler computed the kernel wrong with it or with the same form
#: unguarded or guarded: with values put back past the budget the driver's
#: compiler gets the order-8 elastic and the order-6 viscoelastic derivative
#: in double precision wrong, with values the order-7 viscoelastic one.
ROWS: Tuple[PvcRow, ...] = (
    # ROWS-BEGIN
    PvcRow('ea48864791b98006', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-4-d-s1 gpu_derivative',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.993 [0.986] under IGC 2.42.6 (NEO 40196.8), '
           'x0.507 [0.491] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('a23cb791c5bc91d9', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-4-d-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.837 [0.837] (high)',
           lane_anchor=True),
    PvcRow('0423a796d3db6845', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-4-d-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.498 [0.472] (high); '
           'register images unguarded (SNG2 582240 and 582268) x0.635 [0.630] under IGC 2.42.6, '
           'x0.744 [0.781] under IGC 1.0.15468',
           lane_anchor=True, registers='unguarded'),
    PvcRow('dc6973e415024e3e', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-4-d-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.890 [0.936] (high); '
           'from the lanes\' places x0.938 [0.942] (SNG2 583503)',
           lane_anchor=True, lane_bases=True),
    PvcRow('bbc0ab8203043633', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-4-d-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.908 [0.924] (medium)',
           lane_anchor=True),
    PvcRow('90d469d661cc6c03', 'F32', 'lanes',
           'bench:seissol63/oneapi/elastic-4-s-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: me x0.607 [0.608] (high)'),
    PvcRow('4e35f756dcb4b03b', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-4-s-s1 gpu_neighboringFlux[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.780 [0.774] (medium); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: a x0.790', lane_anchor=True),
    PvcRow('f89dd7440eca3294', 'F32', 'fma',
           'bench:seissol63/oneapi/elastic-4-s-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.752 [0.851] (medium)',
           lane_anchor=True),
    PvcRow('f2f9218c724b69bf', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-5-d-s1 gpu_derivative',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.837 [0.849] under IGC 2.42.6 (NEO 40196.8), '
           'x0.898 [0.901] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('195bf7e7203deae9', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-5-d-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.883 [0.888] (high); '
           'from the lanes\' places x0.931 [0.938] (SNG2 583503)',
           lane_anchor=True, lane_bases=True),
    PvcRow('40afd8fd4ed42478', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-5-d-s1 gpu_localFluxAll',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 262144, over today\'s text: '
           'register images values x0.830 [0.884] under IGC 2.42.6 (NEO 40196.8), '
           'x0.982 [0.980] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('8810be1f5d065523', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-5-d-s1 gpu_neighboringFlux[0]',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.977 [0.986] under IGC 2.42.6 (NEO 40196.8), '
           'x0.931 [0.930] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('4fe523de3fc300c1', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-5-d-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.547 [0.581] (high); '
           'held over blocks (SNG2 581727 and 581728) x1.031 [1.043] under IGC 2.42.6, x0.481 [0.473] under IGC '
           '1.0.15468',
           lane_anchor=True, pack_reads='held'),
    PvcRow('919f280824fe960d', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-5-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.832 [0.838] (medium); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: a x0.842', lane_anchor=True),
    PvcRow('30e41ffd51febb9d', 'F32', 'fma',
           'bench:seissol63/oneapi/elastic-5-s-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.761 [0.761] (high)',
           lane_anchor=True),
    PvcRow('d60b863a3d6364a9', 'F32', 'lanes',
           'bench:seissol63/oneapi/elastic-5-s-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: me x0.732 [0.730] (high)'),
    PvcRow('7a2e819642bd9556', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-5-s-s1 gpu_neighboringFlux[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.908 [0.916] (medium); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead, '
           'and read in blocks (SNG2 581728) a x0.883 [0.909] under IGC 1.0.15468 (NEO 27642); '
           'DPAS with register images values (SNG2 582240) x0.948 [0.949] under IGC 2.42.6',
           lane_anchor=True, dpas_registers='values'),
    PvcRow('3e2a441efa990e51', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-5-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.566 [0.559] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: a x0.873', lane_anchor=True),
    PvcRow('6736b6973712bcfd', 'F32', 'lanes',
           'bench:seissol63/oneapi/elastic-5-s-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: me x0.635 [0.676] (high)'),
    PvcRow('27d413d09b61313d', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-6-d-s1 gpu_derivative',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 220416: '
           'held over blocks x0.922 [0.929] under IGC 2.42.6 (NEO 40196.8), '
           'x0.982 [0.996] under IGC 1.0.15468 (NEO 27642); '
           'register images reloaded (SNG2 582240 and 582268) x0.767 [0.768] under IGC 2.42.6, '
           'x1.003 [1.007] under IGC 1.0.15468; '
           'from the lanes\' places x0.878 [0.873] (SNG2 583503)',
           pack_reads='held', registers='reloaded', lane_bases=True),
    PvcRow('8c1be56d0a74eeeb', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-6-d-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.540 [0.541] (high)',
           lane_anchor=True),
    PvcRow('73fb007694bb7c9e', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-6-d-s1 gpu_localFluxAll',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 262144, over today\'s text: '
           'register images ahead x0.846 [0.843] under IGC 2.42.6 (NEO 40196.8), '
           'x1.015 [1.012] under IGC 1.0.15468 (NEO 27642)',
           registers='ahead'),
    PvcRow('552891c1d4c3509e', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-6-d-s1 gpu_neighboringFlux[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: ar0 x0.805 [0.798] (medium)',
           lane_anchor=True, block_runs=False),
    PvcRow('673f4a19373e7f77', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-6-d-s1 gpu_volume',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.786 [0.783] under IGC 2.42.6 (NEO 40196.8), '
           'x0.919 [0.923] under IGC 1.0.15468 (NEO 27642); '
           'held over blocks (SNG2 581727 and 581728) x0.769 [0.773] under IGC 2.42.6, x1.032 [1.033] under IGC '
           '1.0.15468; '
           'register images unguarded (SNG2 582240 and 582268) x0.789 [0.786] under IGC 2.42.6, '
           'x0.971 [0.971] under IGC 1.0.15468',
           lane_anchor=True, pack_reads='held', registers='unguarded'),
    PvcRow('10cf8a7b425cce8a', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-6-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.785 [0.785] (medium); '
           'devcheck dpu 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead, '
           'and read in blocks (SNG2 581728) a x0.945 [0.948] under IGC 1.0.15468 (NEO 27642); '
           'the fallback held over blocks (SNG2 581728) x0.940 [0.937] under IGC 1.0.15468; '
           'the fallback with register images unguarded (SNG2 582268) x0.912 [0.912] under IGC 1.0.15468',
           lane_anchor=True, dpas_window=True, pack_reads='held', registers='unguarded'),
    PvcRow('c2736098738e9873', 'F32', 'fma',
           'bench:seissol63/oneapi/elastic-6-s-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.619 [0.611] (high)',
           lane_anchor=True),
    PvcRow('73fb007694bb7c9e', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-6-s-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.720 [0.718] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead; '
           'DPAS with register images ahead_unguarded (SNG2 582240) x0.913 [0.916] under IGC 2.42.6; '
           'the fallback with register images ahead_unguarded (SNG2 582268) x0.932 [0.931] under IGC 1.0.15468',
           dpas_registers='ahead_unguarded', registers='ahead_unguarded'),
    PvcRow('552891c1d4c3509e', 'F32', 'fma',
           'bench:seissol63/oneapi/elastic-6-s-s1 gpu_neighboringFlux[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: ar0 x0.715 [0.734] (medium)',
           lane_anchor=True, block_runs=False),
    PvcRow('c8ef1409ae427d6a', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-6-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.656 [0.657] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead; '
           'from the lanes\' places x0.827 [0.849] (SNG2 583503)',
           lane_bases=True),
    PvcRow('087ecf257f0089de', 'F32', 'lanes',
           'bench:seissol63/oneapi/elastic-6-s-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: me x0.693 [0.695] (high)'),
    PvcRow('db28b0c614f160e8', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-7-d-s1 gpu_neighboringFlux[0]',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.957 [0.956] under IGC 2.42.6 (NEO 40196.8), '
           'x0.869 [0.890] under IGC 1.0.15468 (NEO 27642); '
           'register images values (SNG2 582240 and 582268) x0.949 [0.935] under IGC 2.42.6, '
           'x0.822 [0.840] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('69bf32a7180a15e6', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-7-s-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.876 [0.873] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: du x0.906, '
           'and read in blocks (SNG2 581728) a x0.895 [0.893] under IGC 1.0.15468 (NEO 27642); '
           'the fallback with register images reloaded_unguarded (SNG2 582268) x0.818 [0.818] under IGC 1.0.15468; '
           'from the lanes\' places x0.660 [0.662] (SNG2 583503)',
           lane_anchor=True, window=True, registers='reloaded_unguarded', lane_bases=True),
    PvcRow('1313995ecf9c925b', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-7-s-s1 gpu_neighboringFlux[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.607 [0.622] (medium); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: ar0 x0.653', lane_anchor=True, block_runs=False),
    PvcRow('e8ee0d762e31b290', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-7-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.578 [0.579] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: du x0.926',
           window=True),
    PvcRow('1aee10e5a33e8938', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-7-s-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.816 [0.789] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead; '
           'DPAS with register images values (SNG2 582240) x0.835 [0.827] under IGC 2.42.6',
           dpas_registers='values'),
    PvcRow('5769aa83fd7c880b', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-8-d-s1 gpu_derivative',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 95104, read in blocks: '
           'a x1.001 [1.007] under IGC 2.42.6 (NEO 40196.8), '
           'x0.836 [0.849] under IGC 1.0.15468 (NEO 27642), wrong without',
           lane_anchor=True),
    PvcRow('fc02a4358253b27a', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-8-d-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.942 [0.944] (high)',
           lane_anchor=True),
    PvcRow('93cd05c980ff0e94', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-8-d-s1 gpu_neighboringFlux[0]',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 223104, over today\'s text: '
           'register images values x0.783 [0.778] under IGC 2.42.6 (NEO 40196.8), '
           'x0.825 [0.831] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('df4a43d9120612fa', 'F64', 'fma',
           'bench:seissol63/oneapi/elastic-8-d-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.948 [0.949] (high)',
           lane_anchor=True),
    PvcRow('69ea1f8608ee8fd7', 'F32', 'fma',
           'bench:seissol63/oneapi/elastic-8-s-s1 gpu_derivative',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 182720: '
           'held over blocks x0.903 [0.903] under IGC 2.42.6 (NEO 40196.8), '
           'x0.807 [0.809] under IGC 1.0.15468 (NEO 27642); held with a over held x1.008 [1.007] and x0.517 [0.520]; '
           'register images reloaded (SNG2 582240 and 582268) x0.859 [0.855] under IGC 2.42.6, '
           'x0.818 [0.821] under IGC 1.0.15468; '
           'from the lanes\' places x0.878 [0.874] (SNG2 583503)',
           lane_anchor=True, pack_reads='held', registers='reloaded', lane_bases=True),
    PvcRow('c2f5924393f4b7c7', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-8-s-s1 gpu_localFluxAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.873 [0.875] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: ar0 x0.919; '
           'the fallback held over blocks (SNG2 581728) x0.776 [0.777] under IGC 1.0.15468; '
           'DPAS with register images values (SNG2 582240) x0.920 [0.920] under IGC 2.42.6; '
           'the fallback with register images reloaded (SNG2 582268) x0.914 [0.924] under IGC 1.0.15468',
           lane_anchor=True, block_runs=False, pack_reads='held', dpas_registers='values', registers='reloaded'),
    PvcRow('fbeaba2a95b9924e', 'F32', 'fma',
           'bench:seissol63/oneapi/elastic-8-s-s1 gpu_neighboringFlux[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.893 [0.895] (medium)',
           lane_anchor=True),
    PvcRow('4d2a741e2ec5f43a', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-8-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.332 [0.329] (medium); '
           'devcheck dpu 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: ar0 x0.808',
           lane_anchor=True, block_runs=False, dpas_window=True),
    PvcRow('baafa098fbb327e4', 'F32', 'dpas',
           'bench:seissol63/oneapi/elastic-8-s-s1 gpu_volume',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.791 [0.793] (high); '
           'devcheck dpu 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead', dpas_window=True),
    PvcRow('605a449ca79f3ef8', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-d-s1 gpu_derivative',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 241856, over today\'s text: '
           'register images values x0.845 [0.848] under IGC 2.42.6 (NEO 40196.8), '
           'x1.027 [1.017] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('cc4f62038fe7c308', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-d-s1 gpu_fluxLocalAll',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 239424, over today\'s text: '
           'register images values x0.840 [0.847] under IGC 2.42.6 (NEO 40196.8), '
           'x0.833 [0.856] under IGC 1.0.15468 (NEO 27642); '
           'from the lanes\' places x0.851 [0.831] (SNG2 583503)',
           registers='values', lane_bases=True),
    PvcRow('dd4bc5d2bbe9afde', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-d-s1 gpu_local',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.894 [0.895] under IGC 2.42.6 (NEO 40196.8), '
           'x0.931 [0.930] under IGC 1.0.15468 (NEO 27642); '
           'register images unguarded (SNG2 582240 and 582268) x0.961 [0.961] under IGC 2.42.6, '
           'x0.629 [0.630] under IGC 1.0.15468',
           lane_anchor=True, registers='unguarded'),
    PvcRow('e6e46d4db84749d6', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.395 [0.403] (high)',
           lane_anchor=True),
    PvcRow('8a2a302d8d40a2c9', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.673 [0.664] (high)',
           lane_anchor=True),
    PvcRow('7d4d7600e545ea87', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-s-s1 gpu_fluxLocalAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.912 [0.890] (high); '
           'register images values (SNG2 582240 and 582268) x0.899 [0.913] under IGC 2.42.6, '
           'x0.945 [0.949] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('23516876acdf8650', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-4-s-s1 gpu_local',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.996 [0.996] under IGC 2.42.6 (NEO 40196.8), '
           'x0.719 [0.721] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('06d6a9a04ad4c4fe', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-d-s1 gpu_derivative',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 130496, read in blocks: '
           'a x0.996 [0.995] under IGC 2.42.6 (NEO 40196.8), '
           'x0.801 [0.803] under IGC 1.0.15468 (NEO 27642); '
           'held over blocks (SNG2 581727 and 581728) x0.962 [0.964] under IGC 2.42.6, x0.919 [0.919] under IGC '
           '1.0.15468; '
           'register images values (SNG2 582240 and 582268) x0.659 [0.657] under IGC 2.42.6, '
           'x0.774 [0.778] under IGC 1.0.15468; '
           'from the lanes\' places x0.917 [0.918] (SNG2 583503)',
           lane_anchor=True, pack_reads='held', registers='values', lane_bases=True),
    PvcRow('89ff8c007563d979', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-d-s1 gpu_fluxLocalAll',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 156608, read in blocks: '
           'a x0.572 [0.572] under IGC 2.42.6 (NEO 40196.8), '
           'x0.870 [0.873] under IGC 1.0.15468 (NEO 27642); '
           'register images unguarded (SNG2 582240 and 582268) x0.428 [0.432] under IGC 2.42.6, '
           'x0.919 [0.917] under IGC 1.0.15468',
           lane_anchor=True, registers='unguarded'),
    PvcRow('987a1834b031536d', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-d-s1 gpu_local',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 214720, read in blocks: '
           'a x0.972 [0.968] under IGC 2.42.6 (NEO 40196.8), '
           'x0.919 [0.924] under IGC 1.0.15468 (NEO 27642); '
           'register images values (SNG2 582240 and 582268) x0.978 [0.978] under IGC 2.42.6, '
           'x0.869 [0.866] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('6e2bc932de062683', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.938 [0.890] (high); '
           'held over blocks (SNG2 581727 and 581728) x1.006 [1.005] under IGC 2.42.6, x0.690 [0.643] under IGC '
           '1.0.15468',
           lane_anchor=True, pack_reads='held'),
    PvcRow('11dea7e09b27d327', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-d-s1 gpu_volumeExt',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.427 [0.425] (high)',
           lane_anchor=True),
    PvcRow('2117f566bed3957b', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.373 [0.387] (medium); '
           'devcheck dpu 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: a x0.833; '
           'DPAS with register images ahead (SNG2 582240) x0.489 [0.489] under IGC 2.42.6; '
           'the fallback with register images values (SNG2 582268) x0.766 [0.765] under IGC 1.0.15468; '
           'from the lanes\' places x0.886 [0.902] (SNG2 583503)',
           lane_anchor=True, dpas_window=True, dpas_registers='ahead', registers='values', lane_bases=True),
    PvcRow('63d02d6c3860776b', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_fluxLocalAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.907 [0.916] (medium); '
           'devcheck dpu 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead, '
           'and read in blocks (SNG2 581728) a x0.850 [0.852] under IGC 1.0.15468 (NEO 27642); '
           'the fallback with register images values (SNG2 582268) x0.584 [0.559] under IGC 1.0.15468; '
           'from the lanes\' places x0.912 [0.914] (SNG2 583503)',
           lane_anchor=True, dpas_window=True, registers='values', lane_bases=True),
    PvcRow('f59e65f4ed72c08e', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.936 [0.936] (medium)',
           lane_anchor=True),
    PvcRow('e43180ff7b2fee36', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_local',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.996 [0.997] under IGC 2.42.6 (NEO 40196.8), '
           'x0.878 [0.893] under IGC 1.0.15468 (NEO 27642); '
           'register images values (SNG2 582240 and 582268) x0.978 [0.973] under IGC 2.42.6, '
           'x0.798 [0.684] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('f13f0841059f46df', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_neighborFluxExt[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.899 [0.888] (high)',
           lane_anchor=True),
    PvcRow('6b80755c6994639e', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.505 [0.514] (medium); '
           'devcheck dpu 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: a x0.825; '
           'from the lanes\' places x0.941 [0.949] (SNG2 583503)',
           lane_anchor=True, dpas_window=True, lane_bases=True),
    PvcRow('bc397118afa74ed5', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-5-s-s1 gpu_volumeExt',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.491 [0.524] (medium)',
           lane_anchor=True),
    PvcRow('e00d73c629b62d29', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-d-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 131072: r0 x0.857 [0.861] (medium)',
           block_runs=False),
    PvcRow('9ec9a24d36e16405', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-d-s1 gpu_fluxLocalAll',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 109312, read in blocks: '
           'a x1.001 [1.004] under IGC 2.42.6 (NEO 40196.8), '
           'x0.844 [0.841] under IGC 1.0.15468 (NEO 27642); '
           'register images ahead_unguarded (SNG2 582240 and 582268) x0.732 [0.734] under IGC 2.42.6, '
           'x0.971 [0.990] under IGC 1.0.15468; '
           'from the lanes\' places x0.772 [0.773] (SNG2 583503)',
           lane_anchor=True, registers='ahead_unguarded', lane_bases=True),
    PvcRow('387ffa00cdfbe4c9', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-d-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.598 [0.593] (high)',
           lane_anchor=True),
    PvcRow('5fe49978e9891d2f', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-d-s1 gpu_local',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 141696, read in blocks: '
           'a x0.994 [0.995] under IGC 2.42.6 (NEO 40196.8), '
           'x0.811 [0.819] under IGC 1.0.15468 (NEO 27642); '
           'register images unguarded (SNG2 582240 and 582268) x0.974 [0.972] under IGC 2.42.6, '
           'x0.805 [0.844] under IGC 1.0.15468',
           lane_anchor=True, registers='unguarded'),
    PvcRow('90116732f23b8093', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-d-s1 gpu_neighbor',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 212288, read in blocks: '
           'a x0.993 [0.993] under IGC 2.42.6 (NEO 40196.8), '
           'x0.857 [0.847] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('42c2f780d7cfc9a9', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.861 [0.857] under IGC 2.42.6 (NEO 40196.8), '
           'x0.793 [0.833] under IGC 1.0.15468 (NEO 27642); '
           'register images values (SNG2 582240 and 582268) x0.824 [0.816] under IGC 2.42.6, '
           'x0.880 [0.899] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('098876d1637416ca', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.365 [0.367] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: ar0 x0.860; '
           'the fallback held over blocks (SNG2 581728) x0.936 [0.936] under IGC 1.0.15468; '
           'DPAS with register images ahead_unguarded (SNG2 582240) x0.698 [0.697] under IGC 2.42.6',
           lane_anchor=True, block_runs=False, pack_reads='held', dpas_registers='ahead_unguarded'),
    PvcRow('9ec9a24d36e16405', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_fluxLocalAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.906 [0.901] (high); '
           'from the lanes\' places x0.870 [0.873] (SNG2 583503)',
           lane_anchor=True, lane_bases=True),
    PvcRow('387ffa00cdfbe4c9', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_fsgKernel[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.802 [0.800] (high)',
           lane_anchor=True),
    PvcRow('5fe49978e9891d2f', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_local',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 262144, over today\'s text: '
           'register images values x0.964 [0.963] under IGC 2.42.6 (NEO 40196.8), '
           'x0.798 [0.832] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('90116732f23b8093', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_neighbor',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 262144, read in blocks: '
           'a x0.999 [0.999] under IGC 2.42.6 (NEO 40196.8), '
           'x0.875 [0.874] under IGC 1.0.15468 (NEO 27642); '
           'register images values (SNG2 582240 and 582268) x0.979 [0.979] under IGC 2.42.6, '
           'x0.679 [0.681] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('42c2f780d7cfc9a9', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_neighborFluxExt[0]',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.775 [0.745] (medium); '
           'register images values (SNG2 582240 and 582268) x0.919 [0.916] under IGC 2.42.6, '
           'x0.957 [0.950] under IGC 1.0.15468',
           lane_anchor=True, registers='values'),
    PvcRow('0bdfff10cb22888a', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.549 [0.584] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead'),
    PvcRow('95f0f90c39f96a7f', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-6-s-s1 gpu_volumeExt',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.629 [0.621] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: a x0.840', lane_anchor=True),
    PvcRow('f836523bafb4b178', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-d-s1 gpu_fluxLocalAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: ar0 x0.857 [0.859] (high); '
           'held over blocks (SNG2 581727 and 581728) x0.743 [0.744] under IGC 2.42.6, x0.924 [0.921] under IGC '
           '1.0.15468',
           lane_anchor=True, block_runs=False, pack_reads='held'),
    PvcRow('bba44c9370edb146', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-d-s1 gpu_local',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 96000, over today\'s text: '
           'register images ahead_unguarded x0.854 [0.856] under IGC 2.42.6 (NEO 40196.8), '
           'x0.876 [0.878] under IGC 1.0.15468 (NEO 27642)',
           registers='ahead_unguarded'),
    PvcRow('c301f0ee408d677c', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-d-s1 gpu_neighbor',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 141568, read in blocks: '
           'a x0.999 [0.999] under IGC 2.42.6 (NEO 40196.8), '
           'x0.823 [0.817] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('c7535db8e7bd4733', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 232448, read in blocks: '
           'a x0.986 [0.986] under IGC 2.42.6 (NEO 40196.8), '
           'x0.830 [0.829] under IGC 1.0.15468 (NEO 27642); '
           'register images ahead_unguarded (SNG2 582240 and 582268) x0.720 [0.724] under IGC 2.42.6, '
           'x0.761 [0.744] under IGC 1.0.15468; '
           'from the lanes\' places x1.304 [1.294] under IGC 1.0.15468, in the large register file alone '
           'x1.093 [1.068] (SNG2 583569)',
           lane_anchor=True, registers='ahead_unguarded', lane_bases=False),
    PvcRow('b2da999e9e02f8c1', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-d-s1 gpu_volumeExt',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: r0 x0.936 [0.944] (medium); '
           'held over blocks (SNG2 581727 and 581728) x0.950 [0.956] under IGC 2.42.6, x0.818 [0.830] under IGC '
           '1.0.15468; held with a over held x0.851 [0.848] and x0.838 [0.851]',
           lane_anchor=True, block_runs=False, pack_reads='held'),
    PvcRow('adea6fe18476d4c8', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-7-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 65536: dp x0.319 [0.318] (medium); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: ar0 x0.907; '
           'the fallback with register images reloaded (SNG2 582268) x0.935 [0.936] under IGC 1.0.15468',
           lane_anchor=True, block_runs=False, registers='reloaded'),
    PvcRow('82220a9b94511661', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-7-s-s1 gpu_fluxLocalAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.573 [0.578] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: du x0.696, '
           'and read in blocks (SNG2 581728) a x0.890 [0.887] under IGC 1.0.15468 (NEO 27642); '
           'DPAS with register images unguarded (SNG2 582240) x0.747 [0.744] under IGC 2.42.6',
           lane_anchor=True, window=True, dpas_registers='unguarded'),
    PvcRow('dcd352ae1391c06f', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-s-s1 gpu_local',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 183552, over today\'s text: '
           'register images values x0.986 [0.985] under IGC 2.42.6 (NEO 40196.8), '
           'x0.863 [0.881] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('8059a208232e36ac', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-7-s-s1 gpu_neighborFluxExt[0]',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 262144, over today\'s text: '
           'register images ahead_unguarded x0.986 [0.982] under IGC 2.42.6 (NEO 40196.8), '
           'x0.795 [0.795] under IGC 1.0.15468 (NEO 27642)',
           registers='ahead_unguarded'),
    PvcRow('ee5994b8bb769563', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-7-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.591 [0.593] (medium); '
           'devcheck dpu 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: a x0.866; '
           'from the lanes\' places x0.494 [0.499] (SNG2 583503)',
           lane_anchor=True, dpas_window=True, lane_bases=True),
    PvcRow('5af46c6b2fd68e04', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-7-s-s1 gpu_volumeExt',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dpu x0.581 [0.605] (medium); '
           'devcheck dpu 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: du x0.867; '
           'the fallback with register images values (SNG2 582268) x0.923 [0.923] under IGC 1.0.15468',
           window=True, dpas_window=True, registers='values'),
    PvcRow('3b16e3e090793f9f', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-d-s1 gpu_fluxLocalAll',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 55616, over today\'s text: '
           'register images values x0.570 [0.593] under IGC 2.42.6 (NEO 40196.8), '
           'x0.787 [0.792] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('41c43861ea194a5f', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-d-s1 gpu_neighbor',
           'SNG2 581727 and 581728, seissol63 oneapi, batch 99136, read in blocks: '
           'a x1.002 [1.000] under IGC 2.42.6 (NEO 40196.8), '
           'x0.813 [0.814] under IGC 1.0.15468 (NEO 27642)',
           lane_anchor=True),
    PvcRow('2afc33fdfe0a1c0c', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.915 [0.918] (medium); '
           'held over blocks (SNG2 581727 and 581728) x0.934 [0.939] under IGC 2.42.6, x0.951 [0.968] under IGC '
           '1.0.15468; '
           'register images values (SNG2 582240 and 582268) x0.536 [0.537] under IGC 2.42.6, '
           'x0.631 [0.620] under IGC 1.0.15468',
           lane_anchor=True, pack_reads='held', registers='values'),
    PvcRow('67d3558f9753a420', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-d-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: a x0.869 [0.869] (high)',
           lane_anchor=True),
    PvcRow('17cde54c7a317808', 'F64', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-d-s1 gpu_volumeExt',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 167808, over today\'s text: '
           'register images values x0.989 [0.985] under IGC 2.42.6 (NEO 40196.8), '
           'x0.688 [0.655] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('eef1610ffd25ef0c', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_derivative',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 65536: dp x0.329 [0.330] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: ar0 x0.811; '
           'the fallback held over blocks (SNG2 581728) x0.923 [0.926] under IGC 1.0.15468',
           lane_anchor=True, block_runs=False, pack_reads='held'),
    PvcRow('5bb45f882e521606', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_fluxLocalAll',
           'SNG2 570315, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.530 [0.531] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead'),
    PvcRow('e11345e23b5c835d', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_local',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 135680, over today\'s text: '
           'register images values x1.003 [1.005] under IGC 2.42.6 (NEO 40196.8), '
           'x0.851 [0.866] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('41c43861ea194a5f', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_neighbor',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 198272, over today\'s text: '
           'register images values x0.987 [0.987] under IGC 2.42.6 (NEO 40196.8), '
           'x0.871 [0.891] under IGC 1.0.15468 (NEO 27642)',
           registers='values'),
    PvcRow('b765476de6eecf19', 'F32', 'fma',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_neighborFluxExt[0]',
           'SNG2 582240 and 582268, seissol63 oneapi, batch 262144, over today\'s text: '
           'register images values x0.786 [0.780] under IGC 2.42.6 (NEO 40196.8), '
           'x0.817 [0.787] under IGC 1.0.15468 (NEO 27642); '
           'from the lanes\' places x0.945 [0.932] (SNG2 583503)',
           registers='values', lane_bases=True),
    PvcRow('67d3558f9753a420', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_projectToDR[0]',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.626 [0.620] (high); '
           'devcheck dp 0 of 16 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; FMA fallback: ar0 x0.919; '
           'from the lanes\' places x0.452 [0.454] (SNG2 583503)',
           lane_anchor=True, block_runs=False, lane_bases=True),
    PvcRow('17cde54c7a317808', 'F32', 'dpas',
           'bench:seissol63/oneapi/viscoelastic-8-s-s1 gpu_volumeExt',
           'SNG2 570314, IGC 2.42.6 (NEO 40196.8), seissol63 oneapi, batch 262144: dp x0.236 [0.235] (high); '
           'devcheck dp 0 of 16 and 1024 elements off NumPy (d 0), 0 of 1024 off d; xlane2 0; '
           'FMA fallback: d, no FMA-path build 5 % ahead; '
           'from the lanes\' places x0.918 [0.930] (SNG2 583503)',
           lane_bases=True),
    # ROWS-END
)

check(ROWS)
_INDEX: Dict[Tuple[str, str], PvcRow] = {(r.key, r.dtype): r for r in ROWS}

__all__ = ['DEVICE_CHECK', 'FMA_COLUMNS', 'FORMS', 'PvcRow', 'ROWS', 'TABLE_OPTIONS', 'apply',
           'canonical', 'check', 'kernel_key', 'key_for', 'layouts', 'lookup',
           'operations', 'resolve', 'serves']

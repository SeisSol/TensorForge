# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The PVC table (`Options.pvc_table`): how TensorForge builds a kind of
kernel on the Data Center GPU Max, under DPC++'s SPMD lowering (`oneapi` on
`pvc`), where the caller left the choice to it.

A row names a kind of kernel by its key (`kernel_key`: the operations, without
the layout) and its precision, and says

* the form: `fma`, the per-element kernel on the FMA path, today's; `dpas`,
  `Options.sycl_dpas`; `lanes`, `Options.multi_element` `auto`, whose rule
  takes the lanes form for the kernel;
* the FMA path's columns (`FMA_COLUMNS`): the lane anchor
  (`Options.sycl_lane_anchor`), the sub-group runs (`Options.spmd_block_runs`)
  and the window loads (`Options.unguard_window_loads`), unset meaning
  today's; and the fission column, F32 (`FISSION`): the derivative cut before
  every step, a build of its own whose other FMA columns are not taken with
  it.  They apply wherever the kernel is built on the FMA path: an `fma` row,
  and a `dpas` row the gate or the accuracy class turns back (`resolve`);
* the window loads of its DPAS form (`dpas_window`), where DPAS is taken;
* where its key was taken (`kernel`) and its evidence: the jobs, the ratios,
  the IGC it was measured under, and whether it is provisional.

Each row is one measured build per path: the fastest single configuration a
job timed, never two of them combined where nobody timed the combination.

The table is static, measured offline: nothing is compiled at generation to
choose, the build is reproducible, and a kernel without a row keeps today's
text.  A caller who asked for any option a row sets (`TABLE_OPTIONS`), or for
`autotune`, gets no row: what was asked is built as asked.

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
from typing import Dict, List, Optional, Sequence, Tuple

from tensorforge.common.basic_types import Addressing, Datatype

#: The forms a row may name.
FORMS = ('fma', 'dpas', 'lanes')

#: The FMA path's columns: the row's field and the option it sets.  Applied
#: where the kernel is built on the FMA path alone (`resolve`).  The window
#: column is `unguard_window_loads` 1 (True) or as auto writes it (None).
FMA_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ('lane_anchor', 'sycl_lane_anchor'),
    ('block_runs', 'spmd_block_runs'),
    ('window', 'unguard_window_loads'),
)

#: The fission column's values: the cut a row's FMA path is built with,
#: `Options.fission` 2 cut where the criterion asks (`generator.reread_cuts`)
#: -- between every two operations reading one batch-constant operator over
#: the same window (the viscoelastic derivative, SNG2 569248's and 569362's
#: `cutwin`), or over any window (the elastic derivative, 569362's `cutop`).
FISSION: Tuple[str, ...] = ('window_rereads', 'operator_rereads')

#: Every option a row may set.  A caller who asked for one of them -- by
#: keyword or by the environment -- gets no row, nor does one who asked for
#: `autotune`.
TABLE_OPTIONS: Tuple[str, ...] = ('sycl_dpas', 'multi_element') + tuple(
    option for _, option in FMA_COLUMNS) + ('fission', 'fission_cut')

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
    #: capture of `tools/bench/data`.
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
    #: `Options.unguard_window_loads` where the row's DPAS is taken; None:
    #: today's, auto.
    dpas_window: Optional[bool] = None
    #: The cut on the FMA path, F32 (`FISSION`); None: uncut.  Where it is
    #: taken the row's other FMA columns are not: the cut was timed alone.
    fission: Optional[str] = None
    #: The cut is variant 1's alone (`CUT_FALLBACKS`): a DPAS row's FMA
    #: fallback that the cut loses under IGC 2.41.5.  Where the variant is off,
    #: the row's other FMA columns are its fallback.
    fission_variant: bool = False

    def fma_options(self) -> Dict[str, object]:
        """The FMA path's options this row sets: its cut (`FISSION`) where it
        has one and the variant takes it, else its `FMA_COLUMNS`."""
        if self.fission is not None and (CUT_FALLBACKS
                                         or not self.fission_variant):
            return {'fission': 2, 'fission_cut': self.fission}
        return {option: getattr(self, field) for field, option in FMA_COLUMNS
                if getattr(self, field) is not None}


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
    """One operation, without the layout: its kind; its destination and every
    operand by role, name without the family index, and the box the operation
    covers of it after range narrowing (`effective_boxes`); a contraction's
    axes and whether it accumulates; an elementwise operation's or a
    reduction's operator; the tensors a guard reads.  Not `summary`, whose
    slices show a view's box as stored."""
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


def canonical(descrs: Sequence) -> str:
    """The operations of a description list, one a line (`_line`), loops
    written out (`operations`): nothing of strides, padding, alignment,
    values or options."""
    return '\n'.join(_line(op) for descr in descrs
                     for op in descr.operations())


def kernel_key(descrs: Sequence) -> str:
    """The key a row names a kind of kernel by: a digest of `canonical`.

    Without the layout, because the captures the rows are measured on are
    laid out for NVIDIA and SeisSol's PVC builds pad to 32 bytes; without the
    family index, so that the sixteen neighbor fluxes, the eight projections
    to the fault and the four free-surface kernels of one configuration share
    their row.  A kernel built otherwise -- the neighbor flux premultiplied,
    three operations for four -- is a different kernel and has another key.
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

    A `dpas` row takes DPAS where the accuracy class asked for admits it and
    the `ocloc` on PATH has IGC 2.42 or later (`intel_spmd.dpas_available`);
    otherwise the FMA path with the row's FMA columns, and the note says why.
    A `lanes` row asks `multi_element` `auto`.  An `fma` row sets its FMA
    columns."""
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    from tensorforge.backend.pir import terms
    form = row.form
    said = []
    plan = FORM_PLANS.get(form)
    if plan is not None:
        level = terms.ACCURACY.get(plan, 'relaxed')
        asked = getattr(context.get_user_options(), 'accuracy', 'relaxed')
        if not terms.admits(asked, level):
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
            return options, _note(row, 'DPAS' + _said(options, 'sycl_dpas'),
                                  said)
        said.append(f'DPAS not taken: {why}')
        form = 'fma'
    if form == 'lanes':
        return {'multi_element': 'auto'}, _note(row, 'the lanes form', said)
    options = row.fma_options()
    return options, _note(row, 'the FMA path' + _said(options), said)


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


def check(rows: Sequence[PvcRow]) -> None:
    """Refuse a table that says what it cannot mean: an unknown form or
    precision, DPAS or the lanes form in double precision (no F64 DPAS on the
    part; the lanes form lost F64), a row that says nothing today's text does
    not, a column that is not a bool, a DPAS window on a row without DPAS, a
    cut that is not one of `FISSION` or is in F64 (never timed), a variant cut
    that is not a DPAS row's fallback, a DPAS row that is neither provisional
    nor names its device check (`DEVICE_CHECK`), and two rows for one key."""
    seen = set()
    for row in rows:
        where = f'pvc table row {row.kernel} {row.dtype}'
        if row.form not in FORMS:
            raise ValueError(f'{where}: form {row.form!r} is not one of {FORMS}')
        if row.dtype not in ('F32', 'F64'):
            raise ValueError(f'{where}: dtype {row.dtype!r}')
        if row.form != 'fma' and row.dtype != 'F32':
            raise ValueError(f'{where}: {row.form} in {row.dtype}')
        for field in [f for f, _ in FMA_COLUMNS] + ['dpas_window']:
            value = getattr(row, field)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f'{where}: {field} {value!r} is not a bool')
        if row.dpas_window is not None and row.form != 'dpas':
            raise ValueError(f'{where}: a DPAS window on a {row.form} row')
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
#: below 2.42 the cut loses.  This line alone decides it.
CUT_FALLBACKS = False

#: The rows, measured on the Max 1550 (SNG2) under IGC 2.42.6, the reference
#: IGC; each row's evidence names its jobs.  Per kernel the fastest single
#: configuration measured, where it wins by 5 % or more (the bisect's own rule
#: for the anchor and the runs): the forms, F32 (569248: FMA, DPAS, the lanes
#: form), DPAS only with its device check passed (`DEVICE_CHECK`); the window
#: loads unguarded (569362, FMA and DPAS); the cut (569248 and 569362, F32);
#: the lane anchor and the runs (569417, F32 and F64, its high and medium
#: confidence rows).  A DPAS row's FMA fallback is the fastest FMA-path build
#: measured for it.
ROWS: Tuple[PvcRow, ...] = (
    # ROWS-BEGIN
    PvcRow('1f0ba8bc79d88846', 'F64', 'fma',
           'bench:elastic-4-d-s1 gpu_fsgKernel[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.921 [0.921] (high)', lane_anchor=True),
    PvcRow('58423e041db9e194', 'F32', 'fma',
           'bench:elastic-4-s-s1 gpu_neighboringFlux[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.877 [0.875] (high)', lane_anchor=True),
    PvcRow('5417a7c8dfb0b5ea', 'F64', 'fma',
           'bench:elastic-5-d-s1 gpu_neighboringFlux[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.928 [0.909] (high)', lane_anchor=True),
    PvcRow('f28a361762235a31', 'F32', 'fma',
           'bench:elastic-5-s-s1 gpu_fsgKernel[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.870 [0.873] (high)', lane_anchor=True),
    PvcRow('5417a7c8dfb0b5ea', 'F32', 'dpas',
           'bench:elastic-5-s-s1 gpu_neighboringFlux[0]',
           '569248 dp 0.92, me 1.05 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('d417795c4f3be393', 'F64', 'fma',
           'bench:elastic-6-d-s1 gpu_neighboringFlux[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: ar0 x0.813 [0.787]; '
           'next a x0.814 (medium)', lane_anchor=True, block_runs=False),
    PvcRow('66efe23244916216', 'F32', 'fma',
           'bench:elastic-6-s-s1 gpu_fsgKernel[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.693 [0.692] (high)', lane_anchor=True),
    PvcRow('d417795c4f3be393', 'F32', 'dpas',
           'bench:elastic-6-s-s1 gpu_neighboringFlux[0]',
           '569248 dp 0.88, me 1.04 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('1dca79baec332bd0', 'F64', 'fma',
           'bench:viscoelastic-4-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.880 [0.873] (high)', lane_anchor=True),
    PvcRow('a345643a17d773aa', 'F64', 'fma',
           'bench:viscoelastic-5-d-s1 gpu_neighborFluxExt[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.908 [0.903] (high)', lane_anchor=True),
    PvcRow('a345643a17d773aa', 'F32', 'fma',
           'bench:viscoelastic-5-s-s1 gpu_neighborFluxExt[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.943 [0.962] (medium)', lane_anchor=True),
    PvcRow('c07bf86f5aa44c38', 'F64', 'fma',
           'bench:viscoelastic-6-d-s1 gpu_fsgKernel[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.613 [0.607] (high)', lane_anchor=True),
    PvcRow('c07bf86f5aa44c38', 'F32', 'fma',
           'bench:viscoelastic-6-s-s1 gpu_fsgKernel[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.804 [0.805] (high)', lane_anchor=True),
    PvcRow('8f65a027e1b56c46', 'F32', 'dpas',
           'bench:viscoelastic-6-s-s1 gpu_neighborFluxExt[0]',
           '569248 dp 0.88 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: ar0 x0.890 [0.850]; '
           'next a x0.893 (medium)', lane_anchor=True, block_runs=False),
    PvcRow('936fcb7e5e5966f2', 'F64', 'fma',
           'elastic-linearck-o4-d gpu_derivative',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.879 [0.881] (high)', lane_anchor=True),
    PvcRow('3d1198b9a09fba7a', 'F64', 'fma',
           'elastic-linearck-o4-d gpu_localFluxAll',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.410 [0.412] (high)', lane_anchor=True),
    PvcRow('9baa3ef8e3ae242d', 'F64', 'fma',
           'elastic-linearck-o4-d gpu_projectToDR[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.799 [0.815] (high)', lane_anchor=True),
    PvcRow('82795905e420909d', 'F64', 'fma',
           'elastic-linearck-o4-d gpu_volume',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.839 [0.870] (high)', lane_anchor=True),
    PvcRow('936fcb7e5e5966f2', 'F32', 'dpas',
           'elastic-linearck-o4-s gpu_derivative',
           '569248 dp 0.90 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.948 [0.961] (medium)', lane_anchor=True),
    PvcRow('3d1198b9a09fba7a', 'F32', 'lanes',
           'elastic-linearck-o4-s gpu_localFluxAll',
           '569248 me 0.62, dp 0.73 (IGC 2.42.6)'),
    PvcRow('82795905e420909d', 'F32', 'lanes',
           'elastic-linearck-o4-s gpu_volume',
           '569248 me 0.77, dp 1.00 (IGC 2.42.6)'),
    PvcRow('e6fa4b45ea1b6f80', 'F64', 'fma',
           'elastic-linearck-o5-d gpu_volume',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.665 [0.685] (high)', lane_anchor=True),
    PvcRow('2ce1f0c1be3e354c', 'F32', 'fma',
           'elastic-linearck-o5-s gpu_derivative',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.321 [0.321] (high)', lane_anchor=True),
    PvcRow('8d6ec84c3e71293f', 'F32', 'lanes',
           'elastic-linearck-o5-s gpu_localFluxAll',
           '569248 me 0.70, dp 1.15 (IGC 2.42.6)'),
    PvcRow('7bc15f525b63bc82', 'F32', 'dpas',
           'elastic-linearck-o5-s gpu_projectToDR[0]',
           '569248 dp 0.47 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: 569362 du 0.775 (IGC 2.42.6, window loads unguarded)', window=True),
    PvcRow('e6fa4b45ea1b6f80', 'F32', 'lanes',
           'elastic-linearck-o5-s gpu_volume',
           '569248 me 0.58, dp 0.82 (IGC 2.42.6)'),
    PvcRow('432cbbf7e08f4c4b', 'F32', 'dpas',
           'elastic-linearck-o6-s gpu_derivative',
           '569248 dp 0.84 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('0423af4082c2573d', 'F32', 'dpas',
           'elastic-linearck-o6-s gpu_localFluxAll',
           '569248 dp 0.66, me 0.76 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.919 [0.920]; '
           'next ar0 x0.929 (medium)', lane_anchor=True),
    PvcRow('7729a5cc5531735c', 'F32', 'dpas',
           'elastic-linearck-o6-s gpu_projectToDR[0]',
           '569248 dp 0.71 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('3040eac539919871', 'F32', 'lanes',
           'elastic-linearck-o6-s gpu_volume',
           '569248 me 0.59, dp 0.93 (IGC 2.42.6)'),
    PvcRow('0513ed925bbd14eb', 'F64', 'fma',
           'elastic-linearck-o7-d gpu_projectToDR[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: r0 x0.812 [0.813]; '
           'next ar0 x0.838 (medium)', block_runs=False),
    PvcRow('2c6afb99e25b7684', 'F32', 'dpas',
           'elastic-linearck-o7-s gpu_localFluxAll',
           '569248 dp 0.88, me 1.46 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: 569362 du 0.919 (IGC 2.42.6, window loads unguarded)', window=True),
    PvcRow('05b0b467f73c1f5d', 'F32', 'dpas',
           'elastic-linearck-o7-s gpu_neighboringFlux[0]',
           '569248 dp 0.89 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('0513ed925bbd14eb', 'F32', 'fma',
           'elastic-linearck-o7-s gpu_projectToDR[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: r0 x0.503 [0.503]; '
           'next ar0 x0.543 (high)', block_runs=False),
    PvcRow('5e4c176501752869', 'F32', 'dpas',
           'elastic-linearck-o7-s gpu_volume',
           '569248 dp 0.88, me 1.61 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('e1749196f94c03bf', 'F64', 'fma',
           'elastic-linearck-o8-d gpu_localFluxAll',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.949 [0.951]; '
           'next ar0 x1.012 (medium)', lane_anchor=True),
    PvcRow('7c1e75eb5c1c73dc', 'F32', 'dpas',
           'elastic-linearck-o8-s gpu_derivative',
           '569248 dp 0.73 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'DPAS window 1: 569362 dpu 0.926 of dp (IGC 2.42.6; '
           'xlane2 0; '
           "devcheck is the guarded DPAS text's); "
           'FMA fallback: 569362 dS 0.712 (IGC 2.42.6, cut operator_rereads)', dpas_window=True, fission='operator_rereads'),
    PvcRow('e1749196f94c03bf', 'F32', 'dpas',
           'elastic-linearck-o8-s gpu_localFluxAll',
           '569248 dp 0.91 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('ba1544ea7978d0af', 'F32', 'dpas',
           'elastic-linearck-o8-s gpu_neighboringFlux[0]',
           '569248 dp 0.75 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: ar0 x0.895 [0.900]; '
           'next a x0.902 (medium)', lane_anchor=True, block_runs=False),
    PvcRow('0d62ec23ddcb2b9c', 'F32', 'fma',
           'elastic-linearck-o8-s gpu_projectToDR[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: r0 x0.953 [0.952]; '
           'next a x1.084 (medium)', block_runs=False),
    PvcRow('97ac61ea6456f7ee', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o4-d gpu_derivativeTaylorExpansionEla',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.952 [0.955] (medium)', lane_anchor=True),
    PvcRow('b8c1aec09881a3a2', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o4-d gpu_projectToDR[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.817 [0.860] (high)', lane_anchor=True),
    PvcRow('3cfce49c9fada700', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o4-d gpu_volumeExt',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.804 [0.833] (high)', lane_anchor=True),
    PvcRow('f0df39111c3177d7', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o4-s gpu_derivative',
           '569248 dp 0.36 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback, variant 1: 569362 dS 0.511 (IGC 2.42.6, cut window_rereads); '
           'FMA fallback otherwise: 569362 du 0.612 (IGC 2.42.6, window loads unguarded)', window=True, fission='window_rereads', fission_variant=True),
    PvcRow('716a420794989f7d', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o4-s gpu_fluxLocalAll',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.890 [0.886] (high)', lane_anchor=True),
    PvcRow('3cfce49c9fada700', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o4-s gpu_volumeExt',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.964 [0.962] (medium)', lane_anchor=True),
    PvcRow('2376a4d9b1e34d97', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o5-s gpu_derivative',
           '569248 dS 0.509 (IGC 2.42.6, cut window_rereads)', fission='window_rereads'),
    PvcRow('33634663646313f4', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o5-s gpu_projectToDR[0]',
           '569248 dp 0.53 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.906 [0.910] (high)', lane_anchor=True),
    PvcRow('7ec4ff8ed8a55e7b', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o5-s gpu_volumeExt',
           '569248 dp 0.81 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.817 [0.866] (high)', lane_anchor=True),
    PvcRow('374be57a90da2308', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o6-d gpu_derivative',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 131072: a x0.877 [0.876]; '
           'next ar0 x0.904 (medium)', lane_anchor=True),
    PvcRow('8a8129ca2abda603', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o6-d gpu_neighbor',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.970 [0.963] (medium)', lane_anchor=True),
    PvcRow('04c4b2eb7f8623ce', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o6-d gpu_volumeExt',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: ar0 x0.855 [0.855]; '
           'next r0 x0.929 (high)', lane_anchor=True, block_runs=False),
    PvcRow('374be57a90da2308', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o6-s gpu_derivative',
           '569248 dS 0.412 (IGC 2.42.6, cut window_rereads)', fission='window_rereads'),
    PvcRow('ce254907492eee45', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o6-s gpu_fluxLocalAll',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), unguard_window_loads=1, batch 262144: a x0.930 [0.892]; '
           'next ar0 x1.172 (high)', lane_anchor=True, window=True),
    PvcRow('009cfaa26c2e5687', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o6-s gpu_projectToDR[0]',
           '569248 dp 0.44 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: 569362 du 0.908 (IGC 2.42.6, window loads unguarded)', window=True),
    PvcRow('04c4b2eb7f8623ce', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o6-s gpu_volumeExt',
           '569248 dp 0.72 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('95326ba4a80c9165', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o7-d gpu_derivative',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 65536: r0 x0.893 [0.895]; '
           'next ar0 x0.901 (medium)', block_runs=False),
    PvcRow('28d7b045037fe8ae', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o7-d gpu_fluxLocalAll',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: ar0 x0.897 [0.894]; '
           'next r0 x0.968 (high)', lane_anchor=True, block_runs=False),
    PvcRow('e9aaaa38a39a3460', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o7-d gpu_neighborFluxExt[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: r0 x0.926 [0.929]; '
           'next ar0 x1.049 (high)', block_runs=False),
    PvcRow('65bc8a0b08b86a63', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o7-d gpu_volumeExt',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: r0 x0.551 [0.555]; '
           'next ar0 x0.723 (high)', block_runs=False),
    PvcRow('95326ba4a80c9165', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o7-s gpu_derivative',
           '569248 dS 0.419 (IGC 2.42.6, cut window_rereads)', fission='window_rereads'),
    PvcRow('28d7b045037fe8ae', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o7-s gpu_fluxLocalAll',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), unguard_window_loads=1, batch 262144: ar0 x0.610 [0.617]; '
           'next a x0.808 (high)', lane_anchor=True, block_runs=False, window=True),
    PvcRow('e9aaaa38a39a3460', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o7-s gpu_neighborFluxExt[0]',
           '569248 dp 0.83 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: ar0 x0.941 [0.905]; '
           'next a x0.941 (medium)', lane_anchor=True, block_runs=False),
    PvcRow('65bc8a0b08b86a63', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o7-s gpu_volumeExt',
           '569248 dp 0.19 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'DPAS window 1: 569362 dpu 0.909 of dp (IGC 2.42.6; '
           'xlane2 0; '
           "devcheck is the guarded DPAS text's); "
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: a x0.608 [0.599]; '
           'next ar0 x1.042 (high)', lane_anchor=True, dpas_window=True),
    PvcRow('90605168708a5649', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o8-d gpu_neighborFluxExt[0]',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: a x0.803 [0.803]; '
           'next r0 x0.862 (high)', lane_anchor=True),
    PvcRow('e0c0321fd3461bcb', 'F64', 'fma',
           'viscoelastic-linearckanelastic-o8-d gpu_volumeExt',
           'SNG2 569417, IGC 2.42.6 (NEO 40196.8), F64, no window option, batch 262144: r0 x0.845 [0.846]; '
           'next ar0 x0.916 (high)', block_runs=False),
    PvcRow('6401efbf23d5a552', 'F32', 'fma',
           'viscoelastic-linearckanelastic-o8-s gpu_derivative',
           '569248 dS 0.679 (IGC 2.42.6, cut window_rereads)', fission='window_rereads'),
    PvcRow('a640327f84ab7706', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o8-s gpu_fluxLocalAll',
           '569248 dp 0.25 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), unguard_window_loads=1, batch 262144: r0 x0.855 [0.872]; '
           'next ar0 x0.864 (medium)', block_runs=False, window=True),
    PvcRow('90605168708a5649', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o8-s gpu_neighborFluxExt[0]',
           '569248 dp 0.93 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0)'),
    PvcRow('e0c0321fd3461bcb', 'F32', 'dpas',
           'viscoelastic-linearckanelastic-o8-s gpu_volumeExt',
           '569248 dp 0.65 (IGC 2.42.6; '
           'devcheck 0 of 16 and 1024 off; '
           'xlane 0); '
           'FMA fallback: SNG2 569417, IGC 2.42.6 (NEO 40196.8), window loads guarded (auto), batch 262144: ar0 x0.882 [0.883]; '
           'next r0 x0.936 (high)', lane_anchor=True, block_runs=False),
    # ROWS-END
)

check(ROWS)
_INDEX: Dict[Tuple[str, str], PvcRow] = {(r.key, r.dtype): r for r in ROWS}

__all__ = ['DEVICE_CHECK', 'FMA_COLUMNS', 'FORMS', 'PvcRow', 'ROWS', 'TABLE_OPTIONS', 'apply',
           'canonical', 'check', 'kernel_key', 'key_for', 'lookup', 'resolve',
           'serves']

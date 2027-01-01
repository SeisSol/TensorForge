# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What was measured: the form a section takes on NVIDIA by default
(`FORM_CHOICES`), the kernels that mix no intermediate
(`LANES_ONLY_CHOICES`), and how many rounds of the per-element kernel a
launch leaves behind before the other form takes it (`DISPATCH_CHOICES`).

A row names the kernels it holds for by their signature, the architectures
and precisions it was measured on, and says in `why` what the choices took
there and in which job.  `planning` looks them up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Dict, Optional, Tuple

from tensorforge.common.basic_types import Datatype


#: Where `Options.multi_element` `auto` takes the layout, by vendor: the
#: element types of the sections it takes, in the lanes form, where its plan
#: holds the output in one row range (`auto_takes`).  Measured on PVC (Max
#: 1550, SNG2 563442 and 563448; the lanes form against the per-element
#: kernel, the time an element): at F32 the volume -41 % at o4 and o6 (-46
#: and -35 % with the stars stored sparse, as SeisSol's GPU builds store
#: them), localFlux[0] -4 and -21 %, neighboringFlux[0] -1 and -16 %,
#: localFluxAll -45 % at o4 -- and +281 % at o6, where it spilled before
#: each walk took an anchor of its own; at F64 the o6 volume +44 % and the
#: fluxes +12 to +20 % under the plans before the ranges were cut for the
#: least work.  Elsewhere nothing, until the measurements say otherwise.
AUTO_LANES: Dict[str, Tuple[Datatype, ...]] = {'intel': (Datatype.F32,)}

#: Where `Options.multi_element` `auto` takes the slot form (`slots_plan`),
#: by vendor: the element types of the sections it takes, but where a
#: measurement declines one (`FORM_CHOICES`).  Measured against the
#: per-element kernel (d), the time an element, SeisSol's elastic kernels at
#: o4 and o6 with the stars dense and as SeisSol's GPU builds store them,
#: the best placement and grid: on GH200 (Vista 1161223) the volume
#: 0.43-0.58 of d's, the volume with sparse stars 0.39-0.62, the derivative
#: 0.63-0.89, localFlux 0.72-0.78 at o4, localFluxAll 0.34-0.62; on GB200
#: (Horizon 102368) 0.35-0.54, 0.29-0.51, 0.41-0.78, 0.53-0.67 and
#: 0.39-0.62 -- and slower where `FORM_CHOICES` says.
AUTO_SLOTS: Dict[str, Tuple[Datatype, ...]] = {
    'nvidia': (Datatype.F32, Datatype.F64)}

#: The targets `Options.multi_element` `auto` takes the slot form on, by its
#: measured table (`AUTO_SLOTS`, `FORM_CHOICES`): CUDA on NVIDIA.  The form
#: is written for HIP on AMD as well (`SLOT_TARGETS`), where `auto` keeps the
#: vendor's own rule (`AUTO_LANES`) until it is measured there.
AUTO_SLOT_TARGETS = (('cuda', 'nvidia'),)

#: The architectures the tables of `auto` were measured on, kernel by kernel
#: (`FORM_CHOICES`, `LANES_ONLY_CHOICES`, `DISPATCH_CHOICES`), as prefixes of
#: a target's, and the one whose rows hold on every other target behind the
#: rows that name it (`table_rows`).  An RTX 3080 (sm_86) ran the corrector
#: and the predictor of SeisSol's nodal branch at o4 and o6 in F32 as GH200's
#: rows say, over 1024 to 65536 elements: the corrector in the slot form 1.09
#: to 1.48 times as fast as per element, the predictor so at o4 (0.99 to 1.50
#: times), and at o6 per element 1.05 to 1.9 times as fast.  On an RTX A5000
#: (sm_86) they came within 5 % of the faster form for 173 of 194 kernels in
#: F32, and rows of its own (`FORM_CHOICES`) hold for most of the others.
MEASURED = ('sm_90', 'sm_100')
STAND_IN = 'sm_90'

#: Whether `Options.multi_element` `auto` takes a section that reads an
#: element's tensor and then adds into it (`read_then_added`) as it takes
#: the section of its signature (`slot_signature`).  The nodal branch's
#: fused predictor reads `Q` as the derivative's order 0 and adds the
#: volume's sum of the orders into it at the end: to `FORM_CHOICES` it is
#: the derivative -- its adds are scaled copies, which the signature does
#: not count, 1-3 % of its work at o4 to o8 -- and it takes the derivative's
#: rows, else `auto`'s rule.  With its stars sparse, as SeisSol's GPU
#: builds store them, that is the slot form but at o8 in F32 on GH200 and
#: at o4 in F32 on sm_120, where the derivative ran slower in it.  Measured
#: is the derivative alone; per element the predictor took 22-25 % of the
#: kernel time of SeisSol's runs on the nodal branch.  A job that measures
#: it has to keep `Q`, which every launch adds into, from growing over the
#: launches it times.  Off, `auto` declines such a section: the per-element
#: kernel, and the lanes forms where they are asked for.
AUTO_READ_THEN_ADDED = True

#: The columns of an output a row of `FORM_CHOICES`, `DISPATCH_CHOICES` or
#: `LANES_ONLY_CHOICES` may hold for alone (`output_columns`), the least and
#: the most: an acoustic element's four quantities; an elastic one's nine
#: and more, up to the lanes of a warp; of those a viscoelastic one's 15 and
#: 27 alone, and an elastic one's nine alone.
FEW, MANY, MORE, NINE = (1, 4), (5, 32), (10, 32), (5, 9)

#: The kinds of section only the lanes forms take (`lanes_only`) that
#: `LANES_ONLY_CHOICES` tells apart (`lanes_only_kind`), as SeisSol's nodal
#: branch has them: `mixed`, one that mixes an intermediate a scaled copy
#: computes (`mixes_intermediate`), the corrector; `projected`, one that
#: mixes what an operator step computes, the traces of a coupled face
#: brought to the cell's basis -- no row: in the slot form they took 0.68 to
#: 2.3 times the per-element kernel's time, 1.25 in the mean (Horizon
#: 157595); `joined`, one of those that raises what it sums in a chain
#: behind, the corrector and the next predictor in one kernel; `added`, one
#: that mixes none and reads an element's tensor and then adds into it
#: (`read_then_added`), the Bernstein basis' predictor, gpu_derivative;
#: `summed`, one of those that stores no order of the chain (`unstored`),
#: the predictor of a cell whose neighbors ask for its time integral alone;
#: `copied`, any other one, that basis' Taylor expansion, its Horner sums
#: copied into intermediates and raised in degree; `rows`, one of which the
#: lanes take a part by rows ahead of their columns (`Options.row_lanes`), a
#: corrector whose flux is written with the normal and the impedances of a
#: face, alone or with the next predictor; `results`, one of which they take
#: a part by rows behind them, the waves that go out through a face;
#: `evaluated`, one of `rows` with several results that do not hang together
#: (`separate_results`), the loads of a fault at the points in time -- no
#: row at o6 and beyond: the results do not fit the shared memory, and sums
#: that go to the element's memory in parts took 2.3 to 7.0 times the
#: per-element kernel's time on GH200 (Vista 1291699), and with room for
#: them 0.94 to 5.6 times (Vista 1291952), on GB200 1.9 to 5.5 times in the
#: mean of the batches (Vista 1291613);
#: `guarded`, one that runs steps for the elements alone that a condition
#: holds for, all that a cell hands over its faces in one kernel; `foreseen`,
#: one of those that raises the orders it reads, that kernel and the
#: predictor in one (`raises_orders`); `moved`,
#: one that writes its results at other columns than the lanes hold; `turned`,
#: one that stores a result a row behind the other.
LANES_ONLY_KINDS = {
    'mixed': 'mixes an intermediate',
    'projected': 'mixes what an operator step computes',
    'joined': 'mixes what an operator step computes, ahead of a chain',
    'added': 'mixes none and adds into a tensor it has read',
    'summed': 'mixes none, adds into a tensor it has read and stores no order '
              'of the chain',
    'copied': 'mixes no intermediate',
    'applied': 'applies operators alone',
    'rows': 'takes a part by rows',
    'results': 'makes a result by rows',
    'evaluated': 'takes a part by rows and several results from it',
    'guarded': 'runs steps for some of the elements alone',
    'foreseen': 'raises orders and runs steps for some of the elements alone',
    'moved': 'writes other columns than the lanes hold',
    'turned': 'stores a result by rows'}


#: How many rows the output has at most where the slot form reads the small
#: operands of all faces at the head of a trip (`slot_ahead`), by
#: architecture as a prefix of the target's and by the bytes of an element.
SLOT_AHEAD = {'sm_100': {4: 112, 8: 56}, 'sm_90': {4: 56, 8: 56}}


@dataclass(frozen=True)
class LanesOnlyChoice:
    """A kind of section only the lanes forms take (`lanes_only`: a scaled
    copy into an intermediate, an operator stored sparse) that
    `Options.multi_element` `auto` builds in the slot form
    (`lanes_only_choice`): its kind (`LANES_ONLY_KINDS`), the architecture as
    a prefix of the target's (`sm_100` takes `sm_100a`),
    the element types, the least and the most rows of its output, and where
    the row states them the columns (`columns`, `FEW` or `MANY` of
    `output_columns`) and the most nonzeros its operators hold together
    (`numbers`, as `FormChoice` has them).  `rounds` and `why`: up to which
    batch the launcher runs the per-element kernel instead, and what that
    leaves (`DispatchChoice`).  `lines`: `FormChoice`."""
    kind: str
    arch: str
    dtypes: Tuple[Datatype, ...]
    rows: Tuple[int, int]
    rounds: int
    why: str
    columns: Optional[Tuple[int, int]] = None
    lines: bool = False
    numbers: Optional[int] = None

    #: The form, and the table's name in the kernel's comment.
    form: ClassVar[str] = 'slots'
    table: ClassVar[str] = 'LANES_ONLY_CHOICES'


#: Both element types, of a row of a table.
_F32_F64 = (Datatype.F32, Datatype.F64)

#: Where `auto` takes the slot form of a section only the lanes forms take on
#: NVIDIA (`lanes_only_nvidia`): the first row that holds.  Where none does,
#: the per-element kernel (`lanes_only_decline`).  `FORM_CHOICES` names no such
#: section (`form_choice`): its rows measured others, and localFluxAll's at o6
#: in F64 has the corrector's signature.
#:
#: The rows of GB200 (Horizon 157743 to 157745 and 157788): the kernels of a
#: run of the nodal branch in the Bernstein basis, elastic and acoustic, o2 to
#: o8, F32 and F64, and the viscoelastic correctors, the elastic ones made as
#: wide -- they mix nine columns for an output of 15 or, where the memory
#: variables are solved for in one, of 27.  Their tensors stored as
#: TensorForge asks for it, without padding between the columns, and bound as
#: SeisSol binds them: the predictor's elements by an index, the others' by
#: tables of pointers.  Launched one after another by the wall clock, 512 to
#: 262144 elements, each launch on elements no cache holds, each form with the
#: second function it gets (`generators.ceiling`), the slot form in blocks of
#: one warp (`SLOT_WARPS_ARCH`) and with 32 bytes an access where its columns
#: have them (`slot_widths`).  A row's `why` states the time over the faster
#: form's at each batch, the geometric mean over the batches, from the least
#: to the most of the kernels: what the launcher takes with the row, what it
#: would take with other rounds, and the per-element kernel.
#: Per element stay in F64 at o8 the elastic corrector and the viscoelastic one
#: of 15 columns (1.00, the form behind any rounds 1.09 and more), the
#: predictor (1.00-1.01, 1.02 and more) and, from o7 on, the Taylor expansion
#: (1.00, 1.01 and more).  So does what is no chain and applies operators to
#: columns it does not mix, on every target: SeisSol's toCanonical over 21 rows
#: took 1.2 to 1.9 times the per-element kernel's time at 4096 elements and 3.2
#: to 4.3 times at 262144 (157846).
#:
#: The columns' distance decides here.  Padded to 64 bytes the columns of o4
#: and o6 in F32 lie 128 and 256 bytes apart: the lanes of a warp, each at a
#: column of its own, then read the same banks of the L1 cache in turn, and
#: the elastic predictor at o6 took 1.13 times the per-element kernel's time
#: past 65536 elements in the slot form (Horizon 151954).  Without the
#: padding, and so with 32 bytes an access, it took 0.52, and with its
#: columns held in registers 0.34 at 262144 elements.
#:
#: The rows of GH200 are of the same kernels, stored and bound as GB200's,
#: with 16 bytes an access, 256 to 131072 elements (Vista 1273231, 1273343).
#: Per element stay there the elastic corrector and the viscoelastic one of 15
#: columns at o8 (1.00, the form behind a round of that kernel 1.12-1.43).
#: The predictor and the Taylor expansion were measured again once the form
#: wrote whole lines (`slot_lines`), with one launch at a time, two and three
#: at once, weighed .5, .3 and .2: SeisSol hands over the kernels of a step
#: that do not wait for one another at the same time (Vista 1274544).  Those
#: rows say `lines`.  Per element stay the predictor at o8 in F64, the
#: acoustic one at o7 in F64 and at o8 (1.00-1.01, the form behind a round of
#: that kernel 1.02-1.48), the Taylor expansion at o7 in F64 and at o8
#: (1.00-1.04, 1.01-2.07) and, at o8, the predictor that stores none of its
#: orders (1.00-1.07, 1.01-1.46).
#:
#: Any other target takes GH200's rows (`MEASURED`), and as the form writes no
#: whole lines there, none of those: the predictor from o5 on and in F64 from
#: o4 on stays per element (1.00-1.15 on GH200, the lanes storing for
#: themselves, 1.03 on the mean, and 1.00-1.56, 1.23 on the mean), and so does
#: the Taylor expansion (1.00-1.10, 1.02 on the mean, and 1.07-2.21).  The
#: A5000 (sm_86), too, ran the elastic Taylor expansion at o6 slower in the
#: slot form, 1.59 times as long.
#:
#: GB200's rows of the predictor that stores none of its orders are of Vista's
#: nodes of that GPU (1272142, 1290935), 512 to 262144 elements, and those of
#: the Taylor expansion at o7 in F64 were measured again there once the form
#: wrote whole lines on GB200 too (`SLOT_LINES`; 1290835).  The rows that hold
#: up to so many `numbers` are of correctors that no run uses yet, whose flux
#: is lifted degree by degree (1289395, 1290835).  Those of the correctors that
#: read what their neighbors hold themselves, acoustic and viscoelastic, and of
#: the loads of a fault are of the same nodes and batches (1291613), those of
#: GH200 of Vista 1291649, 1291699 and 1291952.
#:
#: The corrector whose fluxes are made of a face's normal and impedances
#: (`rows`), alone and with the next predictor in one kernel, that kernel with
#: matrices for them (`joined`) and with the waves that go out through the
#: faces (`results`) are no kernels of a run yet: elastic, in the Bernstein
#: basis, each tensor bound as in the kernels they stand for, on GH200 from 256
#: to 131072 elements (Vista 1289941, 1290188, 1290559) and on GB200 from 512
#: to 262144 (Vista 1289610).  On GH200 the one with the waves stays per
#: element at o3 in F32, as two of the three measured ran fastest so (1.00,
#: the form 1.06 and 1.43); on both, the kinds with rows do in F64 where the
#: shared memory has no room for what the rows leave there (`slot_handed`): at
#: o8 the joined kernel, from o7 on the one with the waves.
#:
#: What a cell hands over its faces (`guarded`) was measured with what they
#: ask for besides its traces in four ways -- nothing, one output a cell, a
#: copy on one face of each cell, two outputs on every face --, elastic at o3
#: to o7 and acoustic at o3, o4 and o6, from 256 to 131072 elements on GH200
#: (Vista 1294974).  A kernel's times are the means over the four, and a row
#: states the rows of a face.  That kernel and the predictor in one
#: (`foreseen`), elastic at o3 to o7, acoustic at o3 and o4 and anisotropic at
#: o4, was with the first, the second and the last of them (Vista 1295972):
#: 0.58 to 0.87 of the per-element kernel's time at 256 elements and 0.19 to
#: 0.51 at 131072.  Its rows state those of a cell.
LANES_ONLY_CHOICES: Tuple[LanesOnlyChoice, ...] = (
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (1, 35), 0,
                    'the corrector at o2 to o5 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.04-1.79, that kernel alone 1.39-2.26'),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F64,), (1, 20), 0,
                    'the corrector at o2 to o4 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03-1.83, that kernel alone 1.24-2.13'),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (56, 84), 0,
                    'the elastic and the viscoelastic corrector at o6 and o7 '
                    'in F32: the form at every batch leaves 1.00, a round of '
                    'the per-element kernel 1.01-1.16, that kernel alone '
                    '1.55-2.83', MANY),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F64,), (35, 84), 0,
                    'the viscoelastic corrector at o5 to o7 in F64: the form '
                    'at every batch leaves 1.00, a round of the per-element '
                    'kernel 1.00-1.21, that kernel alone 1.33-2.69', MORE),
    LanesOnlyChoice('mixed', 'sm_100', _F32_F64, (35, 84), 1,
                    'the corrector at o5 to o7 in F64, and the acoustic one '
                    'at o6 and o7: leaves 1.00-1.04, the form alone '
                    '1.00-1.20, the per-element kernel alone 1.24-1.81'),
    LanesOnlyChoice('mixed', 'sm_100', _F32_F64, (120, 120), 1,
                    'the acoustic corrector at o8: leaves 1.00, the form '
                    'alone 1.09-1.17, the per-element kernel alone '
                    '1.42-1.63', FEW),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (120, 120), 0,
                    'the elastic corrector at o8 in F32 that lifts a flux '
                    'degree by degree, alone or with the next predictor, and '
                    'the predictor that mixes its gradient: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03-1.37, that kernel alone 1.57-2.85', (5, 15),
                    numbers=5400),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F64,), (120, 120), 1,
                    'that corrector alone in F64: leaves 1.01, the form alone '
                    '1.00-1.12, the per-element kernel alone 1.06-1.10',
                    (5, 15), numbers=2500),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (120, 120), 1,
                    'the elastic corrector and the viscoelastic one of 15 '
                    'columns at o8 in F32: leaves 1.00, the form alone '
                    '1.02-1.09, the per-element kernel alone 1.10-1.19',
                    (5, 15)),
    LanesOnlyChoice('mixed', 'sm_100', _F32_F64, (120, 120), 0,
                    'the viscoelastic corrector of 27 columns at o8: the '
                    'form at every batch leaves 1.00, a round of the '
                    'per-element kernel 1.15-1.53, that kernel alone '
                    '1.55-4.75', (27, 27)),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F32,), (1, 35), 0,
                    'the corrector at o2 to o5 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.04-1.90, that kernel alone 1.17-2.20'),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F64,), (1, 20), 0,
                    'the corrector at o2 to o4 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.06-1.83, that kernel alone 1.25-2.05'),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F32,), (56, 84), 0,
                    'the elastic and the viscoelastic corrector at o6 and o7 '
                    'in F32: the form at every batch leaves 1.00-1.02, a '
                    'round of the per-element kernel 1.00-1.18, that kernel '
                    'alone 1.31-1.95', MANY),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F64,), (35, 84), 0,
                    'the viscoelastic corrector at o5 to o7 in F64: the form '
                    'at every batch leaves 1.00, a round of the per-element '
                    'kernel 1.04-1.33, that kernel alone 1.28-2.55',
                    MORE),
    LanesOnlyChoice('mixed', 'sm_90', _F32_F64, (35, 84), 1,
                    'the corrector at o5 to o7 in F64, and the acoustic one '
                    'at o6 and o7: leaves 1.00-1.03, the form alone '
                    '1.00-1.19, the per-element kernel alone 1.09-1.41'),
    LanesOnlyChoice('mixed', 'sm_90', _F32_F64, (120, 120), 1,
                    'the acoustic corrector at o8: leaves 1.00, the form '
                    'alone 1.11-1.21, the per-element kernel alone '
                    '1.25-1.40', FEW),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F32,), (120, 120), 0,
                    'the elastic corrector at o8 in F32 that lifts a flux '
                    'degree by degree: the form at every batch leaves 1.00, '
                    'a round of the per-element kernel 1.19-1.27, that '
                    'kernel alone 1.91-2.30', (5, 15), numbers=2500),
    LanesOnlyChoice('mixed', 'sm_90', _F32_F64, (120, 120), 0,
                    'the viscoelastic corrector of 27 columns at o8: the form '
                    'at every batch leaves 1.00, a round of the per-element '
                    'kernel 1.15-1.68, that kernel alone 1.35-4.54',
                    (27, 27)),
    LanesOnlyChoice('added', 'sm_100', _F32_F64, (1, 35), 0,
                    'the predictor at o2 to o5: the form at every batch '
                    'leaves 1.00-1.02, a round of the per-element kernel '
                    '1.03-1.29, that kernel alone 1.05-2.40'),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 0,
                    'the elastic predictor at o6 to o8 in F32: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.06-1.12, that kernel alone 1.64-2.57', MANY),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 1,
                    'the acoustic predictor at o6 to o8 in F32: leaves '
                    '1.00, the form alone 1.01-1.07, the per-element kernel '
                    'alone 1.42-1.61'),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F64,), (56, 84), 0,
                    'the elastic predictor at o6 and o7 in F64: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.10-1.11, that kernel alone 1.76-1.85', MANY),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F64,), (56, 84), 1,
                    'the acoustic predictor at o6 and o7 in F64: leaves '
                    '1.00, the form alone 1.04, the per-element kernel alone '
                    '1.42-1.69'),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 120), 0,
                    'the elastic predictor at o2 to o8 in F32: the form at '
                    'every batch leaves 1.00-1.02, a round of the '
                    'per-element kernel 1.02-1.19, that kernel alone '
                    '1.12-1.69', MANY, lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F64,), (1, 84), 0,
                    'the elastic predictor at o2 to o7 in F64: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.05-1.21, that kernel alone 1.13-1.56', MANY,
                    lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 84), 1,
                    'the acoustic predictor at o2 to o7 in F32: leaves '
                    '1.00-1.08, 1.04 on the mean, the form alone 1.00-1.20, '
                    'the per-element kernel alone 1.09-1.32', FEW,
                    lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F64,), (1, 56), 1,
                    'the acoustic predictor at o2 to o6 in F64: leaves '
                    '1.00-1.07, 1.02 on the mean, the form alone 1.09-1.20, '
                    'the per-element kernel alone 1.00-1.24', FEW,
                    lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 20), 0,
                    'the predictor at o2 to o4 in F32: the form at every '
                    'batch leaves 1.00-1.11, 1.01 on the mean, a round of '
                    'the per-element kernel 1.04-1.62, that kernel alone '
                    '1.12-1.79'),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F64,), (1, 10), 0,
                    'the predictor at o2 and o3 in F64: the form at every '
                    'batch leaves 1.00-1.08, a round of the per-element '
                    'kernel 1.08-1.28, that kernel alone 1.14-1.32'),
    LanesOnlyChoice('summed', 'sm_100', _F32_F64, (1, 35), 0,
                    'the predictor that stores none of its orders, at o3 to '
                    'o5 in F32 and at o4 in F64: the form at every batch '
                    'leaves 1.00, a round of the per-element kernel '
                    '1.04-1.22, that kernel alone 1.43-2.71'),
    LanesOnlyChoice('summed', 'sm_100', (Datatype.F32,), (56, 120), 0,
                    'the elastic one at o6 to o8 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03-1.06, that kernel alone 1.59-1.96', MANY),
    LanesOnlyChoice('summed', 'sm_100', (Datatype.F32,), (56, 120), 1,
                    'the acoustic one at o6 to o8 in F32: leaves 1.00, the '
                    'form alone 1.05-1.17, the per-element kernel alone '
                    '1.38-1.83'),
    LanesOnlyChoice('summed', 'sm_100', (Datatype.F64,), (56, 84), 0,
                    'the elastic one at o6 and o7 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.09, that kernel alone 1.61-1.73', MANY),
    LanesOnlyChoice('summed', 'sm_100', (Datatype.F64,), (56, 84), 1,
                    'the acoustic one at o6 and o7 in F64: leaves 1.00, the '
                    'form alone 1.11-1.18, the per-element kernel alone '
                    '1.15-1.25'),
    LanesOnlyChoice('summed', 'sm_90', _F32_F64, (1, 35), 0,
                    'the predictor that stores none of its orders, at o2 to '
                    'o5: the form at every batch leaves 1.00-1.02, a round '
                    'of the per-element kernel 1.03-1.23, that kernel alone '
                    '1.06-1.99', lines=True),
    LanesOnlyChoice('summed', 'sm_90', _F32_F64, (56, 84), 0,
                    'the elastic one at o6 and o7: the form at every batch '
                    'leaves 1.00-1.02, a round of the per-element kernel '
                    '1.04-1.15, that kernel alone 1.08-1.67', MANY,
                    lines=True),
    LanesOnlyChoice('summed', 'sm_90', _F32_F64, (56, 84), 1,
                    'the acoustic one at o6 and o7: leaves 1.00-1.03, the '
                    'form alone 1.11-1.19, the per-element kernel alone '
                    '1.01-1.37', FEW, lines=True),
    LanesOnlyChoice('copied', 'sm_100', _F32_F64, (1, 56), 0,
                    'the Taylor expansion at o2 to o6: the form at every '
                    'batch leaves 1.00-1.04, a round of the per-element '
                    'kernel 1.05-1.28, that kernel alone 1.08-1.90'),
    LanesOnlyChoice('copied', 'sm_100', (Datatype.F32,), (84, 120), 0,
                    'the elastic Taylor expansion at o7 and o8 in F32: the '
                    'form at every batch leaves 1.00, a round of the '
                    'per-element kernel 1.01-1.05, that kernel alone '
                    '1.18-1.56', MANY),
    LanesOnlyChoice('copied', 'sm_100', (Datatype.F32,), (84, 120), 1,
                    'the acoustic Taylor expansion at o7 and o8 in F32: '
                    'leaves 1.00-1.01, the form alone 1.02-1.06, the '
                    'per-element kernel alone 1.08-1.28'),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F32,), (1, 84), 0,
                    'the Taylor expansion at o2 to o7 in F32: the form at '
                    'every batch leaves 1.00-1.03, a round of the '
                    'per-element kernel 1.00-1.23, that kernel alone '
                    '1.12-1.44', lines=True),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F64,), (1, 56), 0,
                    'the Taylor expansion at o2 to o6 in F64: the form at '
                    'every batch leaves 1.00-1.06, 1.02 on the mean, a round '
                    'of the per-element kernel 1.00-1.19, that kernel alone '
                    '1.05-1.29', lines=True),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F32,), (1, 20), 0,
                    'the Taylor expansion at o2 to o4 in F32: the form at '
                    'every batch leaves 1.00-1.04, a round of the per-element '
                    'kernel 1.13-1.35, that kernel alone 1.21-1.67'),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F64,), (1, 10), 0,
                    'the Taylor expansion at o2 and o3 in F64: the form at '
                    'every batch leaves 1.00-1.13, a round of the per-element '
                    'kernel 1.22-1.32, that kernel alone 1.15-1.26'),
    LanesOnlyChoice('joined', 'sm_100', _F32_F64, (10, 84), 0,
                    'the elastic corrector and the next predictor in one '
                    'kernel at o3 to o7, storing its orders or none: the '
                    'form at every batch leaves 1.00, a round of the '
                    'per-element kernel 1.04-1.52, that kernel alone '
                    '1.32-4.87', NINE),
    LanesOnlyChoice('rows', 'sm_100', _F32_F64, (10, 120), 0,
                    'the elastic corrector with its fluxes by rows at o3 to '
                    'o8, alone or with the next predictor: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03-1.58, that kernel alone 1.28-5.80', NINE),
    LanesOnlyChoice('rows', 'sm_100', _F32_F64, (10, 84), 0,
                    'the viscoelastic corrector that reads what its neighbors '
                    'hold itself, at o3 to o7: the form at every batch leaves '
                    '1.00, a round of the per-element kernel 1.41-1.55, that '
                    'kernel alone 2.98-6.14', MORE, lines=True),
    LanesOnlyChoice('rows', 'sm_100', (Datatype.F32,), (10, 56), 0,
                    'the acoustic one at o3 to o6 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03-1.27, that kernel alone 1.91-3.46', FEW,
                    lines=True),
    LanesOnlyChoice('rows', 'sm_100', (Datatype.F64,), (10, 20), 0,
                    'the acoustic one at o3 and o4 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.07-1.15, that kernel alone 1.90-1.97', FEW,
                    lines=True),
    LanesOnlyChoice('rows', 'sm_100', _F32_F64, (35, 84), 1,
                    'the acoustic one at o5 to o7 in F64 and at o7 in F32: '
                    'leaves 1.00, the form alone 1.04-1.13, the per-element '
                    'kernel alone 1.59-1.92', FEW, lines=True),
    LanesOnlyChoice('results', 'sm_100', (Datatype.F32,), (10, 120), 0,
                    'that joined kernel with the waves that go out, at o3 to '
                    'o8 in F32: the form at every batch leaves 1.00, a round '
                    'of the per-element kernel 1.03-1.41, that kernel alone '
                    '1.35-4.78', NINE),
    LanesOnlyChoice('results', 'sm_100', (Datatype.F64,), (10, 56), 0,
                    'that joined kernel with the waves that go out, at o3 to '
                    'o6 in F64: the form at every batch leaves 1.00, a round '
                    'of the per-element kernel 1.09-1.48, that kernel alone '
                    '1.52-4.30', NINE),
    LanesOnlyChoice('evaluated', 'sm_100', (Datatype.F32,), (10, 20), 0,
                    'the loads of a fault at o3 and o4 in F32: the form at '
                    'every batch leaves 1.00-1.01, a round of the '
                    'per-element kernel 1.00-1.24, that kernel alone '
                    '1.23-2.02', NINE, lines=True),
    LanesOnlyChoice('evaluated', 'sm_100', (Datatype.F64,), (10, 15), 0,
                    'the loads of a fault at o3 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.11, that kernel alone 1.44', NINE, lines=True),
    LanesOnlyChoice('joined', 'sm_90', _F32_F64, (10, 84), 0,
                    'the elastic corrector and the next predictor in one '
                    'kernel at o3 to o7, storing its orders or none: the '
                    'form at every batch leaves 1.00, a round of the '
                    'per-element kernel 1.01-1.35, that kernel alone '
                    '1.38-2.95', NINE, lines=True),
    LanesOnlyChoice('rows', 'sm_90', _F32_F64, (10, 120), 0,
                    'the elastic corrector with its fluxes by rows at o3 to '
                    'o8, alone or with the next predictor: the form at every '
                    'batch leaves 1.00-1.01, a round of the per-element '
                    'kernel 1.02-1.47, that kernel alone 1.11-4.05', NINE,
                    lines=True),
    LanesOnlyChoice('rows', 'sm_90', _F32_F64, (10, 84), 0,
                    'the viscoelastic corrector that reads what its neighbors '
                    'hold itself, at o3 to o7: the form at every batch leaves '
                    '1.00, a round of the per-element kernel 1.45-1.56, that '
                    'kernel alone 3.05-5.19', MORE, lines=True),
    LanesOnlyChoice('rows', 'sm_90', (Datatype.F32,), (10, 56), 0,
                    'the acoustic one at o3 to o6 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.07-1.32, that kernel alone 1.76-2.42', FEW,
                    lines=True),
    LanesOnlyChoice('rows', 'sm_90', (Datatype.F64,), (10, 20), 0,
                    'the acoustic one at o3 and o4 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.09-1.17, that kernel alone 1.81-2.62', FEW,
                    lines=True),
    LanesOnlyChoice('rows', 'sm_90', _F32_F64, (35, 84), 1,
                    'the acoustic one at o5 to o7 in F64 and at o7 in F32: '
                    'leaves 1.00, the form alone 1.04-1.10, the per-element '
                    'kernel alone 1.40-1.84', FEW, lines=True),
    LanesOnlyChoice('results', 'sm_90', (Datatype.F32,), (20, 120), 0,
                    'that joined kernel with the waves that go out, at o4 to '
                    'o8 in F32: the form at every batch leaves 1.00-1.02, a '
                    'round of the per-element kernel 1.00-1.29, that kernel '
                    'alone 1.10-3.32', NINE, lines=True),
    LanesOnlyChoice('results', 'sm_90', (Datatype.F64,), (10, 56), 0,
                    'that joined kernel with the waves that go out, at o3 to '
                    'o6 in F64: the form at every batch leaves 1.00, a round '
                    'of the per-element kernel 1.04-1.34, that kernel alone '
                    '1.23-3.22', NINE, lines=True),
    LanesOnlyChoice('evaluated', 'sm_90', (Datatype.F32,), (10, 20), 0,
                    'the loads of a fault at o3 and o4 in F32: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.03-1.08, that kernel alone 1.25-1.28', NINE,
                    lines=True),
    LanesOnlyChoice('evaluated', 'sm_90', (Datatype.F64,), (10, 15), 0,
                    'the loads of a fault at o3 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03, that kernel alone 1.20', NINE, lines=True),
    LanesOnlyChoice('evaluated', 'sm_90', (Datatype.F32,), (21, 30), 1,
                    'the loads of a fault at o5 in F32: leaves 1.00, the '
                    'form alone 1.10, the per-element kernel alone 1.14',
                    NINE, lines=True),
    LanesOnlyChoice('guarded', 'sm_90', (Datatype.F32,), (6, 15), 0,
                    'what an elastic cell hands over its faces, at o3 to o5 '
                    'in F32: the form at every batch leaves 1.01-1.02, a '
                    'round of the per-element kernel 1.03-1.08, that kernel '
                    'alone 1.21-1.38', NINE, lines=True),
    LanesOnlyChoice('guarded', 'sm_90', (Datatype.F32,), (21, 28), 1,
                    'what an elastic cell hands over its faces, at o6 and o7 '
                    'in F32: leaves 1.01, the form alone 1.03-1.05, the '
                    'per-element kernel alone 1.15-1.16', NINE, lines=True),
    LanesOnlyChoice('guarded', 'sm_90', (Datatype.F64,), (10, 10), 0,
                    'what an elastic cell hands over its faces, at o4 in '
                    'F64: the form at every batch leaves 1.02, a round of '
                    'the per-element kernel 1.03, that kernel alone 1.13',
                    NINE, lines=True),
    LanesOnlyChoice('guarded', 'sm_90', (Datatype.F64,), (15, 21), 4,
                    'what an elastic cell hands over its faces, at o5 and o6 '
                    'in F64: leaves 1.01-1.02, the form alone 1.06-1.08, '
                    'the per-element kernel alone 1.03-1.05', NINE,
                    lines=True),
    LanesOnlyChoice('guarded', 'sm_90', (Datatype.F32,), (6, 21), 1,
                    'what an acoustic cell hands over its faces, at o3 to o6 '
                    'in F32: leaves 1.00-1.01, the form alone 1.08-1.18, the '
                    'per-element kernel alone 1.28-1.47', FEW, lines=True),
    LanesOnlyChoice('foreseen', 'sm_90', (Datatype.F32,), (10, 84), 0,
                    'the elastic predictor at o3 to o7 and the anisotropic '
                    'one at o4, in one with what a cell hands over its '
                    'faces, in F32: the form is the faster one at every '
                    'batch, a round of the per-element kernel leaves '
                    '1.10-1.25, that kernel alone 2.13-3.24', NINE,
                    lines=True),
    LanesOnlyChoice('foreseen', 'sm_90', (Datatype.F64,), (20, 84), 0,
                    'the elastic predictor in one with what a cell hands '
                    'over its faces, at o4 to o7 in F64: the form is the '
                    'faster one at every batch, a round of the per-element '
                    'kernel leaves 1.16-1.23, that kernel alone 1.87-2.67',
                    NINE, lines=True),
    LanesOnlyChoice('foreseen', 'sm_90', (Datatype.F32,), (10, 20), 0,
                    'the acoustic predictor in one with what a cell hands '
                    'over its faces, at o3 and o4 in F32: the form is the '
                    'faster one at every batch, a round of the per-element '
                    'kernel leaves 1.07-1.08, that kernel alone 1.55-2.48',
                    FEW, lines=True),
)


#: What a row of a table states of a section's `slot_signature`: None for any
#: value of a part of it.
Signature = Tuple[Optional[bool], Optional[int], Optional[int], Optional[int],
                  Optional[bool]]


def _states(stated: Signature, signature: Tuple) -> bool:
    """Whether what a row states of a signature holds for `signature`."""
    return all(want is None or want == have
               for want, have in zip(stated, signature))


@dataclass(frozen=True)
class FormChoice:
    """A kind of section `Options.multi_element` `auto` builds in the form
    measured fastest for it (`form_choice`, `auto_plan`): what the section
    is (`slot_signature`), at which element types and on which targets,
    the form, the measurement, and the form taken where that one refuses
    the section by its own rule.

    `form`: `tile`, the high-order tile (`tile_plan`); `slots`, the lanes
    form's slot form as `auto`'s rule takes it (`auto_takes`); `element`,
    no plan -- the per-element kernel.  `fallback`: the form where `form`
    is the tile and the section does not take it (`tile_refusal`), measured
    in the same job; None for `auto`'s rule.  `work`: the operator work an
    element of the kernel the row measured (`operator_work`), where the row
    holds for sections of about that size alone -- within `WORK_SPAN` of it
    either way; None for every size.  `numbers`: the most nonzeros its
    operators hold together (`operator_numbers`), where the row holds for
    operators that sparse alone; None for any.  The slot form takes every
    nonzero as a multiply-add, the per-element kernel most operators dense.
    `columns`: the least and the most columns of its output
    (`output_columns`) the row holds for, `FEW` or `MANY`; None for any.
    `least`: the least rows of its output, where the signature leaves them
    open.  `lines`: the form was measured writing whole lines, and the row
    holds where it does (`slot_lines`); one without holds either way."""
    #: Chained or not, its mixing products, its operator products, the
    #: rows of its output, and an operand of its mixing stored sparse or
    #: not (`slot_signature`); None for any value of a part.
    signature: Signature
    dtypes: Tuple[Datatype, ...]
    #: The architectures it holds on, as prefixes of the target's (`sm_90`
    #: takes `sm_90a`); None for every one (`table_rows`).
    archs: Optional[Tuple[str, ...]]
    form: str
    why: str
    fallback: Optional[str] = None
    work: Optional[int] = None
    numbers: Optional[int] = None
    columns: Optional[Tuple[int, int]] = None
    least: Optional[int] = None
    lines: bool = False


#: The forms of the table (`FormChoice.form`, `FormChoice.fallback`).
FORMS = ('tile', 'slots', 'element')

#: The architectures the high-order tile has an engine on, by prefix:
#: wgmma's sm_90a and tcgen05's sm_100a (`_async_engine`).
TILE_ARCHS = ('sm_90', 'sm_100')

#: How far a row of `FORM_CHOICES` that states the operator work it measured
#: (`FormChoice.work`) holds from that, either way: a section of its
#: signature whose own work (`operator_work`) lies within the factor takes
#: the row, any other one the rows after it and then `auto`'s rule.  The
#: signature counts products, not their size: SeisSol's DR fluxes, nodalFlux
#: and localFluxNodal, have neighboringFlux's signature, their operator 61
#: and 36 face points or modes deep at o8 where neighboringFlux's is the
#: basis' 120 (7320 and 4320 an element against 14400), and at o6 they mix
#: the 33 and 21 rows of a face where neighboringFlux mixes the element's 56
#: (1848 and 1176 against 3136) -- and they ran fastest in other forms than
#: its rows name, either way (Horizon 133292, Vista 1216364).  1.5 keeps
#: those rows apart: nodalFlux's 1848 at o6 is 1.57 times localFluxNodal's.
WORK_SPAN = 1.5

#: What `auto` takes a kind of section in on NVIDIA (`AUTO_SLOT_TARGETS`): the
#: first row that matches (`form_choice`).  GH200's rows come first, each over
#: the kernels and the launches of one measurement (see there).  Those behind
#: them were measured kernel by kernel against the per-element one (d) and
#: each form against its own job's d, ns an element at 262144; the
#: architecture they name is the one they were measured on, and none where the
#: slot form lost on both.  On any other target GH200's rows hold
#: (`MEASURED`).  The high-order tile on the two architectures it runs on, F32
#: alone (3xTF32).  The per-element kernels of the jobs before Horizon 151954 and
#: Vista 1263411 tested a mask of the elements that SeisSol does not hand
#: over, which slowed them: a ratio of those jobs flatters the form.  The two
#: jobs' ratios are those past 65536 elements.  A row from a new measurement:
#: the section's `slot_signature` (the SeisSol kernel's, as
#: `tests/multi_element/test_form_choices.py` reads its descriptions -- with
#: the stars stored sparse, as SeisSol's GPU builds store them, another
#: signature; the fluxes premultiplied, as those builds run them, others) or
#: the parts of it the row is about, its element types, None or the
#: architectures, the form, in `why` the times and the jobs that measured them,
#: and the fallback where the form is the tile.
FORM_CHOICES: Tuple[FormChoice, ...] = (
    # GH200: 691 kernels of SeisSol's master and of its nodal branch, elastic,
    # acoustic and viscoelastic, o2 to o8 in F32 and F64, each in both forms
    # from 256 to 131072 elements, the slot form in blocks of one warp, the
    # per-element kernel with the one on eight lanes beside it where it has
    # one (`Options.lanes_dispatch`), the smallest launches on elements the L2
    # cache held (Vista 1273231, 1273343).  436 of them were measured again on
    # elements no cache holds, one launch at a time and several at once, their
    # outputs in whole lines where the form writes them so (`DISPATCH_CHOICES`
    # says how; Vista 1273916, 1273951, 1274544): the rows that say `lines`,
    # and what the others say of the faster form held.  The rows name what
    # stays per element there, `DISPATCH_CHOICES` how many rounds of that
    # kernel the slot form of the others comes behind.  A row's times are those
    # over the faster form's at each launch, the geometric mean of a kernel's
    # launches, from the least to the most of the row's kernels.
    #
    # nodalFlux at o8 (120 x 61 = 7320): its per-element kernel spills there,
    # 255 registers and 376 bytes, and the tile ran 0.749 of its time (Vista
    # 1216364, the nodal study's M1).  localFluxNodal (4320) and the Bernstein
    # basis' nodalFlux (2280) ran slower on the tile, 1.567x and 1.775x.
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_90',), 'tile',
               'nodalFlux at o8 on GH200, SeisSol\'s DR flux on the nodal '
               'branch: the tile 0.749 of d\'s time, the slot form at 8192 '
               'literals 0.957 (Vista 1216364)',
               'element', work=7320),
    # The fluxes of one face: nodalFlux, neighboringFlux premultiplied and in
    # two factors, the viscoelastic ones in up to three.  The row for
    # neighboringFlux premultiplied at o5, 35 x 35 = 1225, states a work
    # beyond that, so that nodalFlux's, 35 x 25 = 875, lies outside its span.
    FormChoice((False, 1, 2, 56, False), (Datatype.F32,), ('sm_90',), 'slots',
               'the elastic neighboringFlux in two factors at o6 in F32 on '
               'GH200, times over the faster form\'s: the slot form behind '
               'four rounds of the per-element kernel 1.01-1.06, 1.03 on the '
               'mean, that kernel alone 1.00-1.10, 1.04 on the mean (Vista '
               '1273231, 1273343)', columns=NINE),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_90',),
               'slots',
               'the acoustic fluxes of one face at o7 in F32 on GH200, '
               'nodalFlux and neighboringFlux premultiplied, times over the '
               'faster form\'s: the slot form behind twelve rounds of the '
               'per-element kernel 1.00-1.03, that kernel alone 1.00-1.28 '
               '(Vista 1273231, 1273343)', columns=FEW),
    FormChoice((False, 1, None, None, False), (Datatype.F32,), ('sm_90',),
               'element',
               'the other fluxes of one face at o6 to o8 in F32 on GH200, '
               'times over the faster form\'s: the per-element kernel '
               '1.00-1.08, 1.01 on the mean, the slot form behind a round of '
               'it 1.00-1.59, 1.21 on the mean (Vista 1273231, 1273343)',
               least=56),
    FormChoice((False, 1, None, None, False), (Datatype.F64,), ('sm_90',),
               'element',
               'the fluxes of one face at o4 to o8 in F64 on GH200, times '
               'over the faster form\'s: the per-element kernel 1.00-1.19, '
               '1.01 on the mean, the slot form behind a round of it '
               '1.00-3.87, 1.31 on the mean (Vista 1273231, 1273343)',
               least=20),
    FormChoice((False, 1, 1, 10, False), (Datatype.F64,), ('sm_90',),
               'element',
               'nodalFlux, localFluxNodal and neighboringFlux premultiplied '
               'at o3 in F64 on GH200, elastic and viscoelastic, times over '
               'the faster form\'s: the per-element kernel 1.02-1.07, the '
               'slot form 1.04-1.19 (Vista 1273231, 1273343)', columns=MANY),
    FormChoice((False, 1, 1, 35, False), (Datatype.F32,), ('sm_90',),
               'slots',
               'the elastic neighboringFlux premultiplied at o5 in F32 on '
               'GH200, times over the faster form\'s: the slot form '
               '1.02-1.08, the per-element kernel 1.04-1.24 (Vista 1273916, '
               '1273951)', work=1500, columns=NINE),
    FormChoice((False, 1, 1, 35, False), (Datatype.F32,), ('sm_90',),
               'element',
               'the other fluxes of one face with one operator at o5 in F32 '
               'on GH200, nodalFlux and localFluxNodal, neighboringFlux '
               'acoustic and neighborFluxExt, times over the faster form\'s: '
               'the per-element kernel 1.00-1.03, the slot form 1.05-1.24 '
               '(Vista 1273231, 1273343)'),
    # localFluxAll: the slot form in two factors, but for the elastic one at
    # o7 in F64, which stays per element in either.  Premultiplied at o7 in
    # F32 its operators hold 8316 nonzeros, with the rounding's entries 15769.
    FormChoice((False, 4, None, 84, False), (Datatype.F64,), ('sm_90',),
               'element',
               'the elastic localFluxAll at o7 in F64 on GH200, times over '
               'the faster form\'s: the per-element kernel 1.00, the slot '
               'form behind a round of it 1.10-1.89 (Vista 1273231, 1273343)',
               columns=MANY),
    FormChoice((False, 4, 4, 84, False), (Datatype.F32,), ('sm_90',),
               'slots',
               'the elastic localFluxAll premultiplied at o7 in F32 on '
               'GH200, 8316 nonzeros, times over the faster form\'s: the '
               'slot form behind a round of the per-element kernel 1.00, '
               'that kernel alone 1.05 (Vista 1273231, 1273343)',
               numbers=11000, columns=MANY),
    FormChoice((False, 4, 4, 84, False), (Datatype.F32,), ('sm_90',),
               'element',
               'the elastic localFluxAll premultiplied at o7 in F32 on '
               'GH200, 15769 nonzeros, times over the faster form\'s: the '
               'per-element kernel 1.00, the slot form behind a round of it '
               '1.17 (Vista 1273343)', columns=MANY),
    # The plasticity's conversion to nodal values, one operator product.
    FormChoice((True, 0, 1, None, False), (Datatype.F64,), ('sm_90',),
               'element',
               'plConvertToNodal at o6 in F64 on GH200, its output in whole '
               'lines, times over the faster form\'s: the per-element kernel '
               '1.00, the slot form 2.26-2.36, behind a round of that kernel '
               '1.47-1.57 (Vista 1274544)', least=60, lines=True),
    FormChoice((True, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
               'plConvertToNodal at o3 to o5 on GH200, and at o6 in F32, its '
               'output in whole lines, times over the faster form\'s: the '
               'slot form behind at most a round of the per-element kernel '
               '1.00-1.02, that kernel alone 1.03-1.19 (Vista 1274544)',
               least=14, lines=True),
    FormChoice((True, 0, 1, None, False), (Datatype.F32,), ('sm_90',),
               'element',
               'plConvertToNodal at o4 to o6 in F32 on GH200, times over the '
               'faster form\'s: the per-element kernel 1.00-1.10, 1.02 on the '
               'mean, the slot form 1.05-1.42, behind a round of that kernel '
               '1.04-1.20 (Vista 1273231, 1273343)', least=24),
    FormChoice((True, 0, 1, None, False), (Datatype.F64,), ('sm_90',),
               'element',
               'plConvertToNodal at o3 to o6 in F64 on GH200, times over the '
               'faster form\'s: the per-element kernel 1.00-1.07, 1.01 on the '
               'mean, the slot form 1.12-2.59, behind a round of that kernel '
               '1.09-1.76 (Vista 1273231, 1273343)', least=14),
    # The derivative, an order a phase, its columns held in registers.  Where
    # it writes no whole lines the per-element kernel wins at the high orders
    # past 4096 elements.
    FormChoice((True, None, None, None, None), _F32_F64, ('sm_90',), 'slots',
               'the derivative at o3 to o8 on GH200, its stars sparse or '
               'dense, its output in whole lines, times over the faster '
               'form\'s: the slot form behind at most a round of the '
               'per-element kernel 1.00-1.06, 1.01 on the mean, that kernel '
               'alone 1.09-2.16, 1.51 on the mean (Vista 1274544)',
               lines=True),
    FormChoice((True, 18, 18, 84, False), _F32_F64, ('sm_90',), 'element',
               'the elastic derivative at o7 on GH200, its stars dense, times '
               'over the faster form\'s: the per-element kernel 1.00-1.03, '
               'the slot form 1.09-1.19 (Vista 1273231, 1273343)',
               columns=MANY),
    FormChoice((True, None, None, None, True), (Datatype.F32,), ('sm_90',),
               'element',
               'the elastic derivative at o7 and o8 in F32 on GH200, its '
               'stars sparse, times over the faster form\'s: the per-element '
               'kernel 1.06-1.10, the slot form 1.10-1.14, from 16384 '
               'elements on 1.16-1.27x that kernel\'s time (Vista 1271152, '
               '1273343)', columns=MANY, least=84),
    FormChoice((True, 9, 9, 20, True), _F32_F64, ('sm_90',), 'element',
               'the acoustic derivative at o4 on GH200, times over the faster '
               'form\'s: the per-element kernel 1.04, the slot form 1.10 in '
               'F32 and 1.19 in F64 (Vista 1273343)', columns=FEW),
    # Ampere in F32: 194 kernels of SeisSol's master and of its nodal branch
    # on an RTX A5000, o3 to o8, in both forms from 4096 to 65536 elements,
    # each launch on elements no cache holds.  Asked ahead of GH200's rows
    # there (`table_rows`), these say where the two part; times over the
    # faster form's as above.  With them `auto` leaves 1.013, the per-element
    # kernels alone 1.217.  F64 was not measured.
    FormChoice((True, 0, 1, None, False), (Datatype.F32,), ('sm_86',),
               'element',
               'plConvertToNodal at o3 to o6 in F32 on an RTX A5000, times '
               'over the faster form\'s: the per-element kernel 1.00, the '
               'slot form 1.29-2.01 (local run, 2026-12-26)'),
    FormChoice((True, 6, 6, 10, True), (Datatype.F32,), ('sm_86',),
               'element',
               'the elastic derivative at o3 in F32 on an RTX A5000, times '
               'over the faster form\'s: the per-element kernel 1.00, the '
               'slot form 1.16 (local run, 2026-12-26)', columns=MANY),
    FormChoice((True, 9, 9, 20, True), (Datatype.F32,), ('sm_86',), 'slots',
               'the acoustic derivative at o4 in F32 on an RTX A5000, times '
               'over the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.21 (local run, 2026-12-26)', columns=FEW),
    FormChoice((True, 18, 18, 84, True), (Datatype.F32,), ('sm_86',),
               'slots',
               'the elastic derivative at o7 in F32 on an RTX A5000, its '
               'stars sparse, times over the faster form\'s: the slot form '
               '1.00, the per-element kernel 2.33 (local run, 2026-12-26)',
               columns=MANY),
    FormChoice((False, 1, 1, 35, False), (Datatype.F32,), ('sm_86',),
               'slots',
               'the fluxes of one face with one operator at o5 in F32 on an '
               'RTX A5000, times over the faster form\'s: the slot form '
               '1.00-1.04, 1.01 on the mean, the per-element kernel '
               '1.01-1.16, 1.05 on the mean (local run, 2026-12-26)'),
    # SeisSol's fluxes as its master exports them (December 2026): the slot
    # form against the faster of the two per-element kernels, the operands
    # packed and not, elastic (`MANY` columns, nine) and acoustic (`FEW`,
    # four) at o4 to o8 -- the premultiplied matrices without the rounding's
    # entries, in F64 the sums scaled for short numbers
    # (`Options.short_literals`).  Ahead of the older rows of the same
    # signatures, which hold for what these leave.
    #
    # localFluxAll premultiplied: four faces, a mixing product and an
    # operator product each.  At o6 its operators hold 3836 nonzeros, with
    # the rounding's entries 7063.
    FormChoice((False, 4, 4, 56, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o6 in F32: the slot form 0.72 '
               'of the per-element kernel\'s time on GB200 and 0.67 on GH200, '
               'acoustic 0.34 and 0.38 (Horizon 150377, Vista 1261133); the '
               'tile 0.33 and 0.56 (Horizon 117336, Vista 1189236)',
               'slots', numbers=5000),
    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), TILE_ARCHS, 'slots',
               'localFluxAll premultiplied at o6 in F64: the slot form 0.65 '
               'of the per-element kernel\'s time on GB200 and 0.83-0.87 on '
               'GH200 past 65536 elements (Horizon 152949, Vista 1264881), '
               'acoustic 0.19 and 0.45 (Horizon 150377, Vista 1261133)',
               numbers=5000),
    FormChoice((False, 4, 4, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'localFluxAll premultiplied at o8 in F32 on GB200, up to 6996 '
               'nonzeros an operator (`LANE_LITERAL_CAP`): the slot form 0.92 '
               'of the per-element kernel\'s time, acoustic 0.54 (Horizon '
               '150915); the tile 0.22 (Horizon 117336)', 'slots'),
    FormChoice((False, 4, 4, 120, False), (Datatype.F32,), ('sm_90',), 'tile',
               'localFluxAll premultiplied at o8 in F32 on GH200, acoustic: '
               'the slot form 0.76 of the per-element kernel\'s time (Vista '
               '1261136); elastic the tile 0.57 (Vista 1189236)', 'slots',
               columns=FEW),
    # localFluxAll with its matrices in two factors: four faces, a mixing
    # product and two operator products each.  On GB200 the slot form as it
    # mixes the element on each face, not on its own rows
    # (`reassociate.fewest`): times over the faster form's, the geometric
    # mean from 512 to 262144 elements, of the slot form behind the rounds
    # `DISPATCH_CHOICES` gives it and of the per-element kernel alone.
    FormChoice((False, 4, 8, 56, False), (Datatype.F64,), ('sm_100',),
               'slots',
               'localFluxAll in two factors at o6 in F64 on GB200, times over '
               'the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.79; acoustic 1.00 and 2.05 (Horizon 157569)'),
    FormChoice((False, 4, 8, 84, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'localFluxAll in two factors at o7 in F32 on GB200, times over '
               'the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.31; acoustic 1.00 and 1.75 (Horizon 157569)'),
    FormChoice((False, 4, 8, 120, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'localFluxAll in two factors at o8 in F32 on GB200, times over '
               'the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.12; acoustic 1.02 and 1.09 (Horizon 157570)'),
    FormChoice((False, 4, 8, 120, False), (Datatype.F64,), ('sm_100',),
               'element',
               'localFluxAll in two factors at o8 in F64 on GB200, times over '
               'the faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.11, that kernel 1.00; acoustic 1.00 and '
               '1.25 (Horizon 157570)', columns=MANY),
    # The fluxes of one face on GB200, measured with the slot form's 32 bytes
    # an access and both forms' second functions (`Options.slot_access`,
    # `ceiling`), every kernel in both forms from 256 to 262144 elements:
    # nodalFlux of the nodal branch (Horizon 155843), and eight of the sixteen
    # relations of neighboringFlux in each factorization (Horizon 155882).
    # What a row says of a kind of kernel is the geometric mean over the
    # batches of its time over the faster form's at each: of the slot form
    # behind the per-element kernel's rounds that `DISPATCH_CHOICES` gives it,
    # and of the per-element kernel alone.  The slot form lost at the operators
    # of the most nonzeros and of the fewest -- it takes every nonzero as a
    # multiply-add, and the per-element kernel packs the sparsest ones --, and
    # at nodalFlux from o6 on in F64 and o7 in F32, dense operators all; the
    # viscoelastic one, 15 columns from nine, from o5 on in F64.
    FormChoice((False, 1, 1, 35, False), (Datatype.F64,), ('sm_100',),
               'element',
               'the viscoelastic nodalFlux at o5 in F64 on GB200, times over '
               'the faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.14, that kernel 1.00; in F32 1.00 and '
               '1.18 (Horizon 157595)', columns=MORE),
    FormChoice((False, 1, 1, 84, False), (Datatype.F64,), ('sm_100',),
               'element',
               'the viscoelastic nodalFlux at o7 in F64 on GB200, times over '
               'the faster form\'s: the slot form behind a round of the '
               'per-element kernel 2.39, that kernel 1.00; in F32 1.01 and '
               '1.02 (Horizon 157595)', columns=MORE),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'nodalFlux at o6 in F32 on GB200, times over the faster '
               'form\'s: the slot form 1.01, the per-element kernel 1.08; '
               'acoustic 1.00 and 1.31 (Horizon 155843)', work=1848),
    FormChoice((False, 1, 1, 84, False), (Datatype.F64,), ('sm_100',),
               'element',
               'nodalFlux at o7 in F64 on GB200, times over the faster '
               'form\'s: the slot form behind a round of the per-element '
               'kernel 2.27, that kernel 1.00; acoustic 1.90 and 1.03 '
               '(Horizon 155843)', work=3528),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_100',),
               'element',
               'nodalFlux at o7 in F32 on GB200, times over the faster '
               'form\'s: the slot form behind a round of the per-element '
               'kernel 1.35, that kernel 1.00; acoustic 1.04 and 1.19 '
               '(Horizon 155843)', work=3528, columns=MANY),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'nodalFlux at o8 on GB200: the tile 0.445 of the per-element '
               'kernel\'s time (Horizon 133292); times over the faster '
               'form\'s: the slot form behind a round of that kernel 1.51, '
               'that kernel 1.00 (Horizon 155843)', 'element', work=7320,
               columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'element',
               'neighboringFlux[0] premultiplied at o6 on GB200, 552 '
               'nonzeros, times over the faster form\'s: the slot form '
               '1.09-1.10, the per-element kernel 1.00; acoustic 1.00-1.01 '
               'and 1.15-1.17 (Horizon 155882)', work=3136, numbers=600,
               columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux premultiplied at o6 on GB200, 686 to 1946 '
               'nonzeros, times over the faster form\'s: the slot form '
               '1.00-1.02, the per-element kernel 1.03-1.36 (Horizon '
               '155882)', work=3136, numbers=2000, columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'element',
               'neighboringFlux premultiplied at o6 on GB200, 2214 nonzeros '
               'and more, times over the faster form\'s: the slot form '
               '1.05-1.08, the per-element kernel 1.00 (Horizon 155882)',
               work=3136, columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux premultiplied at o6 on GB200, acoustic, '
               'times over the faster form\'s: the slot form 1.00-1.02, the '
               'per-element kernel 1.12-1.69 (Horizon 155882)', work=3136),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_100',),
               'element',
               'neighboringFlux[0] premultiplied at o7 in F32 on GB200, 1074 '
               'nonzeros, times over the faster form\'s: the slot form 1.05, '
               'the per-element kernel 1.00; acoustic 1.00 and 1.15 (Horizon '
               '155882)', work=7056, numbers=1200, columns=MANY),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux premultiplied at o7 on GB200, 1344 nonzeros '
               'and more, and in F64 1074, times over the faster form\'s: the '
               'slot form 1.00-1.07, the per-element kernel 1.01-1.70; '
               'acoustic 1.00-1.04 and 1.15-2.09 (Horizon 155882)',
               work=7056),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 in F32 on GB200, '
               'acoustic, 1936 and 2430 nonzeros, times over the faster '
               'form\'s: the slot form 1.00-1.03, the per-element kernel '
               '1.30-2.09, at 12466 of them 1.24 and 1.00 (Horizon 155882); '
               'up to 6996 the slot form 0.35-0.65 of that kernel\'s time '
               '(Horizon 150379, 150915); the tile of [0], elastic, 0.706 '
               'of it (Horizon 117336)', 'slots', work=14400, numbers=7000,
               columns=FEW),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 in F32 on GB200, 1936 and '
               '2430 nonzeros, times over the faster form\'s: the slot form '
               '1.00 and 1.05, the per-element kernel 1.15 and 1.90 (Horizon '
               '155882); the tile of [0] 0.706 of that kernel\'s time '
               '(Horizon 117336)', 'slots', work=14400, numbers=4400),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 in F32 on GB200, 6996 '
               'nonzeros and more, acoustic 7820 and more, times over the '
               'faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.23-1.36, that kernel 1.00 (Horizon '
               '155882); the tile of [0] 0.706 of its time (Horizon 117336)',
               'element', work=14400),
    # neighboringFlux in two factors, and the viscoelastic fluxes of a face,
    # 15 columns from the element's nine: localFluxExt with two operators and
    # neighborFluxExt with three.  The slot form mixes nine columns of the
    # face, as localFluxAll's above; its times behind the rounds of
    # `DISPATCH_CHOICES`.
    FormChoice((False, 1, 2, 56, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o6 in F64 on GB200, 248 '
               'and 252 nonzeros, times over the faster form\'s: the slot '
               'form behind a round of the per-element kernel 1.12-1.13, that '
               'kernel 1.01-1.02, at 728 of them 1.00 and 1.05; acoustic '
               '1.02-1.04 and 1.13-1.14 (Horizon 157569, 157636)', numbers=500,
               columns=NINE),
    FormChoice((False, 1, 2, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux in two factors at o6 on GB200, times over the '
               'faster form\'s: the slot form 1.00-1.06, the per-element '
               'kernel 1.05-1.30 (Horizon 157569, 157611, 157636); the '
               'viscoelastic localFluxExt 1.03 and 1.04-1.08 (Horizon '
               '157595)'),
    FormChoice((False, 1, 2, 84, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o7 in F64 on GB200, 414 and '
               '420 nonzeros, times over the faster form\'s: the slot form '
               'behind a round of the per-element kernel 1.00 and 1.16, that '
               'kernel 1.05 and 1.00; at 1404 of them 1.01 and 1.05; acoustic '
               '1.00-1.01 and 1.04-1.13 (Horizon 157569, 157636)', numbers=500,
               columns=NINE),
    FormChoice((False, 1, 2, 84, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux in two factors at o7 on GB200, times over the '
               'faster form\'s: the slot form 1.00-1.06, the per-element '
               'kernel 1.00-1.36 (Horizon 157569, 157612, 157636); the '
               'viscoelastic localFluxExt 1.01-1.02 and 1.04-1.13 (Horizon '
               '157595)'),
    FormChoice((False, 1, 2, 120, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o8 in F64 on GB200, times '
               'over the faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.00 in three of the relations measured '
               'and 1.10-1.29 in five, that kernel 1.04-1.14 and 1.00 '
               '(Horizon 157745, 157788)', columns=NINE),
    FormChoice((False, 1, 2, 120, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o8 in F64 on GB200, '
               'acoustic, 652 to 2514 nonzeros, times over the faster '
               'form\'s: the slot form behind a round of the per-element '
               'kernel 1.11-1.14, that kernel 1.00 (Horizon 157745, 157788)',
               numbers=2600, columns=FEW),
    FormChoice((False, 1, 2, 120, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux in two factors at o8 on GB200, in F32 and '
               'acoustic, times over the faster form\'s: the slot form '
               '1.00-1.13, the per-element kernel 1.00-1.77 (Horizon '
               '157743-157745, 157788); the viscoelastic localFluxExt '
               '1.00-1.02 and 1.07-1.09'),
    # neighboringFlux premultiplied, a face: one mixing product, one operator
    # product.  Each of the sixteen relations of a face to its neighbor's is a
    # kernel of its own, its operator from 104 (`[0]`) to 338 nonzeros at o4,
    # 257 to 1045 at o5, 552 to 2698 at o6, 1074 to 6090 at o7 and 1936 to
    # 12482 at o8.
    FormChoice((False, 1, 1, 120, False), (Datatype.F64,), ('sm_100',),
               'slots',
               'neighboringFlux premultiplied at o8 in F64 on GB200, 1936 and '
               '2430 nonzeros, times over the faster form\'s: the slot form '
               'of [0] 1.00 and of [1] 1.13, the per-element kernel 1.12 and '
               '1.99 (Horizon 155882); [11], 6996 nonzeros, 1.17x that '
               'kernel\'s time (Horizon 151954)', work=14400, numbers=4400),
    # The time derivative, an order a phase, its stars stored dense.  In F64
    # `auto`'s rule, the slot form, as for the volume at o8 -- no faster than
    # d before its sums were scaled for short numbers
    # (`Options.short_literals`), and since then the derivative 0.57 of d's
    # time at o6 on GH200, 0.81 and 0.70 at o8 on GB200 and GH200, the
    # volume at o8 0.76 and 0.63 (Horizon 150321, Vista 1260958).
    FormChoice((True, 21, 21, 120, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'the derivative at o8 in F32 with its stars dense on GB200, '
               'its columns held in registers: the slot form 1.01 of the '
               'faster form\'s time from 256 to 262144 elements, the '
               'per-element kernel 1.24 (Horizon 156517)'),
    FormChoice((True, 21, 21, 120, False), (Datatype.F32,), None, 'element',
               'the derivative at o8 in F32 with its stars dense ran slower '
               'in the slot form than per element: 1.25x on GH200 (Vista '
               '1173095), 1.10x on GB200 (Horizon 108215), and with its '
               'columns held in registers 1.09-1.36x on GH200 past 4096 '
               'elements (Vista 1271265)'),
    # On sm_120, the derivative at o4 with its stars dense and sparse.
    FormChoice((True, 9, 9, 20, False), (Datatype.F32,), ('sm_120',),
               'element',
               'the derivative at o4 in F32 with its stars dense ran slower in '
               'the slot form than per element on sm_120, measured on a '
               'DRAM-bound consumer card (an RTX 5070 Laptop GPU, batch '
               '65536): 1.15x d in one round and 1.29x by the occupancy grid '
               '(the l9d package\'s local run, 2026-11-22), 1.12x under `auto` '
               '(the l9e package\'s, 2026-11-24) -- where it ran 0.57-0.80x of '
               'd\'s time on GH200 and GB200'),
    FormChoice((True, 9, 9, 20, True), (Datatype.F32,), ('sm_120',),
               'element',
               'the derivative at o4 in F32 with its stars sparse ran slower in '
               'the slot form than per element on sm_120, measured on a '
               'DRAM-bound consumer card (an RTX 5070 Laptop GPU, batch '
               '65536): 1.11x d in one round and 1.22x by the occupancy grid '
               '(the l9d package\'s local run, 2026-11-22), 1.01x under `auto`, '
               'within the run\'s noise (the l9e package\'s, 2026-11-24) -- '
               'where it ran 0.41-0.88x of d\'s time on GH200 and GB200'),
    # The volume, its stars dense: the slot form at o6, the tile from o8.
    FormChoice((False, 3, 3, 56, False), (Datatype.F32,), TILE_ARCHS,
               'slots',
               'the volume at o6 with its stars dense: the slot form 0.43 of '
               'd\'s time on GH200 and 0.40 on GB200, the tile 0.79 and 0.42 '
               '(Vista 1173095, Horizon 108215)'),
    FormChoice((False, 3, 3, 120, False), (Datatype.F32,), TILE_ARCHS,
               'tile',
               'the volume at o8 with its stars dense: the tile 0.48 of d\'s '
               'time on GH200 and 0.29 on GB200, the slot form 0.83 and 0.59 '
               '-- waiting on instruction fetch, 183 KB of code past the '
               'instruction cache (Vista 1173095, Horizon 108215)',
               'slots'),
    FormChoice((False, 3, 3, 220, False), (Datatype.F32,), TILE_ARCHS,
               'tile',
               'the volume at o10 with its stars dense: the tile 0.29 of d\'s '
               'time on GH200 (Vista 1169572) and 0.14 on GB200 (Horizon '
               '107520); the slot form refuses it, kDivM past its literals',
               'element'),
    FormChoice((False, 3, 3, 364, False), (Datatype.F32,), TILE_ARCHS,
               'tile',
               'the volume at o12 with its stars dense: the tile 0.12 of d\'s '
               'time on GH200 (Vista 1169572) and 0.10 on GB200 (Horizon '
               '107520); the slot form refuses it, kDivM past its literals',
               'element'),
    # The volume, its stars sparse as SeisSol's GPU builds store them.
    FormChoice((False, 3, 3, 20, True), (Datatype.F32,), TILE_ARCHS, 'slots',
               'the volume at o4 with its stars sparse: the slot form 0.50 of '
               'd\'s time on GH200 and 0.32 on GB200, the tile 1.59 and 0.81 '
               '(Vista 1173095, Horizon 108215)'),
    FormChoice((False, 3, 3, 56, True), (Datatype.F32,), TILE_ARCHS, 'slots',
               'the volume at o6 with its stars sparse: the slot form 0.41 of '
               'd\'s time on GH200 and 0.33 on GB200, the tile 0.81 and 0.43 '
               '(Vista 1173095, Horizon 108215)'),
    FormChoice((False, 3, 3, 120, True), (Datatype.F32,), TILE_ARCHS, 'tile',
               'the volume at o8 with its stars sparse: the tile 0.51 of d\'s '
               'time on GH200 and 0.29 on GB200, the slot form 0.73 and 0.53 '
               '(Vista 1173095, Horizon 108215)',
               'slots'),
    # o10 and o12 with the stars sparse: the tile, the dense twins' plan --
    # where without a row the slot form's refusal left them the per-element
    # kernel.
    FormChoice((False, 3, 3, 220, True), (Datatype.F32,), TILE_ARCHS, 'tile',
               'the volume at o10 with its stars sparse, as SeisSol\'s GPU '
               'builds store them: the tile 0.24 of d\'s time on GH200 and '
               '0.11 on GB200 (Vista 1188269, Horizon 116133), its dense '
               'twin\'s plan, the stars read sparse; the slot form refuses it, '
               'kDivM past its literals',
               'element'),
    FormChoice((False, 3, 3, 364, True), (Datatype.F32,), TILE_ARCHS, 'tile',
               'the volume at o12 with its stars sparse, as SeisSol\'s GPU '
               'builds store them: the tile 0.12 of d\'s time on GH200 and '
               '0.083 on GB200 (Vista 1188269, Horizon 116133), its dense '
               'twin\'s plan, the stars read sparse; the slot form refuses it, '
               'kDivM past its literals',
               'element'),
    # localFluxAll premultiplied, as SeisSol's GPU builds run it: four faces,
    # a mixing product and an operator product each.
    FormChoice((False, 4, 4, 56, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o6, SeisSol\'s own kernel: the '
               'tile 0.33 of d\'s time on GB200 and 0.56 on GH200, the slot '
               'form 1.26x and 1.50x (Horizon 117336, Vista 1189236); on the '
               'twins the tile 0.50 and 0.60, its faces written out, the slot '
               'form 1.29x and 1.54x (Horizon 108215, Vista 1173095)',
               'element'),
    FormChoice((False, 4, 4, 120, False), (Datatype.F32,), ('sm_90',), 'tile',
               'localFluxAll premultiplied at o8 on GH200, SeisSol\'s own '
               'kernel: the tile 0.57 of d\'s time (Vista 1189236), the slot '
               'form 1.12x (Vista 1261134); on the twin the tile 0.57, its '
               'faces written out (Vista 1173095)',
               'element'),
    FormChoice((False, 4, 4, 220, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o10: the tile 0.34 of d\'s time '
               'on GH200 and 0.23 on GB200, its faces written out; the slot '
               'form refuses (Vista 1173095, Horizon 108215)',
               'element'),
    FormChoice((False, 4, 4, 364, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o12: the tile 0.14 of d\'s time '
               'on GH200 and 0.066 on GB200, its faces written out; the slot '
               'form refuses (Vista 1173095, Horizon 108215)',
               'element'),
    # SeisSol's DR fluxes on the nodal branch at o6, of neighboringFlux's
    # signature (the nodal study's M2 and M3; Horizon 133292, Vista 1216364):
    # localFluxNodal (56 x 21 = 1176) per element in F32 and F64, nodalFlux
    # (56 x 33 = 1848) in F64 -- in F32 `auto`'s rule, the slot form.
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64), None,
               'element',
               'localFluxNodal at o6, SeisSol\'s DR flux on the nodal branch: '
               'the slot form 1.053x d\'s time on GB200 and 1.051x on GH200 in '
               'F32, 1.201x and 1.461x in F64 (Horizon 133292, Vista 1216364)',
               work=1176),
    FormChoice((False, 1, 1, 56, False), (Datatype.F64,), None, 'element',
               'nodalFlux at o6 in F64, SeisSol\'s DR flux on the nodal branch: '
               'the slot form 1.227x d\'s time on GB200 and 1.516x on GH200 '
               '(Horizon 133292, Vista 1216364)', work=1848),
    # For every size of its signature: SeisSol's DR fluxes on the nodal
    # branch at o8, a half to a sixth of this row's work, ran fastest on the
    # tile too -- nodalFlux 0.445 of d's time, localFluxNodal[0] and [1]
    # 0.429, the Bernstein basis' nodalFlux 0.865, where the slot form ran
    # 0.838, 0.838, 0.813 and 1.245 (Horizon 133292, the nodal study's M1).
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 on GB200, SeisSol\'s own '
               'kernel (the seissol63 set): the tile 0.706 of d\'s time, the '
               'slot form 0.910 (Horizon 117336) -- on the synthetic twin the '
               'tile ran 1.18x (Horizon 108215).  The viscoelastic '
               'neighborFluxExt at o8 has the same signature: the tile '
               'declines it and the slot form refuses it (an intermediate '
               'mixed), so it stays per element through the fallback',
               'slots'),
    FormChoice((False, 1, 1, 220, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o10 on GB200: the tile 0.68 '
               'of d\'s time (Horizon 108215); the slot form refuses',
               'element'),
    FormChoice((False, 1, 1, 364, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o12 on GB200: the tile 0.28 '
               'of d\'s time (Horizon 108215); the slot form refuses',
               'element'),
    # SeisSol's own kernels (the seissol63 set, captures-seissol63 55142eb3,
    # 262144 elements; Horizon 117336, Vista 1189236): the fluxes in F64,
    # which `auto`'s rule took in the slot form, slower there.
    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), None, 'element',
               'localFluxAll premultiplied at o6 in F64 ran slower in the slot '
               'form than per element: 1.11x on GB200 and 2.16x on GH200 '
               '(Horizon 117336, Vista 1189236); with its sums scaled for '
               'short numbers and without the rounding\'s entries, elastic on '
               'GH200, 0.94 at 262144 elements and up to 2.1x at small '
               'batches (Vista 1261133)'),
    FormChoice((False, 1, 1, 120, False), (Datatype.F64,), None, 'element',
               'neighboringFlux premultiplied at o8 in F64 ran slower in the '
               'slot form than per element: 1.73x on GB200 and 1.98x on GH200 '
               '(Horizon 117336, Vista 1189236)'),
    # SeisSol's kernels on the nodal branch that `auto`'s rule took in the
    # slot form, slower there on GB200 and GH200 (the nodal study's M3;
    # Horizon 133292, Vista 1216364), each at its own operator work: the
    # plasticity's conversions and the DR's addVelocity.
    FormChoice((False, 0, 1, 56, False), (Datatype.F64,), None, 'element',
               'plConvertToModal at o6 in F64 (56 x 79): the slot form 1.791x '
               'd\'s time on GB200 and 3.061x on GH200, where in F32 it ran '
               '0.789 and 0.825 (Horizon 133292, Vista 1216364)', work=4424),
    FormChoice((True, 0, 1, 79, False), (Datatype.F32,), ('sm_100',), 'slots',
               'plConvertToNodal at o6 in F32 (79 x 56) on GB200, without '
               'padding: the slot form 0.76x the per-element kernel\'s time at '
               '262144 elements, behind two rounds of it (Horizon 157282)',
               work=4424),
    FormChoice((True, 0, 1, 79, False), (Datatype.F32, Datatype.F64), None,
               'element',
               'plConvertToNodal at o6 (79 x 56): the slot form 1.773x d\'s '
               'time in F32 on GH200 (Vista 1216364), 1.73x in F64 on GB200 '
               '(Horizon 150529)', work=4424),
    FormChoice((False, 0, 1, 36, False), (Datatype.F64,), None, 'element',
               'addVelocity at o8 in F64 (36 x 120), SeisSol\'s DR on the nodal '
               'branch: the slot form 1.037x d\'s time on GB200 and 1.993x on '
               'GH200, its build spilling 128 and 136 bytes (Horizon 133292, '
               'Vista 1216364)', work=4320),
)


@dataclass(frozen=True)
class DispatchChoice:
    """A kind of section whose multi-element form `Options.multi_element`
    `auto` takes ran slower than the per-element kernel at small batches
    and faster at large ones: the launcher runs the per-element kernel up to
    `rounds` rounds of it -- as many times the elements, faces for a face
    kernel, of the blocks the device holds of it at once -- and the form
    past them (`Options.form_dispatch`, `dispatch_choice`).  In rounds, not
    in elements: a launch lasts as many turns as its grid takes over the
    batch, so the per-element kernel's time steps there, the form is the
    shorter launch from one of those steps on, and a device with fewer
    multiprocessors reaches the step at fewer elements.  `rounds` 0: the
    form at every batch, and no second kernel.

    `signature` as `FORM_CHOICES` keys a section (`slot_signature`), None
    for any value of a part of it.  Besides, where the row states them: the
    section's columns (`columns`, `FEW` or `MANY` of `output_columns`), the
    most rows of its output (`rows`), and that the form writes whole lines
    (`lines`, `FormChoice`).  Always: its element type, the
    architectures by prefix, and the form `auto` took (`plan_form`).  `why`:
    the kernels measured, and what the row's rounds cost them
    (`DISPATCH_CHOICES`).  A section only the lanes forms take on NVIDIA has
    its rounds from its own table (`LANES_ONLY_CHOICES`)."""
    signature: Signature
    dtypes: Tuple[Datatype, ...]
    archs: Tuple[str, ...]
    form: str
    rounds: int
    why: str
    columns: Optional[Tuple[int, int]] = None
    rows: Optional[int] = None
    lines: bool = False

    #: The table's name in the kernel's comment.
    table: ClassVar[str] = 'DISPATCH_CHOICES'


#: Where `Options.form_dispatch` builds the per-element kernel beside the
#: multi-element form `auto` takes, and up to how many rounds of it the
#: launcher runs it: the first row that matches (`dispatch_choice`); nowhere
#: else.  Measured on GB200 (Horizon 157743 to 157745 and 157788) and on GH200
#: (Vista 1273231, 1273343), under programmatic launch, SeisSol's kernels
#: elastic, acoustic and viscoelastic, F32 and F64 -- its master's volume,
#: derivative and fluxes at o4 to o8, the nodal branch's at o2 to o8 --, handed
#: over as SeisSol hands them over.  The per-element kernel the dispatch builds
#: (`generator.ELEMENT_OPTIONS`) and the form, launches one after another by
#: the wall clock -- an event resolves 2 us on GB200, as long as the shortest
#: launch lasts --, on GB200 from 512 to 262144 elements, each launch on
#: elements no cache holds, on GH200 from 256 to 131072, the smallest launches
#: on elements the L2 cache held.  A round is 1216 elements for the largest
#: kernels on GB200, 1056 on GH200, and ten times as many and more for the
#: smallest.
#:
#: Each `why` says what the row leaves: the dispatch's time over the faster
#: form's at each batch, the geometric mean of a kernel's batches, from the
#: least to the most of the kernels the row covers, and the form's alone, or a
#: round's where the row has none.  Over the 451 kernels measured on GB200 the
#: rows and the forms' (`FORM_CHOICES`, `LANES_ONLY_CHOICES`) leave 1.008 on
#: the mean, the slot form at every batch 1.082, behind one round 1.086, the
#: per-element kernel alone 1.383 and the best rounds of each 1.001.
#:
#: GH200's kernels were measured again on elements no cache holds, with one
#: launch at a time, two and three at once, weighed .5, .3 and .2 -- SeisSol
#: hands over the kernels of a step that do not wait for one another at the
#: same time --, and what the form writes in whole lines (`slot_lines`) so
#: (Vista 1273916, 1273951 and 1274544): over 436 of them the rows leave
#: 1.010, the slot form at every batch 1.174, behind one round 1.129, the
#: per-element kernel alone 1.194 and the best rounds of each 1.005.  Not among
#: them were the elastic neighboringFlux in two factors at o6, the acoustic
#: fluxes of one face at o7 and plConvertToModal without a mask, whose rows
#: state the first measurement's numbers.
#:
#: The crossing came down since a measurement before these (Horizon 151954,
#: Vista 1263411), for a flux of one face from eight rounds to two and less on
#: GB200: with a second function of more blocks (`ceiling`), blocks of one warp
#: (`SLOT_WARPS_ARCH`), the order of the products (`reassociate.fewest`) and on
#: GB200 32 bytes an access (`Options.slot_access`).  On GH200 most fluxes of
#: one face stay per element from o6 on, in F64 from o4 on: since the kernels
#: address their accesses by the lane (`HINTED_ACCESS_IS_ASM`) the per-element
#: one takes 0.92 to 0.95 of the time, and GB200's rows are older than that.
#: Nothing else a section says parts them further: the crossing follows the
#: time of a round of the per-element kernel against the form's first, and an
#: estimate of the two from the work and the memory missed them by more than
#: half.
DISPATCH_CHOICES: Tuple[DispatchChoice, ...] = (
    # -- GB200 (Horizon 157743-157745, 157788)
    # The derivative, an order a phase, and the plasticity's conversion to
    # nodal values, one operator product, their columns held in registers.
    DispatchChoice((True, 0, 1, None, None), _F32_F64, ('sm_100',), 'slots', 0,
                   'plConvertToNodal at o3 on GB200: the form at every batch '
                   'leaves 1.00, a round of the per-element kernel 1.07-1.12',
                   rows=14),
    DispatchChoice((True, 0, 1, None, None), _F32_F64, ('sm_100',), 'slots', 1,
                   'plConvertToNodal at o4 on GB200: leaves 1.00-1.01, the '
                   'form alone 1.01-1.06', rows=24),
    DispatchChoice((True, 0, 1, None, None), _F32_F64, ('sm_100',), 'slots', 2,
                   'plConvertToNodal at o5 and o6 on GB200: leaves 1.00-1.03, '
                   'the form alone 1.07-1.30'),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the elastic derivative at o4 to o8 on GB200: the form at '
                   'every batch leaves 1.00-1.01, a round of the per-element '
                   'kernel 1.00-1.16', columns=MANY),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the acoustic derivative at o4 and o5 on GB200: the form at '
                   'every batch leaves 1.00, a round of the per-element kernel '
                   '1.04-1.07', rows=35),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'the acoustic derivative at o6 to o8 on GB200: leaves '
                   '1.00-1.01, the form alone 1.00-1.18'),
    # The volume, elastic; the others take the last row.
    DispatchChoice((False, 3, 3, None, None), (Datatype.F64,), ('sm_100',),
                   'slots', 0,
                   'the elastic volume at o4 and o5 in F64 on GB200: the form '
                   'at every batch leaves 1.00-1.01, a round of the '
                   'per-element kernel 1.00-1.02', columns=MANY, rows=35),
    DispatchChoice((False, 3, 3, None, None), (Datatype.F32,), ('sm_100',),
                   'slots', 0,
                   'the elastic volume at o4 to o6 in F32 on GB200: the form '
                   'at every batch leaves 1.00, a round of the per-element '
                   'kernel 1.03-1.10', columns=MANY, rows=56),
    # localFluxAll, its matrices premultiplied (four operator products) and in
    # two factors (eight).
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'localFluxAll at o4 and o5 on GB200: the form at every '
                   'batch leaves 1.00, a round of the per-element kernel '
                   '1.00-1.12', rows=35),
    DispatchChoice((False, 4, 8, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'localFluxAll in two factors at o6 on GB200: the form at '
                   'every batch leaves 1.00, a round of the per-element kernel '
                   '1.02-1.05', rows=56),
    DispatchChoice((False, 4, 8, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'localFluxAll in two factors at o7 and o8 on GB200: leaves '
                   '1.00-1.02, the form alone 1.04-1.28'),
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'localFluxAll premultiplied at o6 on GB200: leaves '
                   '1.00-1.04, the form alone 1.00-1.12', rows=56),
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 2,
                   'the acoustic localFluxAll premultiplied at o7 and o8 on '
                   'GB200: leaves 1.00-1.01, the form alone 1.18-1.44',
                   columns=FEW),
    # The fluxes of one face: nodalFlux, and neighboringFlux premultiplied
    # (one operator product) and in two factors.
    DispatchChoice((False, 1, 1, None, False), (Datatype.F32,), ('sm_100',),
                   'slots', 0,
                   'nodalFlux at o2 to o4 in F32 on GB200, and neighboringFlux '
                   'premultiplied at o4: the form at every batch leaves '
                   '1.00-1.07, 1.01 on the mean, a round of the per-element '
                   'kernel 1.00-1.24, 1.08 on the mean', rows=20),
    DispatchChoice((False, 1, 1, None, False), (Datatype.F64,), ('sm_100',),
                   'slots', 0,
                   'nodalFlux at o2 in F64 on GB200: the form at every batch '
                   'leaves 1.00, a round of the per-element kernel 1.16-1.21',
                   rows=4),
    # In factors, the element mixed on the face (`reassociate.fewest`).
    DispatchChoice((False, 1, 3, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the viscoelastic neighborFluxExt on GB200: the form at '
                   'every batch leaves 1.00, a round of the per-element kernel '
                   '1.01-1.20'),
    DispatchChoice((False, 1, 2, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the viscoelastic localFluxExt on GB200: the form at every '
                   'batch leaves 1.00-1.03, a round of the per-element kernel '
                   '1.00-1.25', columns=MORE),
    DispatchChoice((False, 1, 2, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'neighboringFlux in two factors at o4 and o5 on GB200: the '
                   'form at every batch leaves 1.00-1.02, a round of the '
                   'per-element kernel 1.00-1.18', rows=35),
    DispatchChoice((False, 1, 2, 120, False), (Datatype.F64,), ('sm_100',),
                   'slots', 2,
                   'the acoustic neighboringFlux in two factors at o8 in F64 '
                   'on GB200: leaves 1.00-1.13, 1.03 on the mean, the form '
                   'alone 1.14-1.34'),
    DispatchChoice((False, 1, 2, None, False), (Datatype.F32,), ('sm_100',),
                   'slots', 0,
                   'the elastic neighboringFlux in two factors at o6 to o8 in '
                   'F32 on GB200: the form at every batch leaves 1.00-1.05, a '
                   'round of the per-element kernel 1.00-1.10', columns=MANY),
    DispatchChoice((False, 1, 2, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'neighboringFlux in two factors at o6 to o8 on GB200, in '
                   'F64 and acoustic: leaves 1.00-1.06, the form alone '
                   '1.00-1.10'),
    DispatchChoice((False, 1, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'nodalFlux and neighboringFlux premultiplied up to o5 on '
                   'GB200: leaves 1.00-1.08, 1.02 on the mean, the form alone '
                   '1.00-1.24', rows=35),
    DispatchChoice((False, 1, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 2,
                   'nodalFlux and neighboringFlux premultiplied at o6 to o8 '
                   'on GB200: leaves 1.00-1.05, 1.01 on the mean, the form '
                   'alone 1.05-1.51'),
    # Any other kernel.
    DispatchChoice((None, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'the acoustic volume at o4 to o8 on GB200, the elastic one '
                   'at o6 to o8 in F64 and at o7 and o8 in F32, and the '
                   'elastic localFluxAll premultiplied at o7 and o8: leaves '
                   '1.00-1.06, the form alone 1.00-1.28'),
    # -- GH200 (Vista 1273231, 1273343)
    # The derivative, an order a phase, and the plasticity's conversion to
    # nodal values, one operator product, their columns held in registers.
    DispatchChoice((True, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
                   0, 'plConvertToNodal at o3 on GH200: the form at every '
                      'batch leaves 1.00-1.02, a round of the per-element '
                      'kernel 1.04-1.05', rows=20, lines=True),
    DispatchChoice((True, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
                   1, 'plConvertToNodal at o4 and o5 on GH200, and at o6 in '
                      'F32: leaves 1.00-1.01, the form alone 1.01-1.29, the '
                      'per-element kernel alone 1.07-1.19', lines=True),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'the elastic derivative at o3 to o8 on GH200: the form at '
                   'every batch leaves 1.00-1.06, 1.01 on the mean, a round '
                   'of the per-element kernel 1.04-1.26', columns=MANY),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'the acoustic derivative at o4 and o5 on GH200: the form '
                   'at every batch leaves 1.02-1.04, a round of the '
                   'per-element kernel 1.05', rows=35),
    DispatchChoice((False, 3, 3, None, None), (Datatype.F32,), ('sm_90',),
                   'slots', 0,
                   'the elastic volume at o3 to o6 in F32 on GH200: the form '
                   'at every batch leaves 1.00, a round of the per-element '
                   'kernel 1.02-1.17', columns=MANY, rows=56),
    DispatchChoice((False, 3, 3, None, None), _F32_F64, ('sm_90',), 'slots',
                   0, 'the volume at o3 to o5 in F64 on GH200, and the '
                      'acoustic one at o4 and o5: the form at every batch '
                      'leaves 1.00-1.11, 1.02 on the mean, a round of the '
                      'per-element kernel 1.00-1.07', rows=35),
    # localFluxAll, its matrices premultiplied (four operator products) and in
    # two factors (eight).
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'localFluxAll at o3 to o5 on GH200: the form at every '
                   'batch leaves 1.00-1.12, 1.01 on the mean, a round of the '
                   'per-element kernel 1.00-1.26, 1.11 on the mean', rows=35),
    DispatchChoice((False, 4, 8, None, False), _F32_F64, ('sm_90',), 'slots',
                   0,
                   'the elastic localFluxAll in two factors at o6 on GH200: '
                   'the form at every batch leaves 1.00, a round of the '
                   'per-element kernel 1.03-1.08, that kernel alone 1.42-1.60',
                   columns=MANY, rows=56),
    DispatchChoice((False, 4, None, 120, False), _F32_F64, ('sm_90',),
                   'slots', 2,
                   'the acoustic localFluxAll at o8 on GH200: leaves 1.01, '
                   'the form alone 1.42-1.62, a round of the per-element '
                   'kernel 1.02-1.03',
                   columns=FEW),
    # The fluxes of one face, where `FORM_CHOICES` leaves them the form.
    DispatchChoice((False, 1, 2, 56, False), (Datatype.F32,), ('sm_90',),
                   'slots', 4,
                   'the elastic neighboringFlux in two factors at o6 in F32 '
                   'on GH200: leaves 1.01-1.06, a round of the per-element '
                   'kernel 1.02-1.13, that kernel alone 1.00-1.10',
                   columns=NINE),
    DispatchChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_90',),
                   'slots', 12,
                   'the acoustic fluxes of one face at o7 in F32 on GH200, '
                   'nodalFlux and neighboringFlux premultiplied: leaves '
                   '1.00-1.03, a round of the per-element kernel 1.00-1.07, '
                   'the form alone 1.24-1.43, the per-element kernel alone '
                   '1.00-1.28',
                   columns=FEW),
    DispatchChoice((False, 1, None, None, False), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'the other fluxes of one face at o2 to o5 in F32 on GH200, '
                   'and in F64 at o2 and o3: the form at every batch leaves '
                   '1.00-1.08, 1.02 on the mean, a round of the per-element '
                   'kernel 1.00-1.26, 1.08 on the mean'),
    # plConvertToModal, the plasticity's conversion back, where its launch
    # takes no mask of the elements (Vista 1271265): with one, as SeisSol
    # launches it, it stays per element.
    DispatchChoice((False, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
                   0, 'plConvertToModal at o3 and o4 on GH200: the form at '
                      'every batch leaves 1.00, a round of the per-element '
                      'kernel 1.06-1.20',
                   rows=20),
    # Any other kernel.
    DispatchChoice((None, None, None, None, None), _F32_F64, ('sm_90',),
                   'slots', 1,
                   'the volume and localFluxAll at o6 to o8 on GH200, the '
                   'acoustic derivative from o6 on, and plConvertToModal at '
                   'o6: leaves 1.00-1.08, 1.02 on the mean, the form alone '
                   '1.00-1.36'),
)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What only a whole kernel shows: the cases, SeisSol's, the snapshots
(`tests/kernels`)."""

from pathlib import Path

from .edits import sub
from .files import (ALLOC, BARRIERS, BATCHLOOP, EPILOGUE, GEN, ME_GROUP,
                    ME_SECTION, MLB, OPERATOR_COPIES, STORE, WRAP)

GROUPS = {
    # What a file under `snapshots/` shows of a kernel.
    'shown': ('tests/kernels/test_snapshots.py', [
        ('a value shown with its number',
         sub(Path('tests/harness/shown.py'),
             "    text = _VALUE.sub(r'\\1', text)\n", '', 1)),
        ('a register shown with its number',
         sub(Path('tests/harness/shown.py'),
             '    text = _numbered(text, _BUFFER, '
             'lambda m: (m.group(2), m.group(3)))\n', '', 1)),
        ('one more line taken for a repetition',
         sub(Path('tests/harness/shown.py'),
             '            at += (more + 1) * length\n',
             '            at += (more + 1) * length + 1\n', 1)),
        ('lines of another shape taken for a repetition',
         sub(Path('tests/harness/shown.py'),
             "    return _NUMBER.sub('#', line)\n",
             "    return re.sub(r'\\w+', '#', line)\n", 1)),
        ('a second function taken for the first',
         sub(Path('tests/harness/shown.py'),
             '               and lines[start - 1 - same] == '
             'lines[end - 1 - same]):\n',
             '               ):\n', 1)),
    ]),

    # The contract on `Tensor.data`, and two test patterns a refactor can make
    # stale without anything failing loudly enough.
    'data': ('tests/kernels/test_regressions.py', [
        ('a list handed to Tensor.data',
         sub(Path('src/tensorforge/plan/descriptions.py'),
             'data=(np.array(alpha, dtype=float)',
             'data=([alpha]', 1)),
        ('the shape check dropped',
         sub(Path('src/tensorforge/common/matrix/tensor.py'),
             '            if self.data.shape != self.shape:',
             '            if False:', 1)),
        ('the type check dropped',
         sub(Path('src/tensorforge/common/matrix/tensor.py'),
             '            if not isinstance(self.data, np.ndarray):',
             '            if False:', 1)),
    ]),

    # SeisSol's padding poisoned on the oracle (tests/kernels/test_poisoned_padding.py):
    # the slot form's write-back of a tile it straddles.
    'padding': ('tests/kernels/test_poisoned_padding.py -n 6', [
        ("the slot form's straddled tile written back with zeros",
         sub(ME_SECTION, "                              else back(old[i]) if part is None\n",
             "                              else None if part is None\n", 1)),
    ]),

    # `auto` takes a section that reads an element's tensor, then adds into it, as the section of its signature
    # (`AUTO_READ_THEN_ADDED`): the nodal branch's predictor, as its GPU builds hand it over (its stars sparse), in the
    # derivative's forms, its comment saying so -- and what keeps the branch's other predictors per element under it,
    # poroelastic's read of `dQ(1)` where nothing wrote it and the fused viscoelastic one's mixing of `Q`'s anelastic
    # columns (R1; the nodal study's admission plan).
    'readauto': ('tests/kernels/test_nodal_predictor.py -n 4', [
        ("`auto` declining a section that reads a tensor, then adds into it",
         sub(ME_GROUP, "AUTO_READ_THEN_ADDED = True\n", "AUTO_READ_THEN_ADDED = False\n", 1)),
        ("`auto`'s comment silent on the tensor read, then added into",
         sub(ME_GROUP, "    if group is not None and added is not None:\n", "    if False:\n", 1)),
        ("`auto`'s comment on the add for every section it takes",
         sub(ME_GROUP, "    if group is not None and added is not None:\n", "    if group is not None:\n", 1)),
        ("the predictor's stars counted dense: the rows of the derivative with dense stars",
         sub(ME_GROUP, "    sparse = any(not p.other.tensor.is_dense() for p in products\n"
                       "                 if p.kind is Kind.MIXING)\n",
             "    sparse = False\n", 1)),
        ("the fused viscoelastic predictor's mixing of other columns than the output's taken by the slot form",
         sub(ME_GROUP, "                if p.depth[0] != first or p.depth[1] > last:\n", "                if False:\n", 1)),
        ("the poroelastic predictor's read of dQ(1) where nothing wrote it taken",
         sub(ME_GROUP, "            if not _within(spans_of[id(t)], _window(sub)):\n", "            if False:\n", 1)),
    ]),

    # What `classify` takes of the nodal branch's corrector (R2b, R3): scaled copies into intermediates, its jump of a
    # face's two traces, values the lanes forms compute and no chained copies; an operator stored sparse that carries
    # its numbers, the reflection that brings the neighbour's trace into the cell's parametrisation; and what it
    # still refuses there (the nodal study's admission plan).  Each mutant has a test of its own: a variant of the
    # captured corrector the others leave alone (`test_nodal_corrector.VARIANTS`).
    'nodaladmit': ('tests/kernels/test_nodal_corrector.py -n 4', [
        ("copies into an intermediate refused",
         sub(ME_GROUP, "                if not t.is_tmp and _addressed(t) is not None:\n",
             "                if t.is_tmp or _addressed(t) is not None:\n", 1)),
        ("an intermediate copied into an element's tensor taken",
         sub(ME_GROUP, "        if why:\n            return [], refused + why\n", "", 1)),
        ("an operator stored sparse taken without its numbers",
         sub(ME_GROUP, "        walked = (first if kind is Kind.OPERATOR\n"
                       "                  and first.tensor.has_values() else None)\n",
             "        walked = first if kind is Kind.OPERATOR else None\n", 1)),
        ("the reflection stored sparse refused",
         sub(ME_GROUP, "            if sub is walked:\n                continue\n",
             "            if False:\n                continue\n", 1)),
        ("a copy into an intermediate a chained section's copy",
         sub(ME_GROUP, '            s.kind is Kind.SCALE and not s.dest.is_tmp\n',
             '            s.kind is Kind.SCALE\n', 1)),
    ]),

    # The corrector in the forms (R3, R4): the warp form and the tiles leave copies into intermediates and operators
    # stored sparse to the lanes forms (`lanes_only`); the slot form holds a column of an intermediate a copy computes
    # for the shuffles, not of one an operator step does, and copies the output's columns and no mixing step's rows
    # (`copy_refusal`); the cones add a step onto the value it accumulates into (`Cones.prior`) and walk an operator
    # step's value into the copy that takes it alone (`walks_into`); the estimate counts the held rows
    # (`mixed_rows`); the walk holds the column while the product or the output's mixing runs (`_LaneTrip.hold`),
    # copies scaled, reads an operator stored sparse at its entry where it reads memory; a phase that reads another's
    # intermediate refused (`phase_refusal`).  And `auto`'s picks of such sections: no row of FORM_CHOICES naming one on
    # NVIDIA, but those of their own table (`LANES_ONLY_CHOICES`), by kind, architecture, element type, rows and
    # columns; the other tables' sections as before.  Each mutant has a test of its own.
    'nodalslots': ('tests/kernels/test_nodal_corrector.py tests/kernels/test_nodal_corrector_oracle.py -n 4', [
        *[(name, sub(ME_GROUP, f"    LanesOnlyChoice('copied', 'sm_90', (Datatype.{dtype},), (1, {most}), 0,\n",
                     f"    LanesOnlyChoice('copied', 'sm_90', (Datatype.{dtype},), (1, {rows}), 0,\n", 1))
          for name, dtype, most, rows in (
              ("the Taylor expansion at o5 in F32 without whole lines in the slot form", 'F32', 20, 35),
              ("the Taylor expansion at o4 in F32 without whole lines per element", 'F32', 20, 10),
              ("the Taylor expansion at o7 in F32 on GH200 per element", 'F32', 84, 56),
              ("the Taylor expansion at o7 in F64 on GH200 in the slot form", 'F64', 56, 84),
              ("the Taylor expansion at o4 in F64 without whole lines in the slot form", 'F64', 10, 20))],
        *[(name, sub(ME_GROUP, f"    LanesOnlyChoice('added', 'sm_90', (Datatype.{dtype},), (1, {most}), {rounds},\n",
                     f"    LanesOnlyChoice('added', 'sm_90', (Datatype.{dtype},), (1, {rows}), {behind},\n", 1))
          for name, dtype, most, rounds, rows, behind in (
              ("the elastic predictor at o8 in F32 on GH200 per element", 'F32', 120, 0, 84, 0),
              ("the elastic predictor in F64 on GH200 behind a round", 'F64', 84, 0, 84, 1),
              ("the acoustic predictor at o8 in F32 on GH200 in the slot form", 'F32', 84, 1, 120, 1),
              ("the acoustic predictor in F64 on GH200 at every batch", 'F64', 56, 1, 56, 0),
              ("the acoustic predictor at o7 in F64 on GH200 in the slot form", 'F64', 56, 1, 84, 1))],
        ("the warp form and the tile taking a copy into an intermediate",
         sub(ME_GROUP, "        if p.kind is Kind.SCALE and p.dest.tensor.is_tmp:\n"
                       "            return (f'{p.dest.tensor.alias} (+)= {p.first.tensor.alias}, a '\n",
             "        if False:\n"
             "            return (f'{p.dest.tensor.alias} (+)= {p.first.tensor.alias}, a '\n", 1)),
        ("the warp form and the tile taking an operator stored sparse",
         sub(ME_GROUP, "        if p.kind is Kind.OPERATOR and not p.first.tensor.is_dense():\n",
             "        if False:\n", 1)),
        ("the slot form refusing an operator step's intermediate",
         sub(ME_GROUP, "                    if source is None or source.kind is Kind.MIXING:\n",
             "                    if source is None or source.kind is not Kind.SCALE:\n", 1)),
        ("a copy of a mixing step's value taken",
         sub(ME_GROUP, "        if source is not None and source.kind is Kind.MIXING:\n"
                       "            return (f'{p.dest.tensor.alias} copies {p.first.tensor.alias}, '\n",
             "        if False:\n"
             "            return (f'{p.dest.tensor.alias} copies {p.first.tensor.alias}, '\n", 1)),
        ("an add into an intermediate onto nothing",
         sub(ME_GROUP, "                self.priors[id(step)] = last[id(step.dest)]\n", "                pass\n", 1)),
        ("the reflected trace held beside the jump it is added to",
         sub(ME_GROUP, "        return (step.kind is Kind.SCALE and product.second is None\n",
             "        return (False and product.second is None\n", 1)),
        ("a scaled add walked into the jump unscaled",
         sub(ME_GROUP, "        return (step.kind is Kind.SCALE and product.second is None\n",
             "        return (step.kind is Kind.SCALE\n", 1)),
        ("the jump not held for the shuffles of the product that reads its flux",
         sub(ME_SECTION, "            kept = self.hold(self.cones.source(p))\n", "            kept = []\n", 1)),
        ("the held rows left out of the estimate",
         sub(ME_GROUP, "    held += cones.mixed_rows()\n", "    held += 0\n", 1)),
        ("an operator stored sparse read from memory as a box",
         sub(ME_SECTION, "                  else int(tensor.linear_index((row, k))))\n",
             "                  else _address(b, tensor, row, k))\n", 1)),
        ("a scaled copy's factor left out",
         sub(ME_SECTION, "            scale = None if p.second is None else _scalar(self, p.second)\n",
             "            scale = None\n", 1)),
        ("the jump not held for the output's own mixing",
         sub(ME_SECTION, "    kept = trip.hold(step)\n", "    kept = []\n", 1)),
        ("a phase reading another's intermediate taken",
         sub(ME_GROUP, "            if tensor.is_tmp and cones.source(p) is None:\n", "            if False:\n", 1)),
        ("the lanes form refusing a copy for numbers it carries none of",
         sub(ME_GROUP, "            if p.kind is Kind.SCALE:\n                continue\n"
                       "            tensor = p.first.tensor\n",
             "            if False:\n                continue\n"
             "            tensor = p.first.tensor\n", 1)),
        ("the least rows of a row not read",
         sub(ME_GROUP, "                 and row.rows[0] <= rows <= row.rows[1]\n",
             "                 and rows <= row.rows[1]\n", 1)),
        ("a row's most rows left out",
         sub(ME_GROUP, "                 and row.rows[0] <= rows <= row.rows[1]\n",
             "                 and row.rows[0] <= rows < row.rows[1]\n", 1)),
        ("the kind of a section not read",
         sub(ME_GROUP, "                 if row.kind == kind and arch.startswith(row.arch)\n",
             "                 if arch.startswith(row.arch)\n", 1)),
        ("the element type of a row not read",
         sub(ME_GROUP, "                 and dtype in row.dtypes and (lines or not row.lines)\n",
             "                 and (lines or not row.lines)\n", 1)),
        ("FORM_CHOICES naming such a section: localFluxAll's row takes the corrector at o6 in F64",
         sub(ME_GROUP, "    if lanes_only_nvidia(section, context):\n        return None\n",
             "    if False:\n        return None\n", 1)),
        ("every NVIDIA section taken for one only the lanes forms take, the table's own too",
         sub(ME_GROUP, "    return lanes_only(section) is not None\n", "    return True\n", 1)),
        ("the Taylor expansion taken for a section that mixes an intermediate",
         sub(ME_GROUP, "    return any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n",
             "    return True or any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n", 1)),
        ("the corrector taken for a section that mixes none",
         sub(ME_GROUP, "    return any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n",
             "    return False and any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n", 1)),
        ("the columns of a row not read: the elastic corrector at o8 in the slot form",
         sub(ME_GROUP, "                 and (row.columns is None\n"
                       "                      or row.columns[0] <= columns <= row.columns[1])), None)\n",
             "                 ), None)\n", 1)),
        ("the numbers of a row's operators not read: o8's corrector of a run by the row of one with few",
         sub(ME_GROUP, "                 and (row.numbers is None or numbers <= row.numbers)\n", "", 1)),
        ("one number fewer than a row's most",
         sub(ME_GROUP, "                 and (row.numbers is None or numbers <= row.numbers)\n",
             "                 and (row.numbers is None or numbers < row.numbers)\n", 1)),
        ("the Taylor expansion on GH200 in the slot form, where GB200 won",
         sub(ME_GROUP, "                 if row.kind == kind and arch.startswith(row.arch)\n",
             "                 if row.kind == kind\n", 1)),
    ]),

    # The Bernstein basis' predictor in the slot form (R5b): a chained section's phases by data flow
    # (`GroupSection.phases`, `_feeding`) -- the volume's Horner sums wait for the phase into `Q` that reads them, a
    # step left out that would read a later value keeps its run whole, an assignment ends what fed it; the copy after
    # the raise (`_raised_first`) where a section reads an element's tensor and then adds into it; `auto` where GB200
    # measured it (`LANES_ONLY_CHOICES`) and the batch it dispatches below.  Each mutant has a test of its own.
    'bernpred': ('tests/kernels/test_bernstein_predictor.py -n 4', [
        ("a run's phase kept whole, as `_steps` closed it",
         sub(ME_GROUP, "                mine = _feeding(run)\n", "                mine = {id(s) for s in run}\n", 1)),
        ("a step left out that reads a later value of an intermediate",
         sub(ME_GROUP, "        if any(id(later.dest) in reads for later in run[i + 1:]\n"
                       "               if id(later) in needed):\n",
             "        if False:\n", 1)),
        ("an assignment not ending what the steps before it fed",
         sub(ME_GROUP, "        if step.assigns:\n            wanted.discard(id(step.dest))\n",
             "        if False:\n            wanted.discard(id(step.dest))\n", 1)),
        ("the copy left ahead of the raise",
         sub(ME_GROUP, "    if updated:\n        products = _raised_first(products)\n",
             "    if False:\n        products = _raised_first(products)\n", 1)),
        ("the copy moved after the raise, the add flags not with it",
         sub(ME_GROUP, "        out[n] = dataclasses.replace(raised, add=False)\n"
                       "        out[n + 1] = dataclasses.replace(copied, add=True)\n",
             "        out[n] = raised\n        out[n + 1] = copied\n", 1)),
        ("the copy after the raise in every section, the Taylor expansion's too",
         sub(ME_GROUP, "    if updated:\n        products = _raised_first(products)\n",
             "    if True:\n        products = _raised_first(products)\n", 1)),
        ("the predictor's rule on every architecture",
         sub(ME_GROUP, "    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 1,\n",
             "    LanesOnlyChoice('added', '', (Datatype.F32,), (56, 120), 1,\n", 1)),
        ("the elastic predictor at o6 in F64 by the acoustic one's row",
         sub(ME_GROUP, "    LanesOnlyChoice('added', 'sm_100', (Datatype.F64,), (56, 84), 0,\n",
             "    LanesOnlyChoice('added', 'sm_100', (Datatype.F64,), (84, 84), 0,\n", 1)),
        ("the predictor taken for a section that mixes none and adds into nothing",
         sub(ME_GROUP, "    if read_then_added(section) is not None:\n", "    if False:\n", 1)),
        ("the predictor's rounds doubled",
         sub(ME_GROUP, "    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 1,\n",
             "    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 2,\n", 1)),
    ]),
}

#: The cases' inputs and references, which only a machine with a GPU would
#: otherwise notice, and the oracle run that holds the kernels to them.
GROUPS['casereferences'] = (
    'tests/kernels/test_case_references.py tests/kernels/test_kernels.py -n 4', [
        ("a case's inputs drawn from a hash salted anew in every process",
         sub(Path('tests/harness/runner.py'),
             '    digest = hashlib.sha256(f"{name}\\0{arch}".encode()).digest()\n'
             '    return int.from_bytes(digest[:4], "little")\n',
             '    return abs(hash((name, arch))) & 0xFFFFFFFF\n', 1)),
        ('an operand transposed by `target` and by `permute`',
         sub(Path('tests/harness/runner.py'),
             'permute=[list(range(len(t))) for t in d.target]',
             'permute=d.permute', 1)),
        ('a vector the batch shares read as one of each element',
         sub(Path('tests/cases/lead_window_spans_two_blocks.py'),
             '"bij,k->bijk", inputs["A"], inputs["v"][0]',
             '"bij,bk->bijk", inputs["A"], inputs["v"].reshape(BATCH, -1)', 1)),
        ('a destination added to looked for among the inputs',
         sub(Path('tests/cases/lead_window_spans_two_blocks.py'),
             'np.array(dest_in, copy=True)', 'np.array(inputs["D"])', 1)),
        ('any result taken for the reference',
         sub(Path('tests/harness/runner.py'),
             '    return RunResult(ok, ', '    return RunResult(True, ', 1)),
        ('one element of the batch run on the oracle',
         sub(Path('tests/harness/oracle.py'),
             'elements=batch', 'elements=1', 1)),
    ])

#: And what it finds: defects that leave the code compiling and the numbers
#: of SeisSol's kernels wrong.  A few quick kernels of the ones in every run.
NO_ZEROS = ('the zeros of an assignment not written',
            sub(STORE, '    if src_bbox.rank() == 0:\n'
                       '      return\n'
                       '    gaps = [', '    return\n    gaps = [', 1))
GROUPS['seissolnumbers'] = (' '.join(
    'tests/kernels/test_seissol_numbers.py::test_a_kernel_computes_what_its_'
    f'description_says[{kernel}]' for kernel in (
        'acoustic-linearck-o3-s-gpu_volume-default',
        'acoustic-linearck-o6-d-gpu_derivativeTaylorExpansion-default',
        'elastic-linearck-o5-d-gpu_volume-slots',
        'poroelastic-stp-o3-d-gpu_localFluxAll-default',
        'seissol63/oneapi/viscoelastic-3-d-s1-gpu_volumeExt-default',
        'viscoacoustic-linearck-o5-d-gpu_localFluxAll-default')) + ' -n 4', [
    NO_ZEROS,
    ('two buffers of a multiplication in the same bytes',
     sub(ALLOC, '        taken = sorted((placed[n], placed[n] + by_bit[n].size)',
         '        taken = sorted((placed[n], placed[n]) ', 1)),
    ('what an operand holds for the next element read from this one',
     sub(WRAP, '        tail_copy.given(l.k, l.next)\n',
         '        tail_copy.given(l.k, l.k)\n', 1)),
    ('the first operand of a merged run taken in another order',
     sub(Path('src/tensorforge/generators/rolling.py'),
         '        variants.append(Variant(stand_in, tuple(column)))\n',
         '        variants.append(Variant(stand_in, tuple(\n'
         '            column if index else reversed(column))))\n', 1)),
    ('a read of what another lane wrote not waited for',
     sub(BARRIERS, '            for hit in hits:\n                needed = True',
         '            for hit in ():\n                needed = True', 1)),
    ('an entry of another lane read from the lane itself in the slot form',
     sub(ME_SECTION,
         '                    self.brought(tensor, row, -1), '
         'self.source(term),\n',
         '                    self.brought(tensor, row, -1), self.lane,\n', 1)),
])

#: The form with several elements to a multiplication by itself: a build of it
#: goes on to a second group of them.
GROUPS['seissolgroups'] = (
    'tests/kernels/test_seissol_numbers.py::test_a_kernel_computes_what_its_'
    'description_says[elastic-linearck-o5-d-gpu_volume-slots]', [
    ('a later group\'s elements taken for the block\'s first',
     sub(BATCHLOOP,
         "        raw = f'{self._group_batch()} + {self._lane()}'\n",
         "        raw = f'{self._group_start()} + {self._lane()}'\n", 1)),
])

#: The same asked of every kernel (`--seissol`), here of one configuration.
GROUPS['seissolall'] = (
    'tests/kernels/test_seissol_numbers.py --seissol -m not(gpu) -n 4 '
    '-k viscoacoustic-linearckanelastic-o3-d', [NO_ZEROS])

#: And on a device, for what the oracle does not see: the launch, the
#: compiler and the header.  Without a GPU the tests skip, and the mutants
#: survive.
GROUPS['seissoldevice'] = (
    'tests/kernels/test_seissol_numbers.py -m gpu -k gpu_volume', [
        NO_ZEROS,
        ('shared memory for half of the block',
         sub(GEN, "      writer(f'config.sharedMemBytes = {shmemsize};')\n",
             "      writer(f'config.sharedMemBytes = {shmemsize} / 2;')\n", 1)),
    ])

#: A sum an intermediate gathers and the cell takes once (the nodal branch's
#: corrector, its four faces): products into the cell, summed before the
#: value it held in every form, and what is no such sum refused with what is
#: in the way; and the reason in the comment of a kernel built per element.
GROUPS['gathered'] = (
    ' '.join(f'tests/kernels/test_nodal_corrector.py::{t}' for t in (
        'test_a_sum_the_cell_takes_once_is_the_same_section',
        'test_a_sum_the_cell_is_assigned_assigns_it',
        'test_what_is_no_sum_the_cell_takes_once',
        'test_a_refusal_behind_a_sum_names_the_operation_handed_over',
        'test_a_kernel_built_per_element_says_why'))
    + ' tests/kernels/test_nodal_corrector_oracle.py::'
      'test_the_cell_takes_a_sum_whole -n 4', [
        ('the copy taken for the sum of its products where it is scaled',
         sub(ME_GROUP, '        if copy.second is not None:\n'
                       "            why = 'the copy is scaled'\n        elif copy.shift:\n",
             '        if copy.shift:\n', 1)),
        ('a sum of products of two kinds taken',
         sub(ME_GROUP, '        elif (len({products[m].kind for m in members}) > 1\n'
                       '              or products[first].kind is Kind.SCALE):\n',
             '        elif False:\n', 1)),
        ('an intermediate something else reads taken for the sum alone',
         sub(ME_GROUP, '            if m != n and any(sub.tensor is held for sub in q.operands):\n',
             '            if False:\n', 1)),
        ('an intermediate added into behind the copy taken',
         sub(ME_GROUP, '            if m > n and q.dest.tensor is held:\n', '            if False:\n', 1)),
        ('the cell written between the sum and its copy',
         sub(ME_GROUP, '            if first <= m < n and (q.dest.tensor is dest or any(\n',
             '            if False and (q.dest.tensor is dest or any(\n', 1)),
        ('a copy of a part of the sum taken for all of it',
         sub(ME_GROUP, "        if not why and not all(\n"
                       "                _covers(window[axis], _range(products[m].dest, axis))\n",
             "        if False and not all(\n"
             "                _covers(window[axis], _range(products[m].dest, axis))\n", 1)),
        ('a part of the cell assigned for all of it',
         sub(ME_GROUP, '        if not why and not copy.add and not all(\n',
             '        if False and not all(\n', 1)),
        ('a sum of more than one step taken',
         sub(ME_GROUP, '        if len(steps) > 1:\n', '        if False:\n', 1)),
        ('a sum nothing begins taken from the first operation on',
         sub(ME_GROUP, "        if not begins:\n"
                       "            return [], f'{refused}nothing assigns it before'\n"
                       "        first = begins[-1]\n",
             '        first = begins[-1] if begins else 0\n', 1)),
        ("the sum's first product assigning the cell the sum is added to",
         sub(ME_GROUP, '            add=copy.add or m != first, when=copy.when) for m in members}\n',
             '            add=products[m].add, when=copy.when) for m in members}\n', 1)),
        ("the sum's first product added to the cell the sum is assigned to",
         sub(ME_GROUP, '            add=copy.add or m != first, when=copy.when) for m in members}\n',
             '            add=True, when=copy.when) for m in members}\n', 1)),
        ('the sum left in the section unmarked',
         sub(ME_GROUP, '    gathered = len(products) < len(read)\n', '    gathered = False\n', 1)),
        ("a refusal's operation counted without the copies",
         sub(ME_GROUP, "                return None, (f'operation {at[n]} adds into {t.alias}, '\n",
             "                return None, (f'operation {n} adds into {t.alias}, '\n", 1)),
        ("the lanes form's columns started from the cell's value",
         sub(ME_SECTION, '    late = trip.section.gathered and not steps[0].assigns\n', '    late = False\n', 1)),
        ("the lanes form adding the cell's value to a sum it is assigned",
         sub(ME_SECTION, '    late = trip.section.gathered and not steps[0].assigns\n',
             '    late = trip.section.gathered\n', 1)),
        ("the kernel's comment without the reason",
         sub(GEN, '    elif self._group_refusal:\n', '    elif False:\n', 1)),
        ('a reason written where the options ask for no layout',
         sub(ME_GROUP, "    if mode not in ('force', 'auto') and not asked:\n        return None, ''\n",
             "    if mode not in ('force', 'auto') and not asked:\n        return None, 'not asked for'\n", 1)),
    ])

# What some lanes read and the others have another value for, without a branch
# (`Options.split_predicated_load`): a run of rows of an operand stored by its
# nonzeros, an axis of it that is on the lanes as well, a reduction's last
# round and the products of a group of elements.
#: One entry of a matrix as the factor of a copy or a product.
GROUPS['ownnumber'] = (
    'tests/kernels/test_gradient_predictor.py tests/oracle/test_host_reference.py -n 4', [
    ('an entry of a matrix the batch shares taken for the element\'s own',
     sub(ME_GROUP, "            and _addressed(tensor) is None and "
                   "tensor.is_dense())\n",
         "            and tensor.is_dense())\n", 1)),
    ('an entry of a matrix stored by its entries taken for one in place',
     sub(ME_GROUP, "            and _addressed(tensor) is None and "
                   "tensor.is_dense())\n",
         "            and _addressed(tensor) is None)\n", 1)),
    ('a whole matrix taken for a number',
     sub(ME_GROUP, '    return (len(view.bbox.lower()) == 0 and tensor.bbox '
                   'is not None\n', '    return (tensor.bbox is not None\n', 1)),
    ('a number of another type taken',
     sub(ME_GROUP, '                             and scalar.tensor.datatype '
                   'is dtype)):\n', '                             )):\n', 1)),
    ('the first number of a matrix the description holds taken for any',
     sub(ME_GROUP, '    return float(values[at] if at and len(at) == '
                   'values.ndim\n', '    return float(values[at] if False\n',
         1)),
    ('an entry of the element\'s own read at the matrix\'s first',
     sub(ME_SECTION, '                _entry(tensor, at), type_=trip.fp,\n',
         '                0, type_=trip.fp,\n', 1)),
    ('an entry of a matrix\'s box looked for in its shape',
     sub(ME_SECTION, '    if not tensor.is_dense():\n'
                     '        return int(tensor.linear_index(tuple(index)))\n'
                     '    at, stride = 0, 1\n',
         '    if True:\n'
         '        return int(tensor.linear_index(tuple(index)))\n'
         '    at, stride = 0, 1\n', 1)),
    ('a box taken to start where the matrix does',
     sub(ME_SECTION, '        at += (int(i) - int(low)) * stride\n',
         '        at += int(i) * stride\n', 1)),
    ('two entries of one matrix read as one',
     sub(ME_SECTION, "        key = ('number', id(tensor), at)\n",
         "        key = ('number', id(tensor))\n", 1)),
    ('two products\' factors out of one matrix taken for one',
     sub(ME_SECTION, "        key = ('factor', id(product.scalar.tensor),\n"
                     "               *map(int, product.scalar.offset))\n",
         "        key = ('factor', id(product.scalar.tensor))\n", 1)),
    ('per element, a factor read at the matrix\'s first entry',
     sub(EPILOGUE, '                                [int(o) for o in '
                   'view.offset or ()], False)\n',
         '                                [], False)\n', 1)),
    ('per element, a factor staged like an operand',
     sub(MLB, '        len(symbol.obj.shape) == 0 or self._ops[i].bbox.rank() '
              '== 0)\n', '        len(symbol.obj.shape) == 0)\n', 1)),
    ('the reads ahead of a window asked of a factor',
     sub(OPERATOR_COPIES, '                    len(tensor.shape) and '
                          'len(window.lower())\n'
                          '                    and len(view.bbox.lower())):\n',
         '                    len(tensor.shape) and len(window.lower())):\n',
         1)),
    ('the reference taking the first entry',
     sub(Path('src/tensorforge/reference/descriptors.py'),
         '            scalar = scalar * (arr[at] if at and len(at) == '
         'arr.ndim\n', '            scalar = scalar * (arr[at] if False\n',
         1)),
])

#: The shuffles of a section whose products mix several operands, and its
#: intermediates computed a few rows at a time.
GROUPS['slotparts'] = (
    'tests/kernels/test_gradient_predictor.py tests/multi_element/test_slot_carry.py -n 4', [
    ('every operand\'s columns by whatever shuffle comes first',
     sub(ME_GROUP, '        if shuffles(other) < shuffles(tables):\n',
         '        if False:\n', 1)),
    ('the operands kept apart where that saves nothing',
     sub(ME_GROUP, '        if shuffles(other) < shuffles(tables):\n',
         '        if True:\n', 1)),
    ('a lane\'s column by the first shuffle it has left',
     sub(ME_GROUP, '                k = next((k for k in free if k in used), '
                   'free[0])\n', '                k = free[0]\n', 1)),
    ('the shuffles an operand shares with one before forgotten',
     sub(ME_GROUP, '        used: Set[int] = {taken[lane][x] for lane, xs in '
                   'mine.items()\n'
                   '                          for x in xs if x in '
                   'taken[lane]}\n', '        used: Set[int] = set()\n', 1)),
    ('the lanes choosing in order',
     sub(ME_GROUP, '                -len(taken[lane]) - len(mine[lane]), '
                   'lane)):\n', '                lane,)):\n', 1)),
    ('each operand\'s needs those of all',
     sub(ME_GROUP, '                if operand is not None and p.first.tensor '
                   'is not operand:\n                    continue\n', '', 1)),
    ('in parts where a step mixes the element',
     sub(ME_GROUP, '                p.first.tensor.is_tmp for p in '
                   'step.products)\n', '                True for p in '
                                       'step.products)\n', 1)),
    ('four rows by default',
     sub(ME_GROUP, "    return int(chained) if asked == 'auto' else asked\n",
         "    return 4 * chained if asked == 'auto' else asked\n", 1)),
    ('a section that is no chain in parts by default',
     sub(ME_GROUP, "    return int(chained) if asked == 'auto' else asked\n",
         "    return 1 if asked == 'auto' else asked\n", 1)),
    ('what is held for the parts not counted',
     sub(ME_GROUP, '            held += sum(map(len, rows_read(section, '
                   'cones,\n                                           '
                   'range(lo, hi)).values()))\n', '            pass\n', 1)),
    ('a pass\'s own rows counted twice',
     sub(ME_GROUP, '        within = range(a + 1, z if passes[z].whole and '
                   'all(\n            i in passes[z].reads.get(held[n], ()) '
                   'for _, i in way) else z + 1)\n',
         '        within = range(a + 1, z + 1)\n', 1)),
    ('what the last pass holds of another counted for none',
     sub(ME_GROUP, '        within = range(a + 1, z if passes[z].whole and '
                   'all(\n            i in passes[z].reads.get(held[n], ()) '
                   'for _, i in way) else z + 1)\n',
         '        within = range(a + 1, z)\n', 1)),
    ('the element\'s column read again for every part',
     sub(ME_SECTION, '    trip.whole = rows_read(trip.section, trip.cones, '
                     'range(*rows))\n', '    trip.whole = None\n', 1)),
    ('the intermediates of one part taken for the next\'s',
     sub(ME_SECTION, '        trip.need, trip.kept = trip.cones.need(range('
                     '*part)), {}\n',
         '        trip.need = trip.cones.need(range(*part))\n', 1)),
])

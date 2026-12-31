# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of the loops that each cell leaves for itself."""

from .edits import sub
from .files import (ABSTR, COST, DEPENDENCE, DESCRIPTIONS, GEN, LEGALIZE, MLB,
                    REASSOCIATE, REPEAT, REPEATED)

GROUPS = {}

#: What a cell is left with, and what makes the loop one that a lane leaves.
GROUPS['repeated'] = ('tests/lowering/test_repeated.py -n 4', [
    ('a cell that is done computed on',
     sub(REPEATED, '    elif id(op.writes().tensor) not in keeps:\n',
         '    elif True:\n', 1)),
    ('the new value for the cells that are done',
     sub(REPEATED, '      Operation.SELECT, view, [view, fresh, done],\n',
         '      Operation.SELECT, view, [fresh, view, done],\n', 1)),
    ('a loop that forgets which cells are done',
     sub(REPEATED,
         '  trip.append(ElementwiseDescr(Operation.OR, done, [done, until]))\n',
         '  trip.append(_copy(done, until))\n', 1)),
    ('no output started from what it holds',
     sub(REPEATED,
         '        or _read_first(loop.body, tensor, loop.until)):\n',
         '        ):\n', 1)),
    ('an output that no trip reads not started from what it holds',
     sub(REPEATED, '        some_never_start and outlives\n',
         '        False\n', 1)),
    ('a loop that is not handed the condition it starts by',
     sub(REPEATED,
         "        or getattr(loop.unless, 'tensor', None) is tensor\n",
         '', 1)),
    ('a loop within that starts by nothing',
     sub(REPEATED, '      if asked(op._head() + op.condition_reads()) or '
                   '_read_first(\n', '      if _read_first(\n', 1)),
    ('how a loop ends read by nobody',
     sub(REPEATED, '  return until is not None and asked([until])\n',
         '  return False\n', 1)),
    ('what is written anew behind a loop kept for it',
     sub(REPEATED, '          if _read_first(ops, tensor)}\n',
         '          if any(view.tensor is tensor for op in ops\n'
         '                 for view in op.reads())}\n', 1)),
    ('a write under a condition counted on',
     sub(REPEATED, '    if op.writes().tensor is tensor and not op.guarded():\n',
         '    if op.writes().tensor is tensor:\n', 1)),
    ('a loop under a condition counted on',
     sub(REPEATED, 'if op.guarded() or op.unless is not None else written',
         'if op.unless is not None else written', 1)),
    ('a loop that a cell may not start counted on',
     sub(REPEATED, 'if op.guarded() or op.unless is not None else written',
         'if op.guarded() else written', 1)),
    ('what a trip adds onto not taken for read',
     sub(REPEATED,
         "             + ([op.writes()] if getattr(op, 'add', False) else "
         "[])):\n", '             ):\n', 1)),
    ('nothing copied to a temporary that is read behind the loop',
     sub(REPEATED, '    outlives = not tensor.is_tmp or id(tensor) in read\n',
         '    outlives = not tensor.is_tmp\n', 1)),
    ('no condition from the start',
     sub(REPEATED,
         '  first = [view for view in (around, loop.unless) if view is not '
         'None]\n', '  first = [view for view in (around,) if view is not '
                    'None]\n', 1)),
    ('a loop in a loop that knows nothing of the cells done around it',
     sub(REPEATED,
         '  first = [view for view in (around, loop.unless) if view is not '
         'None]\n', '  first = [view for view in (loop.unless,) if view is '
                    'not None]\n', 1)),
    ('what is read behind a loop in a loop left to its last trip',
     sub(REPEATED,
         '      trip += _kept(op, legalizer, written, keeps | later | '
         '{id(until.tensor)},\n',
         '      trip += _kept(op, legalizer, written, keeps,\n', 1)),
    ('a sum onto it left as one',
     sub(REPEATED, '  if not op.add and op.alpha is None:\n    return [op]\n',
         '  return [op]\n', 1)),
    ('what is the same on every trip computed on every trip',
     sub(REPEATED,
         '  same, trip = _the_same_on_all(legalizer.run(trip, '
         'repeated_body=True))\n',
         '  same, trip = [], legalizer.run(trip, repeated_body=True)\n', 1)),
    ('what a trip writes twice computed ahead',
     sub(REPEATED,
         '            and written.count(id(op.writes().tensor)) == 1\n',
         '', 1)),
    ('what a trip computes from its own taken for the same on all',
     sub(REPEATED,
         '            and not any(id(view.tensor) in written for view in '
         'op.reads())]\n', '            ]\n', 1)),
    ('the values of other cells taken',
     sub(REPEATED, "          axes[:rank] == list(range(rank))\n",
         '          True\n', 1)),
    ('a choice by the element made a guard in the loop',
     sub(LEGALIZE,
         '      if (isinstance(descr, ElementwiseDescr) and not '
         'repeated_body\n          and self._hoistable(descr)):\n',
         '      if (isinstance(descr, ElementwiseDescr)\n'
         '          and self._hoistable(descr)):\n', 1)),
    ('a loop left by the first row a lane has',
     sub(REPEAT, "        out = value if out is None else builder.op('and', "
                 'BOOL, out, value,\n',
         "        out = value if out is None else builder.op('or', "
         'BOOL, out, value,\n', 1)),
    ('a row that a lane does not have waited for',
     sub(REPEAT, '            guard.yield_(builder.const(1, BOOL))\n',
         '            guard.yield_(builder.const(0, BOOL))\n', 1)),
    ('one trip more than the most',
     sub(REPEAT, "            builder.op('ge', BOOL, trips, limit, "
                 "hint='last'),\n",
         "            builder.op('gt', BOOL, trips, limit, hint='last'),\n",
         1)),
    ('the loop taken for one the lanes leave together',
     sub(REPEAT, '                          uniform=Uniformity.LANE) as '
                 'loop:\n',
         '                          uniform=Uniformity.MULT) as loop:\n', 1)),
    ('a loop under a condition run by all',
     sub(REPEATED, '  return [op.under(loop.condition) for op in (\n',
         '  return [op for op in (\n', 1)),
    ('nothing kept where the vendor says no',
     sub(ABSTR, '    if carry is not None and (options.keep_own or leaving):\n',
         '    if carry is not None and options.keep_own:\n', 1)),
    ('the explicit vector asked for a loop its rows leave together',
     sub(GEN, "    if _explicit_simd_lowering(self._context):\n"
              "      raise NotImplementedError(\n"
              "          f'{loop}: no loop",
         "    if False:\n      raise NotImplementedError(\n"
         "          f'{loop}: no loop", 1)),
    ('a group of elements not told of the loop',
     sub(GEN, '    if any(isinstance(descr, RepeatDescr) for descr in '
              'descrs):\n', '    if False:\n', 1)),
    ('products exchanged past a loop that writes their operand',
     sub(REASSOCIATE,
         '    written = [op.writes() for op in operations()]\n',
         '    written = [d.writes()]\n', 1)),
    ('a run of products told nothing of the loop that reads them',
     sub(DEPENDENCE, '    if isinstance(descr, RepeatDescr):\n',
         '    if False:\n', 1)),
    ('a loop counted as nothing',
     sub(COST, '        descr.operations() if isinstance(descr, RepeatDescr) '
               'else [descr])]\n', '        [descr])]\n', 1)),
    ('what nobody reads behind a loop copied into it',
     sub(REPEATED, '        some_never_start and outlives\n',
         '        some_never_start\n', 1)),
    ('the columns of a point on other lanes than its own',
     sub(MLB, '    if self.lanes_part:\n',
         '    if False:\n', 1)),
    ('a condition refused that goes ahead of its loop',
     sub(DESCRIPTIONS, '    if done is None and not any(view.tensor is '
                       'until.tensor\n',
         '    if not any(view.tensor is until.tensor\n', 1)),
    ('how often it runs read by nobody',
     sub(REPEAT, 'out = [] if isinstance(self._limit, int) else '
                 '[self._limit]\n', 'out = []\n', 1)),
    ("the caller's numbers read on every trip",
     sub(REPEATED, '  for tensor, box in _boxes(_given(loop)):\n',
         '  for tensor, box in ():\n', 1)),
])

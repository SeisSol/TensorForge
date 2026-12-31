# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of the functions of C++ that somebody writes and a kernel calls."""

from .edits import sub
from .files import (ABSTR, ANTIUNIFY, ARMS, CALL, COST, DESCRIPTIONS, EMIT,
                    GEN, LANES, LEGALIZE, OPTIONAL_OUTPUTS, ORACLE, PASSES,
                    REPEATED, STACKING)

GROUPS = {}

#: What goes into a function and comes out of it, for which cells it is
#: called, and what makes two results those of one call.
GROUPS['calls'] = ('tests/lowering/test_called_functions.py -n 4', [
    ('a result written where an argument is read',
     sub(LEGALIZE, 'if (apart or id(view.tensor) in read or not ',
         'if (apart or not ', 1)),
    ('a result whose rows stand elsewhere written as it comes',
     sub(LEGALIZE, 'in read or not d.fits(view, axes, rows)\n', 'in read\n', 1)),
    ('a call for each output that an element may leave out',
     sub(LEGALIZE, '          or view.tensor.optional and len(d.results) > 1):\n',
         '          ):\n', 1)),
    ('the call for one of them under its condition',
     sub(OPTIONAL_OUTPUTS, '             for key in written):\n',
         '             for key in written[:1]):\n', 1)),
    ('an argument that memory holds in part taken as it is',
     sub(LEGALIZE, '    if d.fits(arg, axes, rows) and arg.tensor.is_dense():\n',
         '    if arg.tensor.is_dense():\n', 1)),
    ('an argument that is stored sparse taken as it is',
     sub(LEGALIZE, '    if d.fits(arg, axes, rows) and arg.tensor.is_dense():\n',
         '    if d.fits(arg, axes, rows):\n', 1)),
    ('the rows of an argument in the order of its axes',
     sub(LEGALIZE, '        [axis if axis >= 0 else d.cells - axis - 1 for axis in axes]]))\n',
         '        list(range(len(axes)))]))\n', 1)),
    ('the rows of a result in the order of its axes',
     sub(LEGALIZE, '            [axes.index(axis) for axis in d.own(view)]]))\n',
         '            list(range(len(axes)))]))\n', 1)),
    ('a call under a condition made for all',
     sub(LEGALIZE, '    return self._under(d, ahead + calls + behind)\n',
         '    return ahead + calls + behind\n', 1)),
    ('the results of a loop where the cells that are done hold theirs',
     sub(REPEATED, '      out.body += legalizer.parts(op, apart=True)\n',
         '      out.body += legalizer.parts(op)\n', 1)),
    ('two functions of the same numbers called as one',
     sub(DESCRIPTIONS, '    return (first.op[:2] == part.op[:2] and first.cells == part.cells\n',
         '    return (first.cells == part.cells\n', 1)),
    ('one of a cell and one of each of its rows called as one',
     sub(DESCRIPTIONS, '    return (first.op[:2] == part.op[:2] and first.cells == part.cells\n',
         '    return (first.op[:2] == part.op[:2]\n', 1)),
    ('one function of other numbers called as one',
     sub(DESCRIPTIONS, '            and all(_same_operand(a, b)\n',
         '            and all(True\n', 1)),
    ('a result of what another one has written over',
     sub(DESCRIPTIONS, '            and not any(src.tensor is one.dest.tensor\n',
         '            and not any(False\n', 1)),
    ('one under a condition and one under another called as one',
     sub(DESCRIPTIONS, '            and {literal.key() for literal in self.condition or ()}\n'
                       '            == {literal.key() for literal in part.condition or ()})\n',
         '            )\n', 1)),
    ('the lanes that have no cell calling it as well',
     sub(PASSES, '        if inner.op == Op.FUNCTION:\n            return False\n', '', 1)),
    ('no header for a call under a condition',
     sub(ABSTR, '    return [header for region in self.regions() for instr in region\n'
                '            for header in instr.get_headers()]\n', '    return []\n', 1)),
    ('the last axis of the rows the fastest',
     sub(CALL, '        return [row[::-1] for row in product(\n'
               '            *(range(int(size)) for size in reversed(sizes)))]\n',
         '        return [row for row in product(\n'
         '            *(range(int(size)) for size in sizes))]\n', 1)),
    ('the first cell of a window that of its tensor',
     sub(CALL, '            [*cell, *row], ElementwiseInstruction._origin(view))]\n',
         '            [*cell, *row], [0] * view.bbox.rank())]\n', 1)),
    ('a call for each result',
     sub(EMIT, "            self.writer(f'const auto {result} = {call};')\n"
               '            call = result\n', '', 1)),
    ('a call for both arms of a selection',
     sub(ARMS, '    if s.op == Op.FUNCTION:\n', '    if False:\n', 1)),
    ('a group of elements taking one',
     sub(GEN, '    if any(isinstance(op, CallPart) for descr in descrs\n'
              '           for op in descr.operations()):\n', '    if False:\n', 1)),
    ('no zeros for the second result of an element that does not call',
     sub(GEN, '        for dest in descr.written():\n',
         '        for dest in descr.written()[:1]:\n', 1)),
    ('no zeros behind the points of the second result',
     sub(GEN, '        for one in descr.operations():\n          for zeros in zeros_behind',
         '        for one in descr.operations()[:1]:\n          for zeros in zeros_behind', 1)),
    ('a stack taking one',
     sub(STACKING, '    if isinstance(d, CallPart) or not isinstance(\n        d, (',
         '    if not isinstance(\n        d, (', 1)),
    ('several lanes to a point, whatever it computes',
     sub(LANES, '            op.op in WEIGHTS or isinstance(op.op, Function))\n',
         '            op.op in WEIGHTS)\n', 1)),
    ('one of a cell and one of each of its rows in one loop',
     sub(ANTIUNIFY, "                getattr(descr, 'cells', None),\n", '', 1)),
    ('a function counted as a multiplication',
     sub(COST, '        if isinstance(descr.op, Function):\n            return {}\n',
         "        if isinstance(descr.op, Function):\n"
         "            return {'mults': prod(descr.dest.bbox.sizes())}\n", 1)),
    ('a number that has no row taken for one that has',
     sub(CALL, '        return view.bbox.rank() > self._cells\n', '        return True\n', 1)),
    ('a call that the oracle passes over',
     sub(ORACLE, '                and not any(python_name(name) in self.env\n'
                 '                            for name in _CALLED.findall(stmt))):\n',
         '                ):\n', 1)),
])

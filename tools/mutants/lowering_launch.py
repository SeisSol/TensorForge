# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of a result that all the elements of a launch have a part in."""

from .edits import sub
from .files import (ANTIUNIFY, BATCH_REDUCTION, CUDA_LEXIC, DESCRIPTIONS, GEN,
                    LANES, LEGALIZE, ORACLE, POINTWISE, REPEATED, SYCL_LEXIC)

GROUPS = {}

#: What the elements, the lanes of a wave and the waves of a launch leave of
#: it, and what is refused.
GROUPS['launchresults'] = (
    'tests/lowering/test_batch_reduction.py '
    'tests/oracle/test_oracle_memory.py -n 4', [
        ('a multiplication past the end of the batch that adds its neighbor\'s',
         sub(BATCH_REDUCTION, '        if name is None or mask is not None:\n',
             '        if True:\n', 1)),
        ('a number of the element added by each of its lanes',
         sub(BATCH_REDUCTION, "writer.op('eq', BOOL, lane, 0, hint='w')",
             "writer.op('ge', BOOL, lane, 0, hint='w')", 1)),
        ('the cells along an axis at the places of those along the first',
         sub(BATCH_REDUCTION, '            apart *= size\n', '', 1)),
        ('the cells that the lanes have between them made one number of the wave',
         sub(BATCH_REDUCTION, '            if self._held.lead is not None:\n',
             '            if False:\n', 1)),
        ('what a wave has taken to memory by all its lanes',
         sub(CUDA_LEXIC, "    return 'tensorforge::leadsWave()'\n",
             "    return 'true'\n", 1)),
        ('what a sub-group has taken to memory by all its lanes',
         sub(SYCL_LEXIC, "    return 'item.get_sub_group().leader()'\n",
             "    return 'true'\n", 1)),
        ('a minimum that begins from zero',
         sub(POINTWISE, 'begin=descr.op.neutral(datatype)', 'begin=0.0', 1)),
        ('summed in the type of the summands',
         sub(POINTWISE,
             '            datatype = work_type((datatype, '
             'descr.var.tensor.datatype),\n'
             '                                 datatype)\n',
             '            datatype = descr.var.tensor.datatype\n', 1)),
        ('a sum taken to memory by a loop',
         sub(CUDA_LEXIC, '    if op is Operation.ADD and datatype in '
                         '(Datatype.F32, Datatype.F64):\n',
             '    if False:\n', 1)),
        ('no header for what stands behind the batch loop',
         sub(GEN, '      for irinst in section.ir + section.post_ir:\n',
             '      for irinst in section.ir:\n', 1)),
        ('a result staged like an operand that the elements share',
         sub(GEN, '    if symbol.obj.direction is not DataFlowDirection.SOURCE:\n',
             '    if False:\n', 1)),
        ('a group form asked for one',
         sub(GEN, '    if any(isinstance(descr, BatchReductionDescr) for descr in '
                  'descrs):\n', '    if False:\n', 1)),
        ('several made one loop over the statements',
         sub(ANTIUNIFY, "        return ('batch_reduction', id(descr))\n",
             "        return ('batch_reduction',)\n", 1)),
        ('a lane alone for all the rows',
         sub(LANES, '        return (vul, vul, 1) if descr.var.bbox.rank() else '
                    '(1, 1, 1)\n', '        return 1, 1, 1\n', 1)),
        ('a result that a second operation adds to',
         sub(LEGALIZE, 'uses[id(result)] > 1 or ', '', 1)),
        ('a result that its own operation reads',
         sub(LEGALIZE, 'any(view.tensor is result for view in\n',
             'any(False for view in\n', 1)),
        ('numbers with a point into an integer',
         sub(LEGALIZE,
             '  if (is_floating(result.datatype) != '
             'is_floating(operand.datatype)\n'
             '      or not is_floating(result.datatype)\n',
             '  if (not is_floating(result.datatype)\n', 1)),
        ('an integer that memory takes no update of',
         sub(LEGALIZE,
             '      and result.datatype not in (Datatype.I32, Datatype.I64)):\n',
             '      and False):\n', 1)),
        ('one in a loop that each cell leaves for itself',
         sub(REPEATED, '    if isinstance(op, BatchReductionDescr):\n',
             '    if False:\n', 1)),
        ('one under the explicit vector',
         sub(SYCL_LEXIC, "    if self._explicit_simd:\n      raise "
                         "NotImplementedError(\n          'a result for all",
             "    if False:\n      raise "
             "NotImplementedError(\n          'a result for all", 1)),
        ('a product of all the elements',
         sub(DESCRIPTIONS, '    if op.operation() not in self.OPERATORS:\n',
             '    if False:\n', 1)),
        ('an axis named twice',
         sub(DESCRIPTIONS, '    if (len(set(self.dims)) != len(self.dims)\n'
                           '        or not all(', '    if (not all(', 1)),
        ('a result of the kernel\'s own',
         sub(DESCRIPTIONS, '    if (dest.tensor.is_tmp or dest.tensor.addressing',
             '    if (dest.tensor.addressing', 1)),
        ('a result that is a number of the code',
         sub(DESCRIPTIONS,
             '        is not Addressing.NONE or dest.tensor.has_values()):\n',
             '        is not Addressing.NONE):\n', 1)),
        ('an array that begins with zeros to the oracle, whatever its list says',
         sub(ORACLE, "                begin = (_top_level(m.group('init').strip()"
                     "[1:-1], ',')\n                         if m.group('init') "
                     "else [])\n", '                begin = []\n', 1)),
        ('waves that are not whole exchanged by the oracle',
         sub(ORACLE, '        if not self._whole_wave():\n'
                     '            return self.ev(text)\n', '', 1)),
        ('every update of memory a sum to the oracle',
         sub(ORACLE, "self.ev(am.group('val')), am.group('op'))\n",
             "self.ev(am.group('val')))\n", 1)),
    ])

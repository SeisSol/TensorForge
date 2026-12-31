# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of what a body says of itself, and of the check that asks."""

from .edits import sub
from .files import (ABSTR, BUILD, CORE, ENGINES, OPTIONS, PASSES,
                    PASS_MANAGER, PIPE, SYM, WRAP)

GROUPS = {}

#: What the verifier takes for a fault, and the claims it holds together.
GROUPS['claims'] = ('tests/pir/test_claims.py', [
    ('what stands in a pair of braces unknown behind it',
     sub(PASSES, '                if _braces(s):\n', '                if False:\n', 1)),
    ('known behind every block',
     sub(PASSES, '                if _braces(s):\n', '                if s.op == Op.RAWBLOCK:\n', 1)),
    ('a pair of braces that some lanes do not enter',
     sub(PASSES, '        if s.op != Op.RAWBLOCK or s.text:\n', '        if True:\n', 1)),
    ('a head that nobody reads entered by all',
     sub(PASSES, '        if s.op != Op.RAWBLOCK or s.text:\n', '        if s.op != Op.RAWBLOCK:\n', 1)),
    ('a flag that is no number',
     sub(PASSES, "                for t in (result, type_)) and type_.base == Datatype.BOOL)\n",
         "                for t in (result, type_)) and False)\n", 1)),
    ('any number for any other',
     sub(PASSES, "                for t in (result, type_)) and type_.base == Datatype.BOOL)\n",
         "                for t in (result, type_)))\n", 1)),
    ('a number for a flag',
     sub(PASSES, "                for t in (result, type_)) and type_.base == Datatype.BOOL)\n",
         "                for t in (result, type_))\n"
         "            and Datatype.BOOL in (result.base, type_.base))\n", 1)),
    ('a scalar as wide as its own type',
     sub(ENGINES, "    if elem is not None and getattr(type_, 'length', None) is not None:\n",
         '    if elem is not None:\n', 1)),
    ('a lane held to others that are not there',
     sub(PASSES, '            if (lanes != 1 and t.layout is not None\n',
         '            if (t.layout is not None\n', 1)),
    ('a broadcast as wrong as a read',
     sub(PASSES, "    if s.op == Op.RELAYOUT or s.attr('crosslane') or s.attr('alike'):\n",
         "    if s.op == Op.RELAYOUT or s.attr('alike'):\n", 1)),
    ('what is made of a broadcast as wrong',
     sub(PASSES, '    return bool(own) and all(v.layout is not None\n',
         '    return False and all(v.layout is not None\n', 1)),
    ('no claim held to the values it is made of',
     sub(PASSES, '    return bool(own) and all(v.layout is not None\n',
         '    return bool(own) or all(v.layout is not None\n', 1)),
    ('a text that reads the lane said to be one number',
     sub(BUILD, '            and uniform <= Uniformity.LANE < _join(args)):\n',
         '            and False):\n', 1)),
    ('a read that a lane moves said to be one number',
     sub(SYM, '        and any(isinstance(x, Value) and x.uniformity <= Uniformity.LANE\n'
                 '                for x in moved)):\n', '        and False):\n', 1)),
    ('registers that claim nothing',
     sub(BUILD, '        if (align is None and space is MemSpace.REGISTER\n',
         '        if (False and space is MemSpace.REGISTER\n', 1)),
    ('memory that claims what nobody proved',
     sub(BUILD, '        if (align is None and space is MemSpace.REGISTER\n',
         '        if (align is None\n', 1)),
    ('what a pass points at registers claiming nothing',
     sub(ENGINES, "    if getattr(getattr(value, 'type', None), 'length', None) is not None:\n"
                  "        kept += (('align', RELAXED),)\n", '', 1)),
    ('a message held to what a cast needs',
     sub(PASSES, "                if s.attr('engine') is not None:\n",
         "                if False:\n", 1)),
])

#: The waits of a loop whose copies are issued a trip ahead.
GROUPS['waitedbehind'] = ('tests/pir/test_claims.py', [
    ('copies waited for in the trip waited for behind the loop',
     sub(WRAP, "            if not (isinstance(a, Value) and isinstance(a.type, TokenType)\n"
               "                    and a.id not in self.left)),\n",
         "            ),\n", 1)),
    ('nothing waited for behind the loop',
     sub(WRAP, "            self.left[a.id] if isinstance(a, Value) and a.id in self.left\n"
               "            else a for a in self.wait.args\n"
               "            if not (isinstance(a, Value) and isinstance(a.type, TokenType)\n"
               "                    and a.id not in self.left)),\n",
         "            a for a in self.wait.args if not isinstance(a, Value)),\n", 1)),
    ('a wait for the last of its transfers alone',
     sub(WRAP, '            wait = retired.setdefault(id(p.wait), _Retired(p.wait))\n',
         '            wait = retired[id(p.wait)] = _Retired(p.wait)\n', 1)),
    ('the first trip\'s copy waited for in every trip',
     sub(WRAP, '            self.held.get(a.id, a) if isinstance(a, Value) else a\n',
         '            a\n', 1)),
    ('a window of the loop named behind it',
     sub(WRAP, '            accesses = tuple(replace(a, base=window)\n',
         '            accesses = tuple(a\n', 1)),
])

#: Where a finding is an error.
GROUPS['irverify'] = ('tests/pir/test_claims.py', [
    ('a body that nobody looks at as it is built',
     sub(PASS_MANAGER, "        if self._verify != 'off':\n", "        if False:\n", 1)),
    ('looked at where nobody asked',
     sub(PASS_MANAGER, "        if self._verify != 'off':\n", "        if True:\n", 1)),
    ('nor behind the passes',
     sub(PASS_MANAGER, "            if self._verify == 'passes':\n", "            if False:\n", 1)),
    ('behind every pass under `ends`',
     sub(PASS_MANAGER, "            if self._verify == 'passes':\n",
         "            if self._verify != 'off':\n                assert self._verify == 'passes'\n", 1)),
    ('no word of the pass',
     sub(PIPE, "               else f'{self.where} after {stage}', self.lanes)\n",
         "               else self.where, self.lanes)\n", 1)),
    ('a finding that a build on trial keeps to itself',
     sub(CORE, 'class BrokenRule(BaseException):\n', 'class BrokenRule(Exception):\n', 1)),
    ('the body that is emitted unseen',
     sub(ABSTR, "      pir.insist(body, 'shared body as emitted', num_threads)\n",
         "      pass\n", 1)),
    ('the lanes of a multiplication not told',
     sub(ABSTR, "                        where='shared body', lanes=lanes,\n",
         "                        where='shared body',\n", 1)),
    ('the word for it part of the kernel',
     sub(OPTIONS, "        env='TF_IR_VERIFY',\n        parse=parse_ir_verify,\n        codegen=False,\n",
         "        env='TF_IR_VERIFY',\n        parse=parse_ir_verify,\n", 1)),
    ('any word taken',
     sub(OPTIONS, "  if value not in ('off', 'ends', 'passes'):\n", "  if False:\n", 1)),
])

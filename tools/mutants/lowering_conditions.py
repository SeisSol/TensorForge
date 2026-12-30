# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Conditions that are the bits of one number
(`tests/lowering/test_condition_bits.py`)."""

from .edits import sub, subs
from .files import CONDITIONAL, DESCRIPTIONS, GEN, PLAN, YATETO

GROUPS = {
    'conditionbits': ('tests/lowering/test_condition_bits.py -n 4', [
        # `conditional.together`: the terms of a guard as one value.
        ("the last bit asked for by a constant that no number of its type is",
         sub(CONDITIONAL, "    elif bit == 8 * value.type.base.size() - 1:\n", "    elif False:\n", 1)),
        ("the last bit set where the number is not below zero",
         sub(CONDITIONAL, "'ge' if negated else 'lt'", "'lt' if negated else 'ge'", 1)),
        ("a bit that is to be clear asked for as one that is set",
         sub(CONDITIONAL, "      asked[2 if negated else 1] |= 1 << bit\n", "      asked[1] |= 1 << bit\n", 1)),
        ("a bit asked for both ways asked for as set",
         sub(CONDITIONAL, "    for each in [(yes, 0), (0, no)] if yes & no else [(yes, no)]:\n",
             "    for each in [(yes, no)]:\n", 1)),
        ("the bits of two numbers asked of one",
         sub(CONDITIONAL, "bits.setdefault(id(value), [value, 0, 0])", "bits.setdefault(0, [value, 0, 0])", 1)),
        ("any of several bits where all are asked for",
         sub(CONDITIONAL, "    if mask & (mask - 1) == 0:\n", "    if True:\n", 1)),
        ("a number that is to be zero asked for as one that is not",
         sub(CONDITIONAL, "      out = meets(out, builder.op('eq', BOOL, value, 0, hint='g')\n"
                          "                  if negated else value)\n", "      out = meets(out, value)\n", 1)),
        ("the number as a whole where a bit of it is asked for",
         sub(GEN, "             literal.bit) for literal in descr.condition]\n",
             "             None) for literal in descr.condition]\n", 1)),
        # Two bits are two conditions.
        ("two bits of a number told apart by nothing",
         sub(DESCRIPTIONS, "self.version, self.negated, -1 if self.bit is None else self.bit)",
             "self.version, self.negated, -1)", 1)),
        ("what one bit leaves undone read under another",
         subs(PLAN, ("        held = {(tensor, version, bit): negated\n",
         "        held = {(tensor, version, 0): negated\n"),
              ("        left = sorted({(tensor, version, bit) for _, guard in writes\n",
               "        left = sorted({(tensor, version, 0) for _, guard in writes\n"),
              ("                   if all(fell[tensor, version, bit] == negated\n",
               "                   if all(fell[tensor, version, 0] == negated\n"))),
        # The description.
        ("the bit that a description names left unread",
         sub(YATETO, "                         literal['negated'], self._bit(literal))\n",
             "                         literal['negated'])\n", 1)),
        ("a bit in a version that has none",
         sub(YATETO, "    if self._version < 11:\n      raise NotImplementedError(\n"
                     "        f'interface version {self._version} has no condition",
             "    if False:\n      raise NotImplementedError(\n"
             "        f'interface version {self._version} has no condition", 1)),
        ("a bit that the number does not have",
         sub(YATETO, "    if not 0 <= bit < bits:\n", "    if not 0 <= bit:\n", 1)),
        ("a bit of no number",
         sub(YATETO, "Datatype.I64: 64}.get(tensor.datatype, 0)\n", "Datatype.I64: 64}.get(tensor.datatype, 64)\n",
             1)),
        ("that nothing is optional to be said of each tensor",
         sub(YATETO, "self._version in (9, 10):\n", "self._version not in (7, 8):\n", 1)),
        ("that nothing is asked of the build to be said",
         sub(YATETO, "        self._version == 10 and 'options' not in description):\n",
             "        'options' not in description):\n", 1)),
    ]),
}

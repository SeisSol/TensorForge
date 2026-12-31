# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Operations under a condition of their element's, and results at other
columns than the lanes hold, in the slot form
(`tests/multi_element/test_slot_conditions.py`)."""

from .edits import sub
from .files import CONDITIONAL, ME_GROUP, ME_SECTION

GROUPS = {
    'slotconditions': ('tests/multi_element/test_slot_conditions.py -n 8', [
        # `element_group.classify`: what the section says of them.
        ("a condition that the kernel computes",
         sub(ME_GROUP, "        if literal.version or id(view.tensor) in written:\n", "        if False:\n", 1)),
        ("what some elements have of an intermediate read by all",
         sub(ME_GROUP, "        if dest.is_tmp and any(\n", "        if False and any(\n", 1, within='_held_back')),
        ("the sums of two conditions in one step",
         sub(ME_GROUP, "                and condition(p.when) == condition(into[0][0].when)\n", "", 1)),
        ("a slice of rows taken for one of columns",
         sub(ME_GROUP, "        if sub.offset[0] or sub is dest and sub.tensor.is_tmp:\n",
             "        if sub is dest and sub.tensor.is_tmp:\n", 1)),
        ("an intermediate written as a slice",
         sub(ME_GROUP, "        if sub.offset[0] or sub is dest and sub.tensor.is_tmp:\n",
             "        if sub.offset[0]:\n", 1)),
        ("a result at the columns that the lanes hold",
         sub(ME_GROUP, "    return moved(read), out, int(dest.offset[1]) - ahead, ''\n",
             "    return moved(read), out, 0, ''\n", 1)),
        ("a condition asked for by nothing in the lanes form",
         sub(ME_GROUP, "    if section.flags:\n        return None, (f'{section.flags[0].alias} says for",
             "    if False:\n        return None, (f'{section.flags[0].alias} says for", 1)),
        ("moved columns in the lanes form",
         sub(ME_GROUP, "    moved = next((s.dest for s in section.steps if s.shift), None)\n",
             "    moved = None\n", 1)),
        # `slot_passes`, `slot_carry`: what the lanes hold behind such a pass.
        ("rows held of what some elements wrote",
         sub(ME_GROUP, "            and t not in loose]\n", "            ]\n", 1)),
        ("rows held of what some elements read",
         sub(ME_GROUP, "        if not each.single:\n            last.update(",
             "        if True:\n            last.update(", 1)),
        # `multi_element._slots`: who runs a pass and who writes.
        ("a region for each pass of a condition",
         sub(ME_SECTION, "            passes, key=lambda each: element_group.condition(each[0])):\n",
             "            passes, key=lambda each: id(each[1])):\n", 1)),
        ("a pass run by the lanes of the elements it is for",
         sub(ME_SECTION, "            with self.region(self.some(when)):\n",
             "            with self.region(self.asked(when)):\n", 1)),
        ("a pass under a condition written for every element",
         sub(ME_SECTION, "        self.live = self.asked(when)\n", "        self.live = self.mask\n", 1)),
        ("a condition turned around",
         sub(CONDITIONAL, "                  if negated else value)\n",
             "                  if not negated else value)\n", 1)),
        ("the conditions read by the passes that ask",
         sub(ME_SECTION, "            trip.hear(section)\n", "", 1)),
        ("the reads of the conditions with no fence behind them",
         sub(ME_SECTION, "        if section.flags and self.context.target.backend == 'cuda':\n",
             "        if False:\n", 1)),
        ("a pointer to nothing followed",
         sub(ME_SECTION, "        if (self.live is None or self.single or self.common is None\n",
             "        if (True\n", 1)),
        ("what some leave out read by all",
         sub(ME_SECTION, "        if not tensor.optional:\n            return inside\n",
             "        if True:\n            return inside\n", 1)),
        ("what a pass under a condition computed found behind it",
         sub(ME_SECTION, "                        if cell[0] not in gone}\n", "                        }\n", 1)),
        ("a lane past the output's columns that reads what another writes",
         sub(ME_SECTION, "        span = self.span(tensor) if id(tensor) in self.written else None\n",
             "        span = None\n", 1)),
        # What a list has of tensors that hold something before it.
        ("the rest of a window left as memory had it",
         sub(ME_GROUP, "        if not chained or _owes_zeros(dest):\n", "        if not chained:\n", 1)),
        ("a row more than a column can be padded with",
         sub(ME_GROUP, "            or behind * tensor.datatype.size() >= tensor.alignment)\n",
             "            or behind * tensor.datatype.size() > tensor.alignment)\n", 1)),
        ("rows ahead of a window left as memory had them",
         sub(ME_GROUP, "    return (first != int(box.lower()[0])\n            or columns", "    return (columns", 1)),
        ("columns beside a window left as memory had them",
         sub(ME_GROUP, "            or columns != (int(box.lower()[1]), int(box.upper()[1]))\n", "", 1)),
        ("a trace of what has been added to since",
         sub(ME_GROUP, "    late = _overwritten(section)\n",
             "    late = _overwritten(_section(in_order(section), dtype) if section.flags else section)\n", 1)),
        # `_Areas`: the warp's shared memory, which one after the other has.
        ("a place that was written free for others",
         sub(ME_SECTION, "        self.used.add(id(tensor))\n        # Of no use", "        # Of no use", 1)),
        ("the warp taken to have met where it ran no pass",
         sub(ME_SECTION, "                self.areas.used |= used\n", "                pass\n", 1)),
        # The bits of one number.
        ("two bits of a number one condition",
         sub(ME_GROUP, "                      flag.negated, flag.bit) for flag in when)\n",
             "                      flag.negated) for flag in when)\n", 1)),
        ("the number as a whole asked of what a bit is read from",
         sub(ME_SECTION, "        key = 'flag', id(flag.view.tensor), flag.bit is not None\n",
             "        key = 'flag', id(flag.view.tensor)\n", 1)),
        ("a bit asked of whether the number is zero",
         sub(ME_SECTION, "    kind = BOOL if flag.bit is None else ScalarType(tensor.datatype)\n", "    kind = BOOL\n",
             1)),
    ]),
}

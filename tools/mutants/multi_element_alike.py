# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Phases that differ in the member of a family alone, written once in the
slot form (`tests/multi_element/test_slot_alike.py`)."""

from .edits import sub
from .files import EMIT, GEN, ME_GROUP, ME_SECTION

GROUPS = {
    'slotalike': ('tests/multi_element/test_slot_alike.py -n 8', [
        # `alike._like`: what is a member and what is none.
        ("a member with another factor",
         sub(ME_GROUP, "                _factor(p.scalar) != _factor(q.scalar)\n                or not same(",
             "                not same(", 1)),
        ("a member that adds where the first assigns",
         sub(ME_GROUP, "        if (p.add, p.shift) != (q.add, q.shift) or (\n",
             "        if p.shift != q.shift or (\n", 1)),
        ("a member with other numbers",
         sub(ME_GROUP, "        if [each[:2] for each in a] != [each[:2] for each in b]:\n",
             "        if len(a) != len(b):\n", 1)),
        ("a member's results laid out otherwise",
         sub(ME_GROUP, "        if s is not t and (_layout(s) != _layout(t) or unstored(s)):\n",
             "        if s is not t and unstored(s):\n", 1)),
        ("a member with a step more",
         sub(ME_GROUP, "    if len(first.steps) != len(other.steps) or any(\n", "    if any(\n", 1)),
        ("two members that write one tensor",
         sub(ME_GROUP, "                        (before < before_) != (after < after_)\n"
                       "                        or after == after_):\n",
             "                        (before < before_) != (after < after_)):\n", 1)),
        ("more members than a number has bits for",
         sub(ME_GROUP, "                    if len(members) < MEMBERS else None)\n",
             "                    if len(members) else None)\n", 1)),
        # `alike._clusters`, `alike._reduced`: which of them may take turns.
        ("what a face gets and what it hands on one family",
         sub(ME_GROUP, "    for family in _told_apart(_families(section)):\n",
             "    for family in _families(section):\n", 1)),
        ("families that count their members in different orders",
         sub(ME_GROUP, "    return [cluster for cluster in clusters if _of_one_mind(cluster)]\n",
             "    return clusters\n", 1)),
        ("a member's tensor that another step reads",
         sub(ME_GROUP, "    if any(id(t) in owned for step, n in left if n is not None\n"
                       "           for t in (step.dest, *step.reads())):\n", "    if False:\n", 1)),
        ("a loop ahead of what it reads",
         sub(ME_GROUP, "    if not _same_values(section, families, left, place):\n",
             "    if False:\n", 1)),
        ("the ways to write a section that takes one alone",
         sub(ME_GROUP, "        del taken[read.index(max(read))]\n", "        taken.clear()\n", 1)),
        ("the first way whichever the plan has",
         sub(GEN, "            if len(once.alike) == len(planned.alike))\n", "            if once.alike)\n", 1)),
        # `slots._take_turns`, `slots._crowded`: the registers of a loop.
        ("a loop that registers do not hold",
         sub(ME_GROUP, "    why = _crowded(section, plans)\n", "    why = None\n", 1)),
        ("the smaller tensor's rows by the member at hand first",
         sub(ME_GROUP, "        sought.add(max(left, key=left.get))\n",
             "        sought.add(min((t for t in left if left[t]), key=left.get))\n", 1)),
        ("the first member's rows held alone",
         sub(ME_GROUP, "        reads.update({t: rows for t, rows in united.items() if n == mine[-1]\n",
             "        reads.update({t: set(alike.rows[t]) for t, rows in united.items() if n == mine[-1]\n", 1)),
        ("rows of the member at hand found where the lanes hold others",
         sub(ME_GROUP, "        - (set() if carry is None or t in passes[n].sought\n",
             "        - (set() if carry is None\n", 1)),
        ("an order's place given on before the next member reads it",
         sub(ME_GROUP, "        end = max(read) + (t in passes[max(read)].sought)\n",
             "        end = max(read)\n", 1)),
        # `turns`: which member a lane's element is at.
        ("the members of an element that is masked",
         sub(ME_SECTION, "            return out if trip.mask is None else b.op(\n"
                         "                'select', INDEX, trip.mask, out, 0, hint='left')\n",
             "            return out\n", 1)),
        ("the last bit of a number taken for one like the others",
         sub(ME_SECTION, "                and max(bits) < 31):\n", "                and True):\n", 1)),
        ("bits that are not set taken for some that are",
         sub(ME_SECTION, "                        and not flag.negated\n                        and flag.view.tensor is",
             "                        and flag.view.tensor is", 1)),
        ("the member at hand the last that is left",
         sub(ME_SECTION, "        return among(choice(tuple(things)))\n",
             "        return among(choice(tuple(things[::-1])))\n", 1)),
        ("a byte of a word for a fifth member",
         sub(ME_SECTION, "        if len(numbers) > 4 or max(numbers) > 255:\n",
             "        if max(numbers) > 255:\n", 1)),
        ("a byte of a word for rows from 256 on",
         sub(ME_SECTION, "        if len(numbers) > 4 or max(numbers) > 255:\n",
             "        if len(numbers) > 4:\n", 1)),
        # `slots._each_in_turn`: the loop.
        ("the warp taken to have met in a loop that none of it took",
         sub(ME_SECTION, "    if areas is not None:\n        areas.used |= used\n", "", 1)),
        ("a loop that ends with the first member of a warp's",
         sub(ME_SECTION, "            loop.exit_when(b.op('eq', BOOL, head.any(b.op(\n"
                         "                'ne', BOOL, rest, 0, hint='some')), 0, hint='done'))\n",
             "            loop.exit_when(b.op('ne', BOOL, head.any(b.op(\n"
             "                'eq', BOOL, rest, 0, hint='some')), 0, hint='done'))\n", 1)),
        # The count of what a kernel computes.
        ("a loop's work counted once",
         sub(EMIT, "        self._work_scale = scale * (s.attr('most') or 1)\n",
             "        self._work_scale = scale\n", 1)),
    ]),
}

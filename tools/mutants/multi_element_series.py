# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The orders of a predictor as the trips of one loop in the slot form
(`tests/multi_element/test_slot_series.py`)."""

from .edits import sub
from .files import ME_GROUP, ME_SECTION

GROUPS = {
    'slotseries': ('tests/multi_element/test_slot_series.py -n 8', [
        # `series._walk`: which phase is a walk at all.
        ("an order that some elements alone have",
         sub(ME_GROUP, "            or any(step.when or step.shift or not step.assigns\n",
             "            or any(step.shift or not step.assigns\n", 1)),
        ("an order in other columns than the one ahead",
         sub(ME_GROUP, "            or any(step.when or step.shift or not step.assigns\n",
             "            or any(step.when or not step.assigns\n", 1)),
        ("an order that adds to what is there",
         sub(ME_GROUP, "            or any(step.when or step.shift or not step.assigns\n",
             "            or any(step.when or step.shift\n", 1)),
        ("a phase that takes its rows a few at a time",
         sub(ME_GROUP, "    if (not phase.main or plan is None or plan.part or plan.first is not None\n",
             "    if (not phase.main or plan is None or plan.first is not None\n", 1)),
        ("a phase whose columns lie in other lanes",
         sub(ME_GROUP, "    if (not phase.main or plan is None or plan.part or plan.first is not None\n",
             "    if (not phase.main or plan is None or plan.part\n", 1)),
        ("a factor that each order has for itself",
         sub(ME_GROUP, "            or any(p.scalar is not None for p in (*mixes, *last.products))\n", "", 1)),
        # `series._goes_on`: which phase goes on from the one ahead.
        ("an order that starts from another one",
         sub(ME_GROUP, "    return (bool(after.at) and after.operand is walk.output\n",
             "    return (bool(after.at)\n", 1)),
        ("an order of other small operands",
         sub(ME_GROUP, "            and after.shape == walk.shape\n", "", 1)),
        ("rows that the phase ahead does not write",
         sub(ME_GROUP, "            and walk.rows[0] <= min(after.at) and end <= walk.rows[1]\n", "", 1)),
        ("an order of other numbers",
         sub(ME_GROUP, "            and after.at == {k: here for k, here in walk.at.items()\n"
                       "                             if k < end})\n",
             "            and after.at.keys() <= walk.at.keys())\n", 1)),
        ("a row that the shorter order leaves out",
         sub(ME_GROUP, "            and after.at == {k: here for k, here in walk.at.items()\n"
                       "                             if k < end})\n",
             "            and all(here == walk.at[k] for k, here in after.at.items()))\n", 1)),
        # `series.series_of`.
        ("an order that a second step adds to",
         sub(ME_GROUP, "                and writers[id(walks[n - 1].output)] == 1\n", "", 1)),
        ("a loop of one trip",
         sub(ME_GROUP, "    if count < 2:\n", "    if not count:\n", 1)),
        ("the first series rather than the longest",
         sub(ME_GROUP, "    count, first = max(runs, default=(0, 0))\n",
             "    count, first = runs[0] if runs else (0, 0)\n", 1)),
        ("a part that one trip less takes",
         sub(ME_GROUP, "sum(each >= end for each in ends)", "sum(each > end for each in ends)", 1)),
        ("a row counted as free while it is read",
         sub(ME_GROUP, "        held = max(held, len(begun) + sum(row >= k for row in rows))\n",
             "        held = max(held, len(begun) + sum(row > k for row in rows))\n", 1)),
        # `slots.slot_series`, `slots._as_one`, `slots.slot_carry`: who has it
        # and what a lane holds for it.
        ("the loop whatever is asked for",
         sub(ME_GROUP, "    if (asked == 'off' or least is None\n",
             "    if (least is None\n", 1)),
        ("nobody but where it was measured",
         sub(ME_GROUP, "    least = 0 if asked == 'on' else _measured(SLOT_SERIES, context, None)\n",
             "    least = _measured(SLOT_SERIES, context, None)\n", 1)),
        ("the loop however short the code is",
         sub(ME_GROUP, "            or least and slot_code(section, plans) < least):\n",
             "            ):\n", 1)),
        ("the loop from the same code on for GB200 as for GH200",
         sub(ME_GROUP, "{'sm_100': 8000, 'sm_90': 7000}", "{'sm_100': 7000, 'sm_90': 7000}", 1)),
        ("the loop from the same code on for GH200 as for GB200",
         sub(ME_GROUP, "{'sm_100': 8000, 'sm_90': 7000}", "{'sm_100': 8000, 'sm_90': 8000}", 1)),
        ("the mixing left out of the code",
         sub(ME_GROUP, "            count += (operator_numbers(part) + len(mixed)\n",
             "            count += (operator_numbers(part)\n", 1)),
        ("a shuffle for a number of two registers",
         sub(ME_GROUP, "                      + part.dtype.size() // 4 * _shuffled(mixed))\n",
             "                      + _shuffled(mixed))\n", 1)),
        ("a shuffle for each product that reads the column",
         sub(ME_GROUP, "    return len({each[:4] for each in mixed if each[3] >= 0})\n",
             "    return len({each for each in mixed if each[3] >= 0})\n", 1)),
        ("a loop that no register file holds",
         sub(ME_GROUP, "    return series if one.registers <= most else None\n", "    return series\n", 1)),
        ("the rows that the first trip alone takes left out of what no memory has",
         sub(ME_GROUP, "        {operand: (set(head.reads[operand]) if unread(series.operand)\n"
                       "                   else set(series.rows))}, adds, assigns, head.first,\n",
             "        {operand: set(series.rows)}, adds, assigns, head.first,\n", 1)),
        ("the rows of a sum in whatever order",
         sub(ME_GROUP, "                ways.setdefault((last[cell], z, cell[0], -often[tile(cell)]\n"
                       "                                 if z == at else 0), set()).add(cell)\n",
             "                ways.setdefault((last[cell], z, cell[0], often[tile(cell)]\n"
             "                                 if z == at else 0), set()).add(cell)\n", 1)),
        # `multi_element.slots._in_series`: ahead of the loop.
        ("the entries of the small operands read on every trip",
         sub(ME_SECTION, "    _begun(head)\n    head.coefficients()\n", "    _begun(head)\n", 1)),
        ("rows held for all trips that the first alone takes",
         sub(ME_SECTION, "    if again:\n        head.reread()\n    cells = sorted(carried.plan.round)\n",
             "    cells = sorted(carried.plan.round)\n", 1)),
        # `_walked`: the parts of the walk.
        ("the whole walk on every trip",
         sub(ME_SECTION, "            taken = head.walk(step, rows, dict(sums), within)\n",
             "            taken = head.walk(step, rows, dict(sums))\n", 1)),
        ("the order ahead for a row that has no number",
         sub(ME_SECTION, "                else zero if i in written else head.order[1].get(i, zero)\n",
             "                else head.order[1].get(i, zero)\n", 1)),
        ("what a part has read there behind it",
         sub(ME_SECTION, "        with arms.then(), head.apart():\n", "        with arms.then():\n", 1)),
        ("a part of the walk counted for every trip",
         sub(ME_SECTION, "                         attrs=_trips_active(part.trips, series.trips))\n",
             "                         )\n", 1)),
        # `_leaves`: what an order does with its sums.
        ("the first order's results on every trip up to it",
         sub(ME_SECTION, "                'eq', BOOL, loop.induction, n, hint='in'), series.trips))\n",
             "                'le', BOOL, loop.induction, n, hint='in'), series.trips))\n", 1)),
        ("a sum handed on as the trip found it",
         sub(ME_SECTION, "            latest.update(_leaves(trip, b.op(\n",
             "            dict().update(_leaves(trip, b.op(\n", 1)),
        ("a sum that a trip found for one that it changed",
         sub(ME_SECTION, "    carried.values = {cell: left.get(cell, value)\n",
             "    carried.values = {cell: value\n", 1)),
        ("what the loop leaves of the sums taken for what it began from",
         sub(ME_SECTION, "    carried.values = {cell: found.get(cell, outside.get(cell))\n",
             "    carried.values = {cell: outside.get(cell, found.get(cell))\n", 1)),
        ("the results of an order counted for every trip",
         sub(ME_SECTION, "                         attrs=_trips_active(1, trips))\n",
             "                         )\n", 1)),
    ]),
}

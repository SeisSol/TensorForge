# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a cell hands over its faces and the predictor in one kernel, in the
slot form: which phase runs when, what each computes for itself, what is read
again and by which pointer (`tests/multi_element/test_slot_conditions.py`),
and results stored a row behind the other
(`tests/multi_element/test_slot_turned.py`)."""

from .edits import sub
from .files import GEN, ME_GROUP, ME_SECTION

GROUPS = {
    'joinedorder': ('tests/multi_element/test_slot_conditions.py -n 8', [
        # `element_group.order`.
        ("a list without conditions in another order than its own",
         sub(ME_GROUP, "    if section.flags:\n        section = _section(in_order(section), dtype)\n",
             "    if True:\n        section = _section(in_order(section), dtype)\n", 1)),
        ("a list with conditions in its own order",
         sub(ME_GROUP, "    if section.flags:\n        section = _section(in_order(section), dtype)\n", "", 1)),
        ("a phase ahead of those that read what it adds to",
         sub(ME_GROUP, "                    if writes[m] & (taken | given) or reads[m] & given})\n",
             "                    if writes[m] & (taken | given)})\n", 1)),
        ("a phase ahead of the one that writes what it reads",
         sub(ME_GROUP, "                    if writes[m] & (taken | given) or reads[m] & given})\n",
             "                    if writes[m] & given or reads[m] & given})\n", 1)),
        ("phases of one condition apart",
         sub(ME_GROUP, "            return _asks(steps[n][0]) != last, -latest, n\n",
             "            return -latest, n\n", 1)),
        ("what was computed last read last",
         sub(ME_GROUP, "            return _asks(steps[n][0]) != last, -latest, n\n",
             "            return _asks(steps[n][0]) != last, n\n", 1)),
        # `sums.computed_by_each`.
        ("a sum under a condition held for its copies",
         sub(ME_GROUP, "    products = computed_by_each(products)\n", "", 1)),
        ("a sum for every element computed by each copy of it",
         sub(ME_GROUP, "        if (not begun.when or begun.add or not held.is_tmp\n",
             "        if (begun.add or not held.is_tmp\n", 1)),
        ("a term for every element taken for one of the condition's",
         sub(ME_GROUP, "            and condition(product.when) == condition(begun.when)\n", "", 1)),
        ("half a sum's copy that computes all of it",
         sub(ME_GROUP, "            and terms[-1] < place\n", "", 1)),
        ("a copy that computes the sum of what was written since",
         sub(ME_GROUP, "            and not any(_reads(products[t], p.dest.tensor) for t in terms\n"
                       "                        for p in products[t + 1:place]))\n", "            )\n", 1)),
        ("the number that a copy multiplies by forgotten",
         sub(ME_GROUP, "dest=copied.dest, scalar=copied.second,\n", "dest=copied.dest,\n", 1)),
        ("each term of a sum in the stead of the ones ahead of it",
         sub(ME_GROUP, "        add=copied.add or n > 0, shift=copied.shift)\n",
             "        add=copied.add, shift=copied.shift)\n", 1)),
        # `element_group.read_again`, `_SlotTrip.reread`.
        ("a pass that reads again without a fence",
         sub(ME_SECTION, "                if reread and not single:\n                    trip.reread()\n", "", 1)),
        ("copies that read again without a fence",
         sub(ME_SECTION, "        if single and any(again):\n", "        if False:\n", 1)),
        ("what registers hold taken for read again",
         sub(ME_GROUP, "            if (mine - held.get(t, set())) & seen.get(t, set())))\n",
             "            if mine & seen.get(t, set())))\n", 1)),
        # `IRBuilder.bind_late`: the pointers of what conditions ask for.
        ("a pointer that few elements ask for read for all",
         sub(GEN, "        instruction.late = True\n", "        instruction.late = False\n", 1)),
        ("a pointer that every element asks for read where a condition holds",
         sub(ME_GROUP, "    return (some - always) & pointed\n", "    return some & pointed\n", 1)),
    ]),
    'slotturned': ('tests/multi_element/test_slot_turned.py -n 8', [
        # `element_group.turned`: which products are one.
        ("modes under two conditions gathered",
         sub(ME_GROUP, "            and _says(one.op) == _says(last.op))\n", "            )\n", 1)),
        ("modes of two matrices gathered",
         sub(ME_GROUP, "            and one.matrix.tensor is last.matrix.tensor\n", "", 1)),
        ("modes of other rows of the matrix gathered",
         sub(ME_GROUP, "            and _span(one.matrix, 0) == _span(last.matrix, 0)\n", "", 1)),
        ("a mode further on gathered with those ahead of the gap",
         sub(ME_GROUP, "            and one.op.add == last.op.add and one.modes[0] == last.modes[1]\n",
             "            and one.op.add == last.op.add\n", 1)),
        ("what is added gathered with what is assigned",
         sub(ME_GROUP, "            and one.op.add == last.op.add and one.modes[0] == last.modes[1]\n",
             "            and one.modes[0] == last.modes[1]\n", 1)),
        ("a matrix turned that another operation takes as it is stored",
         sub(ME_GROUP, "        plain = {t for run in runs for t in _as_stored(run)}\n", "        plain = set()\n", 1)),
        ("the modes of two tensors taken from one",
         sub(ME_GROUP, "                     if p[0].source.tensor is one.source.tensor\n                     and ",
             "                     if ", 1)),
        ("the number a mode is multiplied by forgotten",
         sub(ME_GROUP, "                    numbers[m, r] = 1.0 if known is None else known\n",
             "                    numbers[m, r] = 1.0\n", 1)),
        ("the modes of a second tensor in the stead of the first one's",
         sub(ME_GROUP, "            _unknown(part[0].factor), add=bool(out)))\n",
             "            _unknown(part[0].factor), add=False))\n", 1)),
        ("numbers of a mode taken for those of a column",
         sub(ME_GROUP, "        out.row_blocks = 1, int(out.bbox.sizes()[1])\n", "        out.row_blocks = None\n", 1)),
        # `slots.at_once`, `slots.rows_in_turn`.
        ("each row held to the last",
         sub(ME_GROUP, "    return (len(steps) > 0 and steps[0].dest.row_blocks is not None\n"
                       "            and steps[0].assigns)\n",
             "    return False\n", 1)),
        ("rows in the order they are stored in",
         sub(ME_GROUP, "    return sorted(turn, key=lambda i: (turn[i], i))\n", "    return sorted(turn)\n", 1)),
        # Who takes it.
        ("a lanes form that writes its columns",
         sub(ME_GROUP, "    other = next((t for t in section.outputs if stored_as(t) is not t), None)\n",
             "    other = None\n", 1)),
        ("rows of other sections asked for its kind",
         sub(ME_GROUP, "    if any(stored_as(tensor) is not tensor for tensor in section.outputs):\n",
             "    if False:\n", 1)),
    ]),
}

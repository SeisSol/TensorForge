# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Outputs that an element may leave out, in the group forms
(`tests/multi_element/test_optional_orders.py`): the section and the plan, for
which such an output lies in no memory, and the stores of the lowering."""

from .edits import sub, subs
from .files import ME_GROUP, ME_SECTION, ORACLE, SUBJECT

GROUPS = {
    'optionalorders': ('tests/multi_element/test_optional_orders.py -n 8', [
        # `element_group`: what a section knows of them.
        ('what every element has in its place left in the section',
         sub(ME_GROUP, '    for standing, output in held.values():\n'
                       '        out = [op.renamed(standing, output) for op in out]\n', '', 1)),
        ('a term of one alone taken for the copy into its place',
         sub(ME_GROUP, '        if [view.tensor.stands_for for view in op.reads()] == [\n'
                       '                op.writes().tensor]:\n',
             '        if [view.tensor.stands_for for view in op.reads()] == [output]:\n', 1)),
        ('a sum of one pass looked for in shared memory',
         sub(ME_GROUP, '            and _read_back(passes, carry, order)]\n', '            ]\n', 1)),
        ('what nothing reads left under its condition',
         sub(ME_GROUP, '        out.append(op.under(None))\n', '        out.append(op)\n', 1)),
        ('what an element need not have read for every element',
         sub(ME_GROUP, '            if (id(tensor) not in needed and not tensor.is_tmp\n',
             '            if (False and not tensor.is_tmp\n', 1)),
        ('what every element reads refused as what it need not have',
         sub(ME_GROUP, '            if (id(tensor) not in needed and not tensor.is_tmp\n',
             '            if (not tensor.is_tmp\n', 1)),
        ('an input that no pointer reaches refused as well',
         sub(ME_GROUP, '                    and tensor.addressing.kind.by_pointer()):\n', '                    ):\n', 1)),
        ('a sum onto what the element may not hold',
         sub(ME_GROUP, '        if p.add and not spans and t.optional:\n', '        if False:\n', 1)),
        ('one that may be left out read in memory',
         sub(ME_GROUP, '    return unstored(tensor) or tensor.optional\n', '    return unstored(tensor)\n', 1)),
        ('a sum that nothing else reads not taken up again',
         sub(ME_GROUP, '    return (sum(step.dest is tensor for step in section.steps) > 1\n'
                       '            or any(', '    return (any(', 1)),
        ('the lanes form reading one in memory',
         sub(ME_GROUP, '    lost = next((s.dest for s in section.steps if unread(s.dest)\n',
             '    lost = next((s.dest for s in section.steps if unstored(s.dest)\n', 1)),
        ('one that nothing takes up again refused by the lanes form',
         sub(ME_GROUP, '                 and taken_up(section, s.dest)), None)\n', '                 ), None)\n', 1)),
        ('a form that does not ask for a place',
         sub(ME_GROUP, '    if left_out is not None:\n', '    if False:\n', 1)),
        # Its place in the warp's shared memory.
        ('two places for one',
         sub(ME_GROUP, '    taken = _placed([x for x in found if id(x[0].tensor) not in there], taken,\n',
             '    taken = _placed(found, taken,\n', 1)),
        ('no place where it cannot grow',
         sub(ME_GROUP, '            taken = grown if len(grown) > len(others) else taken\n',
             '            taken = grown\n', 1)),
        ('a place that never grows',
         sub(ME_GROUP, '            taken = grown if len(grown) > len(others) else taken\n', '', 1)),
        ('a place that a pass reads taken for one of the stores alone',
         sub(ME_GROUP, '                        read=bool(back), asked=asked, ',
             '                        read=False, asked=asked, ', 1)),
        # The stores.
        ('stored through a null pointer',
         sub(ME_SECTION, '        if not tensor.optional:\n            return out\n',
             '        if True:\n            return out\n', 1)),
        ('a masked element\'s place written',
         sub(ME_SECTION, "        return place if out is None else self.builder.op(\n"
                         "            'and', BOOL, out, place, hint='in')\n", '        return place\n', 1)),
        ('no store of what lies there for the passes alone',
         sub(ME_SECTION, '        if trip.areas.writes(tensor):\n            return\n', '        return\n', 1)),
        ('a sector asked for where there is no place',
         sub(ME_SECTION, '                       predicate=self.stores(ask.tensor))\n',
             '                       predicate=self.mask)\n', 1)),
        ('a tile made whole out of memory',
         sub(ME_SECTION, '        if (claim is None or tensor.optional\n', '        if (claim is None\n', 1)),
        ('an order that no memory holds read there',
         sub(ME_SECTION, '        if unread(tensor) and (self.areas is None\n',
             '        if False and (self.areas is None\n', 1)),
        ('put into shared memory for nobody',
         sub(ME_SECTION, '        live = trip.takes() if area.read else trip.stores(tensor)\n',
             '        live = trip.takes()\n', 1)),
        ('put into shared memory for its place alone where a pass reads it',
         sub(ME_SECTION, '        live = trip.takes() if area.read else trip.stores(tensor)\n',
             '        live = trip.stores(tensor)\n', 1)),
        ('an output passed over where one element of the warp has no place',
         sub(ME_SECTION, "                '{0}', Operation.OR, Datatype.BOOL, self.mapping.width),\n",
             "                '{0}', Operation.AND, Datatype.BOOL, self.mapping.width),\n", 1)),
        ('an output looked at in a warp that has no place for it',
         sub(ME_SECTION, "        with b.if_(trip.any(b.op('ne', BOOL, mine, 0, hint='in'))):\n"
                         '            self.write_out(trip, area, mine)\n',
             '        self.write_out(trip, area, mine)\n', 1)),
        ('read out of shared memory for nobody',
         subs(ME_SECTION, ('            value = None if some else load(*source)\n',
                           '            value = load(*source)\n'),
              ('            if some:\n                # Most',
               '            if False:\n                # Most'))),
        ('a result by rows stored through a null pointer',
         sub(ME_SECTION, '        if not tensor.optional:\n            return self.writes\n',
             '        if True:\n            return self.writes\n', 1)),
        ('a result by rows added to what is not there',
         sub(ME_SECTION, "                'predicate': self.stores(tensor), 'other': 0.0}\n",
             "                'predicate': self.writes, 'other': 0.0}\n", 1)),
        # What the numbers are held against.
        ('a null pointer that is no zero as a number',
         sub(ORACLE, "        self.env['WORD'] = lambda p: 0 if p is None else p\n",
             "        self.env['WORD'] = lambda p: p\n", 1)),
        ('no pointer null',
         sub(ORACLE, '        if int(e) in self.mem.nulls.get(self.base, ()):\n            return None\n', '', 1)),
        ('every element with a place for all',
         sub(SUBJECT, "            alias: _rng('absent', alias, batch).permutation(batch) < batch // 2\n",
             "            alias: _rng('absent', alias, batch).permutation(batch) < 0\n", 1)),
    ]),
}

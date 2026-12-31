# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of the program's loops: those that each lane leaves for itself, and
what goes from one trip to the next."""

from .edits import sub
from .files import BUILD, CARRY, CORE, EMIT, ORACLE, PASSES

GROUPS = {}

#: What such a loop reads on every trip, and what may wait in it.
GROUPS['laneloops'] = ('tests/pir/test_lane_loops.py', [
    ('a fence in a loop that the lanes leave one by one',
     sub(EMIT, '        self._converged = converged and not s.each_lane()\n',
         '        self._converged = converged\n', 1)),
    ('the lanes never together again behind it',
     sub(EMIT, '                self._emit_body(s.regions[0].body, (name,))\n'
               '        finally:\n            self._work_scale, self._conve'
               'rged = scale, converged\n',
         '                self._emit_body(s.regions[0].body, (name,))\n'
         '        finally:\n            self._work_scale = scale\n', 1)),
    ('what no trip changes read on every trip',
     sub(PASSES, '        if t.op == Op.FOR or t.each_lane():\n',
         '        if t.op == Op.FOR:\n', 1)),
    ('the reads of an element taken ahead of all elements',
     sub(PASSES, '        if t.op == Op.FOR or t.each_lane():\n',
         '        if t.op == Op.FOR or t.op == Op.WHILE:\n', 1)),
    ('a read taken ahead of the exit it stands behind',
     sub(PASSES, '        left = left or s.op == Op.EXIT\n', '', 1)),
])

#: What goes from trip to trip, and arms that some of the trips take.
GROUPS['handedon'] = ('tests/pir/test_loop_carried.py', [
    ('a value made of what the trip has handed on already',
     sub(EMIT, '            if not written.isdisjoint(_NAMES.findall(src)):\n',
         '            if False:\n', 1)),
    ('what goes round a loop the same for all lanes',
     sub(BUILD, "            builder.value(t, hint=f'acc{i}', uniform=carried,\n",
         "            builder.value(t, hint=f'acc{i}',\n", 1)),
    ('what a loop leaves the same for all lanes',
     sub(BUILD, "            self.builder.value(t, hint=f'res{i}', "
                'uniform=self._carried,\n',
         "            self.builder.value(t, hint=f'res{i}',\n", 1)),
    ('what a branch leaves the same for all lanes',
     sub(BUILD, "            self.builder.value(t, hint=f'sel{i}', "
                'uniform=self._uniform,\n',
         "            self.builder.value(t, hint=f'sel{i}',\n", 1)),
    ('an arm that some trips take counted for all',
     sub(EMIT, '            self._work_scale = scale * trips[0] // '
               'trips[1]\n', '', 1)),
    ('what stands behind such an arm counted as the arm',
     sub(EMIT, '                self._work_scale = scale\n', '', 1)),
])

#: The registers of a loop that each lane leaves for itself, asked of a body
#: that is built by hand; and the oracle that runs its lanes.
GROUPS['ownloops'] = (
    'tests/pir/test_keep_own.py tests/oracle/test_oracle_block.py -n 4', [
        ('only what the vendor keeps',
         sub(CARRY, '        if leaving and not looped:\n',
             '        if leaving:\n', 1)),
        ('all of it where only the loop asks',
         sub(CARRY, '        if leaving and not looped:\n',
             '        if False:\n', 1)),
        ('a condition nobody knows that ends the question',
         sub(CARRY, '            plan = keeper._kept(body, alloc, '
                    'unsure=looped or apart)\n',
             '            plan = keeper._kept(body, alloc, unsure=apart)\n',
             1)),
        ('what may be written counted on',
         sub(CARRY, '                    (node, x.op is Op.STORE and (runs '
                    'or None), element))\n',
             '                    (node, x.op is Op.STORE, element))\n', 1)),
        ('no loop that each lane leaves',
         sub(CORE, '        return self.op == Op.WHILE and any(\n',
             '        return False and any(\n', 1)),
        ('lanes that leave a loop together',
         sub(ORACLE, "            elif kind == 'while' and looped and any(\n",
             "            elif kind == 'while' and False and any(\n", 1)),
        ('a condition that holds any number',
         sub(ORACLE, "            elif init and _BOOL_DECL.match(stmt):\n",
             '            elif False:\n', 1)),
    ])

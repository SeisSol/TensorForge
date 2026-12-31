# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of the pass that forms what one arm of a selection alone needs
under the selection's condition."""

from .edits import sub
from .files import ABSTR, ARMS, PIPE

GROUPS = {}

#: What goes with an arm and what stays, asked of bodies put together by hand.
GROUPS['arms'] = ('tests/pir/test_arms.py -n 4', [
    ('a branch that does not pay',
     sub(ARMS, '            if max(weights) < self.least:\n',
         '            if False:\n', 1)),
    ('no branch where it just pays',
     sub(ARMS, 'LEAST = 16\n', 'LEAST = 17\n', 1)),
    ('a root of a double taken for one of a single',
     sub(ARMS, '    return WEIGHTS.get(fn, (0, 0))[base is not None and '
               'base.size() > 4]\n',
         '    return WEIGHTS.get(fn, (0, 0))[0]\n', 1)),
    ('a branch around instructions',
     sub(ARMS, '    return WEIGHTS.get(fn, (0, 0))[',
         '    return WEIGHTS.get(fn, (1, 1))[', 1)),
    ('a loop that weighs what one trip does',
     sub(ARMS, '        trips = len(range(lo, hi, step))\n',
         '        trips = 1\n', 1)),
    ('the arms under each other\'s condition',
     sub(ARMS, '                    for n, arm in zip((1, 2), arms)),\n',
         '                    for n, arm in zip((2, 1), arms)),\n', 1)),
    ('no branches in an arm',
     sub(ARMS, '                bodies = [self.stmts(tuple(r.body)) '
               'for r in s.regions]\n',
         '                bodies = [r.body for r in s.regions]\n', 1)),
    ('what somebody else reads formed for one arm',
     sub(ARMS, '                if i not in gone and not (i == at and '
               'v.id == arm.id):\n',
         '                if False:\n', 1)),
    ('what both arms are formed for one',
     sub(ARMS, '        if not isinstance(arm, Value) or arm.id in others:\n',
         '        if not isinstance(arm, Value):\n', 1)),
    ('a register written for one arm that is read behind the selection',
     sub(ARMS, '            if image not in facts.declared or any(\n'
               '                    i not in gone for i in behind):\n',
         '            if image not in facts.declared:\n', 1)),
    ('a register written for one arm that the next trip reads',
     sub(ARMS, '            if image not in facts.declared or any(\n',
         '            if any(\n', 1)),
    ('a register read behind the one who writes it next',
     sub(ARMS, '        return not (reads or writes) or not any(\n',
         '        return True or not any(\n', 1)),
    ('a register named by a symbol that nobody reads',
     sub(ARMS, '            for v in {*deep_uses(s), *(a.base.id for a in '
               'accesses\n'
               '                                       if a.space is '
               'MemSpace.REGISTER\n'
               '                                       and '
               'isinstance(a.base, Value))}:\n',
         '            for v in deep_uses(s):\n', 1)),
    ('a value that raw text names',
     sub(ARMS, '            if any(str(v) in self.named for v in x.target):\n',
         '            if False:\n', 1)),
    ('a register that raw text names',
     sub(ARMS, "                    and not named & {str(s.target[0]),\n"
               "                                     "
               "str(s.attr('extern'))}):\n",
         '                    ):\n', 1)),
    ('a register that a comment names kept ahead',
     sub(ARMS, '            if x.op in Op.RAW and x.text and not '
               'is_comment(x):\n',
         '            if x.op in Op.RAW and x.text:\n', 1)),
    ('memory read under the condition',
     sub(ARMS, '                    a.space is not MemSpace.REGISTER for a in '
               'x.accesses):\n',
         '                    False for a in x.accesses):\n', 1)),
    ('a loop of one trip left as it is',
     sub(ARMS, '            if not self._once(s):\n',
         '            if True:\n', 1)),
    ('a loop of three trips written out once',
     sub(ARMS, '        return (lo + step >= hi and len(region.args) == 1\n',
         '        return (len(region.args) == 1\n', 1)),
    ('branches for the lanes of an explicit vector',
     sub(ABSTR, '    if options.branch_arms and not _explicit_simd(context):'
                '\n', '    if options.branch_arms:\n', 1)),
])

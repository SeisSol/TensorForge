# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the forms over several elements hold of a tensor that several
operations write and read (`tests/multi_element/test_random_lists.py`)."""

from .edits import sub
from .files import ME_GROUP, ME_SECTION

GROUPS = {
    # The lists of a few operations the lanes' forms were wrong on, and what
    # no form over several elements takes.
    'lists': (
        'tests/multi_element/test_random_lists.py -n 8', [
            ('what a copy adds to the output not held',
             sub(ME_SECTION, '        if dest is trip.holds:\n'
                             '            trip.acc.update(values)\n', '', 1)),
            ('a row no product wrote taken for zero',
             sub(ME_SECTION, '                x = (trip.acc[(i, j)] if held '
                             'and (i, j) in trip.acc\n',
                 '                x = (trip.acc.get((i, j)) if held\n', 1)),
            ('a row no product wrote not read by the pass',
             sub(ME_GROUP, '                read = rows - (mine if '
                           'p.first.tensor is output else set())\n',
                 '                read = (set() if p.first.tensor is output '
                 'else rows)\n', 1)),
            ("a step's columns taken for all that the lanes hold",
             sub(ME_SECTION, '        if product.cols == self.cones.breadth('
                             'step):\n',
                 '        if product.cols == step.cols:\n', 1)),
            ("a later step's columns taken for all an intermediate has",
             sub(ME_GROUP, '        return step.cols if prior is None else '
                           'self.breadth(prior)\n',
                 '        return step.cols\n', 1)),
            ('a column read that the tensor does not have',
             sub(ME_SECTION, '        if col is not self.col or first == c0 '
                             'and end >= c1:\n', '        if True:\n', 1)),
            ("a pass's column of such a tensor taken for the next one's",
             sub(ME_SECTION, '                trip.small, trip.narrow = {}, '
                             '{}\n', '                trip.small = {}\n', 1)),
            ('a copy of some columns in a phase of more',
             sub(ME_GROUP, '                if p.cols != cols:\n',
                 '                if False:\n', 1)),
            ('a copy onto some columns of an intermediate',
             sub(ME_GROUP, '        if p.cols != (cones.breadth(step) if few '
                           'else cones.cols):\n',
                 '        if p.cols != cones.cols and not few:\n', 1)),
            ("copies alone at another phase's lanes",
             sub(ME_GROUP, '            or alone - {taken[0].mapping.'
                           'quantities}):\n', '            or False):\n', 1)),
            ('a coefficient for a column the product leaves out',
             sub(ME_GROUP, '               >= product.depth[1] for lane, q in '
                           'enumerate(brought))\n',
                 '               >= 1000 for lane, q in enumerate(brought))\n',
                 1)),
            ('the row of a lane that a shuffle brings nothing',
             sub(ME_GROUP, '    return any(first + (q if q >= 0 else lane % '
                           'mapping.lanes)\n', '    return any(first + q\n',
                 1)),
            ('a coefficient past the last column of the small operand',
             sub(ME_SECTION, '            index = self.anchored(_address(b, '
                             'small, row, self.narrowed(\n'
                             '                small, self.column)))\n',
                 '            index = self.anchored(_address(b, small, row, '
                 'self.column))\n', 1)),
            ('a value nothing reads computed',
             sub(ME_GROUP, '        if not products[n].add:\n'
                           '            needed.discard(id(dest))\n', '', 1)),
            ('an add into what another phase computes',
             sub(ME_GROUP, '        if (step.dest.is_tmp and not step.assigns'
                           '\n                and cones.prior(step) is '
                           'None):\n', '        if False:\n', 1)),
            ("the lane's own column under the key of one it mixes",
             sub(ME_SECTION, "            key = (id(product.second.tensor), "
                             "row, ('col', self.slot))\n",
                 '            key = (id(product.second.tensor), row, '
                 'self.slot)\n', 1)),
            ("an add beyond what a result's assignment writes",
             sub(ME_GROUP, '              and not _within(spans, _written(p)'
                           ')):\n',
                 '              and False):\n', 1)),
            ("an add beyond what an intermediate's assignment writes",
             sub(ME_GROUP, '            elif not _within(spans, _written(p)'
                           '):\n',
                 '            elif False:\n', 1)),
            ('a result assigned again added to',
             sub(ME_GROUP, '        if not p.add and spans:\n',
                 '        if False:\n', 1)),
            ('an intermediate assigned again read where it was written '
             'before',
             sub(ME_GROUP, '            spans = assigned.setdefault(id(t), '
                           '[])\n            if not p.add:\n',
                 '            spans = assigned.setdefault(id(t), [])\n'
                 '            if False:\n', 1)),
            ('a mixing product onto what a lane holds a column of',
             sub(ME_GROUP, '        if prior is not None and step.kind is '
                           'Kind.MIXING:\n', '        if False:\n', 1)),
            ('a sum of two kinds under the condition of the lanes past the '
             'outputs',
             sub(ME_GROUP, '        if rows * (step.cols[1] - step.cols[0]) '
                           '% WARP_LANES:\n', '        if False:\n', 1)),
            ('a value of what a tensor was computed behind its update',
             sub(ME_GROUP, '    if late is not None:\n', '    if False:\n',
                 1)),
            ('a tensor read by the passes that write it',
             sub(ME_GROUP, '    if any(t is dest for step in section.steps '
                           'for t in step.reads()):\n', '    if False:\n',
                 1)),
            ("a barrier in the trips of a matrix step's warps",
             sub(ME_GROUP, '        if step.lowering in MATRIX_LOWERINGS:\n'
                           '            return (', '        if False:\n'
                 '            return (', 1)),
            ('no sum of two kinds in whole warps',
             sub(ME_GROUP, '        if rows * (step.cols[1] - step.cols[0]) '
                           '% WARP_LANES:\n', '        if True:\n', 1)),
        ]),
}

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
             sub(ME_SECTION, '        if dest is trip.holds and masked:\n'
                             '            trip.acc.update(values)\n'
                             '        elif dest is trip.holds:\n',
                 '        if dest is trip.holds and not masked:\n', 1)),
            ("a scaled copy over its source's stored rows",
             sub(ME_SECTION, '                     int(p.first.bbox.upper()'
                             '[0]))\n',
                 '                     int(source.bbox.upper()[0]))\n', 1)),
            ('a row no product wrote taken for zero',
             sub(ME_SECTION, '                x = (trip.acc[(i, j)] if held '
                             'and (i, j) in trip.acc\n',
                 '                x = (trip.acc.get((i, j)) if held\n', 1)),
            ('a row no product wrote not read by the pass',
             sub(ME_GROUP, '                read = rows - (here if '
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
             sub(ME_SECTION, '        if col is not self.col or span is None:\n', '        if True:\n', 1)),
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
    # The terms of a sum in one order, whichever a kernel states them in (`sums`): what each of the three rules asks.
    'sums': ('tests/multi_element/test_sums.py -n 4', [
        ('a sum in a tensor that the kernel hands over',
         sub(ME_GROUP, '        if (not written or behind == len(out) or out[behind].add\n',
             '        if (not written or behind < len(out) and out[behind].add\n', 1)),
        ('a sum in a tensor that is added to further on',
         sub(ME_GROUP, '        if (not written or behind == len(out) or out[behind].add\n',
             '        if (not written or behind == len(out)\n', 1)),
        ('a sum in a tensor whose next value is made of it',
         sub(ME_GROUP, '                or _reads(out[behind], held)\n', '', 1)),
        ('a sum in a tensor that is assigned in part',
         sub(ME_GROUP, '                or not _inside(SubTensor(held), out[behind].dest)):\n',
             '                ):\n', 1)),
        ('a sum in a tensor of which a value was assigned',
         sub(ME_GROUP, '        if (all(out[m].add and not out[m].shift\n', '        if (all(not out[m].shift\n', 1)),
        ('a sum in a tensor, of rows that the copy leaves',
         sub(ME_GROUP, '                and _inside(out[m].dest, copied.first) for m in written)\n',
             '                for m in written)\n', 1)),
        ('a sum in a tensor that something reads before it is copied',
         sub(ME_GROUP, '                and not any(_reads(p, held) or _touches(p, dest)\n'
                       '                            for p in between)):\n',
             '                and not any(_touches(p, dest)\n                            for p in between)):\n', 1)),
        ('a sum in a tensor, its intermediate in use',
         sub(ME_GROUP, '                and not any(_reads(p, held) or _touches(p, dest)\n'
                       '                            for p in between)):\n',
             '                and not any(_reads(p, held)\n                            for p in between)):\n', 1)),
        ('a late term of an order that is read again',
         sub(ME_GROUP, '        if (late and _next(out, n + 1, held) == len(out)\n', '        if (late\n', 1)),
        ('a late term of an order, in rows that the copy leaves',
         sub(ME_GROUP, '                and all(_inside(out[m].dest, copied.first) for m in late)\n', '', 1)),
        ('a late term of an order that is read between',
         sub(ME_GROUP, '                and not any(_reads(p, held) or _touches(p, dest)\n'
                       '                            for p in out[late[0]:n])):\n',
             '                and not any(_touches(p, dest)\n                            for p in out[late[0]:n])):\n',
             1)),
        ('a late term of an order, the tensor in use',
         sub(ME_GROUP, '                and not any(_reads(p, held) or _touches(p, dest)\n'
                       '                            for p in out[late[0]:n])):\n',
             '                and not any(_reads(p, held)\n                            for p in out[late[0]:n])):\n',
             1)),
        ('a late term of an intermediate',
         sub(ME_GROUP, '                or not unstored(held) or dest.is_tmp or not _bare(copied)):\n',
             '                or dest.is_tmp or not _bare(copied)):\n', 1)),
        ('a late term of an order copied into an intermediate',
         sub(ME_GROUP, '                or not unstored(held) or dest.is_tmp or not _bare(copied)):\n',
             '                or not unstored(held) or not _bare(copied)):\n', 1)),
        ('a copy with a factor taken for one without',
         sub(ME_GROUP, '                or copied.second is not None or held.is_tmp\n',
             '                or held.is_tmp\n', 1)),
        ('a late term copied with a factor',
         sub(ME_GROUP, '        if (copied.kind is not Kind.SCALE or copied.second is not None\n'
                       '                or not unstored(held)',
             '        if (copied.kind is not Kind.SCALE\n                or not unstored(held)', 1)),
        ('a sum begun by what was, though its first product has all',
         sub(ME_GROUP, '        if (copied.add or _inside(copied.dest, out[begin].dest)\n',
             '        if (copied.add\n', 1)),
        ('what was, written between the products and the copy',
         sub(ME_GROUP, '        if (base < len(out) and _starts(out[base], copied) and not any(\n'
                       '                _reads(out[base], p.dest.tensor) for p in out[begin:base])):\n',
             '        if base < len(out) and _starts(out[base], copied):\n', 1)),
        ('what was, added to a sum that is assigned',
         sub(ME_GROUP, '            out[place] = dataclasses.replace(copied, add=True)\n', '', 1)),
        ('what was, in some of the rows',
         sub(ME_GROUP, '            and _inside(copied.first, product.first))\n', '            )\n', 1)),
        ('what was an intermediate',
         sub(ME_GROUP, '            and not product.first.tensor.is_tmp\n', '', 1)),
        ('a term moved past what computes it',
         sub(ME_GROUP, '    return (_reads(product, earlier.dest.tensor)\n'
                       '            or _touches(earlier, product.dest.tensor))\n',
             '    return _touches(earlier, product.dest.tensor)\n', 1)),
        ('a product moved past one that reads what it replaces',
         sub(ME_GROUP, '            or _touches(earlier, product.dest.tensor))\n',
             '            or earlier.dest.tensor is product.dest.tensor)\n', 1)),
        ('a product moved past one with the same result',
         sub(ME_GROUP, '            or _touches(earlier, product.dest.tensor))\n',
             '            or _reads(earlier, product.dest.tensor))\n', 1)),
        ('what was, ahead of a product of the sum before',
         sub(ME_GROUP, '                or any(_touches(p, dest) for p in out[begin:place])):\n',
             '                ):\n', 1)),
        ('nothing moved ahead of the products',
         sub(ME_GROUP, '        out[begin:place] = [out[m] for m in ahead + rest]\n', '', 1)),
        ('no sum formed in its result',
         sub(ME_GROUP, '        formed_in_the_result([products[n] for n in read]))))\n',
             '        [products[n] for n in read])))\n', 1)),
        ('no late term taken by the tensor',
         sub(ME_GROUP, '    products = begun_by_what_was(ended_in_memory(_unstored_orders(\n'
                       '        formed_in_the_result([products[n] for n in read]))))\n',
             '    products = begun_by_what_was(_unstored_orders(\n'
             '        formed_in_the_result([products[n] for n in read])))\n', 1)),
        ('no sum begun by what was',
         sub(ME_GROUP, '    products = begun_by_what_was(ended_in_memory(_unstored_orders(\n'
                       '        formed_in_the_result([products[n] for n in read]))))\n',
             '    products = ended_in_memory(_unstored_orders(\n'
             '        formed_in_the_result([products[n] for n in read])))\n', 1)),
        ('an operation called by its place among those that are needed',
         sub(ME_GROUP, '    number = {id(p.descr): n for n, p in enumerate(products)}\n'
                       '    why = _held_back(products)\n    if why:\n        return None, why\n'
                       '    products = computed_by_each(products)\n'
                       '    read = _read_later(products)\n',
             '    products = computed_by_each(products)\n'
             '    read = _read_later(products)\n    number = {id(products[m].descr): n for n, m in enumerate(read)}\n',
             1)),
    ]),
}

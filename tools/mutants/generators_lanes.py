# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of the kernels that have a lane for each point
(`lanes.a_lane_a_point`)."""

from .edits import sub
from .files import CARRY, GEN, LANES, TARGET, THREADS

GROUPS = {}

GROUPS['pointlanes'] = ('tests/generators/test_point_lanes.py -n 4', [
    # -- which kernels
    ('a product taken for a sum of points',
     sub(LANES, '    if (isinstance(op, MultilinearDescr) and op.target\n'
                '            and all(axis >= 0 for axes in op.target for axis '
                'in axes)\n',
         '    if (isinstance(op, MultilinearDescr) and op.target\n', 1)),
    ('no product taken for a scaling',
     sub(LANES, '    if (isinstance(op, MultilinearDescr) and op.target\n',
         '    if (False and op.target\n', 1)),
    ('what the kernel computes read along another axis',
     sub(LANES, '            if not axes or axes[0] != 0 or 0 in axes[1:]:\n',
         '            if False:\n', 1)),
    ('what the kernel computes read by the next lane',
     sub(LANES, '            if begins.setdefault(id(tensor), begin) != '
                'begin:\n',
         '            if False:\n', 1)),
    ('what the caller gives asked for its rows',
     sub(LANES, '            if id(tensor) not in written:\n',
         '            if False:\n', 1)),
    ('more points than a block has threads',
     sub(LANES, '            or not 0 < rows <= '
                'context.target.hw.max_threads_per_block\n',
         '            or not 0 < rows\n', 1)),
    ('sub-groups that end with the row of their group',
     sub(TARGET, "        return self.backend in ('cuda', 'hip')\n\n"
                 '    def sync_mult(',
         '        return True\n\n    def sync_mult(', 1)),
    ('a count of lanes that was asked for overruled',
     sub(GEN, "    if ('lanes_per_mult' in "
              'self._context.get_asked_options().asked()\n'
              '        or self._stack > 1):\n'
              '      return None\n    return lane_config.a_lane_a_point(',
         '    if self._stack > 1:\n'
         '      return None\n    return lane_config.a_lane_a_point(', 1)),
    ('barriers of the builders between lanes of several waves',
     sub(LANES, ' or not options.enable_sync_block_opt\n', '\n', 1)),
    ('sums and products a lane a point',
     sub(LANES, '            or not _dear(descr_list) or not _of_their_own(',
         '            or not _of_their_own(', 1)),
    ('a loop no reason for a lane a point',
     sub(LANES, '    return any(isinstance(descr, RepeatDescr) or any(\n',
         '    return any(any(\n', 1)),
    ('a function no reason for a lane a point',
     sub(LANES, '            op.op in WEIGHTS or isinstance(op.op, Function))\n',
         '            isinstance(op.op, Function))\n', 1)),
    # -- how many of them in a block
    ('blocks of one wave',
     sub(GEN, '            if mults * self._num_threads >= 2 * wave\n',
         '            if mults * self._num_threads >= wave\n', 1)),
    ('waves that have to be full',
     sub(GEN, '            and idle(mults) <= 1 / 32]\n',
         '            and idle(mults) <= 0]\n', 1)),
    ('one element where no block is full enough',
     sub(GEN, '      return min(blocks, key=idle)\n', '      return 1\n', 1)),
    ('blocks as large as the device takes',
     sub(GEN, '    threads = (min(self._max_threads, '
              'lane_config.APART_WAVES * wave)\n'
              '               if small else self._max_threads)\n',
         '    threads = self._max_threads\n', 1)),
    ('an element wider than a small block in none',
     sub(GEN, '    blocks = range(1, max(1, threads // self._num_threads) + '
              '1)\n',
         '    blocks = range(1, threads // self._num_threads + 1)\n', 1)),
    ('the smallest of the small blocks',
     sub(GEN, '    return full[-1 if small else 0]\n',
         '    return full[0]\n', 1)),
    ('the largest of the large blocks',
     sub(GEN, '    return full[-1 if small else 0]\n',
         '    return full[-1]\n', 1)),
    ('small blocks where nobody measured them',
     sub(LANES, "    return target.backend == 'cuda'\n", '    return True\n',
         1)),
    ('the registers of a block that is alone',
     sub(GEN, '    return max(1, lane_config.APART_HELD // waves)\n',
         '    return 1\n', 1)),
    ('no block of more waves than are to be held',
     sub(GEN, '    return max(1, lane_config.APART_HELD // waves)\n',
         '    return lane_config.APART_HELD // waves\n', 1)),
    ('the registers of several blocks for lanes that meet',
     sub(GEN, '    if not self._lanes_apart or not lane_config.'
              'in_small_blocks(target):\n',
         '    if not lane_config.in_small_blocks(target):\n', 1)),
    ('the blocks that were asked for overruled',
     sub(GEN, "    if asked != 'auto':\n      return asked\n    target",
         "    if asked == 0:\n      return asked\n    target", 1)),
    ('a block sized for lanes that meet',
     sub(GEN, '    if self._lanes_apart:\n      policy.set_apart()\n', '', 1)),
    ('a group of waves for multiplications of their own',
     sub(THREADS, '        return (self.threads if self.apart\n'
                  '                else self.threads * self.wave // '
                  'self.unit)\n',
         '        return self.threads * self.wave // self.unit\n', 1)),
    ('the lanes dealt out over the waves',
     sub(THREADS, '        return self.threads if self.apart else '
                  'gcd(self.threads, self.wave)\n',
         '        return gcd(self.threads, self.wave)\n', 1)),
    ('a multiplication of their own in several waves',
     sub(THREADS, '        return self.apart or (self.threads <= self.wave\n',
         '        return (self.threads <= self.wave\n', 1)),
    # -- and how many at a launch
    ('a small batch in the largest blocks',
     sub(GEN, '        elif self._block_at_launch():\n',
         '        elif False:\n', 1)),
    ('blocks that wait for the ones ahead of them',
     sub(GEN, '              or self._lanes_apart\n'
              '              and lane_config.in_small_blocks('
              'self._context.target))\n',
         '              or False)\n', 1)),
    ('a device that nobody asks how many blocks it holds',
     sub(GEN, '        elif bounded or self._block_at_launch():\n',
         '        elif bounded:\n', 1)),
    ('more blocks than the device holds where they loop',
     sub(GEN, '          if bounded:\n'
              "            num_blocks = f'std::min(gridsize, {num_blocks})'\n",
         '', 1)),
    ('lanes that meet in a block that the launch sizes',
     sub(GEN, '    return (self._lanes_apart and self._launch.mults_per_block > 1\n',
         '    return (self._launch.mults_per_block > 1\n', 1)),
    ('one element a block for the launch to divide',
     sub(GEN, '    return (self._lanes_apart and self._launch.mults_per_block > 1\n',
         '    return (self._lanes_apart\n', 1)),
    ('processors that nobody counts',
     sub(GEN, "            and self._context.target.lexic.multiprocessor_count('n')\n"
              '            is not None\n', '', 1)),
    ('a body that knows its block in another',
     sub(GEN, '            and all(self._launch_read(section)[0] is None\n'
              '                    for section in self._sections))\n', '            )\n', 1)),
    ('as many blocks as full ones',
     sub(GEN, "          num_blocks = f'({stacks} + mults - 1) / mults'\n",
         "          num_blocks = blocks\n", 1)),
    ('the block that was planned under the grid of smaller ones',
     sub(GEN, "          block_y = 'mults'\n", '', 1)),
    # -- what only the body says
    ('lanes that wait for each other at the end of an element',
     sub(GEN, '        if self._persistent_threading and not '
              'self._lanes_apart:\n',
         '        if self._persistent_threading:\n', 1)),
    ('a barrier of a part of the waves',
     sub(GEN, '      if self._lanes_apart:\n'
              "        raise LanesMeet('a barrier",
         "      if False:\n        raise LanesMeet('a barrier", 1)),
    ('what one lane hands to others taken for its own',
     sub(GEN, '    if self._lanes_apart and any(\n', '    if False and any(\n',
         1)),
    ('no kernel where lanes would have to meet',
     sub(GEN, '      raise (LanesMeet if self._lanes_apart else '
              'GenerationError)(\n',
         '      raise GenerationError(\n', 1)),
    ('what is held under a condition nobody knows in memory',
     sub(CARRY, '            plan = keeper._kept(body, alloc, '
                'unsure=looped or apart)\n',
         '            plan = keeper._kept(body, alloc, unsure=looped)\n', 1)),
    ('a second kernel on fewer lanes than points',
     sub(GEN, '    if holder is None or self._lanes_apart:\n',
         '    if holder is None:\n', 1)),
])

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The host oracle itself (`tests/oracle`)."""

from pathlib import Path

from .edits import sub
from .files import (BLIND_TESTS, ORACLE)

GROUPS = {
    # The host oracle runs the block: every multiplication's threads take
    # their share of what the block copies, and an integer quotient is one.
    'oracleblock': ('tests/oracle/test_oracle_block.py', [
        ('an opaque zero behind a name alone',
         sub(ORACLE, r"opaqueZeroAfter\s*\(', 'ZEROAFTER(', e)",
             r"opaqueZeroAfter\s*\(\s*\w+\s*\)', '0', e)", 1)),
        ('every multiplication run as the first',
         sub(ORACLE, '                                    mult=mult, block=cta, grid=grid)',
             '                                    mult=0, block=cta, grid=grid)', 1)),
        ('an integer quotient left a fraction',
         sub(ORACLE, '        q = abs(a) // abs(b)\n        return q if (a >= 0) == (b >= 0) else -q\n',
             '        return a / b\n', 1)),
        ('a remainder signed like the divisor',
         sub(ORACLE, '        return a - b * _cdiv(a, b)\n', '        return a % b\n', 1)),
    ]),

    # What the host oracle holds behind a run: nothing of its lanes, and of
    # what it read of the texts all or nothing.
    'oraclememory': ('tests/oracle/test_oracle_memory.py', [
        ('what was read of the texts held for good',
         sub(ORACLE, '_compiled.cache_info().currsize) <= KEPT:',
             '_compiled.cache_info().currsize) >= 0:', 1)),
        ('the translations held, and the texts they name dropped',
         sub(ORACLE, '    for read in (_compiled, _mma_statement, _wgmma_statement, _dpp_statement,',
             '    for read in (_mma_statement, _wgmma_statement, _dpp_statement,', 1)),
        ('the texts dropped, and the numbers they go by held',
         sub(ORACLE, '    for kept in (_PLAIN, _WAVE_TEXTS, _WAVE_KEYS):',
             '    for kept in (_PLAIN, _WAVE_TEXTS):', 1)),
        ('the lanes of a block left to the collector',
         sub(ORACLE, '                _let_go(interps)\n',
             '                pass\n', 1)),
        ('the names of a lane cleared, and the lane left to the others',
         sub(ORACLE, '        vars(lane).clear()\n', '', 1)),
        ('a lane that runs alone left to the collector',
         sub(ORACLE, '        _let_go([interp])\n', '', 1)),
        ('a declaration without a value read by every lane',
         sub(ORACLE, "            if not m.group('ptr'):\n"
             '                _PLAIN[text]',
             "            if init and not m.group('ptr'):\n"
             '                _PLAIN[text]', 1)),
        ('a declaration without a value that leaves what the trip before set',
         sub(ORACLE, '        result = self.ev(value) if value else 0.0\n',
             '        result = (self.ev(value) if value\n'
             '                  else self.env.get(target, 0.0))\n', 1)),
    ]),

    # A table of the generated file has an end on the host oracle, and a
    # beginning.
    'oracletables': ('tests/oracle/test_oracle_tables.py', [
        ('a table held as a list, an index below 0 counted from its end',
         sub(ORACLE, '        env.setdefault(name, Table(numbers))\n',
             '        env.setdefault(name, list(numbers))\n', 1)),
        ('a read past the end left to Python',
         sub(ORACLE, '        if not -len(self.ahead) <= i < len(self):\n',
             '        if not -len(self.ahead) <= i:\n', 1)),
        ('a read ahead of the first number left to Python',
         sub(ORACLE, '        if not -len(self.ahead) <= i < len(self):\n',
             '        if not i < len(self):\n', 1)),
        ('the address of a number taken for the address of the table',
         sub(ORACLE, '    return p + i if isinstance(p, (Ptr, Table)) else p\n',
             '    return p + i if isinstance(p, Ptr) else p\n', 1)),
        ('an operand that nobody declares read all the same',
         sub(ORACLE, "    for name in found(r'\\b(m\\d+)\\b', body) if taken else ():\n",
             '    for name in ():\n', 1)),
        ('a body without a head taken for a kernel',
         sub(ORACLE, "    taken = head and not re.search(r'\\(\\s*\\)\\s*$', head)\n",
             '    taken = head\n', 1)),
        ('a declaration in a comment taken for one',
         sub(ORACLE, "    body = _COMMENT.sub('', src[len(head):])\n",
             '    body = src[len(head):]\n', 1)),
        ('a comparison taken for a declaration',
         sub(ORACLE, "                or re.search(rf'\\b{name}\\s*=[^=]', body)):\n",
             "                or re.search(rf'\\b{name}\\s*=', body)):\n", 1)),
        ('a value used behind the braces that declare it',
         sub(ORACLE, '            if homes.setdefault(name, within[-1]) not in within:\n',
             '            if False:\n', 1)),
        ('two blocks of one depth taken for one',
         sub(ORACLE, '        within = (*within, next(scopes))\n',
             '        within = (*within, len(within))\n', 1)),
        ('what the head of a loop declares left to the block around it',
         sub(ORACLE, "            inner = (*within, next(scopes)) if kind == 'for' else within\n",
             '            inner = within\n', 1)),
        ('the numbers ahead of an address forgotten',
         sub(ORACLE, '        return Table(numbers[first:], numbers[:first])\n',
             '        return Table(numbers[first:])\n', 1)),
        ('an address anywhere',
         sub(ORACLE, '        if not 0 <= first <= len(numbers):\n',
             '        if False:\n', 1)),
        ('no address behind the last number',
         sub(ORACLE, '        if not 0 <= first <= len(numbers):\n',
             '        if not 0 <= first < len(numbers):\n', 1)),
    ]),

    # Whom a barrier meets, in the host oracle: a warp's lanes, the warps of
    # one named barrier, or the block -- and everyone it waits for arriving.
    'barrierreach': ('tests/oracle/test_races.py tests/lowering/test_rank0_operands.py', [
        ('a warp barrier meeting every lane that executes it',
         sub(ORACLE, "        if reach[0] == 'block':\n"
                     "            return [(lanes, self.interps, {})]\n",
             "        if reach[0] in ('block', 'warp'):\n"
             "            return [(lanes, self.interps, {})]\n", 1)),
        ('a lane that skips a barrier never missed',
         sub(ORACLE, '                if missing:\n'
                     '                    tracker.arrival(missing[0], len(present))',
             '                if False:\n'
             '                    tracker.arrival(missing[0], len(present))', 1)),
        ('a count the warps do not fill never noticed',
         sub(ORACLE, '                if counted != len(warps) * warp:',
             '                if False:', 1)),
        ("a warp barrier's mask read as the whole warp",
         sub(ORACLE, "            mask_of = (lambda it: int(it.ev(reach[1])) & 0xffffffff) \\\n"
                     "                if reach[1] else (lambda it: 0xffffffff)",
             "            mask_of = (lambda it: 0xffffffff)", 1)),
        ('an operand passed by value read as a pointer',
         sub(ORACLE, '        env.setdefault(name, mem.read(name, 0))',
             '        pass', 1)),
    ]),

    # The host oracle's reads across the lanes of an expression the emitter
    # inlined.
    'lanereads': ('tests/oracle/test_vector_oracle.py -k expression', [
        ('an expression read across taken in the reading lane',
         sub(ORACLE, '            return peer.ev(_WAVE_TEXTS[int(name)])\n',
             '            return self.ev(_WAVE_TEXTS[int(name)])\n', 1)),
        ('an expression of the template form not read at all',
         sub(ORACLE, '            if not isinstance(name, str):\n'
                     '                return self.ev(_WAVE_TEXTS[int(name)])\n', '', 1)),
        ('an expression read across taken for a name',
         sub(ORACLE, "        if re.fullmatch(r'\\w+', text):", '        if True:', 1)),
    ]),

    # The host oracle's arms of an `if` as coroutines that hand over at a
    # pending ring wait (`kernel_eval.Lockstep._arms`, `COROUTINE_ARMS`).
    'oraclearms': ('tests/oracle/test_oracle_roles.py tests/multi_element/test_mbarrier_ring.py', [
        ('a pending ring wait not seen',
         sub(ORACLE, "        return state['phases'] % 2 == int(self.ev(m.group('parity'))) & 1\n",
             '        return False\n', 1)),
        ("a pending wait's parity the other way round",
         sub(ORACLE, "        return state['phases'] % 2 == int(self.ev(m.group('parity'))) & 1\n",
             "        return state['phases'] % 2 != int(self.ev(m.group('parity'))) & 1\n", 1)),
        ('the arms of an if whole one after the other',
         sub(ORACLE, '                if COROUTINE_ARMS and len(arms) == 2 and taken and other:\n',
             '                if False:\n', 1)),
        ('arms left waiting where none went on',
         sub(ORACLE, '            if running and self.steps == before:\n'
                     '                yield waits[id(running[0])]\n',
             '            if running and self.steps == before:\n'
             '                break\n', 1)),
    ]),
}

#: Who says which tests cannot see a wrong number.
GROUPS['blindtests'] = ('tests/oracle/test_host_reference.py -k blind', [
    ('two builds spoiled alike',
     sub(BLIND_TESTS, 'self._random.uniform(1000, 2000)', '1000', 1)),
    ('a large number moved within its tolerance',
     sub(BLIND_TESTS, ' * max(1, abs(value))', '', 1)),
    ('every cell for the one stored last',
     sub(BLIND_TESTS, "or self.by == 'last' and at != self._stored",
         'or False', 1)),
    ('a zero for the last number stored',
     sub(BLIND_TESTS, ' and _number(value) and value != 0:', ':', 1)),
    ('a test that asked for nothing named',
     sub(BLIND_TESTS, "if dict(report.user_properties).get('evaluations'))",
         "if dict(report.user_properties))", 1)),
    ('what the tests before it asked for counted as well',
     sub(BLIND_TESTS, '    _spoiler.asked = 0\n', '    pass\n', 1)),
    ('a run that did not come to its end taken for one that did',
     sub(BLIND_TESTS, 'return 0 if status in (0, 1) else status',
         'return status or 5', 1)),
])

#: Stores of the same bits, which the race tracker does not hold against each
#: other (`kernel_eval.Races`), and the limit a caller sets.
GROUPS['samebits'] = (' '.join('tests/oracle/test_races.py::test_' + name for name in (
        'lanes_that_store_the_same_bits_do_not_race',
        'a_bit_of_difference_is_a_race',
        'what_comes_behind_such_stores_lies_behind_each',
        'each_of_them_lies_behind_what_the_first_replaced',
        'a_store_over_an_unordered_read_is_a_race_whatever_it_stores',
        'the_bits_of_a_copy_are_not_asked',
        'a_run_is_given_up_at_the_limit_the_caller_sets')), [
    ('two numbers compared and not their bits',
     sub(ORACLE, "return struct.pack('<d', a) == struct.pack('<d', b)",
         'return a == b', 1)),
    ('any two stores taken for the same',
     sub(ORACLE, '                and _same_bits(was, value))\n',
         '                )\n', 1)),
    ('of the stores of the same bits only the last one kept',
     sub(ORACLE, 'self._writes[slot] = (*apart, (self.lane, self.time))',
         'self._writes[slot] = ((self.lane, self.time),)', 1)),
    ('a further store of the same bits not asked what it lies behind',
     sub(ORACLE, 'replaced, seen = self._before[slot]',
         'replaced, seen = (), {}', 1)),
    ('what a number replaced forgotten when it is stored again',
     sub(ORACLE, '        if not same:\n            self._before[slot]',
         '        if not same or not apart:\n            self._before[slot]',
         1)),
    ('a copy taken for a store of its bits',
     sub(ORACLE, '        self._writes[slot] = ((lane, self.time),)\n'
                 '        self._reads.pop(slot, None)\n'
                 '        self._before.pop(slot, None)\n',
         '        self._writes[slot] = ((lane, self.time),)\n'
         '        self._reads.pop(slot, None)\n', 1)),
    ('a store over an unordered read let pass where it changes nothing',
     sub(ORACLE, '        for other, when in self._reads.get(slot, {}).items():'
                 '\n', '        for other, when in (\n'
         '                {} if same else self._reads.get(slot, {})).items():'
         '\n', 1)),
    ("the caller's limit kept from the lanes that run together",
     sub(ORACLE, 'interp = Interp(mem, env, limit)\n                    '
                 'interp.wave', 'interp = Interp(mem, env)\n'
         '                    interp.wave', 1)),
    ("the caller's limit kept from a lane alone",
     sub(ORACLE, 'interp = Interp(mem, env, limit)\n    try:',
         'interp = Interp(mem, env)\n    try:', 1)),
])

#: The tensors in global memory, which the race tracker watches as it does
#: shared memory, the fence of a wave's lanes, and atomic additions
#: (`kernel_eval.Races`).
GROUPS['globalraces'] = (' '.join(
    ['tests/oracle/test_races.py::test_' + name for name in (
        'every_memory_the_lanes_share_is_watched',
        'what_a_lane_has_to_itself_is_not_watched',
        'a_barrier_orders_both_memories',
        'a_race_in_global_memory_names_the_cell_and_both_lines',
        'a_line_that_reads_two_tensors_is_reported_for_each',
        'what_another_multiplication_loads_of_a_tensor_it_drops',
        'a_multiplication_is_as_wide_as_the_launch_has_it',
        'a_lane_without_an_element_drops_what_it_loads',
        'the_mask_is_asked_in_every_trip',
        'what_is_loaded_ahead_is_for_the_element_ahead',
        'a_group_past_the_end_has_no_first_element',
        'a_load_taken_out_of_its_guard_is_dropped_outside',
        'what_nothing_reads_of_a_vector_is_dropped',
        'what_is_loaded_behind_such_a_vector_counts',
        'warps_that_share_the_elements_hand_rows_to_each_other',
        'within_a_wave_a_fence_of_the_compiler_is_the_barrier',
        'a_fence_orders_the_memory_it_names',
        'nothing_else_is_one',
        'a_fence_waits_for_nobody_and_orders_those_that_reach_it',
        'atomic_additions_need_no_order_among_each_other',
        'each_of_them_needs_it_with_what_is_no_addition',
        'what_is_no_addition_needs_it_with_them',
        'an_addition_behind_a_store_lies_behind_it',
        'lanes_that_read_their_own_rows_need_no_barrier',
        'a_barrier_missing_in_global_memory_is_reported',
        'a_slot_without_an_element_reads_the_rows_of_the_first',
        'lanes_beyond_the_rows_load_the_first_cell_for_nothing')]
    + ['tests/multi_element/test_multi_element.py::'
       'test_a_row_of_the_next_warp_that_comes_along_is_not_read',
       'tests/tooling/test_numbers_harness.py::'
       'test_the_oracle_is_told_how_many_lanes_a_wave_has']), [
    ('the tensors in global memory not watched',
     sub(ORACLE, '        return key if known else None\n',
         '        return None\n', 1)),
    ('the entries of a table of pointers not watched',
     sub(ORACLE, r"_TENSOR = re.compile(r'm\d+(?:@\d+)?')",
         r"_TENSOR = re.compile(r'm\d+')", 1)),
    ("a lane's own array taken for a tensor by its name",
     sub(ORACLE, 'bool(self._TENSOR.fullmatch(base))',
         'bool(self._TENSOR.match(base))', 1)),
    ('a race that does not say what lies behind it',
     sub(ORACLE, '                               self._said[when]))',
         "                               ''))", 1)),
    ('one report for all the tensors a line reads',
     sub(ORACLE, 'key = (kind, buffer, self.statement, lane, other)',
         'key = (kind, self.statement, lane, other)', 1)),
    ('what another multiplication drops held against the stores',
     sub(ORACLE, 'return (self.lanes is not None and isinstance(slot, tuple)',
         'return (False and isinstance(slot, tuple)', 1)),
    ("the same ahead of two stores of one number",
     sub(ORACLE, '            for other, when in seen.items():\n'
                 '                if not (self._ordered(slot, other, when)\n'
                 '                        or self._dropped(slot, other)):',
         '            for other, when in seen.items():\n'
         '                if not self._ordered(slot, other, when):', 1)),
    ("another multiplication's loads of shared memory let pass",
     sub(ORACLE, 'return (self.lanes is not None and isinstance(slot, tuple)',
         'return (self.lanes is not None', 1)),
    ('all the lanes of a block taken for one multiplication',
     sub(ORACLE,
         '        mem.tracker = Races(lanes=own, text=body)\n    if strays ',
         '        mem.tracker = Races(text=body)\n    if strays ', 1)),
    ('those of every block but the first as well',
     sub(ORACLE, '                mem.tracker = Races(lanes=own, text=body)\n'
                 '            groups = []',
         '                mem.tracker = Races(text=body)\n'
         '            groups = []', 1)),
    ('the elements that the warps of a block share taken for their own',
     sub(ORACLE, 'own = None if Races._MASK.search(body) else lanes',
         'own = lanes', 1)),
    ('the mask of a lane without an element not asked',
     sub(ORACLE, "        if kind == 'mask':\n"
                 '            tracker.mask(stmt, lanes)\n'
                 "        elif kind == 'first':\n",
         "        if kind == 'first':\n", 1)),
    ('a lane without an element that never gets one',
     sub(ORACLE, "            (without.discard if it.env[said.group('name')]\n"
                 '             else without.add)(it.lane)\n',
         "            if not it.env[said.group('name')]:\n"
         '                without.add(it.lane)\n', 1)),
    ('what is loaded ahead taken for the element at hand',
     sub(ORACLE, "ahead.group(1) if ahead else ''", "''", 1)),
    ('the first group of a loop taken for the own of every lane',
     sub(ORACLE, "or which == 'peel_' and self.lane in self._past)",
         'or False)', 1)),
    ('a lane without a first group taken for one without a next',
     sub(ORACLE, "or which == 'peel_' and self.lane in self._past)",
         'or which and self.lane in self._past)', 1)),
    ("the next round of a run taken for the next element",
     sub(ORACLE, r"r'\b(peel_|wrap_)glb_m\d'", r"r'\b(peel_|wrap_)glb_'", 1)),
    ('what a lane loads outside its guard held against the stores',
     sub(ORACLE, 'tracker.outside = guard is not None and not it.ev(guard)',
         'tracker.outside = False', 1)),
    ('a load taken out of its guard let pass inside it as well',
     sub(ORACLE, 'tracker.outside = guard is not None and not it.ev(guard)',
         'tracker.outside = guard is not None', 1)),
    ('what nothing reads of a vector held against the stores',
     sub(ORACLE, 'tracker.unread = k not in tracker.parts',
         'tracker.unread = False', 1)),
    ('a number that the kernel reads taken for one that nothing reads',
     sub(ORACLE, 'tracker.unread = k not in tracker.parts',
         'tracker.unread = True', 1)),
    ('a number of a vector that is also used whole let pass',
     sub(ORACLE, 'if at.count(None) == 1}', 'if at}', 1)),
    ('a number of one vector dropped in the next as well',
     sub(ORACLE, '        tracker.unread = False\n        return Vec(loaded)',
         '        return Vec(loaded)', 1)),
    ('what a lane without an element loads of shared memory let pass',
     sub(ORACLE, 'if isinstance(slot, tuple) and self._for_none():',
         'if self._for_none():', 1)),
    ('a release alone taken for a hand-over',
     sub(ORACLE, '__ATOMIC_(?:ACQ_REL|SEQ_CST)', '__ATOMIC_(?:ACQ_REL|'
                 'SEQ_CST|RELEASE)', 1)),
    ('an acquire alone taken for a hand-over',
     sub(ORACLE, '__ATOMIC_(?:ACQ_REL|SEQ_CST)', '__ATOMIC_(?:ACQ_REL|'
                 'SEQ_CST|ACQUIRE)', 1)),
    ('a fence at any scope taken for one of a wave',
     sub(ORACLE, '"wavefront"(?P<of>', '"\\w+"(?P<of>', 1)),
    ('a fence that waits for the lanes that do not reach it',
     sub(ORACLE, "            return 'fence'\n", "            return 'barrier'"
                 "\n", 1)),
    ('the lanes of all waves ordered by the fence of one',
     sub(ORACLE, '                tracker.fence([it.lane for it in lanes\n'
                 '                               if it.lane // it.wave == wave]'
                 ', stmt)',
         '                tracker.fence([it.lane for it in lanes], stmt)', 1)),
    ('a wave of 64 lanes on every target',
     sub(ORACLE, '            for wave in sorted({it.lane // it.wave for it in '
                 'lanes}):\n                tracker.fence([it.lane for it in '
                 'lanes\n                               if it.lane // it.wave '
                 '== wave], stmt)',
         '            for wave in sorted({it.lane // 64 for it in lanes}):\n'
         '                tracker.fence([it.lane for it in lanes\n'
         '                               if it.lane // 64 == wave], stmt)', 1)),
    ('a fence of one memory taken for one of all',
     sub(ORACLE, '        for met in ([self._fenced.setdefault(kind, {}) for '
                 'kind in kinds]\n                    or [self._met]):',
         '        for met in [self._met]:', 1)),
    ('a fence of one memory that orders nothing',
     sub(ORACLE, "        met = self._fenced.get('global' if isinstance(slot, "
                 "tuple)\n                               else 'local')\n",
         '        met = None\n', 1)),
    ('the two memories of a fence mixed up',
     sub(ORACLE, "self._fenced.get('global' if isinstance(slot, tuple)\n"
                 "                               else 'local')",
         "self._fenced.get('local' if isinstance(slot, tuple)\n"
         "                               else 'global')", 1)),
    ('an atomic addition taken for a load and a store',
     sub(ORACLE, '            tracker.adding = True\n',
         '            tracker.adding = False\n', 1)),
    ('a store behind additions taken for one more of them',
     sub(ORACLE, 'same = self.adding and slot in self._added',
         'same = slot in self._added', 1)),
    ('the additions ahead of a store remembered behind it',
     sub(ORACLE, '            (self._added.add if self.adding else '
                 'self._added.discard)(slot)\n',
         '            if self.adding:\n                self._added.add(slot)\n',
         1)),
    ("a wave's lanes kept from the oracle",
     sub(Path('tests/harness/oracle.py'),
         'wave=gen._context.target.hw.vec_unit_length', 'wave=64', 1)),
])

GROUPS['loopleft'] = (
    'tests/oracle/test_oracle_block.py::'
    'test_lanes_leave_a_loop_one_after_another', [
        ('a loop left by all of its lanes at once',
         sub(ORACLE, "            elif kind == 'while' and looped and any(\n",
             "            elif kind == 'while' and False and any(\n", 1)),
        ('a loop that a lane goes on in behind its exit',
         sub(ORACLE, '                inside = [it for it in inside if not '
                     'it.ev(part[1])]\n', '                continue\n', 1)),
    ])

GROUPS['reread'] = ('tests/oracle/test_races.py -k read_again', [
    ('an operand read again ahead of the stores of it',
     sub(ORACLE, '                or not all(self._ordered(0, other, when)\n'
                 '                           for other, when in '
                 'stores.items())\n', '', 1)),
    ('an operand read again behind the first store of a lane',
     sub(ORACLE, 'stores[lane] = max(stores.get(lane, -1), when)',
         'stores[lane] = min(stores.get(lane, when), when)', 1)),
    ('an operand read again before its copies have landed',
     sub(ORACLE, '                or not all(self._landed_for(cursor, lane, '
                 'when)\n'
                 '                           for cursor, when in '
                 'copies.items())):\n', '                ):\n', 1)),
    ('an operand read again behind the first copy through a cursor',
     sub(ORACLE, 'copies[cursor] = max(copies.get(cursor, -1), when)',
         'copies[cursor] = min(copies.get(cursor, when), when)', 1)),
    ('an operand read again while a copy into it is in flight',
     sub(ORACLE, '            if slot in self._flight or slot in '
                 'self._dma_flight:\n'
                 '                return None, copies\n', '', 1)),
    ('an operand read again that a store behind it does not see',
     sub(ORACLE, '        for seen in readers:\n'
                 '            seen[lane] = time\n', '', 1)),
    ('an operand read again that the store behind the first lane sees',
     sub(ORACLE, '        for seen in readers:\n'
                 '            seen[lane] = time\n',
         '        for seen in readers:\n'
         '            seen.setdefault(min(seen, default=lane), time)\n', 1)),
    ('an operand of global memory read again unseen',
     sub(ORACLE, '                slot = self.slot_of((held.base, idx))\n'
                 '                if slot is not None:\n'
                 '                    self.read(slot)\n',
         '                pass\n', 1)),
    ('a slot of an operand that changed taken for the one it was',
     sub(ORACLE, '                if now is not value and not _same(now, '
                 'value):\n',
         '                if False:\n', 1)),
    ('an operand taken for unchanged over a store into it',
     sub(ORACLE, '        if self._unchanged:\n'
                 '            self._unchanged.clear()\n', '', 1)),
    ('the stores into an operand known from before the last',
     sub(ORACLE, '        if self._stored:\n'
                 '            self._stored.clear()\n', '', 1)),
    ('an operand read again past the end of the memory',
     sub(ORACLE, 'if self.end is not None and base == Races.SHARED:\n'
                 '            # The farthest',
         'if False:\n            # The farthest', 1)),
    ('the nearest slot past the end told instead of the farthest',
     sub(ORACLE, 'for idx in (min(slots), max(slots)):',
         'for idx in (min(slots),):', 1)),
])

GROUPS['readers'] = ('tests/oracle/test_races.py -n 4', [
    ('a store that asks none of the readers of its slot',
     sub(ORACLE, '            if not (met.get(other, -1) > when\n',
         '            if not (met.get(other, -1) > -2\n', 1)),
    ('a store that lies behind a reader it met before the read',
     sub(ORACLE, '            if not (met.get(other, -1) > when\n',
         '            if not (met.get(other, -1) > 0\n', 1)),
])

# Global memory addressed from each lane's own place in it (`pir.lane_bases`).
GROUPS['lanesplaces'] = ('tests/oracle/test_races.py -n 4', [
    ('what a lane drops of what every lane loads held against a store',
     sub(ORACLE, '            return self._taken.get(read.group(1))\n',
         '            return None\n', 1)),
    ('a load of every lane taken for one that every lane drops',
     sub(ORACLE, '            return self._taken.get(read.group(1))\n',
         "            return self._taken.get(read.group(1), 'false')\n", 1)),
])

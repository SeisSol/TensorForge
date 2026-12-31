# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What has been read or computed once and is taken again, in the round, in the
next one or in another nest (`tests/pir`)."""

from pathlib import Path

from .edits import sub, subs
from .files import (ABSTR, BUILD, CARRY, CORE, CUDA_LEXIC, EMIT, FLOW,
                    FORWARD, HIP_LEXIC, MULTILINEAR, OPTIONS, PASSES, PIPE,
                    REPEATS, SHARDS, SYM, TARGET)

GROUPS = {
    'carry': ('tests/pir/test_carry.py '
              'tests/plan/test_rolling.py::test_the_carry_holds_an_accumulator_in_registers_over_the_trips '
              'tests/plan/test_rolling.py::test_an_atomic_accumulator_is_summed_in_registers_and_added_once '
              'tests/pir/test_accumulate_atomically.py '
              'tests/plan/test_rolling.py::test_an_accumulator_begun_ahead_of_the_run_stays_in_its_registers '
              'tests/plan/test_rolling.py::test_a_temporary_each_lane_adds_onto_is_held_in_its_registers '
              'tests/plan/test_rolling.py::test_a_merged_run_computes_what_the_list_written_out_does', [
        ('a store of other elements taken for the load\'s',
         sub(CARRY, '                    if held.get(lane, {}).get(slot, _ZERO) != element:',
             '                    if False:', 1)),
        ('a binding handed on goes unnoticed',
         sub(CARRY, '        if bindings & self._addresses:', '        if False:', 1)),
        ('the image the load fills written by the trip',
         sub(CARRY, '                if a.writes:\n'
                    '                    raise _Refused(\'the trip writes the image the load fills\')',
             '                if False:\n'
                    '                    raise _Refused(\'the trip writes the image the load fills\')', 1)),
        ('the copy fused without asking the slots',
         sub(CARRY, "                    if what == 'read head' and slot in first \\\n"
                    "                            and at > first[slot]:\n"
                    "                        return body\n", '', 1)),
        ('the image computed in place for rows nothing hands on',
         sub(CARRY, '                if set(first) != handed.get(lane, set()):',
             '                if False:', 1)),
        ('a load ahead of the loop taken from a store that left rows out',
         sub(CARRY, '                if written.get(lane, {}).get(element) != slot:',
             '                if False:', 1)),
        ('a load ahead of the loop looked for where an earlier one rebuilt it',
         sub(CARRY, '                for s in (rewrite((x,)) if id(x) in load else (x,))]',
             '                for s in rewrite((x,))]', 1)),
        ('the store ahead dropped where the one behind writes less',
         sub(CARRY, '        dead = all(set(w) <= c.stored.get(lane, set())\n'
                    '                   for lane, w in written.items())',
             '        dead = True', 1)),
        ('a load under a guard the store is not under carried',
         sub(CARRY, '        if any(not spelled(e) <= guards for u in loads for e in u.events):',
             '        if False:', 1)),
        ('a guard that names what the trip computes carried',
         sub(CARRY, "                if re.search(rf'\\b{re.escape(name)}\\b', text):",
             '                if False:', 1)),
        ('the trips summed in place under a guard where another output reads them',
         sub(CARRY, '        if closed or not {g for g in guards\n'
                    '                          if not (g[1] and g[0] in self._masks)}:',
             '        if True:', 1)),
        ('a guard spelled in text taken for an element\'s mask in the trips',
         sub(CARRY, '                          if not (g[1] and g[0] in self._masks)}:',
             '                          if not g[1]}:', 1)),
        ('a guard spelled in text taken for an element\'s mask behind the loop',
         sub(CARRY, '        masked = {g for g in c.guards if g[1] and g[0] in self._masks}',
             '        masked = {g for g in c.guards if g[1]}', 1)),
        ('an element\'s mask taken to hold where the body does not keep it',
         sub(FLOW, '    return frozenset(masks) if kept(body, False) else frozenset()',
             '    return frozenset(masks)', 1)),
        ('a read of the tail besides the copy taken for closed',
         sub(CARRY, '                if _key(a.base) == _key(tail.image) and not a.writes:\n'
                    '                    return False\n', '', 1)),
        ('a store ahead under a guard dropped where the trips read more',
         sub(CARRY, '        if guards != c.guards or (guards and not c.closed):',
             '        if guards != c.guards:', 1)),
        ('a load behind the loop outside the guard taken from registers',
         sub(CARRY, '            if not (c.guards <= under or (not c.fused and c.loaded <= under)):',
             '            if False:', 1)),
        ('a load behind the loop taken from what was not stored',
         sub(CARRY, '                if (element not in c.stored.get(lane, set())\n'
                    '                        or c.held.get(lane, {}).get(slot) != element):',
             '                if False:', 1)),
        ('an element another lane writes taken for a lane\'s own',
         sub(CARRY, '        if any(len(touched[e]) > 1 for e in written):',
             '        if False:', 1)),
        ('a register given two elements of a lane',
         sub(CARRY, '                if held.setdefault(find(node), element) != element:',
             '                if False:', 1)),
        ('a lane\'s first read taken from what nothing stored',
         sub(CARRY, '            if not set(first.values()) <= seeded.get(lane, set()):',
             '            if False:', 1)),
        ('an element seeded by the first store ahead of the loop, not the last',
         sub(CARRY, '                    last[(lane, element)] = k\n',
             '                    last.setdefault((lane, element), k)\n', 1)),
        ('every store ahead of the loop seeding',
         sub(CARRY, '        seeding = sorted(set(last.values()))\n',
             '        seeding = list(range(len(traced)))\n', 1)),
        ('a store ahead seeding what the trips do not reach',
         sub(CARRY, "                if r is None:\n"
                    "                    raise _Refused('the code ahead of the loop stores what '\n",
             "                if r is None:\n"
             "                    continue\n"
             "                    raise _Refused('the code ahead of the loop stores what '\n", 1)),
        ('the store ahead of a lane\'s own buffer always dropped',
         sub(CARRY, '        elif (again or not read_behind) and self._movable(out, at):',
             '        elif self._movable(out, at):', 1)),
        ('the back edge of a loop around the run not followed',
         sub(CARRY, '        if _repeats(holder) and _again(path, level, key):',
             '        if False:', 1)),
        ('the carry not run at all',
         sub(CARRY, "            if counted(s) and s.attr('rolled'):\n",
             "            if False:\n", 1)),
        ('a statement of a space nobody knows taken to reach no buffer',
         sub(CARRY, '        found = set(self._anywhere)\n',
             '        found = set()\n', 1)),
        ('a statement of no buffer of the space taken to reach none of it',
         sub(CARRY, '        found.update(self._unnamed.get(access.space, ()))\n',
             '', 1)),
        ('a buffer no register image is stored into asked all the same',
         sub(CARRY, '            if registers:\n                self._from_registers |= written\n',
             '            self._from_registers |= written\n', 1)),
        ('the statements of a transfer taken one by one',
         sub(CARRY, '                self._transfers.setdefault(t, []).append(i)\n',
             '                pass\n', 1)),
        ('a declaration in the trip unseen',
         sub(CARRY, '                    self.declared.add(id(x))\n',
             '                    pass\n', 1)),
        ('a statement in the trip that says nothing of what it touches unseen',
         sub(CARRY, '                    self.unsaid = True\n',
             '                    pass\n', 1)),
        ('the forward of memory behind the carry',
         sub(PIPE, "    if early_forward is not None:\n"
                   "        pm.add(early_forward)\n"
                   "        for name, fn in (('forward-memory-fold', folded),\n"
                   "                         ('forward-memory-dce', dce)):\n"
                   "            pm.add(Rewrite(name, fn, preserves=('flat',)))\n"
                   "    if carry is not None:\n"
                   "        pm.add(carry)\n"
                   "        pm.add(Rewrite('carry-dce', dce, preserves=('flat',)))\n",
             "    if carry is not None:\n"
             "        pm.add(carry)\n"
             "        pm.add(Rewrite('carry-dce', dce, preserves=('flat',)))\n"
             "    if early_forward is not None:\n"
             "        pm.add(early_forward)\n"
             "        for name, fn in (('forward-memory-fold', folded),\n"
             "                         ('forward-memory-dce', dce)):\n"
             "            pm.add(Rewrite(name, fn, preserves=('flat',)))\n", 1)),
    ]),

    # A buffer of the arena every lane reads only what it wrote itself, in
    # registers over the statements that touch it.
    'keepown': ('tests/pir/test_keep_own.py', [
        ('what a lane reads before it writes it taken for its own',
         sub(CARRY, "                if exposed:\n"
                    "                    raise _Refused('a lane reads what it did not write there '\n",
             "                if False:\n"
             "                    raise _Refused('a lane reads what it did not write there '\n", 1)),
        ('a statement that says nothing of what it touches taken for none',
         sub(CARRY, '        found = (any(a.space is MemSpace.UNKNOWN or (\n',
             '        found = (False and any(a.space is MemSpace.UNKNOWN or (\n', 1)),
        ('text that touches it taken for a load or a store',
         sub(CARRY, "                if x.op not in (Op.LOAD, Op.STORE):\n"
                    "                    raise _Refused(f'a {x.op} touches it')\n"
                    "                if any(a.base is not base for a in mine):\n",
             "                if any(a.base is not base for a in mine):\n", 1)),
        ("an element another lane writes taken for a lane's own",
         sub(CARRY, '        if any(len(touched[e]) > 1 for e in written):',
             '        if False:', 1)),
        ('the trips of a loop around it not asked',
         sub(CARRY, "                if (owner is None or owner.op is not Op.FOR\n"
                    "                        or not counted(owner)):\n",
             "                if True:\n", 1)),
        ('a loop that does not hold it asked all the same',
         sub(CARRY, '        for x in ((xs[i] for i in where(xs)) if where is not None else xs):\n'
                    '            if x.regions:\n'
                    '                if where is None and not any(\n',
             '        for x in xs:\n'
             '            if x.regions:\n'
             '                if where is None and not any(\n', 1)),
        ('the declaration of the buffer left',
         sub(CARRY, '                     marks | {id(alloc)})\n', '                     marks)\n', 1)),
        ('keeping a buffer no lane hands on off on AMD',
         sub(TARGET, '                               read_across=True,\n'
                     '                               keep_own=True),',
             '                               read_across=True),', 1)),
        ('keeping a buffer no lane hands on off on NVIDIA',
         sub(TARGET, '        placement=VendorPolicy(preload_operands_into_registers=True,\n'
                     '                               keep_own=True),',
             '        placement=VendorPolicy(preload_operands_into_registers=True),', 1)),
        ('keeping a buffer no lane hands on asked of no vendor',
         sub(OPTIONS, "        rule=lambda target: target.prefs.placement.keep_own,",
             "        default=False,", 1)),
    ]),

    # One register, one read: the forwarding spells a register by the value
    # that declares it, the builder by its symbol, and `load_cse` keys both
    # by the buffer where one index is the whole address.
    'loadkey': ('tests/pir/test_alias_identity.py', [
        ('a register read through its value taken for another than through its symbol',
         sub(PASSES, "        key = (op, (('buf', id(s.accesses[0].base)),) + args[1:]) + key[2:]\n",
             '', 1)),
        ('a register read at more than one index taken by its buffer',
         sub(PASSES, '    if (s.op == Op.LOAD and len(s.args) == 2 and len(s.accesses) == 1\n',
             '    if (s.op == Op.LOAD and len(s.accesses) == 1\n', 1)),
    ]),

    # A window of shared memory is one buffer, whatever the copy into it and
    # the reads of it name it by; and a read window keeps its copy.
    'windows': ('tests/pir/test_flow.py tests/pir/test_forward.py '
                'tests/common/test_generic.py tests/lowering/test_windows_filled.py -n 4', [
        ('a window told apart by the value and the symbol that name it',
         sub(FLOW, '        if a.space is MemSpace.SHARED and isinstance(a.base, Value):\n',
             '        if False:\n', 1)),
        ('a pointer into a window taken for the window',
         sub(FLOW, '            if isinstance(binding, Value) and binding.id != a.base.id:\n',
             '            if False:\n', 1)),
        ('a window a run of a loop declares taken for the next run\'s',
         sub(FLOW, '            binding = a.base\n',
             '            return (a.space, id(a.base), None, ())\n', 1)),
        ('a buffer one half of a condition defines empty of the other half\'s stores',
         sub(FLOW, '                self._define(a.space, id(a.base), conds)\n',
             '                self._reset(a.space, id(a.base), None)\n', 1)),
        ('an unplaced store of the other half gone with what a half defines',
         sub(FLOW, '            smeared[:] = [n for n in smeared\n'
                   '                          if not self.insts[n].conds >= conds]\n',
             '            smeared[:] = []\n', 1)),
        ('what a half stored before it defines the buffer kept',
         sub(FLOW, '            table[where] = [w for w in table[where] if not w.conds >= conds]\n',
             '            pass\n', 1)),
        ('an unplaced store of the same half kept',
         sub(FLOW, '            smeared[:] = [n for n in smeared\n'
                   '                          if not self.insts[n].conds >= conds]\n',
             '            pass\n', 1)),
        ('a read window left without its copy by the stores dropped alone',
         sub(FORWARD, '    _check_filled(flow.body, body)\n', '', 1)),
        ('a read window left without its copy by a round of the forward',
         sub(FORWARD, '        _check_filled(self.flow.body, body)\n', '', 1)),
        ('the mark ahead of a copy taken for one that fills the window',
         sub(FORWARD, '            if s.op in (Op.ALLOC, Op.MARK):\n                continue\n',
             '            if s.op == Op.ALLOC:\n                continue\n', 1)),
    ]),

    # A load taken from where its own lane's store took the value, a store
    # nothing reads dropped, and the masks taken to hold for it.
    'forward': ('tests/pir/test_forward.py', [
        ('a register read as a truth value taken for the same in every lane',
         sub(FORWARD, '                       uniform=s.target[0].uniformity)\n',
             '                       uniform=True)\n', 1)),
        ('the register one lane hands on taken for the same in every lane',
         sub(FORWARD, "            v = b.load(image, slot, type_=s.target[0].type, hint='fwd')\n",
             "            v = b.load(image, slot, type_=s.target[0].type, hint='fwd',\n"
             '                       uniform=True)\n', 1)),
        ('the register some lanes read taken for the same in every lane',
         sub(FORWARD, "        v = b.load(image, slot, type_=t, hint='fwd')\n",
             "        v = b.load(image, slot, type_=t, hint='fwd', uniform=True)\n", 1)),
        ('an operand every product loads, loaded again behind the wrap',
         sub(ABSTR, '                          registers=False, fetches=True,\n',
             '                          registers=False, fetches=False,\n', 1)),
        ('a select over the lanes told apart under the explicit vector alone',
         sub(FLOW, "        if (d is not None and d.op == 'select'\n",
             "        if (self.simd and d is not None and d.op == 'select'\n", 1)),
        ('a register written since taken for what it held',
         sub(FLOW, '            if layer.writer == writer and layer.conds <= conds:\n',
             '            if True:\n', 1)),
        ('another lane\'s store taken for the lane\'s own',
         sub(FLOW, '                if not r.own and not self._same_on_every_lane(o):\n'
                   '                    continue\n', '', 1)),
        ('a value that differs between the lanes taken for one the same on all',
         sub(CORE, '    return not isinstance(x, Value) or x.uniformity >= Uniformity.MULT\n',
             '    return True\n', 1)),
        ('a read of registers spread nobody knows how taken for the same on all',
         sub(BUILD, '        return (min(level, _own(layout)) if space is MemSpace.REGISTER\n'
                    '                else level)\n', '        return level\n', 1)),
        ('what a loop carries taken for the same on all whatever a trip hands on',
         sub(BUILD, '            settle(loop)\n', '            pass\n', 1)),
        ('what a loop carries never taken for the same on all',
         sub(BUILD, '        self._carried = (Uniformity.GRID if carried is None\n',
             '        self._carried = (Uniformity.LANE if carried is None\n', 1)),
        ('a number read as a truth value taken for the number',
         sub(FORWARD, "            v = b.op('ne', BOOL, v, b.const(_zero_like(v.type), v.type),\n"
                      "                     hint='fwd')\n",
             "            pass\n", 1)),
        ('a number never read as a truth value',
         sub(FORWARD, '        truth = v.type != s.target[0].type and _truth_of(s, v.type)\n',
             '        truth = False\n', 1)),
        ('a fold every lane holds alike asked of what it folds',
         sub(BUILD, '                            uniform=max(Uniformity.MULT, _join((value,))))\n',
             '                            uniform=_join((value,)))\n', 1)),
        ('a register of numbers never read as truth values',
         sub(FORWARD, '        read = self._register_read(s, base, points, truth=True)\n',
             '        read = self._register_read(s, base, points)\n', 1)),
        ('what every lane stores alike read from memory all the same',
         sub(FLOW, '                if not r.own and not self._same_on_every_lane(o):\n',
             '                if not r.own:\n', 1)),
        ('a load taken where some of its lanes read something else',
         sub(FORWARD, '            if covered & need != need:\n'
                      '                return False\n', '', 1)),
        ('a value taken where it does not stand',
         sub(FORWARD, '        if (v.type != s.target[0].type and not truth) or not self._stands(v, s):',
             '        if (v.type != s.target[0].type and not truth):', 1)),
        ('a register a rolled loop picks taken',
         sub(FORWARD, '        if fit is None or set(fit[1]) - unrolled:',
             '        if fit is None:', 1)),
        ('a store the body ends with taken for dead',
         sub(FORWARD, '        if all(n not in flow.escaped and n not in flow.final and n not in kept',
             '        if all(n not in flow.escaped and n not in kept', 1)),
        ('a store a forwarded load reads from now on dropped',
         sub(FORWARD, '        if all(n not in flow.escaped and n not in flow.final and n not in kept',
             '        if all(n not in flow.escaped and n not in flow.final', 1)),
        ('a named load replaced by a number',
         sub(FORWARD, "        if kind != 'reg' and s.attr('extern') is not None:",
             '        if False:', 1)),
        ('a guard spelled in text taken to hold',
         sub(FLOW, '        inner = conds if s.text in self.masks \\\n'
                   '            else conds | {(s.text, True)}\n',
             '        inner = conds\n', 1)),
        ('masks taken to hold where a global write stands outside them',
         sub(FLOW, '                if a.space in (MemSpace.GLOBAL, MemSpace.UNKNOWN):\n'
                   '                    if not under:\n'
                   '                        return False\n',
             '                if a.space in (MemSpace.GLOBAL, MemSpace.UNKNOWN):\n'
                   '                    pass\n', 1)),
        ('masks taken to hold where a branch turns on memory',
         sub(FLOW, '                if loads.reads(cond):\n'
                   '                    return False\n', '', 1)),
        ('a statement that stands in for others asked as a write of its own',
         sub(FLOW, '            if _stands_in(x):\n'
                   '                continue\n', '', 1)),
        ('text with a known effect taken to stand in for others',
         sub(FLOW, '    return (x.op == Op.RAWSTMT and not x.text and bool(x.accesses)',
             '    return (x.op == Op.RAWSTMT and bool(x.accesses)', 1)),
        ('a zeroed declaration taken to hold nothing known',
         sub(FLOW, "            if zeros and self._values and space is MemSpace.REGISTER:\n"
                   "                self.origin[n] = [(mask, ('const', 0))]\n", '', 1)),
        ('a buffer nothing reaches any more left declared',
         sub(FORWARD, '        body = _strip(body, _unreached(body))\n'
                      '        mapped = self.mapped\n',
             '        mapped = self.mapped\n', 1)),
        ('a buffer something still reaches taken for unreached',
         sub(FORWARD, '            reached |= hit\n', '            pass\n', 1)),
        ('a body past the budget forwarded all the same',
         sub(FLOW, '        if self._budget < 0:\n', '        if False:\n', 1)),
        ('a number the lanes take read in a register that need not hold it',
         sub(FORWARD, '            if want & ~got:\n'
                      '                return False\n', '', 1)),
        ('a register never read for the number its lanes take',
         sub(FORWARD, '                and self._holding(next(iter(consts)), taken, lambda n, h:',
             '                and False and self._holding(next(iter(consts)), taken, lambda n, h:', 1)),
        ('a predicate dropped where the register holds something else',
         sub(FORWARD, '        if predicate is not None and self._idle(s, taken):',
             '        if predicate is not None:', 1)),
        ('a promise of zeros taken for nothing',
         sub(FLOW, "        if s.op == Op.MARK and s.attr('mark') != 'zeros':\n",
             "        if s.op == Op.MARK:\n", 1)),
        ('a mark around a clearing store taken for a write nobody can place',
         sub(FLOW, "            if s.op == Op.MARK and s.attr('mark') != 'zeros':\n"
                   "                # What a later pass is told about the order of the writes\n"
                   "                # (`clears`, `cleared`): no element changes.\n"
                   "                continue\n", '', 1)),
        ('a load of memory taken from no earlier load',
         sub(FLOW, '            found += self._fetches(n, conds, taken)\n',
             '            pass\n', 1)),
        ('an earlier load taken whatever write it found',
         sub(FLOW, '                    if found.writer != r.writer:\n'
                   '                        continue\n', '', 1)),
        ('an earlier load taken where the lane\'s own store answers',
         sub(FLOW, '            left = r.mask & ~taken\n', '            left = r.mask\n', 1)),
        ('the register of an earlier load taken whether it holds it or not',
         sub(FLOW, '                        if hit:\n'
                   '                            hit = self._holding_in(cell, store, hit, conds)\n',
             '', 1)),
        ('two rounds where a chain of copies takes more',
         sub(FORWARD, 'ROUNDS = 4\n', 'ROUNDS = 2\n', 1)),
        ('the last load of an element asked before the first',
         sub(FLOW, '        first = self._places.setdefault(load, len(self._places))\n',
             '        first = -self._places.setdefault(load, len(self._places))\n', 1)),
        ('a load taken from a load the same round takes read as that one\'s value',
         sub(FORWARD, '            while v.id in mapped:\n'
                      '                v = mapped[v.id]\n', '', 1)),
        ('a value one trip stored read in another',
         sub(FLOW, "                if o[0] == 'value' and not self._one_trip(o[1], r.writer, n):",
             '                if False:', 1)),
        ('a value asked of every loop around the load',
         sub(FLOW, '        loops = self._inductions(d)\n',
             '        loops = self._inductions(self.insts[n].stmt)\n', 1)),
        ('a value a loop hands on taken for one computed ahead of it',
         sub(FLOW, '        if d.op == Op.FOR and not any(t is v for t in d.target):\n',
             '        if False:\n', 1)),
        ('another lane\'s register read whether it holds the store still',
         sub(FLOW, "                    if o[0] == 'value' or self._holds(o[1], o[2], 1 << r.by,",
             "                    if True or self._holds(o[1], o[2], 1 << r.by,", 1)),
        ('lanes past one exchange read across',
         sub(FORWARD, '                        exchange=exchange is not None and not simd\n'
                      '                        and threads <= exchange\n',
             '                        exchange=exchange is not None and not simd\n', 1)),
        ('a multiplication of lanes no block of a power of two holds read across',
         sub(FORWARD, '                        and threads <= exchange\n'
                      '                        and not threads & (threads - 1), simd=simd)',
             '                        and threads <= exchange, simd=simd)', 1)),
        ('a load under a branch the lanes take apart read across',
         sub(FORWARD, '                if not lanes_agree(p.cond):\n'
                      '                    return False\n', '                pass\n', 1)),
        ('a load in a loop of a count the lanes may not share read across',
         sub(FORWARD, '                if not all(map(lanes_agree, p.loop_bounds)):\n'
                      '                    return False\n', '                pass\n', 1)),
        ('a block whose head is text taken for one every lane runs',
         sub(FORWARD, '            elif p.op != Op.RAWBLOCK or p.text:',
             '            elif p.op != Op.RAWBLOCK:', 1)),
        ('a lane reading its own store beside one lane\'s read across',
         sub(FORWARD, '        if own & ~(1 << lane):', '        if False:', 1)),
        ('the stores of several lanes read across as one lane\'s',
         sub(FORWARD, '        if len(sources) != 1 or not self._converged(s):\n'
                      '            return False\n'
                      '        lane, = sources\n',
             '        if not sources or not self._converged(s):\n'
                      '            return False\n'
                      '        lane = min(sources)\n', 1)),
        ('one lane\'s stores from two registers read across from the first',
         sub(FORWARD, "            if any(o[0] != 'reg' for _, o in origins) or len(\n"
                      "                    {o[1][0][1] for _, o in origins}) != 1:",
             "            if any(o[0] != 'reg' for _, o in origins):", 1)),
        ('one lane\'s stores of two values read across as the first',
         sub(FORWARD, '        if len({o[1].id for _, o in origins}) != 1:\n'
                      '            return False\n', '', 1)),
        ('a register every lane holds alike read across',
         sub(FORWARD, '            held = self._held_alike(origins)\n',
             '            held = None\n', 1)),
        ('a register every lane holds alike read only where the lanes go together',
         sub(FORWARD, "        if all(o[0] == 'reg' for _, o in origins):\n"
                      "            held = self._held_alike(origins)\n",
             "        if all(o[0] == 'reg' for _, o in origins) and self._converged(s):\n"
                      "            held = self._held_alike(origins)\n", 1)),
        ('a register of a lane\'s own taken for one every lane holds alike',
         sub(FORWARD, "                if (o[0] != 'value' or not lanes_agree(o[1])\n",
             "                if (o[0] != 'value'\n", 1)),
        ('a register a trip before wrote taken for this trip\'s value',
         sub(FORWARD, '                        or not flow._one_trip(o[1], writer, n)):\n',
             '                        or False):\n', 1)),
        ('a named load read across',
         sub(FORWARD, "        if s.attr('extern') is not None:\n"
                      "            # Text names the load's value, and a broadcast does not keep it.\n"
                      "            return False\n", '', 1)),
        ('a value read across where it does not stand',
         sub(FORWARD, '            if value.type != s.target[0].type or not self._stands(value, s):',
             '            if value.type != s.target[0].type:', 1)),
        ('a broadcast of the multiplication\'s lanes taken for one of a lane',
         sub(FORWARD, "hint='fwd', whole=True)", "hint='fwd')", 1)),
        ('the read across the lanes off on AMD',
         sub(TARGET, '                               read_across=True,\n'
                     '                               keep_own=True),',
             '                               keep_own=True),', 1)),
        ('the read across the lanes asked of no vendor',
         sub(OPTIONS, "        rule=lambda target: target.prefs.placement.read_across,",
             "        default=False,", 1)),
        ('a broadcast of every lane not said to be alike',
         sub(BUILD, "attrs=(('crosslane', True), ('alike', True)))",
             "attrs=(('crosslane', True),))", 1)),
    ]),

    # The forward under the explicit vector: an access placed an element a
    # lane, and a load taking only the same vector.
    'vectors': ('tests/pir/test_forward.py tests/intel/test_esimd_emitter.py::'
                'test_a_tail_read_of_a_register_array_is_zero_past_its_lanes', [
        ('the vector placed as under SPMD',
         sub(FLOW, '        if self.simd:\n'
                   '            return self._place_vector(s, trip, mask)\n', '', 1)),
        ('a vector in memory placed at one element for every lane',
         sub(FLOW, "                step = s.attr('spacing', 1) if spread else 0\n",
             '                step = 0\n', 1)),
        ('a register vector placed from between two',
         sub(FLOW, '            if not spread or addr[-1] % self.threads:\n',
             '            if not spread:\n', 1)),
        ('an element every lane holds placed in a register vector',
         sub(FLOW, '            if not spread or addr[-1] % self.threads:\n',
             '            if addr[-1] % self.threads:\n', 1)),
        ('a vector of more lanes than the multiplication placed',
         sub(FLOW, '            if span > self.threads:\n'
                   '                return None\n', '', 1)),
        ('a vector placed in lanes past its own',
         sub(FLOW, '            mask &= (1 << span) - 1\n', '', 1)),
        ('a window\'s head placed whole',
         sub(FLOW, "                or s.attr('head') is not None\n", '', 1)),
        ('a tail placed past its lanes',
         sub(FLOW, '            mask &= (1 << valid) - 1\n', '', 1)),
        ('a tail stored into a register array placed for its lanes alone',
         sub(FLOW, '        if valid is not None and not (\n'
                   "                a.space is MemSpace.REGISTER and kind != 'read'):\n",
             '        if valid is not None:\n', 1)),
        ('a vector of several elements a lane placed',
         sub(FLOW, '                not isinstance(value, Value) or value.layout is None\n'
                   "                or getattr(value.type, 'length', None) is not None):",
             '                not isinstance(value, Value) or value.layout is None):', 1)),
        ('a select over the lanes not told apart',
         sub(FLOW, "        if (d is not None and d.op == 'select'\n",
             "        if (False and d is not None and d.op == 'select'\n", 1)),
        ("the lanes' own index not read as the lane",
         sub(SHARDS, '        if not self._simd or s.op != Op.RAWEXPR or s.args:\n',
             '        if True:\n', 1)),
        ("the lanes' own index not said",
         sub(BUILD, "            attrs=(('lanes', block),))", ')', 1)),
        ('a load of a vector under a mask taken',
         sub(FORWARD, '        if flow.simd and s.predicate is not None:\n',
             '        if False:\n', 1)),
        ('a number taken for a vector',
         sub(FORWARD, "        if flow.simd and 'const' in kinds:\n",
             '        if False:\n', 1)),
        ('a value of other lanes taken for a vector',
         sub(FORWARD, '        if self.flow.simd and (truth or v.layout != s.target[0].layout\n'
                      "                               or s.attr('valid') is not None):\n",
             '        if self.flow.simd and (truth\n'
             "                               or s.attr('valid') is not None):\n", 1)),
        ('a value taken for a tail',
         sub(FORWARD, "                               or s.attr('valid') is not None):\n",
             '                               ):\n', 1)),
        ('every lane of a vector asked of a vector of fewer',
         sub(FORWARD, '                lanes = (1 << v.lane_span()) - 1\n',
             '                lanes = self.flow.full\n', 1)),
        ('a tail asked of every lane of its vector',
         sub(FORWARD, '                return lanes if valid is None else lanes & ((1 << valid) - 1)\n',
             '                return lanes\n', 1)),
        ('the register read in a tail\'s place giving what it holds past it',
         sub(FORWARD, "                           *(('valid',) if self.flow.simd else ()))\n",
             "                           )\n", 1)),
        ('a tail of a register array read whole',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'), '        part = self._valid_width(s, v) if w > 1 else None\n',
             '        part = None\n', 1)),
        ('another lane read across under the explicit vector',
         sub(FORWARD, '                        exchange=exchange is not None and not simd\n',
             '                        exchange=exchange is not None\n', 1)),
        ('the forward under the explicit vector asked as under SPMD',
         sub(PIPE, '                                 simd=pc.explicit_simd,\n',
             '                                 simd=False,\n', 1)),
    ]),

    # The flow's broadcasts and what no lane changes, each placed once.
    'broadcasts': ('tests/pir/test_flow.py', [
        ('a broadcast whose writing lane reads another lane\'s store',
         sub(FLOW, '                    own = lanes & (1 << lane) if lane >= 0 else 0\n',
             '                    own = 0\n', 1)),
        ('every lane of a broadcast reading its own store',
         sub(FLOW, '                    own = lanes & (1 << lane) if lane >= 0 else 0\n',
             '                    own = lanes\n', 1)),
        ('an access placed for nothing against the budget',
         sub(FLOW, '                placed[mask] = out\n'
                   '        self._spend(len(out))\n',
             '                placed[mask] = out\n'
             '        self._spend(0)\n', 1)),
        ('the loads fetched before kept by their lane group',
         sub(FLOW, '                    if found.writer != r.writer:\n',
             '                    if found.writer != r.writer or held != lanes:\n', 1)),
        ('what a lane changes kept for the next lane',
         sub(SHARDS, "        if 'x' not in self._leaves[operand.id]:\n"
                     '            return self.evaluate(operand, env, fixed)\n',
             '        if True:\n'
             '            return self.evaluate(operand, env, fixed)\n', 1)),
        ('every lane taken for the first',
         sub(SHARDS, '            # The thread index along `x`, or the lanes\' own (`_lanes`).\n'
                     '            out = lanes\n',
             '            out = (lanes[0],) * len(lanes)\n', 1)),
        ('a select over the lanes taking one arm for all of them',
         sub(SHARDS, '            if not isinstance(c, tuple):\n'
                     '                out = self.evaluate_lanes(a if c else b, env, lanes, memo,\n',
             '            if True:\n'
             '                out = self.evaluate_lanes(a if c else b, env, lanes, memo,\n', 1)),
    ]),

    # The loads that a read may find a register of, by the condition the
    # register was written under.
    'earlierloads': ('tests/pir/test_flow.py', [
        ('the loads under every other condition looked at',
         sub(FLOW, '                 if under <= conds\n', '', 1)),
        ('the loads under no condition left out under one',
         sub(FLOW, '                 if under <= conds\n',
             '                 if under == conds\n', 1)),
        ('those under the condition of the read ahead of those before it',
         sub(FLOW, '        return heapq.merge(*found, key=itemgetter(0))\n',
             '        return [x for loads in reversed(found) for x in loads]\n', 1)),
        ('a load where its value last went into a register, not where it first did',
         sub(FLOW, '                loads.insert(bisect_left(loads, place, key=itemgetter(0)),\n'
                   '                             (place, load, r, lanes))\n',
             '                loads.append((place, load, r, lanes))\n', 1)),
    ]),

    # Memory kept in blocks, an access's lanes as one (`flow._Cells`).
    'cells': ('tests/pir/test_flow.py', [
        ('a write taken for one of each element whoever wrote it after',
         sub(FLOW, '                    piece.bits &= ~bits\n'
                   '                    if not piece.bits:\n'
                   '                        continue\n',
             '                    pass\n', 1)),
        ('a write of other elements taken for the lanes\' own',
         sub(FLOW, '        return self is other and self.alone()\n',
             '        return self.alone()\n', 1)),
        ('what several lanes of a write store taken for the first lane\'s',
         sub(FLOW, '            last = self._last = {e2: lane for lane, _, e2 in self.each()}\n',
             '            last = self._last = {e2: lane for lane, _, e2 in\n'
             '                                 reversed(list(self.each()))}\n', 1)),
        ('a write of uncertain standing taken for certain',
         sub(FLOW, '                    if piece.conds <= conds:\n'
                   '                        found.append((block, hit, piece, maybe))\n',
             '                    if True:\n'
             '                        found.append((block, hit, piece, maybe))\n', 1)),
        ('an element keeping one write of uncertain standing more',
         sub(FLOW, '                if seen > _DEPTH:\n', '                if seen > _DEPTH + 1:\n', 1)),
        ('a lane of a write taken to replace what the lane before stored',
         sub(FLOW, '            if e in done:\n'
                   '                prior, sure = n, True\n'
                   '            else:\n',
             '            if False:\n'
             '                prior, sure = n, True\n'
             '            else:\n', 1)),
        ('a reach a loop tells apart left whole',
         sub(FLOW, '                reach.mask = lanes\n', '                pass\n', 1)),
        ('a forward dropped for every lane where some lanes lose it',
         sub(FLOW, '                    for part in self._parts(r):\n'
                   '                        if not part.certain:\n'
                   '                            m &= ~part.mask\n',
             '                    if not r.certain:\n'
             '                        m = 0\n', 1)),
        ('the run\'s writes of other elements of the block handed on',
         sub(FLOW, '                            hit = bits & wrote\n',
             '                            hit = wrote\n', 1)),
        # s7: the arms of the element check.
        ('the arms of any branch taken to exclude each other',
         sub(FLOW, "        if s.attr('guard') == 'element_blocks':\n"
                   "            # This run's arms, apart from another run's.\n",
             '        if True:\n'
             "            # This run's arms, apart from another run's.\n", 1)),
        ('the arms of every run of the branch taken for one',
         sub(FLOW, "            arm = ('arms', len(self._exclusive))\n",
             "            arm = ('arms', 0)\n", 1)),
        ('a write taken to exclude its own arm',
         sub(FLOW, '            if name in self._exclusive and (name, not value) in read:\n',
             '            if name in self._exclusive and (name, value) in read:\n', 1)),
    ]),

    # keep_own asks the body once, and rewrites it once.
    'ownonce': ('tests/pir/test_keep_own.py', [
        ('what is nested left out of what a statement accesses',
         sub(CARRY, '                _, a, b = self._get(y)\n'
                    '                accessed |= a\n', '                _, a, b = self._get(y)\n', 1)),
        ('an access of a kept buffer left as it was',
         sub(CARRY, '            if fit is not None:\n'
                    '                instead[id(x)] = keeper._privatized_one(\n',
             '            if False:\n'
             '                instead[id(x)] = keeper._privatized_one(\n', 1)),
        ('a list rewritten without the images declared at its head',
         sub(CARRY, '        held[:0] = b.finish()\n', '        b.finish()\n', 1)),
    ]),

    # Two loads one round of the forward of memory takes, of which only one may be (`_Forward._clashes`): a load
    # taken from the registers of a load the round rebuilt onto lanes nothing read, and a load rebuilt onto such
    # lanes whose registers a load the round took reads.  One mutant a half, each caught by a test of its own: the
    # first by the image the walk meets first (and SeisSol's poroelastic predictor at order 3 on the oracle), the
    # second by the read of column 0 a loop's trip takes from the image the trip before staged.
    'fetchclash': ('tests/pir/test_forward_clash.py::test_a_load_of_a_column_is_not_taken_from_an_image_the_round_rebuilt'
                   ' tests/pir/test_forward_clash.py::test_an_image_a_load_is_taken_from_is_not_rebuilt_onto_unread_lanes'
                   ' tests/pir/test_forward_clash.py::test_the_space_time_predictor_is_what_its_description_says[3]', [
        ("a load taken from registers a load the round rebuilt onto unread lanes",
         sub(FORWARD, "            if load is not None and self.loose.get(load, 0) & lanes:\n",
             "            if False:\n", 1)),
        ("a load rebuilt onto unread lanes whose registers a load the round took reads",
         sub(FORWARD, "                    if self.relied.get(store, 0) & rest & m:\n",
             "                    if False:\n", 1)),
    ]),
}

#: That what a body reads twice for the registers' sake is read twice by the
#: compiler too, and only that is fenced.
GROUPS['keptrereads'] = ('tests/pir/test_kept_rereads.py', [
    ('a load read again on purpose not told from one that is not',
     sub(BUILD, "                attrs += [('reread', True)]\n",
         '                pass\n', 1)),
    ('the operations of a group of elements fenced apart',
     sub(BUILD, "            if getattr(self.context, 'reread_per_operation', "
                "False):\n", '            if True:\n', 1)),
    ('the loads of one operation fenced from each other',
     sub(EMIT, '        if self._readers.get(base, frozenset()) - '
               '{operation}:\n',
         '        if self._readers.get(base):\n', 1)),
    ('a buffer no other operation read fenced for those one did',
     sub(EMIT, '        if self._readers.get(base, frozenset()) - '
               '{operation}:\n',
         '        if frozenset().union(*self._readers.values()) - '
         '{operation}:\n', 1)),
    ('a second fence for the second buffer',
     sub(EMIT, '                self.writer(fence)\n'
               '                self._readers = {}\n',
         '                self.writer(fence)\n'
         '                self._readers.pop(base)\n', 1)),
    ('a fence under a condition counted behind it',
     sub(EMIT, '        for base, readers in before.items():\n',
         '        for base, readers in ():\n', 1)),
    ('what a region read forgotten behind it',
     sub(EMIT, '        for base, readers in before.items():\n',
         '        self._readers = {}\n'
         '        for base, readers in before.items():\n', 1)),
    ('a rendezvous not taken for a fence',
     sub(EMIT, '                # no compiler takes a value across it.\n'
               '                self._readers = {}\n',
         '                pass\n', 1)),
    ("the fence ptxas's own, which nvcc does not see",
     sub(CUDA_LEXIC, "    return 'asm volatile(\"\" ::: \"memory\");'\n",
         "    return 'asm volatile(\"\");'\n", 1)),
    ('AMD told as well',
     sub(HIP_LEXIC, "    # up to 12 %.\n    return None\n",
         "    # up to 12 %.\n    return super().reread_fence()\n", 1)),
    ('nvcc under HIP not told',
     sub(HIP_LEXIC, "      return super().reread_fence(num_threads, hw)\n",
         "      return None\n", 1)),
    ('ptxas not kept from the reads',
     sub(EMIT, "            lanes = (getattr(self.context, 'mult_lanes', None)\n"
               '                     if self._converged else None)\n',
         '            lanes = None\n', 1)),
    ('a rendezvous under a condition of a lane',
     sub(EMIT, "            lanes = (getattr(self.context, 'mult_lanes', None)\n"
               '                     if self._converged else None)\n',
         "            lanes = getattr(self.context, 'mult_lanes', None)\n", 1)),
    ('half a warp waiting for the whole of it',
     sub(CUDA_LEXIC, '        # there, which no mask of a warp tells.\n'
                     '        return self.sync_mult(num_threads, hw)\n',
         '        return self.sync_simd()\n', 1)),
    ('a mask of a warp for lanes that lie in two',
     sub(CUDA_LEXIC, '      if wave % num_threads == 0:\n'
                     '        # Twelve',
         '      if num_threads < wave:\n'
         '        # Twelve', 1)),
])

#: What a flow does once for all the trips of a loop, and for all the
#: accesses that reach the same.
GROUPS['flowtrips'] = ('tests/pir/test_flow.py -n 4', [
    ('an access no trip moves placed again every trip',
     sub(FLOW, '                placed[mask] = out\n', '                pass\n', 1)),
    ('an access a trip moves taken to stay where the first trip had it',
     sub(FLOW, '                     None if moves or leaves - _LANE else {})\n',
         '                     None if moves else {})\n', 1)),
    ('the buffer of the first trip taken for the one of every trip',
     sub(FLOW, '        moves = any(i in env for i in named[3])\n',
         '        moves = False\n', 1)),
    ('what an index came to in one trip taken for the next one',
     sub(FLOW, '        return _Trip({**self.env, induction: hop},\n'
               '                     self.hops + ((induction, hop),))\n',
         '        out = _Trip({**self.env, induction: hop},\n'
         '                    self.hops + ((induction, hop),))\n'
         '        out.values, out.lanes = self.values, self.lanes\n'
         '        return out\n', 1)),
    ('every trip looking through the list it runs',
     sub(FLOW, '        if steps is None:\n'
               '            steps = self._steps[id(stmts)] = self._steps_of(stmts)\n',
         '        if True:\n'
         '            steps = self._steps_of(stmts)\n', 1)),
    ('a guard of the trip taken for what it was in the first',
     sub(FLOW, '        key = (cond.id, mask) if len(leaves) == 1 else None\n',
         '        key = (cond.id, mask)\n', 1)),
    ('the induction of a loop taken for what a statement computes',
     sub(FLOW, '                            defs=targets)\n',
         '                            defs=self.defs)\n', 1)),
    ('a wide access taken for a narrow one from the same start',
     sub(FLOW, '        key = (starts, width, mask)\n',
         '        key = (starts, mask)\n', 1)),
    ('lanes with others between them taken for a run of lanes',
     sub(FLOW, '        elif w == 1 and _consecutive(self.starts) '
               'and _consecutive(self.lanes):\n',
         '        elif w == 1 and _consecutive(self.starts):\n', 1)),
    ('a load of a register answered for where nobody asks',
     sub(FLOW, '                if self._registers_too '
               'or isinstance(read[0][1], _Cells):\n',
         '                if True:\n', 1)),
])

#: That a nest's repeated accesses are copied where a copy is what building
#: them once more adds, and only there (`pir.repeats`).
GROUPS['repeats'] = ('tests/pir/test_repeats.py -n 4', [
    ('what a nest asks for again built every time',
     sub(REPEATS, '        if made.steps is None:\n', '        if True:\n', 1)),
    ('a copy written behind a change of what it goes by',
     sub(REPEATS, '        if made.epoch != writer._epoch:\n'
                  '            return False\n', '', 1)),
    ('a copy written in a loop opened since',
     sub(REPEATS, '            if scope.loop:\n'
                  '                return False\n', '', 1)),
    ('a copy written behind the scope of the first',
     sub(REPEATS, '                return False\n        return False\n',
         '                return False\n        return True\n', 1)),
    ('what the first adds besides taken for what it adds each time',
     sub(REPEATS, 'if made.tries < 2\n', 'if made.tries < 1\n', 1)),
    ('one transfer written again under its tag',
     sub(REPEATS, '        if (writer._next_transfer != tags\n'
                  '                or [t.id', '        if ([t.id', 1)),
    ('a number that no statement shows left out',
     sub(REPEATS, '        if (writer._next_transfer != tags\n'
                  '                or [t.id for s in added for t in s.target]\n'
                  '                != list(range(last + 1, '
                  'writer.last_number() + 1))):\n',
         '        if writer._next_transfer != tags:\n', 1)),
    ('what the asker computed from the value it hands over taken as ahead',
     sub(REPEATS, '            return (not isinstance(x, Value) '
                  'or x.id <= newest\n                    or x.id in found)\n',
         '            return (not isinstance(x, Value) or x.id in found\n'
         '                    or x.id <= last and x.id not in places)\n', 1)),
    ('the value handed over the first time written every time',
     subs(REPEATS, ('        newest = last if given is None else '
                    'given.id - 1\n', '        newest = last\n'),
          ('        places = {} if given is None else {given.id: _GIVEN}\n',
           '        places = {}\n'))),
    ('arithmetic the builder shares written again',
     sub(REPEATS, '            if (len(s.target) == 1 '
                  'and s.target[0].id in shared\n'
                  '                    and all([same(x) for x in s.args])):\n',
         '            if False:\n', 1)),
    ('arithmetic over what is read anew taken for shared',
     sub(REPEATS, '            if (len(s.target) == 1 '
                  'and s.target[0].id in shared\n'
                  '                    and all([same(x) for x in s.args])):\n',
         '            if len(s.target) == 1 and s.target[0].id in shared:\n',
         1)),
    ('a tuple of values handed back as the first gave it',
     sub(REPEATS, '        if out is not None and not isinstance(out, Value):\n'
                  '            return out\n', '', 1)),
    ('the value handed over handed back as one of its own',
     sub(REPEATS, '        if place == _GIVEN:\n            return out\n', '',
         1)),
    ('a guard written again without what it holds',
     sub(REPEATS, '            if (s.op not in _COPIED '
                  'or not same(s.predicate)\n',
         '            if (not same(s.predicate)\n', 1)),
    ('a predicate of its own kept from the first',
     sub(REPEATS, '            if (s.op not in _COPIED '
                  'or not same(s.predicate)\n',
         '            if (s.op not in _COPIED\n', 1)),
    ('an operand that is another each time kept from the first',
     sub(REPEATS, '                    or not all([same(x) or x.id in places '
                  'for x in s.args])\n', '', 1)),
    ('an access through a pointer of its own kept from the first',
     sub(REPEATS, '                    or not all([same(a.base) '
                  'for a in s.accesses])\n', '', 1)),
    ('a value named in an attribute kept from the first',
     sub(REPEATS, '                    or not all([same(x) for _, v in s.attrs\n'
                  '                                for x in _named(v)])\n', '',
         1)),
    ('a declared name declared again',
     sub(REPEATS, "                    or any([name == 'extern' "
                  "for name, _ in s.attrs])\n", '', 1)),
    ('a value named in text kept from the first',
     sub(REPEATS, '                    or (s.text is not None\n'
                  '                        and any([name in s.text '
                  'for name in names]))):\n', '                    ):\n', 1)),
    ('arithmetic the asker may have done as well done again',
     sub(REPEATS, '                    and not {at for _, at in own} '
                  '- {_GIVEN, place}):\n', '                    and False):\n',
         1)),
    ('arithmetic over what it hands back done again',
     sub(REPEATS, '                    and not {at for _, at in own} '
                  '- {_GIVEN, place}):\n',
         '                    and not {at for _, at in own} - {_GIVEN}):\n',
         1)),
    ('a value of another kind written as the first was',
     sub(REPEATS, '        if given is not None and _said(given) '
                  '!= made.given:\n            return build()\n', '', 1)),
    ('a value written in place not told of',
     sub(BUILD, '                if not written or not '
                'isinstance(a.base.type, BufferType):\n',
         '                if (not written\n'
         '                        and isinstance(a.base.type, BufferType)):\n',
         1)),
    ('the first write of an image not told of',
     sub(BUILD, '                if not written or not '
                'isinstance(a.base.type, BufferType):\n',
         '                if not isinstance(a.base.type, BufferType):\n', 1)),
    ('arithmetic over an image between two writes taken for one',
     sub(BUILD, '        # writes alone say nothing (`_wrote`).\n'
                '        self._epoch += 1\n',
         '        # writes alone say nothing (`_wrote`).\n', 1)),
    ('what another operation reads taken for the read of the one before',
     sub(BUILD, '        self._joined += 1\n        self._epoch += 1\n',
         '        self._joined += 1\n', 1)),
    ('what an attempt taken back computed taken to be there',
     sub(BUILD, '        scope.waiting = waiting\n        self._epoch += 1\n',
         '        scope.waiting = waiting\n', 1)),
    ('what is noted outside the body not told of',
     sub(BUILD, '        self._undo.append(undo)\n        self._epoch += 1\n',
         '        self._undo.append(undo)\n', 1)),
    ('a body of another width taken for this one',
     sub(MULTILINEAR, '                return ((*what, width, '
                      '*[names[at] for at in places])\n',
         '                return ((*what, *[names[at] for at in places])\n',
         1)),
    ('the steps of one body taken for one another',
     sub(MULTILINEAR, '                cells = [cell(places, i, c)\n',
         '                cells = [cell(places, i)\n', 1)),
    ('an operand taken for another one read at the same index',
     sub(MULTILINEAR, '                cells = [cell(places, i, c)\n',
         '                cells = [cell(places, c)\n', 1)),
    ('a partial sum read as the output is',
     sub(MULTILINEAR, "            value = again(cell(written_at, 'load', "
                      "turn),\n",
         "            value = again(cell(written_at, 'load'),\n", 1)),
    ('a partial sum written where the output is',
     sub(MULTILINEAR, "            again(cell(written_at, 'store', turn),\n",
         "            again(cell(written_at, 'store'),\n", 1)),
    ('the sum of the first step written at every step',
     sub(MULTILINEAR, '                  lambda: image.store(writer, '
                      'self._context, total, ns, False),\n'
                      '                  given=total)\n',
         '                  lambda: image.store(writer, self._context, total, '
         'ns, False))\n', 1)),
    ('a pack read for another body taken for the one of this',
     sub(MULTILINEAR, '                    v = again(None if (i, c) in packs '
                      'else at,\n',
         '                    v = again(at,\n', 1)),
    ('whether a cell is zero asked every time it is read',
     sub(MULTILINEAR, '            if cell not in zeros:\n',
         '            if True:\n', 1)),
    ('a cell the image does not hold taken for one it does',
     sub(SYM, '    return x._key() + (x._unstored,)\n',
         '    return x._key()\n', 1)),
    ('one element of a distributed dimension taken for the number',
     sub(SYM, '    return (int(x),)\n', '    return int(x)\n', 1)),
    ('a layout noted at every store',
     sub(SYM, '    if layout is None or layout == self.layout:\n'
              '      return\n    if writer is not None and hasattr(writer, '
              "'on_rollback'):\n",
         '    if layout is None:\n'
         "      return\n    if writer is not None and hasattr(writer, "
         "'on_rollback'):\n", 1)),
    ("a layout of numpy's integers taken for one of Python's",
     sub(SYM, '@lru_cache(maxsize=None, typed=True)\n'
              'def _one_axis(', '@lru_cache(maxsize=None)\n'
              'def _one_axis(', 1)),
])

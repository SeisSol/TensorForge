# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Transfers under way: loops wrapped so that the next round's data is on its
way, waits, barriers (`tests/pir`)."""

from pathlib import Path

from .edits import sub, subs
from .files import (ABSTR, AHEAD, ASYNCMEM, BARRIERS, BATCHLOOP, BUILD, CORE,
                    CROSSLANE, EMIT, ENGINES, ENTRIES, GEN, HIP, HIP_LEXIC,
                    LOAD, MLB, MOVE, ORACLE, PASSES, PREFETCH, SYM, TARGET,
                    TRANSFERS, WRAP)

GROUPS = {
    # The verifier has a copy's token in scope behind the region that issued
    # it, where its wait stands, and a load's token only where it was made.
    'risen': ('tests/pir/test_async_commit.py', [
        ("a copy's token kept inside the region that issued it",
         sub(PASSES, '            live.update(_risen(s))\n', '', 1)),
        ("a load's token rising with the copies'",
         sub(PASSES, '            if x.op == Op.COPY_ASYNC for t in x.target}',
             '            if x.op in (Op.COPY_ASYNC, Op.LOAD_ASYNC)'
             ' for t in x.target}', 1)),
    ]),

    # A transfer issued ahead of where its builder wrote it.
    'move': ('tests/pir/test_pir_move.py', [
        ('a transfer moved past whatever stands above it',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER and not x.regions) and not (\n'
                   '                crosses(moving, footprint(x))):',
             '        if False:', 1, within='_hoist')),
        ('a shared transfer moved across a barrier',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER',
             '        if not (x.op is Op.BARRIER', 1, within='_hoist')),
        ('the distance ignored',
         sub(MOVE, '            if len(passed) + 1 >= distance:',
             '            if len(passed) + 1 >= 1:', 1)),
        ('a pointer binding crossed',
         sub(MOVE, '        if _binding(x):\n            break',
             '        if False:\n            break', 1)),
        ('moved from the top down',
         sub(MOVE, '    for i in reversed(range(len(found))):',
             '    for i in range(len(found)):', 1)),
        ('its declaration left behind',
         sub(MOVE, '        if (x.op is Op.ALLOC and x.target\n'
                   '                and x.target[0].id == t.dest.id) or (',
             '        if False or (', 1)),
        ('the wait moved with the transfer',
         subs(TRANSFERS, ('retires(s) or s.op in', 's.op in'),
              ('retires(x) or x.op in', 'x.op in'),
              ('moves = x.op is Op.COPY_ASYNC or (',
               'moves = x.op is Op.COPY_ASYNC or retires(x) or ('))),
        ('the reads a merged run shares lifted out of it',
         sub(PASSES, "            elif loop.attr('rolled'):\n                # A merged run's loop keeps its reads.",
             "            elif False:\n                # A merged run's loop keeps its reads.", 1)),
        ('a transfer through what the trip binds taken out of the loop',
         sub(MOVE, '        if vid not in inside:\n            return True',
             '        if True:\n            return True', 1)),
        ('a transfer from what the loop writes taken out of it',
         sub(MOVE, '                    if writes(a) and any(accesses_conflict(r, a) for r in reads):',
             '                    if False:', 1)),
        ('a buffer something else in the loop writes filled once',
         sub(MOVE, '                        if writes(a) or order[id(x)] < start:',
             '                        if False:', 1)),
        ('a loop that may not run left with its transfers ahead of it',
         sub(AHEAD, '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0\n'
                   '            and lo < hi)',
             '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0)', 1)),
        ('a shared copy taken across the barriers of its loop',
         sub(MOVE, '        if t.shared and barrier:\n            continue',
             '        if False:\n            continue', 1)),
        ('the copy out of the loop and its wait left in it',
         sub(MOVE, '        waits = [x for x in body if retires(x) and x.waited is not None\n'
                   '                 and x.waited.id in tokens]',
             '        waits = []', 1)),
        ('the comment saying what a wait retires left behind',
         sub(MOVE, '            while j >= 0 and neutral(body[j]) and id(body[j]) not in mine:',
             '            while False:', 1)),
    ]),

    # A pipeline for every memory path.
    'pipelines': ('tests/pir/test_pir_move.py tests/pir/test_pir_wrap.py '
                  'tests/pir/test_wrap_loads.py::test_a_copy_wraps_in_a_pipeline_of_its_own '
                  'tests/pir/test_wrap_loads.py::test_an_unknown_pipeline_is_refused', [
        ('move counting every transfer, whatever its pipeline',
         sub(MOVE, '                and (not keys or keys[other] == keys[i])):',
             '                ):', 1)),
        ('wrap taking the first transfers of the body, whatever their pipeline',
         sub(WRAP, '            key = pipeline(t)\n', '            key = None\n', 1)),
        ('every path in one pipeline',
         sub(TRANSFERS, '    return t.dest.type.space\n', '    return None\n', 1)),
        ('the option not reaching the passes',
         sub(ABSTR, '    pipeline = pipelines(options.transfer_pipelines)\n',
             "    pipeline = pipelines('path')\n", 1)),
        ('an unknown pipeline taken for the default',
         sub(TRANSFERS, '    found = PIPELINES.get(name)\n',
             '    found = PIPELINES.get(name, memory_path)\n', 1)),
    ]),

    # A transfer for the next element issued right behind the last access to
    # its buffer: behind the last access and not the first, behind the head
    # it reads its pointer from, inside the guard with the masked element's
    # copy in the other arm, and where both paths must agree, at the tail.
    'early': ('tests/pir/test_pir_wrap.py '
              'tests/pir/test_wrap_loads.py::test_wrapped_write_lands_after_the_last_read '
              'tests/pir/test_wrap_loads.py::test_the_next_elements_registers_are_loaded_inside_the_guard '
              'tests/pir/test_wrap_loads.py::test_the_next_elements_registers_are_loaded_at_the_tail_unless_asked '
              'tests/pir/test_wrap_loads.py::test_issued_early_a_load_keeps_no_more_cover_than_it_needs', [
        ('issued early behind the first access to the buffer',
         sub(WRAP, '            last = _last_access(rest, dest)\n',
             '            last = _first_access(rest, dest)\n', 1)),
        ('issued early behind the first access inside the guard',
         sub(WRAP, '                last = _last_access(then, dest)\n',
             '                last = _first_access(then, dest)\n', 1)),
        ('issued early ahead of the head',
         sub(WRAP, '            at = self._spot(rest, max(last, floor),',
             '            at = self._spot(rest, last,', 1)),
        ('a buffer read behind the guard filled inside it',
         sub(WRAP, '                if last is None or _last_access(later, dest) is not None:',
             '                if last is None:', 1)),
        ('the masked element issuing nothing for its successor',
         sub(WRAP, '                rest_else += masked_arm\n', '                pass\n', 1)),
        ('a copy into shared memory issued in one arm of the guard',
         sub(WRAP, '            if (l.early and not p.rotate and l.guard_at is not None\n'
                   '                    and not p.transfer.shared):',
             '            if (l.early and not p.rotate and l.guard_at is not None):', 1)),
        ('a copy issued early ahead of the barrier closing the iteration',
         sub(WRAP, '            if last is None or (p.transfer.shared and closing is not None):',
             '            if last is None:', 1)),
        ('issued early whatever the cover',
         sub(WRAP, '        if self.l.cover <= 0:\n            return at\n',
             '        return at\n', 1)),
        ('issued early whatever the option',
         sub(ABSTR, '                           early=options.wrap_early,\n',
             '                           early=True,\n', 1)),
        ('the cover not reaching the wrap',
         sub(ABSTR, '                           early=options.wrap_early,\n'
                    '                           cover=options.issue_cover,\n',
             '                           early=options.wrap_early,\n'
             '                           cover=0,\n', 1)),
    ]),

    # The cover a transfer keeps: down to it and no further, up to the wait
    # for a copy, past only what it may cross and above a transfer of its
    # own pipeline; and the option reaching `move` through the pipeline.
    'cover': ('tests/pir/test_pir_move.py tests/lowering/test_issue_cover.py', [
        ('a capped transfer taken past one of its own pipeline',
         sub(MOVE, '        if other is not None and other != k and keys[other] == keys[k]:\n'
                   '            break\n', '', 1)),
        ('a capped transfer taken past what it may not cross',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER and not x.regions) and not (\n'
                   '                crosses(moving, footprint(x))):\n'
                   '            break\n', '', 1, within='_sink')),
        ('a capped shared transfer taken past a barrier',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER',
             '        if not (x.op is Op.BARRIER', 1, within='_sink')),
        ('a capped transfer taken below its cover',
         sub(MOVE, '        if ahead - units[n] < cover:\n            break\n', '', 1)),
        ('a copy capped against its first read rather than its wait',
         sub(MOVE, '    copied = bool(t.tokens())\n', '    copied = False\n', 1)),
        ('the cap left out of the pipeline',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             '    if move is not None and move.cover > 0:\n', '    if False:\n', 1)),
        ('the cover not reaching move',
         sub(ABSTR, '                           cover=options.issue_cover)\n'
                    '    if getattr(options, \'enable_wrap_loads\', False):',
             '                           cover=0)\n'
             '    if getattr(options, \'enable_wrap_loads\', False):', 1)),
    ]),

    # A transfer is one tag: a loader out of global memory tags what it
    # writes and nothing else does, two in a row stay two, and the passes
    # ahead of the ones that move a transfer neither lose the tag nor stop at
    # it.
    'tags': ('tests/pir/test_pir_transfers.py', [
        ('two transfers into one buffer read as one',
         sub(TRANSFERS, '                and current.tag == tag(s)\n', '', 1)),
        ('a transfer opened inside a transfer',
         sub(BUILD, "        if self._in_transfer:\n"
                    "            raise IRError('a transfer opened inside a transfer')\n",
             '', 1)),
        # The tag is one of the attributes cse leaves out of a key
        # (`_NO_KEY`); it alone is taken back in.
        ('the tag part of what cse compares',
         sub(PASSES, "_NO_KEY = frozenset(('transfer', 'unstored', 'asked_by')",
             "_NO_KEY = frozenset(('unstored', 'asked_by')", 1)),
        ('a scope a transfer opened kept by flatten',
         sub(PASSES, "            and all(k == 'transfer' for k, _ in s.attrs)\n",
             '            and not s.attrs\n', 1)),
        ('the tag of a scope flatten takes away dropped',
         sub(PASSES, '            out.extend(s.regions[0].body if tag is None\n'
                     '                       else (tagged(x, tag) for x in s.regions[0].body))\n',
             '            out.extend(s.regions[0].body)\n', 1)),
        ('a loader into registers writing no tag',
         sub(LOAD, 'class GlbToRegLoader(MemoryInstruction, LoadInstruction):\n'
                   '  _transfer = True\n',
             'class GlbToRegLoader(MemoryInstruction, LoadInstruction):\n'
             '  _transfer = False\n', 1)),
        ('a loader into shared memory writing no tag',
         sub(LOAD, 'class GlbToShrLoader(AbstractShrMemWrite, LoadInstruction):\n'
                   '  _transfer = True\n',
             'class GlbToShrLoader(AbstractShrMemWrite, LoadInstruction):\n'
             '  _transfer = False\n', 1)),
        ('the wait for a copy tagged as the copy',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '  _transfer = False\n', '  _transfer = True\n', 1)),
    ]),

    # A transfer into registers without a branch: its ragged tail read on
    # every lane, and the next element's flag in the predicate of its loads
    # -- ahead of the predicate they have, into registers only, and not under
    # the explicit vector.
    'ternary': ('tests/pir/test_pir_wrap.py '
                'tests/lowering/test_full_lane_tails.py::test_a_transfer_into_registers_reads_its_tail_on_every_lane '
                'tests/lowering/test_full_lane_tails.py::test_a_lead_origin_shift_keeps_the_tail_narrow '
                'tests/pir/test_wrap_loads.py::test_the_next_elements_pointer_is_followed_where_its_flag_holds', [
        ('the tail of a transfer into registers in a branch',
         sub(LOAD, '                             full_lane=(self._full_lane_tail(i)\n'
                   '                                        if i == lead_pos else False))]',
             '                             full_lane=False)]', 1)),
        ('the loader reading its tail on every lane whatever the option',
         sub(LOAD, "    if not getattr(opts, 'full_lane_tails', False) or self._lead_width != 1:\n",
             '    if self._lead_width != 1:\n', 1)),
        # The whole box keeps its own answer (`_branch_tail`); every window
        # of it, an image of its own or not, is read on every lane.
        ('a window of the box read on every lane',
         sub(LOAD, '    return self._fresh_window(i, window)\n',
             '    return True\n', 1)),
        ('the flag in a block around a transfer into registers',
         sub(WRAP, '            predicated = (None if self.l.explicit_simd\n'
                   '                          else self._predicated(stmts, cond))\n',
             '            predicated = None\n', 1)),
        ('the flag in the predicate under the explicit vector',
         sub(WRAP, '            predicated = (None if self.l.explicit_simd\n'
                   '                          else self._predicated(stmts, cond))\n',
             '            predicated = self._predicated(stmts, cond)\n', 1)),
        ('the explicit vector not reaching wrap',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             '                             cover=self._cover,\n'
             '                             explicit_simd=pc.explicit_simd,\n',
             '                             cover=self._cover,\n', 1)),
        ("a load's own predicate dropped for the flag",
         sub(WRAP, '            if held is None:\n                return cond\n',
             '            return cond\n', 1)),
        ('a copy into shared memory predicated load by load',
         sub(WRAP, '                if writes(a) and a.space is not MemSpace.REGISTER:\n'
                   '                    return None\n', '', 1)),
    ]),

    # AMD's LDS-DMA: its waits written on vmcnt, the copies it can write.
    'ldsdma': ('tests/pir/test_pir_engines.py', [
        ('a wait for the DMA counting the loads into registers too',
         sub(ASYNCMEM, "        return s.with_attr('count', pinned)\n",
             "        return s.with_attr('count', unified)\n", 1)),
        ('a predicated copy counted behind a wait',
         sub(ASYNCMEM, "    return s.predicate is None and engines.one_to_one(s.attr('engine'))\n",
             "    return engines.one_to_one(s.attr('engine'))\n", 1)),
        ('any destination taken for the lane past a base',
         sub(ENGINES, '    if len(dst) != 1 or not lane_linear(dst[0], defs):\n',
             '    if len(dst) != 1:\n', 1)),
        ('a guard that leaves out the first lane taken',
         sub(ENGINES, '        if not isinstance(cond, tuple) and not lane_prefix(cond, defs):\n',
             '        if False:\n', 1)),
        ('a copy of a narrow multiplication taken',
         sub(ENGINES, '    if threads % wave:\n',
             '    if False:\n', 1, within='lds_dma_refusal')),
        ('a drain in a body of DMA copies written as nothing',
         sub(EMIT, "            if cls == 'all' and self._copy_counter is not None:\n",
             '            if False:\n', 1)),
        ('AMD staging through the DMA whatever the option',
         sub(TARGET, "                or not getattr(options, 'amd_async_copies', False)\n",
             '', 1)),
        ('the interpreter landing every copy at any wait',
         sub(ORACLE, '            keep = tracker.vmcnt_of(stmt)\n',
             '            keep = 0\n', 1)),
        ('the interpreter writing each lane at its own address',
         sub(ORACLE, "        base = base + int(first.ev(dm.group('di')))\n",
             "        base = base + int(self.ev(dm.group('di'))) - self.lane % Races.DMA_WAVE\n", 1)),
        ('the interpreter landing no copy at a block barrier',
         sub(ORACLE, '        if kind == \'barrier\' and tracker.drains(stmt):\n',
             '        if False:\n', 1)),
    ]),

    # The transfer for the next element, issued across the back edge.
    'wrap': ('tests/pir/test_pir_wrap.py tests/pir/test_pass_pipeline.py', [
        ('a binding a kept binding reads dropped',
         sub(WRAP, '    pending = list(read)\n', '    pending = []\n', 1)),
        ('the tail fetches the element the iteration computes',
         sub(WRAP, '        tail_copy.given(l.k, l.next)',
             '        tail_copy.given(l.k, l.k)', 1)),
        ('the distance ignored',
         sub(WRAP, '            if count.get(key, 0) < (distance if asked is None else asked[1]):',
             '            if count.get(key, 0) < (1 if asked is None else asked[1]):', 1)),
        ('a buffer another statement writes moved all the same',
         sub(WRAP, "            if any(writes(a) and same(a.base, d) for a in x.accesses):\n"
                   "                raise Refusal('the buffer is written by more than this '",
             "            if False:\n"
             "                raise Refusal('the buffer is written by more than this '", 1)),
        ('a shared transfer moved across a barrier ahead of it',
         sub(WRAP, '            if t.shared and (x.op is Op.BARRIER or x.effect & Effect.BARRIER):',
             '            if False:', 1)),
        ('a shared tail ahead of the barrier that fences it',
         sub(WRAP, '            rest[closing + 1:closing + 1] = tails_shared',
             '            rest[closing:closing] = tails_shared', 1)),
        ('the masked path leaves the copy it skipped the wait of in flight',
         sub(WRAP, '            if waits and not lift:\n                # A masked element skips',
             '            if False:\n                # A masked element skips', 1)),
        ('an element\'s own pointer followed under no flag',
         sub(WRAP, '            if p.owns_pointer and peel_flag is not None:',
             '            if False:', 1)),
        ('a loop rewritten without a cloned dependency handed back unchanged',
         sub(WRAP, '    if not rewritten:\n        return given',
             '    if not copied:\n        return given', 1)),
        ('a second stage taken from the element',
         sub(WRAP, "            following = b.op('bitxor', INDEX, stage, 1, hint='stageNext')",
             "            following = b.op('bitxor', INDEX, l.k, 1, hint='stageNext')", 1)),
        ('the stage never advanced',
         sub(WRAP, '            yielded.append(following)',
             '            yielded.append(carried[-1])', 1)),
        ('a copy into the second stage left at the tail',
         sub(WRAP, '                heads += tail\n            elif l.early and l.guard_at is None:',
             '                tails_shared.extend(tail)\n            elif l.early and l.guard_at is None:', 1)),
        ('the masked path drains behind a copy at the head',
         subs(WRAP, ('            if waits and not lift:',
                     '            if waits:'),
              ('            if (waits and not lift) or masked_arm:',
               '            if waits or masked_arm:'))),
        ('the stage read declared dead where the other is filled',
         sub(WRAP, "                tail = [x for x in tail if not (\n"
                   "                    x.op is Op.MARK and x.attr('mark') == 'defines')]",
             "                tail = list(tail)", 1)),
        ('loads and stores given a second stage',
         sub(WRAP, "        if not tokens:\n            return ('its copies are loads and stores",
             "        if False:\n            return ('its copies are loads and stores", 1)),
        ('the stage of a window not spelled',
         sub(EMIT, '                    off = off.format(*(self.operand(a) for a in s.args))',
             '                    pass', 1)),
        ('a counted loop left as it is',
         sub(WRAP, "        if counted(s) and (kind == 'run' or transfers(s.regions[0].body)):",
             "        if False:", 1)),
        ('the trip after the last one fetched',
         sub(WRAP, "    following = b.op('select', counter.type, inside, ahead, counter,\n"
                   "                     hint='trip')",
             "    following = ahead", 1)),
        ('a counted loop wrapped again as a batch loop',
         sub(WRAP, "                or s.attr('first') is None or id(s) in done):",
             "                or s.attr('first') is None):", 1)),
        ('a value its consumer spells twice inlined',
         sub(EMIT, '        out = [(a, times.get(i, 1)) for i, a in enumerate(s.args)',
             '        out = [(a, 1) for i, a in enumerate(s.args)', 1)),
    ]),

    # Any loop whose trips are counted, and not only a merged run's: moved in
    # by `move` and `wrap` alike, the innermost first, a transfer's own hops
    # left alone.
    'counted': ('tests/pir/test_counted_loops.py '
                'tests/pir/test_pir_move.py::test_any_counted_loop_loses_what_every_trip_does_alike '
                'tests/pir/test_pir_move.py::test_a_loop_that_may_not_run_keeps_its_transfers', [
        ('a counted loop no run was rolled into passed over',
         sub(AHEAD, "    if s.op is not Op.FOR or not s.regions or s.attr('next') is not None:",
             "    if s.op is not Op.FOR or not s.regions or s.attr('next') is not None or not s.attr('rolled'):", 1)),
        ('a loop that may not run taken for a counted one',
         sub(AHEAD, '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0\n'
                    '            and lo < hi)',
             '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0)', 1)),
        ('a loop over bounds known at run time taken for a counted one',
         sub(AHEAD, '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0\n'
                    '            and lo < hi)',
             '    return (isinstance(step, int) and step > 0\n'
             '            and (not all(isinstance(x, int) for x in (lo, hi)) or lo < hi))', 1)),
        ("a transfer's own hops wrapped",
         sub(WRAP, "            if id(s) in pieces:\n                # A transfer's own loop",
             "            if False:\n                # A transfer's own loop", 1)),
        ('the outer loop first',
         sub(WRAP, "        regions = []\n        for r in s.regions:\n            inner, changed = _runs(",
             "        regions = []\n        for r in (() if counted(s) else s.regions):\n            inner, changed = _runs(", 1)),
        ('a reduction without a transfer reported',
         sub(WRAP, "        if counted(s) and (kind == 'run' or transfers(s.regions[0].body)):",
             "        if counted(s):", 1)),
        ('the loop itself taken for what stands around it',
         sub(WRAP, '            around = tuple(x for x in body if x is not held)\n',
             '            around = tuple(body)\n', 1)),
    ]),

    # An element's entry of the index list read once and carried across the
    # batch loop: the next element's entry carried, the peel's starting the
    # loop, nothing carried that nothing reads, a stack's elements each their
    # own, the entry after next read once for the staged pointers -- and the
    # switch that turns all of it off.
    'carryindex': ('tests/pir/test_carry_element_index.py -n 6', [
        ("the element's own entry carried instead of the next one's",
         sub(WRAP, '            yields.append(ahead)\n',
             '            yields.append(held)\n', 1)),
        ("the loop started with the next element's entry, not the peel's",
         sub(WRAP, '            inits.append(first)\n',
             '            inits.append(ahead)\n', 1)),
        ('an entry carried where nothing left in the body reads it',
         sub(WRAP, '            if (not plain or id(s) not in alive or first is None\n',
             '            if (not plain or first is None\n', 1)),
        ("a stack's elements reading its first element's entry",
         sub(BATCHLOOP, 'GetElementPtr.list_entry(stacking.element(k, e)),',
             'GetElementPtr.list_entry(stacking.element(k, 0)),', 1)),
        ('the entry after next read again for every pointer staged',
         sub(WRAP, '            fetch = ahead_copy.stmts(_unseen(reads, ahead_copy), named=True)\n',
             '            fetch = ahead_copy.stmts(reads, named=True)\n', 1)),
        ('the switch ignored',
         sub(BATCHLOOP, "                              .carry_element_index) == 'never'\n",
             "                              .carry_element_index) == 'off'\n", 1)),
    ]),

    # Whether the loop carries an entry (`pir.entries`): the rule kept, the
    # peak a stretch and not a statement, the reader looked for through the
    # bindings and through a store's symbol.
    'carrydistance': ('tests/pir/test_carry_element_index.py -n 6', [
        ('every entry the body reads carried, the rule ignored',
         sub(WRAP, "            if l.carry == 'auto':\n",
             "            if False:\n", 1)),
        ('the peak taken for the one statement at the maximum',
         sub(ENTRIES, 'SCARCE = 0.9\n', 'SCARCE = 1.0\n', 1)),
        ('a binding taken for the reader of the entry',
         sub(ENTRIES, '        if _binds_address(x):\n', '        if False:\n', 1)),
        ("a store's destination not read through its symbol",
         sub(ENTRIES, '    if names and any(not isinstance(a, Value)\n',
             '    if False and any(not isinstance(a, Value)\n', 1)),
        ('the stretch judged by the pressure at its reader alone',
         sub(ENTRIES, '        return max(self._curve[:j + 1]) < self._scarce\n',
             '        return self._curve[j] < self._scarce\n', 1)),
    ]),

    # An accumulated output's read one element ahead (`Options.wrap_outputs`):
    # the request its image makes -- for an output the caller hands in --, what
    # the pass does with it under each mode, the exposure, and the price -- the
    # step, the file, the image, the block -- with the probing build standing
    # where it does not pay and built again, taking the reads, where it does.
    'wrapoutputs': ('tests/pir/test_wrap_outputs.py -n 4', [
        ('the output never asks for its read',
         sub(MLB, '      registerAlloc.ahead = ahead\n', '      pass\n', 1)),
        ('the request at the distance the pass has',
         sub(WRAP, 'WRAP_OUTPUT = (1, 1 << 16)\n', 'WRAP_OUTPUT = (1, 1)\n', 1)),
        ('never taking the read all the same',
         sub(WRAP, "                if (self.kind is not None or self.outputs == 'never'\n",
             '                if (self.kind is not None\n', 1)),
        ("a read the distance takes priced as an output's",
         sub(WRAP, '                        or count.get(key, 0) < distance):\n',
             '                        ):\n', 1)),
        ('auto taking a read the element reads more behind',
         sub(WRAP, '        if t is not found[-1]:\n', '        if False:\n', 1)),
        ('auto taking a read nothing prices',
         sub(WRAP, "        if self.price is None:\n"
                   "            raise Refusal('nothing prices its image here')\n",
             '        if self.price is None:\n            return\n', 1)),
        ('the step left out of the price',
         sub(ABSTR, '    if blocks(before) > blocks(ceiling):\n',
             '    if False:\n', 1)),
        ('the file left out of the price',
         sub(ABSTR, '    if after > ceiling:\n', '    if False:\n', 1)),
        ('the image left out of the price',
         sub(ABSTR, '    why = (price(out, max(probed.images)) if price is not None\n',
             '    why = (price(out, 0) if price is not None\n', 1)),
        ('a body that does not pay built again, taking the reads',
         sub(ABSTR, '    if why is not None:\n      if metrics is not None',
             '    if False:\n      if metrics is not None', 1)),
        ('a body that pays not built again',
         sub(ABSTR, '    context.outputs_take = True\n',
             '    return out\n    context.outputs_take = True\n', 1)),
        ('the probing build taking the reads',
         sub(ABSTR, '    return None if self.take else self.PROBED\n',
             '    return None\n', 1)),
        ('an output an earlier section wrote asking for its read',
         sub(MLB, "    if getattr(tensor, 'written_before', False):\n"
                  "      return None\n", '', 1)),
        ('what an earlier section wrote forgotten',
         sub(GEN, '        tensor.written_before = any(w < position for w in where)\n',
             '        tensor.written_before = False\n', 1)),
        ('the block taken for its lanes',
         sub(GEN, '        block_threads=self._num_threads * (obj.get_mults_per_block() or 1),',
             '        block_threads=self._num_threads,', 1)),
    ]),

    # A block holds no more multiplications than it has barriers for, and
    # the barrier behind a bulk copy's arming is the multiplication's own.
    'barrierbudget': ('tests/pir/test_barrier_scope.py tests/lowering/test_stage_members.py', [
        ('no limit on the named barriers',
         sub(TARGET, '            return self.lexic.NAMED_BARRIERS - 1\n',
             '            return None\n', 1)),
        ('the stage group past the named barriers',
         sub(GEN, '    if limit is not None and group > limit:\n',
             '    if False:\n', 1)),
        ("the bulk copy's barrier a multiplication's at any width",
         sub(LOAD, '        participants=SyncThreads(self._context,\n'
                   '                                 self._num_threads).participants(),\n',
             '', 1)),
        ('a barrier of one multiplication spelled where it has none',
         sub(ENGINES, '        if sync_mult is not None and not sync_mult(obj.threads):',
             '        if False:', 1)),
        ('the finished body not weighed against the block',
         sub(GEN, '    self._check_barriers(body, index)\n', '', 1)),
        ('a block of any size taken for one the target meets apart',
         sub(PASSES, '    if separable is None or mults_per_block <= separable:\n'
                     '        return []\n',
             '    return []\n', 1)),
        ("a block barrier taken for a multiplication's",
         sub(ENGINES, '    if any(obj.per_mult for obj in objects(body)):',
             '    if any(True for obj in objects(body)):', 1)),
        ('a barrier inside a loop not seen',
         sub(ENGINES, '    for s in walk_stmts(tuple(body)):\n'
                      '        if s.op in REGISTRY:',
             '    for s in tuple(body):\n'
             '        if s.op in REGISTRY:', 1)),
        ('a fold over every lane taken for one over some',
         sub(CROSSLANE, '        if width >= self._num_threads and not writer._explicit_simd():',
             '        if False:', 1)),
        ('a fold over some lanes taken for one over every lane',
         sub(CROSSLANE, '        if width >= self._num_threads and not writer._explicit_simd():',
             '        if not writer._explicit_simd():', 1)),
        ('a fold over every lane as lane-varying as what it folds',
         sub(BUILD, '                            uniform=max(Uniformity.MULT, _join((value,))))\n',
             '                            uniform=_join((value,)))\n', 1)),
    ]),

    # Groups that change places across a loop's back edge are no steady
    # state.
    'swap': ('tests/pir/test_loop_carried.py', [
        ('a steady state told by how many groups are in flight',
         sub(ASYNCMEM, '                and _carried(trial, s).same(entry))',
             '                and len(trial.outstanding) == len(entry.outstanding))', 1)),
    ]),

    # A carried copy retired early by a younger wait leaves the loop's
    # pipeline steady.
    'steady': ('tests/pir/test_loop_carried.py', [
        ('an iteration that leaves a carried group retired out of balance',
         sub(ASYNCMEM, '               and _settles(trial, entry, s))',
             '               and False)', 1)),
        ('the shorter state carried on behind the loop',
         sub(ASYNCMEM, '    if settled:\n        # The longer of the two states',
             '    if False:\n        # The longer of the two states', 1)),
    ]),

    # Barrier placement keeps what it found for a statement and a state; a
    # memo keyed by less than both answers for another one.
    'barrierwalks': ('tests/pir/test_pir_barriers.py tests/frontend/test_ternary.py', [
        ('a construct placed once whatever the state it arrives with',
         sub(BARRIERS, '        key = (id(s), state.frozen(), level)\n',
             '        key = (id(s), level)\n', 1)),
        ('the hazards on the way into a construct found once whatever the state',
         sub(BARRIERS, '        key = (id(s), state.frozen())\n',
             '        key = id(s)\n', 1)),
        ("one statement's accesses taken for every other's",
         sub(BARRIERS, '        hit = self._accesses.get(id(s))\n',
             '        hit = next(iter(self._accesses.values()), None)\n', 1)),
        ('an access no barrier reaches counted at every pass',
         sub(BARRIERS, '                        unfenced.add(id(inner))\n',
             '                        unfenced.add(len(unfenced))\n', 1)),
    ]),

    # The cache hints for the element the loop reaches next.
    'prefetch': ('tests/pir/test_pir_prefetch.py tests/lowering/test_prefetch_batch.py '
                 'tests/lowering/test_prefetch_data.py', [
        ('the entry asked for at the element\'s own index',
         sub(PREFETCH, '            b.prefetch(base, self.l.next, level=self.level)',
             '            b.prefetch(base, self.l.element, level=self.level)', 1)),
        ('an entry asked for once per binding reading it',
         sub(PREFETCH, '            if id(base) in seen:\n                continue\n',
             '', 1)),
        ('the data asked for of the element itself',
         sub(PREFETCH, '        clone.given(self.l.element, self.l.next)',
             '        clone.given(self.l.element, self.l.element)', 1)),
        ('what binds the element copied for its successor',
         sub(AHEAD, '        inner = {self.element.id}', '        inner = set()', 1)),
        ('a hint per element rather than per line',
         sub(PREFETCH, '        per = max(1, self.line_bytes // elem)',
             '        per = 1', 1)),
        ('an element\'s own pointer followed under no flag',
         sub(PREFETCH, '        if tails and owns and l.flag_word is not None:',
             '        if False:', 1)),
        ('the flag named as the wrap names its own',
         sub(PREFETCH, "'allowed_hint'", "'allowed_next'", 1)),
        ('the tail behind the barrier closing the iteration',
         sub(PREFETCH, '            body[closing:closing] = tails',
             '            body[closing + 1:closing + 1] = tails', 1)),
        ('the head ahead of what it reads',
         sub(PREFETCH, '        at = behind_defs(body, head)', '        at = 0', 1)),
        ('what the element stores ahead of reading it back asked for',
         sub(PREFETCH, '                    written.get(_buffer(a.base), at) < at\n',
             '                    False\n', 1)),
        ('what the element stores asked for until it is stored',
         sub(PREFETCH, '                    written.get(_buffer(a.base), at) < at\n',
             '                    _buffer(a.base) in written\n', 1)),
        ('a compressed operand asked for over its view',
         sub(Path('src/tensorforge/backend/instructions/ptr_manip.py'),
             "              or not getattr(tensor, 'is_dense', lambda: True)()]\n",
             "              or False]\n", 1, within='GetElementPtr._extent')),
    ]),

    # Where the threads meet, from the order of the final body.
    'barriers': ('tests/pir/test_pir_barriers.py tests/lowering/test_rank0_operands.py', [
        ('a read of what another lane wrote not met',
         sub(BARRIERS, '            for hit in hits:\n                needed = True',
             '            for hit in ():\n                needed = True', 1)),
        ('a write over bytes read since the last barrier not met',
         sub(BARRIERS, '                if _overlap(ext, rext):\n                    needed = True',
             '                if False:\n                    needed = True', 1)),
        ('extents of other buffers taken for disjoint',
         sub(BARRIERS, '    return la < hb and lb < ha', '    return False', 1)),
        ('a store after a clearing store not met',
         sub(BARRIERS, '            for where in cleared:\n                needed = True',
             '            for where in ():\n                needed = True', 1)),
        ('a store over what a copy brought not met',
         sub(BARRIERS, '            if retires(s):\n'
                       '                out.cleared[key] = root\n', '', 1)),
        ('a clearing store after a store not met',
         sub(BARRIERS, "        if s.attr('mark') == 'clears':",
             "        if False:", 1)),
        ('the back edge not followed',
         sub(BARRIERS, '            for _ in range(8):', '            for _ in range(1):', 1)),
        ('a barrier already there not counted',
         sub(BARRIERS, '        if level is not None:\n            return state.fence(level)',
             '        if level is not None:\n            return state', 1)),
        ('a barrier put inside a block some lanes skip',
         sub(BARRIERS, '            if inner < self.arrival:\n                if needed:',
             '            if False:\n                if needed:', 1)),
        ('a statement that says nothing taken to touch nothing',
         sub(BARRIERS, "                reads.append((_OPAQUE, _ANYWHERE, MULT))\n"
                       "                writes.append((_OPAQUE, _ANYWHERE, MULT))\n",
             "", 1)),
    ]),

    # The barrier between two stores of one tensor by other lanes, in shared
    # and in global memory.
    'otherlanes': ('tests/pir/test_pir_barriers.py tests/pir/test_cell_lanes.py '
                   'tests/pir/test_memory_ordering.py::'
                   'test_a_slice_over_rows_other_lanes_stored_is_what_stays', [
        ('two stores never made to wait for each other',
         sub(BARRIERS, '            else other_lanes(mine, other))\n',
             '            else False)\n', 1)),
        ('two stores that agree made to wait',
         sub(CORE, '    return bool(a) and bool(b) and a != b\n',
             '    return bool(a) and bool(b)\n', 1)),
        ('a store that does not say whose its cells are waited for',
         sub(CORE, '    return bool(a) and bool(b) and a != b\n',
             '    return a != b\n', 1)),
        ('the stores of shared memory left out',
         sub(BARRIERS, '            if a.cells and a.base is not None and int(a.kind) & _M_WRITES:\n',
             '            if False:\n', 1)),
        ('a store of shared memory not asked whose its cells are',
         sub(SYM, '    if (self.stype not in (SymbolType.Global, SymbolType.Batch,\n'
                  '                           SymbolType.SharedMem)\n',
             '    if (self.stype not in (SymbolType.Global, SymbolType.Batch)\n', 1)),
    ]),
}

#: The barrier objects of multiplications wider than a wave: the prologue and
#: the rendezvous as the compiler builds them.  The header's need `hipcc`:
#: without one the tests that read the machine code are skipped.
GROUPS['namedbarriers'] = ('tests/pir/test_named_barriers.py -n 4', [
    ('the objects given a count of one wave',
     sub(HIP, '  __builtin_amdgcn_s_barrier_init(barrier, Waves);\n',
         '  __builtin_amdgcn_s_barrier_init(barrier, 1);\n', 1)),
    ('the objects joined ahead of the block\'s barrier',
     sub(HIP, '  __syncthreads();\n  __builtin_amdgcn_s_barrier_join(barrier);\n',
         '  __builtin_amdgcn_s_barrier_join(barrier);\n  __syncthreads();\n', 1)),
    ('a rendezvous without its signal',
     sub(HIP, '  __builtin_amdgcn_s_barrier_signal_var(barrier, 0);\n'
              '  __builtin_amdgcn_s_barrier_wait(1);\n',
         '  __builtin_amdgcn_s_barrier_wait(1);\n', 1)),
    ('the count in lanes',
     sub(HIP_LEXIC, 'joinNamedBarrier<{num_threads // wave}>(',
         'joinNamedBarrier<{num_threads}>(', 1)),
])

#: A write over bytes that another buffer was written on.
GROUPS['writtenbytes'] = ('tests/pir/test_pir_barriers.py', [
    ('bytes written over what another buffer was stored in',
     sub(BARRIERS, '                if (other != key and here is not None '
                   'and there is not None\n',
         '                if (False and here is not None '
         'and there is not None\n', 1)),
    ('two stores into one buffer kept apart',
     sub(BARRIERS, '                if (other != key and here is not None '
                   'and there is not None\n',
         '                if (here is not None and there is not None\n', 1)),
    ('a buffer of several windows taken to sit in the first',
     sub(BARRIERS, '                self.places[key] = (ext[0], None, None)\n',
         '                pass\n', 1)),
])

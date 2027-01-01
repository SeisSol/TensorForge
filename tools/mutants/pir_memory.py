# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where the pseudo-IR puts what a body holds, and what its accesses reach:
banks, layouts, the arena, pieces of a load, the bounds of a launch
(`tests/pir`)."""

from pathlib import Path

from .edits import sub, subs
from .files import (ABSTR, ALLOC, ATOMICS, BANKS, BARRIERS, BLOCKS, BUILD,
                    CORE, EMIT, FLOW, GEN, HOST_RUN, INTEL_SPMD, LANE_BASES,
                    LAYOUT, LOAD, MLB, OPB, ORACLE, PASSES, PIPE, PTR, REACH,
                    SHARDS, SPMD_H, SUBJECT, SYM, TRIPS)

GROUPS = {
    # The IR-level bank analysis.  A mistake in it that over-reports is the
    # kind that gets a check ignored.
    'irbanks': ('tests/pir/test_pir_banks.py tests/pir/test_pir_swizzle.py::'
                'test_a_generated_window_takes_the_volume_rule', [
        ('the volume rule picks a width the pattern does not want',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    while width * 2 <= self._BANKS and volume % (width * granule * 2) == 0:',
             '    while width * 2 <= 8 and volume % (width * granule * 2) == 0:', 1)),
        ('the recommender scores every candidate the same',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '                if candidate > 1:',
             '                if False:', 1)),
        ('the second arm of a branch taken for the first',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '        holds = in_first_arm(parent, inner)\n',
             '        holds = True\n', 1)),
        ('a dead access counted as one the hardware makes',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             'def optimize(body: Tuple[Stmt, ...], *, explicit_simd: bool = False,',
             'def optimize(body, *_a, **_k):\n    return body\n\n\n'
             'def _optimize(body: Tuple[Stmt, ...], *, explicit_simd: bool = False,', 1)),
        ('guards ignored, so inactive lanes count',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '        if parent.op is not Op.IF:\n            continue',
             '        if True:\n            continue', 1)),
        ('the width read from the target for a store too',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             "            carrier = (stmt.target[0] if stmt.op == Op.LOAD and stmt.target\n"
             "                       else stmt.args[1] if len(stmt.args) > 1 else None)\n",
             "            carrier = stmt.target[0] if stmt.target else None\n", 1,
             within='analyze')),
        ('a width recommended for a store read from its target',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             "            carrier = (stmt.target[0] if stmt.op == Op.LOAD and stmt.target\n"
             "                       else stmt.args[1] if len(stmt.args) > 1 else None)\n",
             "            carrier = stmt.target[0] if stmt.target else None\n", 1,
             within='recommend')),
        ('a numpy integer is not an integer again',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '            return (operator.index(operand),) * len(lanes), -1',
             '            return ((operand if isinstance(operand, int) else 1 / 0,)\n'
             '                    * len(lanes), -1)', 1)),
        ('a loop variable no longer resolves to its bound',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '        if (stmt.op in (Op.FOR, Op.WHILE) and stmt.regions\n'
             '                and stmt.regions[0].args):',
             '        if False:', 1)),
        ('an unreadable address counted rather than refused',
         sub(Path('src/tensorforge/backend/pir/banks.py'), '                unresolved += 1\n                continue',
             '                continue', 1)),
    ]),

    # A tile's permutation lives on the buffer so no access can forget it.
    'swizzle': ('tests/pir/test_pir_swizzle.py', [
        ('esimd allowed to swizzle, so a vector read reorders itself',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    if _explicit_simd(self._context):\n      return None',
             '    if False:\n      return None', 1)),
        ('a window written outside `store` swizzled anyway',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '      if not self._structured_copy(writer):\n        return None',
             '      if False:\n        return None', 1)),
        ('the vector cast survives the pointer rewrite',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             '        m = _VECTOR_ACCESS.match(access.strip())',
             '        m = None', 1)),
        ('the C tile loses its swizzle',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile'))", 1)),
        ('the C tile takes the B tile\'s width',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile',\n                         swizzle=XorSwizzle(atom.k)))", 1)),
        ('the C tile swizzled over the wave whatever the element size',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile',\n                         swizzle=XorSwizzle(WAVE)))", 1)),
        ('a named load falls back to text',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "            attrs += [('extern', extern)]",
             '            pass', 1)),
        ('a raw access to a swizzled buffer goes unnoticed',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        self._check_swizzles_are_total(body)', '        pass', 1)),
        ('the symbol is not resolved to its buffer, so nothing is swizzled',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        buf = base.pir_buffer(self) if hasattr(base, 'pir_buffer') else base",
             '        buf = base', 1)),
        ('the window width stops dividing the volume',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    while width * 2 <= self._BANKS and volume % (width * granule * 2) == 0:',
             '    while width * 2 <= self._BANKS:', 1)),
        ('an odd volume swizzled anyway',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    if width < 2:\n      return None',
             '    if False:\n      return None', 1)),
        ('the volume is taken as the row width again',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    volume = 1\n    for n in self._dest.data_view.shape:\n      volume *= n',
             '    volume = self._dest.data_view.shape[0]', 1)),
        ('the load stops applying it',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        indices = self._shifted(tuple(self._swizzled(base, i) for i in indices),\n'
             '                                shift)\n'
             '        if uniform is None:',
             '        indices = self._shifted(tuple(indices), shift)\n'
             '        if uniform is None:', 1)),
        ('the store stops applying it',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        indices = self._shifted(tuple(self._swizzled(base, i) for i in indices),\n'
             '                                shift)\n'
             '        kind = Effect.ATOMIC if atomic else Effect.WRITE',
             '        indices = self._shifted(tuple(indices), shift)\n'
             '        kind = Effect.ATOMIC if atomic else Effect.WRITE', 1)),
        ('the permutation stops being a bijection',
         sub(Path('src/tensorforge/backend/pir/core.py'),
             'return (g ^ ((g // self.span) % self.width)) * self.granule + r',
             'return (g ^ (g % self.width)) * self.granule + r', 1)),
        ('a non-power-of-two width accepted',
         sub(Path('src/tensorforge/backend/pir/core.py'),
             'if self.width < 1 or self.width & (self.width - 1):',
             'if False:', 1)),
        ('the divide is by the wrong amount',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        bits = swz.span.bit_length() - 1",
             "        bits = swz.span.bit_length()", 1)),
        ('the B tile loses its swizzle',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='btile',\n                        swizzle=XorSwizzle(atom.k))",
             "hint='btile')", 1)),
    ]),

    # The shards of the batch-constant operands: held where the loads read
    # them, copied whole by the whole block ahead of a barrier, as many as
    # the budget admits -- least cover first -- and that budget one that
    # keeps the blocks an SM holds.
    'shards': ('tests/pir/test_shard_loads.py', [
        ('a scalar load held',
         sub(SHARDS, "    if 'x' not in leaves:\n        return None\n", '', 1)),
        ('an operand the kernel writes held',
         sub(SHARDS, '        if any(accesses_conflict(w, a) for a in stmt.accesses for w in writes):\n',
             '        if False:\n', 1)),
        ('a load over a loop\'s trips taking the lane blocks with it',
         sub(SHARDS, 'by_buffer.setdefault((load.buffer.id, load.trips), [])',
             'by_buffer.setdefault((load.buffer.id, False), [])', 1)),
        ('a load in the second arm of a branch read by the first arm\'s lanes',
         sub(SHARDS, '            conditions.append((p.cond, in_first_arm(p, inner)))\n',
             '            conditions.append((p.cond, True))\n', 1)),
        ('a load moved by the shard\'s start the wrong way',
         sub(SHARDS, 'base - shard.lo, scratch)', 'shard.lo - base, scratch)', 1)),
        ('a wide load counted as one element',
         sub(SHARDS, "    width = getattr(stmt.target[0].type, 'length', None) or 1\n",
             '    width = 1\n', 1)),
        ('the distance between runs left out of a copy',
         sub(SHARDS, "b.op('mul', INDEX, k, step - copy.count)", "b.op('mul', INDEX, k, step)", 1)),
        ('a copy larger than the block taken in one pass',
         sub(SHARDS, '    if units <= block:\n', '    if True:\n', 1)),
        ('the copy not ordered ahead of the reads',
         sub(SHARDS, '    if copied:\n        b.barrier(Participants.BLOCK)\n', '', 1)),
        ('a shard held past the budget',
         sub(SHARDS, '        if used + need > free:\n            continue\n', '', 1)),
        ('the longest cover first',
         sub(SHARDS, 'key=lambda s: (s.cover, s.position)', 'key=lambda s: (-s.cover, s.position)', 1)),
        ('a shard off the alignment its operand gives it',
         sub(SHARDS, '            end += (shard.lo - end) % align\n', '', 1)),
        ('the copy stepping by the block the body was first built for',
         sub(GEN, '                or section.shards) else None,', '                or False) else None,', 1)),
        ('the budget taking blocks off the SM',
         sub(GEN, '      allowed = (min(cap, hw.local_mem_size_per_sm // max(1, min(limits)))\n                 - taken)\n',
             '      allowed = cap - taken\n', 1)),
    ]),

    # The room (`shards._rest`): one set of cells for the copies of all
    # operands, each over the one before, whichever operand that was for; and
    # a copy only where something has gone over the last or may have.
    'room': (
        'tests/pir/test_shard_loads.py::test_a_load_reads_what_the_last_copy_ahead_of_it_left '
        'tests/pir/test_shard_loads.py::test_a_merged_run_finds_every_operator_it_reads_in_the_room '
        'tests/pir/test_shard_loads.py::test_two_merged_runs_in_a_row_read_one_copy', [
        ('a use going on where another operand is copied in',
         sub(SHARDS, '    for mine in loads.values():\n'
                     '        for load in mine:\n'
                     '            n = order[bisect.bisect_right(order, where[id(load.stmt)]) - 1]\n',
             '    for key, mine in loads.items():\n'
             '        cut = {p for k, ps in reads.items() if k != key for p in ps}\n'
             '        n = last = where[id(mine[0].stmt)]\n'
             '        for load in mine:\n'
             '            at = where[id(load.stmt)]\n'
             '            n = at if any(last < p < at for p in cut) else n\n'
             '            last = at\n', 1)),
        ('a use ended by a load beside its own next one',
         sub(SHARDS, '            if k < len(cut) and cut[k] < b:\n',
             '            if k < len(cut) and cut[k] <= b:\n', 1)),
        ('a use going on past the load of another operand',
         sub(SHARDS, '            if k < len(cut) and cut[k] < b:\n',
             '            if False:\n', 1)),
    ]),

    # A lane-varying value claims no layout it does not have: an untracked
    # operand the lanes differ in leaves the join untracked, and so does a
    # loop the lanes count from starts of their own.
    'layoutjoin': ('tests/pir/test_layout.py', [
        ('an untracked lane-varying operand passed over in the join',
         sub(CORE, '    if any(x.layout is None and x.uniformity <= '
             'Uniformity.LANE\n           for x in values):\n'
             '        return None\n', '', 1)),
        ('a lane-varying loop counting as a replicated index',
         sub(BUILD, '        if _as_uniformity(uniform) <= Uniformity.LANE:\n',
             '        if False:\n', 1)),
    ]),

    'bitlayout': ('tests/pir/test_bitlayout.py tests/amd/test_amd_reorder.py', [
        ('a packed element read as a register of its own',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '            out.append(Bit(Place.VECTOR, 1 << position))',
             '            out.append(Bit(Place.SLOT, 1 << position))')),
        ('a width that is not a power of two taken as unpacked',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    if low is None or base is None or packed is None:',
             '    packed = packed or 0\n'
             '    if low is None or base is None:')),
        ("the value's type read for everything but its length",
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    width = 1 if length is None else length',
             '    width = 1')),
        ('a replicated fragment planned from its lowest lane',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             "    if fragment is None or op.replication(which.lower()) != 1:",
             "    if fragment is None:")),
        ('the plan kept for every slot, not the one asked for',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             '                 for move in found if move.target == slot)',
             '                 for move in found)')),
        ('an unpaired bit move accepted as an exchange',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    if set(forward) != set(backward):\n        return None',
             '    if False:\n        return None')),
        ('a bit staying on its own side counted as moving',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        if source.place is target.place:\n            return None',
             '        if False:\n            return None')),
        ('the transpose narrowed by one bit',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/relayout.py'),
             "    return tuple((1 << bit, 1 << bit) for bit in range((ext - 1).bit_length()))",
             "    return tuple((1 << bit, 1 << bit) for bit in range((ext - 1).bit_length() - 1))")),
        ('a region with two toggles accepted as one',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        if len(toggles) != 1:\n            return None',
             '        if False:\n            return None')),
        ('the regions keyed by the target slot alone',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        regions.setdefault((here.slot, there.slot), []).append(',
             '        regions.setdefault((0, there.slot), []).append(')),
        ('the group offset dropped from the destination',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        there = base_want + want.locate(*index)',
             '        there = want.locate(*index)')),
        ('the destination lanes reported as the source lanes',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             'tuple(sorted({there for _, there in pairs}))',
             'tuple(sorted({here for here, _ in pairs}))')),
        ('a slot weight read as a lane weight',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             'Bit(Place.LANE if weight > 0 else Place.SLOT, abs(weight))',
             'Bit(Place.LANE, abs(weight))')),
        ('the cut point put on the wrong side of the axis',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        elif position < packed + low:',
             '        elif position >= packed + low:')),
        ('a stride that is not a power of two admitted anyway',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    if low is None or base is None or packed is None:\n'
             '        return None',
             '    if low is None or packed is None:\n        return None\n'
             '    base = 0 if base is None else base')),
    ]),

    'layout': ('tests/pir/test_layout.py', [
        ('the lane map as first documented',
         sub(CORE,
             '        want = element % self.block\n        return tuple(t for t in range(threads)\n                     if (t // self.stride) % self.block == want)',
             '        want = (element // self.stride) % self.block\n        return tuple(t for t in range(threads)\n                     if t % self.block == want)')),
        ('stride read as packing',
         sub(CORE, '        want = element % self.block',
             '        want = (element // self.stride) % self.block')),
        ('slot formula wrong',
         sub(CORE, '        return element // self.block',
             '        return element // (self.block * self.stride)')),
        ('LeadIndex.layout drops the stride',
         sub(SYM, 'return _one_axis(self._block, self._stride)',
             'return _one_axis(self._block, 1)')),
        ('holders unions instead of intersecting',
         sub(CORE, '            out &= set(axis.holders(i, threads))',
             '            out |= set(axis.holders(i, threads))')),
        ('replication ignores the stride',
         sub(CORE,
             '        key = tuple((t // a.stride) % a.block for a in axes)',
             '        key = tuple(t % a.block for a in axes)')),
        ('tiles reintroduced as a second rule',
         sub(CORE, '        return self.replication(threads) == 1',
             '        return all(a.stride == 1 for a in self.axes)')),
        ('extract drops the layout',
         sub(BUILD,
             '        v = self.value(type_, hint=hint, uniform=_join((vec,)),\n                       layout=vec.layout)',
             '        v = self.value(type_, hint=hint, uniform=_join((vec,)))')),
    ]),

    # Where each shared buffer goes, from the lifetimes in the final body.
    'allocate': ('tests/pir/test_pir_allocate.py tests/pir/test_shared_clobber.py', [
        ('a shared alloc declares its own array again',
         sub(EMIT,
             "                w(f'{self.ctype(t, v)} {self.name(v)} = {window};')",
             "                w(f'__shared__ {t.elem.ctype()} {self.name(v)}[{t.volume}];')")),
        ('a window nobody placed emitted at offset zero',
         sub(EMIT, "                if off is None:\n                    raise IRError(",
             "                if off is None and False:\n                    raise IRError(", 1)),
        ('every buffer on the same bytes: occupancy ignored',
         sub(ALLOC, '        taken = sorted((placed[n], placed[n] + by_bit[n].size)',
             '        taken = sorted((placed[n], placed[n]) ', 1)),
        ('a mark no longer ends a value',
         sub(ALLOC, "            if s.attr('mark') == 'defines':",
             "            if False:", 1)),
        ('every write ends a value, the slices of one buffer included',
         sub(ALLOC, '        return uses, defs, 0\n',
             '        return uses, defs, defs & ~uses\n', 1)),
        ('a copy lands where it was issued',
         sub(ALLOC, '        if retires(s):\n', '        if False:\n', 1)),
        ('a back edge not followed',
         sub(ALLOC, '            if entry == head:\n                break',
             '            if True:\n                break', 1)),
        ('a value begins at its mark, not at its first write behind it',
         sub(ALLOC, '                    self.begins[id(s)] = hit',
             '                    pass', 1)),
        ('a value begins at a write that reads it',
         sub(ALLOC, '                hit = pending & defs & ~uses',
             '                hit = pending & defs', 1)),
        ('a statement that says nothing read as touching nothing',
         sub(ALLOC, '                uses |= self.everything\n',
             '                pass\n', 1)),
        ('the stages of a rotating buffer not reserved',
         sub(ALLOC, '        b.size = max(b.size, _units(v.type, unit) * stages)',
             '        b.size = max(b.size, _units(v.type, unit))', 1)),
        ('alignment ignored',
         sub(ALLOC, '            at = max(at, _aligned(hi, b.align))',
             '            at = max(at, hi)', 1)),
        ('the block\'s buffers laid over each other',
         sub(ALLOC, '        end_block = at + b.size', '        end_block = at', 1)),
        ('the block\'s buffers share bytes without being asked',
         sub(ALLOC, '    tracked = (MULT, BLOCK) if share_block else (MULT,)\n',
             '    share_block = True\n    tracked = (MULT, BLOCK)\n', 1)),
        ('the block\'s buffers shared with no occupancy of their own',
         sub(ALLOC, '    live = _Liveness(buffers, value_key, single, tracked)',
             '    live = _Liveness(buffers, value_key, single)', 1)),
        ('a block buffer held for the body shares bytes',
         sub(ALLOC, "        if b.arena in tracked and any(w.attr('lifetime') == 'body'",
             "        if b.arena == MULT and any(w.attr('lifetime') == 'body'", 1)),
        ('the block\'s arena ends where nothing shared it',
         sub(ALLOC, '        end_block = _by_occupancy(',
             '        _by_occupancy(', 1)),
    ]),

    # The block's buffers sharing bytes by occupancy (`share_block_buffers`):
    # asked for, only with the barrier placement behind the allocator, which
    # fences a write over the bytes a dead buffer was read from.
    'blockshare': ('tests/pir/test_block_buffer_sharing.py tests/pir/test_pir_allocate.py', [
        ('the option never reaches the allocator',
         sub(GEN, '        share_block=self._share_block_buffers(), ',
             '        share_block=False, ', 1)),
        ('the pass drops what it was asked',
         sub(PIPE, '                                        share_block=self._share_block,',
             '                                        share_block=False,', 1)),
        ('shared without the barrier placement that fences the bytes',
         sub(GEN, '    return bool(options.share_block_buffers\n                and options.enable_sync_block_opt)',
             '    return bool(options.share_block_buffers)', 1)),
        ('a write over bytes another buffer was read from left unfenced',
         sub(BARRIERS, '                if _overlap(ext, rext):',
             '                if ext == rext:', 1)),
    ]),

    # A window copied by the tensor memory accelerator: only where the target
    # has one and the operand proves the alignment; the cursor armed ahead of
    # everything behind a barrier, its barrier kept apart; no group, no
    # barrier behind its wait; one stage; and every wait -- the drains and
    # the one behind the loop included -- a wait on the cursor.
    # Windows and runs as block reads (`pir.block_reads`), and runs under SPMD.
    'blockreads': ('tests/pir/test_block_reads.py tests/intel/test_esimd_emitter.py', [
        ('the read of a window behind its first element',
         sub(BLOCKS, '            if head is not None:\n'
                     '                out.append(head)\n'
                     '            part = members.get(id(s))\n'
                     '            if part is not None:\n'
                     '                out.append(part)\n',
             '            part = members.get(id(s))\n'
             '            if part is not None:\n'
             '                out.append(part)\n'
             '            if head is not None:\n'
             '                out.append(head)\n', 1)),
        ('a window\'s elements counted from zero',
         sub(BLOCKS, '                          tuple((x, f - lo) for x, f in st[\'loads\'])))',
             '                          tuple((x, f) for x, f in st[\'loads\'])))', 1)),
        ('a run sliced a lane apart',
         sub(BLOCKS, "                       tuple((x, k * w) for k, x in enumerate(ch['loads']))))",
             "                       tuple((x, k) for k, x in enumerate(ch['loads']))))", 1)),
        ('an SPMD run of three reads',
         sub(BLOCKS, '            size = 1\n'
                     '            while size * 2 <= count:\n'
                     '                size *= 2\n',
             '            size = count\n', 1)),
        ('a predicated read in an SPMD run',
         sub(BLOCKS, '        if not _single_read(x) or len(x.args) != 2:\n',
             '        if x.op != Op.LOAD or len(x.args) != 2:\n', 1)),
        ('a store to its buffer not parting an SPMD run',
         sub(BLOCKS, '        if x.op == Op.STORE and x.args and is_buffer(x.args[0]):\n'
                     '            close(buffer_name(x.args[0], names))\n'
                     '            continue\n'
                     '        if _run_ends(x, MemSpace.GLOBAL) or x.regions:',
             '        if x.op == Op.STORE and x.args and is_buffer(x.args[0]):\n'
             '            continue\n'
             '        if _run_ends(x, MemSpace.GLOBAL) or x.regions:', 1)),
        ('the SPMD run read at a lane\'s own address',
         sub(BLOCKS, '    head = replace(first, target=(vec,), args=(first.args[0], start),',
             '    head = replace(first, target=(vec,),', 1)),
        ('an SPMD run where the sub-group is not the multiplication',
         sub(BLOCKS, '            or target.sub_group_width(lanes) != lanes):\n',
             '            ):\n', 1, within='spmd_run_lanes')),
    ]),

    # What a trip of a counted loop reads in place, read into registers a
    # trip ahead.
    'trips': ('tests/pir/test_trip_reads.py', [
        ('a loop unrolled whole gathered',
         sub(TRIPS, "        if counted(s) and s.attr('unroll') is not True:",
             '        if counted(s):', 1)),
        ('a load all lanes read alike taken into a register array',
         sub(TRIPS, '        if value.uniformity is not Uniformity.LANE:',
             '        if False:', 1)),
        ('a load from a buffer the loop writes taken',
         sub(TRIPS, '        if unknown or any(_key(a.base) in written for a in x.accesses):',
             '        if False:', 1)),
        ('an index the loop loads computed again for the next trip',
         sub(TRIPS, '        if d is None or not glue(d):\n            return None',
             '        if d is None:\n            return None', 1)),
        ('the slots read where the loads stood',
         subs(TRIPS,
              ('    declare: List[Stmt] = []\n'
               '    moved = {id(d) for _, deps in found for d in deps}\n',
               '    declare: List[Stmt] = []\n    placed = {}\n'
               '    moved = {id(d) for _, deps in found for d in deps}\n'),
              ('            head.extend(built[:-1])\n'
               '            head.append(replace(built[-1], target=(x.target[0],)))\n',
               '            placed[id(x)] = tuple(built[:-1]) + (\n'
               '                replace(built[-1], target=(x.target[0],)),)\n'),
              ('    rest = [x for x in stmts if id(x) not in moved]\n',
               '    rest = [y for x in stmts for y in placed.get(id(x), ())\n'
               '            or ((x,) if id(x) not in moved else ())]\n'))),
        ('the reads gathered without the wrap that fills them',
         sub(PIPE, '        if self._trip_reads and not pc.explicit_simd:',
             '        if False:', 1)),
        ('a trip gathered however many loads it reads',
         sub(TRIPS, '    if len(found) > TRIP_SLOTS:', '    if False:', 1)),
    ]),

    # What a trip of a counted loop reads in place, copied into the
    # multiplication's shared memory a shard a trip.
    'tripshards': ('tests/pir/test_trip_shards.py', [
        # Not the target's gate in `Generator._trip_spec` (asynchronous
        # staging and a copy path): where it says no, a later check does as
        # well -- sm_70 has no copy size, and gfx942 builds no shard with the
        # gate or without, at 32 and 64 lanes and with the operators read in
        # place -- so taking it out changes no build there is to test.
        ('a predicate the lanes decide left out of the span',
         sub(TRIPS, "            if reach <= {'x', counter.id}:",
             '            if False:', 1)),
        ('a run that does not move by a step taken',
         sub(TRIPS, '        if lo != first + k * step or hi - lo + 1 != count:',
             '        if False:', 1)),
        ('the lanes past the run copying past it',
         sub(TRIPS, "            within = (copy.op('min', INDEX, at, count - 1, hint='hop')\n"
                    "                      if (hop + 1) * threads > count else at)",
             '            within = at', 1)),
        ('the shards taken behind the register array',
         subs(PIPE,
              ('        if self._trip_shards is not None and not pc.explicit_simd:\n'
               '            pc.body = trip_shards(pc.body, self._scratch, report=self._report,\n'
               '                                  **self._trip_shards)\n', ''),
              ('            pc.body = trip_reads(pc.body, self._scratch, report=self._report)\n',
               '            pc.body = trip_reads(pc.body, self._scratch, report=self._report)\n'
               '        if self._trip_shards is not None and not pc.explicit_simd:\n'
               '            pc.body = trip_shards(pc.body, self._scratch, report=self._report,\n'
               '                                  **self._trip_shards)\n'))),
    ]),

    # `verify` bounds an access by the array it reaches, and a name only by
    # the largest array of it.
    'bounds': ('tests/pir/test_pir_bounds.py', [
        ('an array bounded by the largest array of its name',
         sub(PASSES, '            name, size = str(base), sizes.get(base.id)\n',
             '            name, size = str(base), named.get(base.hint)\n', 1)),
        ('a name bounded by the last array of it',
         sub(PASSES, '                named[array.hint] = max(named.get(array.hint, 0), count)\n',
             '                named[array.hint] = count\n', 1)),
        ('an access through a symbol left unbounded',
         sub(PASSES, '            size = named.get(name)\n',
             '            size = None\n', 1)),
        ('a store bounded by its value rather than its index',
         sub(PASSES, '            base, index = (s.args + (None,) * 3)[0], (s.args + (None,) * 3)[2]\n',
             '            base, index = (s.args + (None,) * 3)[0], (s.args + (None,) * 3)[1]\n', 1)),
    ]),

    'access': ('tests/pir/test_pir_access.py', [
        ('the structured store falls back to text',
         sub(SYM, '    structured = (isinstance(variable, _Value)',
             '    structured = (False and isinstance(variable, _Value)')),
        ('the address pinned again, so nothing folds or shares',
         sub(SYM, '    return self.build_address(writer, context, index, shift=shift)\n\n'
                  '  def access_address',
             '    return writer.pin(self.build_address(writer, context, index, shift=shift))\n\n'
             '  def access_address')),
        ('the innermost loop body wrapped in a scope again',
         sub(SYM, '    if len(loops) == 0:\n      inner(varlist)',
             '    if len(loops) == 0:\n      with writer.Scope():\n        inner(varlist)')),
        ('a scalar routed through Op.LOAD, inventing a subscript',
         sub(SYM, '''      if (bc_lane is None and self.stype in (
              SymbolType.Register, SymbolType.Scratch, SymbolType.SharedMem,
              SymbolType.Batch, SymbolType.Global)):''',
             '      if bc_lane is None:')),
        ('a value without axes written to shared memory as text',
         sub(SYM, '    axisless = (not structured and not named',
             '    axisless = (False and not structured and not named', 1)),
    ]),

    # A raw statement may narrow what it touches, and must then be complete
    # about what it uses.  Both halves, plus the arena a shared buffer needs.
    'rawaccess': ('tests/pir/test_pir_raw_accesses.py', [
        ('a body with no arena allocates shared memory anyway',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "            if arena is None:\n                raise GenerationError(",
             "            if False:\n                raise GenerationError(", 1)),
        ('a narrowed access set not checked at all',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            self._check_declared_accesses(code, accesses, args, defines)',
             '            pass', 1)),
        ('the operand requirement dropped',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            if id(v) not in named:',
             '            if False:', 1)),
        ('the declared-access requirement dropped',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            if id(v) in shared and not conservative and v not in covered:',
             '            if False:', 1)),
        ('operands accepted but not recorded, so no use edge',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             'return self._emit_op(Op.RAWSTMT, tuple(defines), tuple(args),\n'
             '                             pure=False, movable=False,',
             'return self._emit_op(Op.RAWSTMT, tuple(defines), (),\n'
             '                             pure=False, movable=False,', 1)),
        ('a raw statement made movable by declaring no accesses',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '                             pure=False, movable=False,',
             '                             pure=False, movable=(accesses == ()),', 1,
             within='IRBuilder.__call__')),
        ('a varalloc name asked to claim a use it cannot have',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        self._by_name.pop(str(v), None)\n', '', 1)),
        ('defines accepted but discarded',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             'return self._emit_op(Op.RAWSTMT, tuple(defines), tuple(args),',
             'return self._emit_op(Op.RAWSTMT, (), tuple(args),', 1)),
    ]),

    # Which lane is at which cell of a tensor in global memory, and the
    # barrier between two accesses that do not agree on it.
    'celllanes': ('tests/pir/test_pir_barriers.py tests/pir/test_cell_lanes.py '
                  'tests/pir/test_memory_ordering.py::'
                  'test_rows_another_lane_stored_are_read_behind_a_barrier '
                  'tests/plan/test_rolling.py::test_a_member_read_behind_the_run_'
                  'meets_the_runs_writes_of_it '
                  'tests/plan/test_rolling.py::test_the_first_trips_fetch_waits_for_'
                  'the_level_stored_ahead_of_the_run '
                  'tests/plan/test_rolling.py::test_what_a_run_stored_is_waited_for_'
                  'where_another_lane_reads_it '
                  'tests/frontend/test_ternary.py::test_the_guard_waits_for_the_owner_'
                  'lane_to_store_its_condition', [
        ('two spreads taken for one',
         sub(CORE, '    if a is None or b is None or a != b:\n',
             '    if a is None or b is None:\n', 1)),
        ('a spread nobody stated taken for the lane\'s own',
         sub(CORE, '    if a is None or b is None or a != b:\n        return False\n',
             '    if a != b:\n        return False\n'
             '    if a is None:\n        return True\n', 1)),
        ('a spread that gives two lanes one cell taken to tell them apart',
         sub(CORE, '    return len(shares) == lanes\n', '    return True\n', 1)),
        ('an update taken for a write alone',
         sub(BARRIERS, '_M_READS = _M_READ | _M_ATOMIC\n',
             '_M_READS = _M_READ\n', 1)),
        ('two atomic updates made to wait for each other',
         sub(BARRIERS, '    if a[0] == b[0] == _M_ATOMIC:\n', '    if False:\n', 1)),
        ('a statement that says nothing taken to touch no tensor',
         sub(BARRIERS, '            out.append((_M_READ | _M_WRITE, _OPAQUE, None))\n',
             '            pass\n', 1)),
        ('what a merged run says twice taken for two accesses',
         sub(BARRIERS, '       and mine.run == other.run:\n        return False\n',
             '       and mine.run == other.run:\n        return True\n', 1)),
        ('a run that does not say whose the rows are its stores have',
         sub(BARRIERS, '        claim = claims[id(s)] = _Claim(run, *spread) if len(spread) == 1 \\\n',
             '        claim = claims[id(s)] = _Claim(run) if len(spread) == 1 \\\n', 1)),
        ('one of the accesses of a run taken to speak for all',
         sub(BARRIERS, '        claim = claims[id(s)] = _Claim(run, *spread) if len(spread) == 1 \\\n',
             '        claim = claims[id(s)] = _Claim(run, sorted(spread, key=str)[0]) if spread \\\n', 1)),
        ('what a merged run reaches settled by a barrier inside of it',
         sub(BARRIERS, '            ends.append(end.touching(self.claimed(s)))\n',
             '            ends.append(end)\n', 1)),
        ('a transfer peeled out of a merged run meeting nothing',
         sub(BARRIERS, '        if at is not None:\n            reach.setdefault(at, set()).update(\n',
             '        if False:\n            reach.setdefault(at, set()).update(\n', 1)),
        ('a table that does not say what its pointer goes by',
         sub(PTR, '      writer.touches(touched, through=self.base)\n',
             '      writer.touches(touched)\n', 1)),
        ('a tensor a merged run only reads taken for one it writes',
         sub(BARRIERS, '            out.extend((kind & does, tensor, said)\n'
                       '                       for does, tensor, said in runs.reach.get(buffer, ())\n'
                       '                       if kind & does)\n',
             '            out.extend((kind, tensor, said)\n'
             '                       for does, tensor, said in runs.reach.get(buffer, ()))\n', 1)),
        ('the members of an array claimed nowhere in the loop',
         sub(PTR, '          if table.loop_invariant():\n            table.claim(writer)\n',
             '          if False:\n            table.claim(writer)\n', 1)),
        ('an array said to be read where it is built',
         sub(PTR, '           if ahead else accesses)\n',
             '           if False else accesses)\n', 1)),
        ('the rows of the next element waited for',
         sub(BARRIERS, '                left = end.without(self.rebound(s))\n',
             '                left = end\n', 1)),
        ('any loop taken for one over the elements',
         sub(BARRIERS, '        if not (named or any(v.type == SIZE for v in r.args)):\n',
             '        if False:\n', 1)),
        ('a pointer bound to one element on every trip taken for the next one\'s',
         sub(BARRIERS, '            if not (named or any(isinstance(v, Value) and v.id in moving\n',
             '            if not (True or any(isinstance(v, Value) and v.id in moving\n', 1)),
        ('the rows a slice begins with left out',
         sub(SYM, '                             int(moved - lower) % (li._block * li.width)))\n',
             '                             int(-lower) % (li._block * li.width)))\n', 1)),
        ('the first row a box holds left out',
         sub(SYM, '                             int(moved - lower) % (li._block * li.width)))\n',
             '                             int(moved) % (li._block * li.width)))\n', 1)),
        ('a lane\'s pair of rows taken for one',
         sub(SYM, '        axes.append(CellAxis(dim, int(step), li._block, li._stride, li.width,\n',
             '        axes.append(CellAxis(dim, int(step), li._block, li._stride, 1,\n', 1)),
        ('an address handed over read as a lead index',
         sub(SYM, '      li, moved = lead\n      if li._vaddr is not None:\n        return None\n',
             '      li, moved = lead\n', 1)),
        ('the store of a register image not saying whose its rows are',
         sub(SYM, '                     cells=self.cell_lanes(index),\n', '', 1)),
        ('the pieces of a split store not saying whose they are',
         sub(BUILD, '                                       nontemporal=nontemporal, shift=shift,\n'
                    '                                       cells=cells)\n',
             '                                       nontemporal=nontemporal, shift=shift)\n', 1)),
        ('the threads of an element taken for one',
         sub(Path('src/tensorforge/generators/generator.py'),
             '                             lanes=1 if alone else self._num_threads,\n',
             '                             lanes=1,\n', 1)),
        ('a thread that holds all lanes taken for one of them',
         sub(Path('src/tensorforge/generators/generator.py'),
             '                             lanes=1 if alone else self._num_threads,\n',
             '                             lanes=self._num_threads,\n', 1)),
    ]),

    # The allocator derives a layout; this is the check that it holds.
    'layoutcheck': ('tests/pir/test_layout_check.py', [
        ('a read across another buffer\'s write no longer reported',
         sub(LAYOUT, '                if t.reads and last_write[other] is not None:',
             '                if False:', 1)),
        ('a rewrite between the clobber and the read not noticed',
         sub(LAYOUT, '                    if mine is None or mine < last_write[other]:',
             '                    if True:', 1)),
        ('windows compared without checking that they overlap',
         sub(LAYOUT, '            if not win[a].overlaps(win[b]):\n                continue',
             '            if False:\n                continue', 1)),
        ('an undeclared statement passed over in silence',
         sub(LAYOUT, '                opaque.append(here)', '                pass', 1)),
        ('a mark counted as a rewrite',
         sub(LAYOUT, '        if stmt.op in (Op.ALLOC, Op.MARK):\n            continue\n        for a in stmt.accesses:',
             '        if stmt.op == Op.ALLOC:\n            continue\n        for a in stmt.accesses:', 1)),
        ('two windows of one buffer taken for two buffers',
         sub(LAYOUT, "    return ('o', id(identity)) if identity is not None \\\n        else ('v', stmt.target[0].id)",
             "    return ('v', stmt.target[0].id)", 1)),
    ]),

    # An accumulation added atomically where nothing reads the sum, and the
    # per-lane account of which store every load reads that it asks.
    'atomics': ('tests/pir/test_accumulate_atomically.py tests/pir/test_flow.py '
                'tests/plan/test_rolling.py::test_an_atomic_destination_starts_from_zeros '
                'tests/plan/test_rolling.py::test_an_atomic_accumulator_is_summed_in_registers_and_added_once', [
        ('a read of what the store wrote ignored',
         sub(ATOMICS, '        if m & c.mask and reader not in heads:', '        if False:', 1)),
        ('a register on the chain read elsewhere taken for a link',
         sub(ATOMICS, '            if m & l.mask and reader != l.load:', '            if False:', 1)),
        ('a write between the load and the store ignored',
         sub(ATOMICS, '            if r is None or before.get((lane, cell)) != (r.writer, True):',
             '            if r is None:', 1)),
        ('another element taken for the one the load read',
         sub(ATOMICS, '        if loaded.get(lane) != stored.get(lane):', '        if False:', 1)),
        ('lanes the load leaves to an else-value added onto',
         sub(ATOMICS, '    if c.mask & ~bias.mask:\n', '    if False:\n', 1)),
        ('a store where its load did not run',
         sub(ATOMICS, '    if not bias.conds <= store.conds:', '    if False:', 1)),
        ('a statement on a chain changed for some of its runs',
         sub(ATOMICS, '            if set(flow.by_stmt.get(stmt, ())) - seen:', '            if False:', 1)),
        ('a type the target cannot add made atomic',
         sub(ATOMICS, '        for s in stores if not supported(s.args[1])}\n',
             '        for s in stores if False}\n', 1)),
        ('the image carried over a loop left with its bias',
         sub(ATOMICS, '                self.zeroed.add(id(bias))\n', '', 1)),
        ('a guard spelled in text dropped from what a statement stands under',
         sub(FLOW, '        inner = conds if s.text in self.masks \\\n'
                   '            else conds | {(s.text, True)}\n',
             '        inner = conds\n', 1)),
        ('a loop that runs again read as running once',
         sub(FLOW, '        self._wrap(s, first)\n', '', 1)),
        ('a write under a guard taken for one that replaces what was there',
         sub(FLOW, '                    (piece.writer, piece.conds <= conds, piece.bits)\n',
             '                    (piece.writer, True, piece.bits)\n', 1)),
        ('a write of a register under a guard taken for one that replaces what was there',
         sub(FLOW, '            if layer.conds <= conds:\n'
                   '                before.append((hit & ~doubted, cell, layer.writer,\n',
             '            if True:\n'
             '                before.append((hit & ~doubted, cell, layer.writer,\n', 1)),
        ('what text reads not taken as read',
         sub(FLOW, '                            for layer in table.get(where, ()):\n'
                   '                                self.readers[layer.writer].append(\n'
                   '                                    (n, self.full))\n'
                   '                                self.escaped.add(layer.writer)\n',
             '                            for layer in table.get(where, ()):\n'
                   '                                pass\n', 1)),
        ('a binding a loop computes taken for one buffer every trip',
         sub(FLOW, '                self._inductions(d) if d is not None else ())\n',
             '                ())\n', 1)),
        ('a buffer defined anew taken for what it held',
         sub(FLOW, "        if s.op == Op.MARK and s.attr('mark') == 'defines':",
             '        if False:', 1)),
        ('an element mask taken for a guard of unknown value',
         sub(ATOMICS, '    flow = Flow(body, threads, arena, masks=True)',
             '    flow = Flow(body, threads, arena)', 1)),
        ('a body past the budget asked all the same',
         sub(FLOW, '        if self._budget < 0:\n', '        if False:\n', 1)),
        ('a store the flow cannot place taken for one it can',
         sub(ATOMICS, '    if id(s) in flow.opaque:\n', '    if False:\n', 1)),
        ('the loads of memory not taken ahead of the atomics',
         sub(PIPE, '    if early_forward is not None:\n', '    if False:\n', 1)),
    ]),

    # Results handed between the operations of a list through memory: each
    # stored behind the operation that computes it, the cover counted behind
    # the forward that takes the round trips back, and the bias loaded
    # behind the product.
    'memsem': ('tests/pir/test_memory_semantics.py tests/pir/test_memory_ordering.py '
               'tests/lowering/test_canonical_lanes.py::test_the_shape_computes_what_numpy_does', [
        ('a product\'s result stored nowhere',
         sub(MLB, '        self._instructions.append(store)\n', '', 1)),
        ('a product\'s temporary stored nowhere',
         sub(MLB, '\n      self._instructions.append(self._store_whole(dest_symbol))\n',
             '\n      pass\n', 1)),
        ('a pointwise result stored nowhere',
         sub(OPB, '        self._home_store = lambda: StoreRegToShr(\n',
             '        lambda: StoreRegToShr(\n', 1,
             within='OperationBuilder.pointwise_dest')),
        ('a result laid over its own box',
         sub(MLB, '    view = dest_symbol.data_view\n    if view is None:\n',
             '    view = None\n    if view is None:\n', 1)),
        ('the cover counted ahead of the forward of memory',
         subs(PIPE, ("    pm.add(Rewrite('flatten', flatten_scopes, provides=('flat',)))\n",
                     "    pm.add(Rewrite('flatten', flatten_scopes, provides=('flat',)))\n"
                     "    if move is not None and move.cover > 0:\n"
                     "        pm.add(Rewrite('cap', move.cap, requires=('flat',),\n"
                     "                       preserves=('flat',)))\n"),
              ("    if move is not None and move.cover > 0:\n"
               "        pm.add(Rewrite('cap', move.cap, requires=('flat',),\n"
               "                       preserves=('flat',)))\n"
               "    if atomics is not None:\n",
               "    if atomics is not None:\n"))),
        ('the bias loaded ahead of the product',
         sub(MLB, "      if (any(isinstance(x, GlbToRegLoader) for x in staged)\n",
             "      if (False and any(isinstance(x, GlbToRegLoader) for x in staged)\n", 1)),
        ('the bias staged and never loaded',
         sub(MLB, "    self._instructions.extend(bias)\n"
                  "    self._bias_loads = []\n", "", 1)),
        ('no forward of memory ahead of the cover without atomics',
         sub(ABSTR, '      early = pir.Forward(builder.scratch, report=carries,\n'
                    '                          registers=False, fetches=True,\n'
                    '                          sub_group=sub_group, **carry)\n',
             '      early = pir.Forward(builder.scratch, report=carries,\n'
             '                          registers=False, fetches=True,\n'
             '                          sub_group=sub_group, **carry) if added else None\n', 1)),
        ('an accumulation says its destination holds nothing ahead of it',
         sub(GEN, '                  and id(sym) not in read\n', '', 1)),
    ]),

    # The rows a lane block holds of an operand whose numbers are looked up by
    # row, and the zero where none of them is stored.
    'leadrows': ('tests/pir/test_lead_rows.py -n 4', [
        ('a slice\'s rows taken for those of its slot',
         sub(SYM, '    first = int(self._nonlead) * wide + self._offset\n',
             '    first = int(self._nonlead) * wide\n', 1)),
        ('a block of two rows a lane taken for one of a row',
         sub(SYM, '    wide = self._block * self._width\n',
             '    wide = self._block\n', 1)),
        ('a slot computed ahead taken for slot zero',
         sub(SYM, '    if (self._vaddr is not None or self._value is not None\n'
                     '            or not isinstance(self._nonlead, (int, np.integer))):\n'
                     '      return None\n    wide',
             '    if not isinstance(self._nonlead, (int, np.integer)):\n'
             '      return None\n    wide', 1)),
        ('the runs of a view bounded by the tensor\'s rows',
         sub(SYM, '    bndS, bndE = lanes.start - offset, lanes.stop - offset\n',
             '    bndS, bndE = lanes.start, lanes.stop\n', 1)),
        ('the runs of a pattern found by the view\'s rows',
         sub(SYM, '          lower[leadidx], upper[leadidx] = rows.start, rows.stop\n',
             '          lower[leadidx], upper[leadidx] = 0, len(rows)\n', 1)),
        ('a run\'s first entry found by the view\'s row',
         sub(SYM, '      start = run.place - rngS * step\n',
             '      start = run.place - run.first * step\n', 1)),
        ('the pattern\'s other dimensions asked for the view\'s numbers',
         sub(SYM, '          runIdx[pos] = offset + i\n',
             '          runIdx[pos] = i\n', 1)),
        ('a dimension\'s index compared with the tensor\'s number',
         sub(SYM, "            cond = writer.op('eq', BOOL, idxvar, i, hint='cond')\n\n",
             "            cond = writer.op('eq', BOOL, idxvar, runIdx[pos], hint='cond')\n\n", 1)),
        ('the rows behind the data looked up as well',
         sub(SYM, '    return min(end, held[0] + lead.valid * lead.width)\n',
             '    return end\n', 1)),
        ('the lanes with data counted from the operand\'s first row',
         sub(SYM, '    return min(end, held[0] + lead.valid * lead.width)\n',
             '    return min(end, lead.valid * lead.width)\n', 1)),
        ('nothing stored handed to the image as no value',
         sub(LOAD, '        value = self._src.load_or_zero(\n'
                   '            writer, self._context,\n',
             '        value = self._src.load(\n'
             '            writer, self._context, None,\n', 1)),
        ('a store without a value let through',
         sub(BUILD, '        if value is None:\n'
                    '            # Taken for no operand',
             '        if False:\n'
             '            # Taken for no operand', 1)),
    ]),
}

GROUPS['olderdpcpp'] = (
    'tests/pir/test_block_reads.py -k an_older_release', [
    ('a run read with group_load whatever the release',
     sub(SPMD_H, '#if __LIBSYCL_MAJOR_VERSION >= 8\n', '#if 1\n', 1)),
    ('the release asked by the extension\'s macro',
     sub(SPMD_H, '#if __LIBSYCL_MAJOR_VERSION >= 8\n',
         '#ifdef SYCL_EXT_ONEAPI_GROUP_LOAD_STORE\n', 1)),
])

# The launch asks for what the lanes read past the block's last buffer
# (`pir.reach`), and the host oracle says of an access that is outside.
GROUPS['sharedreach'] = ('tests/pir/test_shared_reach.py -n 4', [
    ('the launch asks for the buffers alone',
     sub(GEN, 'min(buffers + section.overrun, limit)', 'buffers', 1)),
    ('the launch asks for more than a block can have',
     sub(GEN, 'max(buffers, min(buffers + section.overrun, limit))',
         'buffers + section.overrun', 1)),
    ('the shards take the room of what is read past the end',
     sub(GEN, 'per_mult * mults + self._overrun(body)) * size',
         'per_mult * mults) * size', 1)),
    ('a buffer of the block\'s last multiplication taken for one with '
     'another behind it',
     sub(REACH, "window.start + (threads['y'] - 1) * window.stride",
         'window.start', 1)),
    ('the first multiplication asked for the last',
     sub(REACH, "env.get('y', threads['y'] - 1)", "env.get('y', 0)", 1)),
    ('the lanes of an else arm taken for those of the other',
     sub(REACH, '(p.cond, not arm)', '(p.cond, True)', 1)),
    ('the condition of a load itself not asked',
     sub(REACH, '    if s.predicate is not None:\n'
         '        conditions.append((s.predicate, True))\n', '', 1)),
    ('a condition that cannot be read taken for one nobody meets',
     sub(REACH, '        except _NotStatic:\n            continue\n',
         '        except _NotStatic:\n            return None\n', 1)),
    ('the first stage of a ring asked for the last',
     sub(REACH, "int(base) + (s.attr('stages') - 1) * int(step)",
         'int(base)', 1)),
    ('the tables of the file not read',
     sub(REACH, 'return self._tables.get(named.group(1)) if named else None',
         'return None', 1)),
    ('every number of a table taken for one that is asked for',
     sub(REACH, '            ends = _ends(s, index, parents, indices, window, '
         'threads)\n',
         '            ends = ((0, window.start + between[1] * window.size)\n'
         '                    if between else _ends(\n'
         '                        s, index, parents, indices, window, '
         'threads))\n', 1)),
    ('the last trips of a loop left out',
     sub(REACH, '                                     max(trips[0], '
         'trips[-1]))\n',
         '                                     min(trips[0], trips[-1]))\n',
         1)),
    ('the elements of a wide load counted as one',
     sub(REACH, 'room = end * unit - width * window.size',
         'room = end * unit - window.size', 1)),
    ('a message of the explicit vector counted as one element',
     sub(REACH, '        if simd and _lanes(index) == 1:\n',
         '        if False:\n', 1)),
    ('the lanes counted that a message does not fill',
     sub(REACH, "lanes = s.attr('valid') or _lanes(s.target[0])",
         'lanes = _lanes(s.target[0])', 1)),
    ('the lanes of a spaced message taken for neighbors',
     sub(REACH, '(lanes - 1) * apart', '(lanes - 1) * width', 1)),
    ('the lanes counted that a gather does not fill',
     sub(REACH, "min(s.attr('valid') or threads['x'], threads['x'])",
         "threads['x']", 1)),
    ('a part of an element past the end dropped',
     sub(REACH, '-(-(farthest - room) // unit)',
         '(farthest - room) // unit', 1)),
    ('an element of another type taken for one of the kernel\'s',
     sub(REACH, 'elem.size(), value.hint or str(value))',
         'unit, value.hint or str(value))', 1)),
    ('the oracle silent about a read outside',
     sub(ORACLE, "            self._stray('reads', key[1])\n",
         '            pass\n', 1)),
    ('the oracle silent about a write outside',
     sub(ORACLE, "            self._stray('writes', key[1])\n",
         '            pass\n', 1)),
    ('the oracle silent about what is ahead of the start',
     sub(ORACLE, 'not 0 <= key[1] < self.end', 'not key[1] < self.end')),
    ('the first access of a statement kept in place of the farthest',
     sub(ORACLE, '        if found.beyond > known.beyond:\n',
         '        if False:\n', 1)),
    ('the end of a whole block taken for that of a part',
     sub(ORACLE, 'return int(m.group(1)) - (launched - mults) * min(windows)',
         'return int(m.group(1))', 1)),
    ('the windows of a SYCL kernel looked for in its own words',
     sub(Path('tests/harness/oracle.py'),
         'gen.get_launcher(), kernel, mults)',
         'gen.get_launcher(), gen.get_kernel(), mults)', 1)),
    ('a launch of more shared memory than a block has called right',
     sub(HOST_RUN, '(launch.shared_bytes, hw.', '(0, hw.', 1)),
    ('a launch of more threads than a block has called right',
     sub(HOST_RUN, '(launch.threads_per_block, hw.', '(0, hw.', 1)),
    ('what the device refuses of a launch kept to itself',
     sub(HOST_RUN, '        strays += refused(gen)\n', '', 1)),
    ('what the device refuses of a small list kept to itself',
     sub(Path('tests/small_lists.py'),
         '        strays += oracle.refused(generator)\n', '', 1)),
    ('a kernel that leaves its memory called right',
     sub(SUBJECT, 'self.tensors or self.races or self.strays)',
         'self.tensors or self.races)', 1)),
    ('a small list that leaves its memory called right',
     sub(Path('tests/small_lists.py'),
         "{'shared memory': [str(s) for s in strays]} if strays else {}",
         '{}', 1)),
    ('a case that leaves its memory passed',
     sub(Path('tests/harness/runner.py'), '    if strays:\n',
         '    if False:\n', 1)),
])

# The block has room ahead of its first buffer for what a lane's vector
# reads there (`pir.reach`, `pir.allocate`).
GROUPS['roomahead'] = (
    'tests/pir/test_shared_reach.py tests/pir/test_pir_allocate.py -k ahead -n 4', [
    ('no room ahead of the first buffer',
     sub(GEN, '      ahead = self._reach(body).ahead\n',
         '      ahead = 0\n', 1)),
    ('the shards placed without it',
     sub(GEN, '      ahead = self._reach(body).ahead\n',
         '      ahead = 0 if shards else self._reach(body).ahead\n', 1)),
    ('a read whose interval ends in the memory not asked where it starts',
     sub(REACH, '                window.first + (between[0] + skipped)'
         ' * window.size >= 0\n                and ', '                ', 1)),
    ('the last multiplication asked for the first',
     sub(REACH, "env.get('y', 0)", "env.get('y', threads['y'] - 1)", 1)),
    ('the last stage of a ring asked for the first',
     sub(REACH, '_Window((start + int(base)) * unit,',
         '_Window((start + int(offset)) * unit,', 1)),
    ('a part of an element ahead of the start dropped',
     sub(REACH, '-((nearest + skipped * window.size) // unit)',
         '-(nearest + skipped * window.size) // unit', 1)),
    ('the lanes a message leaves out taken for lanes that read',
     sub(REACH, "skipped = (s.attr('head') or 0) * apart", 'skipped = 0', 1)),
    ('the lanes a message leaves out next to each other where they are not',
     sub(REACH, "(s.attr('head') or 0) * apart", "(s.attr('head') or 0)", 1)),
    ('the lanes a gathering message leaves out taken for lanes that read',
     sub(REACH, "range(s.attr('head') or 0,", 'range(0,', 1)),
    ('what a message leaves out forgotten where the interval does not end it',
     sub(REACH, '(nearest + skipped * window.size)', 'nearest', 1)),
    ('the room not aligned where the block has no buffer',
     sub(ALLOC, '_aligned(front, max(1, block_align))', 'front', 1)),
    ('the room given to buffers back to back alone',
     sub(ALLOC, ' live, offsets,\n            end_block)',
         ' live, offsets)', 1)),
    ('a buffer on the end of the room and off its own alignment',
     sub(ALLOC, '        at = _aligned(front, b.align)\n',
         '        at = front\n', 1)),
])

# No lane reads global memory behind an operator (`pir.reach.stop_at_end`).
GROUPS['pastend'] = ('tests/pir/test_global_reach.py -n 4', [
    ('the lanes past the rows not stopped',
     sub(GEN, 'self._stopped_at_end(self._single_mult_barriers(body))',
         'self._single_mult_barriers(body)', 1)),
    ('the lanes stopped one number behind the last',
     sub(REACH, "at, end - 1, hint='a')", "at, end, hint='a')", 1)),
    ('the lanes stopped one number ahead of the last',
     sub(REACH, "at, end - 1, hint='a')", "at, end - 2, hint='a')", 1)),
    ('the lanes stopped that a condition holds to the rows',
     sub(REACH, '        if reached is None or reached[1] + width <= end:\n',
         '        if reached is None:\n', 1)),
    ('the numbers of a wide load behind its first not counted',
     sub(REACH, '        if reached is None or reached[1] + width <= end:\n',
         '        if reached is None or reached[1] < end:\n', 1)),
    ('the numbers of a wide load all read where its first is',
     sub(REACH, "b.op('add', INDEX, index, n, hint='a') if n else index",
         'index', 1)),
    ('the alignment of a wide load claimed for each of its numbers',
     sub(REACH, "for k, v in attrs if k != 'align')", 'for k, v in attrs)', 1)),
    ('the width of a wide load said of each of its numbers',
     sub(REACH, "(k, width_of(elem, base) if k == 'width' else v)", '(k, v)', 1)),
    ('a member of a run stopped where the longest ends',
     sub(REACH, 'end = (min(members) if members',
         'end = (max(members) if members', 1)),
])

#: That a value on a wave's lanes is computed once, and is the one those
#: lanes have.
GROUPS['lanesknown'] = ('tests/pir/test_pir_banks.py', [
    ('a value kept from other lanes',
     sub(BANKS, 'self._known.setdefault(lanes, {}),\n',
         'self._known.setdefault((), {}),\n', 1)),
    ('a value computed for every address that reads it',
     sub(BANKS, '        if found is not None and depth + found[1] <= '
                'self.DEEPEST:\n', '        if False:\n', 1)),
    ('an address read that is too deep but for what is known of it',
     sub(BANKS, '        if found is not None and depth + found[1] <= '
                'self.DEEPEST:\n', '        if found is not None:\n', 1)),
    ('how deep a value reaches told without its own operation',
     sub(BANKS, '        found = known[id(operand)] = (values, below + 1)\n',
         '        found = known[id(operand)] = (values, below)\n', 1)),
    ('the shallower of two operands taken for how deep they reach',
     sub(BANKS, '        return tuple(map(f, left, right)), max(below, other)\n',
         '        return tuple(map(f, left, right)), min(below, other)\n', 1)),
    ('an entry past the end of a table asked for',
     sub(BANKS, '                    if not 0 <= at < len(table):\n',
         '                    if at < 0:\n', 1)),
    ('nothing to be said of an address asked about on no lane',
     sub(BANKS, '        if not lanes:\n            return ()\n', '', 1)),
])

GROUPS['lanebases'] = ('tests/pir/test_lane_bases.py -n 4', [
    ('the lane left in every index',
     sub(ABSTR, '        body = pir.lane_bases(body, builder.scratch, '
                'takes, placed)\n',
         '        pir.lane_bases(body, builder.scratch, takes, placed)\n', 1)),
    ('AdaptiveCpp told as DPC++ is',
     sub(ABSTR, "    if (_intel_spmd(context)\n"
                "        and getattr(context.target, 'backend', '') == "
                "'oneapi'):\n"
                '      # Behind every pass that asks what the lane does',
         '    if _intel_spmd(context):\n'
         '      # Behind every pass that asks what the lane does', 1)),
    ('every kernel done, asked for or not',
     sub(ABSTR, "  if asked != 'auto':\n    return bool(asked)\n",
         "  if asked != 'auto':\n    return True\n", 1,
         within='_lane_bases_pay')),
    ('the option taken for auto',
     sub(ABSTR, "  if asked != 'auto':\n    return bool(asked)\n", '', 1,
         within='_lane_bases_pay')),
    ('the bounds of the Max GPU taken for every Intel one',
     sub(ABSTR, "  if context.no_lane_bases or "
                "context.target.hw.model != 'pvc':\n",
         '  if context.no_lane_bases:\n', 1)),
    ('auto by the addresses alone',
     sub(ABSTR, '    return held + addresses > LANE_BASES_FROM\n',
         '    return addresses > LANE_BASES_FROM\n', 1)),
    ('auto by what a thread holds beside them',
     sub(ABSTR, '    return held + addresses > LANE_BASES_FROM\n',
         '    return held > LANE_BASES_FROM\n', 1)),
    ('the later compiler told by the addresses alone',
     sub(ABSTR, '  if addresses > LANE_BASES_FROM and not later:\n',
         '  if addresses > LANE_BASES_FROM:\n', 1)),
    ('no end to it under the later compiler',
     sub(ABSTR, ' and (merged or held <= most)\n',
         '\n', 1)),
    ('addresses that do not fit taken for the rest',
     sub(ABSTR, ' and (merged or held <= most)\n',
         ' and (merged or both <= most)\n', 1)),
    ('as much room beside many addresses as beside few',
     sub(ABSTR, '  most = LANE_BASES_FIT if both <= LANE_BASES_MANY else '
                'LANE_BASES_FIT_MANY\n',
         '  most = LANE_BASES_FIT\n', 1)),
    ('no room beside many addresses',
     sub(ABSTR, 'LANE_BASES_FIT_MANY = 13 * 1024\n',
         'LANE_BASES_FIT_MANY = 0\n', 1)),
    ('some loops of a kernel with pointers and some without',
     sub(GEN, '    if lane_bases_in_part(self._context, ',
         '    if False and lane_bases_in_part(self._context, ', 1)),
    ('a loop that needs none taken for one without room',
     sub(ABSTR, 'body, pir.element_accesses(body, runs)) > '
                'LANE_BASES_LATER\n',
         'body, pir.element_accesses(body, runs)) > 0\n', 1)),
    ('an earlier compiler told of the loops too',
     sub(ABSTR, '  if not intel_spmd.has_later_igc():\n    return False\n',
         '', 1, within='lane_bases_in_part')),
    ('the next kernel built without pointers as well',
     sub(GEN, '        self._context.no_lane_bases = False\n',
         '        pass\n', 1)),
    ('built anew with what the first build made of the operands',
     sub(GEN, '      self._preload_globals = self._preload_wanted\n'
                   '      _store_as(stored)\n',
         '      self._preload_globals = self._preload_wanted\n', 1)),
    ('the later compiler taken for the others',
     sub(INTEL_SPMD, '    return major is not None and major >= GATE_REVISION\n',
         '    return major is not None and major > GATE_REVISION\n', 1)),
    ('any compiler that answers taken for the later one',
     sub(INTEL_SPMD, '    return major is not None and major >= GATE_REVISION\n',
         '    return major is not None\n', 1)),
    ('what a thread agrees on held by every lane of it',
     sub(ABSTR, '    return wave * own + shared\n',
         '    return wave * (own + shared)\n', 1)),
    ('two multiplications of a thread that agree on something',
     sub(ABSTR, '  if lanes >= wave and len(files) == 2:\n',
         '  if len(files) == 2:\n', 1)),
    ('an address counted for every access',
     sub(LANE_BASES, '                out[key] = max(times, out.get(key, 0))\n'
                     '            inside = loops\n',
         '                out[key] = times + out.get(key, 0)\n'
         '            inside = loops\n', 1)),
    ('the zero as alike as the number it is made of',
     sub(LANE_BASES, "text=f'({{0}} >> {SHIFT})',\n"
                     "                         attrs=(('alike', True),))\n",
         "text=f'({{0}} >> {SHIFT})')\n", 1)),
    ('the trips of a loop counted as one',
     sub(LANE_BASES, '                        times *= trips\n',
         '                        pass\n', 1)),
    ('an address counted for every trip that has no part in it',
     sub(LANE_BASES, '                    if not changing.isdisjoint('
                     'index.terms):\n',
         '                    if True:\n', 1)),
    ('the trips of a loop counted that the compiler keeps',
     sub(LANE_BASES, '            inside = loops\n'
                     '            if written_out(s):\n',
         '            inside = loops\n'
         '            if s.op == Op.FOR:\n', 1)),
    ('an address counted again for the lanes of a guard',
     sub(LANE_BASES, '                key = place._replace(guard=None, '
                     'away=0).key, index.key\n',
         '                key = place.key, index.key\n', 1)),
    ('the stores addressed as before',
     sub(LANE_BASES, '        at = {Op.LOAD: 1, Op.STORE: 2}.get(s.op)\n',
         '        at = {Op.LOAD: 1}.get(s.op)\n', 1)),
    ('the loads of a sub-group block read taken as well',
     sub(LANE_BASES, '    if run_lanes:\n', '    if False:\n', 1)),
    ('a lane\'s place taken for a buffer of its own',
     sub(BLOCKS, "        elif a.attr('lane_base'):\n",
         '        elif False:\n', 1)),
    ('shared memory addressed so as well',
     sub(LANE_BASES, '                or pointer.type.space not in '
                     '(MemSpace.GLOBAL,\n'
                     '                                              '
                     'MemSpace.CONSTANT)\n',
         '', 1)),
    ('the factor of a value of the lane lost',
     sub(LANE_BASES, '        parts: List[Any] = [v if n == 1 else\n',
         '        parts: List[Any] = [v if True else\n', 1)),
    ('two multiples of one value taken for the last',
     sub(LANE_BASES, '            times += terms.get(key, (value, 0))[1]\n',
         '', 1)),
    ('the number of an index lost',
     sub(LANE_BASES, '        if number or not parts:\n',
         '        if not parts:\n', 1)),
    ('the part the lanes agree on left out',
     sub(LANE_BASES, '        rest = _Sum({k: t for k, t in '
                     'index.terms.items() if k not in lane},\n'
                     '                    index.number)\n',
         '        rest = _Sum({}, index.number)\n', 1)),
    ('an operator read through one pointer for all elements',
     sub(LANE_BASES, '            times = turn + (place.pointer.id not in '
                     'self._changes(loop))\n',
         '            times = turn\n', 1)),
    ('every pointer taken for one of the batch',
     sub(LANE_BASES, '            times = turn + (place.pointer.id not in '
                     'self._changes(loop))\n',
         '            times = turn + 1\n', 1)),
    ('an address that comes again formed from the pointer it had',
     sub(LANE_BASES, '        return now - last <= FAR\n',
         '        return True\n', 1)),
    ('its second pointer the first one once more',
     sub(LANE_BASES, '        self._turns[place.key] = turn + 1\n',
         '        self._turns[place.key] = 1\n', 1)),
    ('the zero without the counter of the loop',
     sub(LANE_BASES, '                                 (loop.induction, '
                     'self._nothing))\n',
         '                                 (1, self._nothing))\n', 1)),
    ('the zero defined where no pointer has it',
     sub(LANE_BASES, '            if self._zeros:\n',
         '            if True:\n', 1)),
    ('a loop that is written out through a pointer an access',
     sub(LANE_BASES, '                    inside[place.key] = '
                     '_Base(value, fixed=True)\n',
         '                    inside.pop(place.key, None)\n', 1)),
    ('a merged run read through the pointers made ahead of it',
     sub(LANE_BASES, '            inside = {}\n', '            pass\n', 1)),
    ('the pointers of a merged run alike on every trip',
     sub(LANE_BASES, '            if s.op == Op.FOR:\n'
                     '                loop = s\n',
         '            if s.op == Op.FOR:\n'
         '                loop = s if s.induction.type == SIZE else loop\n',
         1)),
    ('a guard left in the index',
     sub(LANE_BASES, '            place = self._kept_in(place, s.predicate, '
                     'rest)\n',
         '            place = None\n', 1)),
    ('a guard taken for one that lets the first lane read',
     sub(LANE_BASES, '                and low.number < high.number\n', '', 1)),
    ('a guard asked for the first lane alone, whatever the trip',
     sub(LANE_BASES, '                and all(self._starts_at_zero(v) for v '
                     'in (\n'
                     '                    *(v for v, _ in '
                     'low.terms.values()), *lane)))\n',
         '                and all(self._starts_at_zero(v) for v in lane))\n',
         1)),
    ('a vector chosen against a plain zero',
     sub(LANE_BASES, '                    or s.target[0].type.is_vector):\n',
         '                    ):\n', 1)),
    ('a lane that is held back sent past the end',
     sub(LANE_BASES, '        if span[0] >= 0 and most is not None and '
                     'span[1] + most < size:\n',
         '        if span[0] >= 0 and most is not None:\n', 1)),
    ('a lane that is held back sent ahead of the beginning',
     sub(LANE_BASES, '        if span[0] >= 0 and most is not None and '
                     'span[1] + most < size:\n',
         '        if most is not None and span[1] + most < size:\n', 1)),
    ('the first number there is taken for one ahead of the buffer',
     sub(LANE_BASES, '        away = max(0, -span[0])\n',
         '        away = 0\n', 1)),
    ('a place behind the end for a lane that is held back',
     sub(LANE_BASES, '                if span[1] + away < size else None)\n',
         '                )\n', 1)),
    ('the trips of a loop left out of what an index goes to',
     sub(LANE_BASES, '            least, most = least + min(ends), '
                     'most + max(ends)\n',
         '', 1)),
    ('the last trip of a loop taken for the first',
     sub(LANE_BASES, '            s.induction.id: (first, last - 1 - '
                     '(last - 1 - first) % step)\n',
         '            s.induction.id: (first, first)\n', 1)),
    ('an index with any value in it taken for its number',
     sub(LANE_BASES, '            if v.id not in self._spans:\n'
                     '                return None\n',
         '            if v.id not in self._spans:\n'
         '                continue\n', 1)),
    ('sixteen lanes taken for seventeen',
     sub(LANE_BASES, '            most += times * (n.number - 1)\n',
         '            most += times * n.number\n', 1)),
    ('the guard of a load left on it',
     sub(LANE_BASES, '        out.append(replace(s, target=(read,), '
                     'predicate=None, attrs=tuple(\n',
         '        out.append(replace(s, target=(read,), attrs=tuple(\n', 1)),
    ('the number of a lane without a row kept',
     sub(LANE_BASES, '                        args=(guard, read, 0 if other '
                     'is None else other),\n',
         '                        args=(guard, read, read),\n', 1)),
    ('every lane sent to its own place, with a row or without',
     sub(LANE_BASES, '                              (place.guard, lane, '
                     'place.away),\n',
         '                              (place.guard, lane, lane),\n', 1)),
])

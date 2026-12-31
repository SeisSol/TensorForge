# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What only Intel's devices have (`tests/intel`)."""

from pathlib import Path

from .edits import sub
from .files import (ABSTR, BATCHLOOP, BLOCKS, BUILD, EBLOCKS, EMIT, FLOW, GEN,
                    INTEL, INTEL_SPMD, LOAD, ME_SECTION, MLB, MULTILINEAR,
                    OPTIONS, PASSES, PIPE, PVC_TABLE, REDUCTION, SCRATCH,
                    SPMD_H, STORE, SYCL_LEXIC, SYM)

GROUPS = {
    # A fragment is the work-item's, and it is filled out of the lanes.
    'fragments': ('tests/intel/test_intel_gate.py -n 4', [
        ('a fragment that a whole vector fills said to be of its lanes',
         sub(INTEL, "                            v, writes=(bhi, blo), alike=True)\n",
             "                            v, writes=(bhi, blo))\n", 1)),
        ('and so the halves that are stored apart',
         sub(INTEL, "                                v, writes=(frag,), alike=True)\n",
             "                                v, writes=(frag,))\n", 1)),
    ]),
    # Under the explicit vector, what depends on the row is compared with the
    # row each lane is at, and a run of rows is read as far as it goes.
    'esimdrows': ('tests/intel/test_esimd_rows.py -n 4', [
        ('the row taken for the element the address starts at',
         sub(SYM, "    return self._element(writer, 'lane_index')\n",
             "    return self._element(writer, 'lane_offset')\n", 1)),
        ('an address computed ahead taken for a row',
         sub(SYM, '    if self._vaddr is not None:\n      raise InternalError(\n'
                  "          'a computed address says where",
             '    if False:\n      raise InternalError(\n'
             "          'a computed address says where", 1)),
        ('a diagonal\'s weight chosen by the address',
         sub(MULTILINEAR, 'row = kval.row(writer, self._context)',
             'row = kval.build(writer, self._context)', 1)),
        ('a number in the code chosen by the address',
         sub(SYM, "    idxvar = writer.op('sub', INDEX, lead.row(writer, context), offset,\n",
             "    idxvar = writer.op('sub', INDEX, lead.build(writer, context), offset,\n", 1)),
        ('the rows of a sparse column asked of the address',
         sub(SYM, "    at = writer.op('sub', INDEX, lead.row(writer, context), offset,\n",
             "    at = writer.op('sub', INDEX, lead.build(writer, context), offset,\n", 1)),
        ('a run read from the first lane of the vector',
         sub(SYM, '                                   head=max(rngS - bndS, 0),\n',
             '                                   head=0,\n', 1)),
        ('a run read to the last lane of the vector',
         sub(SYM, '                                   valid=min(rngE - bndS, lead._block),\n',
             '                                   valid=lead._block,\n', 1)),
        ('a run that leaves out what an earlier one read',
         sub(SYM, '          if wrote is not None:\n'
                  '            cond = self._lanes_in_rows(',
             '          if False:\n'
             '            cond = self._lanes_in_rows(', 1)),
        ('a run read past its end in a loop over the vectors',
         sub(SYM, '          if held is None:\n'
                  '            raise GenerationError(\n',
             '          if False:\n'
             '            raise GenerationError(\n', 1)),
        ('a weight of its own for every column of the other factor',
         sub(BUILD, '        self._share(key, v)\n        return v\n\n'
                    '    def _simd_spelling(',
             '        return v\n\n    def _simd_spelling(', 1)),
        ('one element read from memory merged under a mask',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             "            if (getattr(s, 'op', None) in (Op.LOAD, Op.LOAD_ASYNC)\n"
             '                    and v.layout is not None and v.distributed):\n',
             '            if False:\n', 1)),
        ('a run of registers read from their first',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             '            lo = head or 0\n', '            lo = 0\n', 1,
             within='EsimdEmitter._emit_simd_load')),
    ]),

    # What a thread's index and register say by themselves, said about a
    # vector: where its elements lie, what one of its lanes holds, and that a
    # number is stored in every lane.
    'esimdlanes': ('tests/intel/test_esimd_lane_elements.py -n 4', [
        ('the lanes\' elements taken for neighbors',
         sub(SYM, '    return sum(int(strides[p]) for p, entry in enumerate(index)\n'
                  '               if _spreads(entry)) or 1\n',
             '    return 1\n', 1)),
        ('the lanes\' elements taken for neighbors in shared memory',
         sub(SYM, '        or self.stype not in (SymbolType.Global, SymbolType.Batch,\n'
                  '                              SymbolType.SharedMem)):\n'
                  '      return 1\n',
             '        or self.stype not in (SymbolType.Global, SymbolType.Batch)):\n'
             '      return 1\n', 1)),
        ('a row read past the operand\'s end, a column further a lane',
         sub(SYM, '          return max(0, box.upper()[p] - held[0])\n',
             '          return None\n', 1)),
        ('the other lanes\' rows ahead of a lane\'s own in an image',
         sub(SYM, '                            stride * cell, lead=True))\n'
                  '          if lane_shift:\n',
             '                            stride, lead=True))\n'
             '          if lane_shift:\n', 1)),
        ('a row of an image taken for one number',
         sub(SYM, '          parts.append(term(index[i], offsets[i], stride * cell, lead=True))\n',
             '          parts.append(term(index[i], offsets[i], stride, lead=True))\n', 1)),
        ('the sixth lane taken for the sixth row of the image',
         sub(SYM, '            parts.append(lane_shift)\n',
             '            parts.append(lane_shift * stride)\n', 1)),
        ('a vector out of two cells read as one run',
         sub(SYM, '            if lane_shift + lead_index._block > block and stride > 1:\n',
             '            if False:\n', 1)),
        ('one lane\'s element by itself given an address',
         sub(SYM, '          if isinstance(index[i], (int, np.integer, Immediate)):\n'
                  '            raise InternalError(\n',
             '          if False:\n            raise InternalError(\n', 1)),
        ('an element a loop counts taken for its slot',
         sub(SYM, '            parts.append(term(index[i], first * block, 1, lead=True))\n',
             '            parts.append(term(index[i], first * block, cell, lead=True))\n', 1)),
        ('an element a loop counts from the first one of the tensor',
         sub(SYM, '            parts.append(term(index[i], first * block, 1, lead=True))\n',
             '            parts.append(term(index[i], 0, 1, lead=True))\n', 1)),
        ('an element a loop counts without the rows of another dimension',
         sub(SYM, '          if stride == 1:\n            # Where one cell',
             '          if True:\n            # Where one cell', 1)),
        ('a store of the lanes\' elements a column apart',
         sub(SYM, '        self._lane_spacing(writer, index) != 1\n'
                  '        or not structured and any(_spreads(entry) for entry in index)):\n',
             '        not structured and any(_spreads(entry) for entry in index)):\n', 1)),
        ('a store of a vector as the text of one element',
         sub(SYM, '        self._lane_spacing(writer, index) != 1\n'
                  '        or not structured and any(_spreads(entry) for entry in index)):\n',
             '        self._lane_spacing(writer, index) != 1):\n', 1)),
        ('a number stored at the first lane\'s element alone',
         sub(SYM, '      variable = writer.lane_spread(variable, held._block, held._stride)\n',
             '', 1)),
        ('packed entries laid into a vector as into a thread\'s array',
         sub(SYM, '      if _explicit_simd_writer(writer):\n        raise InternalError(\n'
                  "            f'{name}: packed entries",
             '      if False:\n        raise InternalError(\n'
             "            f'{name}: packed entries", 1)),
        ('one entry of a sparse operand taken into the image',
         sub(MLB, '            and _explicit_simd(self._context)):\n'
                  '      placement = Placement.IN_PLACE\n',
             '            and _explicit_simd(self._context)):\n'
             '      pass\n', 1)),
        ('one lane asked of a number',
         sub(BUILD, '        if (self._explicit_simd() and vec.layout is not None\n'
                    '                and not vec.distributed):\n'
                    '            return vec\n', '', 1)),
        ('what a lane holds as the vector from it on',
         sub(SYCL_LEXIC, '      raise NotImplementedError(\n'
                         "          f'what lane {lane} holds, as a text under an explicit vector')\n",
             "      return f'{variable}.select<{block}, {subblock}>({lane})'\n", 1)),
        ('a known number spread by a text no pass reads',
         sub(BUILD, '        if made is not None and made.op == Op.CONST:\n'
                    "            return self.splat(made.attr('value'), value.type, layout, hint)\n",
             '', 1)),
        ('a thread\'s read given a spacing',
         sub(BUILD, '            if not self._explicit_simd() or space not in (MemSpace.GLOBAL,\n'
                    '                                                          MemSpace.SHARED):\n',
             '            if False:\n', 1)),
        ('a vector of zeros and a number folded to the number',
         sub(PASSES, '                and not (vector and s.target[0].distributed\n'
                     '                         and not s.args[keep].distributed)):\n',
             '                and True):\n', 1)),
        ('the pipeline folding a vector\'s body as a thread\'s',
         sub(PIPE, '    folded = partial(fold, vector=explicit_simd)\n',
             '    folded = fold\n', 1)),
        ('an access of a vector taken for its first lane\'s',
         sub(PASSES, '        count *= value.lane_span()\n', '', 1)),
        ('a wide number taken for its first element',
         sub(PASSES, "    count = getattr(getattr(value, 'type', None), 'length', None) or 1\n",
             '    count = 1\n', 1)),
        ('a vector read a column apart taken for the one stored',
         sub(FLOW, "                step = s.attr('spacing', 1) if spread else 0\n",
             '                step = 1 if spread else 0\n', 1)),
        ('vectors a column apart read as one run',
         sub(BLOCKS, "                or x.attr('nontemporal') or x.attr('head')\n"
                     "                or x.attr('spacing')):\n",
             "                or x.attr('nontemporal') or x.attr('head')):\n", 1)),
        ('the spacing of a load dropped by the emitter',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             "        spacing = s.attr('spacing')\n        if spacing is None:\n",
             "        spacing = s.attr('spacing')\n        if True:\n", 1)),
        ('a read from its third lane on begun three elements further',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             '{lo * s.attr("spacing", 1)}', '{lo}', 1)),
    ]),

    # Intel's 2D block reads (`block_reads.load_block2d`): each limit its own
    # answer, the lanes' share, and both lowerings of the one statement.
    # An element's operands by 2D blocks (`Options.sycl_element_blocks`): the
    # check, the fallback, the reads the IR forwards, the slots a guard holds,
    # the promise and the surfaces.
    'elementblocks': ('tests/intel/test_sycl_element_blocks.py', [
        ('the blocks without the element\'s check',
         sub(BATCHLOOP, '        cond = self._element_check(writer, plan.bindings, plan.checked)\n'
                    '        if cond is None:\n'
                    '            with element_blocks.building(self._context, plan.unchecked):\n',
             '        cond = None\n'
             '        if cond is None:\n'
             '            with element_blocks.building(self._context, plan.chosen):\n', 1)),
        ('the fallback built with the blocks',
         sub(BATCHLOOP, '        with branch.otherwise():\n'
                    '            with element_blocks.building(self._context, plan.unchecked):\n',
             '        with branch.otherwise():\n'
             '            with element_blocks.building(self._context, plan.chosen):\n', 1)),
        ('a read after a write by a block',
         sub(BATCHLOOP, "            if kind == 'load' and at > first_store.get(symbol.name, at):\n"
                    '                continue\n', '', 1)),
        ('a write a read follows by a block',
         sub(BATCHLOOP, "            if kind == 'store' and at < last_load.get(symbol.name, at):\n"
                    '                continue\n', '', 1)),
        ('a transfer of a loop inside the body by blocks',
         sub(BATCHLOOP, '            if not top or symbol.name not in bound:\n',
             '            if symbol.name not in bound:\n', 1)),
        ('the promise ignored',
         sub(EBLOCKS, '  return not (promise > 0 and promise % found.grain == 0)\n',
             '  return True\n', 1)),
        ('the promise taken for any alignment',
         sub(EBLOCKS, '  return not (promise > 0 and promise % found.grain == 0)\n',
             '  return not promise > 0\n', 1)),
        ('a surface on a column of whole words',
         sub(EBLOCKS, '  if pitch < BASE_ALIGN or pitch % 16:\n', '  if pitch % 4:\n', 1)),
        ('the grain of a pitch on whole cache lines only',
         sub(EBLOCKS, '    return min(self.pitch & -self.pitch, BASE_ALIGN)\n',
             '    return BASE_ALIGN\n', 1)),
        ('a slot sticking out of its columns',
         sub(EBLOCKS, '  return start >= 0 and start + LANES <= found.rows\n',
             '  return start >= 0 and start < found.rows\n', 1)),
        ('a slot of a guard written whole',
         sub(STORE, '      if isinstance(slot, int):\n'
                    '        return start <= slot * span and (slot + 1) * span <= end\n',
             '      if isinstance(slot, int):\n'
             '        return True\n', 1)),
        ('auto taken for on',
         sub(EBLOCKS, "                 False) is True\n", "                 False) in (True, 'auto')\n", 1)),
        ('the explicit vector given blocks',
         sub(EBLOCKS, "  if target.hw.vendor != 'intel' or target.backend != 'oneapi':\n",
             "  if target.hw.vendor != 'intel' or target.backend not in ('oneapi', 'esimd'):\n", 1)),
        ('no header for an element block',
         sub(Path('src/tensorforge/common/vm/lexic/sycl_lexic.py'),
             '           or self.block2d or self.element_blocks)\n',
             '           or self.block2d)\n', 1)),
        ('the check spelled at another pitch',
         sub(Path('src/tensorforge/common/vm/lexic/sycl_lexic.py'),
             "    return (f'tensorforge::elementBlocks<{pitch}>(item.get_sub_group(), '\n",
             "    return (f'tensorforge::elementBlocks<64>(item.get_sub_group(), '\n", 1)),
        ('the blocks streamed without the cache option',
         sub(Path('src/tensorforge/common/context.py'),
             "          2 if getattr(self._options, 'sycl_element_streaming', False) else 0)\n",
             '          0)\n', 1)),
        ('an IGC without the cache-opts forms taken for one with them',
         sub(EBLOCKS, '  if toolchain.intel_block2d_cacheopts(device) is False:\n',
             '  if False:\n', 1)),
        ('streaming blocks without asking the IGC',
         sub(BATCHLOOP, '            element_blocks.cacheopts_refusal(self._context,\n'
                        "                                             'sycl_element_streaming')\n",
             '            pass\n', 1)),
        ('2D prefetches without asking the IGC',
         sub(Path('src/tensorforge/backend/instructions/abstract_instruction.py'),
             "        element_blocks.cacheopts_refusal(context, 'sycl_element_prefetch')\n",
             '        pass\n', 1)),
        ('the IGC asked for 2D prefetches without element blocks',
         sub(Path('src/tensorforge/backend/instructions/abstract_instruction.py'),
             '                      and element_blocks.asked(context)\n', '', 1)),
        ('the next element\'s I hinted a lane under the 2D prefetch',
         sub(Path('src/tensorforge/backend/instructions/ptr_manip.py'),
             "    return (('prefetch2d', True),)\n", '    return ()\n', 1)),
        ('the hints of a versioned body read off its block body',
         sub(Path('src/tensorforge/backend/pir/prefetch.py'),
             '            out.extend(s.regions[1].body)\n', '            out.append(s)\n', 1)),
        ('a 2D prefetch of one element\'s worth',
         sub(Path('src/tensorforge/backend/pir/emit.py'),
             "                nbytes = (int(s.attr('elems', 1))\n", '                nbytes = (1\n', 1)),
        ('the cache-opts probe answering yes to an undefined form',
         sub(Path('src/tensorforge/toolchain.py'),
             '                    answer = bool(tables) and not any(\n'
             '                        builtin in name\n',
             '                    answer = bool(tables) or not any(\n'
             '                        builtin in name\n', 1)),
        # s7: the fallback as today's body, the ragged last slot, auto.
        ('the arms of the element check taken for any two',
         sub(FLOW, "        if s.attr('guard') == 'element_blocks':\n"
                   "            # This run's arms, apart from another run's.\n",
             '        if False:\n'
             "            # This run's arms, apart from another run's.\n", 1)),
        ('the block body\'s unplaced writes met by the fallback',
         sub(FLOW, '        if self._exclusive:\n'
                   '            out = [w for w in out\n',
             '        if False:\n'
             '            out = [w for w in out\n', 1)),
        ('both arms weighed',
         sub(EMIT, '            record(-min(middle[0] - start[0], end[0] - middle[0]))\n',
             '            record(0)\n', 1)),
        ('both arms weighed as written',
         sub(EMIT, '            record(-min(middle[1] - start[1], end[1] - middle[1]))\n',
             '            record(0)\n', 1)),
        ('no overlapping read of a ragged slot',
         sub(LOAD, "      if shift is not None and lexic.sub_group_shift('{0}', shift) is not None:\n",
             '      if False:\n', 1)),
        ('the overlapping read a row past the column',
         sub(LOAD, '        up_front[s] = read(found.rows - span)\n',
             '        up_front[s] = read(found.rows - span + 1)\n', 1)),
        ('the overlapping read rotated up',
         sub(LOAD, "          value = writer.rawexpr(lexic.sub_group_shift('{0}', shift), value,\n",
             "          value = writer.rawexpr(lexic.sub_group_shift('{0}', shift, down=False), value,\n", 1)),
        ('no overlapping write of a ragged slot',
         sub(STORE, '    tail = self._overlap_tail_plan(found, lead, loop_lo, loop_hi,\n',
             '    tail = None and self._overlap_tail_plan(found, lead, loop_lo, loop_hi,\n', 1)),
        ('the ragged slot written lane by lane as well',
         sub(STORE, '      if static and tail is not None and slot == tail[0]:\n',
             '      if False:\n', 1)),
        ('a padded tail written as the overlap',
         sub(STORE, '    if (not end % span or lead.pad\n', '    if (not end % span\n', 1)),
        ('the merge\'s halves swapped',
         sub(STORE, "        merged[q] = writer.op('select', ScalarType(elem), low, down, up,\n",
             "        merged[q] = writer.op('select', ScalarType(elem), low, up, down,\n", 1)),
        ('the overlapping write a row off',
         sub(STORE, '      x = slot * span + first_row + valid - span\n',
             '      x = slot * span + first_row + valid - span + 1\n', 1)),
        ('a slot inside its columns given a rotation',
         sub(EBLOCKS, '  if (start < 0 or start + LANES <= found.rows or start >= found.rows\n',
             '  if (start < 0 or start >= found.rows\n', 1)),
        ('the rotation a lane short',
         sub(EBLOCKS, '  return start - (found.rows - LANES)\n',
             '  return start - (found.rows - LANES) - 1\n', 1)),
        ('no rotation spelled',
         sub(SYCL_LEXIC, '  def sub_group_shift(self, variable, delta, down=True):\n'
                         '    if self._explicit_simd or self._sub_groups is None:\n',
             '  def sub_group_shift(self, variable, delta, down=True):\n'
             '    if True:\n', 1)),
        ('the rotation spelled the other way',
         sub(SYCL_LEXIC, "    which = 'shift_group_left' if down else 'shift_group_right'\n",
             "    which = 'shift_group_right' if down else 'shift_group_left'\n", 1)),
        ('auto taken for off',
         sub(EBLOCKS, '  return asked(context) or auto(context)\n', '  return asked(context)\n', 1)),
        ('the auto rule not asked',
         sub(BATCHLOOP, '                surfaces)\n'
                        '            if why is not None:\n'
                        '                return None\n',
             '                surfaces)\n'
             '            if False:\n'
             '                return None\n', 1)),
        ('auto under FMA',
         sub(EBLOCKS, "  if getattr(context.get_user_options(), 'sycl_dpas', False) is not True:\n"
                      "    return 'not the DPAS path'\n",
             '  if False:\n'
             "    return 'not the DPAS path'\n", 1)),
        ('the derivative\'s chain taken',
         sub(EBLOCKS, '    chained = sorted(read_back - {name})\n', '    chained = []\n', 1)),
        ('an accumulator taken for a chain',
         sub(EBLOCKS, '    chained = sorted(read_back - {name})\n',
             '    chained = sorted(read_back)\n', 1)),
        # s7d: J7's calibration -- six slots for every operand, an operand written more than once.
        ('an operand over any number of slots',
         sub(EBLOCKS, '    if slots > AUTO_RAGGED_SLOTS:\n', '    if False:\n', 1)),
        ('the slots up to eight',
         sub(EBLOCKS, 'AUTO_RAGGED_SLOTS = 6\n', 'AUTO_RAGGED_SLOTS = 8\n', 1)),
        ('the slots up to four',
         sub(EBLOCKS, 'AUTO_RAGGED_SLOTS = 6\n', 'AUTO_RAGGED_SLOTS = 4\n', 1)),
        ('a body writing each operand once taken',
         sub(EBLOCKS, '  if not any(count > 1 for count in writes.values()):\n', '  if False:\n', 1)),
        ('one write taken for more than one',
         sub(EBLOCKS, '  if not any(count > 1 for count in writes.values()):\n',
             '  if not any(count > 0 for count in writes.values()):\n', 1)),
        ('the kernel\'s chain not asked',
         sub(GEN, '      context.element_chain = element_blocks.chain_refusal(self._descr_list)\n',
             '      context.element_chain = None\n', 1)),
        ('the kernel\'s chain not heeded',
         sub(EBLOCKS, '  if chain is not None:\n    return chain\n', '  if False:\n    return chain\n', 1)),
        ('a temporary taken for a chain',
         sub(EBLOCKS, "    if (not getattr(target, 'is_tmp', False) and addressing is not None\n",
             '    if (addressing is not None\n', 1)),
        ('a held element selected inline',
         sub(LOAD, '                       materialize=held is not None and not shift)\n',
             '                       materialize=False)\n', 1)),
        ('a materialized element inlined after all',
         sub(BUILD, "        if materialize:\n            attrs += (('no_inline', True),)\n"
                    "        self._emit_op(Op.EXTRACT",
             '        self._emit_op(Op.EXTRACT', 1)),
        ('the operators\' blocks rule dropped',
         sub(EBLOCKS, '    if count > AUTO_BLOCK2D_WRITES:\n', '    if False:\n', 1)),
        ('four writes taken under the operators\' blocks',
         sub(EBLOCKS, 'AUTO_BLOCK2D_WRITES = 3\n', 'AUTO_BLOCK2D_WRITES = 4\n', 1)),
        ('the volume\'s three refused under the operators\' blocks',
         sub(EBLOCKS, 'AUTO_BLOCK2D_WRITES = 3\n', 'AUTO_BLOCK2D_WRITES = 2\n', 1)),
        ('the operators\' blocks never asked',
         sub(EBLOCKS, "  if getattr(context.get_user_options(), 'sycl_dpas_block2d', False):\n",
             '  if False:\n', 1)),
        ('auto block2d taken for tiles',
         sub(EBLOCKS, "  if getattr(context.get_user_options(), 'sycl_dpas_block2d', False):\n",
             "  if getattr(context.get_user_options(), 'sycl_dpas_block2d', False) is True:\n", 1)),
    ]),

    'block2d': ('tests/intel/test_block2d.py', [
        ('a transposed store taken for a read',
         sub(BLOCKS, "    if store and transpose:\n"
                     "        return 'the hardware has no transposed 2D block store'\n",
             '', 1)),
        ('a store of 16 rows taken',
         sub(BLOCKS, 'BLOCK2D_STORE_ROWS = (1, 2, 4, 8)\n',
             'BLOCK2D_STORE_ROWS = (1, 2, 4, 8, 16)\n', 1)),
        ('a store of another width than the lanes',
         sub(BLOCKS, '    if store and (cols != BLOCK2D_LANES or rows not in BLOCK2D_STORE_ROWS):\n',
             '    if store and rows not in BLOCK2D_STORE_ROWS:\n', 1)),
        ('an element surface on the caller\'s alignment',
         sub(BLOCKS, '    return SURFACE_BASE_ALIGN if element else align\n',
             '    return align\n', 1)),
        ('an element surface on any pitch',
         sub(BLOCKS, '    why = block2d_refusal(elem, rows, cols, transpose=transpose, vnni=vnni,\n',
             '    why = None if element else block2d_refusal(elem, rows, cols, transpose=transpose, vnni=vnni,\n',
             1)),
        ('the write recorded against no memory',
         sub(BLOCKS, '        accesses=(Access(Effect.WRITE, MemSpace.GLOBAL,\n'
                     '                         builder.alias_root(base)),),\n'
                     "        attrs=(('block2d_store', True), ('shape', (rows, cols)),\n",
             "        accesses=(),\n"
             "        attrs=(('block2d_store', True), ('shape', (rows, cols)),\n", 1)),
        ('the write moved by the passes',
         sub(BLOCKS, '        op=Op.CALL, target=(), args=(base, x, y, value), pure=False,\n'
                     '        movable=False, effect=Effect.WRITE,\n',
             '        op=Op.CALL, target=(), args=(base, x, y, value), pure=False,\n'
                     '        movable=True, effect=Effect.WRITE,\n', 1)),
        ('a write of fewer elements than rows',
         sub(BLOCKS, '    if length != rows:\n', '    if False:\n', 1)),
        ('the write told apart from no call',
         sub(BLOCKS, "    return s.op == Op.CALL and bool(s.attr('block2d_store'))\n",
             "    return s.op == Op.CALL\n", 1)),
        ('the element read spelled as a surface read',
         sub(EMIT, "        if s.attr('element'):\n"
                   "            # One element's own storage (`block_reads.load_block2d`): the\n",
             "        if False:\n"
             "            # One element's own storage (`block_reads.load_block2d`): the\n", 1)),
        ('the element write spelled as a surface write',
         sub(EMIT, "        if s.attr('element'):\n"
                   "            write = (getattr(lex, 'element_block2d_store', None)\n",
             "        if False:\n"
             "            write = (getattr(lex, 'element_block2d_store', None)\n", 1)),
        ('SPMD writing a block with a sub-group of 32',
         sub(EMIT, "        if stated != lanes or lanes != getattr(self.context, 'mult_lanes',\n",
             "        if stated != lanes or False and lanes != getattr(self.context, 'mult_lanes',\n", 1)),
        ('the element surface\'s inverse taken as one',
         sub(SPMD_H, '  static constexpr int inverse = (Pitch / grain) % period;\n',
             '  static constexpr int inverse = 1;\n', 1)),
        ('the element surface on whole cache lines only',
         sub(SPMD_H, '  static constexpr int grain = (Pitch & -Pitch) < 64 ? (Pitch & -Pitch) : 64;\n',
             '  static constexpr int grain = 64;\n', 1)),
        ('the element surface shifted by the pitch\'s grains',
         sub(SPMD_H, '    return static_cast<int>((((address & 63) / grain) * inverse) &\n',
             '    return static_cast<int>((((address & 63) / grain)) &\n', 1)),
        ('elements through a table taken',
         sub(BLOCKS, '    table = elements and kind is not None and kind.follows_pointer()\n',
             '    table = False\n', 1)),
        ('a block within one element refused for its table',
         sub(BLOCKS, '    table = elements and kind is not None and kind.follows_pointer()\n',
             '    table = kind is not None and kind.follows_pointer()\n', 1)),
        ('VNNI taken',
         sub(BLOCKS, '    if vnni:\n        return (f\'the VNNI',
             '    if False:\n        return (f\'the VNNI', 1)),
        ('a sub-group of another width taken',
         sub(BLOCKS, '    if lanes != BLOCK2D_LANES:\n', '    if False:\n', 1)),
        ('a 64-bit transpose of 16 rows taken',
         sub(BLOCKS, '    if size == 8:\n        if transpose:\n',
             '    if size == 8 and not transpose:\n        if transpose:\n', 1)),
        ('any number of rows untransposed',
         sub(BLOCKS, "    if not transpose and (cols != BLOCK2D_LANES or rows not in BLOCK2D_ROWS):\n",
             "    if not transpose and cols != BLOCK2D_LANES:\n", 1)),
        ('sixteen columns transposed',
         sub(BLOCKS, 'BLOCK2D_COLS = (1, 2, 4, 8)\n', 'BLOCK2D_COLS = (1, 2, 4, 8, 16)\n', 1)),
        ('a base of unknown alignment taken',
         sub(BLOCKS, '    if align is None or align % SURFACE_BASE_ALIGN:\n',
             '    if align is not None and align % SURFACE_BASE_ALIGN:\n', 1)),
        ('a surface narrower than 64 bytes',
         sub(BLOCKS, 'SURFACE_MIN_WIDTH = 64\n', 'SURFACE_MIN_WIDTH = 32\n', 1)),
        ('a width of part elements',
         sub(BLOCKS, '    if width % size:\n', '    if False:\n', 1)),
        ('a surface of no rows',
         sub(BLOCKS, '    if height is None or not 0 < height <= SURFACE_MAX:\n',
             '    if height is None or not 0 <= height <= SURFACE_MAX:\n', 1)),
        ('a pitch under the width',
         sub(BLOCKS, '    if (pitch is None or pitch < width or pitch % SURFACE_PITCH_ALIGN\n',
             '    if (pitch is None or pitch % SURFACE_PITCH_ALIGN\n', 1)),
        ('a pitch of eight-byte steps',
         sub(BLOCKS, 'SURFACE_PITCH_ALIGN = 16\n', 'SURFACE_PITCH_ALIGN = 8\n', 1)),
        ('a surface in shared memory',
         sub(BLOCKS, '    if space is not MemSpace.GLOBAL:\n        raise IRError(f\'a 2D block {what} of',
             '    if False:\n        raise IRError(f\'a 2D block {what} of', 1)),
        ('the transposed share counted in rows',
         sub(BLOCKS, '    count = cols if transpose else rows\n    v = builder.value(',
             '    count = rows\n    v = builder.value(', 1)),
        ('the share over 32 lanes',
         sub(BLOCKS, '                      layout=RegisterLayout((LaneAxis(BLOCK2D_LANES),)))\n',
             '                      layout=RegisterLayout((LaneAxis(32),)))\n', 1)),
        ('the read recorded against no memory',
         sub(BLOCKS, '        accesses=(Access(Effect.READ, MemSpace.GLOBAL,\n'
                     '                         builder.alias_root(base)),),\n',
             '        accesses=(),\n', 1)),
        ('every block read a 2D block',
         sub(BLOCKS, "    return s.op == Op.LOAD and s.attr('engine') == 'block2d'\n",
             '    return is_block(s)\n', 1)),
        ('the block\'s width and height swapped',
         sub(BLOCKS, "    return cols, rows, (cols if s.attr('transpose') else rows)\n",
             "    return rows, cols, (cols if s.attr('transpose') else rows)\n", 1)),
        ('the explicit vector copying the block in',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             "        self.writer(f'{self.ctype(v.type, v)} {self.name(v)} = {text};')\n",
             '        self.declare(v, text, s)\n', 1)),
        ('the explicit vector reading a 2D block as a run',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             '        if op == Op.LOAD and block_reads.is_block2d(s):\n',
             '        if False:\n', 1)),
        ('a predicated block under the explicit vector',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             "            raise IRError(f'{v}: a 2D block read under a predicate, which '\n"
             "                          f'one message for the block whole has none of')\n",
             '            pass\n', 1)),
        ('SPMD reading a block with a sub-group of 32',
         sub(EMIT, "                or getattr(self.context, 'mult_lanes', None) != lanes\n",
             '', 1)),
        ('a predicated block under SPMD',
         sub(EMIT, "            raise IRError(f'{v}: a 2D block read under a predicate, which '\n"
                   "                          f'one message for the sub-group has none of')\n",
             '            pass\n', 1)),
        ('a share of 32 under SPMD',
         sub(EMIT, '        if count > block_reads.BLOCK2D_SPMD_MAX:\n', '        if False:\n', 1)),
        ('SPMD reading a 2D block as a run',
         sub(EMIT, '        if block_reads.is_block2d(s):\n            self._emit_block2d(s)\n',
             '        if False:\n            self._emit_block2d(s)\n', 1)),
        ('a share of one a vector of one',
         sub(SYCL_LEXIC, "    kind = elem if count == 1 else f'sycl::vec<{elem}, {count}>'\n",
             "    kind = f'sycl::vec<{elem}, {count}>'\n", 1)),
        ('the explicit vector never transposing',
         sub(SYCL_LEXIC, "    flag = 'true' if transpose else 'false'\n"
                         "    return (f'tensorforge::blockLoad2d",
             "    flag = 'false'\n    return (f'tensorforge::blockLoad2d", 1)),
        ('no header for a 2D block',
         sub(SYCL_LEXIC, '           or self.block2d or self.element_blocks)\n',
             '           or self.element_blocks)\n', 1)),
        ('a builtin left undeclared',
         sub(Path('src/tensorforge/include/tensorforge_device/sycl_spmd.h'),
             'TENSORFORGE_BLOCK2D_READ(intel_sub_group_2d_block_read_transpose_32b_16r4x1c)\n',
             '', 1)),
        ('the shim\'s 2D load without the pitch',
         sub(Path('tests/shim/tensorforge_sycl.h'),
             'intel_esimd::simd<T, Width * Height> blockLoad2d(const T *, unsigned, unsigned,\n'
             '                                                 unsigned, int, int) {\n',
             'intel_esimd::simd<T, Width * Height> blockLoad2d(const T *, unsigned, unsigned,\n'
             '                                                 int, int) {\n', 1)),
    ]),

    # The readers of one operator table told apart under the SPMD DPAS path
    # (`Options.sycl_dpas_distinct_reads`): each copy's place among the copies
    # of its operator over its window, and the anchor of its own a later
    # reader reads the table at.  A mistake here merges the viscoelastic
    # derivative's tile reads again, or moves a kernel that has nothing to
    # tell apart, or reads the wrong tiles.
    'distinctreads': ('tests/intel/test_sycl_dpas_reads.py', [
        ('every copy the first reader of its table',
         sub(Path('src/tensorforge/generators/operator_copies.py'),
             '        clone.copy_reader = windows.get(window, 0)\n',
             '        clone.copy_reader = 0\n', 1)),
        ('the first readers at an anchor of their own as well',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel_spmd.py'),
             "        self.reader = (int(getattr(ops, 'a_reader', 0) or 0)\n",
             "        self.reader = (int(getattr(ops, 'a_reader', 0) or 0) + 1\n", 1)),
        ('the readers of a table numbered modulo two',
         sub(Path('src/tensorforge/generators/operator_copies.py'),
             '        clone.copy_reader = windows.get(window, 0)\n',
             '        clone.copy_reader = windows.get(window, 0) % 2\n', 1)),
        ('the reader added to the anchor, where it scales it: the wrong tiles',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel_spmd.py'),
             "                self._anchor_value = w.op('mul', INDEX, self._anchor_value,\n",
             "                self._anchor_value = w.op('add', INDEX, self._anchor_value,\n", 1)),
        ('one count over every window of an operator',
         sub(Path('src/tensorforge/generators/operator_copies.py'),
             '        window = (id(tensor), tuple(int(x) for x in box.lower()),\n'
             '                  tuple(int(x) for x in box.upper()))\n',
             '        window = (id(tensor),)\n', 1)),
        ("the 2D-block readers' places left off",
         sub(Path('src/tensorforge/backend/instructions/compute/multilinear.py'),
             "                a_reader=(int(getattr(a_obj, 'copy_reader', 0) or 0)\n"
             "                          if a_obj is not None else 0),\n",
             "                a_reader=(int(getattr(a_obj, 'copy_reader', 0) or 0)\n"
             "                          if a_obj is not None\n"
             "                          and getattr(a_obj, 'storage_surface', None) is None\n"
             "                          else 0),\n", 1)),
    ]),

    # The PVC table (`Options.pvc_table`): the key -- the operations and how
    # every operand is stored and laid out, not its values -- who gets a row,
    # the IGC gate DPAS rows and explicit requests go by, the FMA path's
    # columns, the accuracy class, the table's own check, and the rows' rule
    # (`choose`): the fastest by floors of the configurations 5 % ahead of
    # today's text both ways.
    'pvctable': ('tests/intel/test_pvc_table.py', [
        ('a row ignored',
         sub(PVC_TABLE, '    row = lookup(kernel_key(descrs), context.fp_type)\n',
             '    row = None\n', 1)),
        ('the asked options overridden',
         sub(PVC_TABLE, '    if any(name in asked for name in TABLE_OPTIONS):\n        return context, None\n',
             '    if False:\n        return context, None\n', 1)),
        ('autotune given a row',
         sub(PVC_TABLE, "    if asked.get('autotune', 'off') not in ('off', False, None):\n",
             "    if False:\n", 1)),
        ('the environment not counted as asked',
         sub(PVC_TABLE, '    asked = dict(_from_environment())\n', '    asked = {}\n', 1)),
        ('a DPAS row taken under IGC 1.x',
         sub(INTEL_SPMD, '    if resolves is False:\n        return False, (f\'the ocloc on PATH does not resolve \'',
             '    if False:\n        return False, (f\'the ocloc on PATH does not resolve \'', 1)),
        ('no ocloc to ask taken as yes',
         sub(INTEL_SPMD, "    if resolves is None:\n        return False, ('no ocloc to ask",
             "    if resolves is None:\n        return True, ('no ocloc to ask", 1)),
        ('IGC 2.41 admitted',
         sub(INTEL_SPMD, 'GATE_REVISION = 40196\n', 'GATE_REVISION = 39758\n', 1)),
        ('the gate inverted',
         sub(INTEL_SPMD, '    if major < GATE_REVISION:\n        return False, (f\'the ocloc on PATH is NEO',
             '    if major >= GATE_REVISION:\n        return False, (f\'the ocloc on PATH is NEO', 1)),
        ('an explicit request built under IGC 2.41',
         sub(INTEL_SPMD, '    if major is not None and major < GATE_REVISION:\n        return (',
             '    if False:\n        return (', 1)),
        ('the family index kept in the key',
         sub(PVC_TABLE, '    return _FAMILY.sub(\'\', name)\n', '    return name\n', 1)),
        ('the layouts left out of the key',
         sub(PVC_TABLE, "    return operations(descrs) + '\\n--\\n' + layouts(descrs)\n",
             "    return operations(descrs)\n", 1)),
        ('the padding left out of a layout',
         sub(PVC_TABLE, "    return (f'{shape} {_box(getattr(tensor, \"bbox\", None))} '\n",
             "    return (f'{_box(getattr(tensor, \"bbox\", None))} '\n", 1)),
        ('the stored box left out of a layout',
         sub(PVC_TABLE, "    return (f'{shape} {_box(getattr(tensor, \"bbox\", None))} '\n",
             "    return (f'{shape} '\n", 1)),
        ('the alignment left out of a layout',
         sub(PVC_TABLE, "            f'a{int(getattr(tensor, \"alignment\", 0) or 0)} {residence} '\n",
             "            f'{residence} '\n", 1)),
        ('a sparse pattern read as dense',
         sub(PVC_TABLE, "    if spp is None or isinstance(spp, FullSPP):\n        return 'full'\n",
             "    if True:\n        return 'full'\n", 1)),
        ('the values in the key',
         sub(PVC_TABLE, "            f'{_pattern(getattr(tensor, \"spp\", None))}')\n",
             "            f'{_pattern(getattr(tensor, \"spp\", None))} {getattr(tensor, \"data\", None)!r}')\n", 1)),
        ('the stored box in the key',
         sub(PVC_TABLE, "        box = reads.get(tensor) if isinstance(reads, dict) else None\n"
                        "        box = box if box is not None else getattr(view, 'bbox', None)\n",
             "        box = getattr(view, 'bbox', None)\n", 1)),
        ('the FMA columns on a DPAS build',
         sub(PVC_TABLE, "            options = {'sycl_dpas': True}\n",
             "            options = {'sycl_dpas': True, **row.fma_options()}\n", 1)),
        ('the FMA columns dropped where DPAS falls back',
         sub(PVC_TABLE, "    options = _without_asked(row.fma_options(), context)\n", "    options = {}\n", 1)),
        ('the accuracy class not asked',
         sub(PVC_TABLE, '        elif not terms.admits(asked, level, split=True):\n', '        elif False:\n', 1)),
        ('DPAS in double precision allowed',
         sub(PVC_TABLE, "        if row.form != 'fma' and row.dtype != 'F32':\n", "        if False:\n", 1)),
        ('a DPAS row without its device check allowed',
         sub(PVC_TABLE, "        if (row.form == 'dpas' and 'provisional' not in row.evidence\n",
             "        if (False and 'provisional' not in row.evidence\n", 1)),
        ('two rows for one key allowed',
         sub(PVC_TABLE, '        if (row.key, row.dtype) in seen:\n', '        if False:\n', 1)),
        ("the rule's medians ignored",
         sub(PVC_TABLE, '            and medians[name] / medians[today] <= WIN]\n', '            and True]\n', 1)),
        ("the rule's floors ignored",
         sub(PVC_TABLE, '            and floors[name] / floors[today] <= WIN\n', '            and True\n', 1)),
        ('the fastest taken whether it wins or not',
         sub(PVC_TABLE, '    return min(wins, key=lambda name: floors[name], default=None)\n',
             '    return min((name for name in floors if name != today), key=lambda name: floors[name],\n'
             '               default=None) if wins else None\n', 1)),
        ('the slowest winner taken',
         sub(PVC_TABLE, '    return min(wins, key=lambda name: floors[name], default=None)\n',
             '    return max(wins, key=lambda name: floors[name], default=None)\n', 1)),
        ('the kernel\'s note left out',
         sub(GEN, "    if self._pvc_note:\n      writer(f'// pvc table: {self._pvc_note}')\n", '', 1)),
        ('the generator keeps the caller\'s context',
         sub(GEN, '    context, self._pvc_note = pvc_table.apply(gemm_list, context)\n',
             '    self._pvc_note = pvc_table.apply(gemm_list, context)[1]\n', 1)),
        ('the table on for every target',
         sub(OPTIONS, "  return (getattr(target, 'backend', None) == 'oneapi'\n",
             "  return True or (getattr(target, 'backend', None) == 'oneapi'\n", 1)),
    ]),

    # A clearing store into shared memory zeroes whole rounds of the lanes
    # under DPC++'s SPMD lowering (`StoreRegToShr._whole_rounds`): no round
    # split between two complementary guards, the other lowerings' text as it
    # was, only where both nests give a row the same lane, and only where the
    # buffer has rows past the store's on the lane axis.
    'wholerounds': ('tests/intel/test_store_clear_rounds.py', [
        ('the rounds never taken',
         sub(STORE, '    if self._whole_rounds(src_bbox) and (buf.lower()[0] < own_lo[0]\n',
             '    if False and (buf.lower()[0] < own_lo[0]\n', 1)),
        ('the rounds where the lane axis has no rest',
         sub(STORE, '    if self._whole_rounds(src_bbox) and (buf.lower()[0] < own_lo[0]\n'
                    '                                         or own_hi[0] < buf.upper()[0]):\n',
             '    if self._whole_rounds(src_bbox):\n', 1)),
        ('the rounds on every lowering',
         sub(STORE, "    return (target.backend == 'oneapi' and not target.explicit_simd\n",
             "    return (not target.explicit_simd\n", 1)),
        ('a lead width above one taken',
         sub(STORE, '            and bool(threads) and self._lead_width == 1\n',
             '            and bool(threads) and self._lead_width >= 1\n', 1)),
        ('an offset of part of a round taken',
         sub(STORE, '            and self._dest_offset[0] % threads == 0)\n', '            and True)\n', 1)),
        ("the rows' end rounded up",
         sub(STORE, '  end = (hi // threads) * threads\n', '  end = -(-hi // threads) * threads\n', 1)),
        ('an empty range inside a round',
         sub(STORE, '    start = end = (lo // threads) * threads\n', '    start = end = lo\n', 1)),
    ]),

    # The PVC table's columns under IGC 2.42.6: one measured build a path --
    # the cut alone, a DPAS row's window with DPAS, the variant switch on its
    # row alone -- and the cut the fission column builds
    # (`generator.reread_cuts`): before every step where an operator is read
    # again, over the same window or at all.
    'pvccols': ('tests/intel/test_pvc_table.py tests/generators/test_fission_rereads.py', [
        ('the variant switch ignored',
         sub(PVC_TABLE, '        if self.fission is not None and (CUT_FALLBACKS\n'
                        '                                         or not self.fission_variant):\n',
             '        if self.fission is not None:\n', 1)),
        ('the cut combined with the other FMA columns',
         sub(PVC_TABLE, "            return {'fission': 2, 'fission_cut': self.fission}\n",
             "            return {'fission': 2, 'fission_cut': self.fission, **{\n"
             "                o: getattr(self, f) for f, o in FMA_COLUMNS if getattr(self, f) is not None}}\n", 1)),
        ("a DPAS row's window dropped",
         sub(PVC_TABLE, '            if row.dpas_window is not None:\n', '            if False:\n', 1)),
        ('the window not read by the criterion',
         sub(GEN, '    for key in reread_keys(descr, window):\n', '    for key in reread_keys(descr, False):\n', 1)),
        ("the count's cuts where the criterion asks for more",
         sub(GEN, "          == 'window_rereads') or None\n", "          == 'window_rereads') and None\n", 1)),
        ('the variant line back to variant 1',
         sub(PVC_TABLE, 'CUT_FALLBACKS = False\n', 'CUT_FALLBACKS = True\n', 1)),
    ]),

    # The table's column that keeps a kernel's packed operands `held` where both compilers together are faster so, and
    # the caller's word on it, which leaves the row's other columns.
    'heldrows': ('tests/intel/test_pvc_table.py::test_the_table_refuses_what_it_cannot_mean '
                 'tests/intel/test_pvc_table.py::test_the_anchor_for_the_drivers_compiler_costs_the_reference_nothing '
                 'tests/intel/test_pvc_table.py::test_a_kernel_is_held_where_that_is_faster_for_both_compilers_together '
                 'tests/intel/test_pvc_table.py::test_a_row_says_how_its_kernels_operands_are_read '
                 'tests/intel/test_pvc_table.py::test_a_held_row_is_the_text_with_held_operands '
                 'tests/intel/test_pvc_table.py::test_a_caller_says_how_operands_are_read_and_keeps_the_row', [
        ("the column passed over",
         sub(PVC_TABLE, "            if option not in asked}\n",
             "            if option not in asked and option not in CALLERS_OWN}\n", 1)),
        ("no row for a caller who says how operands are read",
         sub(PVC_TABLE, "CALLERS_OWN: Tuple[str, ...] = ('pack_reads',)\n", "CALLERS_OWN: Tuple[str, ...] = ()\n", 1)),
        ("the row's word before the caller's",
         sub(PVC_TABLE, "            if option not in asked}\n", "            }\n", 1)),
        ("a row that says another way than held",
         sub(PVC_TABLE, "        if row.pack_reads not in (None, 'held'):\n", "        if False:\n", 1)),
        ("a kernel held that the two compilers together lose by",
         sub(PVC_TABLE, "'held over blocks x0.922 [0.929] under", "'held over blocks x0.922 [0.959] under", 1)),
        ("a measured row without the column",
         sub(PVC_TABLE, "           lane_anchor=True, dpas_window=True, pack_reads='held', registers='unguarded'),\n",
             "           lane_anchor=True, dpas_window=True, registers='unguarded'),\n", 1)),
        ("the anchor with held operands where it costs the reference IGC",
         sub(PVC_TABLE, "held with a over held x1.008 [1.007]", "held with a over held x1.018 [1.007]", 1)),
    ]),

    # The table's columns for the register images (`pvc_table.REGISTER_FORMS`): on the FMA path, where DPAS is taken, the
    # caller's word on them, and the rows against their evidence.
    'registerrows': ('tests/intel/test_pvc_table.py -n 6', [
        ("the register images' column passed over",
         sub(PVC_TABLE, "    if any(option in asked for option in REGISTER_OPTIONS):\n", "    if True:\n", 1)),
        ("the fallback's register images where DPAS is taken",
         sub(PVC_TABLE, "            options.update(REGISTER_FORMS.get(row.dpas_registers, {}))\n",
             "            options.update(REGISTER_FORMS.get(row.registers, {}))\n", 1)),
        ("a caller who asks for one of a form's options given the others",
         sub(PVC_TABLE, "    if any(option in asked for option in REGISTER_OPTIONS):\n", "    if False:\n", 1)),
        ("a form that is none",
         sub(PVC_TABLE, "            if value is not None and value not in REGISTER_FORMS:\n", "            if False:\n", 1)),
        ("DPAS's register images on a row without DPAS",
         sub(PVC_TABLE, "        if row.dpas_registers is not None and row.form != 'dpas':\n", "        if False:\n", 1)),
        ("register images beside a cut",
         sub(PVC_TABLE, "        if row.registers is not None and (row.form == 'lanes'\n"
                        "                                          or row.fission is not None):\n",
             "        if row.registers is not None and row.form == 'lanes':\n", 1)),
        ("register images on a row of the lanes form",
         sub(PVC_TABLE, "        if row.registers is not None and (row.form == 'lanes'\n"
                        "                                          or row.fission is not None):\n",
             "        if row.registers is not None and row.fission is not None:\n", 1)),
        ("values without the option that makes them",
         sub(PVC_TABLE, "    'unguarded': {'register_values': True, 'register_unguard': True},\n",
             "    'unguarded': {'register_unguard': True},\n", 1)),
        ("a row that takes another form than the one its evidence times",
         sub(PVC_TABLE, "           lane_anchor=True, pack_reads='held', registers='reloaded', lane_bases=True),\n",
             "           lane_anchor=True, pack_reads='held', registers='values', lane_bases=True),\n", 1)),
        ("a row whose form loses under one compiler",
         sub(PVC_TABLE, "'x0.744 [0.781] under IGC 1.0.15468'", "'x1.044 [1.081] under IGC 1.0.15468'", 1)),
    ]),
}

GROUPS['lanechoices'] = ('tests/intel/test_lane_choices.py -n 4', [
    ('a run of rows chosen by a branch',
     sub(SYM, '        elif context.get_user_options()'
              '.split_predicated_load:\n',
         '        elif False:\n', 1)),
    ('a lane without an entry that reads where it would be',
     sub(SYM, '                                   layout=layout, predicate=cond,\n'
              '                                   unstored=True)\n',
         '                                   layout=layout)\n', 1)),
    ('a second run that forgets the first',
     sub(SYM, '          wrote = (local_load if wrote is None\n'
              "                   else writer.op('select', fp, cond, "
              'local_load, wrote,\n'
              "                                  hint='masked'))\n",
         '          wrote = local_load\n', 1)),
    ('the column of a lane chosen by a branch',
     sub(SYM, '            if (isinstance(index[pos], LeadIndex)\n'
              '                and not _explicit_simd_writer(writer)\n',
         '            if (False\n', 1)),
    ('a column of its own that forgets the ones ahead of it',
     sub(SYM, '                                   (wrote if wrote is not None\n'
              '                                    else writer.const(0.0, '
              'fp)),\n',
         '                                   writer.const(0.0, fp),\n', 1)),
    ('the last round of a reduction in a branch',
     sub(REDUCTION, '            elif (writer._explicit_simd()\n'
                    '                  or self._context.get_user_options()'
                    '.split_predicated_load):\n',
         '            elif writer._explicit_simd():\n', 1)),
    ('a reduction that reads past the last row',
     sub(REDUCTION, '                    fold(slot, valid=owned),\n',
         '                    fold(slot),\n', 1)),
    ('a reduction that adds what it read past the last row',
     sub(REDUCTION, "                    writer.op('lt', BOOL, lead, owned, "
                    "hint='own'),\n                    fold(slot, "
                    'valid=owned),\n',
         "                    writer.op('ge', BOOL, lead, 0, "
         "hint='own'),\n                    fold(slot),\n", 1)),
    ('the products of a group in branches',
     sub(ME_SECTION, '        self.unbranched = context.get_user_options()'
                     '.split_predicated_load\n',
         '        self.unbranched = False\n', 1)),
    ('an output outside of a product that computes it all the same',
     sub(ME_SECTION, "                    held = [b.op('select', INDEX, "
                     'inside, value, lo, hint=name)\n',
         '                    held = [value\n', 1)),
    ('an output outside of a product that adds it',
     sub(ME_SECTION, "                    contrib = b.op('select', trip.fp, "
                     'inside,\n'
                     '                                   _product(trip, '
                     'product, *held),\n'
                     '                                   b.const(0.0, '
                     "trip.fp), hint='x')\n",
         '                    contrib = _product(trip, product, *held)\n',
         1)),
    ('a term past the end of its row added',
     sub(ME_SECTION, '                        walk.yield_(added(predicate='
                     'held_here, unstored=True))\n',
         '                        walk.yield_(added())\n', 1)),
])

# What a thread of the Max GPU holds of a kernel (`generators.scratch`), and
# the register file the kernel states.
GROUPS['scratchspace'] = ('tests/intel/test_scratch_space.py -n 4', [
    ('narrow multiplications taken to agree on what is uniform',
     sub(ABSTR, '  if lanes >= wave and len(files) == 2:\n',
         '  if len(files) == 2:\n', 1)),
    ('the first section taken for the kernel',
     sub(SCRATCH, '                for section in gen._sections), '
                  'default=0)\n',
         '                for section in gen._sections[:1]), default=0)\n',
         1)),
    ('the small file for a kernel that fills it with numbers alone',
     sub(SCRATCH, 'SMALL = 0.75\n', 'SMALL = 1.0\n', 1)),
    ('the large file for every kernel',
     sub(SCRATCH, '    if held(gen) <= SMALL * gen._context.target.hw.'
                  'max_reg_per_thread:\n',
         '    if False:\n', 1)),
    ('the file the caller asked for overruled',
     sub(GEN, "    elif grf == 'default' and scratch.serves("
              'self._context.target):\n',
         '    elif scratch.serves(self._context.target):\n', 1)),
    ('the file stated for every target',
     sub(GEN, "    elif grf == 'default' and scratch.serves("
              'self._context.target):\n',
         "    elif grf == 'default':\n", 1)),
    ('the later compiler told as the others are',
     sub(SCRATCH, '    if intel_spmd.has_later_igc() and not '
                  '_at_the_lanes_places(gen):\n', '    if False:\n', 1)),
    ('every compiler left to choose',
     sub(SCRATCH, '    if intel_spmd.has_later_igc() and not '
                  '_at_the_lanes_places(gen):\n',
         '    if not _at_the_lanes_places(gen):\n', 1)),
    ('the later one left to choose for the lanes\' places as well',
     sub(SCRATCH, '    if intel_spmd.has_later_igc() and not '
                  '_at_the_lanes_places(gen):\n',
         '    if intel_spmd.has_later_igc():\n', 1)),
])

# How a kernel with a row of the PVC table is addressed (`PvcRow.lane_bases`).
GROUPS['pvcplaces'] = ('tests/intel/test_pvc_table.py -n 4', [
    ('a row that says nothing of it',
     sub(PVC_TABLE, '    chosen = {**chosen, **_addresses(row, chosen, context)}\n',
         '', 1)),
    ('the caller overruled',
     sub(PVC_TABLE, "    if 'lane_bases' in asked:\n        return {}\n", '',
         1, within='_addresses')),
    ('the register file the caller asked for overruled',
     sub(PVC_TABLE, '                 if option not in asked} if row.lane_bases '
                    'is False else {})\n',
         '                 } if row.lane_bases is False else {})\n', 1)),
    ('an earlier compiler given what was timed under the later one',
     sub(PVC_TABLE, '    if not intel_spmd.has_later_igc():\n        as_timed',
         '    if False:\n        as_timed', 1)),
    ('an earlier compiler left to the option where the row says not',
     sub(PVC_TABLE, 'if row.lane_bases is False else {})\n',
         'if False else {})\n', 1)),
    ('every row taken for one that says not',
     sub(PVC_TABLE, 'if row.lane_bases is False else {})\n',
         'if not row.lane_bases else {})\n', 1)),
    ('the register file stated where the row says not',
     sub(PVC_TABLE, "        as_timed = {'lane_bases': False, 'sycl_grf': "
                    "'auto'}\n",
         "        as_timed = {'lane_bases': False}\n", 1)),
    ('a form that was not timed addressed as the one that was',
     sub(PVC_TABLE, "    return {'lane_bases': bool(row.lane_bases) and form == "
                    'row.form}\n',
         "    return {'lane_bases': bool(row.lane_bases)}\n", 1)),
    ('a column that is no answer',
     sub(PVC_TABLE, "                                                    "
                    "'lane_bases']:\n",
         '                                                    ]:\n', 1)),
])

# The repeated runs of a kernel merged where a thread of the Max GPU holds much
# less of it then (`scratch.merging_pays`, `Generator._merge_to_hold_less`).
GROUPS['holdless'] = ('tests/intel/test_scratch_space.py -n 4', [
    ('small kernels built once more',
     sub(SCRATCH, 'LEAST = 12 * 1024\n', 'LEAST = 0\n', 1)),
    ('merged wherever a thread holds less then',
     sub(SCRATCH, 'MERGED = 0.6\n', 'MERGED = 0.9\n', 1)),
    ('a merged kernel that is slower by it',
     sub(SCRATCH, 'and (merged <= MERGED_MOST or first > SCRATCH))',
         'and True)', 1)),
    ('a kernel no compiler builds left as it is',
     sub(SCRATCH, 'and (merged <= MERGED_MOST or first > SCRATCH))',
         'and merged <= MERGED_MOST)', 1)),
    ('a merged kernel left to IGC 2.42.6 like the largest of the others',
     sub(ABSTR, "  merged = any(s.attr('rolled') for s in "
                "walk_stmts(body))\n",
         '  merged = False\n', 1)),
    ('the runs merged that the caller wants written out',
     sub(GEN, "            and self._context.get_user_options()"
              ".merge_variants == 'auto')\n\n"
              '  def _merge_to_hold_less',
         '            )\n\n  def _merge_to_hold_less', 1)),
    ('a row merged that was timed as it is',
     sub(GEN, '    return (self._may_hold_less and self._pvc_note is '
              'None\n', '    return (self._may_hold_less\n', 1)),
    ('runs looked for in operands as the first build stored them',
     sub(GEN, '    # build stored them its way.\n'
              '    _store_as(self._storage_asked)\n',
         '    # build stored them its way.\n', 1)),
    ('a kernel of which nothing repeats built a second time',
     sub(GEN, '                             max_arity=opts.'
              'merge_max_arity)):\n      return None\n'
              '    other = self._sibling(',
         '                             max_arity=opts.merge_max_arity)):\n'
         '      pass\n    other = self._sibling(', 1)),
    ("the merged build's storage left on the caller's operands",
     sub(GEN, '    _store_as(stored)\n    return False\n',
         '    return False\n', 1)),
    ("the merged build's storage left on the operands in the generated file",
     sub(GEN, '    _store_as(stored)\n    return False\n',
         '    final._restore_storage()\n    return False\n', 1)),
    ("the merged build's names left on the caller's operands",
     sub(GEN, '    final._name_operands(final._descr_list)\n'
              '    _store_as(stored)\n',
         '    _store_as(stored)\n', 1)),
])

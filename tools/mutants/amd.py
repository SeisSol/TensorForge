# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What only AMD's devices have (`tests/amd`)."""

from pathlib import Path

from .edits import sub, subs
from .files import (ABSTR, ASYNCMEM, BATCHLOOP, BUFFERS, BUILD, DEMAND,
                    DPP_BLOCK, EMIT, ENGINES, GEN, HIP, HIP_LEXIC, HIP_WAVE,
                    LOAD, MULTILINEAR, OPTIONS, ORACLE, PIPE, PKG, PTR, ROWS,
                    SYM, TARGET, TENSORS)

GROUPS = {
    'caps': ('tests/amd/test_amd_caps.py', [
        ('gfx900 guard removed (the original bug)',
         sub(PKG / 'caps.py', '    return amdarch(ctx) != 0x900',
             '    return True')),
        ('fmacdpp8 offered below gfx10, where the runtime has none',
         sub(PKG / 'caps.py',
             '    return amdarch(ctx) >= 0x1000\n',
             '    return amdarch(ctx) >= 0x900\n', 1)),
        ('codegen widened past the header (gfx908)',
         sub(PKG / 'caps.py',
             'return arch in (0x90a, 0x940, 0x941, 0x942, 0x950) or arch >= 0x1000',
             'return arch in (0x908, 0x90a, 0x940, 0x941, 0x942, 0x950) or arch >= 0x1000')),
        ('header narrowed, codegen not updated',
         sub(HIP, '#if defined(__gfx90a__) || defined(__gfx940__)',
             '#if defined(__gfx940__)', 1)),
    ]),

    # The boundary between the two spans, which `plan` states once.  Stated
    # twice, it can let the spans overlap, so the first two mutations put the
    # boundary where each half of such a mistake would have it.
    'tiling': ('tests/amd/test_amd_tiling.py', [
        ('the boundary ignores the padding decision',
         sub(PKG / 'tiling.py', '    return ((n // fit.width) * fit.width) if empty in (0, fit.width - 1) else n',
             '    return (n // fit.width) * fit.width')),
        ('over-corrected: the tail dropped entirely',
         sub(PKG / 'tiling.py', '    return ((n // fit.width) * fit.width) if empty in (0, fit.width - 1) else n', '    return n')),
        ('padding policy inverted',
         sub(PKG / 'tiling.py', 'if empty in (0, fit.width - 1) else n',
             'if empty not in (0, fit.width - 1) else n')),
        ('a block of one real column padded anyway',
         sub(PKG / 'tiling.py', 'if empty in (0, fit.width - 1) else n',
             'if empty == 0 else n')),
        ('a scheme that pads its own tail asked for a boundary anyway',
         sub(PKG / 'tiling.py',
             '    if fit.scheme is not Scheme.LANE_BATCHED:\n        return n',
             '    if False:\n        return n')),
        ('the empty span is planned rather than dropped',
         sub(PKG / '__init__.py', '    if edge <= 0:', '    if False:')),
    ]),

    'rowmove': ('tests/amd/test_lane_masks_isa.py', [
        # hipcc shows it in the code, the header's own text without hipcc.
        ('a row of sixteen moves in the lanes that take it alone',
         sub(HIP,
             '    const T moved = permlanex16<true, false>(value, LaneBcst);\n'
             '    return laneIn<OtherRow>() ? moved : value;',
             '    return laneIn<OtherRow>()\n'
             '               ? permlanex16<true, false>(value, LaneBcst)\n'
             '               : value;')),
    ]),

    'catalog': ('tests/amd/test_amd_catalog.py', [
        ('tile claims a transpose that does not exist',
         sub(PKG / 'catalog.py', "'tensorforge::transpose32x32b32'",
             "'tensorforge::transpose4x4b32'")),
        ('the unusable tile force-enabled',
         sub(PKG / 'catalog.py',
             '        return self.transpose is None or self.transpose in DEFINED_TRANSPOSES',
             '        return True')),
        ('scale formula off by one',
         sub(PKG / 'catalog.py',
             'return min(self.blocks, threads // self.n).bit_length() - 1',
             'return min(self.blocks, threads // self.n).bit_length()')),
        ('the fits() check dropped',
         sub(PKG / 'catalog.py',
             '        if not self.fits(threads):\n            return False\n',
             '')),
    ]),

    'relayout': ('tests/amd/test_amd_relayout.py', [
        ('the broadcast layout as first annotated',
         sub(PKG / 'relayout.py',
             '    return RegisterLayout((LaneAxis(step, 1),))\n',
             '    return RegisterLayout((LaneAxis(threads // step, step),))\n', 1,
             within='_broadcast_result')),
        ('movdpp16 claims the wrong period',
         sub(PKG / 'relayout.py',
             '    return RegisterLayout((LaneAxis(max(threads // 16, 1), 16),))',
             '    return RegisterLayout((LaneAxis(16, 1),))')),
        ('the transpose row silently drops to rank 1',
         sub(PKG / 'relayout.py',
             '    return RegisterLayout((LaneAxis(4, 1), LaneAxis(max(threads // 4, 1), 4)))',
             '    return RegisterLayout((LaneAxis(4, 1),))')),
        ('a lossy row claims to be lossless',
         sub(PKG / 'relayout.py',
             "    lossy=True,\n    selects_data=('lane',),",
             "    lossy=False,\n    selects_data=('lane',),")),
        ('the simulator models an unknown dpp control',
         sub(Path('tests/harness/wavesim.py'),
             '        raise NotImplementedError(',
             '        return list(vals)\n        raise NotImplementedError(')),
    ]),

    # The row of the block read once as the wave's, where every
    # multiplication is a whole number of waves, and the element pointers
    # with it; the compile reads the first lane only of its own whole waves.
    'waveuniform': ('tests/amd/test_wave_uniform.py', [
        ('the row read as the wave\'s where multiplications share it',
         sub(GEN, '    return (layout.whole_waves\n',
             '    return ((layout.whole_waves or layout.contiguous)\n', 1)),
        ('a target without readfirstlane asked for it',
         sub(TARGET, "        return self.hw.vendor == 'amd' and self.backend == 'hip'",
             '        return True', 1, within='Target.reads_first_lane')),
        ('the switch ignored',
         sub(GEN, '            and self._context.get_user_options().wave_uniform_rows)',
             '            and True)', 1)),
        ('the row declared behind the arena that addresses by it',
         subs(GEN, ('    self._declare_wave_row(builder)\n', ''),
              ('    return tuple(builder.finish()) + tuple(body)',
               '    self._declare_wave_row(builder)\n'
               '    return tuple(builder.finish()) + tuple(body)'))),
        ('the row declared with the wave\'s lanes',
         sub(GEN, "lexic.first_lane(self._row_source, self._num_threads, 'unsigned')",
             "lexic.first_lane(self._row_source, 64, 'unsigned')", 1)),
        ('the block-wide loader numbering threads by the hardware row',
         sub(GEN, '        lexic.thread_idx_y = lexic.raw_thread_idx_y = MULT_NAME\n',
             '        lexic.thread_idx_y = MULT_NAME\n', 1)),
        ('the element pointers left per lane',
         sub(PTR, '    if not lanes:\n      return address\n',
             '    return address\n', 1)),
        ('the row spelled without its type',
         sub(HIP_LEXIC, "    targs = f'{lanes}, {ctype}' if ctype else f'{lanes}'",
             "    targs = f'{lanes}'", 1)),
        ('the first lane read whatever the wave',
         sub(HIP_WAVE, '  if constexpr (Lanes % WaveSize != 0) {',
             '  if constexpr (false) {', 1)),
        ('gfx10 and later taken for wave64',
         sub(HIP_WAVE, 'inline constexpr int WaveSize = 32;',
             'inline constexpr int WaveSize = 64;', 1)),
        ('a compile for another width let through',
         sub(HIP_WAVE, 'static_assert(__AMDGCN_WAVEFRONT_SIZE == WaveSize,',
             'static_assert(true || __AMDGCN_WAVEFRONT_SIZE == WaveSize,', 1)),
        ('the oracle reading the call as an unknown one',
         sub(ORACLE, '    e = _wave_reads(e)\n', '', 1)),
    ]),

    # The collectives of `hip.h` by the width of the wave.  The tests compile
    # the header for the device and need a HIP installation's headers
    # (`TF_HIP_INCLUDE`); without them they skip, and the group is void.
    'wavewidth': ('tests/amd/test_wave_width.py', [
        ('readlane for 64 lanes whatever the wave',
         sub(HIP, '  } else if constexpr (Block == WaveSize && Subblock == 1) {\n'
                  '    // One lane for the whole wave',
             '  } else if constexpr (Block == 64 && Subblock == 1) {\n'
             '    // One lane for the whole wave', 1)),
        ('readlane for a block narrower than the wave',
         sub(HIP, '  } else if constexpr (Block == WaveSize && Subblock == 1) {\n'
                  '    // One lane for the whole wave',
             '  } else if constexpr (Subblock == 1 && Block >= 32) {\n'
             '    // One lane for the whole wave', 1)),
        ('a broadcast past the wave let through',
         sub(HIP, 'static_assert(Block <= WaveSize, "a broadcast reaches',
             'static_assert(true || Block <= WaveSize, "a broadcast reaches', 1)),
        ('a swap past the wave let through',
         sub(HIP, 'static_assert(Block <= WaveSize, "a swap reaches',
             'static_assert(true || Block <= WaveSize, "a swap reaches', 1)),
        ('the ballot bit counted from threadIdx.x',
         sub(HIP, '  const auto lane = static_cast<unsigned>(__lane_id());',
             '  const auto lane = static_cast<unsigned>(threadIdx.x);', 1)),
        ('the butterfly reached by a boolean too',
         sub(HIP, '    return ballotReduction<Op, Block, Subblock>(value);\n'
                  '  } else {\n',
             '    return ballotReduction<Op, Block, Subblock>(value);\n'
             '  }\n  {\n', 1)),
    ]),

    # The multiplications of a wave driven through the batch loop together
    # where only the caller asks for it.
    'wavegroups': ('tests/amd/test_wave_group_traversal.py', [
        ('the option read and ignored',
         sub(GEN, '    if self._wave_in_step() or (self._num_threads < wave and asked):',
             '    if self._wave_in_step():', 1)),
        ('every shared wave grouped, asked or not',
         sub(GEN, '    asked = self._context.get_user_options().wave_group_traversal\n',
             '    asked = True\n', 1)),
        ('a rotated start grouped as well',
         sub(GEN, '      # stays per row.\n      if start != self._get_2d_block_id():\n        return 1\n',
             '      # stays per row.\n', 1)),
        ('the group asked for by default',
         sub(OPTIONS, "declare('wave_group_traversal',\n        default=False,",
             "declare('wave_group_traversal',\n        default=True,", 1)),
        ('a held back row writing its group\'s element',
         sub(BATCHLOOP, '                    with elementmask.element_mask(active, self._active()), \\\n',
             '                    with elementmask.element_mask(None, None), \\\n', 1)),
        ('the oracle stopped by the schedule fence',
         sub(ORACLE, "        if re.match(r'^__builtin_amdgcn_sched_barrier\\s*\\(', stmt):\n"
                     "            return                      # a fence for the compiler's schedule\n",
             '', 1)),
    ]),

    # Each multiplication's row of a group read as the wave's, with its flag
    # word and its element pointers, and a lane's own picked.
    'grouprows': ('tests/amd/test_wave_uniform_group_rows.py tests/pir/test_pir_rows.py', [
        ('the rows the lanes\' own though asked for',
         sub(GEN, '    if group < 2 or group * self._num_threads != wave:\n'
                  '      return 0\n    return wave',
             '    return 0', 1)),
        ('a stack of elements read per multiplication',
         sub(BATCHLOOP, '        wave = self._wave_rows if self._stack == 1 else 0\n',
             '        wave = self._wave_rows\n', 1)),
        ('the place left unmarked',
         sub(BUILD, "        attrs = ((('escapes', True),) if escapes else ()) + tuple(attrs)\n",
             "        attrs = (('escapes', True),) if escapes else ()\n", 1)),
        ('the loop counted per lane',
         sub(BATCHLOOP, "            start = lexic.first_lane(start, wave, 'unsigned')\n",
             '            pass\n', 1)),
        ('the flag word read per lane',
         sub(BATCHLOOP, '                                             if wave and kind is Effect.READ\n',
             '                                             if False\n', 1)),
        ('the element pointers read per lane',
         sub(PTR, "      per_mult = (owns and getattr(self._context.target.lexic,\n"
                  "                                   'rows_per_mult', False))\n",
             '      per_mult = False\n', 1)),
        ('a copy that keeps the lane\'s place',
         sub(ROWS, '        clone.given(value, mult)\n', '', 1)),
        ('a row through what cannot be computed again copied all the same',
         sub(ROWS, '        if len(clean) != len(reached):\n            continue\n',
             '', 1)),
        ('every lane taking the first multiplication\'s copy',
         sub(ROWS, "                text=pick('{0}', [f'{{{m + 1}}}' for m in range(count)]),\n",
             "                text='{1}',\n", 1)),
        ('what a row reads copied again for each binding',
         sub(ROWS, '                todo = [x for x in reads + [s]\n'
                   '                        if x.target[0].id not in clone.mapping]\n',
             '                todo = reads + [s]\n', 1)),
        ('the first multiplication\'s row left at its place',
         sub(PIPE, "        for name, fn in (('rows-fold', folded), ('rows-dce', dce)):\n",
             "        for name, fn in (('rows-dce', dce),):\n", 1)),
        ('the lane\'s element left behind',
         sub(PIPE, "        for name, fn in (('rows-fold', folded), ('rows-dce', dce)):\n",
             "        for name, fn in (('rows-fold', folded),):\n", 1)),
        ('the oracle taking a lane\'s own copy',
         sub(ORACLE, '        run = self.lockstep\n        if run is None:\n',
             '        run = self.lockstep\n        if True:\n', 1,
             within='Interp._wave_uniform')),
        ('the oracle picking the first value',
         sub(ORACLE, '    return values[int(mult)]\n', '    return values[0]\n', 1)),
        ('the header picking the value after',
         sub(HIP_WAVE, '((out = (mult == ++g) ? static_cast<T>(rest) : out), ...);',
             '((out = (mult == g++) ? static_cast<T>(rest) : out), ...);', 1)),
        ('a pick of any length',
         sub(HIP_WAVE, 'static_assert(sizeof...(rest) + 1 == G, "one value per multiplication");',
             'static_assert(true, "one value per multiplication");', 1)),
        ('the pick spelled for two',
         sub(HIP_LEXIC, "return f'tensorforge::pick<{len(values)}>(",
             "return f'tensorforge::pick<2>(", 1)),
        ('the rows read per multiplication by default',
         sub(OPTIONS, "declare('wave_uniform_group_rows',\n        default=False,",
             "declare('wave_uniform_group_rows',\n        default=True,", 1)),
    ]),

    'reachability': ('tests/amd/test_amd_reachability.py', [
        ('an unreachable function added',
         lambda: (PKG / 'arch.py',
                  (PKG / 'arch.py').read_text() + '\n\ndef orphan(x):\n    return x + 1\n')),
        ('a name defined in two modules',
         lambda: (PKG / 'caps.py',
                  (PKG / 'caps.py').read_text() + '\n\ndef rdna(ctx):\n    return True\n')),
        ('an empty stub added',
         lambda: (PKG / 'codegen.py',
                  (PKG / 'codegen.py').read_text() + '\n\ndef hook(writer):\n    pass\n')),
    ]),

    # gfx1250's copy into the LDS: through its engine where it exists, each
    # wait counted on asynccnt, and the interpreter's model of it.
    'asynclds': ('tests/amd/test_async_lds.py', [
        ("gfx1250's copies taken for the LDS-DMA",
         sub(ENGINES, "        return 'async_lds' if target.async_lds() else 'lds_dma'\n",
             "        return 'lds_dma'\n", 1)),
        ('a wait on asynccnt counting what another counter counts',
         sub(ASYNCMEM, '    pinned = sum(1 for u in after if u.pinned and u.waited == counter)\n',
             '    pinned = sum(1 for u in after if u.pinned)\n', 1)),
        ("gfx1250's copy sized as the LDS-DMA's",
         sub(TARGET, '            if self.async_lds():\n                return (1, 4, 8, 16)\n',
             '', 1)),
        ('a multiplication of whole waves asked of the copy',
         sub(TARGET, '        if self.async_lds():\n            return elem_bytes in (4, 8)\n',
             '', 1)),
        ('loads into registers counted with the copies',
         sub(TARGET, "        return self.hw.vendor == 'amd' and engine != 'async_lds'\n",
             "        return self.hw.vendor == 'amd'\n", 1)),
        ('the copy spelled as the LDS-DMA',
         sub(HIP_LEXIC, "    if engine == 'async_lds':\n      return _async_to_lds(dst, src, nbytes)\n",
             '', 1)),
        ('eight bytes moved as a long',
         sub(HIP_LEXIC, "_ASYNC_LDS_ELEMENT = {1: 'char', 4: 'int', 8: 'tensorforge::VectorT<int, 2>',\n",
             "_ASYNC_LDS_ELEMENT = {1: 'char', 4: 'int', 8: 'long',\n", 1)),
        ('the emitter not saying which engine a copy is',
         sub(EMIT, "                    self._copy_bytes(s), zfill * elem,\n"
                   "                    engine=s.attr('engine'), **fills)\n",
             "                    self._copy_bytes(s), zfill * elem, **fills)\n", 1)),
        ('the interpreter landing every copy at any wait',
         sub(ORACLE, '        return int(cls._WAIT_ASYNC.match(stmt).group(1))\n',
             '        return 0\n', 1)),
        ('the interpreter landing a copy as it is issued',
         sub(ORACLE, "            tracker.dma = ('async', self.lane // Races.ASYNC_WAVE)\n",
             '            tracker.dma = None\n', 1)),
        ('the interpreter writing a copy where its source is',
         sub(ORACLE, "        base = dst + int(self.ev(am.group('di')))\n",
             "        base = dst + int(self.ev(am.group('si')))\n", 1)),
        ('no fence ahead of the copy',
         sub(HIP_LEXIC, "  return (f'{COMPILER_FENCE}\\n'\n", "  return (''\n", 1)),
        ('no fence behind the wait',
         sub(ENGINES, "        return Lowered((f'__builtin_amdgcn_s_wait_asynccnt({count});',\n"
                      '                        COMPILER_FENCE))\n',
             "        return Lowered((f'__builtin_amdgcn_s_wait_asynccnt({count});',))\n", 1)),
        ('the interpreter not knowing the fence',
         sub(ORACLE, "    r'|__atomic_signal_fence'\n", '', 1)),
    ]),

    # AMD's buffer engine: what it takes, where the resource goes, and the
    # guard in the offset.
    'buffers': ('tests/amd/test_buffer_transfers.py', [
        ('a binding the wave does not hold alike taken',
         sub(BUFFERS, '    if threads is not None and threads >= wave and threads % wave == 0:\n',
             '    if True:\n', 1)),
        ('a binding taken at the level its declaration states',
         sub(BUFFERS, '        for y in self._reads(x):\n',
             '        for y in ():\n', 1)),
        ('a hint dropped from an access through the engine',
         sub(EMIT, '        nontemporal = (not atomic\n'
                   '                       and bool(self._cache_policy(s, datatype, length)))\n',
             '        nontemporal = False\n', 1)),
        ('a hint on an atomic add through the engine',
         sub(EMIT, '        nontemporal = (not atomic\n'
                   '                       and bool(self._cache_policy(s, datatype, length)))\n',
             '        nontemporal = bool(self._cache_policy(s, datatype, length))\n', 1)),
        ('the L1 bypass refused through the engine',
         sub(ENGINES, "        'cg', 'bypass', 'normal', ('scalar', 'vector', 'cp_async', 'buffer'),\n",
             "        'cg', 'bypass', 'normal', ('scalar', 'vector', 'cp_async'),\n", 1)),
        ('a load with a value of its own under its guard taken',
         sub(BUFFERS, "REFUSED = ('other', 'valid', 'head', 'volatile')\n",
             "REFUSED = ('valid', 'head', 'volatile')\n", 1)),
        ('an atomic add taken where the target has none',
         sub(BUFFERS, '    if atomic and (elem not in adds or (length or 1) != 1):\n',
             '    if atomic and (length or 1) != 1:\n', 1)),
        ('a wide atomic add taken',
         sub(BUFFERS, '    if atomic and (elem not in adds or (length or 1) != 1):\n',
             '    if atomic and elem not in adds:\n', 1)),
        ('a double added where a float is',
         sub(BUFFERS, "        Datatype.F64: 'flat-buffer-global-fadd-f64-inst'}\n",
             "        Datatype.F64: 'atomic-fadd-rtn-insts'}\n", 1)),
        ('an atomic add through the engine written as a store',
         sub(HIP_LEXIC, """{"bufferAdd" if atomic else "bufferStore"}""", 'bufferStore', 1)),
        ('an add through a resource run as a store by the oracle',
         sub(ORACLE, "        add = bs.group('op') == 'Add'\n", '        add = False\n', 1)),
        ('a wide load checked as a whole by the oracle',
         sub(ORACLE, '              if resource.inside(at + k, int(size), keep) else 0.0\n',
             '              if resource.inside(at + int(count) - 1, int(size), keep) else 0.0\n', 1)),
        ('an operand passed by value taken',
         sub(BUFFERS, '            or _by_value(s.accesses[0].base)):\n',
             '            or False):\n', 1)),
        ('an access through the symbol left global',
         sub(BUFFERS, "        base = (named or {}).get(getattr(base, 'name', None))\n",
             '        base = None\n', 1, within='buffer_base')),
        ('a name declared in a region taken as declared behind it',
         sub(BUFFERS, '        named = dict(named)\n        out = []\n',
             '        out = []\n', 1)),
        ('the resources at the top of the body',
         sub(BUFFERS, '            out.extend(behind(s.target))\n',
             '            pass\n', 1)),
        ('a resource sized in elements',
         sub(BUFFERS, '                         args=(base, base.type.volume * base.type.elem.size()),\n',
             '                         args=(base, base.type.volume),\n', 1)),
        ('a guarded store through the engine under a branch as well',
         sub(EMIT, '                    and not _folds_predicate(s) and not _through_buffer(s)):\n',
             '                    and not _folds_predicate(s)):\n', 1)),
        ('a guarded load through the engine selected as well',
         sub(EMIT, '        if (s.predicate is not None and _folds_predicate(s)\n'
                   '                and not _through_buffer(s)):\n',
             '        if (s.predicate is not None and _folds_predicate(s)):\n', 1)),
        ('the guard dropped from an access through the engine',
         sub(EMIT, '        keep = None if s.predicate is None else self.operand(s.predicate)\n'
                   '        text = None\n',
             '        keep = None\n        text = None\n', 1)),
        ('a vector through the engine spelled as one element',
         sub(HIP_LEXIC, "  return elem if length == 1 else f'{elem}, {length}'\n",
             '  return elem\n', 1)),
        ('the engine whatever the option',
         sub(ABSTR, '    if options.buffer_transfers and context.target.buffer_resources():\n',
             '    if context.target.buffer_resources():\n', 1)),
        ('buffer resources on every target',
         sub(TARGET, "        return self.backend == 'hip' and self.hw.vendor == 'amd'\n\n"
                     '    def native_atomic(',
             '        return True\n\n    def native_atomic(', 1)),
        ('a guard that keeps every lane',
         sub(HIP, '         (keep ? 0u : BufferOutOfRange);\n',
             '         0u;\n', 1)),
        ('the words of a load converted rather than reinterpreted',
         sub(HIP, '    return __builtin_bit_cast(\n'
                  '        V, __builtin_amdgcn_raw_buffer_load_b32(resource, offset, 0, Policy));\n',
             '    return static_cast<V>(\n'
             '        __builtin_amdgcn_raw_buffer_load_b32(resource, offset, 0, Policy));\n', 1)),
        ('a hint the buffer instruction does not carry',
         sub(HIP, '    !Nontemporal ? 0 : (Store',
             '    true ? 0 : (Store', 1)),
        ('a gfx11 store that asks for what a load does',
         sub(HIP, 'constexpr std::int32_t NontemporalStore = 7;',
             'constexpr std::int32_t NontemporalStore = 6;', 1)),
        ('an atomic add seen by its work-group alone',
         sub(HIP, '  constexpr std::int32_t Policy = 2 << 3;\n',
             '  constexpr std::int32_t Policy = 0;\n', 1)),
        ('gfx11 resources without the raw range check',
         sub(HIP, '#elif defined(__GFX11__)\n  constexpr std::int32_t Flags = 0x31004000;\n',
             '#elif defined(__GFX11__)\n  constexpr std::int32_t Flags = 0x01004000;\n', 1)),
    ]),

    # gfx1250's tensor data mover: the engine and its counter, the copy by
    # the first wave, its descriptor's words, its waits, and the
    # interpreter's model of it.
    'tdm': ('tests/amd/test_tdm.py tests/pir/test_pir_engines.py', [
        ('the tiles counted on asynccnt',
         sub(ENGINES, "                   waited_on='tensorcnt', one_to_one=True),\n",
             "                   waited_on='asynccnt', one_to_one=True),\n", 1)),
        ('a tile under its first wave left out of the count behind a wait',
         sub(ASYNCMEM, "    if s.attr('leader') is True and s.attr('engine') == 'tdm':\n"
                       '        return True\n',
             "    if s.attr('leader') is True and s.attr('engine') == 'tdm':\n"
             '        return False\n', 1)),
        ('the copy issued by every wave',
         sub(BUILD, '                      pure=False, movable=True, predicate=lead,\n',
             '                      pure=False, movable=True, predicate=None,\n', 1)),
        ('lanes of no whole number of waves taken',
         sub(ENGINES, '    if threads % wave:\n'
                      "        return f'{threads} lanes are no whole number",
             '    if False:\n'
             "        return f'{threads} lanes are no whole number", 1)),
        ('a guard the lanes do not share taken',
         sub(ENGINES, '    if level < team:\n', '    if False:\n', 1)),
        ('a predicate of another wave taken for the first',
         sub(ENGINES, '            and _lane_terms(d.args[0], defs) == 1 and d.args[1] == wave):\n',
             '            and _lane_terms(d.args[0], defs) == 1):\n', 1)),
        ('the tensor data mover on every AMD part',
         sub(TARGET, '        return (self.backend == \'hip\' and self.hw.vendor == \'amd\'\n'
                     '                and str(self.hw.model) in AMD_TENSOR_DATA_MOVER)\n',
             '        return (self.backend == \'hip\' and self.hw.vendor == \'amd\')\n', 1)),
        ('the tile without the option',
         sub(LOAD, "    if not getattr(self._context.get_user_options(), 'amd_tensor_copies',\n"
                   '                   False):\n      return False\n',
             '', 1)),
        ('no descriptor ahead of the copy',
         sub(TENSORS, '                out.append(made)\n', '', 1)),
        ('the waits dropped where the copies a lane are loads',
         sub(EMIT, '        if (op == Op.WAIT_COUNTER and s.args and self._async_lex is None\n'
                   "                and s.attr('engine') not in ('tdm',) + engines.REDUCE_ENGINES\n"
                   '                and retires(s)):\n',
             '        if (op == Op.WAIT_COUNTER and s.args and self._async_lex is None\n'
             '                and retires(s)):\n', 1)),
        ('a drain that leaves the tiles in flight',
         sub(EMIT, "            if cls == 'all' and self._tensor_copies:\n",
             '            if False:\n', 1)),
        ('no fence behind the wait',
         sub(ENGINES, "        if counter == 'tensorcnt':\n            lines += (TENSOR_FENCE,)\n",
             '', 1)),
        ('the tile\'s extents swapped in the descriptor',
         sub(HIP, '       (rows >> 16) | ((cols & 0xFFFFu) << 16), rows & 0xFFFFu,\n',
             '       (rows >> 16) | ((cols & 0xFFFFu) << 16), cols & 0xFFFFu,\n', 1)),
        ('the descriptor of another type',
         sub(HIP, '       (static_cast<std::uint32_t>(global >> 32) & 0x1FFFFFFu) | (2u << 30)},\n',
             '       (static_cast<std::uint32_t>(global >> 32) & 0x1FFFFFFu) | (1u << 30)},\n', 1)),
        ('the high bits of the pitch dropped',
         sub(HIP, '       static_cast<std::uint32_t>(pitch >> 32) & 0xFFFFu, 0u}};\n',
             '       0u, 0u}};\n', 1)),
        ('the interpreter copying the tile for every lane',
         sub(ORACLE, '            if first != self.lane:\n                return\n',
             '', 1)),
        ('the interpreter landing a tile as it is issued',
         sub(ORACLE, "            tracker.dma = ('tensor', wave)\n",
             '            tracker.dma = None\n', 1)),
        ('the interpreter reading the rows a row apart',
         sub(ORACLE, '        values = [tile.src[r * tile.pitch + c]\n',
             '        values = [tile.src[r * tile.cols + c]\n', 1)),
        ('the interpreter landing every tile at any wait',
         sub(ORACLE, '        return int(cls._WAIT_TENSOR.match(stmt).group(1))\n',
             '        return 0\n', 1)),
        ('copies for the lanes of two teams taken',
         sub(EMIT, '        if len(teams) > 1:\n', '        if False:\n', 1)),
    ]),

    # The buffer engine's LDS form: an LDS-DMA copy through its source's
    # resource, the copies it leaves alone, and the interpreter's model.
    'buflds': ('tests/amd/test_buffer_lds.py', [
        ('a copy through the symbol left global',
         sub(BUFFERS, "        base = (named or {}).get(getattr(base, 'name', None))\n",
             '        base = None\n', 1, within='_copy_base')),
        ('a predicated copy taken, whose held-off lanes write zero',
         sub(BUFFERS, '            or s.regions or s.predicate is not None or s.attr(\'zfill\')):\n',
             '            or s.regions or s.attr(\'zfill\')):\n', 1)),
        ('a copy of another width taken',
         sub(BUFFERS, "    if s.attr('width') not in LDS_WIDTHS or s.attr('elems', 1) != 1:\n",
             '    if False:\n', 1)),
        ('a copy of another engine taken',
         sub(BUFFERS, "    if (s.attr('engine') != 'lds_dma' or s.attr('form') is not None\n",
             "    if (s.attr('form') is not None\n", 1)),
        ('the copy turned into the engine\'s load',
         sub(BUFFERS, '                if base is not None and s.op == Op.COPY_ASYNC:\n',
             '                if False:\n', 1)),
        ('the copy written through the global pointer',
         sub(EMIT, "            if self._async_lex is not None and s.attr('form') == 'buffer':\n",
             '            if False:\n', 1)),
        ('every lane reading the resource\'s first element',
         sub(HIP_LEXIC, "            f'{lds}, {index});')\n",
             "            f'{lds}, 0);')\n", 1)),
        ('the verifier taking a predicated copy through a resource',
         sub(BUFFERS, '        if s.predicate is not None:\n'
                      "            diag.append(f'{s.op}: a predicated copy through a resource, whose '\n",
             '        if False:\n'
             "            diag.append(f'{s.op}: a predicated copy through a resource, whose '\n", 1)),
        ('the interpreter reading past the resource',
         sub(ORACLE, '              if resource.inside(at + k, int(size), keep) else 0.0\n',
             '              if True else 0.0\n', 1)),
        ('the interpreter writing past the resource or a guard',
         sub(ORACLE, '            if resource.inside(k, size, keep):\n',
             '            if True:\n', 1)),
        ('the interpreter writing each lane at its own address',
         sub(ORACLE, "        base = base + int(first.ev(bl.group('di')))\n",
             "        base = base + int(self.ev(bl.group('di'))) - self.lane % Races.DMA_WAVE\n", 1)),
        ('the interpreter landing the copy as it is issued',
         subs(ORACLE, ("        value = _buffer_load(1, size, resource, self.ev(bl.group('index')))\n"
                       '        tracker = self.mem.tracker\n'
                       '        if tracker is not None:\n'
                       '            tracker.dma = wave\n',
                       "        value = _buffer_load(1, size, resource, self.ev(bl.group('index')))\n"
                       '        tracker = self.mem.tracker\n'
                       '        if tracker is not None:\n'
                       '            tracker.dma = None\n'))),
    ]),

    # The wait a block of assembly owes the matrix instruction whose result it
    # reads, which hipcc keeps for the instructions it sees.
    'matrixresults': ('tests/amd/test_dpp_block.py '
                      'tests/amd/test_amd_fused_transpose_isa.py', [
        ('a block waiting as behind any other instruction',
         sub(DPP_BLOCK, '    return max([WAIT_STATES] + [results.get(_place(v), 0)\n'
                        '                                for stmt in run for v in stmt.args])\n',
             '    return WAIT_STATES\n', 1)),
        ('an element of a result not taken for it',
         sub(DPP_BLOCK, '    moves = {Op.EXTRACT, Op.SLICE, Op.INSERT, Op.PACK, Op.SPLIT}\n',
             '    moves = {Op.SLICE, Op.INSERT, Op.PACK, Op.SPLIT}\n', 1)),
        ('a vector of results not taken for one',
         sub(DPP_BLOCK, '    moves = {Op.EXTRACT, Op.SLICE, Op.INSERT, Op.PACK, Op.SPLIT}\n',
             '    moves = {Op.EXTRACT, Op.SLICE, Op.INSERT, Op.SPLIT}\n', 1)),
        ('a result put into registers forgotten there',
         sub(DPP_BLOCK, '                into, states = s.args[:1], owed(s.args[1:2])\n',
             '                into, states = s.args[:1], 0\n', 1)),
        ('the registers read once, ahead of the store',
         sub(DPP_BLOCK, '                    held[_place(v)] = states\n'
                        '                    changed = True\n',
             '                    held[_place(v)] = states\n', 1)),
        ('what a loop hands on not followed',
         sub(DPP_BLOCK, '                states = owed(handed)\n',
             '                states = 0\n', 1)),
        ('gfx90a taken to wait by itself',
         sub(DPP_BLOCK, "INTERLOCKED = ('gfx942',)\n",
             "INTERLOCKED = ('gfx90a', 'gfx942')\n", 1)),
        ('an MI300A made to wait twice',
         sub(DPP_BLOCK, "INTERLOCKED = ('gfx942',)\n",
             'INTERLOCKED = ()\n', 1)),
        ('a wide tile taken for a narrow one',
         sub(DPP_BLOCK, "    return RESULT_STATES[int(found.group(2)), found.group(1) == 'f64']\n",
             "    return RESULT_STATES[4, found.group(1) == 'f64']\n", 1)),
        ('the exchange waiting as behind any other instruction',
         sub(HIP, '  asm(MFMAWAIT\n', '  asm(DPPWAIT\n', 1)),
        ('the exchange a state short',
         sub(HIP, '#define MFMAWAIT "s_nop 3\\n\\t"\n',
             '#define MFMAWAIT "s_nop 2\\n\\t"\n', 1)),
    ]),

    # The stacked emulated table (`stacked.EMULATED_TILES`): the 32-wide
    # tiles' own M order of D, gfx950's two quads a lane, their `__bf16`
    # vectors, the asked tile, the padded ninth column.
    'bf16tiles': ('tests/amd/test_amd_stacked.py -k tile', [
        ("the 32-wide tile's lanes read in the F32 tile's M order",
         sub(PKG / 'stacked.py',
             '    if stacking(op) == TABLE:\n        if H != 1:\n',
             '    if False:\n        if H != 1:\n', 1)),
        ("a gfx950 lane's second quad of steps at its first's",
         sub(PKG / 'stacked.py',
             '    bases = [run * share * (i // run) for i in range(vector)]\n',
             '    bases = [0 for i in range(vector)]\n', 1)),
        ("the host-split operator's second quad read where the first is",
         sub(PKG / 'stacked.py',
             '        first = r0 // QUAD + share * g\n',
             '        first = r0 // QUAD\n', 1)),
        ('eight steps split as four',
         sub(PKG / 'stacked.py',
             '        writer.call_stmt(BF16_SPLITTERS[vector], *out, *values,\n',
             '        writer.call_stmt(BF16_SPLITTERS[QUAD], *out, *values,\n', 1)),
        ("gfx950's vectors in the generic name, which HIP does not know",
         sub(HIP_LEXIC, "HIP_TYPE_NAMES = {'bfloat16': '__bf16'}\n",
             'HIP_TYPE_NAMES = {}\n', 1)),
        ('the asked tile at any lanes',
         sub(PKG / 'stacked.py',
             '                      and o.n == threads and o.available_for(accumulator, ctx)),\n',
             '                      and o.available_for(accumulator, ctx)),\n', 1)),
        ("the 32-wide tile's ninth column never padded",
         sub(PKG / 'stacked.py',
             '        if (padded(ctx) and (quarters(op, shape.threads) > 1 or width > 4)\n',
             '        if (padded(ctx) and quarters(op, shape.threads) > 1\n', 1)),
        ("gfx950's operands as short vectors",
         sub(PKG / 'catalog.py',
             "BF16_REGISTER_FEATURES = frozenset({'gfx950-insts', 'wmma-n16-insts'})\n",
             "BF16_REGISTER_FEATURES = frozenset({'wmma-n16-insts'})\n", 1)),
    ]),
}

#: The host oracle's models of what an AMD build's products take
#: (`kernel_eval`): the wave's matrix instructions with their modifiers, the
#: tile exchanges, the row share, the swaps and masked merges, the BF16 split
#: and packing, and the reads of a lane that takes no part.
GROUPS['amdoracle'] = ('tests/amd/test_amd_oracle.py -n 4', [
    ('a pair started at zero held as one number',
     sub(ORACLE, "                init = zero.group('type') + '{}'\n",
         "                init = '0.0'\n", 1)),
    ('a shuffle past the lanes of its wave',
     sub(ORACLE, "        if block > self.wave:\n"
                 "            raise Abort(f'{what}<{block}> over a wave of ",
         "        if False:\n"
         "            raise Abort(f'{what}<{block}> over a wave of ", 1)),
    ('a scalar in front of a pair repeating it',
     sub(ORACLE, '    def __rmul__(self, o): return Vec(o * a for a in self)\n',
         '    def __rmul__(self, o): return Vec(o * self[0] for a in self)\n',
         1)),
    ('a WMMA that negates its C computed as if it did not',
     sub(ORACLE, "        if any(args[i] not in ('0', 'false') "
                 "for i in (0, 2, 4, 6, 7)):\n",
         "        if any(args[i] not in ('0', 'false') "
         "for i in (0, 2, 6, 7)):\n", 1)),
    ('a matrix instruction reading one block\'s A whatever CBSZ says',
     sub(ORACLE, '            source = (block >> cbsz << cbsz) + abid\n',
         '            source = block\n', 1)),
    ('CBSZ and ABID by the lanes, as the guide\'s formula has them',
     sub(ORACLE, '                a = layouts.position(op, \'A\', row, k, source)\n',
         '                a = layouts.position(op, \'A\', row, k, block)\n'
         '                size = op.wave >> cbsz\n'
         '                a = (a[0], a[1] % size + size * abid)\n', 1)),
    ('BLGP ignored',
     sub(ORACLE, '                sums.append((a, (b_slot, _BLGP[blgp](b_lane))))\n',
         '                sums.append((a, (b_slot, b_lane)))\n', 1)),
    ('two entries of the BLGP table exchanged',
     sub(ORACLE, 'lambda l: l % 16, lambda l: l % 16 + 16,\n',
         'lambda l: l % 16 + 16, lambda l: l % 16,\n', 1)),
    ('the accumulator left out of the sum',
     sub(ORACLE, '                for total, products in zip(start, terms[lane]):\n',
         '                for total, products in zip([0.0] * len(start),\n'
         '                                           terms[lane]):\n', 1)),
    ('a derived layout used without a word',
     sub(ORACLE, '    if not layouts.established(op):\n        stated = ',
         '    if False:\n        stated = ', 1)),
    ('a WMMA run by a part of the wave',
     sub(ORACLE, '            if op.call is not catalog.Call.MFMA and len(held) != op.wave:\n',
         '            if False:\n', 1)),
    ('a number no BF16 holds handed to a BF16 instruction',
     sub(ORACLE, '    if narrow is not None and any(narrow(v) != v for v in out):\n',
         '    if False:\n', 1)),
    ('a transpose of the lanes only within the quad',
     sub(ORACLE, '    return l % 4, (l & ~3) + r\n',
         '    return l % 4, r\n', 1)),
    ('the 16x4 transpose by quads of lanes',
     sub(ORACLE, '        l % 16 // 4, (l & ~15) + 4 * r + l % 4)),\n',
         '        l % 4, (l & ~15) + 4 * r + l % 16 // 4)),\n', 1)),
    ('a tile exchange reading what it has already written',
     sub(ORACLE, '            lock.wave_cache[(\'tile\', stmt)] = held\n',
         '', 1)),
    ('a rotation of the row the other way',
     sub(ORACLE, '        return lambda l: (l & ~15) + (l - (ctrl & 15)) % 16\n',
         '        return lambda l: (l & ~15) + (l + (ctrl & 15)) % 16\n', 1)),
    ('a merge\'s banks counted over the wave',
     sub(ORACLE, '            rows >> l // 16 & banks >> l % 16 // 4 & 1))\n',
         '            rows >> l // 16 & banks >> l // 4 & 1))\n', 1)),
    ('a merge\'s rows counted over the block',
     sub(ORACLE, '        lane = self.lane % self.wave\n',
         '        lane = self.lane\n', 1)),
    ('a merge keeping what it should replace',
     sub(ORACLE, '        if not merge.taken(lane):\n',
         '        if merge.taken(lane):\n', 1)),
    ('a swap within quarters',
     sub(ORACLE, 'self._moved(name, self.lane ^ int(block) // 2)\n',
         'self._moved(name, self.lane ^ int(block) // 4)\n', 1)),
    ('a move that knows its own multiplication only',
     sub(ORACLE, "                                                for it in lock.current}\n"
                 "        if lane not in lanes:\n",
         "                                                for it in self.peers}\n"
         "        if lane not in lanes:\n", 1)),
    ('a broadcast that knows its own multiplication only',
     sub(ORACLE, "        me = self.lane\n        return self._moved(name, me "
                 "// block * block\n",
         "        me = self.env['threadIdx'].x\n"
         "        return self._moved(name, self.lane - me "
         "+ me // block * block\n", 1)),
    ('a gather of a selection taken for a name',
     sub(ORACLE, "        if re.fullmatch(r'\\w+', text):\n",
         "        if gathered is not None or re.fullmatch(r'\\w+', text):\n",
         1)),
    ('a gather that counts from the multiplication\'s first lane',
     sub(ORACLE, '                           self.lane // block * block + int(lane) % block)\n',
         "                           self.lane - self.env['threadIdx'].x + int(lane) % block)\n", 1)),
    ('a shuffle from a lane held off taken for a value',
     sub(ORACLE, "                                                for it in lock.current}\n"
                 "        if lane not in lanes:\n",
         "                                                for it in lock.interps}\n"
         "        if lane not in lanes:\n", 1)),
    ('a multiply-add over more lanes than the multiplication starts with',
     sub(ORACLE, "                if (self.lane - self.env['threadIdx'].x) % step:\n",
         '                if False:\n', 1)),
    ('the terms of a BF16 split in the other order',
     sub(ORACLE, '            for name, term in zip(args[:3], zip(*split)):\n',
         '            for name, term in zip(args[2::-1], zip(*split)):\n', 1)),
    ('floats packed as they are instead of their upper halves',
     sub(ORACLE, '    out = Vec(_bf16(v) for quad in quads for v in quad)\n',
         '    out = Vec(v for quad in quads for v in quad)\n', 1)),
    ('a vector packed of fewer terms than it has',
     sub(ORACLE, '    if len(out) != count:\n', '    if False:\n', 1)),
    ('an operand held twice read once, whatever the other copy is',
     sub(ORACLE, '                if one != other and (one == one or other == other):\n',
         '                if False:\n', 1)),
    ('a population count without the sign bit',
     sub(ORACLE, '(int(word) & 0xffffffff).bit_count()',
         '(int(word) & 0x7fffffff).bit_count()', 1)),
])

#: Where an MFMA of gfx950's holds its elements, by the formulas of AMD's
#: guide (`amd.layouts._formula`), which are held against its calculator.
GROUPS['amdformula'] = ('tests/amd/test_amd_layouts.py -n 4', [
    ('K spread over the lanes past eight bytes a lane, as derived before',
     sub(PKG / 'layouts.py', '                      DOCUMENTED_BITS.get(op.builtin), _formula(op),\n',
         '                      DOCUMENTED_BITS.get(op.builtin),\n', 1)),
    ('K in the lanes first',
     sub(PKG / 'layouts.py',
         '                bits(op.k, (held, -1), (op.k // held, extent * op.blocks)))\n',
         '                bits(op.k, (op.k // held, extent * op.blocks), (held, -1)))\n', 1)),
    ('one row of D a lane in F32 as in F64',
     sub(PKG / 'layouts.py', '    H = 1 if op.d.dtype.size() == 8 else 4\n',
         '    H = 1\n', 1)),
    ('the row groups of D ahead of the lanes',
     sub(PKG / 'layouts.py', '            bits(op.m, (H, -1), (M_I, op.n), (G, -H)),\n',
         '            bits(op.m, (H, -1), (G, -H), (M_I, op.n)),\n', 1)),
    ('the guide\'s rows called derived',
     sub(PKG / 'layouts.py', '        return Provenance.FORMULA\n',
         '        return Provenance.DERIVED\n', 1)),
    ('a derived row called AMD\'s',
     sub(PKG / 'layouts.py', '        return None\n    return Provenance.DERIVED\n',
         '        return None\n    return Provenance.FORMULA\n', 1)),
])

#: What the hardware table says an AMD part has.
GROUPS['amdtable'] = ('tests/amd/test_amd_caps.py -n 4', [
    ('the cache beside gfx1250\'s LDS given to a block as well',
     sub(Path('src/tensorforge/common/vm/hw_descr_db.yml'),
         '  max_local_mem_size_per_block: 320kB\n',
         '  max_local_mem_size_per_block: 384kB\n', 1)),
])

#: That a matrix instruction's wave runs in step (`amd.convergence`), and the
#: oracle's refusal of one part of whose wave a condition holds off
#: (`Lockstep.outside`).
GROUPS['amdinstep'] = (
    'tests/amd/test_amd_wave_in_step.py tests/amd/test_amd_oracle.py -n 4', [
    ('a matrix instruction asking nothing of its wave',
     sub(PKG / '__init__.py',
         '    if strategy is not Strategy.MATRIX or shape.threads >= wave_size(ctx):\n',
         '    if True:\n', 1)),
    ('asking only where the wave reads one operand together, as before',
     sub(PKG / '__init__.py',
         '    if strategy is not Strategy.MATRIX or shape.threads >= wave_size(ctx):\n',
         '    if strategy is not Strategy.MATRIX or wave_mults(\n'
         '            shape.threads, shape.a_uniform) == 1:\n', 1)),
    ('the wave of CDNA taken for every target\'s',
     sub(PKG / '__init__.py',
         '    if strategy is not Strategy.MATRIX or shape.threads >= wave_size(ctx):\n',
         '    if strategy is not Strategy.MATRIX or shape.threads >= '
         '_MFMA_WAVE:\n', 1)),
    ('a multiplication that fills the wave asking as well',
     sub(PKG / '__init__.py',
         '    if strategy is not Strategy.MATRIX or shape.threads >= wave_size(ctx):\n',
         '    if strategy is not Strategy.MATRIX or shape.threads > '
         'wave_size(ctx):\n', 1)),
    ('a product the nest computes asking as well',
     sub(PKG / '__init__.py',
         '    if not (shape.b_readable or shape.a_uniform):\n',
         '    if False:\n', 1)),
    ('an operand no lane can read by the contraction not told of',
     sub(MULTILINEAR, '                            b_readable=(len(self._ops) < 2 or\n'
                      '                                        self._lane_readable_by_reduction(1)))\n',
         '                            b_readable=True)\n', 1)),
    ('the lanes that skip a condition not held off',
     sub(ORACLE, '                arms = [(node[2], taken, outside.union(\n'
                 '                    it.lane for it in other))]\n',
         '                arms = [(node[2], taken, outside)]\n', 1)),
    ('the lanes that meet a condition not held off its other arm',
     sub(ORACLE, '                    arms.append((node[3], other, outside.union(\n'
                 '                        it.lane for it in taken)))\n',
         '                    arms.append((node[3], other, outside))\n', 1)),
    ('an outer condition forgotten inside an inner one',
     sub(ORACLE, '                arms = [(node[2], taken, outside.union(\n'
                 '                    it.lane for it in other))]\n',
         '                arms = [(node[2], taken, frozenset(\n'
         '                    it.lane for it in other))]\n', 1)),
    ('lanes done with an inner loop taken for gone',
     sub(ORACLE, '                    if looped and len(active) < len(lanes):\n',
         '                    if False:\n', 1)),
    ('lanes that have left the loop over the elements taken for held off',
     sub(ORACLE, '                    if looped and len(active) < len(lanes):\n',
         '                    if len(active) < len(lanes):\n', 1)),
    ('a lane of another wave taken for one of the instruction\'s',
     sub(ORACLE, '            off = sorted(l for l in lock.outside '
                 'if l // op.wave == wave)\n',
         '            off = sorted(lock.outside)\n', 1)),
])

# gfx125x's own WMMAs under the stacked scheme (`stacked._emit_vectors`,
# `_traded`): which steps a lane holds and what the exchange hands it, the
# lanes it takes, the ninth column beside it, and what the kernel says of a
# layout only AMD's emulator states.
#: gfx125x's WMMAs under the stacked scheme, and the fused products and
#: exchanges the compiler places beside them.  The header's defects, the
#: last ones, show in the machine code alone: `hipcc` has to be on the
#: PATH and know gfx1250, else they are missed.
GROUPS['amdwmma'] = (
    'tests/amd/test_amd_wmma.py tests/pir/test_demand.py -n 4', [
    ('a lane of a WMMA stepping a quad a half',
     sub(PKG / 'stacked.py',
         "                         writer.op('mul', INDEX, q, run, hint='ko'),\n",
         "                         writer.op('mul', INDEX, q, QUAD, hint='ko'),\n",
         1)),
    ("the second step of a lane read as its first",
     sub(PKG / 'stacked.py',
         '        held = got[at // (run * count) * run + slot]\n',
         '        held = got[at // (run * count) * run]\n', 1)),
    ('every sixteen steps exchanged as the first',
     sub(PKG / 'stacked.py',
         '            blocks[(c0, block)] = exchange(c0, block, columns)\n',
         '            blocks[(c0, block)] = exchange(c0, 0, columns)\n', 1)),
    ('the issues of a block reading the exchange from its start',
     sub(PKG / 'stacked.py',
         '        held = got[at // (run * count) * run + slot]\n',
         '        held = got[slot]\n', 1)),
    ('a multiplication over both halves of a WMMA',
     sub(PKG / 'stacked.py',
         '            and (threads == op.n or steps_a_lane(op) == 1))\n',
         '            )\n', 1)),
    ('a WMMA fed by lane gathers',
     sub(PKG / 'stacked.py', '    if exchanges(op):\n        return _traded(',
         '    if False:\n        return _traded(', 1)),
    ('the chain beside a WMMA left to the assembly',
     sub(PKG / 'select.py', "        return 'tensorforge::fmadpp16'\n",
         "        return 'tensorforge::fmacdpp16'\n", 1)),
    ('every kernel of gfx125x given the other chain',
     sub(PKG / 'select.py',
         "    if (step == 16 and getattr(opts, 'amd_matrix_k4', False)\n",
         '    if (step == 16\n', 1)),
    ('the chain of doubles in it as well',
     sub(PKG / 'select.py',
         "            and (datatype == Datatype.F32\n"
         "                 or getattr(opts, 'amd_matrix_k4_emulate', False))\n",
         '', 1)),
    ('the lanes the other chain reads unknown',
     sub(DEMAND, 'tensorforge::fmac?dpp(4|8|16)',
         'tensorforge::fmacdpp(4|8|16)', 1)),
    ('the oracle without the other chain',
     sub(ORACLE, 'tensorforge::fmac?dpp(?P<step>',
         'tensorforge::fmacdpp(?P<step>', 1)),
    ("the emulator's layout used without a word",
     sub(PKG / 'stacked.py', '    if not established(op):\n        writer.Comment(',
         '    if False:\n        writer.Comment(', 1)),
    ('the ninth column reading a wave of 64 on gfx125x',
     sub(PKG / '__init__.py',
         '            and not ops.a_shared and wave_size(ctx) == '
         '_MFMA_WAVE):\n',
         '            and not ops.a_shared):\n', 1)),
    ('the F64 WMMA with its steps a lane apart',
     sub(PKG / 'layouts.py',
         '        (),                    (1, 2, 4, 8),                  (-1, 16),\n'
         '        (),                    (-1, 16),                      (1, 2, 4, 8),\n'
         '        (),                    (-1, -2, -4, 16),              (1, 2, 4, 8),\n'
         '    ),\n}\n',
         '        (),                    (1, 2, 4, 8),                  (16, -1),\n'
         '        (),                    (16, -1),                      (1, 2, 4, 8),\n'
         '        (),                    (-1, -2, -4, 16),              (1, 2, 4, 8),\n'
         '    ),\n}\n', 1)),
    ('gfx1251 without its F64 WMMA',
     sub(PKG / 'stacked.py',
         "INSTRUCTIONS = {Datatype.F64: ('mfma_f64_16x16x4f64', 'wmma_f64_16x16x4_f64'),\n",
         "INSTRUCTIONS = {Datatype.F64: ('mfma_f64_16x16x4f64',),\n", 1)),
    ('a selection that takes what it should keep',
     sub(HIP, '      Keep ? (Own & Word) | (Other & ~Word)'
              ' : (Other & Word) | (Own & ~Word);\n',
         '      Keep ? (Other & Word) | (Own & ~Word)'
         ' : (Own & Word) | (Other & ~Word);\n', 1)),
    ('the odd lanes of a pair handed their own neighbor above',
     sub(HIP, 'const T u1 = dppSelect<0xa0, true>(v2, v1, even);',
         'const T u1 = dppSelect<0xf5, true>(v2, v1, even);', 1)),
    ('the other banks of four traded',
     sub(HIP, 'constexpr int Banks = Distance == 4 ? 0b1010 : 0b1100;',
         'constexpr int Banks = Distance == 4 ? 0b0101 : 0b1100;', 1)),
    ('a fused product whose factors keep their sign',
     sub(HIP, '    c = __builtin_fmaf(movdpp16<Row>(-a), -b, c);\n',
         '    c = __builtin_fmaf(movdpp16<Row>(a), b, c);\n', 1)),
    ('one factor of it keeping its sign',
     sub(HIP, '    c = __builtin_fmaf(movdpp16<Row>(-a), -b, c);\n',
         '    c = __builtin_fmaf(movdpp16<Row>(a), -b, c);\n', 1)),
    ('a product free to leave its move behind',
     sub(HIP, '    c = __builtin_fmaf(movdpp16<Row>(-a), -b, c);\n'
              '  }\n  pin(c);\n',
         '    c = __builtin_fmaf(movdpp16<Row>(-a), -b, c);\n  }\n', 1)),
])

# The BF16 WMMAs of gfx125x, RDNA 4 and RDNA 3 (`Options.
# amd_matrix_k4_emulate`): the steps every half of the wave holds, all of
# them on RDNA 3 and the gather that hands them over, the split and the
# packing in the width and the type the target's builtin takes, and the
# class RDNA's rounding is not lent.
GROUPS['amdwmmabf16'] = (
    'tests/amd/test_amd_wmma_bf16.py --deselect='
    'tests/amd/test_amd_wmma_bf16.py::test_a_kernel_builds_for_its_target -n 4', [
        ("RDNA 3's halves with steps of their own",
         sub(PKG / 'stacked.py',
             "    return op.wave // op.n // op.replication('a')\n",
             '    return op.wave // op.n\n', 1)),
        ("a step of the other half's gathered out of the lane's own",
         sub(PKG / 'stacked.py',
             "            writer.op('add', INDEX, home, op.n * half, hint='src'),\n",
             '            home,\n', 1)),
        ("a gather for the first element's lanes only",
         sub(PKG / 'stacked.py',
             "                         writer.op('mul', INDEX, element, width, hint='e'),\n",
             "                         writer.op('mul', INDEX, element, 0, hint='e'),\n", 1)),
        ('a slot past the contraction in every half read all the same',
         sub(PKG / 'stacked.py', '            if len(outside) == count:\n',
             '            if False:\n', 1)),
        ('the quads of a term packed last to first',
         sub(PKG / 'stacked.py',
             '    return [writer.call(bf16_packer(op.registers, vector), termtype, *parts,\n',
             '    return [writer.call(bf16_packer(op.registers, vector), termtype, *parts[::-1],\n', 1)),
        ("a quad of the host's split a half further on RDNA 3",
         sub(PKG / 'stacked.py',
             '            first, shift = min(max(first, 0), quads - 1), None\n',
             "            first, shift = min(max(first, 0), quads - 1), writer.op(\n"
             "                'mul', INDEX, lanes.q, slots, hint='r')\n", 1)),
        ("`short` registers packed as `__bf16`",
         sub(PKG / 'codegen.py',
             "    kind = '<int16_t>' if registers is Datatype.I16 else ''\n",
             "    kind = ''\n", 1)),
        ('sixteen steps split as eight',
         sub(PKG / 'codegen.py',
             "                  16: 'tensorforge::splitFloatx16BF16'}\n",
             "                  16: 'tensorforge::splitFloatx8BF16'}\n", 1)),
        ("CDNA's class lent to RDNA's units",
         sub(PKG / 'stacked.py',
             '    return BF16X6_RDNA if op.call is Call.WMMA else BF16X6\n',
             '    return BF16X6\n', 1)),
        ('quads of steps fetched by lane gathers',
         sub(PKG / 'stacked.py',
             '            and min(QUAD, steps_a_lane(op)) in (2, 4)\n',
             '            and min(QUAD, steps_a_lane(op)) in (2,)\n', 1)),
        ("a tile of RDNA's asked for on gfx125x answered with its own",
         sub(PKG / 'stacked.py',
             '    names = (table[asked] if asked != \'auto\'\n'
             '             else tuple(n for tile in table.values() for n in tile))\n',
             '    names = tuple(n for tile in table.values() for n in tile)\n', 1)),
        ('a chain of doubles beside a split product in assembly',
         sub(PKG / 'select.py',
             "            and (datatype == Datatype.F32\n"
             "                 or getattr(opts, 'amd_matrix_k4_emulate', False))\n",
             '            and datatype == Datatype.F32\n', 1)),
        ('gfx125x without its BF16 WMMA',
         sub(PKG / 'stacked.py',
             "                           'wmma_f32_16x16x32_bf16',\n", '', 1)),
    ])

# The fence a barrier inside one of AMD's waves is to the compiler, where the
# wave needs no instruction to meet: in the lowering, and in what the lexic
# answers under HIP for either vendor's hardware.
GROUPS['amdfence'] = (
    'tests/amd/test_amd_wave_order.py tests/pir/test_pir_engines.py '
    'tests/amd/test_amd_stacked.py::'
    'test_the_shard_reads_the_temporary_where_its_producer_stored_it -n 4', [
        ('a barrier spelled as nothing kept from the compiler',
         sub(ENGINES, '    if not text and env.lexic is not None:\n'
                      '        text = env.lexic.handoff_fence() or text\n',
             '', 1)),
        ('the fence kept to a wait of its own',
         sub(ENGINES, '    return _meeting(object_of(s), env)\n',
             '    text = _combined(object_of(s), env)\n'
             '    return Lowered(() if text is None else (text,))\n', 1)),
        ('a wait spelled as nothing kept from the compiler',
         sub(ENGINES, '    return _meeting(obj, env)\n',
             '    text = _combined(obj, env)\n'
             '    return Lowered(() if text is None else (text,))\n', 1)),
        ('a fence for the accesses of one lane alone',
         sub(HIP_LEXIC, '(__ATOMIC_ACQ_REL, "wavefront");',
             '(__ATOMIC_ACQ_REL, "singlethread");', 1)),
        ("AMD's fence under HIP on NVIDIA's hardware",
         sub(HIP_LEXIC, "    if self._underlying_hardware != 'amd':\n"
                        '      return super().handoff_fence()\n', '', 1)),
        ('a warp under HIP taken for a wave in step',
         sub(HIP_LEXIC, "    if self._underlying_hardware != 'amd':\n"
                        '      return super().sync_simd()\n', '', 1)),
        ('a multiplication on a warp under HIP taken for one in step',
         sub(HIP_LEXIC, "    if self._underlying_hardware != 'amd':\n"
                        '      return super().sync_mult(num_threads, hw)\n',
             '', 1)),
    ])

#: What an older compiler does not know stands where it does not read it.
GROUPS['olderclang'] = (
    'tests/amd/test_buffer_transfers.py -k without_buffer_resources', [
    ('the buffer resources whatever the compiler',
     sub(HIP, '#if defined(__HIP_PLATFORM_AMD__) &&                          '
              '                 \\\n'
              '    __has_builtin(__builtin_amdgcn_make_buffer_rsrc)\n',
         '#if defined(__HIP_PLATFORM_AMD__)\n', 1)),
])

# The multiplications of a wave read a constant of the batch in the one
# copy the block has of it (`MatmulOperands.B_shard`).
GROUPS['onecopy'] = ('tests/amd/test_amd_stacked.py -k the_wave_reads -n 4', [
    ('a constant looked for in the arena of another multiplication',
     sub(MULTILINEAR, '                if (self._ops[1].symbol.obj.addressing\n'
         '                        is not Addressing.NONE):\n',
         '                if True:\n', 1)),
    ('every multiplication\'s own copy read in the arena of the lane\'s',
     sub(MULTILINEAR, '                if (self._ops[1].symbol.obj.addressing\n'
         '                        is not Addressing.NONE):\n',
         '                if False:\n', 1)),
    ('the distance to another copy permuted with the index',
     sub(MULTILINEAR, '                    if writer.swizzle_of(self._ops[1].symbol) is None:\n',
         '                    if True:\n', 1)),
    ('the distance behind the permutation left out of the read',
     sub(SYM,
         '                              layout=layout, nontemporal=nontemp, cells=cells,\n'
         '                              shift=away,\n',
         '                              layout=layout, nontemporal=nontemp, cells=cells,\n',
         1)),
])

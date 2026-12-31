# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How a product, a load, a copy or a store becomes statements
(`tests/lowering`)."""

from pathlib import Path

from .edits import sub
from .files import (ABSTR, AMD_PATHS, ANTIUNIFY, CONDITIONAL, DESCRIPTIONS,
                    EPILOGUE, FORWARD, GEN, KPARAMS, LEGALIZE, LEXIC, LOAD,
                    MLB, MULTILINEAR, OPB, OPTIONS, ORACLE, PACKING, PASSES,
                    PIPE, PKG, PLAN, POINTERS, POINTWISE, PROMISE, PTR,
                    PVC_TABLE, REDUCTION, SCOPES, SHARDS, STACKING, STORE,
                    SYM, TARGET, WRAP, YATETO)

GROUPS = {
    'leadwidth': ('tests/lowering/test_compute_strategy.py tests/lowering/test_staging.py '
                  'tests/pir/test_bitlayout.py', [
        ('the packing dropped from the layout the plan derives',
         sub(Path('src/tensorforge/backend/instructions/compute/strategy.py'),
             'index.layout(), (threads,), (width,))',
             'index.layout(), (threads,))')),
        ("the operand's slot read where a fragment's lanes were meant",
         sub(Path('src/tensorforge/backend/instructions/compute/strategy.py'),
             'index.layout(), (threads,), (width,))',
             'index.layout(), (threads * width,), (width,))')),
        ('an unstated distribution treated as a packed one',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    return layout is not None and any(bit.place is Place.VECTOR',
             '    return layout is None or any(bit.place is Place.VECTOR')),
        ('a packed lead operand offered the AMD arrangements anyway',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/__init__.py'),
             '    if bitlayout.packed(shape.lead_layout):\n'
             '        offered = set()',
             '    if False:\n'
             '        offered = set()')),
        ('a packed lead operand offered the NVIDIA fragments',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    if not takes(lead_route(shape)):\n        return frozenset()',
             '    if False:\n        return frozenset()')),
        ('a packed lead operand offered DPAS and the Intel chain',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel.py'),
             '    if lead_route(shape) != 0:\n        return frozenset()',
             '    if False:\n        return frozenset()')),
        ('the trip offered as a route every target writes',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    return route == 0',
             '    return True')),
        ("a target's rungs used where it handed in none",
         sub(Path('src/tensorforge/backend/instructions/compute/routes.py'),
             '    if wave is None or rungs is None or rungs.assembled is None:',
             '    if wave is None:')),
        ('the staged trip counted as a route an emitter writes',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/relayout.py'),
             '    if route == 0 or route == 1:\n        return True',
             '    if True:\n        return True')),
    ]),

    # Which dimension of an operand's register image is on the lanes, and the
    # read that gives a wrong choice away.
    'laneaxis': ('tests/lowering/test_lead_dim.py', [
        ('an operand without the lead index keeps dimension 0 on the lanes',
         sub(Path('src/tensorforge/backend/instructions/builders/'
                  'multilinear_builder.py'),
             '    elif -1 in target and dense:',
             '    elif False:')),
        ('a read one broadcast cannot serve, broadcast anyway',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '          if spread:\n            raise InternalError(',
             '          if False:\n            raise InternalError(')),
    ]),

    # A copy into an image whose rows are padded keeps every row whole: no
    # access crosses the end of a row, and under an explicit vector, where
    # every transfer would, the image keeps the operand's rows.
    'stagerows': ('tests/lowering/test_stage_rows.py', [
        ('a stepped access across the end of a row',
         sub(LOAD, '          and _keeps_rows(vecsize, linscale)):',
             '          and True):', 1)),
        ('a bypassing access across the end of a row',
         sub(LOAD, '    if not _keeps_rows(width, linscale):\n      return 0\n',
             '', 1)),
        ('an explicit vector copying into padded rows',
         sub(LOAD, '    if self._explicit_simd():\n      # The image keeps',
             '    if False:\n      # The image keeps', 1)),
    ]),

    # A section is one body, and its traversal's indices are values of it.
    'sectionbody': ('tests/lowering/test_section_body.py', [
        ('the traversal indices left unpublished',
         sub(Path('src/tensorforge/generators/generator.py'),
             '      bound.update(self._traversal_indices(body, index, loop))',
             '      pass')),
    ]),

    'sectionbody_text': ('tests/lowering/test_mult_groups.py', [
        ('a traversal spelled as text publishes nothing',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        if not hasattr(writer, 'batch_id'):\n            yield",
             "        if True:\n            yield")),
    ]),

    # A block takes its group whole, and never more than it can have.
    'groupfits': ('tests/lowering/test_mult_groups.py', [
        ('a group past the shared memory of a block',
         sub(GEN, '      fits = (fits and asked <= '
                  'hw.max_local_mem_size_per_block\n',
             '      fits = (fits\n')),
        ('a group measured by one of its multiplications',
         sub(GEN, '      asked = ((global_size + num_mults_per_block * '
                  'size_per_mult)\n',
             '      asked = ((global_size + size_per_mult)\n')),
        ('a group past the threads of a block',
         sub(GEN, '              and num_mults_per_block * self._num_threads\n'
                  '              <= hw.max_threads_per_block)\n',
             '              )\n')),
        ("a group refused in one multiplication's words",
         sub(GEN, '    if group > 1 and asked <= cap and '
                  'self._num_threads <= threads:\n',
             '    if False:\n')),
    ]),

    'staging': ('tests/lowering/test_staging.py', [
        ('a vector bit left where it is',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '            if bit.place is Place.VECTOR:',
             '            if False:')),
        ('the freed bits counted but not moved',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '                out.append(Bit(Place.SLOT, 1 << slot))',
             '                out.append(bit)')),
        ('the unpack skipped before the route is asked',
         sub(Path('src/tensorforge/backend/instructions/compute/routes.py'),
             '    have, _ = bitlayout.unpacked(have)',
             '    have = have')),
        ('the assembled exchange preferred over the builtin',
         sub(Path('src/tensorforge/backend/instructions/compute/routes.py'),
             '            and rungs.single(have, want, ext)):\n        return 1',
             '            and False):\n        return 1')),
        ('emittable answering the free question again',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             '    return all(move.select.mergeable for group in groups '
             'for move in group)',
             '    return all(move.select.free for group in groups '
             'for move in group)')),
        ('the two counts compared the wrong way round',
         sub(Path('src/tensorforge/backend/instructions/compute/routes.py'),
             'return composed if rungs.cost(composed) <= stores + loads else trip',
             'return trip if rungs.cost(composed) <= stores + loads else composed')),
        ('two elements sharing an address',
         sub(Path('src/tensorforge/backend/instructions/compute/staging.py'),
             '    for address, index in enumerate(indices):',
             '    for address, index in [(0, i) for i in indices]:')),
        ('the nothing-to-do answer skipped',
         sub(Path('src/tensorforge/backend/instructions/compute/routes.py'),
             '    if gap == ():\n        return 0',
             '    if False:\n        return 0')),
    ]),

    # The tail of a transfer into registers that reads the whole box
    # (`Options.register_tails`): `auto` by default -- the branch for one
    # slot on NVIDIA under SPMD alone -- the select and the branch where
    # asked.
    'registertails': ('tests/lowering/test_full_lane_tails.py::test_register_tails_is_auto_by_default '
                      'tests/lowering/test_full_lane_tails.py::test_a_one_slot_transfer_takes_the_branch_on_nvidia '
                      'tests/lowering/test_full_lane_tails.py::test_a_transfer_of_several_slots_keeps_the_select_under_auto '
                      'tests/lowering/test_full_lane_tails.py::test_auto_off_nvidia_keeps_the_select '
                      'tests/lowering/test_full_lane_tails.py::test_the_explicit_vector_keeps_the_select '
                      'tests/lowering/test_full_lane_tails.py::test_a_padded_column_is_read_in_its_branch_whatever_the_mode', [
        ('the option ignored',
         sub(LOAD, '      return not self._branch_tail(i, box)\n', '      return True\n', 1)),
        ('every ragged transfer taken for one slot',
         sub(LOAD, '            and box.upper()[i] - box.lower()[i] <= self._dest.lead_block(i))\n',
             '            and True)\n', 1)),
        ('auto taking the branch off NVIDIA',
         sub(LOAD, "    return (str(hw.vendor).lower() == 'nvidia'\n", '    return (True\n', 1)),
        ('the branch under the explicit vector',
         sub(LOAD, "    if mode == 'select' or getattr(self._context.target, 'explicit_simd',\n"
                   '                                   False):\n',
             "    if mode == 'select':\n", 1)),
        ('branch read as auto',
         sub(LOAD, "    if mode == 'branch':\n      return True\n",
             "    if mode == 'branch':\n      pass\n", 1)),
        ('the select by default',
         sub(OPTIONS, "        default='auto',\n        env='TF_REGISTER_TAILS',",
             "        default='select',\n        env='TF_REGISTER_TAILS',", 1)),
        ('the branch for everything by default',
         sub(OPTIONS, "        default='auto',\n        env='TF_REGISTER_TAILS',",
             "        default='branch',\n        env='TF_REGISTER_TAILS',", 1)),
    ]),

    # An element's own pointer a copy at the head follows, read an iteration
    # earlier and carried: the loop starting with the second element's, the
    # head reading the one after next, the copy following the carried one --
    # and only there.
    'pointerstage': ('tests/lowering/test_pointer_stage.py '
                     'tests/pir/test_pir_wrap.py::test_a_pointer_the_copy_at_the_head_follows_rides_the_loop '
                     'tests/pir/test_pir_wrap.py::test_a_pointer_nothing_follows_at_the_head_has_no_stage', [
        ("the loop started with the first element's pointer",
         sub(WRAP, '        second_copy.given(l.k, second)',
             '        second_copy.given(l.k, l.first)', 1)),
        ("the next element's pointer read for the one after it",
         sub(WRAP, '        ahead_copy.given(l.k, ahead)',
             '        ahead_copy.given(l.k, l.next)', 1)),
        ('the copy following the pointer read for this element',
         sub(WRAP, '            tail_copy.given(old, held)\n', '', 1)),
        ('a pointer staged for a transfer behind the head',
         sub(WRAP, '                if p.rotate and p.owns_pointer:\n                    bindings',
             '                if p.owns_pointer:\n                    bindings', 1)),
        ('a table of pointers read as one array',
         sub(ORACLE, '        env.setdefault(name, PtrTable(mem, name))\n',
             '        env.setdefault(name, Ptr(mem, name))\n', 1)),
        ('the option not reaching the wrap',
         sub(ABSTR, '                           pointer_stage=options.pointer_stage,',
             '                           pointer_stage=False,', 1)),
    ]),

    # A merged run's members streamed through the shards: the copy written
    # out pass by pass, the lanes past the end of its last pass back on their
    # first, and the shards as long as the members are stored, not as their
    # box or the stand-in's.
    'members': ('tests/lowering/test_stage_members.py', [
        ("a member's storage taken for its box",
         sub(PTR, "              if getattr(tensor, 'storage_order', None) is not None\n"
                  "              or not getattr(tensor, 'is_dense', lambda: True)()]\n",
             "              if not getattr(tensor, 'is_dense', lambda: True)()]\n", 1)),
        ("a stand-in's storage taken for its members'",
         sub(PTR, "              for tensor in (obj, *getattr(obj, 'variant_members', ()))\n",
             '              for tensor in (obj,)\n', 1)),
        ('the last pass reaching past the end of the copy',
         sub(SHARDS, "            u = b.op('select', INDEX, b.op('lt', BOOL, u, units, hint='s'),\n"
                     "                     u, flat, hint='s')\n", '            pass\n', 1)),
        ('the copy looped by lane, a round trip a pass',
         sub(SHARDS, 'UNROLL = 16\n', 'UNROLL = 0\n', 1)),
    ]),

    # The arrays of pointers and the flags promised unwritten and unaliased
    # in the kernel's prototype, the launcher's left as the interface has it.
    'restrictarrays': ('tests/lowering/test_restrict_arrays.py', [
        ('the arrays of pointers left unpromised',
         sub(GEN, '      if (symbol.obj.addressing.kind in (Addressing.PTR_BASED,\n'
                  '                                         Addressing.INDEXED_POINTER)\n',
             '      if (False\n', 1)),
        ('every pointer promised, the batch\'s own operand too',
         sub(GEN, '      if (symbol.obj.addressing.kind in (Addressing.PTR_BASED,\n'
                  '                                         Addressing.INDEXED_POINTER)\n',
             '      if (symbol.obj.addressing.kind != Addressing.SCALAR\n', 1)),
        ('the flags left unpromised',
         sub(GEN, '            promise=self._promise_arrays()))',
             '            promise=False))', 1)),
        ('SYCL promised as well',
         sub(GEN, "            and self._context.target.backend in ('cuda', 'hip'))",
             '            and True)', 1)),
        ('the launcher declaring the kernel\'s types',
         sub(KPARAMS, '        elif host:\n', '        elif False:\n', 1)),
        ('the kernel called with the caller\'s pointers',
         sub(KPARAMS, "        return self.offset is None and self._kernel_type(lexic) is None\n",
             '        return self.offset is None\n', 1)),
        ('the levels between left writable',
         sub(LEXIC, "    stars = ('*const ' * (depth - 1) + '*') if inner_const else '*' * depth",
             "    stars = '*' * depth", 1)),
        ('the promise without restrict',
         sub(KPARAMS, '    def _kernel_pointer(self, lexic, restrict: bool = True)',
             '    def _kernel_pointer(self, lexic, restrict: bool = False)', 1)),
        ('the promise asked for rather than made',
         sub(OPTIONS, "declare('restrict_batch_arrays',\n        default=True,",
             "declare('restrict_batch_arrays',\n        default=False,", 1)),
    ]),

    # How far a read through the pointer a merged run selects may go.
    'tableextent': ('tests/lowering/test_operand_table.py', [
        ('a sparse member taken for its box',
         sub(PTR, "          or not getattr(obj, 'is_dense', lambda: True)()):",
             "          or False):", 1, within='DeclareOperandTable._extent')),
        ('the first member taken for the largest',
         sub(PTR, '      out = max(out, extent)\n',
             '      out = extent if out == 1 else out\n', 1)),
    ]),

    # The sparse loader's layout is a claim about a *write*, recorded where the
    # write happens and read back somewhere else.  Both ends have to fail.
    'sparse': ('tests/lowering/test_sparse_layout.py', [
        ('the shared image stops being described',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    if self.stype not in (SymbolType.Register, SymbolType.SharedMem):',
             '    if self.stype is not SymbolType.Register:', 1)),
        ('a global image described as though it were staged',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    if self.stype not in (SymbolType.Register, SymbolType.SharedMem):',
             '    if False:', 1)),
        ('the fill records nothing',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    self._record_linear_layout(index, vec, threads, writer)\n', '', 1)),
        ('the read drops what the fill recorded',
         sub(Path('src/tensorforge/backend/symbol.py'),
             "        return writer.load(buf, addr, type_=ltype, hint='lin',\n"
             "                           layout=self._linear_read_layout(index, vec,\n"
             "                                                           threads),",
             "        return writer.load(buf, addr, type_=ltype, hint='lin',\n"
             "                           layout=None,", 1)),
        ('the wave width taken as the block instead of the thread count',
         sub(Path('src/tensorforge/backend/symbol.py'),
             'layout = RegisterLayout((LaneAxis(threads, 1),))',
             'layout = RegisterLayout((LaneAxis(threads, 2),))', 1)),
        ('a mid-slot fill claimed anyway',
         sub(Path('src/tensorforge/backend/symbol.py'),
             'if not isinstance(index, int) or index % (threads * vec) != 0:',
             'if not isinstance(index, int):', 1,
             within='Symbol._record_linear_layout')),
        ('two disagreeing fills, last one wins',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '      self.layout = None\n      return\n    self.layout = layout',
             '      pass\n    self.layout = layout', 1,
             within='Symbol._record_linear_layout')),
        ('the layout lost on clone',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    cloned.layout = self.layout\n', '', 1)),
    ]),

    # How an operand reaches the lanes that AMD's matrix and DPP instructions
    # read, asked of the solver and of the kernels on the oracle.
    'operands': ('tests/lowering/test_sparse_layout.py tests/pir/test_bitlayout.py '
                 'tests/amd/test_amd_oracle.py', [
        ('hfma asks for the wrong distribution',
         sub(PKG / 'relayout.py',
             '    return RegisterLayout((LaneAxis(step, 1),))\n',
             '    return RegisterLayout((LaneAxis(max(step // 2, 1), 1),))\n', 1,
             within='fmadpp_operand_layout')),
        ('the transpose skipped, MFMA fed a raw load',
         sub(PKG / 'codegen.py',
             '                        reached = transpose(regs)',
             '                        reached = list(regs)')),
        ('the gap answered as already closed',
         sub(PKG / 'relayout.py',
             '    if gap == ():\n        return 0',
             '    return 0\n    if gap == ():\n        return 0')),
        ('a gap this instruction does not close emitted anyway',
         sub(PKG / 'relayout.py',
             '    return 1 if gap == transpose_exchange(ext) else None',
             '    return 1')),
        ('the broadcast lane taken from the table, not the algorithm',
         sub(PKG / 'codegen.py',
             '                    params = dict(params, lane=i // step)',
             '                    params = dict(params, lane=0)')),
    ]),

    # Every register image of a tensor in the lanes of its rows: the lead
    # loop's origin, the stagings' shifts, and the copies that hold their
    # rows elsewhere staged again.
    'lanes': ('tests/lowering/test_canonical_lanes.py', [
        ('the lead loop\'s origin left at 0',
         sub(MLB, '    return (self._dest_obj.offset[0] if self._dest_obj.offset else 0) % span\n',
             '    return 0\n', 1)),
        ('a staging that absorbs the whole lower bound',
         sub(MLB, '    shift[lead_pos] = lower - (lower - residue) % span\n',
             '    shift[lead_pos] = lower\n', 1)),
        ('an image of other rows read where it is',
         sub(MLB, '            and self._in_loop_lanes(i, copy.shift))\n',
             '            and True)\n', 1)),
        ('a bias staged in other lanes added onto',
         sub(MLB, '    return list(copy.shift) == list(self._dest_preload_view('
                  'None).offset)\n', '    return True\n', 1)),
        ('a bias staged in another round of the lanes added onto',
         sub(MLB, '    return list(copy.shift) == list(self._dest_preload_view('
                  'None).offset)\n',
             '    here = self._dest_preload_view(None).offset\n'
             '    return all((a - b) % (self._lane_span() or 1) == 0\n'
             '               for a, b in zip(copy.shift, here))\n', 1)),
        ('a transposed image of other rows staged into registers',
         sub(MLB, '    if (placement is Placement.REGISTER and has_lead_dim and transpose\n'
                  '            and not self._in_loop_lanes(i, [])):\n'
                  '      placement = Placement.SHARED\n', '', 1)),
        ('the accumulator read where its range holds the block\'s first row alone',
         sub(EPILOGUE, '                return start < hi_i and lo_i < start + var._block * var.width\n',
             '                return lo_i <= start < hi_i\n', 1)),
    ]),

    # What a window computed on every lane leaves beside it stays out of the
    # destination's box: before the window always, past it where an operand
    # reads no zero there.
    'beside': ('tests/lowering/test_full_lane_tails.py::test_what_a_window_leaves_out_adds_nothing_to_the_destination '
               'tests/lowering/test_full_lane_tails.py::test_an_operand_reads_zero_past_its_window_where_nothing_lies_there '
               'tests/lowering/test_full_lane_tails.py::test_only_the_first_operand_is_stored_in_an_order_of_the_kernel_s '
               'tests/lowering/test_full_lane_tails.py::test_the_numbers_an_operator_has_past_the_window_are_looked_for '
               'tests/lowering/test_full_lane_tails.py::test_the_lanes_beside_a_window_computed_on_every_lane_are_told', [
        ('the numbers an operator has past the window left out of sight',
         sub(MULTILINEAR, '            return op != 0 or not self._numbers_past(axis)\n',
             '            return True\n', 1)),
        ('the numbers past the window asked of every operand',
         sub(MULTILINEAR, '            return op != 0 or not self._numbers_past(axis)\n',
             '            return not self._numbers_past(axis)\n', 1)),
        ('the numbers past the window looked for in columns the window does not read',
         sub(MULTILINEAR, '            numbers[tuple(slice(a, b) for a, b in zip(first, end))]))\n',
             '            numbers[first[axis]:end[axis]]))\n', 1)),
        ('an operator of unknown numbers taken for zero past the window',
         sub(MULTILINEAR, '        return numbers is None or bool(np.any(\n',
             '        return numbers is not None and bool(np.any(\n', 1)),
        ('an operand of an element\'s own taken for one the host stores',
         sub(MULTILINEAR, '                or obj.addressing is not Addressing.NONE\n'
                          '                or not obj.is_dense()\n'
                          '                or not (_copies(obj) or asked.prepare_operands\n',
             '                or not obj.is_dense()\n'
             '                or not (_copies(obj) or asked.prepare_operands\n', 1)),
        ('a copy the file defines taken for one that keeps its order',
         sub(MULTILINEAR, '                or not (_copies(obj) or asked.prepare_operands\n',
             '                or not (asked.prepare_operands\n', 1)),
        ('a register image taken to hold zeros past rows it does not end with',
         sub(MULTILINEAR, '        return (sym.data_view.get_bbox().upper()[axis]\n'
                          '                <= self._end_of_rows(op, axis))\n',
             '        return True\n', 1)),
        ('an image nobody vouched for taken to hold zeros past its rows',
         sub(MULTILINEAR, "        if not getattr(sym, 'zero_past', False):\n"
                          '            return False\n', '', 1)),
        ('the accumulator read whole beside its range',
         sub(EPILOGUE, '                valvar = held_to_range(valvar, varlist, btype)\n',
             '', 1)),
        ('the lanes before the window taken for zeros',
         sub(MULTILINEAR, '            out[i] = (True, past)\n',
             '            out[i] = (False, past)\n', 1)),
        ('the lanes past the window taken for zeros',
         sub(MULTILINEAR, '            out[i] = (True, past)\n',
             '            out[i] = (True, False)\n', 1)),
        ('the lane before the window\'s first row taken into it',
         sub(EPILOGUE, "                    bounds.append(('ge', acc.lower()[i] - start))\n",
             "                    bounds.append(('ge', acc.lower()[i] - start - 1))\n", 1)),
    ]),

    # A tensor of the caller's that an operation read staged in shared memory
    # -- an operand without the destination's lead index, which NVIDIA and the
    # explicit vector read staged only -- and a later operation of the section
    # writes (R8c): the result goes to the tensor's storage
    # (`MultilinearBuilder._store_home`), and into the copy, which the scope
    # hands every read behind it.  Written into the copy alone, SeisSol's
    # curvilinear derivative left the caller's `Q` as it was on every NVIDIA
    # target.  Each mutant has a test of its own: the result of a whole write
    # into the tensor, the copy a read behind it finds, a write in slices.
    'stagedcopy': ('tests/lowering/test_staged_operand_written.py -n 4', [
        ("a whole write into a staged copy left in the copy",
         sub(MLB, '        self._instructions.append(self._store_whole(dest_symbol))\n'
                  '        self._store_home(dest_symbol)\n',
             '        self._instructions.append(self._store_whole(dest_symbol))\n', 1)),
        ("the copy left as it was behind a whole write into the tensor",
         sub(MLB, '        self._instructions.append(self._store_whole(dest_symbol))\n'
                  '        self._store_home(dest_symbol)\n',
             '        self._store_home(dest_symbol)\n', 1)),
        ("a slice written into the copy alone",
         sub(MLB, '          self._store_home(dest_symbol)\n          return\n',
             '          return\n', 1)),
    ]),

    # Products that add into one output, summed in the D layout.
    'dchain': ('tests/lowering/test_d_chain.py', [
        ('the target keeps no chains',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'D_CHAINS = True\n', 'D_CHAINS = False\n', 1)),
        ("the old value not read into the chain's accumulators",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '                    writer.assign(accs[j, i, ii, 0, slot],\n',
             '                    if False: writer.assign(accs[j, i, ii, 0, slot],\n', 1)),
        ("the chain's window taken from its first member",
         sub(Path('src/tensorforge/backend/instructions/compute/dchain.py'),
             '                       rows=_union([m.d_chain_rows() for m in members]),\n',
             '                       rows=first.d_chain_rows(),\n', 1)),
        ('a member let in that adds numbers into rows it does not own',
         sub(Path('src/tensorforge/backend/instructions/compute/dchain.py'),
             '        if foreign and not member._known_zero_rows(foreign):\n',
             '        if False:\n', 1)),
        ('the carried column taken from one lane of the quad',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "    fold = ctx.target.lexic.reduction('{0}', Operation.ADD, atom.d, 4,\n",
             "    fold = ctx.target.lexic.reduction('{0}', Operation.ADD, atom.d, 1,\n", 1)),
        ('every lane of a quad starting the carried column with the old value',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "    return writer.op('eq', BOOL, _index(writer, mod=4), 0, hint='g')\n",
             "    return writer.op('ge', BOOL, _index(writer, mod=4), 0, hint='g')\n", 1)),
        ('a read of the output between two members not seen',
         sub(Path('src/tensorforge/backend/instructions/compute/dchain.py'),
             '            if any(_reads_or_writes(x, (dest,), dest.obj)\n',
             '            if False and any(_reads_or_writes(x, (dest,), dest.obj)\n', 1)),
    ]),

    # A store into global memory zeroes the rounds its data starts or ends
    # inside ahead of the data under DPC++'s SPMD lowering
    # (`StoreRegToGlb._rounds_first`): no round split between two
    # complementary guards, the zeros never after the data, the other
    # lowerings' text as it was, one lane a row, zeros only where promised,
    # and only rounds that have both.
    'glbrounds': ('tests/lowering/test_store_glb_rounds.py', [
        ('the rounds never taken',
         sub(STORE, '      first = [] if blocks else self._rounds_first(src_bbox, dest_bbox, pad)\n',
             '      first = []\n', 1)),
        ('the zeros after the data',
         sub(STORE, '      self._zero_rows(writer, src_bbox, dest_bbox, allow_nontemporal, first)\n'
                    '      if not (blocks and self._block_loops(writer, found, loops, inner,\n'
                    '                                           src_bbox)):\n'
                    '        write_loops(self._context, writer, loops, inner)\n',
             '      if not (blocks and self._block_loops(writer, found, loops, inner,\n'
             '                                           src_bbox)):\n'
             '        write_loops(self._context, writer, loops, inner)\n'
             '      self._zero_rows(writer, src_bbox, dest_bbox, allow_nontemporal, first)\n', 1)),
        ('the rounds on every lowering',
         sub(STORE, "    if (target.backend != 'oneapi' or getattr(target, 'explicit_simd', False)\n",
             "    if (getattr(target, 'explicit_simd', False)\n", 1)),
        ('a wider lead taken',
         sub(STORE, '            or not threads or self._lead_width != 1\n'
                    "            or not getattr(self, '_zero_fill', True) or src_bbox.rank() == 0\n",
             '            or not threads or self._lead_width < 1\n'
             "            or not getattr(self, '_zero_fill', True) or src_bbox.rank() == 0\n", 1)),
        ('zeros over an accumulation',
         sub(STORE, "            or not getattr(self, '_zero_fill', True) or src_bbox.rank() == 0\n"
                    '            or _split_axes_of(self._src) is not None):\n      return []\n',
             '            or src_bbox.rank() == 0\n'
             '            or _split_axes_of(self._src) is not None):\n      return []\n', 1)),
        ('a gap before that ends on a round taken',
         sub(STORE, '    if dlo < lo and lo % threads:\n', '    if dlo < lo:\n', 1)),
        ('the last round from the data on, not whole',
         sub(STORE, '      start = max((hi // threads) * threads, dlo)\n', '      start = max(hi, dlo)\n', 1)),
        # `Options.zero_rounds_first` `auto`: the zeros first under the IGCs
        # that give one register to both arms of a lane branch, the window
        # loads' set (`load.UNGUARD_REVISIONS`); the store as it was elsewhere.
        ('the gate ignored',
         sub(STORE, '    if out and not _zero_rounds_first(self._context.get_user_options()):\n      return []\n',
             '', 1)),
        ('auto taken as on',
         sub(STORE, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             '  return True\n', 1)),
        ('no ocloc taken as an IGC of the defect',
         sub(STORE, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             "  return revision is None or revision.split('.')[0] in UNGUARD_REVISIONS\n", 1)),
        ('a set of its own',
         sub(STORE, '  from .load import UNGUARD_REVISIONS\n', "  UNGUARD_REVISIONS = ('39758', '39395')\n", 1)),
        ('an explicit setting overruled',
         sub(STORE, "  if asked != 'auto':\n    return bool(asked)\n", "  if asked is True:\n    return True\n", 1)),
        ('2.40.13 left out',
         sub(STORE, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             "  return revision is not None and revision.split('.')[0] == '39758'\n", 1)),
    ]),

    # A store into global memory writes the ragged end of its rows whole, with
    # zeros past the data (`StoreRegToGlb._pad_writable`), where every row of
    # the rounds it writes whole is its own.
    'wholetails': (
        'tests/lowering/test_full_lane_tails.py::test_a_tail_is_written_whole_where_its_rounds_are_all_the_store_s '
        'tests/lowering/test_full_lane_tails.py::test_the_rows_before_a_slice_stay_as_they_were -n 4', [
            ('the rows before a slice written with it',
             sub(STORE, '    return (dest_bbox.lower()[0] <= lo // threads * threads\n',
                 '    return (dest_bbox.lower()[0] <= lo\n', 1)),
            ('the round a slice begins in taken for the first',
             sub(STORE, '    return (dest_bbox.lower()[0] <= lo // threads * threads\n',
                 '    return (dest_bbox.lower()[0] <= 0\n', 1)),
            ('the rows behind a slice written with it',
             sub(STORE, '            and dest_bbox.upper()[0] >= slot_end)\n',
                 '            and dest_bbox.upper()[0] >= hi)\n', 1)),
        ]),

    # Where a gathered product reads its tables (`Options.ell_tables`): held across the batch loop where a lane's
    # entries fit its registers and the body holds them by the estimate, read where used where they do not --
    # SeisSol's premultiplied neighboringFlux[4] at order 8, 259 entries a lane, 1344 B of stack held;
    # neighboringFlux[0], 160 entries, whose body held came to 1262 B against the 910 of the file -- and indexed by a
    # value of the loop there, which ptxas does not hoist.
    'elltables': ('tests/lowering/test_ell_tables.py -n 4', [
        ("auto holds every table",
         sub(MULTILINEAR, "    return budget is None or entries <= budget\n", "    return True\n", 1)),
        ("auto reads every table where used",
         sub(MULTILINEAR, "    return budget is None or entries <= budget\n", "    return False\n", 1)),
        ("a table of exactly the budget read where used",
         sub(MULTILINEAR, "    return budget is None or entries <= budget\n",
             "    return budget is None or entries < budget\n", 1)),
        ("memory taken for registers",
         sub(MULTILINEAR, "    if asked == 'memory':\n        return False\n",
             "    if asked == 'memory':\n        return True\n", 1)),
        ("the budget the whole register file",
         sub(MULTILINEAR, "    return max(0, int(file) // 4 - int(PTXAS_NEED[0]))\n",
             "    return max(0, int(file) // 4)\n", 1)),
        ("a budget off NVIDIA, unmeasured",
         sub(MULTILINEAR, "    if str(hw.vendor).lower() != 'nvidia':\n        return None\n",
             "    if str(hw.vendor).lower() != 'nvidia':\n        return 40\n", 1)),
        ("a lane's entries counted from the columns alone",
         sub(MULTILINEAR, "        entries = (len(cols[0]) + len(weights[0])) // block\n",
             "        entries = len(cols[0]) // block\n", 1)),
        ("a read movable whatever the plan",
         sub(MULTILINEAR, "                                  pure=True, movable=plan.held, hint=hint)\n",
             "                                  pure=True, movable=True, hint=hint)\n", 1)),
        ("a read pinned whatever the plan",
         sub(MULTILINEAR, "                                  pure=True, movable=plan.held, hint=hint)\n",
             "                                  pure=True, movable=False, hint=hint)\n", 1)),
        ("registers by default",
         sub(OPTIONS, "declare('ell_tables',\n        default='auto',\n",
             "declare('ell_tables',\n        default='registers',\n", 1)),
        ("the option's spelling not checked",
         sub(OPTIONS, "  if value not in ('auto', 'registers', 'memory'):\n",
             "  if False:\n", 1)),
        ("a body over the budget never asked",
         sub(ABSTR, "  if not getattr(context, 'held_ell_tables', False):\n    return builder, body\n",
             "  if True:\n    return builder, body\n", 1)),
        ("the budget read the wrong way round",
         sub(ABSTR, "  if not ell_tables_spill(peak, budget.capacity):\n    return builder, body\n",
             "  if ell_tables_spill(peak, budget.capacity):\n    return builder, body\n", 1)),
        ("the estimate's error left out",
         sub(ABSTR, "  return peak > capacity + ELL_SPILL_MARGIN * 4 / PTXAS_NEED[1]\n",
             "  return peak > capacity\n", 1)),
        ("the second build thrown away",
         sub(ABSTR, "  if body_pressure(context, rebuilt, False, lanes)[0] < peak:\n    return again, rebuilt\n",
             "  if False:\n    return again, rebuilt\n", 1)),
        ("the second build kept however it peaks",
         sub(ABSTR, "  if body_pressure(context, rebuilt, False, lanes)[0] < peak:\n",
             "  if True:\n", 1)),
        ("a held table that says nothing of it",
         sub(MULTILINEAR, "            self._context.held_ell_tables = True\n", "            pass\n", 1)),
        ("the second build holding what it was built again for",
         sub(MULTILINEAR, "    if where_used and budget is not None:\n        return False\n",
             "    if False:\n        return False\n", 1)),
        ("the second build's flag outliving its body",
         sub(ABSTR, "    context.ell_tables_where_used = where_used\n",
             "    context.ell_tables_where_used = context.ell_tables_where_used\n", 1)),
        ("a read where used indexed by the lane alone",
         sub(MULTILINEAR, "                if not plan.held and plan.apart is None:\n"
                          "                    anchor = _ell_anchor(writer)\n",
             "                if False:\n                    anchor = _ell_anchor(writer)\n", 1)),
        ("a held read indexed by the loop too",
         sub(MULTILINEAR, "                if not plan.held and plan.apart is None:\n"
                          "                    anchor = _ell_anchor(writer)\n",
             "                if True:\n                    anchor = _ell_anchor(writer)\n", 1)),
        ("the loop's zero not a zero",
         sub(MULTILINEAR, "    return writer.op('shr', INDEX, _batch_index(writer), 63, hint='ellz')\n",
             "    return writer.op('shr', INDEX, _batch_index(writer), 0, hint='ellz')\n", 1)),
    ]),

    # A `Data` symbol -- its numbers in the code -- made with its view (R8): a section that stages its batch-constant
    # operands (`preload_globals`, AMD's default) binds only what it leaves in memory, and a lane reading the symbol
    # at its row takes the rows from the view (`Generator._numbers_view`): SeisSol's nodal DR kernels (nodalFlux,
    # the face corrector, the derivative of 27290581f) refused on every AMD target without it, and an identity's
    # reduction over a constant `inline_constants` took as literals.  Each mutant has a test of its own.
    'dataview': ('tests/lowering/test_staged_data_symbols.py -n 4', [
        ("a tensor whose numbers are in the code made without its view",
         sub(GEN, "        if stype == SymbolType.Data:\n          symbol.data_view = self._numbers_view(matrix)\n",
             "", 1)),
        ("a constant taken as literals made without its view",
         sub(GEN, "        symbol.inlined = True\n        symbol.data_view = self._numbers_view(obj)\n",
             "        symbol.inlined = True\n", 1)),
        ("the view the tensor's box rather than its whole shape, as a binding gives it",
         sub(GEN, "    return DataView(shape=tensor.shape, permute=None)\n",
             "    return DataView(shape=tensor.shape, permute=None, bbox=tensor.get_bbox())\n", 1)),
    ]),

    # A register image filled flat from packed storage -- an element's operand stored sparse, read across the lanes
    # on AMD and Intel's SPMD lowering -- read at a row a lane picks (R6): the gather and the identity's diagonal
    # decline it (`_second_operand_flat`; SeisSol's nodal `fsgKernel` on every AMD target), an image laid out by its
    # box they still read, and the two-level lead reads it a fixed entry a block of lanes (`_linear_per_block`;
    # SeisSol's Bernstein derivative on PVC).  And the oracle's DPP multiply-adds, which run the AMD builds: a lane
    # of the row read, every lane's value before the line.  Each mutant has a test of its own.
    'flatimage': ('tests/lowering/test_flat_register_images.py -n 4', [
        ("the gather reading a flat image",
         sub(MULTILINEAR, "        if self._second_operand_flat():\n            return None\n"
                          "        if list(symbol.lead_dims) != [kpos] or symbol.lead_width != 1:\n",
             "        if list(symbol.lead_dims) != [kpos] or symbol.lead_width != 1:\n", 1)),
        ("the diagonal reading a flat image",
         sub(MULTILINEAR, "        if (values is None or self._chosen_first() is not None\n"
                          "                or self._second_operand_flat()):\n",
             "        if values is None or self._chosen_first() is not None:\n", 1)),
        ("every register image taken for a flat one",
         sub(MULTILINEAR, "        return (self._ops[1].symbol.stype == SymbolType.Register\n"
                          "                and self._second_operand_is_sparse())\n",
             "        return self._ops[1].symbol.stype == SymbolType.Register\n", 1)),
        ("a flat image read a block of lanes at a time refused",
         sub(SYM, "    if len(spread) == 1:\n      return self._linear_per_block(writer, context, index, spread[0])\n",
             "", 1)),
        ("the oracle's DPP multiply-add reading the caller's own lane",
         sub(ORACLE, "                    sums[lane] = regs[lane][c] + regs[source][a] * regs[lane][b]\n",
             "                    sums[lane] = regs[lane][c] + regs[lane][a] * regs[lane][b]\n", 1)),
        ("the oracle's DPP block written lane by lane, a later lane reading an earlier one's new sum",
         sub(ORACLE, "                    sums[lane] = regs[lane][c] + regs[source][a] * regs[lane][b]\n"
                     "                for lane, value in sums.items():\n"
                     "                    regs[lane][c] = value\n",
             "                    regs[lane][c] = regs[lane][c] + regs[source][a] * regs[lane][b]\n", 1)),
    ]),

    # Packed columns rounded out to whole blocks of the reader's lanes (`Options.pack_reads`): which rows a block is,
    # what of an operand a lane may read with nothing asked, and where a dense one ends.
    'packreads': ('tests/lowering/test_operand_packing.py tests/generators/test_fission_orders.py -n 4', [
        ("blocks side by side of an operand another section reads",
         sub(MULTILINEAR, "        beside = reads == 'vector' and len(phases) == 1 and not any(\n"
                          "            getattr(m, 'read_elsewhere', False) for m in (a_obj,) + members)\n",
             "        beside = reads == 'vector' and len(phases) == 1\n", 1)),
        ("blocks side by side for readers whose lanes start in different rows",
         sub(MULTILINEAR, "        beside = reads == 'vector' and len(phases) == 1 and not any(\n",
             "        beside = reads == 'vector' and not any(\n", 1)),
        ("a lane past the window taken to read a zero",
         sub(SYM, "    if not members or not all(m.has_values() for m in members):\n      return False\n",
             "    return True\n", 1)),
        ("the first member of a merged run asked for all",
         sub(SYM, "                   for m in members for row in range(low, high))\n",
             "                   for m in members[:1] for row in range(low, high))\n", 1)),
        ("the blocks counted from the box's first row",
         sub(MULTILINEAR, "                    phase=(lower[0] - self._eff_offset(0, 0)) % threads,\n",
             "                    phase=0,\n", 1)),
        ("a form larger than the box left alone",
         sub(MULTILINEAR, "                    members, name, threads, grow=True,\n",
             "                    members, name, threads,\n", 1)),
        ("a run cut to the box",
         sub(PACKING, "        stop = -(-(int(nz[-1]) + 1 + phase) // granule) * granule\n",
             "        stop = min(-(-(int(nz[-1]) + 1 + phase) // granule) * granule,\n"
             "                   (rows + phase) // granule * granule)\n", 1)),
        ("a slot of no row given the row it would be",
         sub(PACKING, "                if not 0 <= r < self.rows:\n"
                      "                    beyond += 1\n"
                      "                    continue\n",
             "", 1)),
        ("a dense box read past its last row",
         sub(SYM, "    if (high > int(self.obj.bbox.upper()[0])\n            or not", "    if (not", 1)),
        ("whole blocks read as any run is, held off the lanes outside",
         sub(SYM, "    whole = (packing.granule % (block * wide) == 0\n"
                  "             and (head, tail) == (0, block))\n",
             "    whole = False\n", 1)),
        ("the blocks of a column never side by side",
         sub(MULTILINEAR, "size() if beside else 1)\n", "size() if False else 1)\n", 1)),
        ("as many blocks side by side as a load takes, needed or not",
         sub(PACKING, "                       key=lambda w: (-(-blocks // w), w))\n",
             "                       key=lambda w: -w)\n", 1)),
        ("a vector that starts off its boundary where the lanes are no multiple of it",
         sub(PACKING, "                        if w <= widest and granule % w == 0),\n",
             "                        if w <= widest),\n", 1)),
        ("the first block of a lane taken for each of its rows",
         sub(SYM, "      value = writer.extract(value, step % many, hint='p')\n",
             "      value = writer.extract(value, 0, hint='p')\n", 1)),
        ("the first load of a column taken for every block",
         sub(SYM, "    behind = packing.offsets[column] + step // many * many * lanes\n",
             "    behind = packing.offsets[column]\n", 1)),
        ("a lane past the window taken to read a zero of blocks side by side",
         sub(MULTILINEAR, "                or not (_copies(obj) or asked.prepare_operands\n"
                          "                        or pack_reads(self._context) == 'vector')):\n",
             "                or not (_copies(obj) or asked.prepare_operands)):\n", 1)),
    ]),

    # How the rows are read where nobody asks (`symbol.pack_reads`): in whole blocks under DPC++'s SPMD lowering for
    # Intel alone and not beside DPAS, and which rows of the PVC table take the lane anchor for that.
    'packreadsauto': ('tests/lowering/test_operand_packing.py::test_how_a_run_is_read_where_nobody_asks '
                      'tests/lowering/test_operand_packing.py::test_a_run_is_read_as_the_caller_asks '
                      'tests/lowering/test_operand_packing.py::test_a_way_to_read_a_run_that_does_not_exist_is_refused '
                      'tests/lowering/test_operand_packing.py::test_the_max_1550_reads_whole_blocks_unasked '
                      'tests/intel/test_pvc_table.py::test_the_rows_as_they_stand '
                      'tests/intel/test_pvc_table.py::test_the_anchor_for_the_drivers_compiler_costs_the_reference_nothing '
                      'tests/intel/test_pvc_table.py::test_the_order_8_derivative_is_read_in_blocks_with_the_anchor_alone', [
        ("held off the lanes on Intel too",
         sub(TARGET, "        pack_reads='auto',\n", "", 1)),
        ("in blocks beside DPAS as well",
         sub(SYM, "    return 'held' if intel_spmd.enabled(context) else 'block'\n", "    return 'block'\n", 1)),
        ("in blocks under AdaptiveCpp as well",
         sub(TARGET, "'spmd_block_runs', 'pack_reads')\n", "'spmd_block_runs')\n", 1)),
        ("another vendor's choice gone where the lowering is not DPC++'s",
         sub(TARGET, "        if self.hw.vendor == 'intel' and self.backend != 'oneapi':\n",
             "        if self.backend != 'oneapi':\n", 1)),
        ("in blocks under the explicit vector as well",
         sub(TARGET, "spmd_block_runs=False, pack_reads='held',\n", "spmd_block_runs=False,\n", 1)),
        ("what the caller asked passed over",
         sub(SYM, "  if reads == 'auto':\n", "  if True:\n", 1)),
        ("a way to read that does not exist taken for one",
         sub(SYM, "  if reads not in PACK_READS:\n", "  if False:\n", 1)),
        ("the order-8 derivative without the anchor",
         sub(PVC_TABLE, "under IGC 1.0.15468 (NEO 27642), wrong without',\n           lane_anchor=True),\n",
             "under IGC 1.0.15468 (NEO 27642), wrong without',\n           block_runs=True),\n", 1)),
        ("a row whose anchor costs the reference IGC",
         sub(PVC_TABLE, "'a x1.001 [1.004] under IGC 2.42.6", "'a x1.001 [1.044] under IGC 2.42.6", 1)),
    ]),
}

#: A sum started from `0.0 * X` (SeisSol's LSW friction kernel): the product
#: added on with an operand that stores nothing adds zero and is dropped, and
#: an assignment of one stays, writing its zeros.
GROUPS['zeroproduct'] = ('tests/lowering/test_zero_product.py -n 4', [
    ('an add of a product with an operand that stores nothing kept',
     sub(LEGALIZE, '      if isinstance(descr, MultilinearDescr) and _adds_zero(descr):\n'
                   '        continue\n', '', 1)),
    ('an assignment of a product with an operand that stores nothing dropped',
     sub(LEGALIZE, '  return bool(d.add) and any(\n', '  return any(\n', 1)),
])

#: A sparse factor whose first entry is not in row 0, or not in column 0: its
#: pattern is asked in the tensor's rows, and what a lane reads is counted
#: from the box.
GROUPS['sparsebox'] = ('tests/lowering/test_sparse_box.py -n 4', [
    ('the pattern asked in the rows of the box',
     sub(SYM, '          lower[leadidx], upper[leadidx] = rows.start, rows.stop\n',
         '          lower[leadidx], upper[leadidx] = 0, len(rows)\n', 1)),
    ('the entry of a run\'s first row looked up in the rows of the box',
     sub(SYM, '      start = run.place - rngS * step\n',
         '      start = run.place - run.first * step\n', 1)),
    ('the pattern asked in the columns of the box',
     sub(SYM, '          runIdx[pos] = offset + i\n',
         '          runIdx[pos] = i\n', 1)),
    ('a column of the box held against the tensor\'s count',
     sub(SYM, "            cond = writer.op('eq', BOOL, idxvar, i, hint='cond')\n",
         "            cond = writer.op('eq', BOOL, idxvar, runIdx[pos], hint='cond')\n", 1)),
    ('the rows of a lane block without the shift of its index',
     sub(SYM, '      return range(*held)\n',
         '      return range(held[0] - lead.offset(), held[1] - lead.offset())\n', 1)),
])

GROUPS['amdflat'] = ('tests/lowering/test_flat_register_images.py -n 4', [
    ('a sparse chain asking the pattern from the block\'s start',
     sub(PKG / 'codegen.py', '                at = sparse(k, j)\n',
         '                at = sparse(k + kx, j)\n', 1)),
    ('its products placed by their count',
     sub(PKG / 'codegen.py', '                slot, lane = divmod(at, threads)\n',
         '                slot, lane = divmod(sum(map(len, slots.values()))'
         ' // M, threads)\n', 1)),
    ('its values taken from the window\'s start',
     sub(PKG / 'codegen.py',
         '                            cb[(j - start) * M + i], ab[(i, k + kx)])\n',
         '                            cb[(j - start) * M + i], ab.get((i, k)))\n',
         1)),
    ('the slot\'s last lane left out',
     sub(PKG / 'codegen.py', '            lanes = max(products) // M + 1\n',
         '            lanes = max(products) // M\n', 1)),
    ('the image read by the slot\'s number',
     sub(PKG / 'codegen.py',
         '            vB = B(writer, None, None, slot * threads)\n',
         '            vB = B(writer, None, None, slot)\n', 1)),
    ('a copy of several entries a lane taken for one of one',
     sub(MULTILINEAR, '                    for first, width in symbol.linear_runs or ():\n',
         '                    for first, width in ():\n', 1)),
    ('the lane and the slot of such a copy exchanged',
     sub(MULTILINEAR, '                            lane, slot = divmod(int(at) - first, width)\n',
         '                            slot, lane = divmod(int(at) - first, threads)\n',
         1)),
])

#: That what a kernel reads from shared memory it has written, asked of the
#: text of every lowering.
GROUPS['sharedwindows'] = ('tests/lowering/test_shared_windows.py -n 4', [
    ('a store taken for dead though loads read it',
     sub(FORWARD, '               and not read(n)\n', '', 1)),
    ('a window that is read counted as written',
     sub(Path('tests/harness/windows.py'),
         'if used and not any(written.search(line) for line in used):',
         'if not used:', 1)),
    ('a window compared with counted as written',
     sub(Path('tests/harness/windows.py'),
         '_START = r"(?:^|[;{)])\\s*"', '_START = r""', 1)),
    ('a copy counted for the window it reads',
     sub(Path('tests/harness/windows.py'),
         r'\(\s*(?:\([^;()]*\)\s*)?&?\s*{window}\b")', r'\([^;]*{window}\b")', 1)),
])

#: The copies of operands in shared memory that a guarded run makes, given up
#: where it ends.
GROUPS['guardedcopies'] = ('tests/lowering/test_guarded_copies.py -n 4', [
    ('a copy some elements made kept for all of them',
     sub(GEN, '      self._scopes.forget_copies(self._before)\n',
         '      pass\n', 1)),
    ('every element\'s copy given up with the guarded ones',
     sub(SCOPES, '                if before.get(obj) is not symbol\n'
                 '                and any(obj in table for table in outer)]:\n',
         '                if any(obj in table for table in outer)]:\n', 1)),
    ('a temporary\'s buffer given up like a copy',
     sub(SCOPES, '                if before.get(obj) is not symbol\n'
                 '                and any(obj in table for table in outer)]:\n',
         '                if before.get(obj) is not symbol]:\n', 1)),
    ('what the scope binds now looked up at the end of the run',
     sub(SCOPES, '    return dict(self._inv_tables[-1].items())\n',
         '    return self._inv_tables[-1]\n', 1)),
])

#: What an operation writes over the copy of a tensor, a merged run too, and a
#: part of a temporary, beside the group `stagedcopy`'s whole writes and
#: slices.
GROUPS['copywrites'] = ('tests/lowering/test_staged_operand_written.py -n 4', [
    ('a pointwise result left in the copy',
     sub(OPB, '        for make in (self._home_store, self._memory_store):\n',
         '        for make in (self._home_store,):\n', 1)),
    ('a pointwise result in the copy as if it began at the origin',
     sub(OPB, '            dest_bbox=dest.storage_box(),\n'
              '            dest_offset=dest.offset)\n', '            )\n', 1)),
    ('a slice in a copy laid out for the slices alone',
     sub(MLB, 'dest_bbox=self._buffer_box(dest_symbol, self._dest_obj, False),\n',
         'dest_bbox=self._plan.dest_union(self._dest_obj.tensor),\n', 1)),
    ('the zeros an assignment owes left out of the copy',
     sub(MLB, '    zero_box = (None if self._dest_obj.tensor.is_tmp\n'
              '                else self._assignment_zero_box())\n',
         '    zero_box = None\n', 1)),
    ('a part of a buffer addressed from its own origin',
     sub(MLB, '      return own, offset\n    return box, offset\n',
         '      return own, offset\n    return box, [0] * own.rank()\n', 1)),
    ('a buffer laid out from the origin of the part written first',
     sub(MLB, '    if view is None:\n      return own, offset\n',
         '    if view is None:\n'
         '      return self._temp_regs.data_view.get_bbox(), [0] * own.rank()\n',
         1)),
    ('a copy laid out anew by a store into a part of it',
     sub(STORE, '    if dest.data_view is None or '
                'dest.data_view.get_bbox() != buffer_bbox:\n',
         '    if True:\n', 1)),
    ('a copy in the table of what a merged run writes',
     sub(GEN, '    self._scopes.forget_copies(\n'
              '        {obj: symbol for obj, symbol in self._scopes.bound()'
              '.items()\n'
              '         if id(obj) not in targets})\n', '', 1)),
    ('a copy that a merged run only reads given up with those it writes',
     sub(GEN, '               if id(variant.stand_in.tensor) in written\n', '',
         1)),
    ('a merged run\'s pointer bound where a trip binds its copy',
     sub(POINTERS, '    self._scopes.add_symbol(dest, out=int(table is not None\n'
                   '                                          and dstype == '
                   'SymbolType.Global))\n',
         '    self._scopes.add_symbol(dest)\n', 1)),
])

#: The room of a copy, by the kind of copy.
GROUPS['stageroom'] = ('tests/lowering/test_stage_room.py -n 4', [
    ('a compressed operand copied cell by cell where it is transposed',
     sub(LOAD, '        self._tensor.is_dense()\n        and self._permute',
         '        self._permute', 1)),
    ('the room of one run for rows with a pad behind them',
     sub(LOAD, '        or self._dst_shape != self._read_shape):\n',
         '        ):\n', 1)),
    ('the room of the box for the stored entries',
     sub(LOAD, '      return self._dest.data_view.get_volume()\n'
               '    return self._loadsize\n',
         '      return self._dest.data_view.get_volume()\n'
         '    return self._dest.data_view.get_volume()\n', 1)),
])

#: A contraction whose boxes leave an index nothing to run over.
GROUPS['boxesapart'] = (
    'tests/lowering/test_boxes_apart.py tests/lowering/test_zero_product.py -n 4', [
    ('a contraction that sums nothing built over the range it leaves',
     sub(GEN, '        (ZeroBuilder.accepts, ZeroBuilder(*common)),\n', '', 1)),
    ('boxes that touch taken to meet',
     sub(DESCRIPTIONS, 'any(lo >= hi for lo, hi in ranges.values())',
         'any(lo > hi for lo, hi in ranges.values())', 1)),
    ('an operand of a sum of nothing taken for read',
     sub(DESCRIPTIONS, '    if self.sums_nothing():\n'
                       '      return {}, dest.storage_box()\n',
         '    if self.sums_nothing():\n'
         '      return ({op.tensor: op.storage_box() for op in self.ops},\n'
         '              dest.storage_box())\n', 1)),
    ('zeros written where a sum of nothing is added',
     sub(POINTWISE, '        if descr.add and self._scopes.get_symbol('
                    'dest.tensor) is not None:\n',
         '        if False:\n', 1)),
    ('the zeros kept to the rows the view states',
     sub(POINTWISE, ' dest.owed_zeros() or dest.storage_box()))\n',
         ' dest.storage_box()))\n', 1)),
])

#: The zeros a temporary holds in the elements that did not write it.
GROUPS['guardedtemporaries'] = (
    'tests/lowering/test_guarded_temporaries.py tests/lowering/test_section_plan.py -n 4', [
    ('a write under a condition taken to happen in every element',
     sub(PLAN, '        return frozenset(literal.key() for literal in '
               'descr.condition or ())\n', '        return frozenset()\n', 1)),
    ('a condition the use stands under taken for open',
     sub(PLAN, '                for tensor, version, negated, bit in under}\n',
         '                for tensor, version, negated, bit in ()}\n', 1)),
    ('a condition and its opposite taken for one',
     sub(PLAN, '                   if all(fell[tensor, version, bit] == '
               'negated\n',
         '                   if all(fell[tensor, version, bit]\n', 1)),
    ('one way for the conditions to fall looked at',
     sub(PLAN, 'itertools.product((False, True), repeat=len(left))',
         'itertools.product((False,), repeat=len(left))', 1)),
    ('of too many conditions every write counted',
     sub(PLAN, '            yield [one for one in writes if one[1] <= under]\n',
         '            yield list(writes)\n', 1)),
    ('the zeros left to a store that some elements do not run',
     sub(PLAN, '                self._zero_ahead.add(key)\n',
         '                self._zero_first.add(key)\n', 1)),
    ('the zeros never left to the first store',
     sub(PLAN, '            if ran and ran[0] is defined[0]:\n',
         '            if False:\n', 1)),
    ('a condition the kernel decides taken for decided everywhere',
     sub(PLAN, "            if getattr(getattr(flag, 'tensor', None), "
               "'is_tmp', False):\n", '            if False:\n', 1)),
    ('the zeros ahead over what the first store writes alone',
     sub(GEN, 'zeros_over(dest.tensor,\n                                         '
              'plan.dest_union(dest.tensor))',
         'zeros_over(dest.tensor, dest.storage_box())', 1)),
    ('the zeros ahead not written',
     sub(GEN, '            guard.ahead(built(zeros_over(dest.tensor,\n'
              '                                         '
              'plan.dest_union(dest.tensor))))\n', '            pass\n', 1)),
    ('the zeros put under the condition',
     sub(GEN, '    self._out.extend(instrs)\n',
         '    self._pending.extend(instrs)\n', 1)),
    ('a run that the zeros end',
     sub(GEN, '        guard.begin(descr)\n        for dest in descr.written():\n',
         '        if any(plan.zero_ahead(dest.tensor) for dest in descr.written()):\n'
         '          guard.flush()\n'
         '        guard.begin(descr)\n        for dest in descr.written():\n', 1)),
    ('the buffer of zeros laid out for the store behind them',
     sub(PLAN, '        if key in self._zero_first or key in self._zero_ahead:\n',
         '        if key in self._zero_first:\n', 1)),
])

#: What the guards of a trip ask for, read together at its head.
GROUPS['conditionsahead'] = (
    'tests/lowering/test_guarded_descriptions.py -n 4', [
        ('each guard reading its own number',
         sub(CONDITIONAL,
             '        value = None if self._ahead is None else self._ahead.value(symbol)\n',
             '        value = None\n', 1)),
        ('no fence behind the reads',
         sub(CONDITIONAL, "    if self._context.target.backend == 'cuda':\n",
             '    if False:\n', 1)),
        ('a fence that all lanes of the warp come to',
         sub(CONDITIONAL,
             '      builder.fence(FenceKind.SCHEDULE, lanes=self._num_threads)\n',
             '      builder.fence(FenceKind.SCHEDULE)\n', 1)),
        ('a number that the kernel computes read ahead of it',
         sub(GEN, '               if key not in written\n'
                  '               and tensor.addressing is not Addressing.SCALAR]\n',
             '               if tensor.addressing is not Addressing.SCALAR]\n', 1)),
    ])

#: A product under a guard: told how far its region is entered together before
#: it is planned, and planned for the first arrangement of its target that
#: those threads can run without their neighbors in the wave.
GROUPS['guardedproducts'] = ('tests/lowering/test_guarded_products.py -n 4', [
    ('a guard built without a word to its body',
     sub(CONDITIONAL, '    self._region = list(region)\n'
                      '    self._confine_region()\n',
         '    self._region = list(region)\n', 1)),
    ('a body handed back by a pass told nothing',
     sub(CONDITIONAL, '    self._region = list(instrs)\n'
                      '    self._confine_region()\n',
         '    self._region = list(instrs)\n', 1)),
    ('a plan that never looks at its region',
     sub(MULTILINEAR,
         '            if not reached_apart(self._asked_in_step(module, plan),\n'
         '                                 self._confined):\n',
         '            if True:\n', 1)),
    ('the nest for whatever a wave would issue together',
     sub(MULTILINEAR, '            legal -= {chosen}\n',
         '            legal = frozenset({Strategy.GENERIC})\n', 1)),
    ('a product told of its guard after it was planned',
     sub(MULTILINEAR, '        if self._planned:\n            raise InternalError(\n',
         '        if False:\n            raise InternalError(\n', 1)),
    ('a plan nobody notes',
     sub(MULTILINEAR, '        self._planned = True\n', '', 1)),
    ('a region further out taking back what a guard said',
     sub(MULTILINEAR, '        if scope >= self._confined:\n            return\n',
         '', 1)),
    ('a wave held apart in a region it enters together',
     sub(ABSTR, '  return asked is not None and asked > region\n',
         '  return asked is not None and asked >= region\n', 1)),
    ('`verify` with a comparison of its own',
     sub(Path('src/tensorforge/backend/opt/inspect.py'),
         '        if reached_apart(conv, max_barrier_scope):\n',
         '        if conv is not None and conv >= max_barrier_scope:\n', 1)),
])

# An operand is stored for a matrix path only where that path computes the
# whole product with it: what is asked before the order is offered, and the
# nest's own check.
GROUPS['preparedorders'] = ('tests/lowering/test_prepared_orders.py -n 4', [
    ('an operator read transposed laid out along its first axis',
     sub(MULTILINEAR, '        if (len(a_obj.get_actual_shape()) != 2\n'
                      "                or self._opdim_to_nks[0] != ['n0', 'k0']"
                      '):\n',
         '        if len(a_obj.get_actual_shape()) != 2:\n', 1)),
    ('an operator laid out beside a second operand no matrix path reads',
     sub(MULTILINEAR, '        if self._operands_decline():\n'
                      '            return False\n'
                      "        declines = getattr(module, 'declines', None)\n",
         "        declines = getattr(module, 'declines', None)\n", 1)),
    ('an operator laid out for a chain that hands its column back',
     sub(AMD_PATHS, '    return span.strategy is Strategy.DPP and '
                    'nothing_to_spread(shape.depth)\n',
         '    return False\n', 1)),
    ('no quads for one step, whoever computes it',
     sub(AMD_PATHS, '    return span.strategy is Strategy.DPP and '
                    'nothing_to_spread(shape.depth)\n',
         '    return nothing_to_spread(shape.depth)\n', 1)),
    ('no quads beside the chain, whatever it has to spread',
     sub(AMD_PATHS, '    return span.strategy is Strategy.DPP and '
                    'nothing_to_spread(shape.depth)\n',
         '    return span.strategy is Strategy.DPP\n', 1)),
    ('an operator split for an emulated tile that declines the window',
     sub(AMD_PATHS, ' or fit.op.k != width or head % width:\n',
         ' or fit.op.k != width:\n', 1)),
    ('halves stored for a product the nest computes',
     sub(MULTILINEAR, '                        or reader._operands_decline()\n',
         '', 1)),
    ('the nest reads whatever order it meets',
     sub(MULTILINEAR, '            self._check_read_by_coordinate()\n',
         '            pass\n', 1)),
])

# What a product computes on the lanes past its rows is no zero where a matrix
# path, a weight its rows share or a lane of several rows computes it, and
# neither the destination nor a later reader may take it for one.
GROUPS['pastrows'] = (
    'tests/lowering/test_lanes_past_rows.py tests/lowering/test_full_lane_tails.py '
    'tests/pir/test_promised_zeros.py -n 4', [
        ('a matrix path taken to compute the lanes of its rows alone',
         sub(MULTILINEAR, '                self._every_lane = True\n',
             '                self._every_lane = False\n', 1)),
        ('a matrix path taken to hold its reads to the rows',
         sub(MULTILINEAR,
             '                self._factor_past = (not ops.a_resident and '
             'ops.A_slot is None\n'
             '                                     and ops.A_block2d is None)\n',
             '                self._factor_past = False\n', 1)),
        ('an order of the path\'s own taken for one without cells past the '
         'rows',
         sub(MULTILINEAR,
             '                self._factor_past = (not ops.a_resident and '
             'ops.A_slot is None\n'
             '                                     and ops.A_block2d is None)\n',
             '                self._factor_past = True\n', 1)),
        ('a weight the rows of a gathered step share taken for a zero past '
         'them',
         sub(MULTILINEAR,
             '                        past |= live[-1] + 1 < (s + 1) * block\n',
             '', 1)),
        ('a weight the rows of a diagonal share taken for a zero past them',
         sub(MULTILINEAR,
             '        self._factor_past = (self._diagonal_past(diagonal)\n',
             '        self._factor_past = (False\n', 1)),
        ('the rows of the sum a diagonal leaves out taken for zeros',
         sub(MULTILINEAR,
             '        return (self._ns[0][1] < self._ks[0][1]\n'
             '                or not self._zero_past(',
             '        return (not self._zero_past(', 1)),
        ('the rows a register image has past the sum taken for zeros',
         sub(MULTILINEAR,
             '        return (self._ns[0][1] < self._ks[0][1]\n'
             "                or not self._zero_past(1, "
             "self._opdim_to_nks[1].index('k0')))\n",
             '        return self._ns[0][1] < self._ks[0][1]\n', 1)),
        ('the factor past the rows never asked for',
         sub(MULTILINEAR,
             '        if op == 0 and self._factor_past:\n'
             '            return False\n', '', 1)),
        ('the rows a lane computes ahead of the window left out',
         sub(MULTILINEAR,
             '            if not every_lane and self._ns[i][0] % '
             'self._lead_width == 0:\n',
             '            if not every_lane:\n', 1)),
        ('the readers of the image told before the product is written',
         sub(MULTILINEAR,
             '            self._dest.zero_past = not any(\n'
             '                past for _, past in self._beside().values())\n',
             '            pass\n', 1)),
        ('the epilogue told before the product is written',
         sub(MULTILINEAR,
             '                                   beside=self._beside)\n',
             '                                   beside=(lambda told=self.'
             '_beside(): told))\n', 1)),
        ('zeros promised whatever the product left',
         sub(PROMISE, '            if image.zero_past:\n',
             '            if True:\n', 1)),
        ('a lane of several rows never held to the range',
         sub(EPILOGUE,
             '                if (not (before or past) or not isinstance(var, '
             'LeadIndex)\n',
             '                if (not (before or past) or not isinstance(var, '
             'LeadIndex)\n'
             '                        or var.width != 1\n', 1)),
        ('a vector across the end of the range held to it whole',
         sub(EPILOGUE,
             '                if all(at % width == 0 for _, at in bounds):\n',
             '                if True:\n', 1)),
        ('the rows of a block of vectors counted as its lanes',
         sub(EPILOGUE, '                end = start + var._block * width\n',
             '                end = start + var._block\n', 1)),
        ('the rows a window offers taken for the ones the product reads',
         sub(MULTILINEAR,
             '        return int(end + self._eff_offset(op, axis))\n',
             '        region = self._ops[op]\n'
             '        return int(region.offset[axis] '
             '+ region.bbox.upper()[axis])\n', 1)),
        ('the rows of a slice counted from the first of its image',
         sub(MULTILINEAR,
             '        return int(end + self._eff_offset(op, axis))\n',
             '        return int(end)\n', 1)),
        ('a step of the sum taken for a row of the result',
         sub(MULTILINEAR,
             '        _, end = (self._ns[index] if index >= 0\n'
             '                  else self._ks[-index - 1])\n',
             '        _, end = self._ns[index]\n', 1)),
        ('the numbers of an operator looked for behind its window alone',
         sub(MULTILINEAR,
             '        first[axis] = self._end_of_rows(0, axis)\n',
             '        first[axis] = end[axis]\n', 1)),
        ('the cells an operand has past the product\'s rows read',
         sub(SYM, '    return range(first, self._data_end(\n'
                  '        lead, first + self.data_view.get_dim_size(leadidx)))\n',
             '    return range(first, first + self.data_view.get_dim_size(leadidx))\n', 1)),
        ('a read held to the rows not said to be',
         sub(SYM, '    if read and (valid is not None or lead.unstored):\n',
             '    if read and lead.unstored:\n', 1)),
        ('a read of every lane taken for one held to the rows',
         sub(PASSES, "    if stored is not None or s.attr('unstored'):\n",
             '    if stored is not None:\n', 1)),
    ])

# A packed tensor that is both operands of a product is read by its rows and by
# its entries, each from a copy filled so; and a product of nothing has no
# block to lay out.  An operator is laid out for its first factor only where
# it is no other one.
GROUPS['readtwice'] = ('tests/lowering/test_operand_read_twice.py -n 4', [
    ('an operator in the order of a matrix path for the first factor alone',
     sub(MULTILINEAR, '        if (module is None or self._reads_again(sym)\n',
         '        if (module is None\n', 1)),
    ('its rows interleaved for the first factor alone',
     sub(MULTILINEAR,
         '                or not self._ops or self._ops[0].symbol is not sym\n'
         '                or self._reads_again(sym)):\n',
         '                or not self._ops or self._ops[0].symbol is not sym'
         '):\n', 1)),
    ('an order by slots offered to an operation that squares the operator',
     sub(MULTILINEAR, '                and not user._reads_again(sym)\n', '',
         1)),
    ('an operator packed for the first factor alone',
     sub(MULTILINEAR,
         '                or self._ops[0].symbol is not sym\n'
         '                or self._reads_again(sym)):\n',
         '                or self._ops[0].symbol is not sym):\n', 1)),
    ('a copy filled the other way taken for the one asked for',
     sub(MLB, '    if copy.flat != self._filled_flat(i, lead_pos):\n'
         '      return False\n', '', 1)),
    ('how a copy is filled not noted',
     sub(MLB, ', list(shift),\n                flat=linearize)',
         ', list(shift))', 1)),
])

# A packed operand's copy in shared memory is on the lanes that read it.
GROUPS['sharedrun'] = ('tests/lowering/test_sparse_layout.py -n 4', [
    ('a copy in shared memory on the lanes that filled it',
     sub(SYM, 'self.stype not in (SymbolType.Global, SymbolType.SharedMem)',
         'self.stype is not SymbolType.Global', 1)),
    ('a run that starts inside a slot claimed as one that does not',
     sub(SYM, '        or not isinstance(index, int) or index % (threads * vec)'
         ' != 0):\n', '        or not isinstance(index, int)):\n', 1)),
    ('the chain silent about how many lanes read the operand',
     sub(MULTILINEAR, '                        writer, self._context, var, k,\n'
         '                        threads=self._num_threads)\n',
         '                        writer, self._context, var, k)\n', 1)),
])

GROUPS['foldzeros'] = ('tests/lowering/test_fold_zeros.py -n 4', [
    ('what a box leaves out ahead of it is no zero',
     sub(DESCRIPTIONS, '    return any(lower[d] > 0 or (d < len(shape) and '
                       'upper[d] < shape[d])\n',
         '    return any((d < len(shape) and upper[d] < shape[d])\n', 1)),
    ('what a box leaves out behind it is no zero',
     sub(DESCRIPTIONS, '    return any(lower[d] > 0 or (d < len(shape) and '
                       'upper[d] < shape[d])\n',
         '    return any(lower[d] > 0\n', 1)),
    ('what a box leaves out along an axis the fold keeps',
     sub(DESCRIPTIONS, '    self.zeros = (self._leaves_out(var, self.dims) '
                       'if zeros is None\n',
         '    self.zeros = (self._leaves_out(var, range(rank)) '
         'if zeros is None\n', 1)),
    ('a slice that ends where its tensor does',
     sub(DESCRIPTIONS, '    shape = [] if var.sliced else '
                       'list(var.tensor.shape)\n',
         '    shape = list(var.tensor.shape)\n', 1)),
    ('the views say it where the frontend does',
     sub(DESCRIPTIONS, '    self.zeros = (self._leaves_out(var, self.dims) '
                       'if zeros is None\n',
         '    self.zeros = (self._leaves_out(var, self.dims) '
         'if not zeros\n', 1)),
    ('a fold into a scratch that forgets the zero',
     sub(LEGALIZE, '                          prefer_align=d.prefer_align, '
                   'zeros=d.zeros)]\n',
         '                          prefer_align=d.prefer_align)]\n', 1)),
    ('a fold of a stack that forgets the zero',
     sub(STACKING, 'prefer_align=d.prefer_align, zeros=d.zeros)\n',
         'prefer_align=d.prefer_align)\n', 1)),
    ('a member of a family that forgets the zero',
     sub(ANTIUNIFY, "                              getattr(descr, "
                    "'prefer_align', False),\n"
                    '                              zeros=descr.zeros)\n',
         "                              getattr(descr, "
         "'prefer_align', False))\n", 1)),
    ('a fold with the zero and one without it are alike',
     sub(ANTIUNIFY, "getattr(descr, 'prefer_align', False)), descr.zeros)\n",
         "getattr(descr, 'prefer_align', False)))\n", 1)),
    ('the instruction is not told',
     sub(POINTWISE, 'self._num_threads, zeros=descr.zeros))\n',
         'self._num_threads))\n', 1)),
    ('only a lane without a row brings the zero',
     sub(REDUCTION, '        acc = (writer.const(self._start(), acc_type)\n'
                    '               if self._zeros and not rest else None)\n',
         '        acc = None\n', 1)),
    ('a loop that starts from the identity',
     sub(REDUCTION, 'inits=(self._start(),),\n',
         'inits=(self._neutral(),),\n', 1)),
    ('every fold starts from a zero',
     sub(REDUCTION, '        return 0.0 if self._zeros else '
                    'self._neutral()\n',
         '        return 0.0\n', 1)),
    ('the padding of a column is a zero',
     sub(YATETO, '      if extents and not view.sliced and '
                 'view.tensor.bbox.upper()[0] >= extents[0]:\n',
         '      if False:\n', 1)),
    ('the rows of a tensor are never left out',
     sub(YATETO, '      if extents and not view.sliced and '
                 'view.tensor.bbox.upper()[0] >= extents[0]:\n',
         '      if extents and not view.sliced:\n', 1)),
    ('a slice goes as far as its tensor',
     sub(YATETO, '      extents = list(upper if view.sliced else '
                 'view.tensor.shape)\n',
         '      extents = list(view.tensor.shape)\n', 1)),
    ('what a description says of the extents is not read',
     sub(YATETO, "zeros=self._leaves_out(args[0], dims, "
                 "d.get('extents'))))\n",
         'zeros=self._leaves_out(args[0], dims, None)))\n', 1)),
    ('the rows ahead of a box are not looked for',
     sub(YATETO, '    return any(lower[axis] > 0 or upper[axis] < '
                 'extents[axis] for axis in dims)\n',
         '    return any(upper[axis] < extents[axis] for axis in dims)\n',
         1)),
])

GROUPS['closingzeros'] = (
    'tests/lowering/test_closing_zeros.py -n 4', [
    ('the zeros left to the assignment whatever is asked',
     sub(MLB, 'or not self._context.get_user_options().closing_zeros',
         'or True', 1)),
    ('the zeros in the last store whatever is asked',
     sub(MLB, 'or not self._context.get_user_options().closing_zeros',
         'or False', 1)),
    ('zeros behind the rows a term has of its own',
     sub(MLB, '    return held.rank() == box.rank() and all(\n'
         '        hl <= bl and bu <= hu for',
         '    return held.rank() == box.rank() and all(\n'
         '        True for', 1)),
    ('no zeros within the rows of the term',
     sub(MLB, 'if (self._add and not closes) or',
         'if self._add or', 1)),
    ('a store that has them in its box and does not write them',
     sub(MLB, 'zero_fill=closes or not self._add',
         'zero_fill=not self._add', 1)),
    ('every term writes them',
     sub(PLAN, 'return (self._last_write.get(key) is descr\n'
         '                and key', 'return (True\n                and key',
         1)),
    ('the first write taken for the last',
     sub(PLAN, 'self._last_write[id(tensor)] = descr',
         'self._last_write.setdefault(id(tensor), descr)', 1)),
    ('a condition not looked at',
     sub(PLAN, '                and key not in self._guarded_writes\n',
         '', 1)),
    ('pieces of a tensor taken for terms',
     sub(PLAN, '                and self._accumulation_chain(key)\n'
         '                and not', '                and not', 1)),
    ("the caller's rows taken for an assignment's",
     sub(PLAN, '                and not self._write_adds[key][0][0])',
         '                )', 1)),
    ('a chain on the matrix unit that wants none of it',
     sub(Path('src/tensorforge/backend/instructions/compute/multilinear.py'),
         'or store._zero_fill and not store.closes', 'or store._zero_fill',
         1)),
    ('asked of every vendor',
     sub(OPTIONS, "        rule=lambda target: target.hw.vendor == 'nvidia',\n"
                  "        env='TF_CLOSING_ZEROS'",
         "        rule=lambda target: True,\n        env='TF_CLOSING_ZEROS'",
         1)),
])

#: A sparse operand that the lanes read in a loop: at one address where that
#: reaches all the loop goes through, and else the entry a trip is at.
GROUPS['sparsewindows'] = ('tests/lowering/test_sparse_windows.py -n 6', [
    ('no window read at one address',
     sub(SYM, '      if runs is not None:\n'
              '        return self._read_runs(writer, context, index, '
              'leadidx, box, runs)\n', '', 1)),
    ('the window of a loop taken to begin at its dimension\'s first entry',
     sub(SYM, '    return [w[0] for w in window], [w[-1] + 1 for w in window]'
              '\n',
         '    return [0 for w in window], [w[-1] + 1 for w in window]\n', 1)),
    ('the address counted from the first trip\'s number twice',
     sub(SYM, '                         start - sum(s * l for _, s, l, _ in '
              'others), at)\n',
         '                         start, at)\n', 1)),
    ('the step along a loop left out',
     sub(SYM, '        validx = writer.op(\'add\', INDEX, validx, x if s == 1 '
              'else\n'
              '                           writer.op(\'mul\', INDEX, x, s, '
              'hint=\'a\'), hint=\'a\')\n',
         '        validx = writer.op(\'add\', INDEX, validx, x, hint=\'a\')\n',
         1)),
    ('rows apart read side by side',
     sub(SYM, '      at = idxvar if step == 1 else writer.op(\'mul\', INDEX, '
              'idxvar, step,\n'
              '                                              hint=\'a\')\n',
         '      at = idxvar\n', 1)),
    ('rows apart in one read of the explicit vector',
     sub(SYM, '        apart=lead.width == 1 and not '
              '_explicit_simd_writer(writer))\n', '        apart=True)\n', 1)),
    ('the reads of a loop\'s last trips not held against the storage\'s end',
     sub(SYM, '            (0, s * (u - l)) for _, s, l, u in others]\n',
         '            (0, 0) for _, s, l, u in others]\n', 1)),
    ('the reads of the first lanes not held against the storage\'s begin',
     sub(SYM, '        if volume is not None and 0 <= lo and hi < volume:\n',
         '        if volume is not None and hi < volume:\n', 1)),
    ('a loop whose index picks an arm left to Intel\'s compiler',
     sub(TARGET, '        write_out_picks=True,\n', '', 1)),
    ('the pass that writes it out not run',
     sub(PIPE, '    if picks is not None:\n', '    if False:\n', 1)),
])

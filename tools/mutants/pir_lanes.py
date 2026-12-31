# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the lanes of a body hold, and what one asks of another: images, pins,
broadcasts, guards (`tests/pir`)."""

from pathlib import Path

from .edits import sub
from .files import (ABSTR, BATCHLOOP, BUILD, CUDA_LEXIC, EMIT, FLOW, HIP_LEXIC,
                    IGC_LISTING, LOAD, MLB, OPTIONS, ORACLE, PASSES, PIPE,
                    SPMD_H, SYCL_LEXIC, SYM, TARGET, VALUES, WRITER)

GROUPS = {
    'regimage': ('tests/pir/test_distribution.py', [
        ('the packing counted as part of the distribution',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '      coords.append(int(idx) // self.lead_width '
             'if position == 0 else int(idx))',
             '      coords.append(int(idx))')),
        ('a replicating pair of axes taken as a bijection',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '  return layout if layout.tiles(num_threads) else None',
             '  return layout')),
        ('the broadcast index divided by the wave on every axis',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '              axis = self.lane_axis(dim)\n'
             '              bc_index[dim] = LeadIndex(',
             '              axis = LaneAxis(self.num_threads, 1)\n'
             '              bc_index[dim] = LeadIndex(')),
        ('an image with no axes read as though it had them',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '        if len(self.lead_dims) > 1 and '
             'self.register_layout() is None:',
             '        if False:')),
        ('every axis given stride one',
         sub(Path('src/tensorforge/backend/temporaries.py'),
             '            out.append(stride)\n            stride *= block',
             '            out.append(1)\n            stride *= block')),
        ('the slot run counted once per axis',
         sub(Path('src/tensorforge/backend/temporaries.py'),
             "                    block, getattr(self, '_lead_width', 1))",
             "                    block, getattr(self, '_lead_width', 1)) "
             "* DataView.lead_lanes(\n"
             "                    None, _explicit_simd(self._context), "
             "self._num_threads)")),
        ('lane blocks that do not divide the wave admitted',
         sub(Path('src/tensorforge/backend/temporaries.py'),
             '        if self._num_threads and self._num_threads % product != 0:',
             '        if False:')),
        ('a packed image on two axes given an owner anyway',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    if self.lead_width > 1 and len(self.lead_dims) > 1:\n'
             '      return ()',
             '    if False:\n      return ()')),
        ('an undeclared lead index read as unspread',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    if dim not in self.lead_dims:\n      return self.num_threads',
             '    if dim not in self.lead_dims:\n      return 1')),
        ("the axis's replication read where its block was meant",
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    return layout.axis(self.lead_dims.index(dim)).block',
             '    return layout.axis(self.lead_dims.index(dim)).stride')),
        ('slots counted in elements rather than in blocks',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '    span = block * lead_width',
             '    span = lead_width')),
        ('positions read as axes where none were stated',
         sub(Path('src/tensorforge/backend/symbol.py'),
             '      if len(self.lead_dims) != 1:\n        return None\n'
             '      axes = (LaneAxis(self.num_threads, 1),)',
             '      axes = tuple(LaneAxis(self.num_threads, 1)\n'
             '                   for _ in self.lead_dims)')),
    ]),

    # Which lanes a register image has its dimensions on under a two-level
    # lead, who may be handed one, and the refusal of an address on others.
    'imagelanes': ('tests/pir/test_image_lanes.py', [
        ("an address on other lanes than the image's taken as it is",
         sub(SYM,
             '    if self._in_lanes(dim, lead_index, simd):\n      return\n',
             '    return\n')),
        ("the stride left out of whose lanes they are",
         sub(SYM, '    return wanted == held or (simd',
             '    return wanted.block == held.block or (simd')),
        ('a narrower vector refused',
         sub(SYM, '(simd and wanted.stride == held.stride',
             '(False and wanted.stride == held.stride')),
        ('an image whose lanes nobody stated taken to lie on all of them',
         sub(SYM, '    return (None if layout is None\n'
                  '            else layout.axis(self.lead_dims.index(dim)))\n',
             '    return ((LaneAxis(self.num_threads, 1) if dim in '
             'self.lead_dims else None)\n'
             '            if layout is None\n'
             '            else layout.axis(self.lead_dims.index(dim)))\n')),
        ('a whole round further taken for another lane',
         sub(SYM, '      if lead_shift % axis.block:\n',
             '      if lead_shift:\n')),
        ('a part of a round further taken for the same lane',
         sub(SYM, '      if lead_shift % axis.block:\n', '      if False:\n')),
        ('an element of no known lane read from every lane\'s own registers',
         sub(SYM, '          elif any(unwrap_lead(index[dim]) is None '
                  'for dim in self.lead_dims):\n', '          elif False:\n')),
        ('columns on all lanes not broadcast to the blocks that want them',
         sub(SYM, '          if len(moved) == 1 and variable is None:\n',
             '          if False:\n')),
        ('the columns on the blocks only where they stand behind the rows',
         sub(MLB, '    if 1 in target:\n      return target.index(1)\n',
             '    if list(target[lead_pos + 1:lead_pos + 2]) == [1]:\n'
             '      return lead_pos + 1\n')),
        ('an image offered to an operand by its first dimension alone',
         sub(MLB,
             '    return ((image.lead_dims, image.lead_axes) == wanted\n',
             '    return (image.lead_dims[:1] == wanted[0][:1]\n')),
        ('an image over several sub-groups offered to a broadcast in one',
         sub(MLB, '              and (group is None\n'
                  '                   or image.register_layout().block_span()'
                  ' <= group))\n', '              )\n')),
        ('a sum begun from an image with its rows on all lanes',
         sub(MLB, '             or self._split_axes() is not None)):\n',
             '             or False)):\n')),
        ('a window staged with its columns on the blocks of the tensor',
         sub(MLB, '    if second is not None and '
                  'self._ops[i].offset[second] % blocks:\n',
             '    if False:\n')),
        ('a window offered the image of the whole tensor',
         sub(MLB, '    if second is not None and offset[second] % blocks:\n',
             '    if False:\n')),
    ]),

    # What comes of a cross-lane read, pinned ahead of the lane guard it
    # enters: what is a guard, what leads there, where a pin stands, who has
    # them, and the check behind them.
    'pins': ('tests/pir/test_crosslane_pins.py', [
        ('the asm a mere use of the value',
         sub(SPMD_H, '(" " : "+rw"(x));', '(" " :: "rw"(x));')),
        ('the source of the asm let go at it',
         sub(SPMD_H, '    __asm__ volatile("" : : "rw"(taken));\n', '')),
        ('an asm IGC leaves out',
         sub(SPMD_H, '(" " : "+rw"(x));', '("" : "+rw"(x));')),
        ('a constraint IGC does not take',
         sub(SPMD_H, '(" " : "+rw"(x));', '(" " : "+r"(x));')),
        ("the asm in the host's pass",
         sub(SPMD_H, '#else\n  (void)x;\n',
             '#else\n  __asm__ volatile(" " : "+rw"(x));\n')),
        ('a pinned bool',
         sub(SPMD_H, '  static_assert(!std::is_same_v<T, bool>, '
                     '"a pin takes a number");\n', '')),
        ('a vector handed to the asm whole',
         sub(SPMD_H, '  if constexpr (sizeof(T) <= 8) {\n',
             '  if constexpr (sizeof(T) <= 64) {\n')),
        ('a vector pinned and not put back',
         sub(SPMD_H, '      pin(element);\n      x[k] = element;\n',
             '      pin(element);\n')),
        ('the pins without the header that declares them',
         sub(SYCL_LEXIC, '      if (self.pins or\n', '      if (False or\n')),
        ('the header whatever the option says',
         sub(Path('src/tensorforge/common/context.py'),
             'bool(_pin_crosslane(self))', 'True')),
        ('the header by the option and not by the compiler',
         sub(Path('src/tensorforge/common/context.py'),
             'bool(_pin_crosslane(self))',
             "self._options.crosslane_pins != 'none'")),
        ('a compiler that does without the pins not asked for',
         sub(ABSTR, "where = 'none' if revision in UNPINNED_REVISIONS else",
             "where = 'none' if False else")),
        ('no pins for a compiler nothing says the version of',
         sub(ABSTR, "where = 'none' if revision in UNPINNED_REVISIONS else",
             "where = 'none' if revision in ('', *UNPINNED_REVISIONS) else")),
        ('a compiler named by all of its revision',
         sub(ABSTR, "(intel_neo_revision() or '').split('.')[0]",
             "(intel_neo_revision() or '')")),
        ('the compiler before what is asked for',
         sub(ABSTR, "  if where == 'auto':\n    from tensorforge.toolchain import "
                    "intel_neo_revision\n",
             "  if where != 'none':\n    from tensorforge.toolchain import "
             "intel_neo_revision\n")),
        ('a predicate no guard',
         sub(VALUES, '            (s.op != Op.YIELD and self.masked)\n',
             '            False\n')),
        ('the start of a loop of the lane\'s own read ahead of it',
         sub(VALUES, '            or (self.splits and s.op != Op.IF)\n', '')),
        ('a condition in raw text no guard',
         sub(VALUES, '                and _CONDITIONAL.search(s.text)))\n',
             '                and False))\n')),
        ('a select no guard',
         sub(VALUES, "(s.op in ('select', 'and', 'or')", "(s.op in ('and', 'or')")),
        ('the right of a conjunction no guard',
         sub(VALUES, "(s.op in ('select', 'and', 'or')", "(s.op in ('select', 'or')")),
        ("a select's first arm taken for its condition",
         sub(VALUES, '(fact.arms and i > 0)', '(fact.arms and i > 1)')),
        ('what a predicated load has instead not read under the predicate',
         sub(VALUES, "        asked.append((s.attr('other'), under))\n", '')),
        ("an element's mask taken for a guard",
         sub(VALUES, "(bool(s.regions) and s.attr('guard') != 'element'\n",
             '(bool(s.regions)\n')),
        ('a condition the multiplication agrees on taken for a guard',
         sub(FLOW, '        if v.uniformity < Uniformity.MULT:\n            return False\n',
             '        if v.uniformity <= Uniformity.MULT:\n            return False\n')),
        ('a condition out of registers taken for one the lanes agree on',
         sub(VALUES, '        alike = _Alike(defs)\n',
             '        alike = (lambda v: not isinstance(v, Value)\n'
             '                 or v.uniformity > Uniformity.LANE)\n', 1)),
        ('a branch on such a condition taken for one all lanes take',
         sub(VALUES, '                            or not all(map(alike, _asked(s)))))\n',
             '                            ))\n', 1)),
        ('what a loop carries taken for the same in every lane',
         sub(VALUES, 'itertools.chain(s.target, *(r.args for r in s.regions))',
             's.target', 1)),
        ('a register stored to ahead of the guard that loads it',
         sub(VALUES, '        under = max(under, *(held for held, taken in self._loaded.items()\n'
                     '                             if taken & fact.fills), 0)\n', '')),
        ('what a register holds not followed',
         sub(VALUES, '        if self.filled & fact.takes:\n',
             '        if False:\n')),
        ('what one arm left in a register forgotten',
         sub(VALUES, '        self.filled = functools.reduce(operator.or_,\n'
                     '                                       (filled for _, filled in ends))\n',
             '        self.filled = before[1]\n')),
        ('a register followed as a whole',
         sub(VALUES, '            apart = all(bits is not None for _, _, bits in accesses)\n',
             '            apart = False\n', 1)),
        ('a loop that nothing counts taken for its first trip',
         sub(VALUES, '            if not bounds[2] or not all(type(x) is int for x in bounds):\n'
                     '                return None\n',
             '            if not bounds[2] or not all(type(x) is int for x in bounds):\n'
             '                bounds = 0, 1, 1\n', 1)),
        ('the elements of the first trip taken for those of them all',
         sub(VALUES, '            trips.append(range(*bounds))\n',
             '            trips.append(range(*bounds)[:1])\n', 1)),
        ('two numbers stored at once taken for the first of them',
         sub(VALUES, '            bits |= ((1 << _width(value, False)) - 1) << first\n',
             '            bits |= 1 << first\n', 1)),
        ('the indices of an element added up whatever the shape',
         sub(VALUES, '            first = _flat(s.args[0], [self.seen.value(i, at) for i in index])\n',
             '            first = sum(self.seen.value(i, at) for i in index)\n', 1)),
        ('the elements of two registers taken for the same',
         sub(VALUES, '            free += (max(bits.bit_length() for _, _, bits in accesses)\n'
                     '                     if apart else 1)\n', '', 1)),
        ('the slots a register spills to not followed',
         sub(VALUES, '        elif not (a.space is MemSpace.SHARED and value and a.base.id in own):\n',
             '        else:\n')),
        ('a value written in place not followed',
         sub(VALUES, '                self.loose.update(fact.written)\n', '')),
        ('a loop walked for its first trip alone',
         sub(VALUES, '            if (self.loose <= loose and self.filled == filled\n'
                     '                    and after == args):\n', '            if True:\n')),
        ('the values a loop carries taken for one',
         sub(VALUES, '        apart = (s.op == Op.FOR and', '        apart = (False and')),
        ('a load under a predicate from a register passed over',
         sub(VALUES, "                elif not s.attr('pinned'):\n                    self._met(None, s)\n",
             '')),
        ('a pin in the loop rather than ahead of it',
         sub(VALUES, "            return self.facts.behind(v) or around[0]\n"
                     '        return around[0]\n',
             "            return self.facts.behind(v) or around[0]\n"
             '        return around[-1]\n')),
        ('a sum pinned ahead of the loop that adds to it',
         sub(VALUES, '        if v.id in self.facts.mutable:\n', '        if False:\n')),
        ('a pin kept that has nothing left to do',
         sub(VALUES, '                       if (id(s), v.id) in walk.needed)\n',
             '                       )\n')),
        ('the place behind the definition not taken',
         sub(VALUES, "        if where == 'definition':\n", '        if False:\n')),
        ('what several pins feed left to the guard',
         sub(VALUES, '    facts = _with_pins(_Gathered, facts, where)\n', '')),
        ('one pin taken for several',
         sub(VALUES, 'len(pins) > 1', 'len(pins) > 0')),
        ('two pins taken for few',
         sub(VALUES, 'len(pins) > 1', 'len(pins) > 2')),
        ('what comes out of a pin taken to come of none',
         sub(VALUES, '        self.only[v.id] = v.id\n', '')),
        ('two terms of one pin taken for a pin each',
         sub(VALUES, 'self.only.update((t, min(pins)) for t in fact.gives)',
             'self.only.update((t, t) for t in fact.gives)')),
        ('a load that pins what it takes taken to pin nothing',
         sub(VALUES, "        if fact.takes and s.attr('pinned'):\n            pins.add(s.target[0].id)\n",
             '')),
        ('the sum over the trips of a loop taken for one term',
         sub(VALUES, '        if self.path[-1].op != Op.FOR:\n', '        if True:\n')),
        ('a condition on several pinned values pinned',
         sub(VALUES, '        if fact.truth:\n            return False\n', '')),
        ('the check passing over what it finds',
         sub(VALUES, '    _Loose(facts, refuse).walk()\n',
             '    _Loose(facts, lambda v, s: None).walk()\n')),
        ('a read only some lanes make let through',
         sub(VALUES, '    if facts.partial:\n', '    if False:\n')),
        ('a read under a condition of its own taken for one all lanes make',
         sub(VALUES, '        if fact.crosses and under:\n',
             '        if fact.crosses and guards:\n')),
        ('the asm of a load not written',
         sub(EMIT, "                if s.attr('pinned'):\n"
                   '                    self.writer(PIN.format(raw))\n', '')),
        ('a pinned load written as one with its select',
         sub(EMIT, "                     or bool(s.attr('pinned'))))\n",
             '                     ))\n')),
        ('the check left out of the pipeline',
         sub(PIPE, '        pm.add(CheckPins())\n', '')),
        ('a pass behind the pins let through',
         sub(PIPE, "('scheduled', 'pinned') if pin_crosslane else ('scheduled',)",
             "('scheduled',)")),
        ('the pins with the register blocks as values alone',
         sub(ABSTR, "  return '' if where == 'none' else where\n",
             "  return ('' if where == 'none' or not\n"
             "          context.get_user_options().register_values else where)\n")),
        ('pins where the other SYCL compiler has not been tried',
         sub(ABSTR, "          or getattr(context.target, 'backend', '') != 'oneapi'):\n",
             '          or False):\n')),
    ]),

    # Under an explicit vector a broadcast is an element read out of the
    # vector the lanes make up; an element that keeps its lanes needs a slot
    # axis to come from.
    'lanebroadcast': ('tests/pir/test_layout.py', [
        ('the broadcast read out of no vector',
         sub(PASSES, '                    n = vec.lane_span()\n',
             '                    n = None\n', 1)),
        ('the broadcast read past the lanes the value spans',
         sub(PASSES, '                    n = vec.lane_span()\n',
             '                    n = vec.lane_span() + 1\n', 1)),
        ('an element kept on its lanes taken for a broadcast',
         sub(PASSES, '                if (n is None and vec.distributed and out.layout is not None\n'
             '                        and not out.distributed):\n',
             '                if (n is None and vec.distributed):\n', 1)),
    ]),

    # A synchronous copy's wide accesses state what they prove about their
    # addresses: bytes where the promise covers the access, the relaxed
    # spelling where it does not.
    'hopclaims': ('tests/pir/test_hop_claims.py', [
        ("the copy's load without its claim",
         sub(LOAD, 'nontemporal=_nt, layout=_l, align=_sa)',
             'nontemporal=_nt, layout=_l)', 1)),
        ("the copy's store without its claim",
         sub(LOAD, 'writer.store(_d, value, lhs, align=_da)',
             'writer.store(_d, value, lhs)', 1)),
        ('an operand without a promise claimed at the width',
         sub(LOAD, '    if claim == RELAXED or claim < width * symbol.get_fptype().size():\n'
             '      return RELAXED\n    return claim\n',
             '    if claim == RELAXED:\n      return RELAXED\n'
             '    return max(claim, width * symbol.get_fptype().size())\n', 1)),
        ('a promised operand read through the relaxed type',
         sub(LOAD, '    if claim == RELAXED or claim < width * symbol.get_fptype().size():\n'
             '      return RELAXED\n    return claim\n',
             '    return RELAXED\n', 1)),
        ('a lowering without the relaxed type copying past its promise',
         sub(LOAD, '    proven = (self._use_cuda_memcpy\n'
             '              or not self._context.target.relaxed_vectors)\n',
             '    proven = self._use_cuda_memcpy\n', 1)),
        ('the explicit vector taken for a lowering without the relaxed type',
         sub(TARGET, '        return not self.sycl or self.explicit_simd\n',
             '        return not self.sycl\n', 1)),
    ]),

    'lanemerge': ('tests/pir/test_lane_merge.py', [
        ('a region finer than a bank refused again',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/exchange_codegen.py'),
             "        callee = f'tensorforge::laneMerge<{select.mask}ULL>'",
             '        return None')),
        ('the mask built from the wrong side of the region',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             '        return sum(1 << lane for lane in self.lanes)',
             '        return sum(1 << lane for lane in self.lanes) >> 1')),
    ]),

    # A declaration (`IRBuilder.declare`) not the same on every lane, whatever
    # its uniformity: written through a reference -- AMD's DPP chain adds each
    # lane's products into its accumulator so -- and taken for the same,
    # `pir.forward` read another lane's store of it as the lane's own (R8c):
    # SeisSol's nodal face corrector on gfx942 and gfx90a at the defaults, on
    # every AMD target written out, read lane 0's accumulator for twelve
    # lanes' rows.  The tests that catch the mutant need no oracle.
    'declaredalike': ('tests/pir/test_declared_accumulators.py -n 4', [
        ("a declaration the same on every lane as its uniformity says",
         sub(FLOW, '            elif d.op == Op.DECLARE:\n'
                   '                # Written through a reference: by every lane, its own.\n'
                   '                out = False\n', '', 1)),
    ]),

    # The lane as a value of the batch loop (`Options.sycl_lane_anchor`):
    # where the anchor goes, where it must not, and the listing reader the
    # rows of a table of choices are measured with.
    'laneanchor': ('tests/pir/test_lane_anchor.py', [
        ('the rewrite outlives its loop',
         sub(WRITER, '      yield\n    finally:\n      self.rewrites.pop()\n',
             '      yield\n    finally:\n      pass\n', 1)),
        ('the anchor on a name that is not the loop\'s index',
         sub(EMIT, "        anchored = f'({lane} + (size_t)({induction} >> 63))'\n",
             "        anchored = f'({lane} + (size_t)(batchId0 >> 63))'\n", 1)),
        ('a shift that leaves the index in',
         sub(EMIT, "        anchored = f'({lane} + (size_t)({induction} >> 63))'\n",
             "        anchored = f'({lane} + (size_t)({induction} >> 62))'\n", 1)),
        ('only the lane the IR declares anchored, not its text spellings',
         sub(EMIT, '            return code.replace(lane, anchored) + comment\n',
             "            return (code.replace(lane, anchored) if '_lead = ' in code\n"
             '                    else code) + comment\n', 1)),
        ('a // inside a literal taken for a comment',
         sub(EMIT, "        elif c in '\"\\'':\n            quote = c\n",
             "        elif False:\n            quote = c\n", 1)),
        ('the anchor in the IR, where the runs no longer find the lane',
         sub(BUILD, "        self._emit_op(Op.CALL, (v,), (), attrs=(('callee', callee),))\n"
                    "        self._share(key, v)\n",
             "        self._emit_op(Op.CALL, (v,), (), attrs=(('callee', callee),))\n"
             "        if (axis == 'x' and not raw and self.context is not None\n"
             "                and self.context.get_user_options().sycl_lane_anchor):\n"
             "            v = self.op('add', INDEX, v,\n"
             "                        self.op('shr', INDEX, self.thread_id('y'), 63))\n"
             "        self._share(key, v)\n", 1)),
        ('anchored under sycl_dpas',
         sub(BATCHLOOP, '        return not intel_spmd.enabled(context)\n',
             '        return True\n', 1)),
        ('anchored under AdaptiveCpp',
         sub(BATCHLOOP, "        if target.explicit_simd or target.backend != 'oneapi':\n",
             '        if target.explicit_simd:\n', 1)),
        ('anchored where nobody asked',
         sub(BATCHLOOP, '        if not context.get_user_options().sycl_lane_anchor:\n            return False\n',
             '        if False:\n            return False\n', 1)),
        ('on by default',
         sub(OPTIONS, "declare('sycl_lane_anchor',\n        default=False,\n",
             "declare('sycl_lane_anchor',\n        default=True,\n", 1)),
        ('what the lane decides taken ahead of an anchored loop',
         sub(PASSES, '        if invariant and _lane_formed(loop, s.target):\n',
             '        if False:\n', 1)),
        ('an anchored loop reads what the lane decides from ahead of it',
         sub(PASSES, "            within = (depth + 1, s) if "
                     "s.attr('lane_anchor') else forming\n",
             '            within = forming\n', 1)),
        ('nothing at all taken out of an anchored loop',
         sub(PASSES, "    return bool(loop.attr('lane_anchor')) and any(\n"
                     '        v.uniformity <= Uniformity.LANE for v in values)\n',
             "    return bool(loop.attr('lane_anchor'))\n", 1)),
        ('what the lane decides left in every loop',
         sub(PASSES, "    return bool(loop.attr('lane_anchor')) and any(\n",
             '    return any(\n', 1)),
        ('every mad after a mad counted as chained',
         sub(IGC_LISTING, '            if previous is not None and _register(m.group(3)) == previous:\n',
             '            if previous is not None:\n', 1)),
        ('a second attempt not told from a first',
         sub(IGC_LISTING, "           'retry': '_1_' in name}\n",
             "           'retry': False}\n", 1)),
        ('a register that lies in another taken for one of its own',
         sub(IGC_LISTING, '                place[m.group(1)] = alias.group(1)\n',
             '                pass\n', 1)),
        ("a store's address taken for what it writes",
         sub(IGC_LISTING, '        if named and operands.startswith(named[0]):\n',
             '        if named:\n', 1)),
        ('a predicate not read',
         sub(IGC_LISTING, '        if predicate and not (jump and comes_to(at + 1) == comes_to(\n'
                          '                labels[jump.group(2)])):\n', '        if False:\n', 1)),
        ('no branch asked whether it decides anything',
         sub(IGC_LISTING, '        if predicate and not (jump and comes_to(at + 1) == comes_to(\n'
                          '                labels[jump.group(2)])):\n', '        if predicate:\n', 1)),
        ("a branch's predicate never read",
         sub(IGC_LISTING, '        if predicate and not (jump and comes_to(at + 1) == comes_to(\n'
                          '                labels[jump.group(2)])):\n', '        if predicate and not jump:\n', 1)),
        ('a jump of all lanes taken for work in an arm',
         sub(IGC_LISTING, '            if jump and not jump.group(1):\n', '            if False:\n', 1)),
        ('a jump some lanes take followed by all',
         sub(IGC_LISTING, '            if jump and not jump.group(1):\n', '            if jump:\n', 1)),
        ("the kernel's arguments taken for registers nothing writes",
         sub(IGC_LISTING, '            written.update(_VARIABLE.findall(line))\n', '', 1)),
        ('a check that passes whatever it finds',
         sub(IGC_LISTING, '    return 0 if found and not (check and lost) else 1\n',
             '    return 0 if found else 1\n', 1)),
        ('a listing without its vISA text taken for whole',
         sub(IGC_LISTING, "            lost += got['unwritten'] != []\n",
             "            lost += bool(got['unwritten'])\n", 1)),
    ]),

    # `Options.unguard_window_loads` `auto`: the window loads unguarded under
    # the IGCs that miscompile the guarded write (`load.UNGUARD_REVISIONS`),
    # by the build number of the ocloc's NEO revision, and nowhere else.
    'unguardrule': ('tests/pir/test_convert_lane_guards.py', [
        ('the 2.40.13 revision dropped',
         sub(LOAD, "UNGUARD_REVISIONS = ('39758', '39395')\n", "UNGUARD_REVISIONS = ('39758',)\n", 1)),
        ('every revision unguarded',
         sub(LOAD, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             "  return revision is not None\n", 1)),
        ('the revision compared whole',
         sub(LOAD, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             "  return revision is not None and revision in UNGUARD_REVISIONS\n", 1)),
    ]),
}

#: That what the pins go by is found once a body, and of that body.
GROUPS['pinsknown'] = ('tests/pir/test_crosslane_pins.py', [
    ('what is known of one body taken for another',
     sub(VALUES, '    facts = next((f for f in known if f.body is body), None)\n',
         '    facts = next(iter(known), None)\n', 1)),
    ('the body read again to check its pins',
     sub(VALUES, '    facts = next((f for f in known if f.body is body), None)\n',
         '    facts = None\n', 1)),
    ('the body read again for what several pins feed',
     sub(VALUES, '    facts = _with_pins(_Gathered, facts, where)\n',
         '    facts = _with_pins(_Gathered, PinFacts(facts.body), where)\n', 1)),
    ('what follows a value kept from the body without the pins',
     sub(VALUES, '        out.body, out.of, out._behind = body, of, None\n',
         '        out.body, out.of = body, of\n', 1)),
    ('a value read under the guard it was made in taken to enter one',
     sub(VALUES, '                             and self.made.get(v.id, 0) < held)\n',
         '                             and self.made.get(v.id, 0) <= held)\n', 1)),
    ('a value kept loose behind the last statement that reads it',
     sub(VALUES, '            self.loose.difference_update(fact.last)\n', '', 1)),
    ('a value let go behind the first statement that reads it',
     sub(VALUES, '                last[v] = s\n',
         '                last.setdefault(v, s)\n', 1)),
    ('what a region hands on let go ahead of its end',
     sub(VALUES, '            if s.op != Op.YIELD and v not in self._others:\n',
         '            if v not in self._others:\n', 1)),
    ('what a load has in its other lanes let go ahead of it',
     sub(VALUES, '            if s.op != Op.YIELD and v not in self._others:\n',
         '            if s.op != Op.YIELD:\n', 1)),
])

GROUPS['lanefirst'] = (
    'tests/pir/test_lane_first.py -n 4', [
    ('the address of an asm written as any other',
     sub(CUDA_LEXIC, '  HINTED_ACCESS_IS_ASM = True',
         '  HINTED_ACCESS_IS_ASM = False', 1)),
    ("AMD's hinted access taken for an asm",
     sub(HIP_LEXIC, '  HINTED_ACCESS_IS_ASM = False',
         '  HINTED_ACCESS_IS_ASM = True', 1)),
    ('a sum within the sum kept whole',
     sub(EMIT, 'return tuple(part for y in s.args for part in addends(y))',
         'return tuple(s.args)', 1)),
    ('a sum under a predicate taken apart',
     sub(EMIT, "if s is None or s.op != 'add' or s.predicate is not None:",
         "if s is None or s.op != 'add':", 1)),
    ('the column on the pointer too',
     sub(EMIT, 'and x.uniformity <= Uniformity.LANE else others).append(x)',
         'and x.uniformity <= Uniformity.GRID else others).append(x)', 1)),
    ('an index of the lanes alone taken apart',
     sub(EMIT, '            if lanes and others:\n',
         '            if len(lanes) > 1 or lanes and others:\n'
         '                others = others or [0]\n', 1)),
    ('an index the lanes agree on put onto the pointer',
     sub(EMIT, '            if lanes and others:\n',
         '            lanes = lanes or others[:1]\n'
         '            if lanes and others:\n', 1)),
    ('a clamped index taken apart',
     sub(EMIT, "hinted = s.attr('nontemporal') and not self._splits(s)",
         "hinted = s.attr('nontemporal')", 1)),
    ('an access without a hint taken apart',
     sub(EMIT, "            if (not hinted or len(index) != 1 or not self."
         "_cache_policy(\n", "            if (len(index) != 1 or False and "
         "not self._cache_policy(\n", 1)),
    ('a store to shared memory taken for a hinted one',
     sub(EMIT, 'and s.accesses[0].space is MemSpace.GLOBAL)\n            else:',
         'and s.accesses[0].space is not None)\n            else:', 1)),
    ('an atomic add taken for a store with a hint',
     sub(EMIT, 'hinted = (s.accesses and not s.effect & Effect.ATOMIC\n',
         'hinted = (s.accesses\n', 1)),
    ('the store spelled by its whole index',
     sub(EMIT, "            pointer, addr = self._placed(s, addr)\n"
         "            access = self.elem_access(s.args[0], addr, vt,\n",
         "            pointer = None\n"
         "            access = self.elem_access(s.args[0], addr, vt,\n", 1)),
    ('a sum nothing names declared',
     sub(EMIT, 'unread(body, self._addresses)', 'unread(body)', 1)),
    ("the sum's addends not read",
     sub(PASSES, 'value_operands((*s.args[:-1], s.predicate, *parts[0],\n'
         '                                  *parts[1]))):',
         'value_operands((*s.args[:-1], s.predicate, *parts[0]))):', 1)),
    ('a hinted store the evaluator does not know',
     sub(ORACLE, r"r'^(?:__stc[gs]|tensorforge::stL2",
         r"r'^(?:__stcs|tensorforge::stL2", 1)),
    ('a streamed store the evaluator does not know',
     sub(ORACLE, r"r'^(?:__stc[gs]|tensorforge::stL2",
         r"r'^(?:__stcg|tensorforge::stL2", 1)),
    ('a streamed load the evaluator does not know',
     sub(ORACLE, r"r'\b__ldc[gs]\s*", r"r'\b__ldcg\s*", 1)),
    ('a store counted from a pointer taken for a name',
     sub(ORACLE, '            if counted is None:\n',
         '            if True:\n', 1)),
    ('a pattern for accesses that knows one form of them',
     sub(Path('tests/harness/accesses.py'),
         r'''(?:(?<!\w)(?:{array})|\((?:{array}) \+ {_LANES}\))''',
         r'''(?:(?<!\w)(?:{array}))''', 1)),
])

# How many expressions the emitter writes one inside the other.
GROUPS['textlevels'] = ('tests/pir/test_text_levels.py', [
    ('a sum written as one, however long it is',
     sub(EMIT, '                        if levels[v.id] >= MOST_LEVELS:\n',
         '                        if False:\n', 1)),
    ('one more than there may be',
     sub(EMIT, '                        if levels[v.id] >= MOST_LEVELS:\n',
         '                        if levels[v.id] > MOST_LEVELS:\n', 1)),
    ('the last operand taken for the deepest',
     sub(EMIT, '                        level = max(level, levels[v.id] + 1)\n',
         '                        level = levels[v.id] + 1\n', 1)),
])

# A read of other lanes named ahead of what a lane may pass by
# (`emit._passes_by`), and refused there by the oracle.
GROUPS['crosslanearms'] = ('tests/pir/test_crosslane_arms.py -n 4', [
    ('a shuffle written into an arm',
     sub(EMIT, '                        if v.id in moved and '
               '_passes_by(s, v):\n                            continue\n',
         '', 1)),
    ('a sum of one not told from another',
     sub(EMIT, '                        moves = moves or v.id in moved\n',
         '', 1)),
    ('every one named',
     sub(EMIT, '                        if v.id in moved and '
               '_passes_by(s, v):\n', '                        if v.id in '
               'moved:\n', 1)),
    ('a guarded statement taken for one every lane runs',
     sub(EMIT, '        return v is not s.predicate\n',
         '        return False\n', 1)),
    ('what a loop asks again taken for asked once',
     sub(EMIT, '        return s.op != Op.IF\n', '        return False\n', 1)),
    ('the condition of an if taken for an arm',
     sub(EMIT, '        return s.op != Op.IF\n', '        return True\n', 1)),
    ('the first arm of a select forgotten',
     sub(EMIT, '        return any(v is a for a in s.args[1:])\n',
         '        return any(v is a for a in s.args[2:] or s.args[1:])\n',
         1)),
    ('the condition of a select taken for an arm',
     sub(EMIT, '        return any(v is a for a in s.args[1:])\n',
         '        return True\n', 1)),
    ('the second side of an and evaluated whatever the first is',
     sub(EMIT, "    if s.op in ('select', 'and', 'or'):\n",
         "    if s.op in ('select', 'or'):\n", 1)),
    ('the second side of an or',
     sub(EMIT, "    if s.op in ('select', 'and', 'or'):\n",
         "    if s.op in ('select', 'and'):\n", 1)),
    ('text taken for evaluated whole',
     sub(EMIT, '    return bool(s.text and _IN_PART.search(s.text))\n',
         '    return False\n', 1)),
    ('text taken for evaluated in part',
     sub(EMIT, '    return bool(s.text and _IN_PART.search(s.text))\n',
         '    return bool(s.text)\n', 1)),
    ('text of an and taken for evaluated whole',
     sub(EMIT, "_IN_PART = re.compile(r'\\?|&&|\\|\\|')\n",
         "_IN_PART = re.compile(r'\\?')\n", 1)),
    ('the oracle takes an arm for evaluated by all',
     sub(ORACLE, '        return self._decided(node, (node.body, '
                 'node.orelse))\n',
         '        return self.generic_visit(node)\n', 1)),
    ('the oracle looks into one arm alone',
     sub(ORACLE, '        return self._decided(node, (node.body, '
                 'node.orelse))\n',
         '        return self._decided(node, (node.body,))\n', 1)),
    ('the oracle takes an and for evaluated whole',
     sub(ORACLE, '        return self._decided(node, node.values[1:])\n',
         '        return self.generic_visit(node)\n', 1)),
    ('the oracle takes the first side of one for a part',
     sub(ORACLE, '        return self._decided(node, node.values[1:])\n',
         '        return self._decided(node, node.values)\n', 1)),
    ('a swap no read of other lanes',
     sub(ORACLE, "_TOGETHER = frozenset(('READLANE', 'GATHER', 'BROADCAST', "
                 "'ROWSHARE', 'SWAP',\n",
         "_TOGETHER = frozenset(('READLANE', 'GATHER', 'BROADCAST', "
         "'ROWSHARE',\n", 1)),
    ('a broadcast no read of other lanes',
     sub(ORACLE, "_TOGETHER = frozenset(('READLANE', 'GATHER', 'BROADCAST', "
                 "'ROWSHARE', 'SWAP',\n",
         "_TOGETHER = frozenset(('READLANE', 'GATHER', 'ROWSHARE', 'SWAP',"
         "\n", 1)),
])

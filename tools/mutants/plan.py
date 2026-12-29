# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What is decided before anything is written: operations and runs of them,
terms and their accuracy, cost (`tests/plan`)."""

from pathlib import Path

from .edits import sub, subs
from .files import (ABSTR, BATCHLOOP, COST, EMIT, GEN, LOAD, ME_GROUP, OPTIONS,
                    PKG, PTR, PVC_TABLE, SPP, STACKING, SYM, TERMS,
                    TERM_CHECKS, TUNING, WRAP)

GROUPS = {
    # The merge decision, from the bounds the merged probe puts on the size
    # written out.
    'mergebounds': ('tests/plan/test_rolling.py', [
        ('the lower bound taken for the upper',
         sub(Path('src/tensorforge/generators/generator.py'),
             'below is None or above <= budget\n',
             'below is None or below <= budget\n')),
        ('the band decided without building the list written out',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    return self._merge_by_written_out(given, merged=probe)',
             '    return False')),
        ('a merged run counted once for the size written out',
         sub(EMIT,
             'self._written_scale * (trips if rolled else copies))',
             'self._written_scale * copies)')),
        ('the list built after a probe keeps the probe\'s names',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    self._name_operands(self._descr_list)\n    return False',
             '    return False')),
    ]),

    # What a build measured of what it laid down, as that build's.
    'metrics': ('tests/plan/test_icache.py tests/generators/test_lanes.py', [
        ('the bodies written without counting',
         sub(ABSTR, 'pir.emit(body, writer, context, metrics, whole)',
             'pir.emit(body, writer, context, None, whole)', 1)),
        ('the register footprint measured unasked',
         sub(ABSTR, '    if metrics is not None and metrics.pressure:',
             '    if metrics is not None:', 1)),
        ('a probe counting into its caller\'s figures',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    other._announce_identity = False\n',
             '    other._announce_identity = False\n'
             '    other._metrics = self._metrics\n', 1)),
        ('the scorer reading a size the build does not keep',
         sub(Path('src/tensorforge/generators/tuning.py'),
             'icache_excess(result.generator.metrics.code_units, hw)',
             "icache_excess(getattr(result.generator, 'code_units', None), hw)",
             1)),
    ]),

    # A merged run's loop: the selection its counter makes, a value the
    # bindings read; what the loop shares taken out of it, and the names its
    # body declares where whatever reads them sees them.
    'runs': ('tests/plan/test_rolling.py::test_the_counter_selects_through_a_value '
             'tests/plan/test_rolling.py::test_the_loop_runs_every_iteration '
             'tests/plan/test_rolling.py::test_an_atomic_destination_starts_from_zeros '
             'tests/plan/test_rolling.py::test_what_every_iteration_shares_leaves_the_loop '
             'tests/plan/test_rolling.py::test_a_window_the_loop_fills_is_declared_ahead_of_it '
             'tests/plan/test_rolling.py::test_a_merged_run_computes_what_the_list_written_out_does '
             'tests/plan/test_rolling.py::test_a_merged_accumulation_is_read_back_after_the_loop '
             'tests/plan/test_rolling.py::test_a_run_reads_its_table_and_its_factor_inside_the_loop', [
        ('the select chain left a wall',
         sub(PTR, '    self._value = (writer.uid, self._declare_chain(writer, decl, counter,\n'
                  '                                                   datatype, stars))',
             "    self._declare(writer, f'{decl} = ' + self._chain(\n"
             "        lambda m: self._member(m, datatype, stars), self._variant) + ';')", 1)),
        ('the windows a run fills declared in its body',
         sub(PTR, '    self._declare_windows_early(writer, self._region, cleared)\n', '', 1)),
        ('what a run defines not defined behind it',
         sub(PTR, '    out, seen = [], set(scoped)\n', '    return ()\n', 1)),
    ]),

    # Several consecutive elements of the batch in one multiplication.
    'stack': ('tests/plan/test_stack_elements.py', [
        ('the stacks counted rounding down',
         sub(STACKING, "  return f'(({name} + {k - 1}) / {k})'",
             "  return f'({name} / {k})'", 1)),
        ('an element one past the batch taken for one in it',
         sub(BATCHLOOP, "            cond = f'{element} < {n}'",
             "            cond = f'{element} <= {n}'", 1)),
        ('the flag of an element of the stack left unread',
         sub(BATCHLOOP, "                cond = f'{cond} && {read}'\n"
                        "                kind, space = Effect.READ, MemSpace.GLOBAL\n"
                        "            out.append(",
             "                kind, space = Effect.READ, MemSpace.GLOBAL\n"
             "            out.append(", 1)),
        ('a stack visited for its first element alone',
         sub(BATCHLOOP, "            either = ' || '.join(f'{{{e}}}' for e in range(self._stack))",
             "            either = '{0}'", 1)),
        ('every element of the stack through the first one\'s pointer',
         sub(STACKING, "  return f'({{{1 + e}}} ? {k} * {{0}} + {e} : ({first}))'",
             "  return f'({k} * {{0}})'", 1)),
        ('the stack\'s index added to the address instead of picking the pointer',
         sub(SYM, "      if self.stack() > 1:\n        # The stack's index picks",
             "      if False:\n        # The stack's index picks", 1)),
        ('every write held to the first element\'s mask',
         sub(SYM, "    if isinstance(var, (int, np.integer)):\n"
                  "      return names[int(var) - lower]",
             "    if True:\n      return names[0]", 1)),
        ('a stacked operand copied into shared memory as one run',
         sub(LOAD, "      k = self._src.stack()\n      if k > 1:",
             "      k = self._src.stack()\n      if False:", 1)),
        ('a merged run\'s members read through one element\'s pointers',
         sub(PTR, "        args.append(pointers[_e])", "        args.append(pointers[0])", 1)),
        ('the grid sized by the elements',
         sub(GEN, "    each = [stacking.count(head, self._stack) for head in heads]\n",
             "    each = [stacking.count(head, 1) for head in heads]\n", 1)),
        ('the first stack clamped by the element count',
         sub(GEN, "        stacking.count(self._count_index(index), self._stack), SIZE,",
             "        stacking.count(self._count_index(index), 1), SIZE,", 1)),
        ('an operand the batch shares read by a pointwise stack as if stacked',
         sub(STACKING, "        target.append(list(range(rank)))\n        broadcast = True",
             "        target.append(list(range(rank + 1)))\n        broadcast = True", 1)),
        ('the stack reduced with the axes a reduction names',
         sub(STACKING, "    return ReductionDescr(self.view(d.dest), self.view(d.var), list(d.dims),",
             "    return ReductionDescr(self.view(d.dest), self.view(d.var),\n"
             "                          list(d.dims) + [d.var.bbox.rank()],", 1)),
    ]),

    # The holes of a merged run that share members: one buffer to the passes,
    # no `restrict`, and the transfer for the next trip behind this trip's
    # write of what it reads.
    'tablealias': ('tests/plan/test_rolling.py::test_holes_that_share_members_are_one_buffer_to_the_passes '
                   'tests/plan/test_rolling.py::test_holes_that_only_read_shared_members_stay_apart '
                   'tests/plan/test_rolling.py::test_the_next_trips_level_is_fetched_behind_this_trips_write_of_it '
                   'tests/plan/test_rolling.py::test_a_merged_run_computes_what_the_list_written_out_does', [
        ('the tables of a run never joined',
         sub(PTR, '    self._join_tables()\n', '', 1)),
        ('tables of reads alone joined as well',
         sub(PTR, '      if len(group) < 2 or not any(t.writable for t in group):',
             '      if len(group) < 2:', 1)),
        ('a pointer of the family still promising restrict',
         sub(PTR, '    restrict = (self._space() is not MemSpace.SHARED\n'
                  '                and self._alias_root() is self._src)',
             '    restrict = self._space() is not MemSpace.SHARED', 1)),
        ('the transfer for the next trip left where its buffer frees up',
         sub(WRAP, '        if l.kind is not None:\n            self._behind_writers(rest)\n',
             '', 1)),
        ('the writes of what it reads not looked for in a counted loop',
         sub(WRAP, '        if self.kind is not None:\n            writers = tuple(',
             '        if False:\n            writers = tuple(', 1)),
    ]),

    # The term plan (`plan.terms`): an emulated product's products, their
    # order, partials and epilogue stated once, the paths issuing a plan's
    # products and `check_plans` reading them back off the kernels; the
    # derived forms the tables are made in (`common.matrix.forms`).
    'terms': ('tests/plan/test_term_plan.py tests/multi_element/test_derived_forms.py', [
        ('a plan short of its last product',
         sub(Path('src/tensorforge/plan/terms.py'),
             '    return TermPlan(name, a, b, pairs, (0,) * len(pairs), Epilogue.NONE,\n',
             '    pairs = pairs[:-1]\n'
             '    return TermPlan(name, a, b, pairs, (0,) * len(pairs), Epilogue.NONE,\n', 1)),
        ('the epilogue without the leading partial',
         sub(Path('src/tensorforge/plan/terms.py'),
             '        return add(partials[0], correction)\n',
             '        return correction\n', 1)),
        ('check_plans silent on a run out of its order',
         sub(TERM_CHECKS,
             '            if (len(terms) % len(want) or tuple(terms) != want * whole):\n',
             '            if False:\n', 1)),
        ('the order split.products is asked for ignored',
         sub(Path('src/tensorforge/plan/split.py'),
             "    sign = -1 if order == 'smallest' else 1\n",
             '    sign = -1\n', 1)),
        ('the stacked tile issuing its products backwards',
         sub(PKG / 'stacked.py',
             '                    for i, j in products:\n',
             '                    for i, j in reversed(products):\n', 1)),
        ("Intel's halves named the other way round",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel.py'),
             '                for q, p in TF32_PLAN.products:\n',
             '                for p, q in TF32_PLAN.products:\n', 1)),
        ("NVIDIA's products into the leading partial whatever the plan",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '                            partial = (plan.partial(term) if plan is not None\n'
             '                                       else 0)\n',
             '                            partial = 0\n', 1)),
        ("the device pair's upper half rounded away on sm_90",
         sub(Path('src/tensorforge/common/matrix/forms.py'),
             '        make=lambda x: np.stack(tf32_halves(x, ties)))\n',
             "        make=lambda x: np.stack(tf32_halves(x, 'away')))\n", 1)),
        ('three parts taken for the TF32 pair',
         sub(Path('src/tensorforge/common/matrix/forms.py'),
             '            BF16_TRIPLE.parts: BF16_TRIPLE}.get(int(parts))\n',
             '            BF16_TRIPLE.parts: TF32_STORED}.get(int(parts))\n', 1)),
    ]),

    # The 6xBF16 family's shared arithmetic: the family's plans
    # (`plan.terms.bf16x6`) and the restart of a partial (`TermPlan.restart`),
    # their classes (`ACCURACY` by the restart, `product_accuracy`), the
    # engines' accumulation models and a plan's D on them
    # (`reference.accumulation`), the packed triple (`forms.BF16_PACKED`,
    # `canonical_k_major` by size, `k_pairs`, `prepare.bf16_bits`).
    'bfarith': ('tests/plan/test_term_plan.py tests/multi_element/test_derived_forms.py '
                'tests/plan/test_accumulation_model.py -n 4', [
        ("two accumulators' leading product issued first",
         sub(TERMS, '    products = tuple(t for t in pairs if t != lead) + (lead,)\n',
             '    products = (lead,) + tuple(t for t in pairs if t != lead)\n', 1,
             within='bf16x6')),
        ('the leading product into the small accumulator',
         sub(TERMS, '                    tuple(0 if t == lead else 1 for t in products),\n',
             '                    tuple(1 if t == lead else 0 for t in products),\n', 1)),
        ('the restart on the small accumulator',
         sub(TERMS, '                    (restart, 0) if restart else ())\n',
             '                    (0, restart) if restart else ())\n', 1)),
        ("the family named without Intel's tie-break",
         sub(TERMS, "            + ('/b' if major == 'b' else ''))\n", "            + '')\n", 1)),
        ('a restart of nothing but zeros kept as one',
         sub(TERMS, '            if not any(self.restart):\n', '            if False:\n', 1)),
        ("a restart's length not held to the partials",
         sub(TERMS, '            if len(self.restart) != self.count:\n', '            if False:\n', 1)),
        ('each product without its partial\'s restart',
         sub(TERMS, '                        tuple(self.restarted(p) for p in self.partials),\n',
             '                        (),\n', 1)),
        ('a restarted plan classed as if it were not',
         sub(TERMS, '    if plan.period:\n        return _restarted_accuracy(plan, vendor)\n',
             '    if False:\n        return _restarted_accuracy(plan, vendor)\n', 1)),
        ("a restarted plan by its name alone",
         sub(TERMS, "    return ACCURACY.get((name, vendor, plan.period), 'relaxed')\n",
             "    return ACCURACY.get((name, vendor), 'relaxed')\n", 1)),
        ('every restart period read as one block',
         sub(TERMS, "    return ACCURACY.get((name, vendor, plan.period), 'relaxed')\n",
             "    return ACCURACY.get((name, vendor, 1), 'relaxed')\n", 1)),
        ('a restart every three blocks counted better',
         sub(TERMS, "    ('6xbf16/2', 'nvidia', 3): 'relaxed',\n", "    ('6xbf16/2', 'nvidia', 3): 'better',\n", 1)),
        ("NVIDIA's two accumulators without the restart counted FFMA's",
         sub(TERMS, "    ('6xbf16/2', 'nvidia'): 'relaxed',\n", "    ('6xbf16/2', 'nvidia'): 'ffma',\n", 1)),
        ("Intel's one accumulator counted NVIDIA's 3xTF32's",
         sub(TERMS, "    ('6xbf16/b', 'intel'): 'ffma',\n", "    ('6xbf16/b', 'intel'): 'relaxed',\n", 1)),
        ("Intel's two accumulators counted FFMA's",
         sub(TERMS, "    ('6xbf16/2/b', 'intel'): 'better',\n", "    ('6xbf16/2/b', 'intel'): 'ffma',\n", 1)),
        ("NVIDIA's engines without their two guard bits",
         sub(Path('src/tensorforge/reference/accumulation.py'), '        return _truncating(adds, int(model[2:]))\n',
             '        return _truncating(adds, 0)\n', 1)),
        ("NVIDIA's sum rounded to nearest, not truncated",
         sub(Path('src/tensorforge/reference/accumulation.py'), '    return np.trunc(s / us) * us\n', '    return np.round(s / us) * us\n', 1)),
        ("DPAS's TF32 products on one chain",
         sub(Path('src/tensorforge/reference/accumulation.py'), '                    b = f32(b.astype(np.longdouble) + p[:, j])\n',
             '                    a = f32(a.astype(np.longdouble) + p[:, j])\n', 1)),
        ('a BF16 stage rounded at the ulp',
         sub(Path('src/tensorforge/reference/accumulation.py'), '    g = np.exp2(_exponent(m) - 25)\n', '    g = np.exp2(_exponent(m) - 23)\n', 1)),
        ("DPAS's BF16 stages all on one chain",
         sub(Path('src/tensorforge/reference/accumulation.py'), '                    b = _stage(b, p[:, 2 * s], p[:, 2 * s + 1])\n',
             '                    a = _stage(a, p[:, 2 * s], p[:, 2 * s + 1])\n', 1)),
        ('a short block taken without its zeros',
         sub(Path('src/tensorforge/reference/accumulation.py'), '        p = np.concatenate([p, np.zeros((p.shape[0], depth - p.shape[1]))],\n                           axis=1)\n',
             '', 1)),
        ('a restarted partial never drained',
         sub(Path('src/tensorforge/reference/accumulation.py'), '                totals[partial] = fadd(totals[partial], accs[partial])\n'
                    '                accs[partial] = np.zeros(n)\n', '                pass\n', 1)),
        ('a restarted partial drained every block',
         sub(Path('src/tensorforge/reference/accumulation.py'), '            if period and (block + 1) % period == 0:\n', '            if period:\n', 1)),
        ('a drain in exact arithmetic',
         sub(Path('src/tensorforge/reference/accumulation.py'), '        return f32(np.asarray(x).astype(np.longdouble) + y)\n',
             '        return np.asarray(x).astype(np.longdouble) + y\n', 1)),
        ('every product into the leading partial',
         sub(Path('src/tensorforge/reference/accumulation.py'), '            accs[partial] = mma(accs[partial], products, model, depth)\n',
             '            accs[0] = mma(accs[0], products, model, depth)\n', 1)),
        ('the packed triple held as floats',
         sub(Path('src/tensorforge/common/matrix/forms.py'), '    stored=Datatype.BF16, make=_bf16_triple)\n', '    stored=Datatype.F32, make=_bf16_triple)\n', 1)),
        ('sixteen-bit elements four a row of a core matrix',
         sub(Path('src/tensorforge/common/matrix/forms.py'), '    e = 16 // size\n', '    e = 4\n', 1)),
        ('the odd K in the low half of a word',
         sub(Path('src/tensorforge/common/matrix/forms.py'), '    return h[0::2].astype(np.uint32) | (h[1::2].astype(np.uint32) << 16)\n',
             '    return h[1::2].astype(np.uint32) | (h[0::2].astype(np.uint32) << 16)\n', 1)),
        ('a table of sixteen-bit parts laid out as floats',
         sub(Path('src/tensorforge/common/matrix/forms.py'), '    laid = np.zeros(form.parts * size, dtype=parts.dtype)\n',
             '    laid = np.zeros(form.parts * size, dtype=np.float32)\n', 1)),
        ("a term's low half taken for its sixteen bits",
         sub(Path('src/tensorforge/common/matrix/prepare.py'), '    return (u >> 16).astype(np.uint16)\n', '    return (u & 0xFFFF).astype(np.uint16)\n', 1)),
        ('a number that is no BF16 cut short, not refused',
         sub(Path('src/tensorforge/common/matrix/prepare.py'), '    if (u & 0xFFFF).any():\n', '    if False:\n', 1)),
    ]),

    # How accurate the arithmetic TensorForge chooses has to be (H10-3a,
    # `Options.accuracy`): each plan's class (`plan.terms.ACCURACY`), a
    # kernel's from its bodies, auto's tile rows' fallbacks under `ffma`,
    # the tuner's matrix path at F32 kept to the class, the kernel's comment
    # where what the options asked for is below it.
    'accuracy': ('tests/plan/test_accuracy.py -n 6', [
        ("NVIDIA's 3xTF32 counted FFMA's class",
         sub(TERMS, "    ('3xtf32', 'nvidia'): 'relaxed',\n", "    ('3xtf32', 'nvidia'): 'ffma',\n", 1)),
        ("a plan nobody measured counted FFMA's",
         sub(TERMS, "    return ACCURACY.get((name, vendor), 'relaxed')\n",
             "    return ACCURACY.get((name, vendor), 'ffma')\n", 1)),
        ("a plan an accumulator a product not read as its whole",
         sub(TERMS, "    name = plan.name[:-len('/each')] if plan.name.endswith('/each') \\\n"
                    "        else plan.name\n    return ACCURACY.get((name, vendor), 'relaxed')\n",
             "    name = plan.name\n    return ACCURACY.get((name, vendor), 'relaxed')\n", 1)),
        ("a product in full counted 3xTF32's",
         sub(TERMS, "    if plan is None:\n        return 'ffma'\n", "    if plan is None:\n        return 'relaxed'\n", 1)),
        ("the classes compared the other way round",
         sub(TERMS, "    return ACCURACY_CLASSES.index(level) <= ACCURACY_CLASSES.index(asked)\n",
             "    return ACCURACY_CLASSES.index(level) >= ACCURACY_CLASSES.index(asked)\n", 1)),
        ("a body's least accurate product not kept",
         sub(TERM_CHECKS, "            if (ACCURACY_CLASSES.index(level)\n                    > ACCURACY_CLASSES.index(worst)):\n",
             "            if False:\n", 1)),
        ("auto's tile taken under ffma",
         sub(ME_GROUP, "        elif declined is None and not terms.admits(asked, level, split=True):\n",
             "        elif False and not terms.admits(asked, level, split=True):\n", 1)),
        ("the tuner's twin offered at F32 under ffma",
         sub(TUNING, "    if _relaxed_refused(descrs, context):\n        # 3xTF32 at F32, below the class the options ask for: the twin where\n",
             "    if False:\n        # 3xTF32 at F32, below the class the options ask for: the twin where\n", 1)),
        ("the tuner's knob turning the path on at F32 under ffma",
         sub(TUNING, "        paths = ((False,) if _relaxed_refused(descrs, context)\n                 else (False, True))\n",
             "        paths = (False, True)\n", 1)),
        ("the tuner's gate at every type",
         sub(TUNING, "    return Datatype.F32 in _product_types(descrs, context)\n", "    return True\n", 1)),
        ("the kernel's line on accuracy not written",
         sub(GEN, "    for note in self._accuracy_notes():\n", "    for note in ():\n", 1)),
        ("a line on accuracy where the class admits the kernel",
         sub(GEN, "    if terms.admits(asked, level) and split is None:\n", "    if False:\n", 1)),
        ("the request for the tile not named",
         sub(GEN, "  ACCURACY_REQUESTS = ('matrix_tile', 'multi_element', 'matrix_engine',\n",
             "  ACCURACY_REQUESTS = ('multi_element', 'matrix_engine',\n", 1)),
        ("relaxed by default",
         sub(OPTIONS, "declare('accuracy',\n        default='ffma',\n", "declare('accuracy',\n        default='relaxed',\n", 1)),
    ]),

    # The accuracy option's other values (step 8a): `better`, 6xbf16/2's tile
    # wherever it holds the section and FFMA's forms said elsewhere;
    # `ffma-strict`, no split arithmetic; `ffma`'s tile where `FFMA_SPLITS`
    # names it; the tile's split as the class chooses it where the options
    # do not (`element_group.accuracy_split`).
    'accuracyopt': ('tests/plan/test_accuracy.py '
                    'tests/intel/test_pvc_table.py::test_a_form_below_the_accuracy_asked_gives_way '
                    'tests/intel/test_pvc_table.py::test_no_dpas_under_ffma_strict -n 4', [
        ("better and ffma-strict no values of the option",
         sub(OPTIONS, "ACCURACY = ('relaxed', 'ffma', 'better', 'ffma-strict')\n",
             "ACCURACY = ('relaxed', 'ffma')\n", 1)),
        ("ffma-strict admitting a split",
         sub(TERMS, "        if split:\n            return False\n", "        if False:\n            return False\n", 1)),
        ("better's floor its own class",
         sub(TERMS, "    elif asked == 'better':\n        asked = 'ffma'\n", "", 1)),
        ("a body's products of every class counted better",
         sub(TERM_CHECKS, "    return any(product_accuracy(s.attr('plan'), vendor) == 'better'\n",
             "    return any(product_accuracy(s.attr('plan'), vendor) != 'relaxed'\n", 1)),
        ("a body's split products counted whole",
         sub(TERM_CHECKS, "            if s.op == Op.MATRIX_MAC and s.attr('plan') is not None:\n",
             "            if False:\n", 1)),
        ("the class never choosing the tile's split",
         sub(ME_GROUP, "    return accuracy_split(context, section)\n", "    return '3xtf32'\n", 1)),
        ("better's split 3xTF32",
         sub(ME_GROUP, "    if asked == 'better':\n        return BF16X6_2\n",
             "    if False:\n        return BF16X6_2\n", 1)),
        ("the split asked for overridden by the class",
         sub(ME_GROUP, "    if split_chosen(context):\n        return split_asked(context)\n",
             "    if False:\n        return split_asked(context)\n", 1)),
        ("the default split asked for left to the class",
         sub(ME_GROUP, "    return asked != '3xtf32' or (getter is not None\n"
                       "                                 and 'matrix_split' in getter().asked())\n",
             "    return asked != '3xtf32'\n", 1)),
        ("ffma-strict's auto taking the tile's reason as a class's",
         sub(ME_GROUP, "        if declined is None and asked == 'ffma-strict':\n", "        if False:\n", 1)),
        ("better's tile not tried ahead of the row's form",
         sub(ME_GROUP, "    if (asked == 'better' and form != 'tile' and declined is None\n",
             "    if (False and form != 'tile' and declined is None\n", 1)),
        ("better's tile ahead of the row's form whatever its split",
         sub(ME_GROUP, "            and form_accuracy('tile', section, context) == 'better'):\n",
             "            and True):\n", 1)),
        ("the class's split not said",
         sub(ME_GROUP, "    want = asked if chosen else accuracy_split(context, section)\n",
             "    want = asked\n", 1)),
        ("better's stand-in not said",
         sub(GEN, "      if asked == 'better' and self._context.fp_type == Datatype.F32 \\\n",
             "      if False \\\n", 1)),
        ("better's stand-in said in F64 too",
         sub(GEN, "      if asked == 'better' and self._context.fp_type == Datatype.F32 \\\n",
             "      if asked == 'better' \\\n", 1)),
        ("ffma-strict's split asked for not said",
         sub(GEN, "    split = term_checks.body_split(bodies) if asked == 'ffma-strict' else None\n",
             "    split = None\n", 1)),
        ("DPAS's and AMD's switches not named as what asked",
         sub(GEN, "                       'matrix_split_restart', 'sycl_dpas', 'amd_matrix_k4',\n"
                  "                       'amd_matrix_k4_emulate')\n",
             "                       'matrix_split_restart')\n", 1)),
        ("DPAS's split not named",
         sub(GEN, "      '3xtf32/b': ('3xTF32 in two chains rounded to nearest',\n",
             "      '3xtf32/x': ('3xTF32 in two chains rounded to nearest',\n", 1)),
        ("DPAS's reason under ffma-strict a class's",
         sub(PVC_TABLE, "        if asked == 'ffma-strict':\n", "        if False:\n", 1)),
    ]),

    # The accuracy defaults (step A): `ffma` by default; on NVIDIA no split
    # of FFMA's class, `FFMA_SPLITS` empty; `better` 6xbf16/2 drained every
    # block alone, everywhere -- periods 2 and 3 and 6xbf16/block relaxed.
    'accdefaults': ('tests/plan/test_accuracy_defaults.py -n 4', [
        ("relaxed by default again",
         sub(OPTIONS, "declare('accuracy',\n        default='ffma',\n",
             "declare('accuracy',\n        default='relaxed',\n", 1)),
        ("an FFMA_SPLITS row back",
         sub(ME_GROUP, "FFMA_SPLITS: Tuple[SplitChoice, ...] = ()\n",
             "FFMA_SPLITS: Tuple[SplitChoice, ...] = (\n"
             "    SplitChoice((False, 3, 3, 120, False), (Datatype.F32,), ('sm_100',),\n"
             "                BF16X6_2, 'a row back'),)\n", 1)),
        ("better drained every two blocks",
         sub(ME_GROUP, "SPLIT_RESTART = 1\n", "SPLIT_RESTART = 2\n", 1)),
        ("every two blocks counted better",
         sub(TERMS, "    ('6xbf16/2', 'nvidia', 2): 'relaxed',\n", "    ('6xbf16/2', 'nvidia', 2): 'better',\n", 1)),
        ("an NVIDIA split in FFMA's class",
         sub(TERMS, "    ('6xbf16/2', 'nvidia', 3): 'relaxed',\n", "    ('6xbf16/2', 'nvidia', 3): 'ffma',\n", 1)),
        ("one accumulator a block counted better",
         sub(TERMS, "    ('6xbf16/block', 'nvidia', 1): 'relaxed',\n",
             "    ('6xbf16/block', 'nvidia', 1): 'better',\n", 1)),
        ("better's split one accumulator a block from o8 on",
         sub(ME_GROUP, "    if asked == 'better':\n        return BF16X6_2\n",
             "    if asked == 'better':\n"
             "        if section is not None and slot_signature(section)[3] >= 120:\n"
             "            return BF16X6_BLOCK\n"
             "        return BF16X6_2\n", 1)),
    ]),
}

#: That the arithmetic of a merged build says of the list written out no more
#: than that lays down, and spares building it where that is over already.
GROUPS['leastwritten'] = (
    'tests/plan/test_rolling.py tests/plan/test_cost_model.py -n 4', [
    ('the list written out built though its arithmetic is over',
     sub(GEN, '        takes_every_run(below) or takes_every_run(\n'
              '            code_bytes(self._least_written_out(probe), hw)))\n',
         '        takes_every_run(below))\n', 1)),
    ('a list over by its arithmetic merged whole whatever runs that takes',
     sub(GEN, '      return (size > budget\n              and len(self._runs_to_merge'
              '(budget, size)) == len(everything))\n',
         '      return size > budget\n', 1)),
    ("the arithmetic of a merged run counted for one of its trips",
     sub(EMIT, '            written(self._written_scale)\n',
         '            written(1)\n', 1)),
    ('all that a merged run lays down counted for the list',
     sub(GEN, '    share = min(1, least_flops(self._descr_list) / performed)\n',
         '    share = 1\n', 1)),
    ("the arithmetic asked where AMD's instructions may do several products",
     sub(GEN, "    if (str(self._context.target.hw.vendor).lower() != 'nvidia'\n"
              '        or nvidia.enabled(self._context)\n',
         '    if (nvidia.enabled(self._context)\n', 1)),
    ('the arithmetic asked where the tensor cores may do a tile of it',
     sub(GEN, '        or nvidia.enabled(self._context)\n'
              '        or merged.built._element_group is not None):\n',
         '        or merged.built._element_group is not None):\n', 1)),
    ('the arithmetic asked of a form over several elements',
     sub(GEN, '        or nvidia.enabled(self._context)\n'
              '        or merged.built._element_group is not None):\n',
         '        or nvidia.enabled(self._context)):\n', 1)),
    ('a build that counted no arithmetic asked for its share',
     sub(GEN, '    if not performed:\n      return 0\n', '', 1)),
    ('what two products have in common counted for each',
     sub(COST, '        least[computed] = max(least.get(computed, 0),\n'
               '                              _least_arithmetic(descr))\n',
         '        least[len(least)] = _least_arithmetic(descr)\n', 1)),
    ('a tensor taken to hold what it did before it was written',
     sub(COST, '        dest = descr.writes()\n        if dest is not None:\n'
               '            holds[id(dest.tensor)] = (\n',
         '        dest = None\n        if dest is not None:\n'
         '            holds[id(dest.tensor)] = (\n', 1)),
    ('a sum taken to hold its last term',
     sub(COST, '                number((held(dest), computed))\n'
               "                if getattr(descr, 'add', False) else computed)\n",
         '                computed)\n', 1)),
    ('two operators of the same numbers counted each',
     sub(COST, "        told = getattr(tensor, 'data', None)\n",
         '        told = None\n', 1)),
    ('the products with a zero counted',
     sub(COST, '        spared = entries - tensor.nonzero_pattern'
               '.count_in(lower, upper)\n', '        spared = 0\n', 1)),
    ('a product by one counted',
     sub(COST, '            spared += np.count_nonzero(np.abs(box) == 1)\n',
         '', 1)),
    ('a product by minus one counted',
     sub(COST, 'np.count_nonzero(np.abs(box) == 1)',
         'np.count_nonzero(box == 1)', 1)),
    ('the products by a number all lanes read counted',
     sub(COST, '            if 0 not in target:\n',
         '            if False:\n', 1)),
    ('what two operands spare taken to meet',
     sub(COST, '        left -= int(spared) * (points // entries)\n',
         '        left = min(left, points - int(spared) * (points // entries))'
         '\n', 1)),
    ("the zeros of a window counted at the tensor's first entries",
     subs(COST, ('        lower = [ranges[t][0] + view.offset[j] '
                 'for j, t in enumerate(target)]\n',
                 '        lower = [ranges[t][0] for t in target]\n'),
          ('        upper = [ranges[t][1] + view.offset[j] '
           'for j, t in enumerate(target)]\n',
           '        upper = [ranges[t][1] for t in target]\n'))),
    ('a diagonal taken for a box of entries',
     sub(COST, '        if not entries or len(set(target)) < len(target):\n',
         '        if not entries:\n', 1)),
    ('three operands multiplied as two',
     sub(COST, '            for o in descr.ops) != 2:\n',
         '            for o in descr.ops) < 2:\n', 1)),
    ('the first term of a sum added',
     sub(COST, '    first = 0 if descr.add else prod(\n',
         '    first = 0 if True else prod(\n', 1)),
    ("the entries of a box told from the box's corner",
     sub(SPP, '            (found + np.array(lower, dtype=found.dtype)).tolist()]\n',
         '            found.tolist()]\n', 1)),
    ('the entries past the end of a box told as well',
     sub(SPP, 'mask[tuple(map(slice, lower, upper))])\n',
         'mask[tuple(slice(l, None) for l in lower)])\n', 1)),
    ('the entries past the end of a full tensor told as well',
     sub(SPP, 'product(*map(range, lower, map(min, upper, self.shape)))',
         'product(*map(range, lower, upper))', 1)),
    ('all the numbers of a tensor counted for a box of it',
     sub(SPP, '            self.mask[tuple(map(slice, lower, upper))]))\n',
         '            self.mask))\n', 1)),
])

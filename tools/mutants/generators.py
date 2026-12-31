# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What is chosen for a whole kernel: lanes, cuts, copies of operators, launches
(`tests/generators`)."""

from pathlib import Path

from .edits import sub, subs
from .files import (ABSTR, ALLOC, ATOMICS, BOUND, CEILING, CONDITIONAL, CORE,
                    COST, CUDA_LEXIC, GEN, LEGALIZE, MULTILINEAR, OPB,
                    OPERATOR_COPIES, OPTIONAL_OUTPUTS, OPTIONS, ORACLE, PASSES,
                    PTR, REASSOCIATE, ROLLING, ROTATION, SINK, TAILS, TENSOR,
                    TILING, TUNING, YATETO)

GROUPS = {
    # A generator that hands its build to another answers from it.
    'delegation': ('tests/generators/test_autotune.py tests/plan/test_rolling.py '
                   'tests/plan/test_icache.py', [
        ('the kernel asked of the generator that handed it on',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    while built._built is not None:\n', '    while False:\n', 1)),
        ('a build taken over with the operands as the last probe named them',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    other._name_operands(other._descr_list)\n', '', 1)),
        ('the configuration the tuner picked tuned again',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    tuned._may_tune = False\n', '', 1)),
        ('a build handed on with this generator\'s own left to read',
         sub(Path('src/tensorforge/generators/generator.py'),
             '    self._sections = self._section = self._scopes = None\n', '',
             1)),
    ]),

    # The searches build with what they are handed, and the generator's
    # modules import one another one way.
    'drivers': ('tests/generators/test_tuning.py', [
        ('the tuner naming the generator',
         sub(Path('src/tensorforge/generators/tuning.py'),
             "    ctx = candidate.context(base, **override)\n",
             "    from tensorforge.generators.generator import Generator  # noqa\n"
             "    ctx = candidate.context(base, **override)\n", 1)),
        ('the lane search naming the generator',
         sub(Path('src/tensorforge/generators/lanes.py'),
             '    scores = {}\n    blocks = {}\n',
             '    from tensorforge.generators.generator import Generator  # noqa\n'
             '    scores = {}\n    blocks = {}\n', 1)),
        ('the preferences reading the tuner',
         sub(Path('src/tensorforge/generators/preferences.py'),
             '    flat = [op for d in descrs for op in d.operations()]\n',
             '    from tensorforge.generators.tuning import _flat\n'
             '    flat = _flat(descrs)\n', 1)),
    ]),

    # What a descriptor states beyond what the builders take, rewritten.
    'legalize': ('tests/generators/test_legalize.py', [
        ('an accumulation written in place',
         sub(LEGALIZE, '    if not d.add:\n      return d.dest, lambda: []',
             '    if True:\n      return d.dest, lambda: []', 1)),
        ('an operand on other axes read as it is',
         sub(LEGALIZE, '      if axes == list(range(rank)) or',
             '      if True or', 1)),
        ('the destination not cut at an operand\'s edge',
         sub(LEGALIZE, '  if all(list(box.lower()) == lower and list(box.upper()) == upper\n'
                       '         for box in boxes):',
             '  if True:', 1)),
        ('pieces written in place where the destination owes zeros',
         sub(LEGALIZE, '    if dest.owed_zeros() is None:\n      return dest, cells,',
             '    if True:\n      return dest, cells,', 1)),
        ('the factor dropped',
         sub(LEGALIZE, '    if alpha is None:\n      return []',
             '    if True:\n      return []', 1)),
        ('two hoists under one guard version',
         sub(LEGALIZE, '    version = -self._hoisted', '    version = -1', 1)),
        ('a number in the type it came in',
         sub(LEGALIZE, '      descr = _typed(descr)\n', '', 1)),
        ('a number in the type of the destination alone',
         sub(LEGALIZE, '  work = work_type(kinds, None)\n',
             '  work = d.dest.tensor.datatype if tensors else None\n', 1)),
        ('a number typed beside a tensor without a type',
         sub(LEGALIZE, '  if None in kinds:\n    return d\n', '', 1)),
        ('a number in half precision',
         sub(LEGALIZE, '    return datatype is Datatype.F64\n',
             '    return datatype is not None\n', 1)),
        ('a number single precision has as zero in single precision',
         sub(LEGALIZE, '          or single.tiny <= abs(value) <= single.max)\n',
             '          or abs(value) <= single.max)\n', 1)),
        ('a number single precision has as infinity in single precision',
         sub(LEGALIZE, '          or single.tiny <= abs(value) <= single.max)\n',
             '          or single.tiny <= abs(value))\n', 1)),
        ('zero left in the type it came in',
         sub(LEGALIZE, '  return (value == 0 or not np.isfinite(value)\n',
             '  return (not np.isfinite(value)\n', 1)),
        ('a parameter without axes taken for a number',
         sub(LEGALIZE, '          and not tensor.shape and tensor.has_values())\n',
             '          and not tensor.shape)\n', 1)),
        ('the caller\'s own number typed',
         sub(LEGALIZE, '    view.tensor = copy.copy(x.tensor)\n', '', 1)),
        ('a typed number that does not say what it stands for',
         sub(LEGALIZE, '    view.tensor.restates = x.tensor\n', '', 1)),
        ('a factor left in the type it came in',
         sub(LEGALIZE, '  scaled = typed(factor)\n', '  scaled = factor\n', 1)),
        ('an operand of an elementwise left in the type it came in',
         sub(LEGALIZE, "  operands = ('ops' if isinstance(d, MultilinearDescr)\n"
                       "              else 'args' if isinstance(d, CallDescr) else 'srcs')\n",
             "  operands = 'ops'\n", 1)),
        ('a ternary hoisted over the condition it writes',
         sub(LEGALIZE, ' or cond.tensor is d.dest.tensor:', ':', 1)),
        ('a root standing in for a power',
         sub(LEGALIZE, '    if minus_one(y):\n      return _rewritten(d, Operation.RCP, [0])',
             '    if _is_num(y) and y == 0.5:\n'
             '      return _rewritten(d, Operation.SQRT, [0])\n'
             '    if minus_one(y):\n      return _rewritten(d, Operation.RCP, [0])', 1)),
        ('a square left to the power',
         sub(LEGALIZE, '    if _is_num(y) and y == 2:', '    if False:', 1)),
        ('a product by one kept',
         sub(LEGALIZE, '      if one(d.srcs[other]):\n        return _rewritten(d, Operation.COPY',
             '      if False:\n        return _rewritten(d, Operation.COPY', 1)),
        ('an identity that drops the accumulation',
         sub(LEGALIZE, '                         add=d.add_mask(), alpha=d.alpha)',
             '                         alpha=d.alpha)', 1)),
    ]),

    # `wrap_outputs='auto'` confirmed by the target's compiler: the twin
    # without the reads built and both compiled, each read by its kernel's
    # own entry, the reads kept within the spill stores' slack and the
    # blocks under the warps' floor, the static price where no compiler is
    # found or it fails -- with the compiler stood in for.
    'outputscheck': ('tests/generators/test_wrap_outputs_check.py '
                     'tests/tooling/test_toolchain.py::test_ptxas_output_is_read '
                     'tests/tooling/test_toolchain.py::test_ptxas_entries_are_read_apart -n 4', [
        ('the spill left out of the verdict',
         sub(GEN, '    if spill > ai.OUTPUT_SPILL_SLACK or lost:\n',
             '    if lost:\n', 1)),
        ('the blocks left out of the verdict',
         sub(GEN, '    if spill > ai.OUTPUT_SPILL_SLACK or lost:\n',
             '    if spill > ai.OUTPUT_SPILL_SLACK:\n', 1)),
        ("the slack's edge refused",
         sub(GEN, '    if spill > ai.OUTPUT_SPILL_SLACK or lost:\n',
             '    if spill >= ai.OUTPUT_SPILL_SLACK or lost:\n', 1)),
        ('the blocks not kept',
         sub(ABSTR, 'OUTPUT_KEEP_BLOCKS = True\n', 'OUTPUT_KEEP_BLOCKS = False\n', 1)),
        ('the check switched off',
         sub(ABSTR, 'OUTPUT_COMPILE_CHECK = True\n', 'OUTPUT_COMPILE_CHECK = False\n', 1)),
        ('the spill traffic weighed, not the stores',
         sub(GEN, '      return (said.spill_stores if said.spill_stores is not None\n'
                  '              else said.spill_bytes or 0)\n',
             '      return said.spill_bytes or 0\n', 1)),
        ("ptxas's stores not kept apart",
         sub(Path('src/tensorforge/toolchain.py'),
             "                         spill_stores=fields.get('spillstores', 0))",
             '                         spill_stores=None)', 1)),
        ('the twin never taken over',
         sub(GEN, '      self._take_over(twin)\n      return True\n',
             '      return True\n', 1)),
        ('the compiler asked where nothing was taken',
         sub(GEN, '    if (not self._checks_outputs or not ai.OUTPUT_COMPILE_CHECK\n'
                  '            or not final._metrics.outputs_taken):\n',
             '    if (not self._checks_outputs or not ai.OUTPUT_COMPILE_CHECK):\n', 1)),
        ('the compiler asked without one found',
         sub(GEN, '    if not found:\n      # As before the check, the report too.\n'
                  '      return False\n',
             '    if False:\n      return False\n', 1)),
        ('a failed compilation read as figures',
         sub(GEN, '      why = (None if taken is not None and held is not None\n',
             '      why = (None if taken is not None or held is not None\n', 1)),
        ('an error in the check raised',
         sub(GEN, "    except Exception as error:                # noqa: BLE001\n"
                  "      why = f'failed",
             "    except ValueError as error:\n      why = f'failed", 1)),
        ('a take not counted',
         sub(ABSTR, '      metrics.record_outputs_taken()\n', '      pass\n', 1)),
        ('the twin built with the reads',
         sub(GEN, "  asked['wrap_outputs'] = 'never'\n",
             "  asked['wrap_outputs'] = 'auto'\n", 1)),
        ('the probes asking the compiler too',
         sub(GEN, '    other._checks_outputs = False\n', '', 1)),
        ('the name announced before the check',
         sub(GEN, '    if self._announce_identity and not self._defer_announce:\n'
                  '      registry().register(self._base_kernel_name,',
             '    if self._announce_identity:\n'
             '      registry().register(self._base_kernel_name,', 1)),
        ('a build taken over announced before the check',
         sub(GEN, '    if self._announce_identity and not self._defer_announce:\n'
                  '      registry().register(self.get_base_name(),',
             '    if self._announce_identity:\n'
             '      registry().register(self.get_base_name(),', 1)),
        ('a given name dropped by the twin',
         sub(GEN, '      twin._base_kernel_name = (final._base_kernel_name\n'
                  '                                if final._name_pinned else None)\n',
             '      twin._base_kernel_name = None\n', 1)),
        ('the twin named as the build beside it',
         sub(GEN, '      twin._base_kernel_name = (final._base_kernel_name\n'
                  '                                if final._name_pinned else None)\n',
             '      twin._base_kernel_name = final._base_kernel_name\n', 1)),
        ('the check reading every entry of the file',
         sub(GEN, '    return tuple(name + self._launch_suffix(launch)\n'
                  '                 for launch in range(len(self._launch_groups())))\n',
             '    return None\n', 1)),
        ('an entry read by a name it holds',
         sub(Path('src/tensorforge/toolchain.py'),
             "        if _source_name(m.group('name')) in names:\n",
             "        if any(n in m.group('name') for n in names):\n", 1)),
        ('every block refused, the warps a build keeps aside',
         sub(GEN, '            and warps < ai.OUTPUT_WARPS_FLOOR)\n',
             '            )\n', 1)),
        ("the warps' floor itself refused",
         sub(GEN, '            and warps < ai.OUTPUT_WARPS_FLOOR)\n',
             '            and warps <= ai.OUTPUT_WARPS_FLOOR)\n', 1)),
    ]),

    # The stack and the width of the matrix instruction as the tuner's knobs,
    # and the bound per element they are weighed by.
    'tune': ('tests/generators/test_autotune.py tests/amd/test_matrix_columns.py '
             'tests/plan/test_stack_elements.py', [
        ('a stacked build\'s bound left per stack',
         sub(BOUND, "    if b is None or stack == 1:\n        return b",
             "    if True:\n        return b", 1)),
        ('the rounds of a persistent grid counted in elements',
         sub(TUNING, "            stacks = -(-self.batch // _stack_of(gen))",
             "            stacks = self.batch", 1)),
        ('an asked width left to the count',
         sub(TILING, "        if asked:\n            fits = (",
             "        if False:\n            fits = (", 1)),
        ('the stack not offered',
         sub(TUNING, "            knobs.append(Knob('stack_elements', lambda c: (2,)))",
             "            pass", 1)),
        ('the width not offered',
         sub(TUNING, "            knobs.append(Knob('matrix_columns', widths))",
             "            pass", 1)),
        ('the stack and the width offered to the static scorer',
         sub(TUNING, "    if mode == 'compiled':\n        if context.target.prefs.tune_stack",
             "    if True:\n        if context.target.prefs.tune_stack", 1)),
        ('the space built for the scorer asked for, not the one that ranks',
         sub(TUNING, "    knobs = simple_space(descrs, context, mode=mode)",
             "    knobs = simple_space(descrs, context)", 1)),
        ('the residency counted in multiplications',
         sub(TUNING, "    return (cliff, issue, -resident * _stack_of(gen),",
             "    return (cliff, issue, -resident,", 1)),
        ('a list that does not stack offered the stack',
         sub(TUNING, "    except GenerationError:\n        return False\n    return True",
             "    except GenerationError:\n        return True\n    return True", 1)),
        ('the candidates built from the stacked list',
         sub(GEN, "    given = self._unstacked\n", "    given = self._given\n", 1)),
        ('an asked stack turned anyway',
         sub(GEN, "        fixed[name] = getattr(opts, name)", "        pass", 1)),
        ('a knob without values ending the enumeration',
         sub(TUNING, "        for v in knobs[i].values(cand) or (None,):",
             "        for v in knobs[i].values(cand):", 1)),
    ]),

    # A grid barrier as a launch boundary (`GridBarrierDescr` without
    # `Options.cooperative_grid`): the cut, each launch's kernel, grid and
    # wait, and the cooperative launch behind the option.
    'launchcut': ('tests/generators/test_launch_boundary.py '
                  '--deselect tests/generators/test_launch_boundary.py::test_gpu_two_launches_compute_what_the_cooperative_one_does '
                  'tests/kernels/test_kernels.py::test_barriers_cases_construct_and_generate '
                  'tests/nvidia/test_launch_control.py::test_a_grid_barrier_is_a_launch_boundary_of_two_queues', [
        ('a grid barrier kept in one cooperative launch',
         sub(GEN, "    if getattr(self._context.get_user_options(), 'cooperative_grid', False):\n      return False\n    return self._context.target.backend in ('cuda', 'hip')\n",
             '    return False\n', 1)),
        ('the cooperative launch where it is not asked for',
         sub(GEN, "    if getattr(self._context.get_user_options(), 'cooperative_grid', False):\n      return False\n",
             '', 1)),
        ('the launch after the cut started rotated',
         sub(GEN, '      if ssection.barrier or ssection.block_barrier or ssection.launch_cut:\n',
             '      if ssection.barrier or ssection.block_barrier:\n', 1)),
        ('every launch sized by the first count',
         sub(GEN, '                          for i in self._launch_groups()[launch_index])\n',
             '                          for i in [0])\n', 1)),
        ('the launch after the cut never issued',
         sub(GEN, '      for launch in range(1, len(groups)):\n        suffix = self._launch_suffix(launch)\n',
             '      for launch in range(1, 1):\n        suffix = self._launch_suffix(launch)\n', 1)),
        ('one wait for all the launches',
         sub(GEN, '        if placed:\n          section.body = body\n          break\n',
             '        if placed:\n          section.body = body\n          return\n', 1)),
        ('what another launch writes read as free',
         sub(GEN, '    writes = griddep.written(section.body for section in self._sections)\n    for group in self._launch_groups():\n',
             '    for group in self._launch_groups():\n      writes = griddep.written(self._sections[i].body for i in group)\n', 1)),
        ('the sections after the cut in the first kernel',
         sub(GEN, '      if section.launch_cut and i + 1 < len(self._sections):\n        groups.append([])\n',
             '', 1)),
    ]),

    # The blocks a launch starts (`Generator._generate_launch_config`): as many as the batch fills, up to what the
    # device holds.
    'launchgrid': ('tests/generators/test_launch_grid.py -n 4', [
        ('as many blocks as elements where the device holds them',
         sub(GEN, "          num_blocks = f'std::min(gridsize, {blocks})'\n        else:\n",
             "          num_blocks = f'std::min(gridsize, {stacks})'\n        else:\n", 1)),
        ('as many blocks as elements where the Xe-cores size the grid',
         sub(GEN, "          num_blocks = f'std::min(gridsize, {blocks})'\n        elif resident > 0:\n",
             "          num_blocks = f'std::min(gridsize, {stacks})'\n        elif resident > 0:\n", 1)),
        ('as many blocks as elements in a resident grid',
         sub(GEN, "          num_blocks = f'std::min<std::size_t>({held}, {blocks})'\n",
             "          num_blocks = f'std::min<std::size_t>({held}, {stacks})'\n", 1)),
        ('a last block that is not full left out',
         sub(GEN, "              f'({stacks} + {mults_per_block} - 1) / {mults_per_block}')\n",
             "              f'{stacks} / {mults_per_block}')\n", 1)),
        ('a launch sized by its first section alone',
         sub(GEN, '                          for i in self._launch_groups()[launch_index])\n',
             '                          for i in self._launch_groups()[launch_index][:1])\n', 1)),
        ('a launch sized by its shortest section',
         sub(GEN, "    stacks = functools.reduce('std::max({}, {})'.format, each)\n",
             "    stacks = functools.reduce('std::min({}, {})'.format, each)\n", 1)),
    ]),

    # A kernel's dynamic shared memory allowed before the occupancy query that
    # sizes its grid (`cuda_lexic.get_launch_size`) and before its launch
    # (`_generate_launcher`): past 48 KB CUDA answers 0 blocks for a kernel
    # not yet allowed it, and the static grid fell back to one block per SM.
    # Each mutant breaks one half, for the first kernel or the cut's next.
    'sharedorder': ('tests/generators/test_launch_shared_order.py', [
        ('the occupancy asked with the shared memory not allowed',
         sub(CUDA_LEXIC, '      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});\n'
                         '      CHECK_ERR;\n'
                         '      cudaOccupancyMaxActiveBlocksPerMultiprocessor(',
             '      cudaOccupancyMaxActiveBlocksPerMultiprocessor(', 1,
             within='CudaLexic.get_launch_size')),
        ('the shared memory allowed only after the occupancy is asked',
         sub(CUDA_LEXIC, '      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});\n'
                         '      CHECK_ERR;\n'
                         '      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, {func_name}, {block}.x * {block}.y * {block}.z, {shmem});\n'
                         '      CHECK_ERR;\n',
             '      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, {func_name}, {block}.x * {block}.y * {block}.z, {shmem});\n'
             '      CHECK_ERR;\n'
             '      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});\n'
             '      CHECK_ERR;\n', 1)),
        ('the default 48 KB allowed before the query, not the size asked about',
         sub(CUDA_LEXIC, 'cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});\n'
                         '      CHECK_ERR;\n'
                         '      cudaOccupancyMaxActiveBlocksPerMultiprocessor(',
             'cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);\n'
             '      CHECK_ERR;\n'
             '      cudaOccupancyMaxActiveBlocksPerMultiprocessor(', 1,
             within='CudaLexic.get_launch_size')),
        ('the first kernel launched with no shared memory allowed by the launcher',
         sub(GEN, "      if self._ceiling is None:\n"
                  "        writer(lexic.set_shmem_size(kernel_name, 'config.sharedMemBytes'))\n",
             '', 1)),
        ('the launch after the cut launched with no shared memory allowed by the launcher',
         sub(GEN, "          writer(lexic.set_shmem_size(kernel_name + suffix,\n"
                  "                                      f'{config}.sharedMemBytes'))\n",
             '', 1)),
        ('the launch after the cut allowed its shared memory only after it is launched',
         sub(GEN, "          writer(lexic.set_shmem_size(kernel_name + suffix,\n"
                  "                                      f'{config}.sharedMemBytes'))\n"
                  "          writer(f'{call(kernel_name + suffix, f\"grid{launch}\", f\"block{launch}\", f\"{config}.sharedMemBytes\")};')\n",
             "          writer(f'{call(kernel_name + suffix, f\"grid{launch}\", f\"block{launch}\", f\"{config}.sharedMemBytes\")};')\n"
             "          writer(lexic.set_shmem_size(kernel_name + suffix,\n"
             "                                      f'{config}.sharedMemBytes'))\n", 1)),
    ]),

    # `Options.ceiling_dispatch`: the kernel's body a second time under launch bounds that leave a thread fewer
    # registers, which bounds and for which kernels, and the launcher that takes that function where it saves a round.
    # An output that an element may leave out: what stands under the
    # condition that it does not, and what nothing may be read of.
    'optional': ('tests/generators/test_optional_outputs.py '
                 'tests/frontend/test_indexed_addressing.py -n 4', [
        ('what nothing reads computed by every element',
         sub(OPTIONAL_OUTPUTS, '    return [_under(descr, output) if n in writes else descr\n'
                               '            for n, descr in enumerate(descrs)]\n', '    return descrs\n', 1)),
        ('what others read computed where there is a place alone',
         sub(OPTIONAL_OUTPUTS, '  if not reads:\n', '  if True:\n', 1)),
        ('copied to the output behind the first write',
         sub(OPTIONAL_OUTPUTS, '  out.insert(writes[-1] + 1, _under(store, output))\n',
             '  out.insert(writes[0] + 1, _under(store, output))\n', 1)),
        ('copied for every element',
         sub(OPTIONAL_OUTPUTS, '  out.insert(writes[-1] + 1, _under(store, output))\n',
             '  out.insert(writes[-1] + 1, store)\n', 1)),
        ('read ahead of the first write',
         sub(OPTIONAL_OUTPUTS, '  if (not writes or min(reads) <= writes[0] or descrs[writes[0]].condition\n',
             '  if (not writes or descrs[writes[0]].condition\n', 1)),
        ('read behind a write of a part',
         sub(OPTIONAL_OUTPUTS, '          or not _whole(descrs[writes[0]])):\n', '          ):\n', 1)),
        ('a sum taken for the whole of it',
         sub(OPTIONAL_OUTPUTS, "  if view is None or getattr(descr, 'add', False):\n", '  if view is None:\n', 1)),
        ('a write under a condition taken for every element\'s',
         sub(OPTIONAL_OUTPUTS, '  if (not writes or min(reads) <= writes[0] or descrs[writes[0]].condition\n',
             '  if (not writes or min(reads) <= writes[0]\n', 1)),
        ('a slice taken for the whole of it',
         sub(OPTIONAL_OUTPUTS, '  return not view.sliced or (\n', '  return True or (\n', 1)),
        ('a temporary left out',
         sub(OPTIONAL_OUTPUTS, '  if output.is_tmp or not output.addressing.kind.by_pointer():\n',
             '  if not output.addressing.kind.by_pointer():\n', 1)),
        ('left out where no pointer says so',
         sub(OPTIONAL_OUTPUTS, '  if output.is_tmp or not output.addressing.kind.by_pointer():\n',
             '  if output.is_tmp:\n', 1)),
        # The temporaries that are computed for such an output alone.
        ('what is computed for one alone computed by every element',
         sub(OPTIONAL_OUTPUTS, '  return _with_their_temporaries(descr_list) if outputs else descr_list\n',
             '  return descr_list\n', 1)),
        ('what others read as well computed for one alone',
         sub(OPTIONAL_OUTPUTS, '            if any(output is one for one in under)]\n', '            ]\n', 1)),
        ('the value before computed for the readers of the next',
         sub(OPTIONAL_OUTPUTS, '        asked.pop(key, None)\n', '        pass\n', 1)),
        ('a value of two operations begun by the second',
         sub(OPTIONAL_OUTPUTS, '      if _whole(part) and len(places) == len(part.condition or ()):\n',
             '      if len(places) == len(part.condition or ()):\n', 1)),
        ('a value begun by what not every element runs',
         sub(OPTIONAL_OUTPUTS, '      if _whole(part) and len(places) == len(part.condition or ()):\n',
             '      if _whole(part):\n', 1)),
        ('a condition computed where there is a place alone',
         sub(OPTIONAL_OUTPUTS, '(part.side_reads(), ())):\n', '(part.side_reads(), places)):\n', 1)),
        ('no input that nothing needs',
         sub(ORACLE, '        if base in self.unneeded:\n            self._refuse(\'read\'',
             '        if False:\n            self._refuse(\'read\'', 1)),
        ('the condition stated once more each time',
         sub(OPTIONAL_OUTPUTS, '  if any(literal.key() == place.key() for literal in held):\n    return descr\n',
             '', 1)),
        ('the conditions the operation had forgotten',
         sub(OPTIONAL_OUTPUTS, '  return descr.under([*held, place])\n', '  return descr.under([place])\n', 1)),
        ('an offset added to a null pointer',
         sub(PTR, "    if getattr(obj, 'optional', False):\n      # Null", "    if False:\n      # Null", 1)),
        ('the output read for whether there is one',
         sub(CONDITIONAL, "    return bool(getattr(symbol.obj, 'optional', False))\n", '    return False\n', 1)),
        ('a kernel that does not say so',
         sub(GEN, "      if obj.optional:\n        row['optional'] = True\n", '', 1)),
        ('a description that says nothing of it read as one that leaves out none',
         sub(YATETO, "    if 'optional' not in d['flags'] and self._version in (9, 10):\n",
             '    if False:\n', 1)),
        ('what the description says forgotten',
         sub(YATETO, "    self._cache[name].optional = bool(d['flags'].get('optional', False))\n", '', 1)),
    ]),
    'ceilingdispatch': ('tests/generators/test_ceiling_dispatch.py -n 4', [
        ('the room asked about without its shared memory allowed',
         sub(CUDA_LEXIC, '      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});\n'
                         '      CHECK_ERR;\n', '', 1,
             within='CudaLexic.function_room')),
        ('the room asked about with the default 48 KB allowed',
         sub(CUDA_LEXIC, 'cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});\n',
             'cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);\n', 1,
             within='CudaLexic.function_room')),
        ("the emptiest part's warps taken for every part's",
         sub(CEILING, "    held = -(-blocks * _warps(hw, threads) // PARTS)\n",
             "    held = max(1, blocks * _warps(hw, threads) // PARTS)\n", 1)),
        ("registers given out one by one",
         sub(CEILING, "a_lane // held // 8 * 8)\n", "a_lane // held)\n", 1)),
        ("more registers than a thread can name",
         sub(CEILING, "    return min(hw.max_reg_per_thread // 4, a_lane // held // 8 * 8)\n",
             "    return a_lane // held // 8 * 8\n", 1)),
        ("a body at the bound of an estimate given the next one's registers",
         sub(CEILING, "        warps = next(count for count, most in table if need <= most)\n",
             "        warps = next(count for count, most in table if need < most)\n", 1)),
        ("the slot form's second function by the per-element kernels' estimates",
         sub(CEILING, "        warps = next(count for count, most in table if need <= most)\n",
             "        warps = next(count for count, most in WARPS if need <= most)\n", 1)),
        ("as many blocks asked for as a part is to hold warps",
         sub(CEILING, "        blocks = warps * PARTS // _warps(hw, threads)\n", "        blocks = warps\n", 1)),
        ("a ceiling for a body smaller than any measured",
         sub(CEILING, "        if need < least:\n            return None\n", "", 1)),
        ("more blocks than the shared memory has room for",
         sub(CEILING, "    if held is not None:\n        blocks = min(blocks, held)\n", "", 1)),
        ("a second function with every register the first one has",
         sub(CEILING, "    return (None if left >= hw.max_reg_per_thread // 4\n"
                      "            else Ceiling(blocks, left, spill))\n",
             "    return Ceiling(blocks, left, spill)\n", 1)),
        ("a transfer's loop taken for a rolled one",
         sub(CEILING, " and s.attr('unroll') is not True\n", "\n", 1)),
        ("a loop ahead of the one over the batch taken for the element's",
         sub(CEILING, "               if loop.attr('next') is not None or loop.attr('batch')\n",
             "", 1)),
        ("a loop over the batch written as text not looked into",
         sub(CEILING, "               if loop.attr('next') is not None or loop.attr('batch')\n",
             "               if loop.attr('next') is not None\n", 1)),
        ("a body with a loop inside given a second function",
         sub(GEN, "    if any(ceiling.rolled(section.body) for section in self._sections):\n",
             "    if False:\n", 1)),
        ("a bound the caller asked for passed over",
         sub(GEN, "    if options.min_blocks_per_sm != 1:\n", "    if False:\n", 1)),
        ("a second function where it was measured to lose",
         sub(GEN, "        and not str(target.hw.model).startswith(ceiling.ARCHS)):\n",
             "        and False):\n", 1)),
        ("a number of blocks asked for in vain where the rule does not hold",
         sub(GEN, "    if (options.ceiling_dispatch == 'auto'\n"
                  "        and not str(target.hw.model).startswith(ceiling.ARCHS)):\n",
             "    if not str(target.hw.model).startswith(ceiling.ARCHS):\n", 1)),
        ("a form of several elements given a second function that is not the slot form",
         sub(GEN, "    if slots and element_group.plan_form(self._element_group) != 'slots':\n"
                  "      return 'a multi-element form'\n", "", 1)),
        ("a grid that is not the device's counted in rounds of it",
         sub(GEN, "    if not slots and (not self._launch.persistent or options.resident_grid > 0\n",
             "    if False and (not self._launch.persistent or options.resident_grid > 0\n", 1)),
        ("the slot form refused for its grid",
         sub(GEN, "    if not slots and (not self._launch.persistent or options.resident_grid > 0\n",
             "    if (not self._launch.persistent or options.resident_grid > 0\n", 1)),
        ("the slot form refused for the per-element kernel of its small batches",
         sub(GEN, "    if self._tuned is not None or (self._small is not None and not slots):\n",
             "    if self._tuned is not None or self._small is not None:\n", 1)),
        ("the slot form's bodies on GH200 by the least estimate of the per-element kernels",
         sub(CEILING, "    return dict(least=slot_least(hw, fp_type), spill=SLOT_SPILL,\n",
             "    return dict(least=LEAST, spill=SLOT_SPILL,\n", 1)),
        ("the slot form's second function in double precision by the bounds of single",
         sub(CEILING, "                table=SLOT_FITS.get(fp_type.size(), WARPS))\n",
             "                table=SLOT_FITS.get(4))\n", 1)),
        ("a long predictor's second function by the estimate",
         sub(CEILING, "    if chained and long is not None and overlong(hw, bodies):\n", "    if False:\n", 1)),
        ("a long body of one phase given a long predictor's second function",
         sub(CEILING, "    if chained and long is not None and overlong(hw, bodies):\n",
             "    if long is not None and overlong(hw, bodies):\n", 1)),
        ("a short predictor given a long one's second function",
         sub(CEILING, "    if chained and long is not None and overlong(hw, bodies):\n",
             "    if chained and long is not None:\n", 1)),
        ("a long predictor's second function where it was not measured",
         sub(CEILING, "                 for arch, sizes in LONG_CHAIN.items()\n"
                      "                 if str(hw.model).startswith(arch)), None)\n",
             "                 for arch, sizes in LONG_CHAIN.items()), None)\n", 1)),
        ("every statement taken for an instruction",
         sub(CEILING, "    count = sum(s.op in MACHINE for body in bodies for s in walk_stmts(body))\n",
             "    count = sum(1 for body in bodies for s in walk_stmts(body))\n", 1)),
        ("the code of the first section alone measured",
         sub(CEILING, "    count = sum(s.op in MACHINE for body in bodies for s in walk_stmts(body))\n",
             "    count = sum(s.op in MACHINE for s in walk_stmts(next(iter(bodies))))\n", 1)),
        ("a predictor taken for a section of one phase",
         sub(GEN, "            bool(self._element_group.lanes.phases),\n", "            False,\n", 1)),
        ("the blocks asked for given way to the rule's",
         sub(GEN, "      if asked != 'auto':\n        rule['blocks'] = asked\n", "", 1)),
        ("the slot form's least estimate of single precision for double",
         sub(CEILING, "    return SLOT_LEAST_SM90.get(fp_type.size(), float('inf'))\n",
             "    return SLOT_LEAST_SM90[4]\n", 1)),
        ("GH200's least estimate of the slot form for every GPU",
         sub(CEILING, "    if not str(hw.model).startswith('sm_90'):\n        return LEAST\n", "", 1)),
        ("a second function launched for as many rounds",
         sub(GEN, "             '< (count + round.first - 1) / round.first;')\n",
             "             '<= (count + round.first - 1) / round.first;')\n", 1)),
        ("a round that is full taken for one more",
         sub(GEN, "      writer('return (count + round.second - 1) / round.second '\n",
             "      writer('return (count + round.second) / round.second '\n", 1)),
        ("a round of the slot form counted in its blocks' warps",
         sub(GEN, "    elements = (self._launch.mults_per_block * max(1, self._stack)\n"
                  "                if self._element_group is None\n"
                  "                else self._element_group.elements)\n",
             "    elements = self._launch.mults_per_block * max(1, self._stack)\n", 1)),
        ("a round of the per-element kernel counted in blocks, not in their elements",
         sub(GEN, "    elements = (self._launch.mults_per_block * max(1, self._stack)\n",
             "    elements = (max(1, self._stack)\n", 1)),
        ("a round of no elements where an SM holds no block",
         sub(GEN, "        writer(f'const std::size_t first = std::max<std::size_t>(1, '\n"
                  "               f'static_cast<std::size_t>({elements}) * smCount * held);')\n",
             "        writer(f'const std::size_t first = '\n"
             "               f'static_cast<std::size_t>({elements}) * smCount * held;')\n", 1)),
        ("a candidate of a search built with a second function",
         sub(GEN, "    gen._checks_outputs = False\n    gen._may_ceiling = False\n",
             "    gen._checks_outputs = False\n", 1)),
        ("the twin of small batches given a second function",
         sub(GEN, "      twin._may_ceiling = False\n", "", 1)),
        ("the second function under the bounds of the first",
         sub(GEN, "      min_blocks = self._ceiling.blocks\n", "      pass\n", 1)),
        ("a second function launched that the compiler spilled for",
         sub(GEN, "    return (f'heldLarge > held && localLarge <= local + '\n"
                  "            f'{self._ceiling.spill}')\n",
             "    return 'heldLarge > held'\n", 1)),
        ("as much spilled for the slot form's second function as per element",
         sub(CEILING, "    return dict(least=slot_least(hw, fp_type), spill=SLOT_SPILL,\n",
             "    return dict(least=slot_least(hw, fp_type), spill=SPILL,\n", 1)),
        ("a second function launched of which an SM holds no more",
         sub(GEN, "    return (f'heldLarge > held && localLarge <= local + '\n",
             "    return (f'localLarge <= local + '\n", 1)),
        ("the first function launched behind the second",
         sub(GEN, "          writer(f'{call(large_name, \"grid\", \"block\", \"config.sharedMemBytes\")};')\n"
                  "          writer('CHECK_ERR;')\n"
                  "          writer('return;')\n",
             "          writer(f'{call(large_name, \"grid\", \"block\", \"config.sharedMemBytes\")};')\n"
             "          writer('CHECK_ERR;')\n", 1)),
        ("the second function over the grid of the first",
         sub(GEN, "      if self._ceiling is not None and not large:\n"
                  "        with writer.If(self._fewer_rounds(counts[0])):\n",
             "      if False:\n        with writer.If(self._fewer_rounds(counts[0])):\n", 1)),
        ("the option in the line of the options",
         sub(OPTIONS, "        parse=parse_ceiling_dispatch,\n        codegen=False,\n",
             "        parse=parse_ceiling_dispatch,\n        codegen=True,\n", 1)),
        ("the oracle reading the names of every kernel of the file",
         sub(ORACLE, "    if head < 0 or behind < 0:\n        return src\n    depth = 0\n", "    return src\n    depth = 0\n", 1,
             within='_first_kernel')),
        ("the oracle reading what stands between the first kernel and the next",
         sub(ORACLE, "            return src[:head + brace.end()]\n", "            return src[:behind]\n", 1,
             within='_first_kernel')),
    ]),

    # The dense copies a generated file defines of operators the caller stores sparse (`Options.dense_copies`): which
    # operators and which of their readers, the box and the numbers of a copy, how it is laid out, and that a kernel
    # reads it and is handed no such parameter.
    'densecopies': ('tests/generators/test_dense_copies.py -n 4', [
        ("an operator stored dense copied",
         sub(OPERATOR_COPIES, "        if (tensor is None or not _copyable(tensor) or tensor.is_dense()\n",
             "        if (tensor is None or not _copyable(tensor)\n", 1)),
        ("an operator of any kind copied",
         sub(OPERATOR_COPIES, "        if (tensor is None or not _copyable(tensor) or tensor.is_dense()\n",
             "        if (tensor is None or tensor.is_dense()\n", 1)),
        ("a reader whose lanes run elsewhere given the copy",
         sub(OPERATOR_COPIES, "                or not _lanes_along_rows(descr)):\n", "                ):\n", 1)),
        ("lanes along any axis taken for lanes along the rows",
         sub(OPERATOR_COPIES, "    return (bool(target) and len(target[0]) == 2 and target[0][0] == 0\n",
             "    return (bool(target) and len(target[0]) == 2\n", 1)),
        ("a transposed operator taken for a plain one",
         sub(OPERATOR_COPIES, "            and list(getattr(descr, 'permute', [[0, 1]])[0]) == [0, 1])\n", "            )\n", 1)),
        ("the numbers the operator does not store in the copy",
         sub(OPERATOR_COPIES, "        if tensor.spp.is_nz(cell):\n", "        if True:\n", 1)),
        ("a product that gathers its entries given the copy",
         sub(OPERATOR_COPIES, "        if _gathered(entries[id(tensor)], box, gather):\n", "        if False:\n", 1)),
        ("a row of more entries than a lane gathers taken for gathered",
         sub(OPERATOR_COPIES, "    return max(widest) <= most and 2 * sum(widest) <= sum(\n",
             "    return 2 * sum(widest) <= sum(\n", 1)),
        ("a product taken for gathered that saves too few steps",
         sub(OPERATOR_COPIES, "    return max(widest) <= most and 2 * sum(widest) <= sum(\n",
             "    return max(widest) <= most and sum(widest) <= sum(\n", 1)),
        ("the rows of every slot counted as one",
         sub(OPERATOR_COPIES, "    slots = [held[row:row + 32] for row in range(0, len(held), 32)]\n",
             "    slots = [held]\n", 1)),
        ("the whole operator asked where a reader reads a window",
         sub(OPERATOR_COPIES, "    held = _window(numbers, box)\n    slots", "    held = numbers != 0\n    slots", 1)),
        ("a copy over the last reader's window alone",
         sub(OPERATOR_COPIES, "    for key, (tensor, *boxes) in windows.items():\n",
             "    for key, (tensor, *boxes) in windows.items():\n        boxes = boxes[-1:]\n", 1)),
        ("a table of any size",
         sub(OPERATOR_COPIES, "        if (upper[0] - lower[0]) * (upper[1] - lower[1]) > DENSE_CELLS:\n", "        if False:\n", 1)),
        ("a table of the most cells left out",
         sub(OPERATOR_COPIES, "        if (upper[0] - lower[0]) * (upper[1] - lower[1]) > DENSE_CELLS:\n",
             "        if (upper[0] - lower[0]) * (upper[1] - lower[1]) >= DENSE_CELLS:\n", 1)),
        ("a copy over all of the operator",
         sub(OPERATOR_COPIES, "        clone.bbox = BoundingBox(lower, upper)\n", "", 1)),
        ("a copy as sparse as the operator",
         sub(OPERATOR_COPIES, "        clone.spp = FullSPP(clone.shape)\n", "", 1)),
        ("two copies of one name",
         sub(OPERATOR_COPIES, "        clone = _clone(tensor, number + len(copies))\n", "        clone = _clone(tensor, number)\n", 1)),
        ("a copy named as though it were the first",
         sub(OPERATOR_COPIES, "        clone = _clone(tensor, number + len(copies))\n", "        clone = _clone(tensor, len(copies))\n", 1)),
        ("what an earlier build derived of the operator kept",
         sub(OPERATOR_COPIES, "    forget_derived(clone)\n    return clone\n", "    return clone\n", 1)),
        ("a copy stored as an earlier build wanted the operator",
         sub(OPERATOR_COPIES, "    for field, value in _UNSTORED.items():\n        setattr(clone, field, value)\n", "", 1)),
        ("a copy handed over by the caller",
         sub(OPERATOR_COPIES, "    clone.residence = Residence.MODULE\n", "", 1)),
        ("the readers of the storage given the copy as well",
         sub(OPERATOR_COPIES, "           if (id(descr) in readers\n               and id(descr.ops[0].tensor) in copies) else descr\n",
             "           if id(descr.ops[0].tensor) in copies else descr\n", 1)),
        ("the caller's description changed",
         sub(OPERATOR_COPIES, "    ops[0] = copy.copy(ops[0])\n", "", 1)),
        ("a copy stored column by column, whatever its readers want",
         sub(MULTILINEAR, "            or getattr(obj, 'dense_copy', False))\n", "            )\n", 1)),
        ("a copy left as it is where the host prepares nothing",
         sub(MULTILINEAR, "        if not (_copies(a_obj)\n                or self._context.get_user_options().prepare_operands):\n",
             "        if not self._context.get_user_options().prepare_operands:\n", 1)),
        ("copies though they are turned off",
         sub(GEN, "    unasked = (options.dense_copies == 'auto'\n               and ",
             "    unasked = (", 1)),
        ("copies on every backend, asked for or not",
         sub(GEN, "               and context.target.backend in ('cuda', 'oneapi'))\n",
             "               and True)\n", 1)),
        ("copies on no other backend, asked for or not",
         sub(GEN, "    if (options.dense_copies == 'on' and not context.target.explicit_simd\n        or unasked):\n",
             "    if unasked:\n", 1)),
        ("copies for the explicit vector",
         sub(GEN, "    if (options.dense_copies == 'on' and not context.target.explicit_simd\n",
             "    if (options.dense_copies == 'on'\n", 1)),
        ("copies unasked under CUDA alone",
         sub(GEN, "               and context.target.backend in ('cuda', 'oneapi'))\n",
             "               and context.target.backend == 'cuda')\n", 1)),
        ("copies unasked under any backend on Intel",
         sub(GEN, "               and context.target.backend in ('cuda', 'oneapi'))\n",
             "               and (context.target.backend == 'cuda'\n                    or context.target.hw.vendor == 'intel'))\n", 1)),
        ("every product with a copy, however few entries a row has",
         sub(GEN, "                                   (options.ell_gather or 0) if gathers else 0,\n",
             "                                   0,\n", 1)),
        ("an operator of few entries left as it is where no lane gathers",
         sub(GEN, "                                   (options.ell_gather or 0) if gathers else 0,\n",
             "                                   options.ell_gather or 0,\n", 1)),
        ("a copy of an operator of one run a column on Intel too",
         sub(GEN, "                      else (Generator.COPY_RUNS, 0))\n",
             "                      else (0, 0))\n", 1)),
        ("no copy of one on any target",
         sub(GEN, "      runs = part = 0\n", "      runs, part = Generator.COPY_RUNS, 0\n", 1)),
        ("copies unasked on Intel wherever there is one that is asked for",
         sub(GEN, "        runs, part = (Generator.COPY_UNASKED if unasked\n",
             "        runs, part = (Generator.COPY_UNASKED if False\n", 1)),
        ("copies asked for on Intel only where there is one unasked",
         sub(GEN, "        runs, part = (Generator.COPY_UNASKED if unasked\n",
             "        runs, part = (Generator.COPY_UNASKED if True\n", 1)),
        ("copies unasked under CUDA only where Intel has one",
         sub(GEN, "      runs = part = 0\n", "      runs, part = Generator.COPY_UNASKED if unasked else (0, 0)\n", 1)),
        ("copies unasked from five runs in two columns on",
         sub(GEN, "  COPY_UNASKED = (3, 0.5)\n", "  COPY_UNASKED = (2.5, 0.5)\n", 1)),
        ("copies unasked for a third of a kernel",
         sub(GEN, "  COPY_UNASKED = (3, 0.5)\n", "  COPY_UNASKED = (3, 0.3)\n", 1)),
        ("no copies for half of a kernel",
         sub(OPERATOR_COPIES, "        if list_flops(reading) < part * list_flops(whole):\n",
             "        if list_flops(reading) <= part * list_flops(whole):\n", 1)),
        ("every product with an operator of its own counted",
         sub(OPERATOR_COPIES, "        reading = [old for old, new in zip(descrs, out) if new is not old]\n",
             "        reading = [old for old, new in zip(descrs, out) if old.ops]\n", 1)),
        ("a copy from two runs a column on",
         sub(GEN, "  COPY_RUNS = 1.5\n", "  COPY_RUNS = 2\n", 1)),
        ("a copy from five runs in four columns on",
         sub(GEN, "  COPY_RUNS = 1.5\n", "  COPY_RUNS = 1.25\n", 1)),
        ("every entry a run of its own",
         sub(OPERATOR_COPIES, "    begins[1:] &= ~held[:-1]\n", "", 1)),
        ("a run that began ahead of the window forgotten",
         sub(OPERATOR_COPIES, "    begins[1:] &= ~held[:-1]\n",
             "    begins[1:] &= ~held[:-1]\n    begins[0] = False\n", 1)),
        ("a column that holds nothing among those with runs",
         sub(OPERATOR_COPIES, "            columns += int(held.any(axis=0).sum())\n",
             "            columns += held.shape[1]\n", 1)),
        ("the runs of the whole operator for those of a window",
         sub(OPERATOR_COPIES, "            held = _window(entries[key], box)\n", "            held = entries[key] != 0\n", 1)),
        ("the runs of the last window for those of all",
         sub(OPERATOR_COPIES, "            found += _runs(held)\n            columns += ",
             "            found = _runs(held)\n            columns = ", 1)),
        ("a multi-element kernel that reads copies",
         sub(GEN, "      if dense and self._group_plan(self._descr_list, context)[0] is None:\n", "      if dense:\n", 1)),
        ("a table that is not written",
         sub(GEN, "        self._module_operands += dense\n", "", 1)),
        ("no zeros ahead of a copy that begins at a later row",
         sub(GEN, "      tensor.table_head = self._table_head(tensor)\n", "      pass\n", 1)),
        ("no zeros ahead of the narrow kernel's own table",
         sub(GEN, "      head = self._table_head(tensor)\n", "      head = 0\n", 1)),
        ("zeros ahead of every table",
         sub(GEN, "            if any(other is tensor for other in self._read_ahead) else 0)\n",
             "            if True else 0)\n", 1)),
        ("the address of the zeros for that of the first number",
         sub(TENSOR, "        return str(self.table_head)\n", "        return '0'\n", 1)),
        ("a window shifted against its result's taken for one that begins later",
         sub(OPERATOR_COPIES, "            if (int(view.storage_box().lower()[0]) - int(window.lower()[0])\n",
             "            if (int(view.bbox.lower()[0]) - int(window.lower()[0])\n", 1)),
        ("a row of the result asked for that the copy begins with",
         sub(OPERATOR_COPIES, "                    < int(tensor.get_bbox().lower()[0])):\n",
             "                    < int(window.lower()[0])):\n", 1)),
        ("a multi-element kernel planned over the copies",
         sub(GEN, "    self._element_group, why = ((None, None) if self._spread\n"
                  "                                else self._group_plan(self._descr_list,\n"
                  "                                                      self._context))\n",
             "    self._element_group, why = self._group_plan(self._descr_list, self._context)\n", 1)),
        ("a number taken for a word",
         sub(OPTIONS, "  if value not in DENSE_COPIES:\n", "  if not value:\n", 1)),
    ]),

    # The same where the tuner has picked a kernel for large batches and one for small ones, each a single function.
    'ceilingtuned': ('tests/generators/test_batch_dispatch.py::'
                     'test_the_launcher_hands_small_batches_to_the_second_kernel', [
        ("a kernel the tuner picked given a second function",
         sub(GEN, "    if self._tuned is not None or (self._small is not None and not slots):\n"
                  "      return 'the tuner picked its kernels'\n", "", 1)),
        ("the tuner's kernel of small batches given a second function",
         sub(GEN, "      small._may_ceiling = False\n", "", 1)),
    ]),
}

#: A merged run's in-place recurrences and its guards (SeisSol's LSW friction
#: kernel): the slot a trip reads through the table it writes through claimed
#: read -- at the head of the run, where the allocator and the flow see it,
#: and on the binding, where the layout check and the allocator do -- and a
#: run with a guarded operation left written out.  Not here: the destinations
#: a body accumulates onto taken for read (`Generator._emit_closed_loop`) --
#: yateto copies an in-place update on, which reads it as well -- and a guard
#: looked for in a run's first trip alone, whose one failing test the run
#: rolled whatever its guards fails too.
GROUPS['mergedruns'] = (
    'tests/generators/test_merged_recurrences.py tests/generators/test_merged_guards.py '
    'tests/multi_element/test_rotation_slots.py -n 4', [
        ('a table read and written claimed written alone at the head of its run',
         sub(PTR, '    shared = ((Effect.WRITE | (Effect.READ if self._read else Effect.NONE))\n'
                  '              if self._writable else Effect.READ)\n',
             '    shared = Effect.WRITE if self._writable else Effect.READ\n', 1)),
        ('a binding read and written claiming its slots written alone',
         sub(PTR, "        if getattr(self._table, 'read', False):\n"
                  "          out.append((Effect.READ, buffer))\n", '', 1)),
        ('the allocator skipping what a binding claims beyond its window',
         sub(ALLOC, '            accesses = s.accesses[1:]\n'
                    '            if not accesses:\n'
                    '                return 0, 0, 0\n',
             '            return 0, 0, 0\n', 1)),
        ('a run with a guarded operation rolled',
         sub(Path('src/tensorforge/generators/rolling.py'),
             "        if any(getattr(d, 'condition', None) for chunk in chunks\n"
             "               for d in chunk):\n",
             '        if False:\n', 1)),
    ])

#: Where a list may be cut into runs of the batch: whatever reads a temporary
#: keeps the cut away from it (`generator.fission_cuts`), not a product's
#: operands alone.
GROUPS['fissioncuts'] = ('tests/generators/test_fission.py -n 4', [
    ('the condition an operation runs under not counted',
     sub(GEN, '                 for view in (*op.reads(), *op.side_reads()))\n',
         '                 for view in op.reads())\n', 1)),
    ("a product's operands alone counted",
     sub(GEN, '                 for view in (*op.reads(), *op.side_reads()))\n',
         "                 for view in (*(getattr(op, 'ops', None) or ()),\n"
         '                              *op.side_reads()))\n', 1)),
])

#: The temporaries a merged run turns through shared buffers: what the
#: rotation lays them out over, which runs are left written out, the check
#: behind the build, and the rules both play a list through by.  The slow test
#: is SeisSol's kernel on the oracle; the lists show every one of these.
GROUPS['rotation'] = (
    'tests/generators/test_merged_rotation.py --deselect=tests/generators/test_merged_rotation.py::'
    'test_the_viscoelastic_derivative_computes_what_numpy_does -n 4', [
    ('a buffer reserved over what its temporaries are stored in',
     sub(GEN, '                  if symbol.data_view is not None), '
              'family[0].get_bbox())\n',
         '                  if False), family[0].get_bbox())\n', 1)),
    ('a buffer reserved as the first one is, laid out or not',
     sub(GEN, '                  if symbol.data_view is not None), '
              'family[0].get_bbox())\n',
         '                  ), None)\n', 1)),
    ('what was built not played through',
     sub(GEN, '    self._check_rotation(descr_list)\n', '', 1)),
    ('a run whose trips need no table, one buffer serving all, not played',
     sub(GEN, '    played = rotation.steps(descr_list)\n',
         '    if not tables:\n      return\n'
         '    played = rotation.steps(descr_list)\n', 1)),
    ('every trip in the buffer of the first',
     sub(GEN, 'table.reachable()[trip]', 'table.reachable()[0]', 1)),
    ('a buffer addressed as it is laid out, whatever the body\'s pointer says',
     sub(GEN, '      view = symbol.data_view\n      return rotation.Place(',
         '      view = buffer.data_view\n      return rotation.Place(', 1)),
    ('a run rolled whatever its buffers hold',
     sub(ROLLING, '    return rotation.first_fault(\n'
                  '        played, lambda use, _: places.get(id(use.tensor))) is None\n',
         '    return True\n', 1)),
    ('a run rolled for one buffer more than it takes',
     sub(ROLLING, 'families, distance + 1)\n', 'families, distance + 2)\n', 1)),
    ('what stands behind a run not looked at',
     sub(ROLLING, '              + rotation.steps(descrs[run.stop:]))\n',
         '              )\n', 1)),
    ('a run rolled over buffers laid out apart',
     sub(ROLLING, '        if any(box != boxes[0] for box in boxes):\n'
                  '            return False\n', '', 1)),
    ('a buffer assembled from parts taken for one laid out by its first store',
     sub(ROLLING, '    if any(plan.written_in_slices(t) for t in tensors):\n',
         '    if False:\n', 1)),
    ('the store of a body laid out for each trip by itself',
     sub(ROLLING, 'for tensors in [*([t] for t in ahead), inside] if tensors]',
         'for tensors in [[t] for t in family]]', 1)),
    ('a temporary that takes no turn let through',
     sub(ROLLING, '    if any(id(tensor) not in places for tensor in '
                  '_temporaries_of(run)):\n', '    if False:\n', 1)),
    ('a temporary with a buffer from ahead of the run taking its turn',
     sub(ROLLING, '            if any(tensor is t for t in ahead):\n'
                  '                owner = tensor\n', '', 1)),
    ('another temporary\'s value taken for the one read',
     sub(ROTATION, '\n                or fault(one, use, found != want, OTHER))\n',
         ')\n', 1)),
    ('a cell nothing wrote read all the same',
     sub(ROTATION, 'fault(one, use, want == 0, UNDEFINED)', 'None', 1)),
    ('a read past the end of the buffer let through',
     sub(ROTATION, '        if wrong is not None:\n'
                   '            return wrong\n'
                   '        numbers = cells[id(use.tensor)]\n',
         '        numbers = cells[id(use.tensor)]\n', 1)),
    ('a write past the end of the buffer let through',
     sub(ROTATION, '                 else outside(one, use, there))\n',
         '                 else None)\n', 1)),
    ('a trip\'s first write taken to clear the buffer',
     sub(ROTATION, 'begins = one.trip is None and key not in holds',
         'begins = key not in holds', 1)),
    ('a first write ahead of a run taken to clear nothing',
     sub(ROTATION, 'begins = one.trip is None and key not in holds',
         'begins = False', 1)),
    ('the zeros an assignment promises left out',
     sub(ROTATION, '        defines = write.box if add else (dest.owed_zeros()\n'
                   '                                         or dest.storage_box())\n',
         '        defines = write.box\n', 1)),
    ('the zeros written past the end of the buffer',
     sub(ROTATION, 'for box in (defines.intersect(there.box), use.box):',
         'for box in (defines, use.box):', 1)),
    ('an accumulation taken to need nothing of before',
     sub(ROTATION, 'if one.keeps and not begins', 'if False', 1)),
    ('a guarded write taken to happen',
     sub(ROTATION, 'write, defines, add or descr.guarded())',
         'write, defines, add)', 1)),
    ('an operand read over what it declares',
     sub(ROTATION, '                 view.storage_box() if effective is None\n',
         '                 view.storage_box() if True\n', 1)),
    ('the body\'s operands named as the trip\'s temporaries',
     sub(ROTATION, '    built = descr if built is None else built\n',
         '    built = descr\n', 1)),
    ('a temporary read twice looked for under one name',
     sub(ROTATION, '    return Step(descr, trip,\n',
         '    reads = list({id(use.tensor): use for use in reads}.values())\n'
         '    return Step(descr, trip,\n', 1)),
])

#: Two products under conditions, taken for one another's, or with a temporary
#: between them that holds less than the rewritten ones run over, or put into
#: the order with more multiplications.
GROUPS['guardedpairs'] = ('tests/generators/test_reassociate.py -n 4', [
    ('a pair taken whatever its conditions',
     sub(REASSOCIATE, '    if not _guard(first) <= _guard(second):\n'
                      '        return None\n', '', 1)),
    ('a pair refused unless both run under the same',
     sub(REASSOCIATE, '    if not _guard(first) <= _guard(second):\n',
         '    if _guard(first) != _guard(second):\n', 1)),
    ('the first product run in every element',
     sub(REASSOCIATE, '    out[i].condition = first.condition\n', '', 1)),
    ('the second product run in every element',
     sub(REASSOCIATE, '    out[j].condition = second.condition\n', '', 1)),
    ('a temporary with some of the rows taken for one with all of them',
     sub(REASSOCIATE, '_holds(_rows(first.dest), _rows(x), _columns(a))',
         'True', 1)),
    ('a temporary with some of the columns taken for one with all of them',
     sub(REASSOCIATE, '_holds(_columns(first.dest), _columns(s),\n'
                      '                       _columns(second.dest))',
         'True', 1)),
    ('a temporary stored by its cells taken for one with all of them',
     sub(REASSOCIATE, 'not t.is_dense() or ', '', 1)),
    ('a pair refused though its sum takes the rows there are',
     sub(REASSOCIATE, '_rows(x), _columns(a))', '_rows(x), _rows(x))', 1)),
    ('a pair refused though its result takes the columns there are',
     sub(REASSOCIATE, '_columns(s),\n                       '
                      '_columns(second.dest))',
         '_columns(s),\n                       _columns(s))', 1)),
    ('a pair rewritten into more multiplications',
     sub(REASSOCIATE, ' or _needs_more(first, second)', '', 1)),
    ('a pair with as many multiplications either way left alone',
     sub(REASSOCIATE, '    return rewritten > given\n',
         '    return rewritten >= given\n', 1)),
    ('the zeros an operand is known to have counted',
     sub(REASSOCIATE, '    if mask is not None:\n',
         '    if False:\n', 1)),
    ('the small product left out of the count',
     sub(REASSOCIATE, '                 + _work(full(out, inner),\n'
                      '                         _numbers(s, inner,\n'
                      '                                  _common(_columns(s), '
                      '_columns(d)))))\n', '                 )\n', 1)),
    ('the rows of the element counted that the operator has no columns for',
     sub(REASSOCIATE, '    steps = _common(_columns(a), _rows(x))\n',
         '    steps = _rows(x)\n', 1)),
])

#: What generating a kernel computes, counted (`test_generation_work`), and
#: the arithmetic its decisions are weighed by (`test_cost_model`).
GROUPS['generationwork'] = (
    'tests/generators/test_generation_work.py tests/plan/test_cost_model.py -n 4', [
    ('the collector of cycles left as it is while a kernel is built',
     sub(GEN, '  @_collecting_rarely()\n  def generate(self):\n',
         '  def generate(self):\n', 1)),
    ('the collector left rare behind a build',
     sub(GEN, '  finally:\n    gc.set_threshold(after, *older)\n',
         '  finally:\n    pass\n', 1)),
    ('the collector left rare where a build fails',
     sub(GEN, '  try:\n    yield\n  finally:\n'
              '    gc.set_threshold(after, *older)\n',
         '  yield\n  gc.set_threshold(after, *older)\n', 1)),
    ('a collector the caller turned off turned on',
     sub(GEN, '  if not 0 < after < COLLECT_AFTER:\n',
         '  if after >= COLLECT_AFTER:\n', 1)),
    ('a collector the caller made rarer made more frequent',
     sub(GEN, '  if not 0 < after < COLLECT_AFTER:\n',
         '  if not after:\n', 1)),
    ('the arithmetic asked for alone read off the whole cost',
     sub(COST, '    total = 0\n    for descr in _one_trip(descr_list):\n'
               '        counts = _arithmetic(',
         '    return list_cost(descr_list).flops\n'
         '    total = 0\n    for descr in _one_trip(descr_list):\n'
         '        counts = _arithmetic(', 1)),
    ('the runs to merge weighed by the whole cost',
     sub(GEN, '      return size * list_flops(list(descrs)) / whole\n',
         '      from tensorforge.analysis.cost import list_cost\n'
         '      return size * list_cost(list(descrs)).flops / whole\n', 2)),
    ("the bytes of an element read off the whole cost",
     sub(Path('src/tensorforge/analysis/pipeline.py'),
         '    return list_element_bytes(descr_list, datatype)\n',
         '    from tensorforge.analysis.cost import list_cost\n'
         '    return (list_cost(descr_list, 2, datatype).bytes\n'
         '            - list_cost(descr_list, 1, datatype).bytes)\n', 1)),
    ("the bytes the batch shares counted for an element",
     sub(COST, '    return sum(t.read + t.write for t in moved if t.per_batch)\n',
         '    return sum(t.read + t.write for t in moved)\n', 1)),
    ("what an element writes forgotten",
     sub(COST, '    return sum(t.read + t.write for t in moved if t.per_batch)\n',
         '    return sum(t.read for t in moved if t.per_batch)\n', 1)),
    ('the arithmetic asked for alone without its additions',
     sub(COST, "        total += counts.get('mults', 0)"
               " + counts.get('adds', 0)\n",
         "        total += counts.get('mults', 0)\n", 1)),
    ('a scalar multiplied at every contraction point',
     sub(COST, '    return max(0, tensors - 1) * points'
               ' + scalars * out_points\n',
         '    return max(0, tensors - 1) * points + scalars * points\n', 1)),
    ('an assignment charged the addition of its first term',
     sub(COST, "            'adds': points if descr.add"
               " else max(0, points - out_points),\n",
         "            'adds': points,\n", 1)),
])

#: That the build `fission='auto'` reads the code of is the kernel where it is
#: not cut, and only there, and says what the kernel would.
GROUPS['probekept'] = (
    'tests/generators/test_fission_probe_storage.py tests/generators/test_generation_work.py -n 4', [
    ('a kernel left whole built again behind its probe',
     sub(GEN, '    if self._fission_pieces <= 1:\n'
              '      return self._take_over_whole(probe)\n', '', 1)),
    ('a kernel that is cut taken as its probe built it',
     sub(GEN, '    if self._fission_pieces <= 1:\n'
              '      return self._take_over_whole(probe)\n',
         '    return self._take_over_whole(probe)\n', 1)),
    ('a probe that leaves out what the row of the PVC table says',
     sub(GEN, '    other._pvc_note = self._pvc_note\n', '', 1)),
])

#: That a section is placed again for the shards of its operands only where
#: it may hold one, and is otherwise what it would have been.
GROUPS['shardsasked'] = (
    'tests/generators/test_generation_work.py tests/pir/test_shard_loads.py -n 4', [
    ('a section that holds no shard built for one all the same',
     sub(GEN, '    if budget and not self._holds_no_shard(budget):\n',
         '    if budget:\n', 1)),
    ('a section that would hold a shard left without',
     sub(GEN, '      if pir.holds_shards(body, **spec):\n'
              '        return False\n', '', 1)),
    ('the first body a build optimized asked alone',
     sub(GEN, '    for body in built.bodies:\n',
         '    for body in built.bodies[:1]:\n', 1)),
    ('a build that kept no body taken for one that holds nothing',
     sub(GEN, '    if (built is None or not built.bodies\n',
         '    if (built is None\n', 1)),
    ('a window the build decided not asked for',
     sub(GEN, '    if (built is None or not built.bodies\n'
              '        or built.decided != '
              'self._context.swizzle_decisions):\n',
         '    if built is None or not built.bodies:\n', 1)),
    ('another block than the one built for taken for it',
     sub(GEN, '    if (built.mults != mults\n        and output_price(',
         '    if (False\n        and output_price(', 1)),
    ('a build for another block thrown away where nothing is weighed by it',
     sub(GEN, '    if (built.mults != mults\n        and output_price(',
         '    if (built.mults != mults\n        or output_price(', 1)),
    ('a placement left out that takes no numbers',
     sub(GEN, '    self._names.skip(built.since, built.until)\n', '', 1)),
    ('what is said of the operands not held lost',
     sub(GEN, '      said += section.shard_report\n', '', 1)),
])

#: That a pass hands back what it did not change, and that the registers of a
#: body are counted once.
GROUPS['handedback'] = ('tests/generators/test_generation_work.py -n 4', [
    ('a body without a repeated number built anew',
     sub(PASSES, '    return tuple(out) if changed else body, mapping\n',
         '    return tuple(out), mapping\n', 1, within='_cse_body')),
    ('a body without a repeated load built anew',
     sub(PASSES, '    return tuple(out) if changed else body, mapping\n',
         '    return tuple(out), mapping\n', 1, within='_load_cse_body')),
    ('a body without a constant to fold built anew',
     sub(PASSES, '    return tuple(out) if changed else body, mapping\n',
         '    return tuple(out), mapping\n', 1, within='_fold_body')),
    ('a body without anything to hoist built anew',
     sub(PASSES, '    return tuple(out) if changed else body\n',
         '    return tuple(out)\n', 1, within='licm')),
    ('a number that was folded forgotten',
     sub(PASSES, "                               attrs=(('value', value),)))\n"
                 '            changed = True\n',
         "                               attrs=(('value', value),)))\n", 1)),
    ('a field a statement does not have let through',
     sub(CORE, "    if changes:\n        raise TypeError(f'{kind.__name__} has "
               "no {\", \".join(changes)}')\n", '', 1)),
    ('the predicate of a statement lost with another field',
     sub(CORE, "                   take('predicate', x.predicate), "
               "take('pure', x.pure),\n",
         "                   take('predicate', None), "
         "take('pure', x.pure),\n", 1)),
    ('the registers of a body counted whenever they are asked for',
     sub(ABSTR, '    if known is body and how == (simd, threads):\n',
         '    if False:\n', 1)),
    ('the registers of a body told whatever the lanes',
     sub(ABSTR, '    if known is body and how == (simd, threads):\n',
         '    if known is body:\n', 1)),
    ("the registers of the last body told of the next one",
     sub(ABSTR, '    if known is body and how == (simd, threads):\n',
         '    if how == (simd, threads):\n', 1)),
    ('what was counted handed out to be written over',
     subs(ABSTR, ('      return peak, list(files)\n',
                  '      return peak, files\n'),
          ('    measured.append((body, (simd, threads), total, tuple(split)))\n',
           '    measured.append((body, (simd, threads), total, split))\n'))),
])

#: That a flow runs only for a pass that has a statement to ask it about.
GROUPS['flowsasked'] = (
    'tests/generators/test_generation_work.py tests/pir/test_accumulate_atomically.py '
    'tests/pir/test_sink.py -n 4', [
    ('the flow run where the target adds none of the types atomically',
     sub(ATOMICS, '    if len(reasons) == len(stores):\n',
         '    if False:\n', 1)),
    ('a type the target cannot add taken for the type of every store',
     sub(ATOMICS, '    if len(reasons) == len(stores):\n',
         '    if reasons:\n', 1)),
    ('why a store stays not said where the flow is not run',
     sub(ATOMICS, '        _say_stays(report, stores, reasons)\n'
                  '        return body\n', '        return body\n', 1)),
    ('the flow run for a body that stores no number',
     sub(SINK, '    if not any(x.op == Op.STORE and sink.number_store(x)\n'
               '               for x in walk_stmts(body)):\n',
         '    if False:\n', 1)),
    ('a body with a number to sink left for the values it stores as well',
     sub(SINK, '    if not any(x.op == Op.STORE and sink.number_store(x)\n'
               '               for x in walk_stmts(body)):\n',
         '    if not all(sink.number_store(x) for x in walk_stmts(body)\n'
         '               if x.op == Op.STORE):\n', 1)),
])

#: Zeros behind the last number of an output, in a kernel per element.
GROUPS['closedtails'] = ('tests/generators/test_tails.py -n 4', [
    ('zeros behind what the kernel has read, which it may be all there is',
     sub(TAILS, "            if id(tensor) not in seen and not getattr(descr, 'add', False):\n",
         "            if not getattr(descr, 'add', False):\n", 1)),
    ('zeros behind what is added to alone',
     sub(TAILS, "            if id(tensor) not in seen and not getattr(descr, 'add', False):\n",
         "            if id(tensor) not in seen:\n", 1)),
    ('zeros behind the last operation that writes, whoever takes part in it',
     sub(TAILS, "            if (begun.get(id(tensor)) == says\n",
         "            if (id(tensor) in begun\n", 1)),
    ('zeros behind an operation of a loop',
     sub(TAILS, "                    and not isinstance(outer, ForDescr)):\n",
         "                    ):\n", 1)),
    ('zeros for the elements that have no such output',
     sub(TAILS, "            zeros.condition = descr.condition\n", "", 1)),
    ('the room of a tensor whose columns do not lie one behind the other',
     sub(TAILS, "        if tensor.is_tmp or not _plain(tensor):\n",
         "        if tensor.is_tmp:\n", 1)),
    ('a row past the room',
     sub(TAILS, "        rows = min(height, count - column * height)\n",
         "        rows = height\n", 1)),
    ('the first column of the room alone',
     sub(TAILS, "    for column in range(-(-count // height)):\n",
         "    for column in range(min(1, count)):\n", 1)),
    ('the axes between the first and the last left where they are',
     sub(TAILS, "            at.append(low + left % (high - low))\n",
         "            at.append(low)\n", 1)),
    ('the kernel without them',
     sub(GEN, "          for zeros in zeros_behind.get(id(one), ()):\n",
         "          for zeros in ():\n", 1)),
    ('the room behind an output is one behind its copy as well',
     sub(OPB, "              and not _within(dest.storage_box(), tensor.bbox)):\n",
         "              and False):\n", 1)),
])

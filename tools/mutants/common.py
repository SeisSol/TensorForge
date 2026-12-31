# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Options, targets, what is spelled in each language, how a tensor is stored
(`tests/common`)."""

from pathlib import Path

from .edits import sub
from .files import (ACPP_H, BOX, GEN, HW_DESCR, INTEROP, OPTIONS, SPP,
                    SYCL_LEXIC, TARGET, TENSOR)

GROUPS = {
    'packing': ('tests/common/test_packing.py', [
        ('waste counted from the wrong end',
         sub(Path('src/tensorforge/backend/instructions/compute/packing.py'),
             '    return (-max(demand, 0)) % capacity',
             '    return max(demand, 0) % capacity')),
        ('packing restarts per product like the unpacked layout',
         sub(Path('src/tensorforge/backend/instructions/compute/packing.py'),
             '    pairs = [(product, step) for product in products '
             'for step in range(steps)]',
             '    pairs = [(product, 0) for product in products '
             'for step in range(steps)]')),
    ]),

    # What a target is, can and prefers.
    'target': ('tests/common/test_target.py tests/lowering/test_nontemporal.py '
               'tests/pir/test_prefetch.py tests/lowering/test_packed_fma.py '
               'tests/lowering/test_atomics.py tests/intel/test_sycl_sub_group.py '
               'tests/lowering/test_placement.py', [
        ('a hint on a wide CUDA access',
         sub(TARGET, 'return length == 1 and datatype in CUDA_CACHE_HINT_TYPES',
             'return datatype in CUDA_CACHE_HINT_TYPES', 1)),
        ('a HIP rendezvous across waves',
         sub(TARGET, '                return wave % num_threads == 0\n'
                     '            return bool(self.hw.named_barriers) and num_threads % wave == 0\n',
             '                return wave % num_threads == 0\n'
                     '            return True\n', 1)),
        ('the sub-group stated where the device picks it',
         sub(TARGET, "if (self.hw.vendor == 'intel' and self.backend == 'oneapi'):",
             "if self.hw.vendor == 'intel':", 1)),
        ('a prefetch below gfx12',
         sub(TARGET, 'level >= 0x1200', 'level >= 0x1000', 1)),
        ('the paired FFMA on sm_120',
         sub(TARGET, 'and 100 <= level < 120) else 1',
             'and 100 <= level) else 1', 1)),
        ('an atomic under the explicit vector',
         sub(TARGET, '        if self.explicit_simd:\n            return False\n'
                     '        from tensorforge.backend import atomics\n',
             '        from tensorforge.backend import atomics\n', 1)),
        ('an async copy where the device has no path',
         sub(TARGET, '        if not self.async_copy_path():\n            return ()\n',
             '', 1)),
        ('the broadcast in place kept under the explicit vector',
         sub(TARGET, 'broadcast_without_staging=False),',
             'broadcast_without_staging=True),', 1)),
        ('a grid barrier under SYCL',
         sub(TARGET, "SYCL, whose lexic has no `sync_grid`.\"\"\"\n"
                     "        return not self.sycl",
             "SYCL, whose lexic has no `sync_grid`.\"\"\"\n"
                     "        return True", 1)),
    ]),
}

#: What a caller is told this TensorForge does, by name and backend
#: (`interop.supports`): SeisSol generates its face traces and its plasticity
#: by the answer, so a yes where the kernels are not checked, or a no where
#: they are, changes what it generates.
GROUPS['features'] = ('tests/common/test_features.py', [
    ('row_blocks answered no under every backend',
     sub(INTEROP, "'row_blocks': frozenset({'cuda'}),",
         "'row_blocks': frozenset(),", 1)),
    ('row_blocks answered yes under ESIMD, which refuses it',
     sub(INTEROP, "'row_blocks': frozenset({'cuda'}),",
         "'row_blocks': frozenset({'cuda', 'esimd'}),", 1)),
    ('condition_bits answered no under every backend',
     sub(INTEROP, "'condition_bits': frozenset({'cuda', 'hip', 'oneapi'})",
         "'condition_bits': frozenset()", 1)),
    ('padded answered no under every backend',
     sub(INTEROP, "'padded': frozenset({'cuda', 'hip', 'oneapi'})",
         "'padded': frozenset()", 1)),
    ('padded answered yes where the kernel leaves the room as it was',
     sub(GEN, "          for zeros in zeros_behind.get(id(one), ()):\n",
         "          for zeros in ():\n", 1)),
    ('staged_writes answered no under every backend',
     sub(INTEROP, "'staged_writes': frozenset({'cuda', 'hip', 'oneapi'})",
         "'staged_writes': frozenset()", 1)),
    ('staged_writes answered no under oneAPI, where it was checked',
     sub(INTEROP, "'staged_writes': frozenset({'cuda', 'hip', 'oneapi'})",
         "'staged_writes': frozenset({'cuda', 'hip'})", 1)),
    ('staged_writes answered no under HIP, where it was checked',
     sub(INTEROP, "'staged_writes': frozenset({'cuda', 'hip', 'oneapi'})",
         "'staged_writes': frozenset({'cuda', 'oneapi'})", 1)),
    ('staged_writes answered yes under ESIMD, where nobody compared its numbers',
     sub(INTEROP, "'staged_writes': frozenset({'cuda', 'hip', 'oneapi'})",
         "'staged_writes': frozenset({'cuda', 'hip', 'oneapi', 'esimd'})", 1)),
    ('optional_outputs answered no under every backend',
     sub(INTEROP, "'optional_outputs': frozenset({'cuda', 'hip', 'oneapi'})",
         "'optional_outputs': frozenset()", 1)),
    ('optional_outputs answered yes under AdaptiveCpp, where it was not checked',
     sub(INTEROP, "'optional_outputs': frozenset({'cuda', 'hip', 'oneapi'})",
         "'optional_outputs': frozenset({'cuda', 'hip', 'oneapi', 'acpp'})", 1)),
    ('row_lanes answered no under every backend',
     sub(INTEROP, "'row_lanes': frozenset({'cuda'})", "'row_lanes': frozenset()", 1)),
    ('row_lanes answered yes under HIP, where no lane takes rows',
     sub(INTEROP, "'row_lanes': frozenset({'cuda'})", "'row_lanes': frozenset({'cuda', 'hip'})", 1)),
    ('chosen_operands answered no under every backend',
     sub(INTEROP, "'chosen_operands': frozenset({'cuda', 'hip', 'oneapi'})",
         "'chosen_operands': frozenset()", 1)),
    ('chosen_operands answered yes under AdaptiveCpp, where it was not checked',
     sub(INTEROP, "'chosen_operands': frozenset({'cuda', 'hip', 'oneapi'})",
         "'chosen_operands': frozenset({'cuda', 'hip', 'oneapi', 'acpp'})", 1)),
    ('repeat answered no under AdaptiveCpp',
     sub(INTEROP, "'repeat': frozenset({'cuda', 'hip', 'oneapi', 'acpp'})",
         "'repeat': frozenset({'cuda', 'hip', 'oneapi'})", 1)),
    ('repeat answered yes under ESIMD, which refuses it',
     sub(INTEROP, "'repeat': frozenset({'cuda', 'hip', 'oneapi', 'acpp'})",
         "'repeat': frozenset({'cuda', 'hip', 'oneapi', 'acpp', 'esimd'})", 1)),
    ('any name answered yes under CUDA',
     sub(INTEROP, '    return backend in FEATURES.get(feature, ())\n',
         "    return backend == 'cuda'\n", 1)),
    ('the backend not asked',
     sub(INTEROP, '    return backend in FEATURES.get(feature, ())\n',
         '    return feature in FEATURES\n', 1)),
])

#: What an option holds of a value the caller passed: a text, a switch passed
#: as a number, and a number where the option counts.
GROUPS['optionvalues'] = ('tests/common/test_options.py', [
    ('a text left as it came',
     sub(OPTIONS, '    if isinstance(value, str) and self.parse is not None:\n',
         '    if False:\n', 1)),
    ('a text read where the option is a switch alone',
     sub(OPTIONS, '    if isinstance(value, str) and self.parse is not None:\n',
         '    if isinstance(value, str) and self.is_switch():\n', 1)),
    ('a switch passed as a number left one',
     sub(OPTIONS, '    if type(value) is int and self.is_switch():\n',
         '    if False:\n', 1)),
    ('every number taken for a switch',
     sub(OPTIONS, '    if type(value) is int and self.is_switch():\n'
                  '      return self.read(str(value), self.name)\n',
         '    if type(value) is int:\n      return bool(value)\n', 1)),
    ('a number that is neither on nor off taken for on',
     sub(OPTIONS, '      return self.read(str(value), self.name)\n',
         '      return bool(value)\n', 1)),
])

#: A kernel AdaptiveCpp compiles for a device by name: its two passes, what
#: it includes, and how the device is told.
GROUPS['adaptivecpp'] = (
    'tests/common/test_adaptivecpp.py tests/common/test_hw_descr.py '
    'tests/tooling/test_target_handover.py '
    'tests/tooling/test_toolchain.py::test_each_compiler_names_the_target_its_own_way '
    '-n 4', [
    ('the closure left to what each pass sees',
     sub(SYCL_LEXIC, "      closure = ', '.join(held)\n", '', 1)),
    ('the shared memory not held by name',
     sub(SYCL_LEXIC, "      held = [*captures, *([] if localmem is None\n"
                     "                           else [GeneralLexicon.TOTAL_SHR_MEM])]\n",
         "      held = [*captures]\n", 1)),
    ("a parameter the host's pass does not name",
     sub(SYCL_LEXIC, "for name in ('item', *held)),\n",
         "for name in ('item', *held[1:])),\n", 1)),
    ("the body code of the host's pass as well",
     sub(SYCL_LEXIC, "      inside = (('#ifndef TENSORFORGE_HOST_PASS',),\n",
         "      inside = (('#if 1',),\n", 1)),
    ('the header with the passes left out',
     sub(SYCL_LEXIC, "      headers.append('tensorforge_device/acpp.h')\n",
         '', 1)),
    ('the tables in constant memory',
     sub(SYCL_LEXIC, 'out = f"static __device__ {out',
         'out = f"static __device__ const {out', 1)),
    ("any device's tables as an NVIDIA device's",
     sub(SYCL_LEXIC, '    if self._compiled_twice:\n      out = f"static',
         '    if True:\n      out = f"static', 1)),
    ('an AMD device taken by AdaptiveCpp',
     sub(HW_DESCR, '    if arch in amd_map:\n',
         "    if backend == 'oneapi' and arch in amd_map:\n", 1)),
    ('an NVIDIA device taken by DPC++',
     sub(HW_DESCR, "    if backend == 'oneapi' and arch in nvidia_map:\n",
         '    if False:\n', 1)),
    ('an NVIDIA device refused to AdaptiveCpp',
     sub(HW_DESCR, "    if backend == 'oneapi' and arch in nvidia_map:\n",
         '    if arch in nvidia_map:\n', 1)),
    ('an AMD device taken by DPC++',
     sub(HW_DESCR, '    if arch in amd_map:\n',
         "    if backend == 'acpp' and arch in amd_map:\n", 1)),
    ("the tests' kernels asked for where none is generated",
     sub(Path('tests/harness/toolchain.py'),
         '            if backend == "acpp" and gpu.vendor == "amd":\n',
         '            if False:\n', 1)),
    ('a block that asks for all a core has',
     sub(HW_DESCR, "    if param_table['name'] == 'nvidia' and backend != 'cuda':\n",
         '    if False:\n', 1)),
    ("a block held to CUDA's default where its launcher raises it",
     sub(HW_DESCR, "    if param_table['name'] == 'nvidia' and backend != 'cuda':\n",
         "    if param_table['name'] == 'nvidia':\n", 1)),
    ('a block of any vendor held to it',
     sub(HW_DESCR, "    if param_table['name'] == 'nvidia' and backend != 'cuda':\n",
         "    if backend != 'cuda':\n", 1)),
    ('as many blocks in a core as one may ask for memory',
     sub(GEN, '      limits.append(hw.local_mem_size_per_sm // per_block)\n',
         '      limits.append(hw.max_local_mem_size_per_block // per_block)\n', 1)),
    ('shards from as few blocks as one may ask for memory',
     sub(GEN, '        limits.append(hw.local_mem_size_per_sm // taken)\n',
         '        limits.append(cap // taken)\n', 1)),
    ('shards past what a block may ask for',
     sub(GEN, '      allowed = (min(cap, hw.local_mem_size_per_sm // max(1, min(limits)))\n',
         '      allowed = (hw.local_mem_size_per_sm // max(1, min(limits))\n', 1)),
    ('a kernel of one pass without a body for the host',
     sub(SYCL_LEXIC, "            and self._underlying_hardware == 'nvidia')\n",
         '            )\n', 1)),
    ('nothing in place of the body, in silence',
     sub(SYCL_LEXIC, """                 f'tensorforge::noHostKernel("kernel_{base_name}");',\n""",
         '', 1)),
    ("the body kept for the host's pass alone",
     sub(ACPP_H, '#if !ACPP_LIBKERNEL_IS_DEVICE_PASS\n',
         '#if ACPP_LIBKERNEL_IS_DEVICE_PASS\n', 1)),
    ('the terms of the tensor cores for a kernel without any',
     sub(SYCL_LEXIC, '      if self.tensor_cores:\n',
         '      if True:\n', 1)),
    ('the terms of the tensor cores nowhere',
     sub(Path('src/tensorforge/common/context.py'),
         '      self.target.lexic.tensor_cores = nvidia.enabled(self)\n',
         '      self.target.lexic.tensor_cores = False\n', 1)),
    ('a term under a name no kernel calls',
     sub(Path('src/tensorforge/include/tensorforge_device/cuda_mma.h'),
         '__device__ __forceinline__ void splitFloatTF32(',
         '__device__ __forceinline__ void splitTF32(', 1)),
    ('a device without the way to it',
     sub(Path('src/tensorforge/toolchain.py'),
         "(f'{way}:{arch}' if way else 'generic')]",
         "(arch if way else 'generic')]", 1)),
    ('a device of another vendor by its own name',
     sub(Path('src/tensorforge/toolchain.py'),
         "(f'{way}:{arch}' if way else 'generic')]",
         "(f'{way}:{arch}' if way else arch)]", 1)),
    ("the installation's own target built for",
     sub(Path('tests/harness/toolchain.py'),
         '        return ["-O3", *toolchain.COMPILERS[backend].target_flags(arch)]\n',
         '        return ["-O3"]\n', 1)),
])

# A kernel does not depend on whose integers describe it.
GROUPS['plainints'] = ('tests/common/test_plain_integers.py -n 4', [
    ("the entries of a mask counted in numpy's integers",
     sub(SPP, 'int(np.count_nonzero(self.mask))',
         'np.count_nonzero(self.mask)', 1, 'MaskSPP')),
    ("the entries of a list counted in numpy's integers",
     sub(SPP, 'int(np.count_nonzero(self.indexmask))',
         'np.count_nonzero(self.indexmask)', 1)),
    ("the entries of a mask numbered in numpy's integers",
     sub(SPP, 'preindex = int(self.indexmask[tupleindex])',
         'preindex = self.indexmask[tupleindex]', 1, 'MaskSPP')),
    ("the entries of a list numbered in numpy's integers",
     sub(SPP, 'preindex = int(self.indexmask[tupleindex])',
         'preindex = self.indexmask[tupleindex]', 1, 'ListSPP')),
    ("a mask that answers with numpy's truth",
     sub(SPP, 'return bool(all(', 'return (all(', 1, 'MaskSPP')),
    ("a list that answers with numpy's truth",
     sub(SPP, 'return bool(all(', 'return (all(', 1, 'ListSPP')),
    ("a box that begins at the caller's integers",
     sub(BOX, 'tuple(map(index, lower))', 'tuple(lower)', 1)),
    ("a box that ends at the caller's integers",
     sub(BOX, 'tuple(map(index, upper))', 'tuple(upper)', 1)),
    ('a box rounded to whole numbers',
     sub(BOX, 'tuple(map(index, upper))', 'tuple(map(int, upper))', 1)),
    ("a shape in the caller's integers",
     sub(TENSOR, 'tuple(map(index, shape))', 'tuple(shape)', 1)),
    ("the offset of a part in the caller's integers",
     sub(TENSOR, 'list(map(index, offset))', 'list(offset)', 1)),
])

#: The rows of a sparse pattern that one address reads.
GROUPS['spruns'] = ('tests/common/test_sparsity_runs.py', [
    ('a row with entries at some of the places alone taken for one of none',
     sub(SPP, '        if ((flat >= 0).any(1) != full).any():\n'
              '            return None\n', '', 1)),
    ('places that are no sum of steps taken for one',
     sub(SPP, '            if (flat[row] != place + np.array(steps, '
              'dtype=np.int64) @ ways\n'
              '                    ).any():\n'
              '                return None\n', '', 1)),
    ('the step along the rows put behind the others',
     sub(SPP, '            steps.insert(axis, 1)\n',
         '            steps.append(1)\n', 1)),
    ('the rows counted from the box',
     sub(SPP, '            row += lower[axis]\n', '', 1)),
    ('a run of its own for every row',
     sub(SPP, '            if (last is not None and last.end == row\n',
         '            if (False and last.end == row\n', 1)),
    ('rows with other steps in one run',
     sub(SPP, '                    and last.steps == tuple(steps)\n', '', 1)),
    ('rows at any distance in one run',
     sub(SPP, '                    and place == last.place + row - last.first'
              '):\n', '                    ):\n', 1)),
    ('rows apart in one run that have to lie side by side',
     sub(SPP, '        return _joined(runs, axis) if apart else runs\n',
         '        return _joined(runs, axis)\n', 1)),
    ('rows apart never in one run',
     sub(SPP, '        return _joined(runs, axis) if apart else runs\n',
         '        return runs\n', 1)),
    ('a third row at another distance taken along',
     sub(SPP, '            step = run.place - last.place if single else '
              'last.steps[axis]\n',
         '            step = run.place - last.place\n', 1)),
    ('rows side by side taken for rows apart',
     sub(SPP, '            if ((single and last.steps == run.steps\n'
              '                 or not single and step != 1 and last.steps == '
              'steps)\n',
         '            if ((single or step != 1)\n', 1)),
    ('the entries of an array counted from one',
     sub(SPP, '    places[tuple(map(slice, part.shape))] = part - 1\n',
         '    places[tuple(map(slice, part.shape))] = part\n', 1)),
])

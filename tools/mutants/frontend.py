# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What yateto hands over, and what it is told (`tests/frontend`)."""

from pathlib import Path

from .edits import sub
from .files import (BASIC_TYPES, BENCH_BUILD, DESCRIPTIONS, EVALUATE, GEN, KEYS, KPARAMS, LEGALIZE, LOAD, MLB,
                    OPTIONS, PTR, REPEATED, ROLLING, SEISSOL_FUSED, SUBJECT, TARGET, TENSOR, YATETO)

GROUPS = {}

#: A kernel handed over as terms: whoever wrote the call never learns how the
#: kernel wants its operands stored, so none may be given an order of its own
#: or a packing, whatever the environment asks for.
GROUPS['termstorage'] = ('tests/frontend/test_term_interface.py', [
    ('a kernel of terms built as if its caller collected the storage',
     sub(YATETO, 'tensors, Options(**AS_DESCRIBED))', 'tensors)', 1)),
    ('an operand of such a kernel given the order its reader wants',
     sub(YATETO, "{'prepare_operands': False, 'pack_operands': 'off'}",
         "{'pack_operands': 'off'}", 1)),
    ('an operand of such a kernel packed',
     sub(YATETO, "{'prepare_operands': False, 'pack_operands': 'off'}",
         "{'prepare_operands': False}", 1)),
    ("the caller's options dropped on the way to the build",
     sub(YATETO, '                      options=self._options)\n',
         '                      options=None)\n', 1)),
])

#: A loop that each cell leaves for itself, from interface version 12 on.
GROUPS['repeatstated'] = ('tests/frontend/test_repeat.py -n 4', [
    ('a loop read whatever version states it',
     sub(YATETO, '    if self._version < 12:\n', '    if False:\n', 1)),
    ('a loop whose guard never holds run by every element',
     sub(YATETO, "    condition = self.convert_condition(d['condition'])\n"
                 '    if condition is None:\n      return\n    around',
         "    condition = self.convert_condition(d['condition']) or []\n"
         '    around', 1)),
    ('the guard of a loop dropped',
     sub(YATETO, '    loop.condition = condition\n', '', 1)),
    ('the operations of a loop not told its condition',
     sub(DESCRIPTIONS,
         '    out.body = [op.under(condition) for op in self.body]\n',
         '', 1)),
    ('the operations of a trip left among the kernel\'s',
     sub(YATETO, 'self._descr_list = self._descr_list, []\n',
         'self._descr_list = self._descr_list, self._descr_list\n', 1)),
    ('the cells that run no trip not told',
     sub(YATETO, '      None if unless is None else self.tensor_ref(unless))\n',
         '      None)\n', 1)),
    ('how often it runs taken from a number of any type',
     sub(REPEATED, 'most.is_tmp or most.datatype not in NUMBERS\n',
         'most.is_tmp\n', 1)),
    ('how often it runs taken from a number a point',
     sub(REPEATED, '\n                             or one.limit.bbox.rank()):\n',
         '):\n', 1)),
    ('how often it runs computed by the kernel itself',
     sub(REPEATED, '(most.is_tmp or most.datatype', '(most.datatype', 1)),
    ('a loop that the kernel says nothing of',
     sub(GEN, '      if isinstance(descr, (ForDescr, RepeatDescr)):\n',
         '      if isinstance(descr, ForDescr):\n', 1)),
])

#: One result for all the elements of a launch, as a description states it.
GROUPS['launchresultstated'] = (
    'tests/frontend/test_result_of_all.py -n 4', [
        ('one read whatever version states it',
         sub(YATETO, '    if self._version < 13:\n', '    if False:\n', 1)),
        ('its factor dropped',
         sub(YATETO, "    if (d.get('linear') or {}).get('alpha') is not "
                     "None:\n", '    if False:\n', 1)),
        ('the zeros of the operand not among its numbers',
         sub(YATETO,
             "      zeros=self._leaves_out(args[0], dims, "
             "d.get('extents')))\n", '      zeros=False)\n', 1)),
        ('the reference without what memory held',
         sub(EVALUATE, '        so_far[...] = fold(so_far, np.reshape(value, '
                       'so_far.shape))\n',
             '        so_far[...] = np.reshape(value, so_far.shape)\n', 1)),
    ])

#: What a kernel asks for in its build and no other one does: read off its
#: description, below what is set for the run, and never dropped unsaid.
GROUPS['kerneloptions'] = (
    'tests/frontend/test_kernel_options.py tests/bench/test_bench_build.py '
    'tests/kernels/test_fused_local.py::test_kernels_that_ask_for_different_builds_are_not_made_one', [
    ('the options a kernel states dropped on the way to its build',
     sub(YATETO, 'reader.options)', 'None)', 1)),
    ("a kernel's own option before what is set for the run",
     sub(OPTIONS, "for name, value in values.items()\n                    if name not in run})",
         "for name, value in values.items()})", 1)),
    ("all of a kernel's own options dropped where one is set for the run",
     sub(OPTIONS, "for name, value in values.items()\n                    if name not in run})",
         "for name, value in values.items()\n                    if not run})", 1)),
    ('a value taken as it is stated, whatever the option reads',
     sub(OPTIONS, "_REGISTRY[name].read(_spell(value), f'a kernel\\'s own {name}')", 'value', 1)),
    ('an older description that states options read without them',
     sub(YATETO, "    if ('options' in description if self._version < 10 else\n",
         "    if (False if self._version < 10 else\n", 1)),
    ('a description that forgot them read as one that asks for nothing',
     sub(YATETO, "        self._version == 10 and 'options' not in description):\n",
         "        False):\n", 1)),
    ("a test's build of a kernel without the options it states",
     sub(SUBJECT, 'Options(**{**self.options(), **options})', 'Options(**options)', 1)),
    ('the options a kernel states before those of the test',
     sub(SUBJECT, 'Options(**{**self.options(), **options})', 'Options(**{**options, **self.options()})', 1)),
    ('kernels that ask for different builds made one',
     sub(SEISSOL_FUSED, "        if n and d.get('options') != options:\n", '        if False:\n', 1)),
    ("the bench's build of a kernel without the options it states",
     sub(BENCH_BUILD, "(workload.description or {}).get('options', {})", '{}', 1)),
])

#: A function of C++ that somebody writes, as a description states its call.
GROUPS['callstated'] = ('tests/frontend/test_call.py -n 4', [
    ('one in a description of before',
     sub(YATETO, '    if self._version < 14:\n', '    if False:\n', 1)),
    ('one under a condition that never holds',
     sub(YATETO, "    condition = self.convert_condition(d['condition'])\n"
                 '    if condition is None:\n      return\n'
                 "    cells = list(d['cells'])\n",
         "    condition = self.convert_condition(d['condition']) or []\n"
         "    cells = list(d['cells'])\n", 1)),
    ('the condition of one left out',
     sub(YATETO, '    call.condition = condition\n    self._descr_list.append(call)\n',
         '    self._descr_list.append(call)\n', 1)),
    ('how far the axes of an argument go left out',
     sub(YATETO, "      extents=d.get('extents'))\n", '      )\n', 1)),
    ('the rows that memory leaves out nobody\'s',
     sub(DESCRIPTIONS, '    if far is None:\n', '    if True:\n', 1)),
    ('a function without a name',
     sub(DESCRIPTIONS, '    if not (self._NAME.fullmatch(function) and header):\n',
         '    if not header:\n', 1)),
    ('a function that no header declares',
     sub(DESCRIPTIONS, '    if not (self._NAME.fullmatch(function) and header):\n',
         '    if not self._NAME.fullmatch(function):\n', 1)),
    ('a number in the type that it came in',
     sub(LEGALIZE, "              else 'args' if isinstance(d, CallDescr) else 'srcs')\n",
         "              else 'srcs')\n", 1)),
    ('one that gives back nothing',
     sub(DESCRIPTIONS, '    if not self.results:\n', '    if False:\n', 1)),
])

#: What the tests of staged operands and of the loop around them read off the
#: text.
GROUPS['stagedtext'] = (
    'tests/frontend/test_flag_modes.py tests/lowering/test_preload_lead_origin.py '
    'tests/lowering/test_preload_prologue.py tests/intel/test_esimd_staging.py '
    'tests/pir/test_wrap_loads.py::test_pass_is_inert_when_disabled -n 4', [
        ('a mask the caller promised checked for null',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        if self._flags is FlagMode.OPTIONAL:\n"
             "            read = f'{flags} == nullptr ? 1 : {read}'\n",
             "        if True:\n"
             "            read = f'{flags} == nullptr ? 1 : {read}'\n", 1)),
        ('the image a destination was staged in not found again',
         sub(MLB, '    return list(copy.shift) == list(self._dest_preload_view('
                  'None).offset)\n', '    return False\n', 1)),
        ("the operators' copies not waited for ahead of the barrier",
         sub(GEN, '        load_ir += [LoadWait(instr) for instr in load_ir\n'
                  '                    if isinstance(instr, GlbToShrLoader)]\n',
             '', 1)),
        ("every work-item filling the first one's share of a tile",
         sub(LOAD, "        return f'({lexic.thread_idx_y} * {self._lanes})'\n",
             "        return '0'\n", 1)),
        ('the next element read ahead only where asked',
         sub(TARGET, '    wrap_loads: bool = True\n',
             '    wrap_loads: bool = False\n', 1)),
    ])

#: What a kernel reads of an operand against what the host is told to store:
#: the builds of one list on the same tensors, the kernel that is another
#: generator's, the constants read under two names, the members a merged run
#: reads through a stand-in, and the check behind the build.  The slow test
#: is SeisSol's kernel on the oracle; the lists show every one of these.
GROUPS['asread'] = (
    'tests/frontend/test_storage_as_read.py --deselect=tests/frontend/test_storage_as_read.py::'
    'test_the_viscoacoustic_flux_computes_what_numpy_does -n 4', [
    ('the operands stored as the probe that handed its build on says',
     sub(GEN, '    other = self.built\n    other._name_operands(',
         '    other._name_operands(', 1)),
    ('a kernel taken over with the operands stored as the caller had them',
     sub(GEN, '    other._restore_storage()\n    self._announce()\n',
         '    self._announce()\n', 1)),
    ('a build beside another left on the operands',
     sub(GEN, '    finally:\n      _store_as(before)\n',
         '    finally:\n      pass\n', 1)),
    ('some runs merged on what the list written out had stored',
     sub(GEN, '      self._build_beside(probe)\n    finally:\n'
              '      context.size_alone = False\n',
         '      probe.generate()\n    finally:\n'
         '      context.size_alone = False\n', 1)),
    ('the list written out without the orders of the runs',
     sub(GEN, '      probe.generate()\n    except Exception:\n'
              '      return self._merge_by_written_out(given)\n',
         '      self._build_beside(probe)\n    except Exception:\n'
         '      return self._merge_by_written_out(given)\n', 1)),
    ('a list that does not build in an order built in it again',
     sub(GEN, '      _store_as(given)\n      return self._keep_written_out()\n',
         '      return self._keep_written_out()\n', 1)),
    ('the twin\'s stand-ins made as the build beside it stored their members',
     sub(GEN, '        _store_as(self._storage_asked)\n'
              '      twin = final._sibling(merge_within=final._merge_within,\n'
              '                            emit_loops=final._emit_loops,\n'
              '                            context=_outputs_never('
              'final._context))\n',
         '        pass\n'
         '      twin = final._sibling(merge_within=final._merge_within,\n'
         '                            emit_loops=final._emit_loops,\n'
         '                            context=_outputs_never('
         'final._context))\n'
         '      _store_as(self._storage_asked)\n', 1)),
    ('a constant read under two names stored for each',
     sub(GEN, '    shared = {key for key, under in names.items() '
              'if len(under) > 1}\n', '    shared = set()\n', 1)),
    ('a constant read under two names ordered for one of them',
     sub(GEN, '(bool(where - {position})\n'
              '                                 or id(tensor) in shared)\n',
         '(bool(where - {position}))\n', 1)),
    ('a constant read under two names packed for one of them',
     sub(GEN, '(any(w < position for w in where)\n'
              '                              or id(tensor) in shared)\n',
         '(any(w < position for w in where))\n', 1)),
    ('a merged run taken to read its members by their names',
     sub(GEN, '    operations = (descr.decompose()[0] '
              'if isinstance(descr, ForDescr)\n'
              '                  else descr.operations())\n',
         '    operations = descr.operations()\n', 1)),
    ('a stand-in taken for the operand it reads',
     sub(GEN, "        for tensor in getattr(name, 'variant_members', ()) "
              "or (name,):\n          out.setdefault(",
         "        for tensor in (name,):\n          out.setdefault(", 1)),
    ('a kernel handed out unchecked',
     sub(GEN, '      self._check_storage()\n    finally:\n',
         '    finally:\n', 1)),
    ('a section that does not say what it was built by',
     sub(GEN, '      self._section.stored = self._operand_storage(codesection)\n',
         '', 1)),
    ('a merged run\'s members not looked at',
     sub(GEN, '        for buffer in members or (tensor,):\n',
         '        for buffer in (tensor,):\n', 1)),
    ('a stand-in nobody reads held against its members',
     sub(GEN, '        if members and not through:\n          continue\n',
         '', 1)),
    ('a member stored over a box of its own let through',
     sub(GEN, '          if buffer.get_bbox() != tensor.get_bbox():\n'
              "            apart.append('bbox')\n", '', 1)),
    ('an order let through that no stand-in reads by',
     sub(GEN, "          and not (field == 'storage_order' "
              'and state[field] is None\n'
              '                   and addressed)]\n',
         "          and not (field == 'storage_order' "
         'and state[field] is None)]\n', 1)),
    ('the order beside a packing or an interleave refused',
     sub(GEN, "          and not (field == 'storage_order' "
              'and state[field] is None\n'
              '                   and addressed)]\n', '          ]\n', 1)),
    ('a stand-in stored as nobody said',
     sub(ROLLING, '    for field in STORAGE_FIELDS:\n'
                  '        setattr(clone, field, getattr(source, field))\n',
         "    clone.storage_parts = getattr(source, 'storage_parts', 1)\n", 1)),
    ('a stand-in asked for the numbers behind its order',
     sub(ROLLING, '    for field in STORAGE_FIELDS:\n'
                  '        setattr(clone, field, getattr(source, field))\n',
         '    clone.is_variant = False\n'
         '    for field in STORAGE_FIELDS:\n'
         '        setattr(clone, field, getattr(source, field))\n'
         '    clone.is_variant = True\n', 1)),
    ('members of a run stored over boxes of their own',
     sub(KEYS, '        stored=(held, *(getattr(tensor, field, None)\n'
                    '                        for field in STORAGE_FIELDS)),\n',
         '        stored=tuple(getattr(tensor, field, None)\n'
         '                     for field in STORAGE_FIELDS),\n', 1)),
    ('members of a run stored each in a way of its own',
     sub(KEYS, '        stored=(held, *(getattr(tensor, field, None)\n'
                    '                        for field in STORAGE_FIELDS)),\n',
         '        stored=(held,),\n', 1)),
    ('how the members are stored not compared',
     sub(KEYS, "'box', 'offset', 'sliced', 'stored')",
         "'box', 'offset', 'sliced')", 1)),
    ('the headers of the generator asked rather than of the one that built',
     sub(GEN, '  @_of_the_build\n  def get_target_headers',
         '  def get_target_headers', 1)),
])

#: An operand's extra offset: the launcher's to add where one pointer reaches
#: every element, the kernel's where each has one (`Addressing.one_pointer`).
GROUPS['addedoffset'] = (
    'tests/frontend/test_indexed_addressing.py '
    'tests/lowering/test_argument_residence.py -n 6', [
    ('an offset that nothing adds',
     sub(KPARAMS, '        value = (self.name if self.offset is None\n'
                  "                 else f'({self.name} + {self.offset})')\n",
         '        value = self.name\n', 1)),
    ('an offset that the kernel adds as well',
     sub(PTR, '    if self._src.obj.addressing.one_pointer():\n'
              "      return ''\n", '', 1)),
    ('the pointer handed on as it came',
     sub(KPARAMS, '        return self.offset is None and self._kernel_type(lexic) is None\n',
         '        return self._kernel_type(lexic) is None\n', 1)),
    ('an array of pointers taken for one pointer',
     sub(BASIC_TYPES, '    return self in (Addressing.STRIDED, Addressing.INDEXED)\n',
         '    return self not in (Addressing.SCALAR, Addressing.NONE)\n', 1)),
    ("a list's operand left to the kernel",
     sub(BASIC_TYPES, '    return self in (Addressing.STRIDED, Addressing.INDEXED)\n',
         '    return self == Addressing.STRIDED\n', 1)),
    ('the offset a parameter of the kernel still',
     sub(KPARAMS, '        return super().declaration(lexic, with_default, host) if host else None\n',
         '        return super().declaration(lexic, with_default, host)\n', 1)),
    ('its bytes counted with those of the kernel',
     sub(GEN, '             + 8 * sum(p.declaration(lexic) is not None\n'
              '                       for p in params if not isinstance(p, ValueParam)))\n',
         '             + 8 * (len(params) - len(passed)))\n', 1)),
])

#: A result for a tensor that is not stored as the cells of its box, refused
#: before anything is built (`Generator._check_destinations`).
GROUPS['resultsstored'] = (
    'tests/frontend/test_storage_as_read.py -k stored -n 4', [
    ('a result written whatever it is stored as',
     sub(GEN, '    self._check_destinations()\n', '', 1)),
    ('a temporary taken to be stored as its box',
     sub(GEN, '        how = None if tensor is None else '
              'tensor.stored_otherwise()\n',
         '        how = (None if tensor is None or tensor.is_tmp\n'
         '               else tensor.stored_otherwise())\n', 1)),
    ('a packed result written as the box',
     sub(TENSOR, "            return 'packed'\n", '            return None\n', 1)),
    ('an order of the host\'s not looked at',
     sub(TENSOR, "            return 'in an order of its own'\n",
         '            return None\n', 1)),
    ('an element in parts written as one number',
     sub(TENSOR, '        if self.storage_parts != 1:\n'
                 "            return f'with {self.storage_parts} numbers an element'\n",
         '', 1)),
    ('a pattern refused though it is the box',
     sub(TENSOR, '        if (not self.is_dense()\n'
                 '                and self.storage_map()\n'
                 '                != tuple(range(int(self.get_actual_volume())))):\n',
         '        if not self.is_dense():\n', 1)),
])

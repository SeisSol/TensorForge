# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The harness of the tests, the tools beside this one, and this one
(`tests/tooling`)."""

from pathlib import Path

from .edits import sub, subs, written_otherwise
from .files import (BASE_H, BENCH_BUILD, COMPARE, CONFTEST, CORPUS_CHECK,
                    EDITS, EQUIV, EVALUATE, GPU_DETECT, HARNESS_BUILD,
                    HOST_RUN, LAUNCH_REDUCTION_H, LEDGER, MACHINE, NUMBERS,
                    RUNNER, SUBJECT, TERM_CHECKS, TOOLCHAIN, WHOLE_FILES)

GROUPS = {
    # Asked of a table that has such an anchor: with every one in its place
    # the count is 0 either way.
    'dryrun': ('tests/tooling/test_mutation_harness.py', [
        ('a stale anchor stops being reported',
         sub(RUNNER,
             "                print(f'  {group}: {name}: {exc}')\n                stale += 1",
             "                pass", 1)),
    ]),

    # A line that only a newer Python reads than the oldest one asked for.
    'oldpython': ('tests/tooling/test_oldest_python.py', [
        ('a star in an index, which Python 3.10 cannot read',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element/lanes.py'),
             "self.narrow[('in', *key)] = inside",
             "self.narrow['in', *key] = inside", 1)),
    ]),

    # The bank model.  A mistake in it that over-reports is the kind that gets
    # a check ignored.
    'banks': ('tests/tooling/test_bank_conflicts.py', [
        ('the C tile swizzled over the wave whatever the element size',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile',\n                         swizzle=XorSwizzle(WAVE)))", 1)),
        ('the arena counted as a window again',
         sub(Path('tools/bank_conflicts.py'),
             '    for name in arenas:\n        windows.pop(name, None)',
             '    pass', 1)),
        ('loop variables go unresolved again',
         sub(Path('tools/bank_conflicts.py'),
             "        m = _FOR_INIT.search(line)", '        m = None', 1)),
        ('the resolver substitutes after a dot',
         sub(Path('tools/bank_conflicts.py'),
             r"        grown = re.sub(r'(?<![.\w])([A-Za-z_]\w*)\b',",
             r"        grown = re.sub(r'\b([A-Za-z_]\w*)\b',", 1)),
        ('a loaded value taken as an address expression',
         sub(Path('tools/bank_conflicts.py'),
             "if m and '[' not in m.group(1) and '[' not in m.group(2):",
             "if m and '[' not in m.group(1):", 1)),
        ('the vector width is read from a single identifier again',
         sub(Path('tools/bank_conflicts.py'),
             "([^)]*?)\\s*\\*\\s*\\)\\s*&", "(\\w+)\\s*\\*\\s*\\)\\s*&", 1)),
        ('the element size and the access span folded back together',
         sub(Path('tools/bank_conflicts.py'), '            byte = a * base_bytes',
             '            byte = a * base_bytes * width', 1)),
        ('a cast store counted as a load',
         sub(Path('tools/bank_conflicts.py'),
             "            written = (line.strip().startswith(f'{name}[')",
             "            written = (False and line.strip().startswith(f'{name}[')", 1)),
        ('guards ignored, so inactive lanes count',
         sub(Path('tools/bank_conflicts.py'), '            lanes = _lanes_under([c for _, c in guard])',
             '            lanes = None', 1)),
        ('bounds that exclude every lane leave no lane at all',
         sub(Path('tools/bank_conflicts.py'), '    return sorted(lanes) or list(range(LANES))',
             '    return sorted(lanes)', 1)),
        ('the phase model dropped, so a wide access reads as conflicting',
         sub(Path('tools/bank_conflicts.py'), '    per_phase = max(1, (BANKS * BANK_BYTES) // span)',
             '    per_phase = len(lanes)', 1)),
        ('every lane sent down the first branch of a conditional',
         sub(Path('tools/bank_conflicts.py'),
             'node.body if self.visit(node.test) else node.orelse', 'node.body', 1)),
        ('a conditional closed at the first colon, whoever it belongs to',
         sub(Path('tools/bank_conflicts.py'),
             "    while parts[closes] != ':' or owed:", "    while parts[closes] != ':':", 1)),
    ]),

    'ceiling': ('tests/tooling/test_tools.py::test_no_shared_access_costs_more_than_four_bank_cycles', [
        ('the permutation that was decided stops being applied',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    decided = self._context.swizzle_decisions.get(self._dest)\n',
             '    decided = None\n', 1)),
        ('the body not built again for it',
         sub(Path('src/tensorforge/backend/instructions/abstract_instruction.py'),
             '    if not fresh:\n      return builder, body\n',
             '    if True:\n      return builder, body\n', 1)),
        ('the loader question replaced by the proxy that broke',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             "    if writer is not None and hasattr(self, '_structured_copy'):\n"
             "      if not self._structured_copy(writer):",
             "    if writer is not None and hasattr(self, '_src'):\n"
             "      if self._src.pir_buffer(writer) is None:", 1)),
    ]),

    # The diagnostics themselves.  A broken `ir_opacity` reports the whole
    # corpus as failing to generate for as long as nobody re-derives its
    # number.
    'tools': ('tests/tooling/test_tools.py::test_ir_opacity_attributes_what_it_counts', [
        ('the counting wrapper stops accepting what it wraps',
         sub(Path('tools/ir_opacity.py'),
             'def _counting_optimize(body, *args, **kwargs):',
             'def _counting_optimize(body):', 1)),
    ]),

    'censuses': ('tests/tooling/test_tools.py::test_the_censuses_still_see_something', [
        ('a wrapper that does not take every argument of what it wraps',
         sub(Path('tools/layout_census.py'),
             'def value(self, *args, **kw):',
             "def value(self, *args, hint='', uniform=False, layout=None):\n"
             '    kw = dict(hint=hint, uniform=uniform, layout=layout)', 1)),
        ('a census that finds no case',
         sub(Path('tools/census.py'),
             '    return found[::every]', '    return found[:0]', 1)),
        ('a census of an instruction that is called otherwise by now',
         sub(Path('tools/operand_layouts.py'),
             "== 'mfma_f32_4x4x1f32'", "== 'mfma_4x4x1f32'", 1)),
    ]),

    'tools_sites': ('tests/tooling/test_tools.py::test_no_site_label_is_ambiguous', [
        ('the site label stops naming a file',
         sub(Path('tools/ir_opacity.py'),
             "            path = Path(name)",
             "            return f'{Path(name).name}:{f.f_code.co_name}'\n            path = Path(name)", 1)),
    ]),

    'equiv': ('tests/tooling/test_access_equiv.py', [
        ('renaming collapses distinct names onto one',
         sub(EQUIV, "renames.setdefault(m.group(0), f'N{len(renames)}_{m.group(1)}')",
             "renames.setdefault(m.group(0), 'N')")),
        ('the base name is not compared',
         sub(EQUIV, "out[(canon_names(base),", "out[(('any'),")),
        ('multiplicity dropped: a set, not a multiset',
         sub(EQUIV, "                 canon_names(_canon_expr(_expand(index, defs))))] += 1",
             "                 canon_names(_canon_expr(_expand(index, defs))))] = 1")),
        # A loop header is kept out of `defs` by two independent things: it
        # does not start with a type, and it does not end in `;`.  Breaking
        # either alone changes nothing, which is the point -- so the mutation
        # that shows the guard is real has to break both.
        ('the definition pattern loosened at both ends, so a loop header is a definition',
         sub(EQUIV,
             "DEF = re.compile(r'^\\s*(?:const\\s+)?'\n"
             "                 r'(?:int32_t|unsigned|float|double|auto|size_t)\\s+'\n"
             "                 r'(v\\d+_\\w+)\\s*=\\s*(.+?);\\s*$')",
             "DEF = re.compile(r'.*?(?:const\\s+)?'\n"
             "                 r'(?:int32_t|unsigned|float|double|auto|size_t)\\s+'\n"
             "                 r'(v\\d+_\\w+)\\s*=\\s*(.+?);')")),
        ('a typed literal falls back to flat text',
         sub(EQUIV, r"_SUFFIX = re.compile(r'\b(\d+)(?:_[iu]\d+|u)\b')",
             r"_SUFFIX = re.compile(r'\b(\d+)u\b')")),
        ('an unsigned literal likewise',
         sub(EQUIV, r"_SUFFIX = re.compile(r'\b(\d+)(?:_[iu]\d+|u)\b')",
             r"_SUFFIX = re.compile(r'\b(\d+)_[iu]\d+\b')")),
        ('an unparseable subscript silently downgrades to text',
         sub(EQUIV, '        raise ValueError(',
             "        return re.sub(r'\\s+', '', text)\n        raise ValueError(")),
        ('identity folding dropped',
         sub(EQUIV, '        if isinstance(node.op, ast.Add):', '        if False:')),
        ('definitions never expand, so inlining reads as a change',
         sub(EQUIV, "    if depth > 64:              # a cycle would mean the source is not SSA",
             "    if True:")),
    ]),

    # What the compiler has to refuse, put into the code it is given.
    #
    # The last three are what a check of the reference-taking calls alone
    # would miss: lifting those out with a regex leaves a defect anywhere else
    # in the kernel --- or in an argument the regex cannot type --- outside
    # what it can see.
    'syntax': ('tests/tooling/test_syntax.py::test_generated_kernel_is_well_formed'
               '[gemm_56x18_x_18x18-hip]', [
        ('a literal handed to a reference parameter',
         written_otherwise(r'(tensorforge::transpose4x4b32Fused\()\w+',
                           r'\g<1>0.0f')),
        ('an argument dropped from a transpose',
         written_otherwise(r'(tensorforge::transpose4x4b32Fused\([^;]*), \w+\);',
                           r'\1);')),
        ('an operand that is never declared',
         written_otherwise(r'(tensorforge::transpose4x4b32Fused\([^;]*), \w+\);',
                           r'\1, undeclared_operand);')),
        ('an MFMA accumulator of the wrong width',
         written_otherwise(r'tensorforge::VectorT<float, 4> (\w+_acc) =',
                           r'tensorforge::VectorT<float, 2> \1 =')),
        ('a name nothing declares outside of any call',
         written_otherwise(r'(const bool \w+ = )',
                           r'\1undeclared_symbol && ')),
    ]),

    # One list, two readers.  A tool that reports permanent failures for
    # cases the suite already tracks is how a check stops being read.
    'knownbad': ('tests/tooling/test_tools.py::test_the_runner_agrees_with_the_suite', [
        ('the tool stops recognizing a tracked failure',
         sub(Path('tools/syntax_check.py'),
             '        elif syntax.known_bad(name):', '        elif False:', 1)),
        ('a tracked entry counted as well-formed',
         sub(Path('tools/syntax_check.py'),
             "            kinds['known'] += 1",
             "            kinds['ok'] += 1", 1)),
        ('an ill-formed kernel reported and let pass',
         sub(Path('tools/syntax_check.py'),
             "    return 1 if kinds['bad'] else 0", '    return 0', 1)),
    ]),

    # The comparison of two trees: an empty `diff -r` says that a change left
    # the code as it was only where each side is what its own tree generates.
    'render': ('tests/tooling/test_tools.py::test_two_trees_are_compared_by_what_they_'
               'generate', [
        ('the cases of the tree the tool lies in',
         sub(Path('tools/render_corpus.py'),
             "            for path in sorted((tree / 'tests' / 'cases')",
             "            for path in sorted((HERE / 'tests' / 'cases')", 1)),
        ('the generator of the tree the tool lies in',
         sub(Path('tools/render_corpus.py'),
             "    sys.path.insert(0, str(tree / 'src'))",
             "    sys.path.insert(0, str(HERE / 'src'))", 1)),
        ('a case that does not generate left out',
         sub(Path('tools/render_corpus.py'),
             "        return f'FAILED: {type(raised).__name__}: {raised}\\n'\n",
             "        return ''\n", 1)),
        ('the accesses of one side compared with themselves',
         sub(Path('tools/access_equiv.py'),
             '                         for p in (old / path.name, path))',
             '                         for p in (path, path))', 1)),
    ]),

    # The shim is a copy of a C++ fact; the check that it stays one has to
    # fail when the copy drifts, in either direction.
    'shim': ('tests/tooling/test_syntax.py::test_shim_matches_the_device_headers', [
        ('an overload dropped from the shim',
         sub(Path('tests/shim/tensorforge_host.h'),
             'template <int Row> void fmacdpp16(double &c, double a, double b);\n',
             '', 1)),
        ('the shim made more permissive than the header',
         sub(Path('tests/shim/tensorforge_host.h'),
             'template <int Row, typename T> T movdpp16(T a);',
             'template <int Row, typename T> T movdpp16(T a);\n'
             'template <int Row, typename T> T movdpp16(T a, T b);', 1)),
        ('a parameter that should be a reference passed by value',
         sub(Path('tests/shim/tensorforge_host.h'),
             'void transpose16x2(T &w1, T &w2, T v1, T v2);',
             'void transpose16x2(T w1, T &w2, T v1, T v2);', 1)),
    ]),

    # Which package of `tensorforge` reads which: the plan reads nothing that
    # writes code, and the lowering nothing that asks it.
    'layers': ('tests/tooling/test_layers.py', [
        ('the plan reading the backend inside a function',
         sub(Path('src/tensorforge/plan/budgets.py'),
             '    if not keep:\n        return None\n',
             '    from tensorforge.backend.pir import roles\n'
             '    if not keep:\n        return None\n', 1)),
        ('the backend reading the generator',
         sub(TERM_CHECKS, "    worst, by = 'ffma', None\n",
             '    from tensorforge.generators import tuning\n'
             "    worst, by = 'ffma', None\n", 1)),
        ('an import against the order gone and still listed',
         sub(Path('src/tensorforge/common/context.py'),
             '      from tensorforge.backend.instructions.compute.primitives import nvidia\n',
             '      nvidia = None\n', 1)),
    ]),
}

#: `launch_reduction.h`, a lane at a time.
GROUPS['launchheader'] = ('tests/tooling/test_device_headers.py', [
    ('a lane that another got ahead of gives up',
     sub(LAUNCH_REDUCTION_H, '      if (seen == held) {\n',
         '      if (true) {\n', 1)),
    ('a number written that changes nothing',
     sub(LAUNCH_REDUCTION_H, '      if (next == held) {\n',
         '      if (false) {\n', 1)),
    ('a wave taken for whole that is not',
     sub(LAUNCH_REDUCTION_H, '(laneOfBlock() | (ReducedLanes - 1))',
         '(laneOfBlock() & ~(ReducedLanes - 1))', 1)),
    ('the lanes of a wave that is not whole left out',
     sub(LAUNCH_REDUCTION_H, '  return !wholeWave() || laneOfBlock()',
         '  return laneOfBlock()', 1)),
    ('waves counted along the rows alone',
     sub(LAUNCH_REDUCTION_H, 'threadIdx.x + blockDim.x * (threadIdx.y',
         'threadIdx.x + 0 * (threadIdx.y', 1)),
])

#: How many multiplications a block takes of a batch (`blockMults`).
GROUPS['blockmults'] = ('tests/tooling/test_device_headers.py', [
    ('a full block on some processors for a batch that has less',
     sub(BASE_H, '  return (count - 1) / (each * processors) + 1;\n',
         '  return most;\n', 1)),
    ('the multiplications left over in no block',
     sub(BASE_H, '  return (count - 1) / (each * processors) + 1;\n',
         '  return count < each * processors ? 1 : count / (each * processors);\n', 1)),
    ('one block on a processor, however many there are to be',
     sub(BASE_H, '  const std::size_t each = (count - 1) / (most * processors) + 1;\n',
         '  const std::size_t each = 1;\n', 1)),
    ('a processor more than its full blocks',
     sub(BASE_H, '(count - 1) / (most * processors) + 1;', 'count / (most * processors) + 1;', 1)),
    ('smaller blocks than the device holds at once',
     sub(BASE_H, '  if (each * processors > held) {\n', '  if (false) {\n', 1)),
    ('a batch of none in blocks of one',
     sub(BASE_H, '  if (count == 0 || most == 0 || processors == 0) {\n',
         '  if (most == 0 || processors == 0) {\n', 1)),
])

#: What a test is told of the machine.  Wrong, it is skipped where it could
#: run, or launches where it must not, and either way the run is green.
GROUPS['machine'] = ('tests/tooling/test_machine.py tests/tooling/test_gpu_detect.py', [
    ('a test that asks without its marker served',
     sub(MACHINE, '    if asking is None or any(', '    if True or any(', 1)),
    ('the test that asks not named',
     sub(CONFTEST, '    machine.asking = item\n', '    pass\n', 1)),
    ('a test over the targets left without a marker',
     sub(CONFTEST, '            item.add_marker(pytest.mark.gpu)\n',
         '            pass\n', 1)),
    ('the variable that leaves a run some of the devices not looked at',
     sub(GPU_DETECT, '    if value is None:\n', '    if True:\n', 1)),
    ('a program that finds every device',
     sub(GPU_DETECT, '                "CUDA_VISIBLE_DEVICES": str(index)}\n',
         '                }\n', 1)),
    ("the device counted in CUDA's own order",
     sub(GPU_DETECT, '        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",\n',
         '        return {\n', 1)),
    ('the environment above the device a program was given',
     sub(MACHINE,
         '                **os.environ, **environment,\n'
         '                **gpu_detect.only(self.gpu.vendor, self.gpu.index)})',
         '                **gpu_detect.only(self.gpu.vendor, self.gpu.index),\n'
         '                **os.environ, **environment})', 1)),
    ('a device as old as was asked for passed over',
     sub(MACHINE, 'int(gpu.arch[3:]) >= at_least',
         'int(gpu.arch[3:]) > at_least', 1)),
    ('the release of an nvcc not asked for',
     sub(MACHINE, ' or release < needed:', ':', 1)),
    ('a target refused to an nvcc that builds it',
     sub(MACHINE, "'sm_90a': (12, 0)", "'sm_90a': (12, 8)", 1)),
    ("an nvcc without the runtime's header handed out",
     sub(MACHINE, "    if backend == 'cuda' and _nvcc", '    if False and _nvcc',
         1)),
    ('every error of nvcc taken for the missing header',
     sub(MACHINE, '        return lacking in subprocess.run(',
         "        return '#error' in subprocess.run(", 1)),
    ('the first clang taken, whatever it builds for',
     sub(MACHINE, '        if found is not None and subprocess.run(',
         '        if found is not None or subprocess.run(', 1)),
    ('every error of hipcc taken for an unknown target',
     sub(MACHINE, '    if run.returncode and re.search(',
         '    if run.returncode or re.search(', 1)),
    ("the command that hipcc repeats read as the compiler's words",
     sub(MACHINE, "r'invalid target ID', said)",
         "r'invalid target ID', run.stderr)", 1)),
])

#: The harness's own timeout (`MUTANT_TIMEOUT`): a hung run counted as caught
#: and named apart, its session stopped.
#: `tests/tooling/test_mutation_harness.py` hangs a synthetic group on purpose;
#: run this with `TF_MUTANT_TIMEOUT` set, or the mutation that drops the
#: timeout waits out that group's ten minutes.
GROUPS['mutanttimeout'] = ('tests/tooling/test_mutation_harness.py', [
    ('a hung run counted as missed',
     sub(RUNNER,
         "        return 'caught (timed out)'\n", "        return 'missed'\n", 1)),
    ('a hung run not named apart',
     sub(RUNNER,
         "                TIMED_OUT_MUTANTS.append(f'{group}: {name}')\n", '', 1)),
    ('the hung session left running',
     sub(RUNNER,
         '        os.killpg(proc.pid, signal.SIGKILL)\n', '        proc.kill()\n', 1)),
    ('the timeout never applied',
     sub(RUNNER,
         '    if MUTANT_TIMEOUT is None:\n        return subprocess.run(',
         '    if True:\n        return subprocess.run(', 1)),
])

#: The harness's baseline (`run`): each group's target run unmutated before
#: its mutations, a target that fails making the group VOID.  Each mutation is
#: caught by a test of its own in `tests/tooling/test_mutation_harness.py`.
GROUPS['mutantbaseline'] = ('tests/tooling/test_mutation_harness.py', [
    ('the baseline skipped',
     sub(RUNNER,
         '    base = _run_tests(target)\n',
         "    base = subprocess.CompletedProcess(target, 0, '', '')\n", 1)),
    ('the baseline run and its result ignored',
     sub(RUNNER,
         '    if base.returncode != 0:\n', '    if False:\n', 1)),
    ('a target timing out unmutated taken as passing',
     sub(RUNNER,
         '    if base.returncode != 0:\n',
         '    if base.returncode not in (0, TIMED_OUT):\n', 1)),
    ('a void group counted as caught',
     sub(RUNNER,
         '        return 0, len(mutations)\n',
         '        return len(mutations), len(mutations)\n', 2)),
    ('a void group not named',
     sub(RUNNER,
         "        VOID_GROUPS.append(f'{group} ({len(mutations)} mutants)')\n",
         '', 2)),
    ('a target whose tests are all skipped taken as passing',
     sub(RUNNER,
         '    if _none_ran(base):\n', '    if False:\n', 1)),
    ('a target with one test skipped taken as all skipped',
     sub(RUNNER,
         "    return 'skipped' in ended and not (\n"
         "        ended.keys() & {'passed', 'xfailed', 'xpassed'})\n",
         "    return 'skipped' in ended\n", 1)),
    ('a missed mutation silent about the tests skipped',
     sub(RUNNER,
         '            if skipped and not hit:\n', '            if False:\n', 1)),
    ('a result held back until the run ends',
     sub(RUNNER,
         '    print(line, flush=True)\n', '    print(line)\n', 1)),
    ('exit 0 despite a void group',
     sub(RUNNER,
         '    return 0 if hit == total and not VOID_GROUPS else 1\n',
         '    return 0 if hit == total else 1\n', 1)),
])

#: A mutation is to leave a file that can be imported (`_applied`), whether
#: it lies in a statement or takes the start of one away.
GROUPS['mutantpython'] = ('tests/tooling/test_mutation_harness.py', [
    ('a mutation that leaves no Python made',
     sub(EDITS,
         "    wrong = (_no_python(text, out, first, last) if path.suffix == '.py'\n",
         "    wrong = (None if path.suffix == '.py'\n", 1)),
    ('a change that no statement is around not read',
     sub(EDITS,
         '    pieces = [out]\n    if around:\n',
         '    pieces = [out] if around else []\n    wrong = None\n    if around:\n', 1)),
    ('a method read as if it stood at the margin',
     sub(EDITS,
         "        pieces.insert(0, 'if True:\\n' + piece if piece[:1] == ' ' else piece)\n",
         '        pieces = [piece]\n', 1)),
])

#: And to stand where its name says (`_one_place`, `_span`): the line it
#: changes is the only one like it, or the function that has it is named.
GROUPS['mutantplace'] = ('tests/tooling/test_mutation_harness.py', [
    ('every place changed where one is meant',
     sub(EDITS,
         '    if count and found and found != count:\n', '    if False:\n', 1)),
    ('the places of an anchor among several not counted',
     sub(EDITS,
         '            _one_place(file, out.count(old), 1)\n', '', 1)),
    ('the function that is named not looked at',
     sub(EDITS,
         '        start, end = _span(file, text, within)\n',
         '        start, end = 0, len(text)\n', 1)),
    ('the first module of a package taken that has the anchor',
     sub(EDITS,
         '    if len(held) != 1:\n', '    if not held:\n', 1)),
    ('the statement that is named not looked for in the modules',
     sub(EDITS,
         '            and (within is None or within in {\n',
         '            and (True or within in {\n', 1)),
    ('a method known by its own name',
     sub(EDITS,
         "            name = inside + part.name if hasattr(part, 'name') else None\n",
         "            name = getattr(part, 'name', None)\n", 1)),
    ('the first function of a name taken',
     sub(EDITS,
         '    if len(spans) != 1:\n', '    if not spans:\n', 1)),
])

#: The table itself: a group is found by its name, and beside its tests.
GROUPS['mutanttable'] = (
    'tests/tooling/test_tools.py::'
    'test_every_group_of_mutations_has_a_name_of_its_own '
    'tests/tooling/test_tools.py::'
    'test_a_group_of_mutations_stands_with_its_tests', [
        ('two groups of one name',
         sub(Path('tools/mutants/plan.py'),
             "    'mergebounds': ('tests/", "    'runs': ('tests/", 1)),
        ('a group beside the tests of another folder',
         sub(Path('tools/mutants/plan.py'),
             "    'mergebounds': ('tests/plan/",
             "    'mergebounds': ('tests/pir/", 1)),
    ])

#: What a large test leaves behind in its process.
GROUPS['clearing'] = ('tests/tooling/test_machine.py', [
    ('what a large test leaves kept',
     sub(MACHINE, '        if held() > self.held + LEFT:\n',
         '        if False:\n', 1)),
    ('what is free kept by the allocator',
     sub(MACHINE, '                trim(0)\n', '                pass\n', 1)),
])

#: How many processes `-n auto` starts.  One too many and the system kills
#: one, or the machine no longer answers: the run ends without a result.
GROUPS['workers'] = ('tests/tooling/test_machine.py', [
    ('a worker a core, whatever memory there is',
     sub(MACHINE, 'min(_cores(root), _memory(root) // WORKER)',
         '_cores(root)', 1)),
    ('no worker where there is memory for none',
     sub(MACHINE, 'return max(1, min(_cores(root), _memory(root) // WORKER))',
         'return min(_cores(root), _memory(root) // WORKER)', 1)),
    ('the memory of the machine for that of the container',
     sub(MACHINE, '            memory = min(memory, int(limit) - taken + cached)\n',
         '            pass\n', 1)),
    ('files that were read counted as memory taken',
     sub(MACHINE, 'int(limit) - taken + cached', 'int(limit) - taken', 1)),
    ('what a container holds already not counted',
     sub(MACHINE, 'int(limit) - taken + cached', 'int(limit)', 1)),
    ('the innermost limit alone',
     sub(MACHINE, '            while group != top:\n',
         '            while False:\n', 1)),
    ('the cores of the machine for those of the container',
     sub(MACHINE, "        if quota != 'max':\n", '        if False:\n', 1)),
    ("xdist's own variable overruled",
     sub(CONFTEST, '    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):\n',
         '    if False:\n', 1)),
])

#: The list of known failures.  Its tests are asked with the list ignored
#: (`--runxfail`): broken, it would excuse them as well.
GROUPS['knownfailures'] = ('tests/tooling/test_known_failures.py --runxfail -n 4', [
    ('a failure nobody listed excused',
     sub(Path('tests/conftest.py'),
         '        if name in known:\n'
         '            item.add_marker(pytest.mark.xfail(reason=known[name],\n',
         '        if True:\n'
         '            item.add_marker(pytest.mark.xfail(reason="",\n', 1)),
    ('a listed test that passes failing the run',
     sub(Path('tests/conftest.py'),
         '                                              strict=False))\n',
         '                                              strict=True))\n', 1)),
    ('the listed tests that passed not named',
     sub(Path('tests/conftest.py'),
         '    if not passed:\n        return\n', '    if True:\n        return\n', 1)),
    ('the ids as pytest spells them, from wherever it was started',
     sub(Path('tests/harness/known_failures.py'),
         '    return "::".join([_file(root, name), *(',
         '    return "::".join([name, *(', 1)),
    ('a failure on one device a new one on the next',
     sub(Path('tests/harness/known_failures.py'),
         '*(_NUMBER.sub("", r) for r in rest)]', '*rest]', 1)),
    ('an entry that names a device for that one alone',
     sub(Path('tests/harness/known_failures.py'),
         '        text = _NUMBER.sub("", text)\n', '', 1)),
    ('the last id under a reason kept alone',
     sub(Path('tests/harness/known_failures.py'),
         '        known[text], open_ = reason, False\n',
         '        known, open_ = {text: reason}, False\n', 1)),
    ('an id taken twice, the second reason silently',
     sub(Path('tests/harness/known_failures.py'),
         '        if text in known:\n', '        if False:\n', 1)),
    ('the failures told to GitHub alone, without the errors',
     sub(Path('tests/conftest.py'), ' for kind in ("failed", "error")\n',
         ' for kind in ("failed",)\n', 1)),
    ('the failures told to everybody',
     sub(Path('tests/conftest.py'),
         '    if not os.environ.get("GITHUB_ACTIONS"):\n', '    if False:\n',
         1)),
    ('the collected tests not remembered, so that no entry is missed',
     sub(Path('tests/conftest.py'),
         '    config.stash[COLLECTED] = set(ids)\n',
         '    config.stash[COLLECTED] = set()\n', 1)),
])

#: The parts of a run (`--part`): a test in none of them is one that no
#: machine runs.
GROUPS['parts'] = ('tests/tooling/test_known_failures.py --runxfail -n 4', [
    ('the first part whichever is asked for',
     sub(CONFTEST, 'here if turn % n == k - 1 else', 'here if turn % n == 0 else',
         1)),
    ('the parts dealt out ahead of what `-k` leaves',
     subs(CONFTEST, ('    yield\n    k, n = config', '    k, n = config'),
          ('        config.hook.pytest_deselected(items=left)\n',
           '        config.hook.pytest_deselected(items=left)\n    yield\n'))),
    ('a part behind the last one, which runs nothing',
     sub(CONFTEST, '1 <= int(k) <= int(n)', '1 <= int(k)', 1)),
    ('tests that share their builds dealt out one by one',
     sub(CONFTEST, '        return str(item.path)\n',
         '        return item.nodeid\n', 1)),
    ('the tests of a case dealt out one by one',
     sub(CONFTEST, '    if "any_case" in getattr(item, "fixturenames", ()):\n',
         '    if False:\n', 1)),
    ('what a part leaves out not said',
     sub(CONFTEST, '        config.hook.pytest_deselected(items=left)\n', '',
         1)),
])

#: That a compiler which is not there, or cannot say, leaves a test skipped and
#: not failed.
GROUPS['compilers'] = (
    'tests/tooling/test_compilers_asked_for.py tests/tooling/test_syntax.py::'
    'test_a_toolkit_older_than_the_runtime_s_header_is_not_an_answer', [
    ('a name the environment gives taken for a program',
     sub(Path('tests/harness/toolchain.py'),
         'return shutil.which(named) if named else None', 'return named', 1)),
    ('a toolkit that takes no kernel taken for a verdict on one',
     sub(Path('tests/harness/syntax.py'),
         '    if _NO_SUCH_HEADER in lowered:\n', '    if False:\n', 1)),
])

#: What holds SeisSol's kernels against NumPy.  Broken, it would find every
#: one of them right, or excuse the ones that are not.
GROUPS['numbersharness'] = ('tests/tooling/test_numbers_harness.py -n 4', [
    ('what an assignment computes nothing of left as it was',
     sub(EVALUATE, '    target[tuple(slice(lo, hi) for lo, hi in zip(*box))] '
                   '= 0\n', '', 1)),
    ("every element computed from the first one's numbers",
     sub(EVALUATE, 'a[e if len(a) > 1 else 0]', 'a[0]', 1)),
    ('a temporary as large as it is declared, whatever is stored in it',
     sub(EVALUATE, 'extent(view.tensor)), named)))',
         'extent(view.tensor)),)))', 1)),
    ('a temporary kept from one element to the next',
     sub(EVALUATE, '        element.update((alias, np.zeros(shape))\n',
         "        element.update((alias, evaluate.__dict__.setdefault(\n"
         "            f'{alias}{shape}', np.zeros(shape)))\n", 1)),
    ('a loop that runs once more than its limit',
     sub(EVALUATE, '            if trips >= most or arrays[done',
         '            if trips > most or arrays[done', 1)),
    ('a loop left by the first cell that is done',
     sub(EVALUATE, "arrays[done['name']][_cells(done)].all():",
         "arrays[done['name']][_cells(done)].any():", 1)),
    ('a condition that holds for every element',
     sub(SUBJECT, 'draw.permutation(int(np.prod(count))).reshape(count) % 2',
         'np.ones(count)', 1)),
    ('an input that changed not looked at',
     sub(SUBJECT, '            if op.alias not in self.written and '
                  'not np.array_equal(\n'
                  '                    memory[op.kernel_name], '
                  'buffers[op.kernel_name]):\n',
         '            if False:\n', 1)),
    ('a store past the end of an element let pass',
     sub(HOST_RUN, '            was = unwritten.read(name, cell)\n',
         '            continue\n', 1)),
    ('a store ahead of the start of an element let pass',
     sub(HOST_RUN, '        if not 0 <= cell < len(before):\n',
         '        if cell < 0:\n'
         '            continue\n'
         '        if cell >= len(before):\n', 1)),
    ('a store to an element that the launch has not let pass',
     sub(HOST_RUN, "        if name.split('@')[0] not in own:\n",
         '        if name not in held:\n', 1)),
    ('a store between two elements let pass',
     sub(HOST_RUN, 'cells[start:start + op.room] = True', 'cells[:] = True', 1)),
    ('zeros between two elements',
     sub(Path('tests/harness/buffers.py'),
         'np.random.default_rng(length).standard_normal(length).astype(\n'
         '        flat.dtype)', 'np.zeros(length, dtype=flat.dtype)', 1)),
    ('an access that nothing orders let pass where the numbers are right',
     sub(SUBJECT, 'self.wrong or self.tensors or self.races or self.strays',
         'self.wrong or self.tensors or self.strays', 1)),
    ('the outputs zero before the kernel',
     sub(SUBJECT, 'box = self._numbers(alias, t)\n',
         'box = self._numbers(alias, t) * (\n'
         '                alias not in self.written)\n', 1)),
    ('the elements of a batch all the same',
     sub(SUBJECT, '        cells = tensor.storage_map()\n',
         '        out[:] = out[:1]\n'
         '        cells = tensor.storage_map()\n', 1)),
    ('a factor of one',
     sub(SUBJECT, '        return float(_rng(alias).integers(300, 900)) '
                  '/ 1024\n', '        return 1.0\n', 1)),
    ('the same value for every factor',
     sub(SUBJECT, '_rng(alias).integers(300, 900)',
         "_rng('a').integers(300, 900)", 1)),
    ('what a group may leave as it was allowed to every kernel',
     sub(SUBJECT, '            if padding_kept:\n',
         '            if True:\n', 1)),
    ('cells that nobody names anywhere taken for padding',
     sub(SUBJECT, '            self.padding[alias] = ~named[box] & self._behind_'
                  'columns(\n                self.tensors[alias], named[box])\n',
         '            self.padding[alias] = ~named[box]\n', 1)),
    ('a column padded with as many rows as its alignment has',
     sub(SUBJECT, '                    < tensor.alignment):\n',
         '                    <= tensor.alignment):\n', 1)),
    ('a group allowed to leave any cell as it was',
     sub(SUBJECT, 'kept = self.padding[alias] & (got == self.before[alias])',
         'kept = got == self.before[alias]', 1)),
    ('a kernel judged by a part of its block that is wrong',
     sub(SUBJECT, 'in sorted({min(whole, mults or whole), whole}):\n',
         'in (min(whole, mults or whole),):\n', 1)),
    ('a build filed under its text alone',
     sub(NUMBERS, '            _laid_out(gen)))\n', "            ''))\n", 1)),
    ('a build filed without the lanes of a wave',
     sub(NUMBERS, 'gen._context.target.hw.vec_unit_length, oracle.',
         'oracle.', 1)),
    ('a build filed without what the device refuses of its launch',
     sub(NUMBERS, 'hw.vec_unit_length, oracle.refused(gen),\n',
         'hw.vec_unit_length,\n', 1)),
    ('an outcome kept when the generator changed',
     sub(NUMBERS, 'build, everything)]', 'build)]', 1)),
    ('an outcome kept when the comparison changed',
     sub(NUMBERS, 'description, judges, build.mults',
         'description, build.mults', 1)),
    ('a SYCL kernel filed without what reads it',
     sub(NUMBERS, "[HERE / 'sycl_oracle.py',", '[', 1)),
    ('the kernels of another target built for sm_90',
     sub(NUMBERS, '_outcome(asked, ledger, *built_for)',
         '_outcome(asked, ledger)', 1)),
    ('a form that the target asked for lacks taken for a failure',
     sub(NUMBERS, '                               or built_for != (ARCH, BACKEND))'
                  '\n', '                               )\n', 1)),
    ('a word that the oracle does not know taken for a failure',
     sub(SUBJECT, '            except oracle.Unread as left:\n'
                  "                return f'{NOT_READ}{left}'\n", '', 1)),
    ("the repair of a known defect let pass",
     sub(NUMBERS, 'strict=True,', 'strict=False,', 1)),
    ('a known defect taken for the reason of any failure',
     sub(NUMBERS, 'defect is not None and re.fullmatch(defect.says, said, '
                  're.S)', "defect is not None and said != 'right'", 1)),
    ('an infinity on both sides called a difference',
     sub(SUBJECT, 'same = (got == want) | (', 'same = (', 1)),
    ("the oracle's own limit in place of the harness's",
     sub(SUBJECT, 'mults=mults, limit=HOST_LIMIT,\n', 'mults=mults,\n', 1)),
    ('an outcome filed under the first of its keys',
     sub(LEDGER, "        for key in entry['keys']:\n",
         "        for key in entry['keys'][:1]:\n", 1)),
    ('a file renamed taken for no change',
     sub(LEDGER, "            whole.update(f'{path.relative_to(root.parent)}"
                 "\\0'.encode())\n", '', 1)),
    ('a file asked for alone not looked at',
     sub(LEDGER, " if root.is_dir() else [root]", '', 1)),
    ('a cell without a number the measure of the others',
     sub(SUBJECT, 'np.abs(numbers[np.isfinite(numbers)])',
         'np.abs(numbers)', 1)),
    ('what judges a kernel left out of what its outcome depends on',
     sub(NUMBERS, "'layout', 'oracle', ", "'layout', ", 1)),
    ('a known defect that only a run of hours asks for',
     sub(NUMBERS, ",\n          'seissol63/cuda/elastic-4-s-s1-gpu_fsgKernel"
                  "[0]-default')\n", ')\n', 1)),
])

#: The same of an operation under a guard, and of a kernel that finds its
#: elements by the numbers of their cells.
GROUPS['numbersguard'] = (
    'tests/tooling/test_numbers_harness.py::test_an_operation_is_left_out_where_its_'
    'guard_does_not_hold '
    'tests/tooling/test_numbers_harness.py::test_an_operation_under_two_guards_runs_'
    'where_both_hold '
    'tests/tooling/test_numbers_harness.py::test_a_guard_asks_for_the_condition_as_it_'
    'is_by_then '
    'tests/kernels/test_plasticity_numbers.py::test_a_cell_is_found_by_its_number', [
        ('an operation computed whatever its guard says',
         sub(EVALUATE, 'return _guarded(d, step) if d.guarded() else step',
             'return step', 1)),
        ('a condition that must not hold taken for one that must',
         sub(EVALUATE, 'literal.holds(_whole(literal, arrays[name].flat[0]))\n',
             'bool(arrays[name].flat[0])\n', 1)),
        ('one condition of a guard asked',
         sub(EVALUATE, 'literal) for literal in d.condition]',
             'literal) for literal in d.condition[:1]]', 1)),
        ('a guard asked of what its condition holds instead',
         sub(EVALUATE, '            if value in over:\n',
             '            if False:\n', 1)),
        ('a cell numbered as its element is',
         sub(SUBJECT, "_rng('cells', batch).permutation(2 * batch)[:batch]",
             'np.arange(batch)', 1)),
    ])

#: How far a number is from the one wanted, where a test or a tool of the
#: host oracle asks for itself, and one that asks past a NaN again.
GROUPS['distances'] = (
    'tests/tooling/test_compare.py tests/oracle/test_host_reference.py', [
        ('what is not a number as far off as it says',
         sub(COMPARE, '    off = np.where(np.isnan(off), inf, off)\n',
             '    off = np.asarray(off)\n', 1)),
        ('an infinite number over itself',
         sub(COMPARE, 'return off if off == inf else off / max(',
             'return off / max(', 1)),
        ('the first distance for the largest',
         sub(COMPARE, 'apart(got, want).max())', 'apart(got, want)[0])', 1)),
        ('the largest number wanted not asked for',
         sub(COMPARE, ' / float(np.abs(want).max() or 1.0)', '', 1)),
        ('a cell nobody has taken for right',
         sub(COMPARE, '.append((got[key], value))',
             '.append((got.get(key, value), value))', 1)),
        ('every output against the largest number of all',
         sub(COMPARE, 'found.setdefault(key[0], [])',
             "found.setdefault('', [])", 1)),
        ('a test that takes a maximum by hand',
         sub(Path('tests/pir/test_trip_shards.py'),
             'max(apart(got[k], want[k]) for k in want)',
             'max(abs(got[k] - want[k]) for k in want)', 1)),
        ('the corpus check comparing by hand',
         sub(CORPUS_CHECK, 'rel = relative(got[key], w)\n',
             'rel = abs(got[key] - w) / max(abs(w), 1e-30)\n', 1)),
        ('the bisection comparing by hand',
         sub(Path('tools/host/prefix_bisect.py'), 'float((apart(got, exp)\n',
             'float((np.abs(np.subtract(got, exp))\n', 1)),
        ('the check of a dump comparing by hand',
         sub(Path('tools/host/validate_dump.py'), 'float((apart(got, exp) /',
             'float((np.abs(np.subtract(got, exp)) /', 1)),
    ])

# Two runs that build one program at the same time, in one directory
# (`harness.whole_files`).
GROUPS['wholefiles'] = ('tests/tooling/test_whole_files.py -n 4', [
    ('a file written at its place',
     sub(WHOLE_FILES, "    part = path.with_name(f'{path.stem}."
                      "{uuid.uuid4().hex[:12]}{path.suffix}')\n",
         '    part = path\n', 1)),
    ('a program put over the one that is there',
     sub(WHOLE_FILES, ' and not (keep and path.exists())', '', 1)),
    ('one name for every run\'s own',
     sub(WHOLE_FILES, '{uuid.uuid4().hex[:12]}', '{0:012x}', 1)),
    ('a name of another kind',
     sub(WHOLE_FILES, '{uuid.uuid4().hex[:12]}{path.suffix}',
         '{uuid.uuid4().hex[:12]}', 1)),
    ('what is not wanted left beside it',
     sub(WHOLE_FILES, '    finally:\n        part.unlink(missing_ok=True)\n',
         '    finally:\n        pass\n', 1)),
    ('the output of a command that failed',
     sub(WHOLE_FILES, '        if done.returncode != 0:\n'
                      '            part.unlink(missing_ok=True)\n', '', 1)),
    ('the benchmark\'s sources written in place',
     sub(BENCH_BUILD, 'whole_files.put(path, src)', 'path.write_text(src)',
         1)),
    ('its driver written in place',
     sub(BENCH_BUILD, 'whole_files.put(driver_path,\n',
         'Path.write_text(driver_path,\n', 1)),
    ('what its compiler said written in place',
     sub(BENCH_BUILD, "whole_files.put(out / f'{tag}.remarks', message)",
         "(out / f'{tag}.remarks').write_text(message)", 1)),
    ('what its compilation cost written in place',
     sub(BENCH_BUILD, "whole_files.put(out / f'{tag}.cost.json', ",
         "Path.write_text(out / f'{tag}.cost.json', ", 1)),
    ('its program put over the other run\'s',
     sub(BENCH_BUILD, ', exe, keep=True)', ', exe)', 1)),
    ('the tests\' header written in place',
     sub(HARNESS_BUILD, 'whole_files.put(out_dir / "kernels.h", ',
         'Path.write_text(out_dir / "kernels.h", ', 1)),
    ('their driver written in place',
     sub(HARNESS_BUILD, 'whole_files.put(out_dir / ("main.cu"',
         'Path.write_text(out_dir / ("main.cu"', 1)),
    ('their kernel written in place',
     sub(HARNESS_BUILD, 'whole_files.put(kernel_file, b.includes_src',
         'Path.write_text(kernel_file, b.includes_src', 2)),
    ('their SYCL kernel written in place',
     sub(HARNESS_BUILD, 'whole_files.put(\n            kernel_file, ',
         'Path.write_text(\n            kernel_file, ', 1)),
    ('their program put over the other worker\'s',
     sub(HARNESS_BUILD, 'whole_files.make(cmd, exe, keep=True)',
         'whole_files.make(cmd, exe)', 3)),
])

#: The compute-runtime that builds the kernels, stated for a machine that only
#: generates them.
GROUPS['neostated'] = (
    'tests/tooling/test_toolchain.py -n 4 -k compute_runtime', [
    ('the stated build not heard',
     sub(TOOLCHAIN, '    if stated is not None and ocloc is None:\n',
         '    if False:\n', 1)),
    ('the stated build taken for the one of an ocloc that is named',
     sub(TOOLCHAIN, '    if stated is not None and ocloc is None:\n',
         '    if stated is not None:\n', 1)),
    ('the release taken for the build',
     sub(TOOLCHAIN, '    return build.group(1)\n', '    return stated\n', 1)),
    ('what is no build taken for no statement',
     sub(TOOLCHAIN, '    if build is None:\n        raise ValueError(',
         '    if build is None:\n        return None\n        raise ValueError(',
         1)),
    ('a build with something behind it taken for the build',
     sub(TOOLCHAIN, '_STATED_REVISION.fullmatch(stated)',
         '_STATED_REVISION.match(stated)', 1)),
    ('DPAS asked of the ocloc on PATH all the same',
     sub(TOOLCHAIN, '    if ocloc is None and stated is not None:\n',
         '    if False:\n', 1)),
    ('DPAS of the stated build said of an ocloc that is named',
     sub(TOOLCHAIN, '    if ocloc is None and stated is not None:\n',
         '    if stated is not None:\n', 1)),
    ('DPAS with whatever is stated',
     sub(TOOLCHAIN, "        return int(stated.split('.')[0]) >= "
                    'DPAS_TF32_FROM\n', '        return True\n', 1)),
    ('the block messages asked of the ocloc on PATH all the same',
     sub(TOOLCHAIN, '    if path is None or ocloc is None and '
                    'stated_neo_revision() is not None:\n',
         '    if path is None:\n', 1)),
])

#: The warning of an IGC that is known to build wrong kernels.
GROUPS['faultyigc'] = (
    'tests/tooling/test_toolchain.py -n 4 -k compute_runtime', [
    ('the warning never given',
     sub(TOOLCHAIN, ">= NEO_BUILD_FROM:\n", '>= 0:\n', 1)),
    ('the warning given for every kernel',
     sub(TOOLCHAIN, '    _LOOKED_AT_IGC = True\n', '', 1)),
    ('the release read from what ocloc prints',
     sub(TOOLCHAIN,
         "            with open(os.path.join(cwd, 'OCL_DRIVER_VERSION'),\n",
         "            with open(os.path.join(cwd, 'stdout'),\n", 1)),
    ('the build asked for in place of the release',
     sub(TOOLCHAIN, "[path, 'query', 'OCL_DRIVER_VERSION']",
         "[path, 'query', 'NEO_REVISION']", 1)),
    ('a release with the first repair alone taken for a sound one',
     sub(TOOLCHAIN, 'NEO_BUILD_FROM = 33944\n', 'NEO_BUILD_FROM = 32567\n',
         1)),
    ('the first sound release warned of',
     sub(TOOLCHAIN, 'NEO_BUILD_FROM = 33944\n', 'NEO_BUILD_FROM = 33945\n',
         1)),
    ('every target told',
     sub(TOOLCHAIN, "    if (_LOOKED_AT_IGC or target.hw.model != 'pvc'\n",
         '    if (_LOOKED_AT_IGC\n', 1)),
    ('AdaptiveCpp told',
     sub(TOOLCHAIN, '            or not isinstance(COMPILERS.get('
                    'target.backend), Icpx)):\n', '            ):\n', 1)),
    ('the stated compiler not heard',
     sub(TOOLCHAIN, '    if stated is not None or path is None:\n'
                    '        return stated\n',
         '    if path is None:\n        return None\n', 1)),
    ('an answer nobody can read taken for an old one',
     sub(TOOLCHAIN, "    if build is None or int(build.group(1).split('.')[0]"
                    ')',
         "    if int((build.group(1) if build else '0').split('.')[0])", 1)),
])

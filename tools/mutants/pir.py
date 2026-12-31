# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The pseudo-IR itself: its operations, what is known of a value, the passes
over it, its text (`tests/pir`; what a pass over memory, transfers, lanes or
repeated reads does has files of its own beside this one)."""

from pathlib import Path

from .edits import sub
from .files import (ABSTR, BLOCKS, BUILD, CORE, DEMAND, EMIT, ENGINES, FLOW,
                    FORWARD, GEN, IMMEDIATES, LEXIC, MLB, PASSES, PICKS, PIPE,
                    PROMISE, REGISTER_BLOCKS, SINK, SYCL_LEXIC, TARGET,
                    TUNING, WRITER)

GROUPS = {
    # The passes over a body, as a pipeline the pass manager runs.
    'pipeline': ('tests/pir/test_pass_pipeline.py', [
        ('a requirement nobody provides, registered anyway',
         sub(Path('src/tensorforge/backend/passmanager.py'),
             '        missing = [r for r in p.requires if r not in available]\n'
             '        if missing:',
             '        missing = [r for r in p.requires if r not in available]\n'
             '        if False:')),
        ('a transform that keeps every fact',
         sub(Path('src/tensorforge/backend/passmanager.py'),
             '            if p.is_transform:\n',
             '            if False:\n')),
        ('a pipeline whose result is not checked for what it delivers',
         sub(Path('src/tensorforge/backend/passmanager.py'),
             '        missing = [r for r in self._delivers if not pc.has(r)]',
             '        missing = []')),
        ('a finding reported without the pass that introduced it',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             "else f'after {stage}: {finding}'",
             "else finding")),
        ('a body finished again to be measured',
         sub(ABSTR,
             '    used = pir.pressure(body, in_bytes=True, explicit_simd=simd)\n'
             '    if used <= FIT_FRACTION * budget:',
             '    used = pir.pressure(finish(builder, body), in_bytes=True,\n'
             '                        explicit_simd=simd)\n'
             '    if used <= FIT_FRACTION * budget:')),
    ]),

    'op_vocabulary': ('tests/pir/test_pir_op_vocabulary.py', [
        ('an unknown op keeps the permissive defaults',
         sub(CORE,
             "        if self.op in Op.KNOWN or self.op in Op.ARITH:\n"
             "            return",
             "        if True:\n"
             "            return", 1)),
        ('only purity is denied, not free reordering',
         sub(CORE,
             "        harmless = self.pure or (self.movable and not self.accesses\n"
             "                                 and self.effect == Effect.NONE)",
             "        harmless = self.pure", 1)),
        ('the builder takes any name as arithmetic',
         sub(BUILD,
             "        if name not in Op.ARITH:",
             "        if False:", 1)),
        ('the emitter invents a callee again',
         sub(EMIT,
             "                raise IRError(\n"
             "                    f'no spelling for op {op!r} with {len(args)} operand(s); '\n"
             "                    f'a function call belongs in `IRBuilder.call`')",
             "                expr = f'{op}({\", \".join(args)})'", 1)),
    ]),

    # The PTX node.  Its numbering check is the one that matters: a mismatch
    # reads different registers and still compiles.
    'asm': ('tests/pir/test_pir_asm.py', [
        ('the split goes back to a side-effecting call',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        self._emit_op(Op.SPLIT, vs, tuple(args), pure=True,",
             "        self._emit_op(Op.SPLIT, vs, tuple(args), pure=False,", 1)),
        ('only the first result is declared',
         sub(Path('src/tensorforge/backend/pir/emit.py'),
             "            for t in s.target:\n                w(f'{self.ctype(t.type, t)} {self.name(t)}{{}};')",
             "            t = s.target[0]\n            w(f'{self.ctype(t.type, t)} {self.name(t)}{{}};')", 1)),
        ('assign does not declare an access on its target',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            accesses=(Access(Effect.WRITE, MemSpace.REGISTER, base=target),),',
             '            accesses=(),', 1)),
        ('assign accepts a target with no address',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        self._require_addressable(target, 'assign')",
             '        pass', 1)),
        ('assign made movable',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            Op.CALL, (), (target, value), pure=False, movable=False,',
             '            Op.CALL, (), (target, value), pure=False, movable=True,', 1)),
        ('the numbering check dropped',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        if found != wanted:', '        if False:', 1)),
        ('outputs allowed to follow inputs',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            if is_out and seen_input:', '            if False:', 1)),
        ('written operands not declared as accesses',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        writes = [v for c, v in operands if c.startswith(('=', '+'))]",
             '        writes = []', 1)),
        ('a write-only constraint not counted as an output',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "            is_out = constraint.startswith(('=', '+'))",
             "            is_out = constraint.startswith('+')", 1)),
        ('the asm made movable',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '    def asm_stmt(self, template: str, operands: Sequence[Tuple[str, Operand]],\n'
             '                 *, movable: bool = False) -> Stmt:',
             '    def asm_stmt(self, template: str, operands: Sequence[Tuple[str, Operand]],\n'
             '                 *, movable: bool = True) -> Stmt:', 1)),
        ('uint32_t collapsed onto int32_t',
         sub(Path('src/tensorforge/common/basic_types.py'),
             "           Datatype.U32: 'uint32_t',",
             "           Datatype.U32: 'int32_t',", 1)),
    ]),

    # `flatten_scopes` decides which braces are load-bearing, and it decides
    # it with a regex over raw text.
    'cdecl': ('tests/pir/test_flatten_scopes.py', [
        ('brace initialization not seen as a declaration',
         sub(Path('src/tensorforge/backend/pir/passes.py'),
             r"\w+_t)\s+(\w+)\s*[=;\[{,]')",
             r"\w+_t)\s+(\w+)\s*[=;\[,]')", 1)),
        ('a second declarator not seen',
         sub(Path('src/tensorforge/backend/pir/passes.py'),
             r"\w+_t)\s+(\w+)\s*[=;\[{,]')",
             r"\w+_t)\s+(\w+)\s*[=;\[{]')", 1)),
        ('every region spliced regardless',
         sub(Path('src/tensorforge/backend/pir/passes.py'),
             '                and not _declares(s.regions[0].body)):',
             '                and True):', 1)),
    ]),

    # An elementwise operation as one typed statement, spelled per target.
    'math': ('tests/pir/test_math_op.py', [
        ('a misspelt function in one library',
         sub(LEXIC, "(Operation.LOG1P, 'log1p')",
             "(Operation.LOG1P, 'logp1')", 1)),
        ('a minimum that is another function of a NaN in one library',
         sub(SYCL_LEXIC, "Operation.MIN: 'sycl::fmin(",
             "Operation.MIN: 'sycl::min(", 1)),
        ('an integer through the floating-point function',
         sub(LEXIC, '    if fptype in _INTEGERS:\n', '    if False:\n', 1)),
        ('the absolute value of an unsigned integer asked of `abs`',
         sub(LEXIC, '    if op == Operation.ABS and fptype in _UNSIGNED:\n',
             '    if False:\n', 1)),
        ('spelled for another type than the result',
         sub(EMIT, 'return lex.get_operation(fn, s.target[0].type.base, *args,',
             'return lex.get_operation(fn, Datatype.F64, *args,', 1)),
        ('the operation left off the statement',
         sub(BUILD, "self._emit_op(Op.MATH, (v,), args, attrs=(('fn', fn),))",
             "self._emit_op(Op.MATH, (v,), args)", 1)),
        ('two operations on one operand taken for one value',
         sub(BUILD, 'key = _cons_key(Op.MATH, type_, args, fn)',
             'key = _cons_key(Op.MATH, type_, args)', 1)),
    ]),

    # Which register arrays raw text names, to the pressure: the words of the
    # text outside its comments.
    'rawnames': ('tests/pir/test_pressure_offsets.py::'
                 'test_raw_text_names_an_array_by_its_whole_name', [
        ('a name found inside a longer word',
         sub(PASSES, '                if name in words:',
             '                if name in code:', 1)),
        ('a comment naming an array',
         sub(PASSES,
             r"            code = re.sub(r'//[^\n]*|/\*.*?\*/', '', st.text, flags=re.S)",
             '            code = st.text', 1)),
        ('a word of letters only',
         sub(PASSES, r"_WORDS = re.compile(r'\w+')",
             r"_WORDS = re.compile(r'[A-Za-z_]+')", 1)),
    ]),

    # What a multiplication's register image holds outside its rows, said
    # to the passes, which keep it true, and gone before the emitter.
    'promises': ('tests/pir/test_promised_zeros.py tests/pir/test_forward.py '
                 'tests/pir/test_flow.py -n 4', [
        ('no promise behind a multiplication',
         sub(MLB, '    promise = self._promised_zeros(compute)\n',
             '    promise = None\n', 1)),
        ('a promise over the rows the multiplication computed',
         sub(PROMISE, "            past = writer.op('ge', BOOL, lane, valid, hint='o')\n",
             '            past = None\n', 1)),
        ('a promise left to the emitter',
         sub(PIPE, "    pm.add(Rewrite('promises', drop_promises, preserves=('flat',)))\n",
             '', 1)),
        ('a promise taken for a write nobody can place',
         sub(FLOW, '        elif s.op in (Op.STORE, Op.MARK) and len(s.accesses) == 1:\n',
             '        elif s.op == Op.STORE and len(s.accesses) == 1:\n', 1)),
        ('a promise taken for a store that puts the zero there itself',
         sub(FLOW, '        if s.op == Op.MARK:\n'
                   '            # A promise of a zero: the stores ahead put it there.\n'
                   '            read = written\n', '', 1)),
        ('the lanes a promise speaks of taken for unread',
         sub(DEMAND, '                    out |= m\n                    continue\n',
             '                    continue\n', 1)),
        ('a store dropped though a zero promised of it is read',
         sub(FORWARD, '                        left.append(r)\n', '', 1)),
        ('a store kept for the promise that speaks of it',
         sub(FORWARD, '                if x.op == Op.MARK:\n'
                      '                    if r not in asked:\n'
                      '                        asked.add(r)\n'
                      '                        left.append(r)\n'
                      '                elif id(x) not in taken:\n',
             '                if id(x) not in taken:\n', 1)),
        ('a promise left behind by the store it speaks of',
         sub(FORWARD, '                      dead | _said_of(self.flow, dead))\n',
             '                      dead)\n', 1)),
        ('a promise left behind where only the stores are looked at',
         sub(FORWARD, '    body = _strip(body, dead | _said_of(flow, dead))\n',
             '    body = _strip(body, dead)\n', 1)),
    ]),

    # Which lanes of a value anything reads, and the loads taken where the
    # lanes they would get wrong are none of those.
    'demand': ('tests/pir/test_demand.py', [
        ('a broadcast taken to read the lane it gives',
         sub(DEMAND, '     lambda block, sub, lane: (block, lambda p: lane * sub + p % sub)),',
             '     lambda block, sub, lane: (block, lambda p: p)),', 1)),
        ('the operand an FMA adds taken for the one it moves',
         sub(DEMAND, "    (re.compile(r'tensorforge::fmac?dpp(4|8|16)<\\s*(\\d+)\\s*>$'), 1, False,",
             "    (re.compile(r'tensorforge::fmac?dpp(4|8|16)<\\s*(\\d+)\\s*>$'), 2, False,", 1)),
        ('the lanes a broadcast is read in not handed on',
         sub(DEMAND, '            wanted = self.lanes(u.target[0], env, depth + 1)\n',
             '            wanted = 0\n', 1)),
        ('a call it does not know taken to read no lane',
         sub(DEMAND, '        if known is None:\n            return self.flow.full\n',
             '        if known is None:\n            return 0\n', 1)),
        ('a text it does not know taken to read no lane',
         sub(DEMAND, '                    if known is None:\n                        return full\n',
             '                    if known is None:\n                        continue\n', 1)),
        ('a value stored to memory read in no lane',
         sub(DEMAND, '                out |= flow.insts[n].mask\n',
             '                pass\n', 1, within='Demand._stored')),
        ('a register an access nothing can place reads taken for one read back',
         sub(DEMAND, '                    # Anything but a load back: an access the flow cannot\n'
                     '                    # place, which reads every element it may reach.\n'
                     '                    return full\n', '                    continue\n', 1)),
        ('a register read back taken to read nothing',
         sub(DEMAND, "                out |= self.lanes(x.target[0], flow.insts[r].env(),\n"
                     "                                  depth + 1) & m\n",
             "                pass\n", 1)),
        ('the multiplicand of an FMA taken to read no lane',
         sub(DEMAND, '            return self._accumulated(u, env, depth)\n'
                     '        if len(u.args) <= operand or u.args[operand] is not v:\n',
             '            return 0\n'
             '        if len(u.args) <= operand or u.args[operand] is not v:\n', 1)),
        ('any call on an accumulator taken for an FMA that adds into it',
         sub(DEMAND, '        known = lane_map(u.attr(\'callee\'))\n'
                     '        return (known is not None and not known[1] and len(u.args) == 3\n',
             '        return True\n'
             '        return (known is not None and not known[1] and len(u.args) == 3\n', 1)),
        ('the lanes a predicate leaves out taken for unread unasked',
         sub(FORWARD, '        if s.predicate is None:\n            return True\n        execs = flow.executions(s)\n',
             '        return True\n        execs = flow.executions(s)\n', 1)),
        ('no lane of a load taken to be read',
         sub(FORWARD, '        return self.demand.lanes(s.target[0], self.flow.insts[n].env())\n',
             '        return 0\n', 1)),
    ]),

    # A store of a number nothing reads, taken behind the work it stands in.
    'sink': ('tests/pir/test_sink.py', [
        ('a store of a value taken for a number',
         sub(SINK, '            return v.id in self.consts\n',
             '            return True\n', 1)),
        ('a number something reads taken down',
         sub(SINK, '                if (self.flow.readers.get(n) or n in self.flow.escaped\n',
             '                if (n in self.flow.escaped\n', 1)),
        ('the stores going down out of their order',
         sub(SINK, '                going.append((s, cells))\n',
             '                going.insert(0, (s, cells))\n', 1)),
        ('an element both touch not asked',
         sub(SINK, '        return any(mine & cells for _, cells in going)\n',
             '        return False\n', 1)),
        ('a barrier passed',
         sub(SINK, '            if x.op == Op.BARRIER or x.effect & Effect.BARRIER:\n',
             '            if False:\n', 1)),
        ('a yield passed',
         sub(SINK, '        if s.op == Op.YIELD:\n', '        if False:\n', 1)),
        ('an exit passed',
         sub(SINK, '            if x.op == Op.EXIT:\n', '            if False:\n', 1)),
        ('text of an effect the IR does not say passed',
         sub(SINK, '            if (x.effect & Effect.UNKNOWN and not x.accesses\n',
             '            if (False\n', 1)),
        ('an access the flow could not place passed',
         sub(SINK, '            if id(x) in flow.opaque and any(\n',
             '            if False and any(\n', 1)),
        ('the pass not run',
         sub(PIPE, '        pm.add(SinkNumbers(forward._threads, forward._arena,\n'
                   '                           report=forward._report))\n', '', 1)),
    ]),

    # The matrix op (`Op.MATRIX_MAC`) on NVIDIA's engines: what it states,
    # the inline PTX the registry writes it as, and the figures read off it.
    'matrixnv': ('tests/pir/test_matrix_mac.py', [
        ('the instruction named with D and A swapped',
         sub(ENGINES, "    return (f'mma.sync.aligned.m{m}n{n}k{k}.row.col.{_PTX_TYPES[d]}.'\n"
                      "            f'{_PTX_TYPES[a]}.{_PTX_TYPES[b]}.{_PTX_TYPES[c]}')\n",
             "    return (f'mma.sync.aligned.m{m}n{n}k{k}.row.col.{_PTX_TYPES[a]}.'\n"
             "            f'{_PTX_TYPES[d]}.{_PTX_TYPES[b]}.{_PTX_TYPES[c]}')\n", 1)),
        ('C written as an output alone',
         sub(ENGINES, "    operands = ([(f'+{acc}', v) for v in c] + [(reg, v) for v in a]\n",
             "    operands = ([(f'={acc}', v) for v in c] + [(reg, v) for v in a]\n", 1)),
        ('D numbered from A',
         sub(ENGINES, '    d = group(len(c), 0)\n', '    d = group(len(c), len(a))\n', 1,
             within='_lower_mma_sync')),
        ('FP64 operands in 32-bit registers',
         sub(ENGINES, "    acc, reg = ('d', 'd') if wide else ('f', 'r')\n",
             "    acc, reg = ('d', 'r') if wide else ('f', 'r')\n", 1)),
        ('an FP64 instruction one issue on sm_100',
         sub(EMIT, '        return max(1, (m * n * k) // (8 * 8 * 4))\n',
             '        return 1\n', 1)),
        ('sm_90 counting DMMA as eight',
         sub(EMIT, "        if (hw is None or getattr(hw, 'family', None) != 'nvidia'\n"
                   "                or (hw.sm_level() or 0) < 100):\n",
             "        if (hw is None or getattr(hw, 'family', None) != 'nvidia'\n"
             "                or (hw.sm_level() or 0) < 90):\n", 1)),
        ('the matrix op no work',
         sub(EMIT, '            if op == Op.MATRIX_MAC and engines.matrix_engine(s).work:\n',
             '            if False:\n', 1)),
        ('the issues past the first left out of the code',
         sub(EMIT, '        if op == Op.MATRIX_MAC:\n'
                   '            self._record_code_units(self._issues(s) - 1)\n',
             '        if False:\n'
             '            self._record_code_units(self._issues(s) - 1)\n', 1)),
        ('the issue category lost',
         sub(ENGINES, "def _matrix(s: Stmt) -> str:\n    return 'matrix'\n",
             "def _matrix(s: Stmt) -> str:\n    return 'other'\n", 1)),
        ('C not declared as read and written',
         sub(BUILD, '            accesses = tuple(Access(Effect.READ | Effect.WRITE,\n'
                    '                                    MemSpace.REGISTER, base=w) for w in c)\n',
             '            accesses = ()\n', 1)),
        ('the accumulators left unpinned',
         sub(BUILD, "                self._require_addressable(w, 'matrix.mac')\n"
                    '                self.pin(w)\n',
             "                self._require_addressable(w, 'matrix.mac')\n", 1)),
        ('the op made movable',
         sub(BUILD, '        movable = engines.movable_of(Op.MATRIX_MAC, attrs)\n',
             '        movable = True\n', 1)),
        ('the term left off the op',
         sub(BUILD, '        if term is not None:\n'
                    "            attrs += (('term', tuple(term)),)\n",
             '        if False:\n'
             "            attrs += (('term', tuple(term)),)\n", 1)),
        ('the collective left off the op',
         sub(BUILD, '        if found.collective is not None:\n'
                    "            attrs += (('collective', found.collective),)\n",
             '        if False:\n'
             "            attrs += (('collective', found.collective),)\n", 1)),
        ('the op checked by its slots alone',
         sub(ENGINES, '    if spec.check is not None:\n        diag.extend(spec.check(s))\n',
             '    if False:\n        diag.extend(spec.check(s))\n', 1)),
        ('written in place and declared as writing nothing',
         sub(ENGINES, "    if op == Op.MATRIX_MAC and dict(attrs).get('in_place'):\n"
                      '        return Effect.WRITE\n',
             "    if op == Op.MATRIX_MAC and dict(attrs).get('in_place'):\n"
             '        return Effect.NONE\n', 1)),
        ('the layouts of A and D swapped',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            self._layouts = (a_fragment_bits(self), None,\n'
             '                             d_fragment_bits(self))\n',
             '            self._layouts = (d_fragment_bits(self), None,\n'
             '                             a_fragment_bits(self))\n', 1)),
        ('TF32 issued as DMMA',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "_ENGINES = {MMAMode.TF32: ('mma_sync', (Datatype.TF32, Datatype.TF32,\n",
             "_ENGINES = {MMAMode.TF32: ('dmma', (Datatype.TF32, Datatype.TF32,\n", 1)),
    ]),

    # AMD's MFMA on the matrix op: D declared as the emitter declares a
    # value, the builtin's operands and modifiers, the category priced by
    # shape, and the wait a DPP block owes the instruction.
    'matrixamd': ('tests/pir/test_matrix_mac.py', [
        ('the modifiers out of order',
         sub(ENGINES, "MFMA_MODIFIERS = ('cbsz', 'abid', 'blgp')\n",
             "MFMA_MODIFIERS = ('abid', 'cbsz', 'blgp')\n", 1)),
        ('the operands out of order',
         sub(ENGINES, '    args = [env.name(v) for v in (*a, *b, *c)]\n',
             '    args = [env.name(v) for v in (*b, *a, *c)]\n', 1)),
        ('D declared in a type of its own',
         sub(EMIT, '                self.declare(s.target[0], lowered.result, s)\n',
             "                w(f'auto {self.name(s.target[0])} = {lowered.result};')\n", 1)),
        ('D left undeclared',
         sub(EMIT, '            if lowered.result is not None:\n',
             '            if False:\n', 1)),
        ('the category without the shape',
         sub(ENGINES, "        return f'mfma.{instruction[len(\"mfma_\"):]}'\n",
             "        return 'mfma'\n", 1)),
        ('an MFMA no work',
         sub(ENGINES, "    MatrixEngine('mfma', Participants.WAVE, True, _mfma_pipe, _lower_mfma,\n",
             "    MatrixEngine('mfma', Participants.WAVE, False, _mfma_pipe, _lower_mfma,\n", 1)),
        ('D inlined into its reader',
         sub(BUILD, "                      attrs=attrs + ((('no_inline', True),) if materialize\n"
                    '                                     else ()))\n',
             '                      attrs=attrs)\n', 1)),
        ('an MFMA declared impure',
         sub(BUILD, '        self._emit_op(Op.MATRIX_MAC, (v,), a + b + c, pure=True,\n',
             '        self._emit_op(Op.MATRIX_MAC, (v,), a + b + c, pure=False,\n', 1)),
        ('D uniform where its fragments are not',
         sub(BUILD, '        v = self.value(result, hint=hint, uniform=_join(a + b + c),\n',
             '        v = self.value(result, hint=hint, uniform=Uniformity.GRID,\n', 1)),
        ('the instruction left off the op',
         sub(BUILD, '        if instruction is not None:\n'
                    "            attrs += (('instruction', instruction),)\n",
             '        if False:\n'
             "            attrs += (('instruction', instruction),)\n", 1)),
        ('the vendor\'s layouts left off',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/catalog.py'), '                layouts=vendor_layouts(self), term=term, plan=plan)\n',
             '                layouts=None, term=term, plan=plan)\n', 1)),
        ('the emulator\'s layout taken for the vendor\'s',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/catalog.py'), '    stated = (Provenance.MEASURED, Provenance.DOCUMENTED, Provenance.FORMULA)\n',
             '    stated = (Provenance.MEASURED, Provenance.DOCUMENTED,\n'
             '              Provenance.FORMULA, Provenance.EMULATOR)\n', 1)),
        ('the emulated operands taken as D\'s type',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/catalog.py'), '        types = (self.a.dtype, self.b.dtype, self.d.dtype, self.d.dtype)\n',
             '        types = (self.d.dtype, self.d.dtype, self.d.dtype, self.d.dtype)\n', 1)),
        ('a kernel of MFMAs not waiting behind its blocks',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/dpp_block.py'), '            if (stmt.op == Op.MATRIX_MAC\n'
                  '                    and stmt.attr(\'engine\') == HAZARD.then):\n',
             '            if False:\n', 1)),
        ('any matrix op taken for an MFMA',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/dpp_block.py'), '            if (stmt.op == Op.MATRIX_MAC\n'
                  '                    and stmt.attr(\'engine\') == HAZARD.then):\n',
             '            if stmt.op == Op.MATRIX_MAC:\n', 1)),
        ('the wait behind a block one state short',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/dpp_block.py'), "HAZARD = Hazard(then='mfma', states=2)\n",
             "HAZARD = Hazard(then='mfma', states=1)\n", 1)),
        ('raw text spelling an MFMA not read',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/dpp_block.py'), "            if any(_MATRIX.search(text) for text in (stmt.attr('asm') or '',\n"
                  "                                                     stmt.text or '')):\n",
             '            if False:\n', 1)),
    ]),

    # Intel's DPAS on the matrix op: the SPMD call over the sub-group, the
    # explicit vector's written into the assignment to its accumulator, and
    # the figures it was counted under.
    'matrixintel': ('tests/pir/test_matrix_mac.py', [
        ('the sub-group left out of the SPMD call',
         sub(ENGINES, '    args = [group] + [env.name(v) for v in (*a, *b, *c)]\n',
             '    args = [env.name(v) for v in (*a, *b, *c)]\n', 1)),
        ('XMX\'s operands in the op\'s order',
         sub(ENGINES, '    args = [env.name(v) for v in (*c, *b, *a)]\n',
             '    args = [env.name(v) for v in (*a, *b, *c)]\n', 1)),
        ('the systolic depth read off another modifier',
         sub(ENGINES, "    depth = dict(s.attr('modifiers', ())).get('depth')\n",
             "    depth = dict(s.attr('modifiers', ())).get('repeat')\n", 1)),
        ('the element of A for the accumulator\'s',
         sub(ENGINES, "                          f'{types[3].ctype()}>({\", \".join(args)})')\n",
             "                          f'{types[0].ctype()}>({\", \".join(args)})')\n", 1)),
        ('the explicit vector\'s DPAS in a variable of its own',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel.py'), '                        layout=join_layout((acc, bf, af)), materialize=False,\n',
             '                        layout=join_layout((acc, bf, af)), materialize=True,\n', 1)),
        ('M and N swapped in the explicit vector\'s shape',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel.py'), "                        'dpas_esimd', (atom.m, atom.n, atom.k),\n",
             "                        'dpas_esimd', (atom.n, atom.m, atom.k),\n", 1)),
        ('DPAS counted as matrix work',
         sub(ENGINES, "    MatrixEngine('dpas_spmd', Participants.WAVE, False, _other,\n",
             "    MatrixEngine('dpas_spmd', Participants.WAVE, True, _other,\n", 1)),
        ('DPAS under the matrix category',
         sub(ENGINES, "def _other(s: Stmt) -> str:\n    return 'other'\n",
             "def _other(s: Stmt) -> str:\n    return 'matrix'\n", 1)),
        ('the explicit vector\'s DPAS a collective of the wave',
         sub(ENGINES, "    MatrixEngine('dpas_esimd', None, False, _other, _lower_dpas_esimd,\n",
             "    MatrixEngine('dpas_esimd', Participants.WAVE, False, _other,\n"
             '                 _lower_dpas_esimd,\n', 1)),
        ('the SPMD product\'s term left off',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel_spmd.py'), '        term=term, plan=plan)\n', '        term=None, plan=plan)\n', 1)),
        ('the measured layouts left off',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/intel_spmd.py'), '        layouts=(a_fragment_bits(), b_fragment_bits(), d_fragment_bits()),\n',
             '        layouts=None,\n', 1)),
        ('a matrix op not ending a run',
         sub(BLOCKS, '                                  Op.SET_PRIORITY, Op.REGISTER_BUDGET,\n'
                     '                                  Op.MATRIX_MAC):\n',
             '                                  Op.SET_PRIORITY, Op.REGISTER_BUDGET):\n', 1)),
    ]),

    # An `if` whose first arm writes nothing: the writer leaves that arm out,
    # its head with it, and the second is written under the negated
    # condition rather than as an `else` of nothing (`Emitter._emit_if`).
    'emitarms': ('tests/pir/test_emit_empty_arm.py', [
        ('the second arm an else of nothing',
         sub(EMIT, "            other = (w.If(f'!({cond})') if getattr(then, 'elided', False)\n",
             "            other = (w.If(f'!({cond})') if False\n", 1)),
        ('the second arm under the condition itself',
         sub(EMIT, "            other = (w.If(f'!({cond})') if getattr(then, 'elided', False)\n",
             "            other = (w.If(cond) if getattr(then, 'elided', False)\n", 1)),
        ('a block not saying it was left out',
         sub(Path('src/tensorforge/backend/writer.py'),
             "    self.elided = self.writer.speculateClear('}' + self.foot)\n",
             "    self.writer.speculateClear('}' + self.foot)\n", 1)),
    ]),

    # A sum's numbers made ones its instructions hold: the factor its numbers share and the runs it is cut into, what a
    # sum is and what ends it, what a scaled one costs, what stands in its place, which target holds which number, and
    # that the pass runs over the batch loop's body.
    'immediates': ('tests/pir/test_immediates.py -n 4', [
        ("a number given back to a part in a billion",
         sub(IMMEDIATES, "SLACK = 2.0 ** -50\n", "SLACK = 2.0 ** -30\n", 1)),
        ("a number given back to the slack of the sum's largest",
         sub(IMMEDIATES, " > SLACK * abs(n)\n", " > SLACK * abs(numbers[at])\n", 1)),
        ("the quotient of a number and the smallest double taken",
         sub(IMMEDIATES, "        if abs(n) > LARGEST * abs(pivot):\n            return None\n", "", 1)),
        ("integers the instruction does not hold taken",
         sub(IMMEDIATES, "        return got if got and all(map(holds, got.integers)) else None\n",
             "        return got\n", 1)),
        ("a run cut ahead of its longest",
         sub(IMMEDIATES, "                    low, got = half, part\n",
             "                    got = part\n                    break\n", 1)),
        ("the quotient of two runs' factors upside down",
         sub(IMMEDIATES, "        links = [a.factor / b.factor for", "        links = [b.factor / a.factor for", 1)),
        ("the first run's factor at the sum's end",
         sub(IMMEDIATES, "        factor = found[-1].factor\n", "        factor = found[0].factor\n", 1)),
        ("a sum scaled whatever it costs",
         sub(IMMEDIATES, "        if before - after <= SPARED * added:\n            return\n", "", 1)),
        ("the factor's own statement not counted",
         sub(IMMEDIATES, "        added = len(links) + (total is None)\n", "        added = len(links)\n", 1)),
        ("the statement between two runs not counted",
         sub(IMMEDIATES, "        added = len(links) + (total is None)\n", "        added = int(total is None)\n", 1)),
        ("a statement under a guard of its own taken for a link",
         sub(IMMEDIATES, "s.pure and s.predicate is None\n", "s.pure\n", 1)),
        ("a sum of vectors scaled",
         sub(IMMEDIATES, "                and isinstance(s.target[0].type, ScalarType)\n"
                         "                and not s.target[0].type.is_vector)\n",
             "                and isinstance(s.target[0].type, ScalarType))\n", 1)),
        ("a value written in place read where the sum ends",
         sub(IMMEDIATES, "        if isinstance(base, Value) and base.id in self.written:\n", "        if False:\n", 1)),
        ("a link read elsewhere kept in the sum",
         sub(IMMEDIATES, "            if (base in chains and self.reads[base] == 1\n",
             "            if (base in chains\n", 1)),
        ("a link that text names kept in the sum",
         sub(IMMEDIATES, "\n                    and not terms[base].stmt.attr('escapes')):\n", "):\n", 1)),
        ("a sum read twice taken into one of the additions",
         sub(IMMEDIATES, "\n                    and self.reads[last.target[0].id] == 1):\n", "):\n", 1)),
        ("a product of the sum taken for its addition",
         sub(IMMEDIATES, "                        and (total.op != 'add' or id(total) in plan\n",
             "                        and (id(total) in plan\n", 1)),
        ("an addition taking the factors of both its sums",
         sub(IMMEDIATES, "(total.op != 'add' or id(total) in plan\n", "(total.op != 'add'\n", 1)),
        ("a product said to be a fused operation",
         sub(IMMEDIATES, "        drop = {'fused'} if op == 'mul' else set()\n", "        drop = set()\n", 1)),
        ("the addition's operation not said to be fused",
         sub(IMMEDIATES, "            fused = (('fused', True),) if last.attr('fused') else ()\n",
             "            fused = ()\n", 1)),
        ("two statements of one name in the text",
         sub(IMMEDIATES, "        if target is not s.target[0]:\n            drop.add('escapes')\n", "", 1)),
        ("the numbers of before left in the body",
         sub(IMMEDIATES, "    return dce(out)\n", "    return out\n", 1)),
        ("the sums of a loop's body left",
         sub(IMMEDIATES, "                    replace(r, body=self.list(tuple(r.body)))\n", "                    r\n", 1)),
        ("every double held by a DFMA",
         sub(TARGET, "        return bits % 2 ** 32 == 0\n", "        return True\n", 1)),
        ("a double's upper half held by gfx908's instruction",
         sub(TARGET, "        if level is not None and level < 0x90a:\n",
             "        if level is not None and level < 0x908:\n", 1)),
        ("a number held by Intel's instruction",
         sub(TARGET, "        if self.hw.vendor not in ('nvidia', 'amd'):\n            return False\n", "", 1)),
        ("the sums scaled on every vendor unasked",
         sub(TARGET, "    short_literals: bool = False\n", "    short_literals: bool = True\n", 1)),
        ("the pass left out of the pipeline",
         sub(PIPE, "    if numbers is not None:\n        pm.add(numbers)\n", "", 1)),
        ("the pass not handed to the batch loop's body",
         sub(ABSTR, "                        numbers=numbers, handed_on=handed_on,\n",
             "                        handed_on=handed_on,\n", 1)),
    ]),

    # Reads of a register written in place are never shared, merged or hoisted across the write: the builder's keys
    # carry a written value's writes so far, a read shared from ahead of a loop that writes it is refused where the
    # loop closes, a discarded attempt leaves both as they were; `cse` keys by the same writes, `licm` and
    # `converge_crosslane` leave a read of what their region writes where it stands.
    'cseguard': ('tests/pir/test_pir_cse_guard.py -n 4', [
        ("a written value keyed by its id alone",
         sub(BUILD, "        if key is None or not self._version:\n            return key\n",
             "        if True:\n            return key\n", 1)),
        ("a write in place not counted where it is emitted",
         sub(BUILD, "        self._stack[-1].body.append(stmt)\n        self._wrote(stmt)\n",
             "        self._stack[-1].body.append(stmt)\n", 1)),
        ("a shared result written in place since shared again",
         sub(BUILD, "                if hit[0].id in self._version:\n                    return None\n", "", 1)),
        ("a loop that writes behind a read shared from ahead of it closed",
         sub(BUILD, "                if self._version.get(vid, 0) != then:\n", "                if False:\n", 1)),
        ("a raw block's loop taken for a block that runs once",
         sub(BUILD, "        self.builder.push(kind='rawblock', loop=_LOOP_HEAD.match(\n"
                    "            self.text.lstrip()) is not None)\n",
             "        self.builder.push(kind='rawblock')\n", 1)),
        ("a discarded attempt's writes kept",
         sub(BUILD, "            self._version, seq = writes\n", "            _, seq = writes\n", 1)),
        ("a discarded attempt's reads held against the loop around it",
         sub(BUILD, "                    open_.carried = [r for r in open_.carried if r[0] <= seq]\n",
             "                    pass\n", 1)),
        ("a loop's close checked while an exception is on its way out",
         sub(BUILD, "        region = self.builder.pop(check=exc_type is None)\n        if exc_type is not None:\n"
                    "            return False\n        # Same argument on the way out",
             "        region = self.builder.pop()\n        if exc_type is not None:\n"
             "            return False\n        # Same argument on the way out", 1)),
        ("cse keying by ids alone",
         sub(PASSES, "            stamp = (tuple((v.id, versions[v.id]) for v in s.operands()\n"
                     "                           if v.id in versions) if versions else ())\n",
             "            stamp = ()\n", 1)),
        ("cse not counting a statement's own writes",
         sub(PASSES, "        out.append(s)\n        if s.accesses:\n            _bump(versions, _written(s.accesses))\n",
             "        out.append(s)\n", 1)),
        ("cse not counting the writes of a region behind it",
         sub(PASSES, "            out.append(t)\n            _bump(versions, written)\n",
             "            out.append(t)\n", 1)),
        ("cse reading a loop's body as written only behind its writes",
         sub(PASSES, "            if written and _repeats(s):\n                inside = dict(versions)\n"
                     "                _bump(inside, written)\n", "", 1)),
        ("cse taking a raw loop for a block that runs once",
         sub(PASSES, "    return s.op == Op.RAWBLOCK and re.match(\n", "    return False and re.match(\n", 1)),
        ("licm hoisting a read of what the loop writes",
         sub(PASSES, "    defined_inside = set(bound) | written\n", "    defined_inside = set(bound)\n", 1)),
        ("licm hoisting a result the loop writes in place",
         sub(PASSES, "        if invariant and any(t.id in written for t in s.target):\n", "        if False:\n", 1)),
        ("a cross-lane read of what its guard wrote taken out of the guard",
         sub(PASSES, "                and not any(v.id in written for v in s.operands())):\n",
             "                and True):\n", 1)),
    ]),

    # Every test of the file but the one that generates the corpus, whose
    # defects the others see as well.
    'unreadnames': ('tests/pir/test_unread_names.py -n 4 --deselect '
                    'tests/pir/test_unread_names.py::'
                    'test_the_hosts_compiler_finds_no_unread_name', [
        ("every declaration written",
         sub(EMIT, "        if id(s) in self._unread:\n", "        if False:\n", 1)),
        ("nobody asked what is unread",
         sub(EMIT, "        if whole:\n            self._unread, outside = unread(",
             "        if False:\n            self._unread, outside = unread(", 1)),
        ("an array nobody touches written",
         sub(PASSES, "    if s.op == Op.ALLOC or s.op == Op.DECLARE:\n        return True\n",
             "    if s.op == Op.ALLOC or s.op == Op.DECLARE:\n        return False\n", 1)),
        ("a declaration under a condition left out",
         sub(PASSES, "    if len(s.target) != 1 or s.regions or s.predicate is not None:\n",
             "    if len(s.target) != 1 or s.regions:\n", 1)),
        ("what has an effect left out",
         sub(PASSES, "            and not s.has_side_effects and not s.attr('crosslane'))\n",
             "            and not s.attr('crosslane'))\n", 1)),
        ("what the lanes do together left out",
         sub(PASSES, "            and not s.has_side_effects and not s.attr('crosslane'))\n",
             "            and not s.has_side_effects)\n", 1)),
        ("a call taken for a value",
         sub(PASSES, "_NAMING = Op.ARITH | {Op.MATH, ", "_NAMING = Op.ARITH | {Op.CALL, Op.MATH, ", 1)),
        ("a load taken for a value",
         sub(PASSES, "_NAMING = Op.ARITH | {Op.MATH, ", "_NAMING = Op.ARITH | {Op.LOAD, Op.MATH, ", 1)),
        ("raw text that reads nothing",
         sub(PASSES, "    if s.text:\n        yield s.text\n    for x in s.args:\n", "    for x in s.args:\n", 1)),
        ("a comment that reads",
         sub(PASSES, "                                          and (not s.text or is_comment(s))):\n",
             "                                          and not s.text):\n", 1)),
        ("a mark that reads",
         sub(PASSES, "            elif s.op != Op.MARK and not (s.op == Op.RAWSTMT\n",
             "            elif not (s.op == Op.RAWSTMT\n", 1)),
        ("a symbol that reads nothing",
         sub(PASSES, "        if not isinstance(x, Value):\n            yield from _spelled(x)\n",
             "        if False:\n            yield from _spelled(x)\n", 1)),
        ("a symbol without its name",
         sub(PASSES, "    elif isinstance(getattr(x, 'name', None), str):\n        yield x.name\n", "", 1)),
        ("an attribute that reads nothing",
         sub(PASSES, "        if not isinstance(x, _NAMELESS) and key not in _UNWRITTEN:\n", "        if False:\n", 1)),
        ("a tuple that holds nothing",
         sub(PASSES, "            if not isinstance(part, _NAMELESS):\n                yield from _spelled(part)\n",
             "            pass\n", 1)),
        ("the element ahead read by the loop that names it",
         sub(PASSES, "_UNWRITTEN = frozenset(('next', 'first', 'identity'))\n", "_UNWRITTEN = frozenset(('first', 'identity'))\n", 1)),
        ("what an unread name reads taken for read",
         sub(PASSES, "                        (v.id, around))\n            elif ",
             "                        (v.id, around))\n                work.append((s, around))\n            elif ", 1)),
        ("an operand that reads nothing",
         sub(PASSES, "            read(v.id)\n        for x in _beside_operands(s):\n",
             "            pass\n        for x in _beside_operands(s):\n", 1)),
        ("a value in an attribute that is not read",
         sub(PASSES, "            if isinstance(x, Value):\n                read(x.id)\n",
             "            if isinstance(x, Value):\n                pass\n", 1)),
        ("a name known by its value alone",
         sub(PASSES, "                if s.op == Op.ALLOC or s.attr('escapes'):\n                    by_name", "                if False:\n                    by_name", 1)),
        ("a name taken for one it begins",
         sub(PASSES, "_WORD = re.compile(r'[A-Za-z_]\\w*')\n", "_WORD = re.compile(r'[A-Za-z_]+\\d?')\n", 1)),
        ("a name read in the other arm",
         sub(PASSES, "                            if around[:len(there)] == there]\n", "                            ]\n", 1)),
        ("a name read in its own region alone",
         sub(PASSES, "                            if around[:len(there)] == there]\n",
             "                            if around == there]\n", 1)),
        ("the other arm's name taken for one from here",
         sub(PASSES, "                    if not seen:\n                        outside.add(word)\n",
             "                    if word not in by_name:\n                        outside.add(word)\n", 1)),
        ("a text looked at in one region alone",
         sub(PASSES, "            elif (x, around) not in texts:\n                texts.add((x, around))\n",
             "            elif x not in texts:\n                texts.add(x)\n", 1)),
        ("the names of the kernel's tables always written",
         sub(GEN, "      if read is not None and symbol.name not in read:\n        continue\n", "", 1)),
        ("and never",
         sub(GEN, "      if read is not None and symbol.name not in read:\n        continue\n", "      continue\n", 1)),
        ("a body that says nothing taken for one that names nothing",
         sub(GEN, "            read = None if None in (read, outside) else read | outside\n",
             "            read = read | (outside or set())\n", 1)),
        ("a line for the head written behind the body",
         sub(WRITER, "    self.stream.seek(mark)\n    self.stream.truncate()\n", "    since = ''\n", 1)),
        ("what came since the mark dropped",
         sub(WRITER, "      self(line)\n    self.raw(since)\n", "      self(line)\n", 1)),
    ]),
}

#: A body near the register file is written in its own order, one for a group
#: of elements fenced.
GROUPS['textorder'] = (
    'tests/pir/test_text_order.py tests/nvidia/test_pin_loads.py '
    'tests/generators/test_lanes_rule.py'
    '::test_a_body_the_estimate_names_is_not_fenced', [
        ('a body named only where it is past the file',
         sub(ABSTR, '  return need >= budget / 4 - NAMES_MARGIN\n',
             '  return need >= budget / 4\n', 1)),
        ('every body named',
         sub(ABSTR, '  return need >= budget / 4 - NAMES_MARGIN\n',
             '  return True\n', 1)),
        ("a group's body named without its fences",
         sub(ABSTR, '  if grouped or getattr(context.get_user_options(), '
                    "'inline_pir_values',\n"
                    "                        True) != 'auto':\n",
             '  if getattr(context.get_user_options(), '
             "'inline_pir_values',\n"
             "             True) != 'auto':\n", 1)),
        ('the body of one element fenced by count as well',
         sub(ABSTR, '  if not grouped:\n    return 0\n', '', 1)),
        ("a group's body taken for one element's",
         sub(GEN, '                  self._element_group is not None, whole=True)\n',
             '                  False, whole=True)\n', 1)),
        ("a body's order left to what is written behind it",
         sub(ABSTR, '      context.names_values = False\n', '', 1)),
        ("ptxas's estimate asked of another compiler's body",
         sub(ABSTR, "  if str(hw.vendor).lower() != 'nvidia' or budget is "
                    'None:\n',
             '  if budget is None:\n', 1)),
        ('the estimate not heard by the emitter',
         sub(EMIT, "            or (inlines == 'auto'\n"
                   "                and getattr(self.context, 'names_values', "
                   'False)))\n',
             '            or False)\n', 1)),
        ('a named body built again pinned',
         sub(TUNING, '                or _names_by_estimate(builds[cand])):\n',
             '                ):\n', 1)),
        ('a body asked to be inlined taken for a named one',
         sub(TUNING, '            or result.context.get_user_options()'
                     ".inline_pir_values != 'auto'):\n",
             '            ):\n', 1)),
    ])

#: That a build is left out only where it would repeat the one before it, and
#: that no name tells of it.
GROUPS['buildsleftout'] = (
    'tests/pir/test_reread_over_budget.py tests/generators/test_generation_work.py -n 4', [
    ('the operation that asks for a load not told',
     sub(BUILD, "            attrs += [('asked_by', self._joined)]\n",
         '            pass\n', 1)),
    ('an address told of as a number that is kept to an operation',
     sub(BUILD, '        if (self._joined and space not in (MemSpace.REGISTER, '
                'MemSpace.NONE)\n'
                "                and getattr(type_, 'base', None) in "
                '_NUMBERS):\n',
         '        if (self._joined\n'
         '                and space not in (MemSpace.REGISTER, '
         'MemSpace.NONE)):\n', 1)),
    ('the loads of two operations kept apart by who asks for them',
     sub(PASSES, "_NO_KEY = frozenset(('transfer', 'unstored', 'asked_by')",
         "_NO_KEY = frozenset(('transfer', 'unstored')", 1)),
    ("a load that takes another operation's place not told",
     sub(PASSES, '                    and prev[3] != asked_by):\n',
         '                    and prev[3] != asked_by\n'
         '                    and _may_stand_in(prev[2], s)):\n', 1)),
    ('a build left out where an operand is handed on',
     sub(ABSTR, '    return (body is self._body and not self.handed_on\n',
         '    return (body is self._body\n', 1)),
    ('what an earlier build handed on held against a later one',
     sub(ABSTR, '      del self.handed_on[:]\n', '', 1)),
    ('a body taken for the one built behind it',
     sub(ABSTR, '    return (body is self._body and not self.handed_on\n',
         '    return (not self.handed_on\n', 1)),
    ('a window decided behind the writing of the body not asked for',
     sub(ABSTR, '            and self._decided == '
                'self._context.swizzle_decisions)\n', '            )\n', 1)),
    ('a build whose outcome is known made all the same',
     sub(ABSTR, '  if latest is not None and latest.repeats(body):\n',
         '  if False:\n', 1)),
    ('a build left out that takes no numbers',
     sub(ABSTR, '      self._names.skip(self._since, self._until)\n',
         '      pass\n', 1)),
    ("a build's numbers counted without its pipeline's",
     sub(ABSTR, '      self._body = finish(builder, body)\n'
                '      self._until = self._mark()\n',
         '      self._until = self._mark()\n'
         '      self._body = finish(builder, body)\n', 1)),
    ('the numbers of a writing a decision overtook counted as well',
     sub(ABSTR, '_deciding_swizzles(context, latest.begun(attempt), lanes),\n',
         'latest.begun(_deciding_swizzles(context, attempt, lanes)),\n', 1)),
    ("the shared memory objects' numbers left where they are",
     sub(WRITER, '        self.objects += until[1] - since[1]\n', '', 1)),
])

#: That one table of what was computed serves every scope of a body, and each
#: finds in it what a table of its own would hold.
GROUPS['onetable'] = (
    'tests/pir/test_pir_cse_guard.py tests/pir/test_lane_anchor.py -n 4', [
    ('what a scope computed left to the ones behind it',
     sub(PASSES, '    for key, known in reversed(added):\n',
         '    for key, known in ():\n', 1)),
    ('what a scope computed again lost behind it',
     sub(PASSES, '            available[key] = known\n',
         '            del available[key]\n', 1)),
    ('what the lane decides hidden where the loop itself has formed it',
     sub(PASSES, '                        and (at >= ahead or not ',
         '                        and (at > ahead or not ', 1)),
    ('what the lane decides hidden from the scope right ahead alone',
     sub(PASSES, '                        and (at >= ahead or not ',
         '                        and (at != ahead - 1 or not ', 1)),
    ('a loop in one that forms the lane given what is ahead of both',
     sub(PASSES, "            within = (depth + 1, s) if "
                 "s.attr('lane_anchor') else forming\n",
         "            within = (depth + 1, s) if s.attr('lane_anchor') "
         "else (0, None)\n", 1)),
])

#: A buffer bound where something first asks for it.
GROUPS['bindlate'] = ('tests/pir/test_bind_late.py', [
    ('bound where it is announced',
     sub(BUILD, '        self._late[name] = make\n',
         '        self._late[name] = make\n        self.bound_buffer(name)\n', 1)),
    ('each that asks binding its own',
     sub(BUILD, '            if name in scope.late:\n                return scope.late[name][0]\n',
         '            pass\n', 1)),
    ("an inner region's taken outside it",
     sub(BUILD, '        scope, at = self._stack[-1], len(self._stack[-1].body)\n',
         '        scope, at = self._stack[0], len(self._stack[-1].body)\n', 1)),
    ('one that a discarded attempt has bound',
     sub(BUILD, '        scope.late = {k: e for k, e in scope.late.items() if e[1] < mark}\n',
         '', 1)),
    ('every one forgotten with an attempt',
     sub(BUILD, '        scope.late = {k: e for k, e in scope.late.items() if e[1] < mark}\n',
         '        scope.late = {}\n', 1)),
    ('statements built apart that know of none',
     sub(BUILD, '        out._bound, out._late = self._bound, self._late\n',
         '        out._bound = self._bound\n', 1)),
])

#: A loop whose index picks what a trip does, written out.
GROUPS['picks'] = ('tests/pir/test_picks.py -n 4', [
    ('every loop of counted trips written out',
     sub(PICKS, '                if _picks(loop, seen.consts) and '
                'seen.trips(n)[0] is not None}\n',
         '                if seen.trips(n)[0] is not None}\n', 1)),
    ('a loop that has no trip left',
     sub(PICKS, 'and seen.trips(n)[0] is not None}\n',
         'and seen.trips(n)[0]}\n', 1)),
    ('what the lanes decide too taken for the index\'s alone',
     sub(PICKS, '              and all(x.id in follows or x.id in known\n'
                '                      if isinstance(x, Value) else '
                'isinstance(x, int)\n'
                '                      for x in s.args)\n', '', 1)),
    ('a loop inside that picks once the outer one is written out left',
     sub(PICKS, '        body = write_out(body, plan, scratch, '
                'dict(seen.consts), arms=True)\n',
         '        return write_out(body, plan, scratch, '
         'dict(seen.consts), arms=True)\n', 1)),
    ('a loop that carries a value left',
     sub(PICKS, 'explicit_simd=False, carried=True)',
         'explicit_simd=False, carried=False)', 1)),
    ('both arms left in a trip',
     sub(PICKS, 'dict(seen.consts), arms=True)', 'dict(seen.consts), '
                'arms=False)', 1)),
    ('the other arm taken',
     sub(REGISTER_BLOCKS, 'arm = s.regions[0 if asked else 1:][:1]',
         'arm = s.regions[1 if asked else 0:][:1]', 1)),
    ('a branch gone with what it says of itself',
     sub(REGISTER_BLOCKS, '        if s.op == Op.IF and not s.attrs:\n',
         '        if s.op == Op.IF:\n', 1)),
    ('what a branch gave not handed on behind it',
     sub(REGISTER_BLOCKS, '        if chosen:\n'
                          '            s = substitute((s,), chosen)[0]\n',
         '', 1)),
    ('what a branch gave not handed on to the next trip',
     sub(REGISTER_BLOCKS,
         '            carried = [chosen.get(y.id, y) if isinstance(y, Value) '
         'else y\n                       for y in carried]\n', '', 1)),
    ('the arms inside of a branch of the lanes left',
     sub(REGISTER_BLOCKS, '        if s.regions:\n'
                          '            s = replace(s, regions=tuple(\n',
         '        if False:\n'
         '            s = replace(s, regions=tuple(\n', 1)),
    ('a condition formed of two left',
     sub(REGISTER_BLOCKS, "'ge', 'and', 'or'})\n", "'ge'})\n", 1)),
    ('not equal taken for equal',
     sub(PASSES, "    'ne': lambda a, b: a != b,\n",
         "    'ne': lambda a, b: a == b,\n", 1)),
    ('the report without the loops',
     sub(PICKS, '        if report is not None:\n', '        if False:\n', 1)),
])

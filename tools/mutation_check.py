# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Do the guards actually catch anything?

Every check added here is only worth its runtime if it can fail.  A test that
passes because the property is trivially true, or because the test and the
code under test share a mistake, is worse than no test: it reads as coverage.

So each guard has a matching mutation --- the defect it exists to catch, put
in --- and this runs them all and reports which are caught.  The mutations
are defects this code can actually have, not invented ones:

* `fmacdpp4` emitted for gfx900, where the specializations are switched off
* `fmacdpp8` selected, which the runtime declares nowhere
* the MFMA tail recomputed, so two paths write the same columns
* the `LaneAxis` lane map with `stride` read as packing
* the broadcast layout with the right numbers in the wrong roles
* `0.0f` handed to a `T &` parameter of `transpose4x4b32`
* a shared buffer declared inside a body, outside the sized arena
* two buffers occupied together placed on the same bytes

Source files are edited in place and restored in a `finally`.  Run it on a
clean tree.

A `finally` does not survive SIGKILL, and a timeout is SIGKILL.  When that
happens the tree is left mutated, and the next thing anyone runs is usually
`pytest --snapshot-update`, which records the mutated generator's output as
the new baseline across dozens of files -- during a migration the only symptom
is a large diff, which there would be anyway.  So the mutated paths are also
written to a lock file, checked on startup and restored from git before
anything else runs.

A mutation can hang its tests instead of failing them -- the configuration
the tuner picked tuned again, a loop that no longer ends.  With
`TF_MUTANT_TIMEOUT` set, each mutation's tests run at most that many seconds
and are then stopped, their whole session with them (pytest-xdist's workers,
whatever a test started); such a run counts as caught, since it would hang CI
as well, but is reported as `caught (timed out)` and named apart in the
closing line.  Unset, the tests run as long as they take.

Before a group's mutations, its target runs once unmutated.  A target that
fails already -- a test red on this tree, a run that times out -- fails with
every mutation as well, and every one would be reported caught: nothing was
tested, and it reads exactly like a strong result.  Such a group is VOID:
none of its mutations is made or run, none counts as caught, the closing line
names it, and the run exits nonzero, as for a mutation missed.  The baseline
costs one full run of each target -- unmutated, `-x` stops at nothing -- and
there is no switch to skip it: a skipped baseline is where that false
confidence comes back.

    python3 tools/mutation_check.py            # all groups
    python3 tools/mutation_check.py layout     # one group
    TF_MUTANT_TIMEOUT=900 python3 tools/mutation_check.py delegation
"""

import ast
import functools
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

PKG = Path('src/tensorforge/backend/instructions/compute/primitives/amd')
CORE = Path('src/tensorforge/backend/pir/core.py')
BUILD = Path('src/tensorforge/backend/pir/build.py')
SYM = Path('src/tensorforge/backend/symbol.py')
HIP = Path('src/tensorforge/include/tensorforge_device/hip.h')
EMIT = Path('src/tensorforge/backend/pir/emit.py')
DPP_BLOCK = Path('src/tensorforge/backend/instructions/compute/primitives/amd/dpp_block.py')
BLOCKS = Path('src/tensorforge/backend/pir/block_reads.py')
SPMD_H = Path('src/tensorforge/include/tensorforge_device/sycl_spmd.h')
EBLOCKS = Path('src/tensorforge/backend/instructions/memory/element_blocks.py')
STORE = Path('src/tensorforge/backend/instructions/memory/store.py')
ABSTR = Path('src/tensorforge/backend/instructions/abstract_instruction.py')
EQUIV = Path('tools/access_equiv.py')
ALLOC = Path('src/tensorforge/backend/pir/allocate.py')
LAYOUT = Path('src/tensorforge/backend/pir/layout_check.py')
BARRIERS = Path('src/tensorforge/backend/pir/barriers.py')
ENGINES = Path('src/tensorforge/backend/pir/engines.py')
WRAP = Path('src/tensorforge/backend/pir/wrap.py')
AHEAD = Path('src/tensorforge/backend/pir/ahead.py')
PREFETCH = Path('src/tensorforge/backend/pir/prefetch.py')
MOVE = Path('src/tensorforge/backend/pir/move.py')
TRANSFERS = Path('src/tensorforge/backend/pir/transfers.py')
TARGET = Path('src/tensorforge/common/target.py')
LEXIC = Path('src/tensorforge/common/vm/lexic/lexic.py')
HIP_LEXIC = Path('src/tensorforge/common/vm/lexic/hip_lexic.py')
CUDA_LEXIC = Path('src/tensorforge/common/vm/lexic/cuda_lexic.py')
HIP_WAVE = Path('src/tensorforge/include/tensorforge_device/hip_wave.h')
SYCL_LEXIC = Path('src/tensorforge/common/vm/lexic/sycl_lexic.py')
LEGALIZE = Path('src/tensorforge/generators/legalize.py')
ORACLE = Path('src/tensorforge/reference/kernel_eval.py')
SHARDS = Path('src/tensorforge/backend/pir/shards.py')
LOAD = Path('src/tensorforge/backend/instructions/memory/load.py')
PASSES = Path('src/tensorforge/backend/pir/passes.py')
GEN = Path('src/tensorforge/generators/generator.py')
PVC_TABLE = Path('src/tensorforge/generators/pvc_table.py')
INTEL_SPMD = Path('src/tensorforge/backend/instructions/compute/primitives/intel_spmd.py')
KPARAMS = Path('src/tensorforge/generators/kernel_params.py')
OPTIONS = Path('src/tensorforge/common/options.py')
PACKING = Path('src/tensorforge/common/matrix/packing.py')
CEILING = Path('src/tensorforge/generators/ceiling.py')
PTR = Path('src/tensorforge/backend/instructions/ptr_manip.py')
EXPORT = Path('tools/seissol_export.py')
INTEROP = Path('src/tensorforge/interop.py')
ASYNCMEM = Path('src/tensorforge/backend/pir/asyncmem.py')
MLB = Path('src/tensorforge/backend/instructions/builders/multilinear_builder.py')
OPB = Path('src/tensorforge/backend/instructions/builders/operation_builder.py')
TRIPS = Path('src/tensorforge/backend/pir/trips.py')
ASYNCMEM = Path('src/tensorforge/backend/pir/asyncmem.py')
PIPE = Path('src/tensorforge/backend/pir/pipeline.py')
VALUES = Path('src/tensorforge/backend/pir/values.py')
ROWS = Path('src/tensorforge/backend/pir/rows.py')
STACKING = Path('src/tensorforge/generators/stacking.py')
ME_SECTION = Path('src/tensorforge/backend/instructions/compute/multi_element.py')
ME_GROUP = Path('src/tensorforge/generators/element_group.py')
TERMS = Path('src/tensorforge/backend/pir/terms.py')
GRIDDEP = Path('src/tensorforge/backend/pir/griddep.py')
CUDA_LEXIC = Path('src/tensorforge/common/vm/lexic/cuda_lexic.py')
CUDA_H = Path('src/tensorforge/include/tensorforge_device/cuda.h')
BATCHLOOP = Path('src/tensorforge/backend/instructions/batch_loop.py')
TUNING = Path('src/tensorforge/generators/tuning.py')
BOUND = Path('src/tensorforge/analysis/pipeline.py')
CARRY = Path('src/tensorforge/backend/pir/carry.py')
ATOMICS = Path('src/tensorforge/backend/pir/atomics.py')
FORWARD = Path('src/tensorforge/backend/pir/forward.py')
FLOW = Path('src/tensorforge/backend/pir/flow.py')
REPEATS = Path('src/tensorforge/backend/pir/repeats.py')
IMMEDIATES = Path('src/tensorforge/backend/pir/immediates.py')
SINK = Path('src/tensorforge/backend/pir/sink.py')
DEMAND = Path('src/tensorforge/backend/pir/demand.py')
EPILOGUE = Path('src/tensorforge/backend/instructions/compute/epilogue.py')
PROMISE = Path('src/tensorforge/backend/instructions/compute/promise.py')
MULTILINEAR = Path('src/tensorforge/backend/instructions/compute/multilinear.py')
CROSSLANE = Path('src/tensorforge/backend/instructions/compute/crosslane.py')
TILING = PKG / 'tiling.py'
BUFFERS = Path('src/tensorforge/backend/pir/buffers.py')
TENSORS = Path('src/tensorforge/backend/pir/tensors.py')
ENTRIES = Path('src/tensorforge/backend/pir/entries.py')
WRITER = Path('src/tensorforge/backend/writer.py')
IGC_LISTING = Path('tools/igc_listing.py')
TENSOR = Path('src/tensorforge/common/matrix/tensor.py')
SPP = Path('src/tensorforge/common/matrix/spp.py')
BOX = Path('src/tensorforge/common/matrix/boundingbox.py')
LANES = Path('src/tensorforge/generators/lanes.py')
YATETO = Path('src/tensorforge/frontend/yateto.py')
ANTIUNIFY = Path('src/tensorforge/analysis/antiunify.py')

#: Seconds the tests of one mutation may run, from `TF_MUTANT_TIMEOUT`; as
#: long as they take where it is unset.  A mutation that hangs them -- the
#: configuration the tuner picked tuned again, a loop that no longer ends --
#: would hang CI as well: noticed, and counted as caught (`TIMED_OUT`), but
#: named apart (`TIMED_OUT_MUTANTS`).
MUTANT_TIMEOUT = (float(os.environ['TF_MUTANT_TIMEOUT'])
                  if os.environ.get('TF_MUTANT_TIMEOUT') else None)

#: What `_run_tests` reports for tests it stopped at `MUTANT_TIMEOUT`: the
#: status `timeout(1)` gives, which pytest never does.
TIMED_OUT = 124

#: The mutations whose tests `MUTANT_TIMEOUT` stopped, as `group: name`, in
#: the order `run` met them, for the closing line (`main`).
TIMED_OUT_MUTANTS = []

#: The groups whose target failed unmutated, or had each of its tests skipped
#: -- VOID, none of their mutations
#: made or run (`run`) -- as `group (count mutants)`, in the order `run` met
#: them, for the closing line (`main`).
VOID_GROUPS = []


def _stop_session(proc):
    """Kill the session `proc` leads -- pytest, pytest-xdist's workers and
    whatever a test started in it -- and collect what was written."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        return proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        # Something outside the session still holds the pipes: let them go.
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
        return '', ''


def _run_tests(target):
    """Run pytest on a mutated tree, with the bytecode cache out of the way.

    Source files here are rewritten several times a second, and CPython
    invalidates a `.pyc` by comparing the source mtime at one-second
    resolution.  Two writes inside the same second therefore leave the stale
    cache in place, and the subprocess imports the *unmutated* module ---
    which reports the guard as working when it was never exercised.  This
    harness exists to catch exactly that class of false confidence, so it had
    better not produce it.

    Where `MUTANT_TIMEOUT` is set, pytest leads a session of its own, and tests
    that outlast it are stopped, the session with them (`_stop_session`), and
    reported as `TIMED_OUT`.
    """
    for cache in Path('src/tensorforge').rglob('__pycache__'):
        shutil.rmtree(cache, ignore_errors=True)
    # This tree's package ahead of any installed one: the mutations are made
    # here, and a run that imported another copy would report every one of
    # them as uncaught.
    path = [str(Path('src').resolve())] + [
        p for p in [os.environ.get('PYTHONPATH')] if p]
    # The lock is this run's own while the tests run: `tests/conftest.py`
    # refuses a tree a killed run left broken, and tells this run from one by
    # `TF_MUTATION_RUN`.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join(path), TF_MUTATION_RUN='1')
    cmd = [sys.executable, '-B', '-m', 'pytest', *target.split(), '-q', '-x',
           '--no-header']
    if MUTANT_TIMEOUT is None:
        return subprocess.run(cmd, capture_output=True, text=True, env=env)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=MUTANT_TIMEOUT)
    except subprocess.TimeoutExpired:
        out, err = _stop_session(proc)
        return subprocess.CompletedProcess(cmd, TIMED_OUT, out, err)
    except BaseException:
        _stop_session(proc)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


#: What pytest's exit status says about a mutation: tests ran and one failed
#: (1), or the mutated tree did not even collect (2) -- either way the suite
#: notices.  Everything else ran no test that could: a usage error (4), no
#: test collected (5), an internal error (3).  Those are reported, and not
#: counted as caught: a refusal exits nonzero exactly as a failure does.
#: Tests `MUTANT_TIMEOUT` stopped (`TIMED_OUT`) are caught as well, and say so.
CAUGHT = (1, 2)


def verdict(returncode: int) -> str:
    """`caught`, `caught (timed out)`, `missed` (the tests passed), or what
    kept them from running."""
    if returncode == TIMED_OUT:
        return 'caught (timed out)'
    if returncode in CAUGHT:
        return 'caught'
    if returncode == 0:
        return 'missed'
    return f'not run (pytest exit {returncode})'


def _outcomes(result) -> dict:
    """How many tests of a run ended how, from the last line pytest prints:
    `42 passed, 37 skipped in 45.20s`."""
    said = ((getattr(result, 'stdout', '') or '').splitlines() or [''])[-1]
    return {how: int(count)
            for count, how in re.findall(r'(\d+) ([a-z]+)', said)}


def _none_ran(result) -> bool:
    """Whether a run that passed skipped every test it had."""
    ended = _outcomes(result)
    return 'skipped' in ended and not (
        ended.keys() & {'passed', 'xfailed', 'xpassed'})


def _failures(result, last=10):
    """What a run's output says failed: pytest's short summary, its `FAILED`
    and `ERROR` lines -- or, where it printed none (a timeout, a crash, a
    collection that broke), the output's last `last` lines."""
    lines = '\n'.join(t for t in (getattr(result, 'stdout', ''),
                                  getattr(result, 'stderr', '')) if t
                      ).splitlines()
    named = [ln for ln in lines if ln.startswith(('FAILED ', 'ERROR '))]
    return named or lines[-last:] or ['(no output)']


@functools.lru_cache(maxsize=None)
def _statements(text):
    """The statements of a Python file and those of its classes, a class's own
    behind it: the offsets of their lines' start and end, and the name that
    one defines, a method's with its class's (`_Fold.issue`)."""
    lines = [0]
    for line in text.split('\n'):
        lines.append(lines[-1] + len(line) + 1)
    found, blocks = [], [(ast.parse(text), '')]
    for block, inside in blocks:
        for part in block.body:
            name = inside + part.name if hasattr(part, 'name') else None
            found.append((lines[part.lineno - 1], lines[part.end_lineno],
                          name))
            if isinstance(part, ast.ClassDef):
                blocks.append((part, f'{name}.'))
    return found


def _no_python(text, out, first, last):
    """Where `out` is no Python, the file `text` changed from `first` to
    `last`, or None.  The files are long and the mutations many: the smallest
    statement around the change is read first (`_statements`), and the file
    only where that is in error or there is none."""
    around = [(start, end) for start, end, _ in _statements(text)
              if start < first and last <= end]
    pieces = [out]
    if around:
        start, end = around[-1]
        piece = out[start:len(out) - (len(text) - end)]
        pieces.insert(0, 'if True:\n' + piece if piece[:1] == ' ' else piece)
    for piece in pieces:
        try:
            ast.parse(piece)
            return None
        except SyntaxError as exc:
            wrong = f'line {exc.lineno}: {exc.msg}'
    return wrong


def _applied(path, text, out, first, last):
    """The mutation of `text` between `first` and `last` as (path, `out`),
    where there is one to test: a file that is no Python any more fails every
    test that imports it, whatever the test is about, and would read as
    caught."""
    if out == text:
        raise AssertionError(
            f'mutation did not apply to {path}: the code has moved, so '
            f'this check is no longer testing anything')
    wrong = (_no_python(text, out, first, last) if path.suffix == '.py'
             else None)
    if wrong:
        raise AssertionError(
            f'the mutation leaves no Python in {path} ({wrong}), so this '
            f'check is no longer testing anything')
    return path, out


def _span(path, text, within):
    """The offsets of the function, the class or the method `within` names in
    `text`, or of the whole of it."""
    if within is None:
        return 0, len(text)
    spans = [(start, end) for start, end, name in _statements(text)
             if name == within]
    if len(spans) != 1:
        raise AssertionError(
            f'{path} defines {within} {len(spans)} times, so this check is '
            f'no longer testing anything')
    return spans[0]


def _one_place(path, found, count):
    """Refuse an anchor that stands at more places than the mutation says, or
    at fewer.  The first of them would be changed, which need not be the one
    the mutation is named for: its tests may well catch that, and nobody
    learns that the fault it names goes unnoticed."""
    if count and found and found != count:
        raise AssertionError(
            f'the anchor stands at {found} places in {path} and not at '
            f'{count}, so this check may be testing another one than it '
            f'names: take the lines around it into the anchor, name the '
            f'function (within=), or change every place (count=0)')


def sub(path, old, new, count=0, within=None):
    """A mutation as (path, replacement-text), failing loudly if it no-ops
    or leaves a file nothing can import (`_applied`).

    A mutation that does not apply silently reports its guard as working,
    which is the failure mode this whole file exists to avoid.  One that
    applies elsewhere does as well: `old` stands at `count` places, or it is
    refused (`_one_place`); 0 changes every place there is.  Where a line
    stands in several functions, `within` names the one that is meant, a
    method with its class.
    """
    def make():
        if not path.exists():
            # Same failure as a mutation that no longer applies, and reported
            # as one: a `FileNotFoundError` here would abort the whole sweep,
            # so one stale path would hide every group after it.
            raise AssertionError(
                f'{path} does not exist: the file has moved, so this check is '
                f'no longer testing anything')
        text = path.read_text()
        start, end = _span(path, text, within)
        part = text[start:end]
        _one_place(path, part.count(old), count)
        return _applied(path, text,
                        text[:start] + part.replace(old, new) + text[end:],
                        start + part.find(old),
                        start + part.rfind(old) + len(old))
    return make


def resub(path, pattern, repl, count=1):
    """`sub` with a pattern, for text whose names are not stable.

    A snapshot names its values by SSA number, and every regeneration
    renumbers them: an anchor spelled with `v41_data` stops matching the
    first time the corpus is rewritten, for no reason the check cares about.
    The pattern names the construct instead -- a call, its arity, a type --
    and the same rules hold: it matches, and at `count` places.
    """
    compiled = re.compile(pattern)

    def make():
        if not path.exists():
            raise AssertionError(
                f'{path} does not exist: the file has moved, so this check is '
                f'no longer testing anything')
        text = path.read_text()
        out, found = compiled.subn(repl, text)
        _one_place(path, found, count)
        if out == text:
            raise AssertionError(
                f'mutation did not apply to {path}: the code has moved, so '
                f'this check is no longer testing anything')
        return path, out
    return make


def subs(path, *pairs):
    """Several `sub`s of one file as one mutation, each applied in its turn
    at the one place it names: a defect that is two edits apart."""
    def make():
        if not path.exists():
            raise AssertionError(
                f'{path} does not exist: the file has moved, so this check is '
                f'no longer testing anything')
        text = out = path.read_text()
        for old, new in pairs:
            if old not in out:
                raise AssertionError(
                    f'mutation did not apply to {path}: the code has moved, '
                    f'so this check is no longer testing anything')
            _one_place(path, out.count(old), 1)
            out = out.replace(old, new)
        return _applied(path, text, out, 0, len(text))
    return make


GROUPS = {
    # The IR-level bank analysis.  A mistake in it that over-reports is the
    # kind that gets a check ignored.
    'irbanks': ('tests/test_pir_banks.py tests/test_pir_swizzle.py::'
                'test_a_generated_window_takes_the_volume_rule', [
        ('the volume rule picks a width the pattern does not want',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    while width * 2 <= self._BANKS and volume % (width * granule * 2) == 0:',
             '    while width * 2 <= 8 and volume % (width * granule * 2) == 0:', 1)),
        ('the recommender scores every candidate the same',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '                if candidate > 1:',
             '                if False:', 1)),
        ('the second arm of a branch taken for the first',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '        holds = in_first_arm(parent, inner)\n',
             '        holds = True\n', 1)),
        ('a dead access counted as one the hardware makes',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             'def optimize(body: Tuple[Stmt, ...], *, explicit_simd: bool = False,',
             'def optimize(body, *_a, **_k):\n    return body\n\n\n'
             'def _optimize(body: Tuple[Stmt, ...], *, explicit_simd: bool = False,', 1)),
        ('guards ignored, so inactive lanes count',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '        if parent.op is not Op.IF:\n            continue',
             '        if True:\n            continue', 1)),
        ('the width read from the target for a store too',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             "            carrier = (stmt.target[0] if stmt.op == Op.LOAD and stmt.target\n"
             "                       else stmt.args[1] if len(stmt.args) > 1 else None)\n",
             "            carrier = stmt.target[0] if stmt.target else None\n", 1,
             within='analyze')),
        ('a width recommended for a store read from its target',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             "            carrier = (stmt.target[0] if stmt.op == Op.LOAD and stmt.target\n"
             "                       else stmt.args[1] if len(stmt.args) > 1 else None)\n",
             "            carrier = stmt.target[0] if stmt.target else None\n", 1,
             within='recommend')),
        ('a numpy integer is not an integer again',
         sub(Path('src/tensorforge/backend/pir/banks.py'), '        return operator.index(operand)',
             '        return operand if isinstance(operand, int) else 1 / 0', 1)),
        ('a loop variable no longer resolves to its bound',
         sub(Path('src/tensorforge/backend/pir/banks.py'),
             '        if (stmt.op in (Op.FOR, Op.WHILE) and stmt.regions\n'
             '                and stmt.regions[0].args):',
             '        if False:', 1)),
        ('an unreadable address counted rather than refused',
         sub(Path('src/tensorforge/backend/pir/banks.py'), '                unresolved += 1\n                continue',
             '                continue', 1)),
    ]),

    # The passes over a body, as a pipeline the pass manager runs.
    'pipeline': ('tests/test_pass_pipeline.py', [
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

    # Asked of a table that has such an anchor: with every one in its place
    # the count is 0 either way.
    'dryrun': ('tests/test_mutation_harness.py', [
        ('a stale anchor stops being reported',
         sub(Path('tools/mutation_check.py'),
             "                print(f'  {group}: {name}: {exc}')\n                stale += 1",
             "                pass", 1)),
    ]),

    # The bank model.  A mistake in it that over-reports is the kind that gets
    # a check ignored.
    'banks': ('tests/test_bank_conflicts.py', [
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

    'ceiling': ('tests/test_tools.py::test_no_shared_access_costs_more_than_four_bank_cycles', [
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

    # A tile's permutation lives on the buffer so no access can forget it.
    'swizzle': ('tests/test_pir_swizzle.py', [
        ('esimd allowed to swizzle, so a vector read reorders itself',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    if _explicit_simd(self._context):\n      return None',
             '    if False:\n      return None', 1)),
        ('a window written outside `store` swizzled anyway',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '      if not self._structured_copy(writer):\n        return None',
             '      if False:\n        return None', 1)),
        ('the vector cast survives the pointer rewrite',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'),
             '        m = _VECTOR_ACCESS.match(access.strip())',
             '        m = None', 1)),
        ('the C tile loses its swizzle',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile'))", 1)),
        ('the C tile takes the B tile\'s width',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile',\n                         swizzle=XorSwizzle(atom.k)))", 1)),
        ('the C tile swizzled over the wave whatever the element size',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='ctile',\n                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))",
             "hint='ctile',\n                         swizzle=XorSwizzle(WAVE)))", 1)),
        ('a named load falls back to text',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "            attrs += [('extern', extern)]",
             '            pass', 1)),
        ('a raw access to a swizzled buffer goes unnoticed',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        self._check_swizzles_are_total(body)', '        pass', 1)),
        ('the symbol is not resolved to its buffer, so nothing is swizzled',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        buf = base.pir_buffer(self) if hasattr(base, 'pir_buffer') else base",
             '        buf = base', 1)),
        ('the window width stops dividing the volume',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    while width * 2 <= self._BANKS and volume % (width * granule * 2) == 0:',
             '    while width * 2 <= self._BANKS:', 1)),
        ('an odd volume swizzled anyway',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    if width < 2:\n      return None',
             '    if False:\n      return None', 1)),
        ('the volume is taken as the row width again',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '    volume = 1\n    for n in self._dest.data_view.shape:\n      volume *= n',
             '    volume = self._dest.data_view.shape[0]', 1)),
        ('the load stops applying it',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        indices = self._shifted(tuple(self._swizzled(base, i) for i in indices),\n'
             '                                shift)\n'
             '        if uniform is None:',
             '        indices = self._shifted(tuple(indices), shift)\n'
             '        if uniform is None:', 1)),
        ('the store stops applying it',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        indices = self._shifted(tuple(self._swizzled(base, i) for i in indices),\n'
             '                                shift)\n'
             '        kind = Effect.ATOMIC if atomic else Effect.WRITE',
             '        indices = self._shifted(tuple(indices), shift)\n'
             '        kind = Effect.ATOMIC if atomic else Effect.WRITE', 1)),
        ('the permutation stops being a bijection',
         sub(Path('src/tensorforge/backend/pir/core.py'),
             'return (g ^ ((g // self.span) % self.width)) * self.granule + r',
             'return (g ^ (g % self.width)) * self.granule + r', 1)),
        ('a non-power-of-two width accepted',
         sub(Path('src/tensorforge/backend/pir/core.py'),
             'if self.width < 1 or self.width & (self.width - 1):',
             'if False:', 1)),
        ('the divide is by the wrong amount',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "        bits = swz.span.bit_length() - 1",
             "        bits = swz.span.bit_length()", 1)),
        ('the B tile loses its swizzle',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "hint='btile',\n                        swizzle=XorSwizzle(atom.k))",
             "hint='btile')", 1)),
    ]),

    'op_vocabulary': ('tests/test_pir_op_vocabulary.py', [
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
    'asm': ('tests/test_pir_asm.py', [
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
    'cdecl': ('tests/test_flatten_scopes.py', [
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

    # The diagnostics themselves.  A broken `ir_opacity` reports the whole
    # corpus as failing to generate for as long as nobody re-derives its
    # number.
    'tools': ('tests/test_tools.py::test_ir_opacity_attributes_what_it_counts', [
        ('the counting wrapper stops accepting what it wraps',
         sub(Path('tools/ir_opacity.py'),
             'def _counting_optimize(body, *args, **kwargs):',
             'def _counting_optimize(body):', 1)),
    ]),

    'censuses': ('tests/test_tools.py::test_the_censuses_still_see_something', [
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

    'tools_sites': ('tests/test_tools.py::test_no_site_label_is_ambiguous', [
        ('the site label stops naming a file',
         sub(Path('tools/ir_opacity.py'),
             "            path = Path(name)",
             "            return f'{Path(name).name}:{f.f_code.co_name}'\n            path = Path(name)", 1)),
    ]),

    'caps': ('tests/test_amd_caps.py', [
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
    'tiling': ('tests/test_amd_tiling.py', [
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

    'packing': ('tests/test_packing.py', [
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

    'leadwidth': ('tests/test_compute_strategy.py tests/test_staging.py '
                  'tests/test_bitlayout.py', [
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

    'regimage': ('tests/test_distribution.py', [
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

    # Which dimension of an operand's register image is on the lanes, and the
    # read that gives a wrong choice away.
    'laneaxis': ('tests/test_lead_dim.py', [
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

    # Which lanes a register image has its dimensions on under a two-level
    # lead, who may be handed one, and the refusal of an address on others.
    'imagelanes': ('tests/test_image_lanes.py', [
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
         sub(MLB, '        or self._split_axes() is not None):\n',
             '        or False):\n')),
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
    'pins': ('tests/test_crosslane_pins.py', [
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
         sub(VALUES, "        self._read(s.attr('other'), s, under)\n", '')),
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
         sub(VALUES, '        under = max(under, fact.within)\n', '')),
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
         sub(VALUES, '            self.loose.update(fact.written)\n', '')),
        ('a loop walked for its first trip alone',
         sub(VALUES, '            if (self.loose <= loose and self.filled == filled\n'
                     '                    and after == args):\n', '            if True:\n')),
        ('the values a loop carries taken for one',
         sub(VALUES, '        apart = (s.op == Op.FOR and', '        apart = (False and')),
        ('a load under a predicate from a register passed over',
         sub(VALUES, "            elif not s.attr('pinned'):\n                self._met(None, s)\n",
             '')),
        ('a pin in the loop rather than ahead of it',
         sub(VALUES, "            return self.behind.get(v.id) or around[0]\n"
                     '        return around[0]\n',
             "            return self.behind.get(v.id) or around[0]\n"
             '        return around[-1]\n')),
        ('a sum pinned ahead of the loop that adds to it',
         sub(VALUES, '        if v.id in self.mutable:\n', '        if False:\n')),
        ('a pin kept that has nothing left to do',
         sub(VALUES, '                       if (id(s), v.id) in walk.needed)\n',
             '                       )\n')),
        ('the place behind the definition not taken',
         sub(VALUES, "        if where == 'definition':\n", '        if False:\n')),
        ('what several pins feed left to the guard',
         sub(VALUES, 'return _with_pins(_Gathered, _with_pins(_Loose, body, where), where)',
             'return _with_pins(_Loose, body, where)')),
        ('one pin taken for several',
         sub(VALUES, 'len(pins) > 1', 'len(pins) > 0')),
        ('two pins taken for few',
         sub(VALUES, 'len(pins) > 1', 'len(pins) > 2')),
        ('what comes out of a pin taken to come of none',
         sub(VALUES, '        self.only[v.id] = v.id\n', '')),
        ('two terms of one pin taken for a pin each',
         sub(VALUES, 'self.only.update((t.id, min(pins)) for t in s.target)',
             'self.only.update((t.id, t.id) for t in s.target)')),
        ('a load that pins what it takes taken to pin nothing',
         sub(VALUES, "        if s.attr('pinned'):\n            pins.add(s.target[0].id)\n",
             '')),
        ('the sum over the trips of a loop taken for one term',
         sub(VALUES, '        if self.path[-1].op != Op.FOR:\n', '        if True:\n')),
        ('a condition on several pinned values pinned',
         sub(VALUES, '        if any(t.type == BOOL for t in s.target):\n            return False\n',
             '')),
        ('the check passing over what it finds',
         sub(VALUES, '    walk = _Loose(body, refuse)\n',
             '    walk = _Loose(body, lambda v, s: None)\n')),
        ('a read only some lanes make let through',
         sub(VALUES, '    if walk.partial:\n', '    if False:\n')),
        ('a read under a condition of its own taken for one all lanes make',
         sub(VALUES, '        if fact.crosses and under:\n',
             '        if fact.crosses and guards:\n')),
        ('the asm of a load not written',
         sub(EMIT, "                if s.attr('pinned'):\n"
                   '                    self.writer(PIN.format(raw))\n', '')),
        ('a pinned load written as one with its select',
         sub(EMIT, "                          or bool(s.attr('pinned'))))\n",
             '                          ))\n')),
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

    # The merge decision, from the bounds the merged probe puts on the size
    # written out.
    'mergebounds': ('tests/test_rolling.py', [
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

    # A generator that hands its build to another answers from it.
    'delegation': ('tests/test_autotune.py tests/test_rolling.py '
                   'tests/test_icache.py', [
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
    'drivers': ('tests/test_tuning.py', [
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

    # What a build measured of what it laid down, as that build's.
    'metrics': ('tests/test_icache.py tests/test_lanes.py', [
        ('the bodies written without counting',
         sub(ABSTR, '    pir.emit(body, writer, context, metrics)',
             '    pir.emit(body, writer, context, None)', 1)),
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

    # The shards of the batch-constant operands: held where the loads read
    # them, copied whole by the whole block ahead of a barrier, as many as
    # the budget admits -- least cover first -- and that budget one that
    # keeps the blocks an SM holds.
    'shards': ('tests/test_shard_loads.py', [
        ('a scalar load held',
         sub(SHARDS, "    if 'x' not in leaves:\n        return None\n", '', 1)),
        ('an operand the kernel writes held',
         sub(SHARDS, '        if any(accesses_conflict(w, a) for a in stmt.accesses for w in writes):\n',
             '        if False:\n', 1)),
        ('a load over a loop\'s trips taking the lane blocks with it',
         sub(SHARDS, 'by_buffer.setdefault((load.buffer.id, load.trips), [])',
             'by_buffer.setdefault((load.buffer.id, False), [])', 1)),
        ('a load in the second arm of a branch read by the first arm\'s lanes',
         sub(SHARDS, '            conditions.append((p.cond, in_first_arm(p, inner)))\n',
             '            conditions.append((p.cond, True))\n', 1)),
        ('a load moved by the shard\'s start the wrong way',
         sub(SHARDS, 'base - shard.lo, scratch)', 'shard.lo - base, scratch)', 1)),
        ('a wide load counted as one element',
         sub(SHARDS, "    width = getattr(stmt.target[0].type, 'length', None) or 1\n",
             '    width = 1\n', 1)),
        ('the distance between runs left out of a copy',
         sub(SHARDS, "b.op('mul', INDEX, k, step - copy.count)", "b.op('mul', INDEX, k, step)", 1)),
        ('a copy larger than the block taken in one pass',
         sub(SHARDS, '    if units <= block:\n', '    if True:\n', 1)),
        ('the copy not ordered ahead of the reads',
         sub(SHARDS, '    if copied:\n        b.barrier(Participants.BLOCK)\n', '', 1)),
        ('a shard held past the budget',
         sub(SHARDS, '        if used + need > free:\n            continue\n', '', 1)),
        ('the longest cover first',
         sub(SHARDS, 'key=lambda s: (s.cover, s.position)', 'key=lambda s: (-s.cover, s.position)', 1)),
        ('a shard off the alignment its operand gives it',
         sub(SHARDS, '            end += (shard.lo - end) % align\n', '', 1)),
        ('the copy stepping by the block the body was first built for',
         sub(GEN, '                or section.shards) else None,', '                or False) else None,', 1)),
        ('the budget taking blocks off the SM',
         sub(GEN, '      allowed = cap // max(1, min(limits)) - taken', '      allowed = cap - taken', 1)),
    ]),

    # The room (`shards._rest`): one set of cells for the copies of all
    # operands, each over the one before, whichever operand that was for; and
    # a copy only where something has gone over the last or may have.
    'room': (
        'tests/test_shard_loads.py::test_a_load_reads_what_the_last_copy_ahead_of_it_left '
        'tests/test_shard_loads.py::test_a_merged_run_finds_every_operator_it_reads_in_the_room '
        'tests/test_shard_loads.py::test_two_merged_runs_in_a_row_read_one_copy', [
        ('a use going on where another operand is copied in',
         sub(SHARDS, '    for mine in loads.values():\n'
                     '        for load in mine:\n'
                     '            n = order[bisect.bisect_right(order, where[id(load.stmt)]) - 1]\n',
             '    for key, mine in loads.items():\n'
             '        cut = {p for k, ps in reads.items() if k != key for p in ps}\n'
             '        n = last = where[id(mine[0].stmt)]\n'
             '        for load in mine:\n'
             '            at = where[id(load.stmt)]\n'
             '            n = at if any(last < p < at for p in cut) else n\n'
             '            last = at\n', 1)),
        ('a use ended by a load beside its own next one',
         sub(SHARDS, '            if k < len(cut) and cut[k] < b:\n',
             '            if k < len(cut) and cut[k] <= b:\n', 1)),
        ('a use going on past the load of another operand',
         sub(SHARDS, '            if k < len(cut) and cut[k] < b:\n',
             '            if False:\n', 1)),
    ]),

    # The host oracle runs the block: every multiplication's threads take
    # their share of what the block copies, and an integer quotient is one.
    'oracleblock': ('tests/test_oracle_block.py', [
        ('every multiplication run as the first',
         sub(ORACLE, '                                    mult=mult, block=cta, grid=grid)',
             '                                    mult=0, block=cta, grid=grid)', 1)),
        ('an integer quotient left a fraction',
         sub(ORACLE, '        q = abs(a) // abs(b)\n        return q if (a >= 0) == (b >= 0) else -q\n',
             '        return a / b\n', 1)),
        ('a remainder signed like the divisor',
         sub(ORACLE, '        return a - b * _cdiv(a, b)\n', '        return a % b\n', 1)),
    ]),

    # What the host oracle holds behind a run: nothing of its lanes, and of
    # what it read of the texts all or nothing.
    'oraclememory': ('tests/test_oracle_memory.py', [
        ('what was read of the texts held for good',
         sub(ORACLE, '_compiled.cache_info().currsize) <= KEPT:',
             '_compiled.cache_info().currsize) >= 0:', 1)),
        ('the translations held, and the texts they name dropped',
         sub(ORACLE, '    for read in (_compiled, _dpp_statement,',
             '    for read in (_dpp_statement,', 1)),
        ('the texts dropped, and the numbers they go by held',
         sub(ORACLE, '    for kept in (_PLAIN, _WAVE_TEXTS, _WAVE_KEYS):',
             '    for kept in (_PLAIN, _WAVE_TEXTS):', 1)),
        ('the lanes of a block left to the collector',
         sub(ORACLE, '                _let_go(interps)\n',
             '                pass\n', 1)),
        ('the names of a lane cleared, and the lane left to the others',
         sub(ORACLE, '        vars(lane).clear()\n', '', 1)),
        ('a lane that runs alone left to the collector',
         sub(ORACLE, '        _let_go([interp])\n', '', 1)),
        ('a declaration without a value read by every lane',
         sub(ORACLE, "            if not m.group('ptr'):\n"
             '                _PLAIN[text]',
             "            if init and not m.group('ptr'):\n"
             '                _PLAIN[text]', 1)),
        ('a declaration without a value that leaves what the trip before set',
         sub(ORACLE, '        result = self.ev(value) if value else 0.0\n',
             '        result = (self.ev(value) if value\n'
             '                  else self.env.get(target, 0.0))\n', 1)),
    ]),

    # A lane-varying value claims no layout it does not have: an untracked
    # operand the lanes differ in leaves the join untracked, and so does a
    # loop the lanes count from starts of their own.
    'layoutjoin': ('tests/test_layout.py', [
        ('an untracked lane-varying operand passed over in the join',
         sub(CORE, '    if any(x.layout is None and x.uniformity <= '
             'Uniformity.LANE\n           for x in values):\n'
             '        return None\n', '', 1)),
        ('a lane-varying loop counting as a replicated index',
         sub(BUILD, '        if _as_uniformity(uniform) <= Uniformity.LANE:\n',
             '        if False:\n', 1)),
    ]),

    # The verifier has a copy's token in scope behind the region that issued
    # it, where its wait stands, and a load's token only where it was made.
    'risen': ('tests/test_async_commit.py', [
        ("a copy's token kept inside the region that issued it",
         sub(PASSES, '            live.update(_risen(s))\n', '', 1)),
        ("a load's token rising with the copies'",
         sub(PASSES, '            if x.op == Op.COPY_ASYNC for t in x.target}',
             '            if x.op in (Op.COPY_ASYNC, Op.LOAD_ASYNC)'
             ' for t in x.target}', 1)),
    ]),

    # Under an explicit vector a broadcast is an element read out of the
    # vector the lanes make up; an element that keeps its lanes needs a slot
    # axis to come from.
    'lanebroadcast': ('tests/test_layout.py', [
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
    'hopclaims': ('tests/test_hop_claims.py', [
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

    # A copy into an image whose rows are padded keeps every row whole: no
    # access crosses the end of a row, and under an explicit vector, where
    # every transfer would, the image keeps the operand's rows.
    'stagerows': ('tests/test_stage_rows.py', [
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
    'sectionbody': ('tests/test_section_body.py', [
        ('the traversal indices left unpublished',
         sub(Path('src/tensorforge/generators/generator.py'),
             '      bound.update(self._traversal_indices(body, index, loop))',
             '      pass')),
    ]),

    'sectionbody_text': ('tests/test_mult_groups.py', [
        ('a traversal spelled as text publishes nothing',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        if not hasattr(writer, 'batch_id'):\n            yield",
             "        if True:\n            yield")),
    ]),

    # A block takes its group whole, and never more than it can have.
    'groupfits': ('tests/test_mult_groups.py', [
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

    'staging': ('tests/test_staging.py', [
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

    'bitlayout': ('tests/test_bitlayout.py tests/test_amd_reorder.py', [
        ('a packed element read as a register of its own',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '            out.append(Bit(Place.VECTOR, 1 << position))',
             '            out.append(Bit(Place.SLOT, 1 << position))')),
        ('a width that is not a power of two taken as unpacked',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    if low is None or base is None or packed is None:',
             '    packed = packed or 0\n'
             '    if low is None or base is None:')),
        ("the value's type read for everything but its length",
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    width = 1 if length is None else length',
             '    width = 1')),
        ('a replicated fragment planned from its lowest lane',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             "    if fragment is None or op.replication(which.lower()) != 1:",
             "    if fragment is None:")),
        ('the plan kept for every slot, not the one asked for',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             '                 for move in found if move.target == slot)',
             '                 for move in found)')),
        ('an unpaired bit move accepted as an exchange',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    if set(forward) != set(backward):\n        return None',
             '    if False:\n        return None')),
        ('a bit staying on its own side counted as moving',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        if source.place is target.place:\n            return None',
             '        if False:\n            return None')),
        ('the transpose narrowed by one bit',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/relayout.py'),
             "    return tuple((1 << bit, 1 << bit) for bit in range((ext - 1).bit_length()))",
             "    return tuple((1 << bit, 1 << bit) for bit in range((ext - 1).bit_length() - 1))")),
        ('a region with two toggles accepted as one',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        if len(toggles) != 1:\n            return None',
             '        if False:\n            return None')),
        ('the regions keyed by the target slot alone',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        regions.setdefault((here.slot, there.slot), []).append(',
             '        regions.setdefault((0, there.slot), []).append(')),
        ('the group offset dropped from the destination',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        there = base_want + want.locate(*index)',
             '        there = want.locate(*index)')),
        ('the destination lanes reported as the source lanes',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             'tuple(sorted({there for _, there in pairs}))',
             'tuple(sorted({here for here, _ in pairs}))')),
        ('a slot weight read as a lane weight',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             'Bit(Place.LANE if weight > 0 else Place.SLOT, abs(weight))',
             'Bit(Place.LANE, abs(weight))')),
        ('the cut point put on the wrong side of the axis',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '        elif position < packed + low:',
             '        elif position >= packed + low:')),
        ('a stride that is not a power of two admitted anyway',
         sub(Path('src/tensorforge/backend/instructions/compute/bitlayout.py'),
             '    if low is None or base is None or packed is None:\n'
             '        return None',
             '    if low is None or packed is None:\n        return None\n'
             '    base = 0 if base is None else base')),
    ]),

    'lanemerge': ('tests/test_lane_merge.py', [
        ('a region finer than a bank refused again',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/exchange_codegen.py'),
             "        callee = f'tensorforge::laneMerge<{select.mask}ULL>'",
             '        return None')),
        ('the mask built from the wrong side of the region',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/amd/reorder.py'),
             '        return sum(1 << lane for lane in self.lanes)',
             '        return sum(1 << lane for lane in self.lanes) >> 1')),
    ]),

    'rowmove': ('tests/test_lane_masks_isa.py', [
        # hipcc shows it in the code, the header's own text without hipcc.
        ('a row of sixteen moves in the lanes that take it alone',
         sub(HIP,
             '    const T moved = permlanex16<true, false>(value, LaneBcst);\n'
             '    return laneIn<OtherRow>() ? moved : value;',
             '    return laneIn<OtherRow>()\n'
             '               ? permlanex16<true, false>(value, LaneBcst)\n'
             '               : value;')),
    ]),

    'catalog': ('tests/test_amd_catalog.py', [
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

    'layout': ('tests/test_layout.py', [
        ('the lane map as first documented',
         sub(CORE,
             '        want = element % self.block\n        return tuple(t for t in range(threads)\n                     if (t // self.stride) % self.block == want)',
             '        want = (element // self.stride) % self.block\n        return tuple(t for t in range(threads)\n                     if t % self.block == want)')),
        ('stride read as packing',
         sub(CORE, '        want = element % self.block',
             '        want = (element // self.stride) % self.block')),
        ('slot formula wrong',
         sub(CORE, '        return element // self.block',
             '        return element // (self.block * self.stride)')),
        ('LeadIndex.layout drops the stride',
         sub(SYM, 'return _one_axis(self._block, self._stride)',
             'return _one_axis(self._block, 1)')),
        ('holders unions instead of intersecting',
         sub(CORE, '            out &= set(axis.holders(i, threads))',
             '            out |= set(axis.holders(i, threads))')),
        ('replication ignores the stride',
         sub(CORE,
             '        key = tuple((t // a.stride) % a.block for a in axes)',
             '        key = tuple(t % a.block for a in axes)')),
        ('tiles reintroduced as a second rule',
         sub(CORE, '        return self.replication(threads) == 1',
             '        return all(a.stride == 1 for a in self.axes)')),
        ('extract drops the layout',
         sub(BUILD,
             '        v = self.value(type_, hint=hint, uniform=_join((vec,)),\n                       layout=vec.layout)',
             '        v = self.value(type_, hint=hint, uniform=_join((vec,)))')),
    ]),

    'relayout': ('tests/test_amd_relayout.py', [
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

    # Where each shared buffer goes, from the lifetimes in the final body.
    'allocate': ('tests/test_pir_allocate.py tests/test_shared_clobber.py', [
        ('a shared alloc declares its own array again',
         sub(EMIT,
             "                w(f'{self.ctype(t, v)} {self.name(v)} = {window};')",
             "                w(f'__shared__ {t.elem.ctype()} {self.name(v)}[{t.volume}];')")),
        ('a window nobody placed emitted at offset zero',
         sub(EMIT, "                if off is None:\n                    raise IRError(",
             "                if off is None and False:\n                    raise IRError(", 1)),
        ('every buffer on the same bytes: occupancy ignored',
         sub(ALLOC, '        taken = sorted((placed[n], placed[n] + by_bit[n].size)',
             '        taken = sorted((placed[n], placed[n]) ', 1)),
        ('a mark no longer ends a value',
         sub(ALLOC, "            if s.attr('mark') == 'defines':",
             "            if False:", 1)),
        ('every write ends a value, the slices of one buffer included',
         sub(ALLOC, '        return uses, defs, 0\n',
             '        return uses, defs, defs & ~uses\n', 1)),
        ('a back edge not followed',
         sub(ALLOC, '            if entry == head:\n                break',
             '            if True:\n                break', 1)),
        ('a value begins at its mark, not at its first write behind it',
         sub(ALLOC, '                    self.begins[id(s)] = hit',
             '                    pass', 1)),
        ('a value begins at a write that reads it',
         sub(ALLOC, '                hit = pending & defs & ~uses',
             '                hit = pending & defs', 1)),
        ('a statement that says nothing read as touching nothing',
         sub(ALLOC, '                uses |= self.everything\n',
             '                pass\n', 1)),
        ('the stages of a rotating buffer not reserved',
         sub(ALLOC, '        b.size = max(b.size, _units(v.type, unit) * stages)',
             '        b.size = max(b.size, _units(v.type, unit))', 1)),
        ('alignment ignored',
         sub(ALLOC, '            at = max(at, _aligned(hi, b.align))',
             '            at = max(at, hi)', 1)),
        ('the block\'s buffers laid over each other',
         sub(ALLOC, '        end_block = at + b.size', '        end_block = at', 1)),
        ('the block\'s buffers share bytes without being asked',
         sub(ALLOC, '    tracked = (MULT, BLOCK) if share_block else (MULT,)\n',
             '    share_block = True\n    tracked = (MULT, BLOCK)\n', 1)),
        ('the block\'s buffers shared with no occupancy of their own',
         sub(ALLOC, '    live = _Liveness(buffers, value_key, single, tracked)',
             '    live = _Liveness(buffers, value_key, single)', 1)),
        ('a block buffer held for the body shares bytes',
         sub(ALLOC, "        if b.arena in tracked and any(w.attr('lifetime') == 'body'",
             "        if b.arena == MULT and any(w.attr('lifetime') == 'body'", 1)),
        ('the block\'s arena ends where nothing shared it',
         sub(ALLOC, '        end_block = _by_occupancy(',
             '        _by_occupancy(', 1)),
    ]),

    # The block's buffers sharing bytes by occupancy (`share_block_buffers`):
    # asked for, only with the barrier placement behind the allocator, which
    # fences a write over the bytes a dead buffer was read from.
    'blockshare': ('tests/test_block_buffer_sharing.py tests/test_pir_allocate.py', [
        ('the option never reaches the allocator',
         sub(GEN, '        share_block=self._share_block_buffers(), ',
             '        share_block=False, ', 1)),
        ('the pass drops what it was asked',
         sub(PIPE, '                                        share_block=self._share_block,',
             '                                        share_block=False,', 1)),
        ('shared without the barrier placement that fences the bytes',
         sub(GEN, '    return bool(options.share_block_buffers\n                and options.enable_sync_block_opt)',
             '    return bool(options.share_block_buffers)', 1)),
        ('a write over bytes another buffer was read from left unfenced',
         sub(BARRIERS, '                if _overlap(ext, rext):',
             '                if ext == rext:', 1)),
    ]),

    # A transfer issued ahead of where its builder wrote it.
    'move': ('tests/test_pir_move.py', [
        ('a transfer moved past whatever stands above it',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER and not x.regions) and not (\n'
                   '                crosses(moving, footprint(x))):',
             '        if False:', 1, within='_hoist')),
        ('a shared transfer moved across a barrier',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER',
             '        if not (x.op is Op.BARRIER', 1, within='_hoist')),
        ('the distance ignored',
         sub(MOVE, '            if len(passed) + 1 >= distance:',
             '            if len(passed) + 1 >= 1:', 1)),
        ('a pointer binding crossed',
         sub(MOVE, '        if _binding(x):\n            break',
             '        if False:\n            break', 1)),
        ('moved from the top down',
         sub(MOVE, '    for i in reversed(range(len(found))):',
             '    for i in range(len(found)):', 1)),
        ('its declaration left behind',
         sub(MOVE, '        if (x.op is Op.ALLOC and x.target\n'
                   '                and x.target[0].id == t.dest.id) or (',
             '        if False or (', 1)),
        ('the wait moved with the transfer',
         subs(TRANSFERS, ('retires(s) or s.op in', 's.op in'),
              ('retires(x) or x.op in', 'x.op in'),
              ('moves = x.op is Op.COPY_ASYNC or (',
               'moves = x.op is Op.COPY_ASYNC or retires(x) or ('))),
        ('the reads a merged run shares lifted out of it',
         sub(PASSES, "            elif loop.attr('rolled'):\n                # A merged run's loop keeps its reads.",
             "            elif False:\n                # A merged run's loop keeps its reads.", 1)),
        ('a transfer through what the trip binds taken out of the loop',
         sub(MOVE, '        if vid not in inside:\n            return True',
             '        if True:\n            return True', 1)),
        ('a transfer from what the loop writes taken out of it',
         sub(MOVE, '                    if writes(a) and any(accesses_conflict(r, a) for r in reads):',
             '                    if False:', 1)),
        ('a buffer something else in the loop writes filled once',
         sub(MOVE, '                        if writes(a) or order[id(x)] < start:',
             '                        if False:', 1)),
        ('a loop that may not run left with its transfers ahead of it',
         sub(AHEAD, '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0\n'
                   '            and lo < hi)',
             '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0)', 1)),
        ('a shared copy taken across the barriers of its loop',
         sub(MOVE, '        if t.shared and barrier:\n            continue',
             '        if False:\n            continue', 1)),
        ('the copy out of the loop and its wait left in it',
         sub(MOVE, '        waits = [x for x in body if retires(x) and x.waited is not None\n'
                   '                 and x.waited.id in tokens]',
             '        waits = []', 1)),
        ('the comment saying what a wait retires left behind',
         sub(MOVE, '            while j >= 0 and neutral(body[j]) and id(body[j]) not in mine:',
             '            while False:', 1)),
    ]),

    # A merged run's loop: the selection its counter makes, a value the
    # bindings read; what the loop shares taken out of it, and the names its
    # body declares where whatever reads them sees them.
    'runs': ('tests/test_rolling.py::test_the_counter_selects_through_a_value '
             'tests/test_rolling.py::test_the_loop_runs_every_iteration '
             'tests/test_rolling.py::test_an_atomic_destination_starts_from_zeros '
             'tests/test_rolling.py::test_what_every_iteration_shares_leaves_the_loop '
             'tests/test_rolling.py::test_a_window_the_loop_fills_is_declared_ahead_of_it '
             'tests/test_rolling.py::test_a_merged_run_computes_what_the_list_written_out_does '
             'tests/test_rolling.py::test_a_merged_accumulation_is_read_back_after_the_loop '
             'tests/test_rolling.py::test_a_run_reads_its_table_and_its_factor_inside_the_loop', [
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

    # A pipeline for every memory path.
    'pipelines': ('tests/test_pir_move.py tests/test_pir_wrap.py '
                  'tests/test_wrap_loads.py::test_a_copy_wraps_in_a_pipeline_of_its_own '
                  'tests/test_wrap_loads.py::test_an_unknown_pipeline_is_refused', [
        ('move counting every transfer, whatever its pipeline',
         sub(MOVE, '                and (not keys or keys[other] == keys[i])):',
             '                ):', 1)),
        ('wrap taking the first transfers of the body, whatever their pipeline',
         sub(WRAP, '            key = pipeline(t)\n', '            key = None\n', 1)),
        ('every path in one pipeline',
         sub(TRANSFERS, '    return t.dest.type.space\n', '    return None\n', 1)),
        ('the option not reaching the passes',
         sub(ABSTR, '    pipeline = pipelines(options.transfer_pipelines)\n',
             "    pipeline = pipelines('path')\n", 1)),
        ('an unknown pipeline taken for the default',
         sub(TRANSFERS, '    found = PIPELINES.get(name)\n',
             '    found = PIPELINES.get(name, memory_path)\n', 1)),
    ]),

    # A transfer for the next element issued right behind the last access to
    # its buffer: behind the last access and not the first, behind the head
    # it reads its pointer from, inside the guard with the masked element's
    # copy in the other arm, and where both paths must agree, at the tail.
    'early': ('tests/test_pir_wrap.py '
              'tests/test_wrap_loads.py::test_wrapped_write_lands_after_the_last_read '
              'tests/test_wrap_loads.py::test_the_next_elements_registers_are_loaded_inside_the_guard '
              'tests/test_wrap_loads.py::test_the_next_elements_registers_are_loaded_at_the_tail_unless_asked '
              'tests/test_wrap_loads.py::test_issued_early_a_load_keeps_no_more_cover_than_it_needs', [
        ('issued early behind the first access to the buffer',
         sub(WRAP, '            last = _last_access(rest, dest)\n',
             '            last = _first_access(rest, dest)\n', 1)),
        ('issued early behind the first access inside the guard',
         sub(WRAP, '                last = _last_access(then, dest)\n',
             '                last = _first_access(then, dest)\n', 1)),
        ('issued early ahead of the head',
         sub(WRAP, '            at = self._spot(rest, max(last, floor),',
             '            at = self._spot(rest, last,', 1)),
        ('a buffer read behind the guard filled inside it',
         sub(WRAP, '                if last is None or _last_access(later, dest) is not None:',
             '                if last is None:', 1)),
        ('the masked element issuing nothing for its successor',
         sub(WRAP, '                rest_else += masked_arm\n', '                pass\n', 1)),
        ('a copy into shared memory issued in one arm of the guard',
         sub(WRAP, '            if (l.early and not p.rotate and l.guard_at is not None\n'
                   '                    and not p.transfer.shared):',
             '            if (l.early and not p.rotate and l.guard_at is not None):', 1)),
        ('a copy issued early ahead of the barrier closing the iteration',
         sub(WRAP, '            if last is None or (p.transfer.shared and closing is not None):',
             '            if last is None:', 1)),
        ('issued early whatever the cover',
         sub(WRAP, '        if self.l.cover <= 0:\n            return at\n',
             '        return at\n', 1)),
        ('issued early whatever the option',
         sub(ABSTR, '                           early=options.wrap_early,\n',
             '                           early=True,\n', 1)),
        ('the cover not reaching the wrap',
         sub(ABSTR, '                           early=options.wrap_early,\n'
                    '                           cover=options.issue_cover,\n',
             '                           early=options.wrap_early,\n'
             '                           cover=0,\n', 1)),
    ]),

    # The cover a transfer keeps: down to it and no further, up to the wait
    # for a copy, past only what it may cross and above a transfer of its
    # own pipeline; and the option reaching `move` through the pipeline.
    'cover': ('tests/test_pir_move.py tests/test_issue_cover.py', [
        ('a capped transfer taken past one of its own pipeline',
         sub(MOVE, '        if other is not None and other != k and keys[other] == keys[k]:\n'
                   '            break\n', '', 1)),
        ('a capped transfer taken past what it may not cross',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER and not x.regions) and not (\n'
                   '                crosses(moving, footprint(x))):\n'
                   '            break\n', '', 1, within='_sink')),
        ('a capped shared transfer taken past a barrier',
         sub(MOVE, '        if not (register and x.op is Op.BARRIER',
             '        if not (x.op is Op.BARRIER', 1, within='_sink')),
        ('a capped transfer taken below its cover',
         sub(MOVE, '        if ahead - units[n] < cover:\n            break\n', '', 1)),
        ('a copy capped against its first read rather than its wait',
         sub(MOVE, '    copied = bool(t.tokens())\n', '    copied = False\n', 1)),
        ('the cap left out of the pipeline',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             '    if move is not None and move.cover > 0:\n', '    if False:\n', 1)),
        ('the cover not reaching move',
         sub(ABSTR, '                           cover=options.issue_cover)\n'
                    '    if getattr(options, \'enable_wrap_loads\', False):',
             '                           cover=0)\n'
             '    if getattr(options, \'enable_wrap_loads\', False):', 1)),
    ]),

    # A transfer is one tag: a loader out of global memory tags what it
    # writes and nothing else does, two in a row stay two, and the passes
    # ahead of the ones that move a transfer neither lose the tag nor stop at
    # it.
    'tags': ('tests/test_pir_transfers.py', [
        ('two transfers into one buffer read as one',
         sub(TRANSFERS, '                and current.tag == tag(s)\n', '', 1)),
        ('a transfer opened inside a transfer',
         sub(BUILD, "        if self._in_transfer:\n"
                    "            raise IRError('a transfer opened inside a transfer')\n",
             '', 1)),
        # The tag is one of the attributes cse leaves out of a key
        # (`_NO_KEY`); it alone is taken back in.
        ('the tag part of what cse compares',
         sub(PASSES, "_NO_KEY = frozenset(('transfer', 'unstored', 'asked_by')",
             "_NO_KEY = frozenset(('unstored', 'asked_by')", 1)),
        ('a scope a transfer opened kept by flatten',
         sub(PASSES, "                and all(k == 'transfer' for k, _ in s.attrs)\n",
             '                and not s.attrs\n', 1)),
        ('the tag of a scope flatten takes away dropped',
         sub(PASSES, '            out.extend(s.regions[0].body if tag is None\n'
                     '                       else (tagged(x, tag) for x in s.regions[0].body))\n',
             '            out.extend(s.regions[0].body)\n', 1)),
        ('a loader into registers writing no tag',
         sub(LOAD, 'class GlbToRegLoader(MemoryInstruction, LoadInstruction):\n'
                   '  _transfer = True\n',
             'class GlbToRegLoader(MemoryInstruction, LoadInstruction):\n'
             '  _transfer = False\n', 1)),
        ('a loader into shared memory writing no tag',
         sub(LOAD, 'class GlbToShrLoader(AbstractShrMemWrite, LoadInstruction):\n'
                   '  _transfer = True\n',
             'class GlbToShrLoader(AbstractShrMemWrite, LoadInstruction):\n'
             '  _transfer = False\n', 1)),
        ('the wait for a copy tagged as the copy',
         sub(Path('src/tensorforge/backend/instructions/memory/__init__.py'),
             '  _transfer = False\n', '  _transfer = True\n', 1)),
    ]),

    # A transfer into registers without a branch: its ragged tail read on
    # every lane, and the next element's flag in the predicate of its loads
    # -- ahead of the predicate they have, into registers only, and not under
    # the explicit vector.
    'ternary': ('tests/test_pir_wrap.py '
                'tests/test_full_lane_tails.py::test_a_transfer_into_registers_reads_its_tail_on_every_lane '
                'tests/test_full_lane_tails.py::test_a_lead_origin_shift_keeps_the_tail_narrow '
                'tests/test_wrap_loads.py::test_the_next_elements_pointer_is_followed_where_its_flag_holds', [
        ('the tail of a transfer into registers in a branch',
         sub(LOAD, '                             full_lane=(self._full_lane_tail(i)\n'
                   '                                        if i == lead_pos else False))]',
             '                             full_lane=False)]', 1)),
        ('the loader reading its tail on every lane whatever the option',
         sub(LOAD, "    if not getattr(opts, 'full_lane_tails', False) or self._lead_width != 1:\n",
             '    if self._lead_width != 1:\n', 1)),
        # The whole box keeps its own answer (`_branch_tail`); every window
        # of it, an image of its own or not, is read on every lane.
        ('a window of the box read on every lane',
         sub(LOAD, '    return self._fresh_window(i, window)\n',
             '    return True\n', 1)),
        ('the flag in a block around a transfer into registers',
         sub(WRAP, '            predicated = (None if self.l.explicit_simd\n'
                   '                          else self._predicated(stmts, cond))\n',
             '            predicated = None\n', 1)),
        ('the flag in the predicate under the explicit vector',
         sub(WRAP, '            predicated = (None if self.l.explicit_simd\n'
                   '                          else self._predicated(stmts, cond))\n',
             '            predicated = self._predicated(stmts, cond)\n', 1)),
        ('the explicit vector not reaching wrap',
         sub(Path('src/tensorforge/backend/pir/pipeline.py'),
             '                             cover=self._cover,\n'
             '                             explicit_simd=pc.explicit_simd,\n',
             '                             cover=self._cover,\n', 1)),
        ("a load's own predicate dropped for the flag",
         sub(WRAP, '            if held is None:\n                return cond\n',
             '            return cond\n', 1)),
        ('a copy into shared memory predicated load by load',
         sub(WRAP, '                if writes(a) and a.space is not MemSpace.REGISTER:\n'
                   '                    return None\n', '', 1)),
    ]),

    # The tail of a transfer into registers that reads the whole box
    # (`Options.register_tails`): `auto` by default -- the branch for one
    # slot on NVIDIA under SPMD alone -- the select and the branch where
    # asked.
    'registertails': ('tests/test_full_lane_tails.py::test_register_tails_is_auto_by_default '
                      'tests/test_full_lane_tails.py::test_a_one_slot_transfer_takes_the_branch_on_nvidia '
                      'tests/test_full_lane_tails.py::test_a_transfer_of_several_slots_keeps_the_select_under_auto '
                      'tests/test_full_lane_tails.py::test_auto_off_nvidia_keeps_the_select '
                      'tests/test_full_lane_tails.py::test_the_explicit_vector_keeps_the_select '
                      'tests/test_full_lane_tails.py::test_a_padded_column_is_read_in_its_branch_whatever_the_mode', [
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

    # A window copied by the tensor memory accelerator: only where the target
    # has one and the operand proves the alignment; the cursor armed ahead of
    # everything behind a barrier, its barrier kept apart; no group, no
    # barrier behind its wait; one stage; and every wait -- the drains and
    # the one behind the loop included -- a wait on the cursor.
    # Windows and runs as block reads (`pir.block_reads`), and runs under SPMD.
    'blockreads': ('tests/test_block_reads.py tests/test_esimd_emitter.py', [
        ('the read of a window behind its first element',
         sub(BLOCKS, '            if head is not None:\n'
                     '                out.append(head)\n'
                     '            part = members.get(id(s))\n'
                     '            if part is not None:\n'
                     '                out.append(part)\n',
             '            part = members.get(id(s))\n'
             '            if part is not None:\n'
             '                out.append(part)\n'
             '            if head is not None:\n'
             '                out.append(head)\n', 1)),
        ('a window\'s elements counted from zero',
         sub(BLOCKS, '                          tuple((x, f - lo) for x, f in st[\'loads\'])))',
             '                          tuple((x, f) for x, f in st[\'loads\'])))', 1)),
        ('a run sliced a lane apart',
         sub(BLOCKS, "                       tuple((x, k * w) for k, x in enumerate(ch['loads']))))",
             "                       tuple((x, k) for k, x in enumerate(ch['loads']))))", 1)),
        ('an SPMD run of three reads',
         sub(BLOCKS, '            size = 1\n'
                     '            while size * 2 <= count:\n'
                     '                size *= 2\n',
             '            size = count\n', 1)),
        ('a predicated read in an SPMD run',
         sub(BLOCKS, '        if not _single_read(x) or len(x.args) != 2:\n',
             '        if x.op != Op.LOAD or len(x.args) != 2:\n', 1)),
        ('a store to its buffer not parting an SPMD run',
         sub(BLOCKS, '        if x.op == Op.STORE and x.args and is_buffer(x.args[0]):\n'
                     '            close(buffer_name(x.args[0], names))\n'
                     '            continue\n'
                     '        if _run_ends(x, MemSpace.GLOBAL) or x.regions:',
             '        if x.op == Op.STORE and x.args and is_buffer(x.args[0]):\n'
             '            continue\n'
             '        if _run_ends(x, MemSpace.GLOBAL) or x.regions:', 1)),
        ('the SPMD run read at a lane\'s own address',
         sub(BLOCKS, '    head = replace(first, target=(vec,), args=(first.args[0], start),',
             '    head = replace(first, target=(vec,),', 1)),
        ('an SPMD run where the sub-group is not the multiplication',
         sub(EMIT, '                or target.sub_group_width(lanes) != lanes):\n',
             '                ):\n', 1, within='Emitter._spmd_run_lanes')),
    ]),

    'bulk': ('tests/test_bulk_copies.py', [
        ('a bulk copy on a part without one',
         sub(TARGET, '        return level is not None and level >= 90\n',
             '        return level is not None and level >= 80\n', 1)),
        ('a bulk copy from a source not proved aligned',
         sub(LOAD, '    if (self._loadsize * elem) % 16 or self._src.linear_align_bytes() < 16:\n',
             '    if (self._loadsize * elem) % 16:\n', 1)),
        ('a bulk copy whatever the option',
         sub(LOAD, "    if not getattr(self._context.get_user_options(), 'bulk_copies', False):\n"
                   '      return False\n', '', 1)),
        ('the cursor armed where it is asked for',
         sub(BUILD, '        body = tuple(self._prologue) + tuple(self._stack[0].body)',
             '        body = tuple(self._stack[0].body)', 1)),
        ('no barrier behind the arming',
         sub(BUILD, '        b.barrier(Participants.BLOCK if who is Participants.ROLE\n'
                    '                  else participants, threads=threads)\n'
                    '        self._prologue += list(b.finish())',
             '        self._prologue += list(b.finish())', 1)),
        ('the barrier sharing bytes with what the body holds after',
         sub(ALLOC, "        if b.arena in tracked and any(w.attr('lifetime') == 'body'",
             "        if False and any(w.attr('lifetime') == 'body'", 1)),
        ('a bulk copy in a group',
         sub(Path('src/tensorforge/backend/pir/asyncmem.py'),
             "    return s.op == Op.COPY_ASYNC and s.counter == 'copy'\n",
             '    return s.op == Op.COPY_ASYNC\n', 1)),
        ('a barrier behind the wait for a bulk copy',
         sub(BARRIERS, "        if completes_on_barrier(s):\n",
             '        if False:\n', 1)),
        ('a second stage for a bulk copy',
         sub(WRAP, "        if any(x.op is Op.COPY_ASYNC and x.counter == 'bulk'\n"
                   '               for x in walk_stmts(tuple(t.pieces))):\n',
             '        if False:\n', 1)),
        ('the wait behind the loop without its cursor',
         sub(WRAP, '                effect=p.wait.effect, accesses=accesses,\n'
                   '                attrs=p.wait.attrs))',
             '                effect=p.wait.effect, accesses=accesses))', 1)),
        ('a wait for a bulk copy without its cursor',
         sub(BUILD, '        if barrier is not None:\n'
                    '            return self.emit(engines.wait_phase(barrier, tokens, accesses))\n',
             '', 1)),
        ('a bulk copy in the pipeline of cp.async',
         sub(TRANSFERS, "    if any(x.op is Op.COPY_ASYNC and x.counter == 'bulk'\n"
                        '           for x in walk_stmts(tuple(t.pieces))):\n'
                        '        return BULK\n', '', 1)),
        ('a drain waiting on no cursor',
         sub(EMIT, "                texts += [f'tensorforge::bulk_wait({c});'\n"
                   '                          for c in self._bulk_cursors]\n',
             '                pass\n', 1)),
        ('a channel kept by an attempt that was discarded',
         sub(BUILD, '        self.on_rollback(undo)\n        return obj\n',
             '        return obj\n', 1)),
    ]),

    # AMD's LDS-DMA: its waits written on vmcnt, the copies it can write.
    'ldsdma': ('tests/test_pir_engines.py', [
        ('a wait for the DMA counting the loads into registers too',
         sub(ASYNCMEM, "        return s.with_attr('count', pinned)\n",
             "        return s.with_attr('count', unified)\n", 1)),
        ('a predicated copy counted behind a wait',
         sub(ASYNCMEM, "    return s.predicate is None and engines.one_to_one(s.attr('engine'))\n",
             "    return engines.one_to_one(s.attr('engine'))\n", 1)),
        ('any destination taken for the lane past a base',
         sub(ENGINES, '    if len(dst) != 1 or not lane_linear(dst[0], defs):\n',
             '    if len(dst) != 1:\n', 1)),
        ('a guard that leaves out the first lane taken',
         sub(ENGINES, '        if not isinstance(cond, tuple) and not lane_prefix(cond, defs):\n',
             '        if False:\n', 1)),
        ('a copy of a narrow multiplication taken',
         sub(ENGINES, '    if threads % wave:\n',
             '    if False:\n', 1, within='lds_dma_refusal')),
        ('a drain in a body of DMA copies written as nothing',
         sub(EMIT, "            if cls == 'all' and self._copy_counter is not None:\n",
             '            if False:\n', 1)),
        ('AMD staging through the DMA whatever the option',
         sub(TARGET, "                or not getattr(options, 'amd_async_copies', False)\n",
             '', 1)),
        ('the interpreter landing every copy at any wait',
         sub(ORACLE, '            keep = tracker.vmcnt_of(stmt)\n',
             '            keep = 0\n', 1)),
        ('the interpreter writing each lane at its own address',
         sub(ORACLE, "        base = base + int(first.ev(dm.group('di')))\n",
             "        base = base + int(self.ev(dm.group('di'))) - self.lane % Races.DMA_WAVE\n", 1)),
        ('the interpreter landing no copy at a block barrier',
         sub(ORACLE, '        if kind == \'barrier\' and tracker.drains(stmt):\n',
             '        if False:\n', 1)),
    ]),

    # What a target is, can and prefers.
    'target': ('tests/test_target.py tests/test_nontemporal.py '
               'tests/test_prefetch.py tests/test_packed_fma.py '
               'tests/test_atomics.py tests/test_sycl_sub_group.py '
               'tests/test_placement.py', [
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

    # An output's element pointer read with `ld.global.cg` on CUDA
    # (`Options.coherent_pointers`): off by default, the written operands
    # alone, CUDA alone, the offset added behind the read, `auto` from
    # compute capability 10 on.
    'coherentpointers': ('tests/test_coherent_pointers.py', [
        ('read-only operands read coherently too',
         sub(PTR, '    if self._table is not None or obj.direction == DataFlowDirection.SOURCE:\n',
             '    if self._table is not None:\n', 1)),
        ('the option read as on',
         sub(PTR, "    if mode == 'never':\n      return None\n    hw = self._context.target.hw\n",
             '    hw = self._context.target.hw\n', 1)),
        ('auto below compute capability 10 reading coherently',
         sub(PTR, '                               and (hw.sm_level() or 0) >= 100):\n',
             '                               and (hw.sm_level() or 0) >= 90):\n', 1)),
        ('auto read as never',
         sub(PTR, "    if mode == 'auto' and not (str(hw.vendor).lower() == 'nvidia'\n",
             "    if mode == 'auto' and (str(hw.vendor).lower() == 'nvidia'\n", 1)),
        ('a boolean read as auto',
         sub(OPTIONS, "  if value is True:\n    return 'always'\n  if value is False:\n    return 'never'\n"
                      "  mode = str(value).strip().lower()\n  if mode not in COHERENT_POINTERS:\n",
             "  if value is True:\n    return 'auto'\n  if value is False:\n    return 'never'\n"
             "  mode = str(value).strip().lower()\n  if mode not in COHERENT_POINTERS:\n", 1)),
        ('auto taking an output the kernel only accumulates into',
         sub(PTR, "    if mode == 'auto' and not getattr(obj, 'assigned', False):\n      return None\n",
             '', 1)),
        ('an accumulation taken for an assignment',
         sub(Path('src/tensorforge/generators/descriptions.py'),
             '  if not add:\n    tensor.assigned = True\n', '  tensor.assigned = True\n', 1)),
        ('no write taken for an assignment',
         sub(Path('src/tensorforge/generators/descriptions.py'),
             '  if not add:\n    tensor.assigned = True\n', '  pass\n', 1)),
        ('CUDA without the coherent read',
         sub(CUDA_LEXIC, "    return (f'reinterpret_cast<{elem} *>(__ldcg(reinterpret_cast<'\n",
             "    return None\n    return (f'reinterpret_cast<{elem} *>(__ldcg(reinterpret_cast<'\n", 1)),
        ("HIP taking CUDA's coherent read",
         sub(HIP_LEXIC, '  def coherent_entry(self, entry, elem):\n    # `__ldcg` is',
             '  def _coherent_entry(self, entry, elem):\n    # `__ldcg` is', 1)),
        ('the offset dropped',
         sub(PTR, "      return self._element_pointer(f'({coherent} + ({sub}{offset}{extra}))')\n",
             "      return self._element_pointer(f'({coherent})')\n", 1)),
    ]),

    # What a descriptor states beyond what the builders take, rewritten.
    'legalize': ('tests/test_legalize.py', [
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

    # A product over blocks of rows, stored in its blocks (`legalize.
    # _stacked_rows`, `Tensor.row_blocks`): which products the rule restates,
    # what it makes of them, where each address path puts a cell, and what
    # refuses an output in blocks.  Each mutation has a test of its own, in the
    # quick half of the tests (the oracle's are test_row_blocks_oracle.py).
    'rowblocks': ('tests/test_row_blocks.py', [
        ('an accumulation restated',
         sub(LEGALIZE, '  if d.add:\n    return None\n  target = [list(t)',
             '  if False:\n    return None\n  target = [list(t)', 1)),
        ('a tensor another descriptor names restated',
         sub(LEGALIZE, '  if any(uses.get(id(t)) != 1 for t in mine):',
             '  if False:', 1)),
        ('a window restated as the whole',
         sub(LEGALIZE, '          and list(map(int, view.bbox.upper())) == shape\n',
             '', 1)),
        ('a slice restated as the whole',
         sub(LEGALIZE, '          and not any(int(o) for o in view.offset) and not view.sliced\n',
             '', 1)),
        ('the faces on another axis restated',
         sub(LEGALIZE, '      or target[:2] != [[0, 2, -1], [-1, 1]]\n', '', 1)),
        ('a permuted operand restated',
         sub(LEGALIZE, '      or permute[:2] != [[0, 1, 2], [0, 1]]):',
             '      ):', 1)),
        ('rows or blocks of another count restated',
         sub(LEGALIZE, '  if ((int(c.tensor.shape[0]), int(c.tensor.shape[2])) != (rows, blocks)\n',
             '  if (False\n', 1)),
        ('the operator\'s numbers reshaped in C order',
         sub(LEGALIZE, '(rows * blocks, depth), order=\'F\'))',
             '(rows * blocks, depth), order=\'C\'))', 1)),
        ('the destination left column-major',
         sub(LEGALIZE, '  blocked.row_blocks = (rows, columns)\n', '', 1)),
        ('the reader keeping the tensors legalizing restated',
         sub(YATETO, 'if held is None or held is getattr(tensor, \'restates\', None):',
             'if held is None:', 1)),
        ('the blocks mapped as one column-major matrix',
         sub(TENSOR, '            return tuple(slot // (rows * columns) * rows + slot % rows\n'
                     '                         + height * (slot // rows % columns)\n',
             '            return tuple(slot\n', 1)),
        ('blocks that do not tile the box taken',
         sub(TENSOR, '                or columns != box[1]):', '                or False):', 1)),
        ('an ordered tensor given blocks',
         sub(TENSOR, '        if self._storage_order is not None:\n'
                     '            raise GenerationError(\n'
                     '                f\'Tensor {self.alias}: a storage order and row blocks',
             '        if False:\n'
             '            raise GenerationError(\n'
             '                f\'Tensor {self.alias}: a storage order and row blocks', 1)),
        ('two tensors in other blocks taken as one',
         sub(TENSOR, '        is_similar &= self.row_blocks == getattr(other, \'row_blocks\', None)\n',
             '', 1)),
        ('the blocks not stated again behind a build',
         sub(ANTIUNIFY, "'packing', 'packing_table', 'packing_table_param',\n"
                        "                  'row_blocks')",
             "'packing', 'packing_table', 'packing_table_param')", 1)),
        ('the per-element kernel addressing the blocks column-major',
         sub(SYM, '      blocks = self._row_blocks(index, writer)\n      if blocks is None:\n',
             '      blocks = self._row_blocks(index, writer)\n      if True:\n', 1)),
        ('the text address of the blocks column-major',
         sub(SYM, '      blocks = self._row_blocks(index)\n      if blocks is not None:\n',
             '      blocks = self._row_blocks(index)\n      if False:\n', 1)),
        ('a vector of rows stored into the blocks',
         sub(SYM, ' or len(index) != 2 or lead_width_of(index) != 1\n',
             ' or len(index) != 2\n', 1)),
        ('an explicit vector stored into the blocks',
         sub(SYM, '            or (_explicit_simd_writer(writer)\n'
                  '                and any(_spreads(i) for i in index))):',
             '            ):', 1)),
        ('the group\'s stores addressing the blocks column-major',
         sub(ME_SECTION, '    blocks = getattr(tensor, \'row_blocks\', None)\n'
                         '    if blocks is None:\n',
             '    blocks = None\n    if blocks is None:\n', 1)),
        ('wgmma\'s rows past a block\'s end kept in it',
         sub(ME_SECTION, '    if edge < bound:\n', '    if False:\n', 1)),
        ('a wide lead over the blocks',
         sub(LANES, '        if getattr(tensor, \'row_blocks\', None) is not None:\n'
                    '            return 0\n', '', 1)),
        ('an element surface over the blocks',
         sub(EBLOCKS, "'storage_surface', 'packing', 'row_blocks'):",
             "'storage_surface', 'packing'):", 1)),
        ('a stack of elements over the blocks',
         sub(STACKING, '    if t.row_blocks is not None:\n', '    if False:\n', 1)),
        ('the lanes form over the blocks',
         sub(ME_GROUP, '        return None, blocked\n    if section.chained:\n'
                       '        return _chained_plan(section, context)',
             '        pass\n    if section.chained:\n'
             '        return _chained_plan(section, context)', 1)),
        ('the slot form over the blocks',
         sub(ME_GROUP, '        return None, blocked\n    target = context.target\n',
             '        pass\n    target = context.target\n', 1)),
        ('the high-order tile over the blocks',
         sub(ME_GROUP, '        return blocked\n    steps = [s for s in section.steps if s.lowering',
             '        pass\n    steps = [s for s in section.steps if s.lowering', 1)),
        ('bulk reductions over the blocks',
         sub(ME_GROUP, '        return blocked\n    if step.assigns:',
             '        pass\n    if step.assigns:', 1)),
    ]),

    # An elementwise operation as one typed statement, spelled per target.
    'math': ('tests/test_math_op.py', [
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

    # The transfer for the next element, issued across the back edge.
    'wrap': ('tests/test_pir_wrap.py tests/test_pass_pipeline.py', [
        ('a binding a kept binding reads dropped',
         sub(WRAP, '    pending = list(read)\n', '    pending = []\n', 1)),
        ('the tail fetches the element the iteration computes',
         sub(WRAP, '        tail_copy.given(l.k, l.next)',
             '        tail_copy.given(l.k, l.k)', 1)),
        ('the distance ignored',
         sub(WRAP, '            if count.get(key, 0) < (distance if asked is None else asked[1]):',
             '            if count.get(key, 0) < (1 if asked is None else asked[1]):', 1)),
        ('a buffer another statement writes moved all the same',
         sub(WRAP, "            if any(writes(a) and same(a.base, d) for a in x.accesses):\n"
                   "                raise Refusal('the buffer is written by more than this '",
             "            if False:\n"
             "                raise Refusal('the buffer is written by more than this '", 1)),
        ('a shared transfer moved across a barrier ahead of it',
         sub(WRAP, '            if t.shared and (x.op is Op.BARRIER or x.effect & Effect.BARRIER):',
             '            if False:', 1)),
        ('a shared tail ahead of the barrier that fences it',
         sub(WRAP, '            rest[closing + 1:closing + 1] = tails_shared',
             '            rest[closing:closing] = tails_shared', 1)),
        ('the masked path leaves the copy it skipped the wait of in flight',
         sub(WRAP, '            if waits and not lift:\n                # A masked element skips',
             '            if False:\n                # A masked element skips', 1)),
        ('an element\'s own pointer followed under no flag',
         sub(WRAP, '            if p.owns_pointer and peel_flag is not None:',
             '            if False:', 1)),
        ('a loop rewritten without a cloned dependency handed back unchanged',
         sub(WRAP, '    if not rewritten:\n        return given',
             '    if not copied:\n        return given', 1)),
        ('a second stage taken from the element',
         sub(WRAP, "            following = b.op('bitxor', INDEX, stage, 1, hint='stageNext')",
             "            following = b.op('bitxor', INDEX, l.k, 1, hint='stageNext')", 1)),
        ('the stage never advanced',
         sub(WRAP, '            yielded.append(following)',
             '            yielded.append(carried[-1])', 1)),
        ('a copy into the second stage left at the tail',
         sub(WRAP, '                heads += tail\n            elif l.early and l.guard_at is None:',
             '                tails_shared.extend(tail)\n            elif l.early and l.guard_at is None:', 1)),
        ('the masked path drains behind a copy at the head',
         subs(WRAP, ('            if waits and not lift:',
                     '            if waits:'),
              ('            if (waits and not lift) or masked_arm:',
               '            if waits or masked_arm:'))),
        ('the stage read declared dead where the other is filled',
         sub(WRAP, "                tail = [x for x in tail if not (\n"
                   "                    x.op is Op.MARK and x.attr('mark') == 'defines')]",
             "                tail = list(tail)", 1)),
        ('loads and stores given a second stage',
         sub(WRAP, "        if not tokens:\n            return ('its copies are loads and stores",
             "        if False:\n            return ('its copies are loads and stores", 1)),
        ('the stage of a window not spelled',
         sub(EMIT, '                    off = off.format(*(self.operand(a) for a in s.args))',
             '                    pass', 1)),
        ('a counted loop left as it is',
         sub(WRAP, "        if counted(s) and (kind == 'run' or transfers(s.regions[0].body)):",
             "        if False:", 1)),
        ('the trip after the last one fetched',
         sub(WRAP, "    following = b.op('select', counter.type, inside, ahead, counter,\n"
                   "                     hint='trip')",
             "    following = ahead", 1)),
        ('a counted loop wrapped again as a batch loop',
         sub(WRAP, "                or s.attr('first') is None or id(s) in done):",
             "                or s.attr('first') is None):", 1)),
        ('a value its consumer spells twice inlined',
         sub(EMIT, '        out = [(a, times.get(i, 1)) for i, a in enumerate(s.args)',
             '        out = [(a, 1) for i, a in enumerate(s.args)', 1)),
    ]),

    # Any loop whose trips are counted, and not only a merged run's: moved in
    # by `move` and `wrap` alike, the innermost first, a transfer's own hops
    # left alone.
    'counted': ('tests/test_counted_loops.py '
                'tests/test_pir_move.py::test_any_counted_loop_loses_what_every_trip_does_alike '
                'tests/test_pir_move.py::test_a_loop_that_may_not_run_keeps_its_transfers', [
        ('a counted loop no run was rolled into passed over',
         sub(AHEAD, "    if s.op is not Op.FOR or not s.regions or s.attr('next') is not None:",
             "    if s.op is not Op.FOR or not s.regions or s.attr('next') is not None or not s.attr('rolled'):", 1)),
        ('a loop that may not run taken for a counted one',
         sub(AHEAD, '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0\n'
                    '            and lo < hi)',
             '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0)', 1)),
        ('a loop over bounds known at run time taken for a counted one',
         sub(AHEAD, '    return (all(isinstance(x, int) for x in (lo, hi, step)) and step > 0\n'
                    '            and lo < hi)',
             '    return (isinstance(step, int) and step > 0\n'
             '            and (not all(isinstance(x, int) for x in (lo, hi)) or lo < hi))', 1)),
        ("a transfer's own hops wrapped",
         sub(WRAP, "            if id(s) in pieces:\n                # A transfer's own loop",
             "            if False:\n                # A transfer's own loop", 1)),
        ('the outer loop first',
         sub(WRAP, "        regions = []\n        for r in s.regions:\n            inner, changed = _runs(",
             "        regions = []\n        for r in (() if counted(s) else s.regions):\n            inner, changed = _runs(", 1)),
        ('a reduction without a transfer reported',
         sub(WRAP, "        if counted(s) and (kind == 'run' or transfers(s.regions[0].body)):",
             "        if counted(s):", 1)),
        ('the loop itself taken for what stands around it',
         sub(WRAP, '            around = tuple(x for x in body if x is not held)\n',
             '            around = tuple(body)\n', 1)),
    ]),

    # A loop over groups of rows, one group ahead: from the group's index
    # one stride on, each row's element bound again from it, the first group
    # named by the loop and clamped into the batch.
    'grouped': ('tests/test_group_wrap.py '
                'tests/test_wrap_loads.py::test_a_loop_over_groups_of_rows_is_wrapped_a_group_ahead', [
        ("the element one stride on taken for the group's index",
         sub(WRAP, "            self.next_stmts, self.next = self.successor(self.k, 'groupNext')",
             "            self.next = loop.attr('next')", 1)),
        ('the element the group binds kept for the next group',
         sub(WRAP, '            self.element = self.k\n            self.flag_word = None\n',
             '            self.flag_word = None\n', 1)),
        ("a group's pointer followed under the flag of the group's index",
         sub(WRAP, '            self.element = self.k\n            self.flag_word = None\n',
             '            self.element = self.k\n', 1)),
        ('a loop over groups of rows naming no first group',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             '                         peel_index=self._first_group(writer, start),\n',
             '', 1)),
        ('the first group taken where it is past the end',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        first = writer.op('select', SIZE, inside, begin, 0,\n"
             "                          hint=f'{self._group_batch()}First')",
             '        first = begin', 1)),
    ]),

    # An element's own pointer a copy at the head follows, read an iteration
    # earlier and carried: the loop starting with the second element's, the
    # head reading the one after next, the copy following the carried one --
    # and only there.
    'pointerstage': ('tests/test_pointer_stage.py '
                     'tests/test_pir_wrap.py::test_a_pointer_the_copy_at_the_head_follows_rides_the_loop '
                     'tests/test_pir_wrap.py::test_a_pointer_nothing_follows_at_the_head_has_no_stage', [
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

    # An element's entry of the index list read once and carried across the
    # batch loop: the next element's entry carried, the peel's starting the
    # loop, nothing carried that nothing reads, a stack's elements each their
    # own, the entry after next read once for the staged pointers -- and the
    # switch that turns all of it off.
    'carryindex': ('tests/test_carry_element_index.py -n 6', [
        ("the element's own entry carried instead of the next one's",
         sub(WRAP, '            yields.append(ahead)\n',
             '            yields.append(held)\n', 1)),
        ("the loop started with the next element's entry, not the peel's",
         sub(WRAP, '            inits.append(first)\n',
             '            inits.append(ahead)\n', 1)),
        ('an entry carried where nothing left in the body reads it',
         sub(WRAP, '            if (not plain or id(s) not in alive or first is None\n',
             '            if (not plain or first is None\n', 1)),
        ("a stack's elements reading its first element's entry",
         sub(BATCHLOOP, 'GetElementPtr.list_entry(stacking.element(k, e)),',
             'GetElementPtr.list_entry(stacking.element(k, 0)),', 1)),
        ('the entry after next read again for every pointer staged',
         sub(WRAP, '            fetch = ahead_copy.stmts(_unseen(reads, ahead_copy), named=True)\n',
             '            fetch = ahead_copy.stmts(reads, named=True)\n', 1)),
        ('the switch ignored',
         sub(BATCHLOOP, "                              .carry_element_index) == 'never'\n",
             "                              .carry_element_index) == 'off'\n", 1)),
    ]),

    # Whether the loop carries an entry (`pir.entries`): the rule kept, the
    # peak a stretch and not a statement, the reader looked for through the
    # bindings and through a store's symbol.
    'carrydistance': ('tests/test_carry_element_index.py -n 6', [
        ('every entry the body reads carried, the rule ignored',
         sub(WRAP, "            if l.carry == 'auto':\n",
             "            if False:\n", 1)),
        ('the peak taken for the one statement at the maximum',
         sub(ENTRIES, 'SCARCE = 0.9\n', 'SCARCE = 1.0\n', 1)),
        ('a binding taken for the reader of the entry',
         sub(ENTRIES, '        if _binds_address(x):\n', '        if False:\n', 1)),
        ("a store's destination not read through its symbol",
         sub(ENTRIES, '    if names and any(not isinstance(a, Value)\n',
             '    if False and any(not isinstance(a, Value)\n', 1)),
        ('the stretch judged by the pressure at its reader alone',
         sub(ENTRIES, '        return max(self._curve[:j + 1]) < self._scarce\n',
             '        return self._curve[j] < self._scarce\n', 1)),
    ]),

    # An accumulated output's read one element ahead (`Options.wrap_outputs`):
    # the request its image makes -- for an output the caller hands in --, what
    # the pass does with it under each mode, the exposure, and the price -- the
    # step, the file, the image, the block -- with the probing build standing
    # where it does not pay and built again, taking the reads, where it does.
    'wrapoutputs': ('tests/test_wrap_outputs.py -n 4', [
        ('the output never asks for its read',
         sub(MLB, '      registerAlloc.ahead = ahead\n', '      pass\n', 1)),
        ('the request at the distance the pass has',
         sub(WRAP, 'WRAP_OUTPUT = (1, 1 << 16)\n', 'WRAP_OUTPUT = (1, 1)\n', 1)),
        ('never taking the read all the same',
         sub(WRAP, "                if (self.kind is not None or self.outputs == 'never'\n",
             '                if (self.kind is not None\n', 1)),
        ("a read the distance takes priced as an output's",
         sub(WRAP, '                        or count.get(key, 0) < distance):\n',
             '                        ):\n', 1)),
        ('auto taking a read the element reads more behind',
         sub(WRAP, '        if t is not found[-1]:\n', '        if False:\n', 1)),
        ('auto taking a read nothing prices',
         sub(WRAP, "        if self.price is None:\n"
                   "            raise Refusal('nothing prices its image here')\n",
             '        if self.price is None:\n            return\n', 1)),
        ('the step left out of the price',
         sub(ABSTR, '    if blocks(before) > blocks(ceiling):\n',
             '    if False:\n', 1)),
        ('the file left out of the price',
         sub(ABSTR, '    if after > ceiling:\n', '    if False:\n', 1)),
        ('the image left out of the price',
         sub(ABSTR, '    why = (price(out, max(probed.images)) if price is not None\n',
             '    why = (price(out, 0) if price is not None\n', 1)),
        ('a body that does not pay built again, taking the reads',
         sub(ABSTR, '    if why is not None:\n      if metrics is not None',
             '    if False:\n      if metrics is not None', 1)),
        ('a body that pays not built again',
         sub(ABSTR, '    context.outputs_take = True\n',
             '    return out\n    context.outputs_take = True\n', 1)),
        ('the probing build taking the reads',
         sub(ABSTR, '    return None if self.take else self.PROBED\n',
             '    return None\n', 1)),
        ('an output an earlier section wrote asking for its read',
         sub(MLB, "    if getattr(tensor, 'written_before', False):\n"
                  "      return None\n", '', 1)),
        ('what an earlier section wrote forgotten',
         sub(GEN, '        tensor.written_before = any(w < position for w in where)\n',
             '        tensor.written_before = False\n', 1)),
        ('the block taken for its lanes',
         sub(GEN, '        block_threads=self._num_threads * (obj.get_mults_per_block() or 1),',
             '        block_threads=self._num_threads,', 1)),
    ]),

    # `wrap_outputs='auto'` confirmed by the target's compiler: the twin
    # without the reads built and both compiled, each read by its kernel's
    # own entry, the reads kept within the spill stores' slack and the
    # blocks under the warps' floor, the static price where no compiler is
    # found or it fails -- with the compiler stood in for.
    'outputscheck': ('tests/test_wrap_outputs_check.py '
                     'tests/test_toolchain.py::test_ptxas_output_is_read '
                     'tests/test_toolchain.py::test_ptxas_entries_are_read_apart -n 4', [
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

    # The launch-control traversal reading the next element off the queue
    # at the top: the transfer for it, the peel ahead of the loop, one guard
    # for the size and the mask, the copies it cannot carry left where they
    # are -- and the host oracle's queue and hand-off.
    'lookahead': ('tests/test_launch_control.py', [
        ('the transfer moved ahead for this element again',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        loop._next_index = builder.op('select', SIZE, valid, element, held,",
             "        loop._next_index = builder.op('select', SIZE, valid, held, held,", 1)),
        # Not the first element bound inside the loop's frame instead: under
        # the generator the section binds it ahead of the loop, and both
        # frames answer with that binding (`BatchLoop._prologue_element`).
        ('the queue loop naming no first element for the peel',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             '        peel = self._peel_index(builder) if lookahead else None\n',
             '        peel = None\n', 1)),
        ('the size left out of the element guard',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "                'const bool allowed', f'{{0}} < {self._num_elements()} && '\n"
             "                f'{read}', BOOL, None, args=(loop.induction,),",
             "                'const bool allowed', f'{read}', BOOL, None,\n"
             "                args=(loop.induction,),", 1)),
        ('a copy the queried loop cannot carry moved ahead',
         sub(WRAP, '        if tokens and not self.strided:\n',
             '        if False:\n', 1)),
        ('the flags made to ride a queried loop',
         sub(WRAP, '        carry = (l.flag_word is not None and l.guard_at is not None\n'
                   '                 and l.strided)',
             '        carry = (l.flag_word is not None and l.guard_at is not None)', 1)),
        ('a queried loop with the wrap refused at depth two',
         sub(GEN, '          and self._launch_control_depth < 2):',
             '          and self._launch_control_depth < 3):', 1)),
        ("the oracle's hand-off no barrier",
         sub(ORACLE, "        r'|^cooperative_groups::this_grid\\(\\)\\.sync\\('\n"
                     "        r'|.*\\blaunchCursor\\d+\\.next\\s*\\(')",
             "        r'|^cooperative_groups::this_grid\\(\\)\\.sync\\(')", 1)),
        ("the oracle's queue answering the element after next",
         sub(ORACLE, '        return self.launches[self.at] if self.at < len(self.launches) else -1',
             '        return (self.launches[self.at + 1]\n'
             '                if self.at + 1 < len(self.launches) else -1)', 1)),
    ]),

    # Whom a barrier meets, in the host oracle: a warp's lanes, the warps of
    # one named barrier, or the block -- and everyone it waits for arriving.
    'barrierreach': ('tests/test_races.py tests/test_rank0_operands.py', [
        ('a warp barrier meeting every lane that executes it',
         sub(ORACLE, "        if reach[0] == 'block':\n"
                     "            return [(lanes, self.interps, {})]\n",
             "        if reach[0] in ('block', 'warp'):\n"
             "            return [(lanes, self.interps, {})]\n", 1)),
        ('a lane that skips a barrier never missed',
         sub(ORACLE, '                if missing:\n'
                     '                    tracker.arrival(missing[0], len(present))',
             '                if False:\n'
             '                    tracker.arrival(missing[0], len(present))', 1)),
        ('a count the warps do not fill never noticed',
         sub(ORACLE, '                if counted != len(warps) * warp:',
             '                if False:', 1)),
        ("a warp barrier's mask read as the whole warp",
         sub(ORACLE, "            mask_of = (lambda it: int(it.ev(reach[1])) & 0xffffffff) \\\n"
                     "                if reach[1] else (lambda it: 0xffffffff)",
             "            mask_of = (lambda it: 0xffffffff)", 1)),
        ('an operand passed by value read as a pointer',
         sub(ORACLE, '        env.setdefault(name, mem.read(name, 0))',
             '        pass', 1)),
    ]),

    # A block holds no more multiplications than it has barriers for, and
    # the barrier behind a bulk copy's arming is the multiplication's own.
    'barrierbudget': ('tests/test_barrier_scope.py tests/test_stage_members.py', [
        ('no limit on the named barriers',
         sub(TARGET, '            return self.lexic.NAMED_BARRIERS - 1\n',
             '            return None\n', 1)),
        ('the stage group past the named barriers',
         sub(GEN, '    if limit is not None and group > limit:\n',
             '    if False:\n', 1)),
        ("the bulk copy's barrier a multiplication's at any width",
         sub(LOAD, '        participants=SyncThreads(self._context,\n'
                   '                                 self._num_threads).participants(),\n',
             '', 1)),
        ('a barrier of one multiplication spelled where it has none',
         sub(ENGINES, '        if sync_mult is not None and not sync_mult(obj.threads):',
             '        if False:', 1)),
        ('the finished body not weighed against the block',
         sub(GEN, '    self._check_barriers(body, index)\n', '', 1)),
        ('a block of any size taken for one the target meets apart',
         sub(PASSES, '    if separable is None or mults_per_block <= separable:\n'
                     '        return []\n',
             '    return []\n', 1)),
        ("a block barrier taken for a multiplication's",
         sub(ENGINES, '    if any(obj.per_mult for obj in objects(body)):',
             '    if any(True for obj in objects(body)):', 1)),
        ('a barrier inside a loop not seen',
         sub(ENGINES, '    for s in walk_stmts(tuple(body)):\n'
                      '        if s.op in REGISTRY:',
             '    for s in tuple(body):\n'
             '        if s.op in REGISTRY:', 1)),
        ('a fold over every lane taken for one over some',
         sub(CROSSLANE, '        if width >= self._num_threads and not writer._explicit_simd():',
             '        if False:', 1)),
        ('a fold over some lanes taken for one over every lane',
         sub(CROSSLANE, '        if width >= self._num_threads and not writer._explicit_simd():',
             '        if not writer._explicit_simd():', 1)),
        ('a fold over every lane as lane-varying as what it folds',
         sub(BUILD, '                       uniform=max(Uniformity.MULT, _join((value,))),\n',
             '                       uniform=_join((value,)),\n', 1)),
    ]),

    # A merged run's members streamed through the shards: the copy written
    # out pass by pass, the lanes past the end of its last pass back on their
    # first, and the shards as long as the members are stored, not as their
    # box or the stand-in's.
    'members': ('tests/test_stage_members.py', [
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

    # Groups that change places across a loop's back edge are no steady
    # state.
    'swap': ('tests/test_loop_carried.py', [
        ('a steady state told by how many groups are in flight',
         sub(ASYNCMEM, '                and _carried(trial, s).same(entry))',
             '                and len(trial.outstanding) == len(entry.outstanding))', 1)),
    ]),

    # A carried copy retired early by a younger wait leaves the loop's
    # pipeline steady.
    'steady': ('tests/test_loop_carried.py', [
        ('an iteration that leaves a carried group retired out of balance',
         sub(ASYNCMEM, '               and _settles(trial, entry, s))',
             '               and False)', 1)),
        ('the shorter state carried on behind the loop',
         sub(ASYNCMEM, '    if settled:\n        # The longer of the two states',
             '    if False:\n        # The longer of the two states', 1)),
    ]),

    # What a trip of a counted loop reads in place, read into registers a
    # trip ahead.
    'trips': ('tests/test_trip_reads.py', [
        ('a loop unrolled whole gathered',
         sub(TRIPS, "        if counted(s) and s.attr('unroll') is not True:",
             '        if counted(s):', 1)),
        ('a load all lanes read alike taken into a register array',
         sub(TRIPS, '        if value.uniformity is not Uniformity.LANE:',
             '        if False:', 1)),
        ('a load from a buffer the loop writes taken',
         sub(TRIPS, '        if unknown or any(_key(a.base) in written for a in x.accesses):',
             '        if False:', 1)),
        ('an index the loop loads computed again for the next trip',
         sub(TRIPS, '        if d is None or not glue(d):\n            return None',
             '        if d is None:\n            return None', 1)),
        ('the slots read where the loads stood',
         subs(TRIPS,
              ('    declare: List[Stmt] = []\n'
               '    moved = {id(d) for _, deps in found for d in deps}\n',
               '    declare: List[Stmt] = []\n    placed = {}\n'
               '    moved = {id(d) for _, deps in found for d in deps}\n'),
              ('            head.extend(built[:-1])\n'
               '            head.append(replace(built[-1], target=(x.target[0],)))\n',
               '            placed[id(x)] = tuple(built[:-1]) + (\n'
               '                replace(built[-1], target=(x.target[0],)),)\n'),
              ('    rest = [x for x in stmts if id(x) not in moved]\n',
               '    rest = [y for x in stmts for y in placed.get(id(x), ())\n'
               '            or ((x,) if id(x) not in moved else ())]\n'))),
        ('the reads gathered without the wrap that fills them',
         sub(PIPE, '        if self._trip_reads and not pc.explicit_simd:',
             '        if False:', 1)),
        ('a trip gathered however many loads it reads',
         sub(TRIPS, '    if len(found) > TRIP_SLOTS:', '    if False:', 1)),
    ]),

    # What a trip of a counted loop reads in place, copied into the
    # multiplication's shared memory a shard a trip.
    'tripshards': ('tests/test_trip_shards.py', [
        # Not the target's gate in `Generator._trip_spec` (asynchronous
        # staging and a copy path): where it says no, a later check does as
        # well -- sm_70 has no copy size, and gfx942 builds no shard with the
        # gate or without, at 32 and 64 lanes and with the operators read in
        # place -- so taking it out changes no build there is to test.
        ('a predicate the lanes decide left out of the span',
         sub(TRIPS, "            if reach <= {'x', counter.id}:",
             '            if False:', 1)),
        ('a run that does not move by a step taken',
         sub(TRIPS, '        if lo != first + k * step or hi - lo + 1 != count:',
             '        if False:', 1)),
        ('the lanes past the run copying past it',
         sub(TRIPS, "            within = (copy.op('min', INDEX, at, count - 1, hint='hop')\n"
                    "                      if (hop + 1) * threads > count else at)",
             '            within = at', 1)),
        ('the shards taken behind the register array',
         subs(PIPE,
              ('        if self._trip_shards is not None and not pc.explicit_simd:\n'
               '            pc.body = trip_shards(pc.body, self._scratch, report=self._report,\n'
               '                                  **self._trip_shards)\n', ''),
              ('            pc.body = trip_reads(pc.body, self._scratch, report=self._report)\n',
               '            pc.body = trip_reads(pc.body, self._scratch, report=self._report)\n'
               '        if self._trip_shards is not None and not pc.explicit_simd:\n'
               '            pc.body = trip_shards(pc.body, self._scratch, report=self._report,\n'
               '                                  **self._trip_shards)\n'))),
    ]),

    # Several consecutive elements of the batch in one multiplication.
    'stack': ('tests/test_stack_elements.py', [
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

    # The stack and the width of the matrix instruction as the tuner's knobs,
    # and the bound per element they are weighed by.
    'tune': ('tests/test_autotune.py tests/test_matrix_columns.py '
             'tests/test_stack_elements.py', [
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

    # Barrier placement keeps what it found for a statement and a state; a
    # memo keyed by less than both answers for another one.
    'barrierwalks': ('tests/test_pir_barriers.py tests/test_ternary.py', [
        ('a construct placed once whatever the state it arrives with',
         sub(BARRIERS, '        key = (id(s), state.frozen(), level)\n',
             '        key = (id(s), level)\n', 1)),
        ('the hazards on the way into a construct found once whatever the state',
         sub(BARRIERS, '        key = (id(s), state.frozen())\n',
             '        key = id(s)\n', 1)),
        ("one statement's accesses taken for every other's",
         sub(BARRIERS, '        hit = self._accesses.get(id(s))\n',
             '        hit = next(iter(self._accesses.values()), None)\n', 1)),
        ('an access no barrier reaches counted at every pass',
         sub(BARRIERS, '                        unfenced.add(id(inner))\n',
             '                        unfenced.add(len(unfenced))\n', 1)),
    ]),

    # The row of the block read once as the wave's, where every
    # multiplication is a whole number of waves, and the element pointers
    # with it; the compile reads the first lane only of its own whole waves.
    'waveuniform': ('tests/test_wave_uniform.py', [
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
    'wavewidth': ('tests/test_wave_width.py', [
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

    # The arrays of pointers and the flags promised unwritten and unaliased
    # in the kernel's prototype, the launcher's left as the interface has it.
    'restrictarrays': ('tests/test_restrict_arrays.py', [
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
         sub(KPARAMS, "        return (self.name if self._kernel_type(lexic) is None\n"
             "                else f'{self.name}Arg')",
             '        return self.name', 1)),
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

    # The multiplications of a wave driven through the batch loop together
    # where only the caller asks for it.
    'wavegroups': ('tests/test_wave_group_traversal.py', [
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
    'grouprows': ('tests/test_wave_uniform_group_rows.py tests/test_pir_rows.py', [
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

    # The cache hints for the element the loop reaches next.
    'prefetch': ('tests/test_pir_prefetch.py tests/test_prefetch_batch.py '
                 'tests/test_prefetch_data.py', [
        ('the entry asked for at the element\'s own index',
         sub(PREFETCH, '            b.prefetch(base, self.l.next, level=self.level)',
             '            b.prefetch(base, self.l.element, level=self.level)', 1)),
        ('an entry asked for once per binding reading it',
         sub(PREFETCH, '            if id(base) in seen:\n                continue\n',
             '', 1)),
        ('the data asked for of the element itself',
         sub(PREFETCH, '        clone.given(self.l.element, self.l.next)',
             '        clone.given(self.l.element, self.l.element)', 1)),
        ('what binds the element copied for its successor',
         sub(AHEAD, '        inner = {self.element.id}', '        inner = set()', 1)),
        ('a hint per element rather than per line',
         sub(PREFETCH, '        per = max(1, self.line_bytes // elem)',
             '        per = 1', 1)),
        ('an element\'s own pointer followed under no flag',
         sub(PREFETCH, '        if tails and owns and l.flag_word is not None:',
             '        if False:', 1)),
        ('the flag named as the wrap names its own',
         sub(PREFETCH, "'allowed_hint'", "'allowed_next'", 1)),
        ('the tail behind the barrier closing the iteration',
         sub(PREFETCH, '            body[closing:closing] = tails',
             '            body[closing + 1:closing + 1] = tails', 1)),
        ('the head ahead of what it reads',
         sub(PREFETCH, '        at = behind_defs(body, head)', '        at = 0', 1)),
        ('what the element stores ahead of reading it back asked for',
         sub(PREFETCH, '                    written.get(_buffer(a.base), at) < at\n',
             '                    False\n', 1)),
        ('what the element stores asked for until it is stored',
         sub(PREFETCH, '                    written.get(_buffer(a.base), at) < at\n',
             '                    _buffer(a.base) in written\n', 1)),
        ('a compressed operand asked for over its view',
         sub(Path('src/tensorforge/backend/instructions/ptr_manip.py'),
             "              or not getattr(tensor, 'is_dense', lambda: True)()]\n",
             "              or False]\n", 1, within='GetElementPtr._extent')),
    ]),

    # How far a read through the pointer a merged run selects may go.
    'tableextent': ('tests/test_operand_table.py', [
        ('a sparse member taken for its box',
         sub(PTR, "          or not getattr(obj, 'is_dense', lambda: True)()):",
             "          or False):", 1, within='DeclareOperandTable._extent')),
        ('the first member taken for the largest',
         sub(PTR, '      out = max(out, extent)\n',
             '      out = extent if out == 1 else out\n', 1)),
    ]),

    'equiv': ('tests/test_access_equiv.py', [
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
         sub(EQUIV, r"_SUFFIX = re.compile(r'\b(\d+)_[iu]\d+\b')",
             r"_SUFFIX = re.compile(r'\b(\d+)_NOMATCH\b')")),
        ('an unparseable subscript silently downgrades to text',
         sub(EQUIV, '        raise ValueError(',
             "        return re.sub(r'\\s+', '', text)\n        raise ValueError(")),
        ('identity folding dropped',
         sub(EQUIV, '        if isinstance(node.op, ast.Add):', '        if False:')),
        ('definitions never expand, so inlining reads as a change',
         sub(EQUIV, "    if depth > 64:              # a cycle would mean the source is not SSA",
             "    if True:")),
    ]),

    # `verify` bounds an access by the array it reaches, and a name only by
    # the largest array of it.
    'bounds': ('tests/test_pir_bounds.py', [
        ('an array bounded by the largest array of its name',
         sub(PASSES, '            name, size = str(base), sizes.get(base.id)\n',
             '            name, size = str(base), named.get(base.hint)\n', 1)),
        ('a name bounded by the last array of it',
         sub(PASSES, '                named[array.hint] = max(named.get(array.hint, 0), count)\n',
             '                named[array.hint] = count\n', 1)),
        ('an access through a symbol left unbounded',
         sub(PASSES, '            size = named.get(name)\n',
             '            size = None\n', 1)),
        ('a store bounded by its value rather than its index',
         sub(PASSES, '            base, index = (s.args + (None,) * 3)[0], (s.args + (None,) * 3)[2]\n',
             '            base, index = (s.args + (None,) * 3)[0], (s.args + (None,) * 3)[1]\n', 1)),
    ]),

    'access': ('tests/test_pir_access.py', [
        ('the structured store falls back to text',
         sub(SYM, '    structured = (isinstance(variable, _Value)',
             '    structured = (False and isinstance(variable, _Value)')),
        ('the address pinned again, so nothing folds or shares',
         sub(SYM, '    return self.build_address(writer, context, index, shift=shift)\n\n'
                  '  def access_address',
             '    return writer.pin(self.build_address(writer, context, index, shift=shift))\n\n'
             '  def access_address')),
        ('the innermost loop body wrapped in a scope again',
         sub(SYM, '    if len(loops) == 0:\n      inner(varlist)',
             '    if len(loops) == 0:\n      with writer.Scope():\n        inner(varlist)')),
        ('a scalar routed through Op.LOAD, inventing a subscript',
         sub(SYM, '''      if (bc_lane is None and self.stype in (
              SymbolType.Register, SymbolType.Scratch, SymbolType.SharedMem,
              SymbolType.Batch, SymbolType.Global)):''',
             '      if bc_lane is None:')),
        ('a value without axes written to shared memory as text',
         sub(SYM, '    axisless = (not structured and not named',
             '    axisless = (False and not structured and not named', 1)),
    ]),

    'reachability': ('tests/test_amd_reachability.py', [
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

    # `test_syntax.py` reads the committed snapshots, so a mutation to the
    # generator would not reach it.  The snapshots are the input here.
    #
    # The last three are what a check of the reference-taking calls alone
    # would miss: lifting those out with a regex leaves a defect anywhere else
    # in the kernel --- or in an argument the regex cannot type --- outside
    # what it can see.
    'syntax': ('tests/test_syntax.py', [
        ('a literal handed to a reference parameter',
         resub(Path('tests/snapshots/gemm_56x18_x_18x18.hip.cpp'),
               r'tensorforge::transpose4x4b32\((\w+), (\w+), \w+, \w+,',
               r'tensorforge::transpose4x4b32(\1, \2, 0.0f, 0.0f,', 0)),
        ('an argument dropped from a transpose',
         resub(Path('tests/snapshots/gemm_square_16.hip.cpp'),
               r'(tensorforge::transpose16x16b32\((?:\w+, ){14}\w+), \w+\);',
               r'\1);')),
        ('an operand that is never declared',
         resub(Path('tests/snapshots/gemm_square_16.hip.cpp'),
               r'(tensorforge::transpose16x16b32\((?:\w+, ){15})\w+\);',
               r'\1undeclared_operand);')),
        ('an MFMA accumulator of the wrong width',
         resub(Path('tests/snapshots/gemm_56x18_x_18x18.hip.cpp'),
               r'tensorforge::VectorT<float, 4> (\w+_acc) =',
               r'tensorforge::VectorT<float, 2> \1 =', 0)),
        ('a store past the end of a shared-memory declaration',
         sub(Path('tests/snapshots/gemm_square_16.hip.cpp'),
             'float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 0];',
             'float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 0]; '
             'const auto _unused = undeclared_symbol;',
             1)),
    ]),

    # One list, two readers.  A tool that reports permanent failures for
    # cases the suite already tracks is how a check stops being read.
    'knownbad': ('tests/test_tools.py::'
                 'test_the_runner_reports_a_tracked_failure_apart', [
        ('the tool stops recognizing a tracked failure',
         sub(Path('tools/syntax_check.py'),
             '    reason = syntax.known_bad(r.path)',
             "    reason = ''", 1)),
        ('a tracked entry counted as well-formed',
         sub(Path('tools/syntax_check.py'),
             "        kinds['known'] += 1",
             "        kinds['ok'] += 1", 1)),
    ]),

    # The shim is a copy of a C++ fact; the check that it stays one has to
    # fail when the copy drifts, in either direction.
    'shim': ('tests/test_syntax.py::test_shim_matches_the_device_headers', [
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

    # The sparse loader's layout is a claim about a *write*, recorded where the
    # write happens and read back somewhere else.  Both ends have to fail.
    'sparse': ('tests/test_sparse_layout.py', [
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

    # The contract on `Tensor.data`, and two test patterns a refactor can make
    # stale without anything failing loudly enough.
    'data': ('tests/test_regressions.py', [
        ('a list handed to Tensor.data',
         sub(Path('src/tensorforge/generators/descriptions.py'),
             'data=(np.array(alpha, dtype=float)',
             'data=([alpha]', 1)),
        ('the shape check dropped',
         sub(Path('src/tensorforge/common/matrix/tensor.py'),
             '            if self.data.shape != self.shape:',
             '            if False:', 1)),
        ('the type check dropped',
         sub(Path('src/tensorforge/common/matrix/tensor.py'),
             '            if not isinstance(self.data, np.ndarray):',
             '            if False:', 1)),
    ]),

    # The guard that keeps the nvidia path from silently going dead, and the
    # gate that keeps it from aborting cases it cannot take.
    'nvidia': ('tests/test_nvidia_reachability.py', [
        ('a second definition of matmul',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'def matmul(writer, ops, ctx, span):',
             'def matmul(*args, **kwargs):\n    pass\n\n'
             'def matmul(writer, ops, ctx, span):', 1)),
        ('an unreachable helper reintroduced',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'def tfconvert(writer: Writer, variables):',
             'def shuffle_swap(writer, v):\n'
             '    return f"__shfl_xor_sync(0xffffffff, {v}, 1)"\n\n'
             'def tfconvert(writer: Writer, variables):', 1)),
        ('the callers that name the module not asked what they take',
         sub(Path('tests/harness/reachability.py'),
             '                    aliases.add(name.asname or name.name)\n',
             '                    pass\n', 1)),
    ]),

    'fragmentbits': ('tests/test_fragment_order.py tests/test_nvidia_gate.py', [
        ("the row group's place value in the operand list halved",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '                 + [Bit(Place.SLOT, 2 << b)\n'
             '                    for b in range((mregs - 1).bit_length())])\n'
             '    cols = tuple([Bit(Place.SLOT, 1)]',
             '                 + [Bit(Place.SLOT, 1 << b)\n'
             '                    for b in range((mregs - 1).bit_length())])\n'
             '    cols = tuple([Bit(Place.SLOT, 1)]')),
        ("the accumulator's column pair read above its lane bits",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    cols = tuple([Bit(Place.SLOT, 1)]\n'
             '                 + [Bit(Place.LANE, 1 << b) for b in range(2)])',
             '    cols = tuple([Bit(Place.LANE, 1 << b) for b in range(2)]\n'
             '                 + [Bit(Place.SLOT, 1)])')),
        ('the slot offsets read off a lane that is not the first',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            if at.lane == 0:\n'
             '                cells[at.slot] = row * atom.n + col',
             '            if at.lane == 1:\n'
             '                cells[at.slot] = row * atom.n + col')),
        ("the row's lane bits read one place too low",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'rows = tuple([Bit(Place.LANE, 1 << (2 + b)) for b in range(3)]',
             'rows = tuple([Bit(Place.LANE, 1 << (1 + b)) for b in range(3)]')),
        ("the column's slot digit given the row's place value",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '+ [Bit(Place.SLOT, mregs << b)',
             '+ [Bit(Place.SLOT, 1 << b)')),
        ('two cells allowed onto one slot and lane',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            if (at.slot, at.lane) in cells:',
             '            if False:')),
    ]),

    'gate': ('tests/test_nvidia_gate.py', [
        ('a presplit order asks for one part',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '        return SplitOrder(order, parts=2)', '        return SplitOrder(order, parts=1)', 1)),
        # The decline holds a wider multiplication with its own A as well;
        # only the narrow one is let through.
        ('a narrow multiplication with its own A offered the matrix path again',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    if shape.threads != WAVE and not shape.a_uniform:\n',
             '    if shape.threads > WAVE and not shape.a_uniform:\n', 1)),
        ('the depth floor read from the module whatever the build asks',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '                         shape.depth, min_depth(ctx))',
             '                         shape.depth)', 1)),
        ('an operator read over a window staged per element again',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    8.8; in double the viscoelastic flux 40.5 -> 37.2, the rest within 1 %.\n'
             '    """\n    return True',
             '    8.8; in double the viscoelastic flux 40.5 -> 37.2, the rest within 1 %.\n'
             '    """\n    return False', 1)),
        ('the i8 entries let into the candidates',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'EMITTED_MODES = (MMAMode.TF32, MMAMode.DIRECT)',
             'EMITTED_MODES = (MMAMode.TF32, MMAMode.DIRECT, MMAMode.I8)', 1)),
        ('the capability floor raised so a contextless caller is credited',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'BASELINE_SM = 75', 'BASELINE_SM = 90', 1)),
        ('the target dropped, so every arch selects against the floor',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    return int(digits) if digits else BASELINE_SM',
             '    return BASELINE_SM', 1)),
        ('the accumulator column pair dropped',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            if at.lane == 0:\n'
             '                cells[at.slot] = row * atom.n + col',
             '            if at.lane == 0 and at.slot % 2 == 0:\n'
             '                cells[at.slot] = row * atom.n + col', 1)),
        ('an address goes back to raw text',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "    v = writer.thread_id('x')",
             "    return writer.rawexpr('threadIdx.x', type_=INDEX, hint='a')\n"
             "    v = writer.thread_id('x')", 1)),
        ('a staged fragment goes back to a varalloc name',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '                                    got = A(writer, None, slot,\n'
             '                                            k + kk + kkk, parts=aparts)',
             "                                    got = writer.varalloc()\n"
             "                                    A(writer, f'{got}', slot,\n"
             "                                      k + kk + kkk, parts=aparts)", 1)),
        ('a padding fragment declared as text again',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             "                                        AregParts[pt][q, kkk] = writer.declare(\n"
             "                                            ScalarType(atom.d), hint='as')",
             "                                        AregParts[pt][q, kkk] = writer.varalloc()\n"
             "                                        writer(f'float {AregParts[pt][q, kkk]}{{}};',\n"
             "                                               accesses=())", 1)),
        ('the wave width no longer checked',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    return ((narrow or wide)\n'
             '            and dtype in (Datatype.F32, Datatype.F64)',
             '    return (dtype in (Datatype.F32, Datatype.F64)', 1)),
        ('the operand type no longer checked',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            and dtype in (Datatype.F32, Datatype.F64)\n'
             '            and not sparse',
             '            and not sparse', 1)),
        ('the gate bypassed entirely',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    if (enabled(ctx)\n'
             '            and supports(shape.threads, shape.accumulator, '
             'shape.sparse,\n'
             '                         shape.depth, min_depth(ctx))\n'
             '            and instrs_for(shape.accumulator, sm_of(ctx))):',
             '    if enabled(ctx):', 1)),
        ('the arch dropped from the offer, so a target with no entry is offered one',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            and instrs_for(shape.accumulator, sm_of(ctx))):',
             '            and True):', 1)),
        ('the deployment switch flipped without re-recording',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             'ENABLED = False', 'ENABLED = True', 1)),
    ]),

    # A raw statement may narrow what it touches, and must then be complete
    # about what it uses.  Both halves, plus the arena a shared buffer needs.
    'rawaccess': ('tests/test_pir_raw_accesses.py', [
        ('a body with no arena allocates shared memory anyway',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             "            if arena is None:\n                raise GenerationError(",
             "            if False:\n                raise GenerationError(", 1)),
        ('a narrowed access set not checked at all',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            self._check_declared_accesses(code, accesses, args, defines)',
             '            pass', 1)),
        ('the operand requirement dropped',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            if id(v) not in named:',
             '            if False:', 1)),
        ('the declared-access requirement dropped',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '            if id(v) in shared and not conservative and v not in covered:',
             '            if False:', 1)),
        ('operands accepted but not recorded, so no use edge',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             'return self._emit_op(Op.RAWSTMT, tuple(defines), tuple(args),\n'
             '                             pure=False, movable=False,',
             'return self._emit_op(Op.RAWSTMT, tuple(defines), (),\n'
             '                             pure=False, movable=False,', 1)),
        ('a raw statement made movable by declaring no accesses',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '                             pure=False, movable=False,',
             '                             pure=False, movable=(accesses == ()),', 1,
             within='IRBuilder.__call__')),
        ('a varalloc name asked to claim a use it cannot have',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             '        self._by_name.pop(str(v), None)\n', '', 1)),
        ('defines accepted but discarded',
         sub(Path('src/tensorforge/backend/pir/build.py'),
             'return self._emit_op(Op.RAWSTMT, tuple(defines), tuple(args),',
             'return self._emit_op(Op.RAWSTMT, (), tuple(args),', 1)),
    ]),

    # Which register arrays raw text names, to the pressure: the words of the
    # text outside its comments.
    'rawnames': ('tests/test_pressure_offsets.py::'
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

    # Where the threads meet, from the order of the final body.
    'barriers': ('tests/test_pir_barriers.py tests/test_rank0_operands.py', [
        ('a read of what another lane wrote not met',
         sub(BARRIERS, '            for hit in hits:\n                needed = True',
             '            for hit in ():\n                needed = True', 1)),
        ('a write over bytes read since the last barrier not met',
         sub(BARRIERS, '                if _overlap(ext, rext):\n                    needed = True',
             '                if False:\n                    needed = True', 1)),
        ('extents of other buffers taken for disjoint',
         sub(BARRIERS, '    return la < hb and lb < ha', '    return False', 1)),
        ('a store after a clearing store not met',
         sub(BARRIERS, '            for where in cleared:\n                needed = True',
             '            for where in ():\n                needed = True', 1)),
        ('a clearing store after a store not met',
         sub(BARRIERS, "        if s.attr('mark') == 'clears':",
             "        if False:", 1)),
        ('the back edge not followed',
         sub(BARRIERS, '            for _ in range(8):', '            for _ in range(1):', 1)),
        ('a barrier already there not counted',
         sub(BARRIERS, '        if level is not None:\n            return state.fence(level)',
             '        if level is not None:\n            return state', 1)),
        ('a barrier put inside a block some lanes skip',
         sub(BARRIERS, '            if inner < self.arrival:\n                if needed:',
             '            if False:\n                if needed:', 1)),
        ('a statement that says nothing taken to touch nothing',
         sub(BARRIERS, "                reads.append((_OPAQUE, _ANYWHERE, MULT))\n"
                       "                writes.append((_OPAQUE, _ANYWHERE, MULT))\n",
             "", 1)),
    ]),

    # The barrier between two stores of one tensor by other lanes, in shared
    # and in global memory.
    'otherlanes': ('tests/test_pir_barriers.py tests/test_cell_lanes.py '
                   'tests/test_memory_ordering.py::'
                   'test_a_slice_over_rows_other_lanes_stored_is_what_stays', [
        ('two stores never made to wait for each other',
         sub(BARRIERS, '            else other_lanes(mine, other))\n',
             '            else False)\n', 1)),
        ('two stores that agree made to wait',
         sub(CORE, '    return bool(a) and bool(b) and a != b\n',
             '    return bool(a) and bool(b)\n', 1)),
        ('a store that does not say whose its cells are waited for',
         sub(CORE, '    return bool(a) and bool(b) and a != b\n',
             '    return a != b\n', 1)),
        ('the stores of shared memory left out',
         sub(BARRIERS, '            if a.cells and a.base is not None and int(a.kind) & _M_WRITES:\n',
             '            if False:\n', 1)),
        ('a store of shared memory not asked whose its cells are',
         sub(SYM, '    if (self.stype not in (SymbolType.Global, SymbolType.Batch,\n'
                  '                           SymbolType.SharedMem)\n',
             '    if (self.stype not in (SymbolType.Global, SymbolType.Batch)\n', 1)),
    ]),

    # Which lane is at which cell of a tensor in global memory, and the
    # barrier between two accesses that do not agree on it.
    'celllanes': ('tests/test_pir_barriers.py tests/test_cell_lanes.py '
                  'tests/test_memory_ordering.py::'
                  'test_rows_another_lane_stored_are_read_behind_a_barrier '
                  'tests/test_rolling.py::test_a_member_read_behind_the_run_'
                  'meets_the_runs_writes_of_it '
                  'tests/test_rolling.py::test_the_first_trips_fetch_waits_for_'
                  'the_level_stored_ahead_of_the_run '
                  'tests/test_rolling.py::test_what_a_run_stored_is_waited_for_'
                  'where_another_lane_reads_it '
                  'tests/test_ternary.py::test_the_guard_waits_for_the_owner_'
                  'lane_to_store_its_condition', [
        ('two spreads taken for one',
         sub(CORE, '    if a is None or b is None or a != b:\n',
             '    if a is None or b is None:\n', 1)),
        ('a spread nobody stated taken for the lane\'s own',
         sub(CORE, '    if a is None or b is None or a != b:\n        return False\n',
             '    if a != b:\n        return False\n'
             '    if a is None:\n        return True\n', 1)),
        ('a spread that gives two lanes one cell taken to tell them apart',
         sub(CORE, '    return len(shares) == lanes\n', '    return True\n', 1)),
        ('an update taken for a write alone',
         sub(BARRIERS, '_M_READS = _M_READ | _M_ATOMIC\n',
             '_M_READS = _M_READ\n', 1)),
        ('two atomic updates made to wait for each other',
         sub(BARRIERS, '    if a[0] == b[0] == _M_ATOMIC:\n', '    if False:\n', 1)),
        ('a statement that says nothing taken to touch no tensor',
         sub(BARRIERS, '            out.append((_M_READ | _M_WRITE, _OPAQUE, None))\n',
             '            pass\n', 1)),
        ('what a merged run says twice taken for two accesses',
         sub(BARRIERS, '       and mine.run == other.run:\n        return False\n',
             '       and mine.run == other.run:\n        return True\n', 1)),
        ('a run that does not say whose the rows are its stores have',
         sub(BARRIERS, '        claim = claims[id(s)] = _Claim(run, *spread) if len(spread) == 1 \\\n',
             '        claim = claims[id(s)] = _Claim(run) if len(spread) == 1 \\\n', 1)),
        ('one of the accesses of a run taken to speak for all',
         sub(BARRIERS, '        claim = claims[id(s)] = _Claim(run, *spread) if len(spread) == 1 \\\n',
             '        claim = claims[id(s)] = _Claim(run, sorted(spread, key=str)[0]) if spread \\\n', 1)),
        ('what a merged run reaches settled by a barrier inside of it',
         sub(BARRIERS, '            ends.append(end.touching(self.claimed(s)))\n',
             '            ends.append(end)\n', 1)),
        ('a transfer peeled out of a merged run meeting nothing',
         sub(BARRIERS, '        if at is not None:\n            reach.setdefault(at, set()).update(\n',
             '        if False:\n            reach.setdefault(at, set()).update(\n', 1)),
        ('a table that does not say what its pointer goes by',
         sub(PTR, '      writer.touches(touched, through=self.base)\n',
             '      writer.touches(touched)\n', 1)),
        ('a tensor a merged run only reads taken for one it writes',
         sub(BARRIERS, '            out.extend((kind & does, tensor, said)\n'
                       '                       for does, tensor, said in runs.reach.get(buffer, ())\n'
                       '                       if kind & does)\n',
             '            out.extend((kind, tensor, said)\n'
             '                       for does, tensor, said in runs.reach.get(buffer, ()))\n', 1)),
        ('the members of an array claimed nowhere in the loop',
         sub(PTR, '          if table.loop_invariant():\n            table.claim(writer)\n',
             '          if False:\n            table.claim(writer)\n', 1)),
        ('an array said to be read where it is built',
         sub(PTR, '           if ahead else accesses)\n',
             '           if False else accesses)\n', 1)),
        ('the rows of the next element waited for',
         sub(BARRIERS, '                left = end.without(self.rebound(s))\n',
             '                left = end\n', 1)),
        ('any loop taken for one over the elements',
         sub(BARRIERS, '        if not (named or any(v.type == SIZE for v in r.args)):\n',
             '        if False:\n', 1)),
        ('a pointer bound to one element on every trip taken for the next one\'s',
         sub(BARRIERS, '            if not (named or any(isinstance(v, Value) and v.id in moving\n',
             '            if not (True or any(isinstance(v, Value) and v.id in moving\n', 1)),
        ('the rows a slice begins with left out',
         sub(SYM, '                             int(moved - lower) % (li._block * li.width)))\n',
             '                             int(-lower) % (li._block * li.width)))\n', 1)),
        ('the first row a box holds left out',
         sub(SYM, '                             int(moved - lower) % (li._block * li.width)))\n',
             '                             int(moved) % (li._block * li.width)))\n', 1)),
        ('a lane\'s pair of rows taken for one',
         sub(SYM, '        axes.append(CellAxis(dim, int(step), li._block, li._stride, li.width,\n',
             '        axes.append(CellAxis(dim, int(step), li._block, li._stride, 1,\n', 1)),
        ('an address handed over read as a lead index',
         sub(SYM, '      li, moved = lead\n      if li._vaddr is not None:\n        return None\n',
             '      li, moved = lead\n', 1)),
        ('the store of a register image not saying whose its rows are',
         sub(SYM, '                     cells=self.cell_lanes(index),\n', '', 1)),
        ('the pieces of a split store not saying whose they are',
         sub(BUILD, '                                       nontemporal=nontemporal, shift=shift,\n'
                    '                                       cells=cells)\n',
             '                                       nontemporal=nontemporal, shift=shift)\n', 1)),
        ('the threads of an element taken for one',
         sub(Path('src/tensorforge/generators/generator.py'),
             '                             lanes=1 if alone else self._num_threads,\n',
             '                             lanes=1,\n', 1)),
        ('a thread that holds all lanes taken for one of them',
         sub(Path('src/tensorforge/generators/generator.py'),
             '                             lanes=1 if alone else self._num_threads,\n',
             '                             lanes=self._num_threads,\n', 1)),
    ]),

    # The allocator derives a layout; this is the check that it holds.
    'layoutcheck': ('tests/test_layout_check.py', [
        ('a read across another buffer\'s write no longer reported',
         sub(LAYOUT, '                if t.reads and last_write[other] is not None:',
             '                if False:', 1)),
        ('a rewrite between the clobber and the read not noticed',
         sub(LAYOUT, '                    if mine is None or mine < last_write[other]:',
             '                    if True:', 1)),
        ('windows compared without checking that they overlap',
         sub(LAYOUT, '            if not win[a].overlaps(win[b]):\n                continue',
             '            if False:\n                continue', 1)),
        ('an undeclared statement passed over in silence',
         sub(LAYOUT, '                opaque.append(here)', '                pass', 1)),
        ('a mark counted as a rewrite',
         sub(LAYOUT, '        if stmt.op in (Op.ALLOC, Op.MARK):\n            continue\n        for a in stmt.accesses:',
             '        if stmt.op == Op.ALLOC:\n            continue\n        for a in stmt.accesses:', 1)),
        ('two windows of one buffer taken for two buffers',
         sub(LAYOUT, "    return ('o', id(identity)) if identity is not None \\\n        else ('v', stmt.target[0].id)",
             "    return ('v', stmt.target[0].id)", 1)),
    ]),

    # How an operand reaches the lanes that AMD's matrix and DPP instructions
    # read, asked of the solver and of the kernels on the oracle.
    'operands': ('tests/test_sparse_layout.py tests/test_bitlayout.py '
                 'tests/test_amd_oracle.py', [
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

    # The holes of a merged run that share members: one buffer to the passes,
    # no `restrict`, and the transfer for the next trip behind this trip's
    # write of what it reads.
    'tablealias': ('tests/test_rolling.py::test_holes_that_share_members_are_one_buffer_to_the_passes '
                   'tests/test_rolling.py::test_holes_that_only_read_shared_members_stay_apart '
                   'tests/test_rolling.py::test_the_next_trips_level_is_fetched_behind_this_trips_write_of_it '
                   'tests/test_rolling.py::test_a_merged_run_computes_what_the_list_written_out_does', [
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
    'carry': ('tests/test_carry.py '
              'tests/test_rolling.py::test_the_carry_holds_an_accumulator_in_registers_over_the_trips '
              'tests/test_rolling.py::test_an_atomic_accumulator_is_summed_in_registers_and_added_once '
              'tests/test_accumulate_atomically.py '
              'tests/test_rolling.py::test_an_accumulator_begun_ahead_of_the_run_stays_in_its_registers '
              'tests/test_rolling.py::test_a_temporary_each_lane_adds_onto_is_held_in_its_registers '
              'tests/test_rolling.py::test_a_merged_run_computes_what_the_list_written_out_does', [
        ('a store of other elements taken for the load\'s',
         sub(CARRY, '                    if held.get(lane, {}).get(slot, _ZERO) != element:',
             '                    if False:', 1)),
        ('a binding handed on goes unnoticed',
         sub(CARRY, '        if bindings & self._addresses:', '        if False:', 1)),
        ('the image the load fills written by the trip',
         sub(CARRY, '                if a.writes:\n'
                    '                    raise _Refused(\'the trip writes the image the load fills\')',
             '                if False:\n'
                    '                    raise _Refused(\'the trip writes the image the load fills\')', 1)),
        ('the copy fused without asking the slots',
         sub(CARRY, "                    if what == 'read head' and slot in first \\\n"
                    "                            and at > first[slot]:\n"
                    "                        return body\n", '', 1)),
        ('the image computed in place for rows nothing hands on',
         sub(CARRY, '                if set(first) != handed.get(lane, set()):',
             '                if False:', 1)),
        ('a load ahead of the loop taken from a store that left rows out',
         sub(CARRY, '                if written.get(lane, {}).get(element) != slot:',
             '                if False:', 1)),
        ('a load ahead of the loop looked for where an earlier one rebuilt it',
         sub(CARRY, '                for s in (rewrite((x,)) if id(x) in load else (x,))]',
             '                for s in rewrite((x,))]', 1)),
        ('the store ahead dropped where the one behind writes less',
         sub(CARRY, '        dead = all(set(w) <= c.stored.get(lane, set())\n'
                    '                   for lane, w in written.items())',
             '        dead = True', 1)),
        ('a load under a guard the store is not under carried',
         sub(CARRY, '        if any(not spelled(e) <= guards for u in loads for e in u.events):',
             '        if False:', 1)),
        ('a guard that names what the trip computes carried',
         sub(CARRY, "                if re.search(rf'\\b{re.escape(name)}\\b', text):",
             '                if False:', 1)),
        ('the trips summed in place under a guard where another output reads them',
         sub(CARRY, '        if closed or not {g for g in guards\n'
                    '                          if not (g[1] and g[0] in self._masks)}:',
             '        if True:', 1)),
        ('a guard spelled in text taken for an element\'s mask in the trips',
         sub(CARRY, '                          if not (g[1] and g[0] in self._masks)}:',
             '                          if not g[1]}:', 1)),
        ('a guard spelled in text taken for an element\'s mask behind the loop',
         sub(CARRY, '        masked = {g for g in c.guards if g[1] and g[0] in self._masks}',
             '        masked = {g for g in c.guards if g[1]}', 1)),
        ('an element\'s mask taken to hold where the body does not keep it',
         sub(FLOW, '    return frozenset(masks) if kept(body, False) else frozenset()',
             '    return frozenset(masks)', 1)),
        ('a read of the tail besides the copy taken for closed',
         sub(CARRY, '                if _key(a.base) == _key(tail.image) and not a.writes:\n'
                    '                    return False\n', '', 1)),
        ('a store ahead under a guard dropped where the trips read more',
         sub(CARRY, '        if guards != c.guards or (guards and not c.closed):',
             '        if guards != c.guards:', 1)),
        ('a load behind the loop outside the guard taken from registers',
         sub(CARRY, '            if not (c.guards <= under or (not c.fused and c.loaded <= under)):',
             '            if False:', 1)),
        ('a load behind the loop taken from what was not stored',
         sub(CARRY, '                if (element not in c.stored.get(lane, set())\n'
                    '                        or c.held.get(lane, {}).get(slot) != element):',
             '                if False:', 1)),
        ('an element another lane writes taken for a lane\'s own',
         sub(CARRY, '        if any(len(touched[e]) > 1 for e in written):',
             '        if False:', 1)),
        ('a register given two elements of a lane',
         sub(CARRY, '                if held.setdefault(find(node), element) != element:',
             '                if False:', 1)),
        ('a lane\'s first read taken from what nothing stored',
         sub(CARRY, '            if not set(first.values()) <= seeded.get(lane, set()):',
             '            if False:', 1)),
        ('an element seeded by the first store ahead of the loop, not the last',
         sub(CARRY, '                    last[(lane, element)] = k\n',
             '                    last.setdefault((lane, element), k)\n', 1)),
        ('every store ahead of the loop seeding',
         sub(CARRY, '        seeding = sorted(set(last.values()))\n',
             '        seeding = list(range(len(traced)))\n', 1)),
        ('a store ahead seeding what the trips do not reach',
         sub(CARRY, "                if r is None:\n"
                    "                    raise _Refused('the code ahead of the loop stores what '\n",
             "                if r is None:\n"
             "                    continue\n"
             "                    raise _Refused('the code ahead of the loop stores what '\n", 1)),
        ('the store ahead of a lane\'s own buffer always dropped',
         sub(CARRY, '        elif (again or not read_behind) and self._movable(out, at):',
             '        elif self._movable(out, at):', 1)),
        ('the back edge of a loop around the run not followed',
         sub(CARRY, '        if _repeats(holder) and _again(path, level, key):',
             '        if False:', 1)),
        ('the carry not run at all',
         sub(CARRY, "            if counted(s) and s.attr('rolled'):\n",
             "            if False:\n", 1)),
        ('a statement of a space nobody knows taken to reach no buffer',
         sub(CARRY, '        found = set(self._anywhere)\n',
             '        found = set()\n', 1)),
        ('a statement of no buffer of the space taken to reach none of it',
         sub(CARRY, '        found.update(self._unnamed.get(access.space, ()))\n',
             '', 1)),
        ('a buffer no register image is stored into asked all the same',
         sub(CARRY, '            if registers:\n                self._from_registers |= written\n',
             '            self._from_registers |= written\n', 1)),
        ('the statements of a transfer taken one by one',
         sub(CARRY, '                self._transfers.setdefault(t, []).append(i)\n',
             '                pass\n', 1)),
        ('a declaration in the trip unseen',
         sub(CARRY, '                    self.declared.add(id(x))\n',
             '                    pass\n', 1)),
        ('a statement in the trip that says nothing of what it touches unseen',
         sub(CARRY, '                    self.unsaid = True\n',
             '                    pass\n', 1)),
        ('the forward of memory behind the carry',
         sub(PIPE, "    if early_forward is not None:\n"
                   "        pm.add(early_forward)\n"
                   "        for name, fn in (('forward-memory-fold', folded),\n"
                   "                         ('forward-memory-dce', dce)):\n"
                   "            pm.add(Rewrite(name, fn, preserves=('flat',)))\n"
                   "    if carry is not None:\n"
                   "        pm.add(carry)\n"
                   "        pm.add(Rewrite('carry-dce', dce, preserves=('flat',)))\n",
             "    if carry is not None:\n"
             "        pm.add(carry)\n"
             "        pm.add(Rewrite('carry-dce', dce, preserves=('flat',)))\n"
             "    if early_forward is not None:\n"
             "        pm.add(early_forward)\n"
             "        for name, fn in (('forward-memory-fold', folded),\n"
             "                         ('forward-memory-dce', dce)):\n"
             "            pm.add(Rewrite(name, fn, preserves=('flat',)))\n", 1)),
    ]),
    # A buffer of the arena every lane reads only what it wrote itself, in
    # registers over the statements that touch it.
    'keepown': ('tests/test_keep_own.py', [
        ('what a lane reads before it writes it taken for its own',
         sub(CARRY, "                if exposed:\n"
                    "                    raise _Refused('a lane reads what it did not write there '\n",
             "                if False:\n"
             "                    raise _Refused('a lane reads what it did not write there '\n", 1)),
        ('a statement that says nothing of what it touches taken for none',
         sub(CARRY, '        found = (any(a.space is MemSpace.UNKNOWN or (\n',
             '        found = (False and any(a.space is MemSpace.UNKNOWN or (\n', 1)),
        ('text that touches it taken for a load or a store',
         sub(CARRY, "                if x.op not in (Op.LOAD, Op.STORE):\n"
                    "                    raise _Refused(f'a {x.op} touches it')\n"
                    "                if any(a.base is not base for a in mine):\n",
             "                if any(a.base is not base for a in mine):\n", 1)),
        ("an element another lane writes taken for a lane's own",
         sub(CARRY, '        if any(len(touched[e]) > 1 for e in written):',
             '        if False:', 1)),
        ('the trips of a loop around it not asked',
         sub(CARRY, "                if (owner is None or owner.op is not Op.FOR\n"
                    "                        or not counted(owner)):\n",
             "                if True:\n", 1)),
        ('a loop that does not hold it asked all the same',
         sub(CARRY, '        for x in ((xs[i] for i in where(xs)) if where is not None else xs):\n'
                    '            if x.regions:\n'
                    '                if where is None and not any(\n',
             '        for x in xs:\n'
             '            if x.regions:\n'
             '                if where is None and not any(\n', 1)),
        ('the declaration of the buffer left',
         sub(CARRY, '                     marks | {id(alloc)})\n', '                     marks)\n', 1)),
        ('keeping a buffer no lane hands on off on AMD',
         sub(TARGET, '                               read_across=True,\n'
                     '                               keep_own=True),',
             '                               read_across=True),', 1)),
        ('keeping a buffer no lane hands on off on NVIDIA',
         sub(TARGET, '        placement=VendorPolicy(preload_operands_into_registers=True,\n'
                     '                               keep_own=True),',
             '        placement=VendorPolicy(preload_operands_into_registers=True),', 1)),
        ('keeping a buffer no lane hands on asked of no vendor',
         sub(OPTIONS, "        rule=lambda target: target.prefs.placement.keep_own,",
             "        default=False,", 1)),
    ]),
    # An accumulation added atomically where nothing reads the sum, and the
    # per-lane account of which store every load reads that it asks.
    'atomics': ('tests/test_accumulate_atomically.py tests/test_flow.py '
                'tests/test_rolling.py::test_an_atomic_destination_starts_from_zeros '
                'tests/test_rolling.py::test_an_atomic_accumulator_is_summed_in_registers_and_added_once', [
        ('a read of what the store wrote ignored',
         sub(ATOMICS, '        if m & c.mask and reader not in heads:', '        if False:', 1)),
        ('a register on the chain read elsewhere taken for a link',
         sub(ATOMICS, '            if m & l.mask and reader != l.load:', '            if False:', 1)),
        ('a write between the load and the store ignored',
         sub(ATOMICS, '            if r is None or before.get((lane, cell)) != (r.writer, True):',
             '            if r is None:', 1)),
        ('another element taken for the one the load read',
         sub(ATOMICS, '        if loaded.get(lane) != stored.get(lane):', '        if False:', 1)),
        ('lanes the load leaves to an else-value added onto',
         sub(ATOMICS, '    if c.mask & ~bias.mask:\n', '    if False:\n', 1)),
        ('a store where its load did not run',
         sub(ATOMICS, '    if not bias.conds <= store.conds:', '    if False:', 1)),
        ('a statement on a chain changed for some of its runs',
         sub(ATOMICS, '            if set(flow.by_stmt.get(stmt, ())) - seen:', '            if False:', 1)),
        ('a type the target cannot add made atomic',
         sub(ATOMICS, '        for s in stores if not supported(s.args[1])}\n',
             '        for s in stores if False}\n', 1)),
        ('the image carried over a loop left with its bias',
         sub(ATOMICS, '                self.zeroed.add(id(bias))\n', '', 1)),
        ('a guard spelled in text dropped from what a statement stands under',
         sub(FLOW, '        inner = conds if s.text in self.masks \\\n'
                   '            else conds | {(s.text, True)}\n',
             '        inner = conds\n', 1)),
        ('a loop that runs again read as running once',
         sub(FLOW, '        self._wrap(s, first)\n', '', 1)),
        ('a write under a guard taken for one that replaces what was there',
         sub(FLOW, '                    (piece.writer, piece.conds <= conds, piece.bits)\n',
             '                    (piece.writer, True, piece.bits)\n', 1)),
        ('a write of a register under a guard taken for one that replaces what was there',
         sub(FLOW, '            if layer.conds <= conds:\n'
                   '                before.append((hit & ~doubted, cell, layer.writer,\n',
             '            if True:\n'
             '                before.append((hit & ~doubted, cell, layer.writer,\n', 1)),
        ('what text reads not taken as read',
         sub(FLOW, '                            for layer in table.get(where, ()):\n'
                   '                                self.readers[layer.writer].append(\n'
                   '                                    (n, self.full))\n'
                   '                                self.escaped.add(layer.writer)\n',
             '                            for layer in table.get(where, ()):\n'
                   '                                pass\n', 1)),
        ('a binding a loop computes taken for one buffer every trip',
         sub(FLOW, '                self._inductions(d) if d is not None else ())\n',
             '                ())\n', 1)),
        ('a buffer defined anew taken for what it held',
         sub(FLOW, "        if s.op == Op.MARK and s.attr('mark') == 'defines':",
             '        if False:', 1)),
        ('an element mask taken for a guard of unknown value',
         sub(ATOMICS, '    flow = Flow(body, threads, arena, masks=True)',
             '    flow = Flow(body, threads, arena)', 1)),
        ('a body past the budget asked all the same',
         sub(FLOW, '        if self._budget < 0:\n', '        if False:\n', 1)),
        ('a store the flow cannot place taken for one it can',
         sub(ATOMICS, '    if id(s) in flow.opaque:\n', '    if False:\n', 1)),
        ('the loads of memory not taken ahead of the atomics',
         sub(PIPE, '    if early_forward is not None:\n', '    if False:\n', 1)),
    ]),
    # Every register image of a tensor in the lanes of its rows: the lead
    # loop's origin, the stagings' shifts, and the copies that hold their
    # rows elsewhere staged again.
    'lanes': ('tests/test_canonical_lanes.py', [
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
         sub(MLB, '    return (offset - shift - theta) % span == 0\n',
             '    return True\n', 1)),
        ('a transposed image of other rows staged into registers',
         sub(MLB, '    if (placement is Placement.REGISTER and has_lead_dim and transpose\n'
                  '            and not self._in_loop_lanes(i, [])):\n'
                  '      placement = Placement.SHARED\n', '', 1)),
        ('the accumulator read where its range holds the block\'s first row alone',
         sub(EPILOGUE, '                return start < hi_i and lo_i < start + var._block * var.width\n',
             '                return lo_i <= start < hi_i\n', 1)),
    ]),
    # What a multiplication's register image holds outside its rows, said
    # to the passes, which keep it true, and gone before the emitter.
    'promises': ('tests/test_promised_zeros.py tests/test_forward.py '
                 'tests/test_flow.py -n 4', [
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
    # What a window computed on every lane leaves beside it stays out of the
    # destination's box: before the window always, past it where an operand
    # reads no zero there.
    'beside': ('tests/test_full_lane_tails.py::test_what_a_window_leaves_out_adds_nothing_to_the_destination '
               'tests/test_full_lane_tails.py::test_an_operand_reads_zero_past_its_window_where_nothing_lies_there '
               'tests/test_full_lane_tails.py::test_only_the_first_operand_is_stored_in_an_order_of_the_kernel_s '
               'tests/test_full_lane_tails.py::test_the_numbers_an_operator_has_past_the_window_are_looked_for '
               'tests/test_full_lane_tails.py::test_the_lanes_beside_a_window_computed_on_every_lane_are_told', [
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
    # One register, one read: the forwarding spells a register by the value
    # that declares it, the builder by its symbol, and `load_cse` keys both
    # by the buffer where one index is the whole address.
    'loadkey': ('tests/test_alias_identity.py', [
        ('a register read through its value taken for another than through its symbol',
         sub(PASSES, "        key = (op, (('buf', id(s.accesses[0].base)),) + args[1:]) + key[2:]\n",
             '', 1)),
        ('a register read at more than one index taken by its buffer',
         sub(PASSES, '    if (s.op == Op.LOAD and len(s.args) == 2 and len(s.accesses) == 1\n',
             '    if (s.op == Op.LOAD and len(s.accesses) == 1\n', 1)),
    ]),
    # Results handed between the operations of a list through memory: each
    # stored behind the operation that computes it, the cover counted behind
    # the forward that takes the round trips back, and the bias loaded
    # behind the product.
    'memsem': ('tests/test_memory_semantics.py tests/test_memory_ordering.py '
               'tests/test_canonical_lanes.py::test_the_shape_computes_what_numpy_does', [
        ('a product\'s result stored nowhere',
         sub(MLB, '        self._instructions.append(store)\n', '', 1)),
        ('a product\'s temporary stored nowhere',
         sub(MLB, '\n      self._instructions.append(self._store_whole(dest_symbol))\n',
             '\n      pass\n', 1)),
        ('a pointwise result stored nowhere',
         sub(OPB, '        self._home_store = lambda: StoreRegToShr(\n',
             '        lambda: StoreRegToShr(\n', 1,
             within='OperationBuilder.pointwise_dest')),
        ('a result laid over its own box',
         sub(MLB, '    view = dest_symbol.data_view\n    if view is None:\n',
             '    view = None\n    if view is None:\n', 1)),
        ('the cover counted ahead of the forward of memory',
         subs(PIPE, ("    pm.add(Rewrite('flatten', flatten_scopes, provides=('flat',)))\n",
                     "    pm.add(Rewrite('flatten', flatten_scopes, provides=('flat',)))\n"
                     "    if move is not None and move.cover > 0:\n"
                     "        pm.add(Rewrite('cap', move.cap, requires=('flat',),\n"
                     "                       preserves=('flat',)))\n"),
              ("    if move is not None and move.cover > 0:\n"
               "        pm.add(Rewrite('cap', move.cap, requires=('flat',),\n"
               "                       preserves=('flat',)))\n"
               "    if atomics is not None:\n",
               "    if atomics is not None:\n"))),
        ('the bias loaded ahead of the product',
         sub(MLB, "      if (any(isinstance(x, GlbToRegLoader) for x in staged)\n",
             "      if (False and any(isinstance(x, GlbToRegLoader) for x in staged)\n", 1)),
        ('the bias staged and never loaded',
         sub(MLB, "    self._instructions.extend(bias)\n"
                  "    self._bias_loads = []\n", "", 1)),
        ('no forward of memory ahead of the cover without atomics',
         sub(ABSTR, '      early = pir.Forward(builder.scratch, report=carries,\n'
                    '                          registers=False, fetches=True,\n'
                    '                          sub_group=sub_group, **carry)\n',
             '      early = pir.Forward(builder.scratch, report=carries,\n'
             '                          registers=False, fetches=True,\n'
             '                          sub_group=sub_group, **carry) if added else None\n', 1)),
        ('an accumulation says its destination holds nothing ahead of it',
         sub(GEN, '                  and id(sym) not in read\n', '', 1)),
    ]),
    # Which lanes of a value anything reads, and the loads taken where the
    # lanes they would get wrong are none of those.
    'demand': ('tests/test_demand.py', [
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
    # The rows a lane block holds of an operand whose numbers are looked up by
    # row, and the zero where none of them is stored.
    'leadrows': ('tests/test_lead_rows.py -n 4', [
        ('a slice\'s rows taken for those of its slot',
         sub(SYM, '    first = int(self._nonlead) * wide + self._offset\n',
             '    first = int(self._nonlead) * wide\n', 1)),
        ('a block of two rows a lane taken for one of a row',
         sub(SYM, '    wide = self._block * self._width\n',
             '    wide = self._block\n', 1)),
        ('a slot computed ahead taken for slot zero',
         sub(SYM, '    if (self._vaddr is not None or self._value is not None\n'
                     '            or not isinstance(self._nonlead, (int, np.integer))):\n'
                     '      return None\n    wide',
             '    if not isinstance(self._nonlead, (int, np.integer)):\n'
             '      return None\n    wide', 1)),
        ('the runs of a view bounded by the tensor\'s rows',
         sub(SYM, '            bndS, bndE = lanes.start - offset, lanes.stop - offset\n',
             '            bndS, bndE = lanes.start, lanes.stop\n', 1)),
        ('the runs of a pattern found by the view\'s rows',
         sub(SYM, '            runIdx[leadidx] = offset + i\n            value',
             '            runIdx[leadidx] = i\n            value', 1)),
        ('a run\'s first entry found by the view\'s row',
         sub(SYM, '              runIdx[leadidx] = offset + rngS\n',
             '              runIdx[leadidx] = rngS\n', 1)),
        ('the pattern\'s other dimensions asked for the view\'s numbers',
         sub(SYM, '          runIdx[pos] = offset + i\n',
             '          runIdx[pos] = i\n', 1)),
        ('a dimension\'s index compared with the tensor\'s number',
         sub(SYM, "            cond = writer.op('eq', BOOL, idxvar, i, hint='cond')\n\n",
             "            cond = writer.op('eq', BOOL, idxvar, runIdx[pos], hint='cond')\n\n", 1)),
        ('the rows behind the data looked up as well',
         sub(SYM, '    return min(end, held[0] + lead.valid * lead.width)\n',
             '    return end\n', 1)),
        ('the lanes with data counted from the operand\'s first row',
         sub(SYM, '    return min(end, held[0] + lead.valid * lead.width)\n',
             '    return min(end, lead.valid * lead.width)\n', 1)),
        ('nothing stored handed to the image as no value',
         sub(LOAD, '        value = self._src.load_or_zero(\n'
                   '            writer, self._context,\n',
             '        value = self._src.load(\n'
             '            writer, self._context, None,\n', 1)),
        ('a store without a value let through',
         sub(BUILD, '        if value is None:\n'
                    '            # Taken for no operand',
             '        if False:\n'
             '            # Taken for no operand', 1)),
    ]),
    # A window of shared memory is one buffer, whatever the copy into it and
    # the reads of it name it by; and a read window keeps its copy.
    'windows': ('tests/test_flow.py tests/test_forward.py '
                'tests/test_generic.py tests/test_windows_filled.py -n 4', [
        ('a window told apart by the value and the symbol that name it',
         sub(FLOW, '        if a.space is MemSpace.SHARED and isinstance(a.base, Value):\n',
             '        if False:\n', 1)),
        ('a pointer into a window taken for the window',
         sub(FLOW, '            if isinstance(binding, Value) and binding.id != a.base.id:\n',
             '            if False:\n', 1)),
        ('a window a run of a loop declares taken for the next run\'s',
         sub(FLOW, '            binding = a.base\n',
             '            return (a.space, id(a.base), None, ())\n', 1)),
        ('a buffer one half of a condition defines empty of the other half\'s stores',
         sub(FLOW, '                self._define(a.space, id(a.base), conds)\n',
             '                self._reset(a.space, id(a.base), None)\n', 1)),
        ('an unplaced store of the other half gone with what a half defines',
         sub(FLOW, '            smeared[:] = [n for n in smeared\n'
                   '                          if not self.insts[n].conds >= conds]\n',
             '            smeared[:] = []\n', 1)),
        ('what a half stored before it defines the buffer kept',
         sub(FLOW, '            table[where] = [w for w in table[where] if not w.conds >= conds]\n',
             '            pass\n', 1)),
        ('an unplaced store of the same half kept',
         sub(FLOW, '            smeared[:] = [n for n in smeared\n'
                   '                          if not self.insts[n].conds >= conds]\n',
             '            pass\n', 1)),
        ('a read window left without its copy by the stores dropped alone',
         sub(FORWARD, '    _check_filled(flow.body, body)\n', '', 1)),
        ('a read window left without its copy by a round of the forward',
         sub(FORWARD, '        _check_filled(self.flow.body, body)\n', '', 1)),
        ('the mark ahead of a copy taken for one that fills the window',
         sub(FORWARD, '            if s.op in (Op.ALLOC, Op.MARK):\n                continue\n',
             '            if s.op == Op.ALLOC:\n                continue\n', 1)),
    ]),
    # Under the explicit vector, what depends on the row is compared with the
    # row each lane is at, and a run of rows is read as far as it goes.
    'esimdrows': ('tests/test_esimd_rows.py -n 4', [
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
         sub(SYM, '                                          head=max(rngS - bndS, 0),\n',
             '                                          head=0,\n', 1)),
        ('a run read to the last lane of the vector',
         sub(SYM, '                                          valid=min(rngE - bndS, lead._block),\n',
             '                                          valid=lead._block,\n', 1)),
        ('a run that leaves out what an earlier one read',
         sub(SYM, '                  if wrote is not None:\n'
                  '                    cond = self._lanes_in_rows(',
             '                  if False:\n'
             '                    cond = self._lanes_in_rows(', 1)),
        ('a run read past its end in a loop over the vectors',
         sub(SYM, '                  if held is None:\n'
                  '                    raise GenerationError(\n',
             '                  if False:\n'
             '                    raise GenerationError(\n', 1)),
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
    'esimdlanes': ('tests/test_esimd_lane_elements.py -n 4', [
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
    # A load taken from where its own lane's store took the value, a store
    # nothing reads dropped, and the masks taken to hold for it.
    'forward': ('tests/test_forward.py', [
        ('a register read as a truth value taken for the same in every lane',
         sub(FORWARD, '                       uniform=s.target[0].uniformity)\n',
             '                       uniform=None)\n', 1)),
        ('the register one lane hands on taken for the same in every lane',
         sub(FORWARD, "            v = b.load(image, slot, type_=s.target[0].type, hint='fwd',\n"
                      '                       uniform=Uniformity.LANE)\n',
             "            v = b.load(image, slot, type_=s.target[0].type, hint='fwd')\n", 1)),
        ('the register some lanes read taken for the same in every lane',
         sub(FORWARD, "type_=t, hint='fwd', uniform=Uniformity.LANE)\n",
             "type_=t, hint='fwd')\n", 1)),
        ('an operand every product loads, loaded again behind the wrap',
         sub(ABSTR, '                          registers=False, fetches=True,\n',
             '                          registers=False, fetches=False,\n', 1)),
        ('a select over the lanes told apart under the explicit vector alone',
         sub(FLOW, "        if (d is not None and d.op == 'select'\n",
             "        if (self.simd and d is not None and d.op == 'select'\n", 1)),
        ('a register written since taken for what it held',
         sub(FLOW, '            if layer.writer == writer and layer.conds <= conds:\n',
             '            if True:\n', 1)),
        ('another lane\'s store taken for the lane\'s own',
         sub(FLOW, '                if not r.own and not self._same_on_every_lane(o):\n'
                   '                    continue\n', '', 1)),
        ('a value that differs between the lanes taken for one the same on all',
         sub(FLOW, '        if v.uniformity < Uniformity.MULT:\n'
                   '            return False\n', '', 1)),
        ('a read of registers spread nobody knows how taken for the same on all',
         sub(FLOW, '            elif v.layout is None and any(\n',
             '            elif False and any(\n', 1)),
        ('what a loop carries taken for the same on all whatever a trip hands on',
         sub(FLOW, '        out = (all(self(x) for x in d.operands())\n'
                   '               and all(self(y) for y in d.regions[0].yielded))\n',
             '        out = all(self(x) for x in d.operands())\n', 1)),
        ('what a loop carries never taken for the same on all',
         sub(FLOW, '            if d.op == Op.FOR:\n                out = self._loop(d)\n',
             '            if False:\n                out = self._loop(d)\n', 1)),
        ('a number read as a truth value taken for the number',
         sub(FORWARD, "            v = b.op('ne', BOOL, v, b.const(_zero_like(v.type), v.type),\n"
                      "                     hint='fwd')\n",
             "            pass\n", 1)),
        ('a number never read as a truth value',
         sub(FORWARD, '        truth = v.type != s.target[0].type and _truth_of(s, v.type)\n',
             '        truth = False\n', 1)),
        ('a fold every lane holds alike asked of what it folds',
         sub(FLOW, "            elif d.attr('alike'):\n",
             '            elif False:\n', 1)),
        ('a register of numbers never read as truth values',
         sub(FORWARD, '        read = self._register_read(s, base, points, truth=True)\n',
             '        read = self._register_read(s, base, points)\n', 1)),
        ('what every lane stores alike read from memory all the same',
         sub(FLOW, '                if not r.own and not self._same_on_every_lane(o):\n',
             '                if not r.own:\n', 1)),
        ('a load taken where some of its lanes read something else',
         sub(FORWARD, '            if covered & need != need:\n'
                      '                return False\n', '', 1)),
        ('a value taken where it does not stand',
         sub(FORWARD, '        if (v.type != s.target[0].type and not truth) or not self._stands(v, s):',
             '        if (v.type != s.target[0].type and not truth):', 1)),
        ('a register a rolled loop picks taken',
         sub(FORWARD, '        if fit is None or set(fit[1]) - unrolled:',
             '        if fit is None:', 1)),
        ('a store the body ends with taken for dead',
         sub(FORWARD, '        if all(n not in flow.escaped and n not in flow.final and n not in kept',
             '        if all(n not in flow.escaped and n not in kept', 1)),
        ('a store a forwarded load reads from now on dropped',
         sub(FORWARD, '        if all(n not in flow.escaped and n not in flow.final and n not in kept',
             '        if all(n not in flow.escaped and n not in flow.final', 1)),
        ('a named load replaced by a number',
         sub(FORWARD, "        if kind != 'reg' and s.attr('extern') is not None:",
             '        if False:', 1)),
        ('a guard spelled in text taken to hold',
         sub(FLOW, '        inner = conds if s.text in self.masks \\\n'
                   '            else conds | {(s.text, True)}\n',
             '        inner = conds\n', 1)),
        ('masks taken to hold where a global write stands outside them',
         sub(FLOW, '                if a.space in (MemSpace.GLOBAL, MemSpace.UNKNOWN):\n'
                   '                    if not under:\n'
                   '                        return False\n',
             '                if a.space in (MemSpace.GLOBAL, MemSpace.UNKNOWN):\n'
                   '                    pass\n', 1)),
        ('masks taken to hold where a branch turns on memory',
         sub(FLOW, '                if loads.reads(cond):\n'
                   '                    return False\n', '', 1)),
        ('a statement that stands in for others asked as a write of its own',
         sub(FLOW, '            if _stands_in(x):\n'
                   '                continue\n', '', 1)),
        ('text with a known effect taken to stand in for others',
         sub(FLOW, '    return (x.op == Op.RAWSTMT and not x.text and bool(x.accesses)',
             '    return (x.op == Op.RAWSTMT and bool(x.accesses)', 1)),
        ('a zeroed declaration taken to hold nothing known',
         sub(FLOW, "            if zeros and self._values and space is MemSpace.REGISTER:\n"
                   "                self.origin[n] = [(mask, ('const', 0))]\n", '', 1)),
        ('a buffer nothing reaches any more left declared',
         sub(FORWARD, '        body = _strip(body, _unreached(body))\n'
                      '        mapped = self.mapped\n',
             '        mapped = self.mapped\n', 1)),
        ('a buffer something still reaches taken for unreached',
         sub(FORWARD, '            reached |= hit\n', '            pass\n', 1)),
        ('a body past the budget forwarded all the same',
         sub(FLOW, '        if self._budget < 0:\n', '        if False:\n', 1)),
        ('a number the lanes take read in a register that need not hold it',
         sub(FORWARD, '            if want & ~got:\n'
                      '                return False\n', '', 1)),
        ('a register never read for the number its lanes take',
         sub(FORWARD, '                and self._holding(next(iter(consts)), taken, lambda n, h:',
             '                and False and self._holding(next(iter(consts)), taken, lambda n, h:', 1)),
        ('a predicate dropped where the register holds something else',
         sub(FORWARD, '        if predicate is not None and self._idle(s, taken):',
             '        if predicate is not None:', 1)),
        ('a promise of zeros taken for nothing',
         sub(FLOW, "        if s.op == Op.MARK and s.attr('mark') != 'zeros':\n",
             "        if s.op == Op.MARK:\n", 1)),
        ('a mark around a clearing store taken for a write nobody can place',
         sub(FLOW, "            if s.op == Op.MARK and s.attr('mark') != 'zeros':\n"
                   "                # What a later pass is told about the order of the writes\n"
                   "                # (`clears`, `cleared`): no element changes.\n"
                   "                continue\n", '', 1)),
        ('a load of memory taken from no earlier load',
         sub(FLOW, '            found += self._fetches(n, conds, taken)\n',
             '            pass\n', 1)),
        ('an earlier load taken whatever write it found',
         sub(FLOW, '                    if found.writer != r.writer:\n'
                   '                        continue\n', '', 1)),
        ('an earlier load taken where the lane\'s own store answers',
         sub(FLOW, '            left = r.mask & ~taken\n', '            left = r.mask\n', 1)),
        ('the register of an earlier load taken whether it holds it or not',
         sub(FLOW, '                        if hit:\n'
                   '                            hit = self._holding_in(cell, store, hit, conds)\n',
             '', 1)),
        ('two rounds where a chain of copies takes more',
         sub(FORWARD, 'ROUNDS = 4\n', 'ROUNDS = 2\n', 1)),
        ('the last load of an element asked before the first',
         sub(FLOW, '                    self._fetched[(cells.key, cells.lead, block)].append(\n'
                   '                        (load, r, lanes))\n',
             '                    self._fetched[(cells.key, cells.lead, block)].insert(\n'
             '                        0, (load, r, lanes))\n', 1)),
        ('a load taken from a load the same round takes read as that one\'s value',
         sub(FORWARD, '            while v.id in mapped:\n'
                      '                v = mapped[v.id]\n', '', 1)),
        ('a value one trip stored read in another',
         sub(FLOW, "                if o[0] == 'value' and not self._one_trip(o[1], r.writer, n):",
             '                if False:', 1)),
        ('a value asked of every loop around the load',
         sub(FLOW, '        loops = self._inductions(d)\n',
             '        loops = self._inductions(self.insts[n].stmt)\n', 1)),
        ('a value a loop hands on taken for one computed ahead of it',
         sub(FLOW, '        if d.op == Op.FOR and not any(t is v for t in d.target):\n',
             '        if False:\n', 1)),
        ('another lane\'s register read whether it holds the store still',
         sub(FLOW, "                    if o[0] == 'value' or self._holds(o[1], o[2], 1 << r.by,",
             "                    if True or self._holds(o[1], o[2], 1 << r.by,", 1)),
        ('lanes past one exchange read across',
         sub(FORWARD, '                        exchange=exchange is not None and not simd\n'
                      '                        and threads <= exchange\n',
             '                        exchange=exchange is not None and not simd\n', 1)),
        ('a multiplication of lanes no block of a power of two holds read across',
         sub(FORWARD, '                        and threads <= exchange\n'
                      '                        and not threads & (threads - 1), simd=simd)',
             '                        and threads <= exchange, simd=simd)', 1)),
        ('a load under a branch the lanes take apart read across',
         sub(FORWARD, '                if not flow.alike(p.cond):\n'
                      '                    return False\n', '                pass\n', 1)),
        ('a load in a loop of a count the lanes may not share read across',
         sub(FORWARD, '                if not all(flow.alike(x) for x in p.loop_bounds):\n'
                      '                    return False\n', '                pass\n', 1)),
        ('a block whose head is text taken for one every lane runs',
         sub(FORWARD, '            elif p.op != Op.RAWBLOCK or p.text:',
             '            elif p.op != Op.RAWBLOCK:', 1)),
        ('a lane reading its own store beside one lane\'s read across',
         sub(FORWARD, '        if own & ~(1 << lane):', '        if False:', 1)),
        ('the stores of several lanes read across as one lane\'s',
         sub(FORWARD, '        if len(sources) != 1 or not self._converged(s):\n'
                      '            return False\n'
                      '        lane, = sources\n',
             '        if not sources or not self._converged(s):\n'
                      '            return False\n'
                      '        lane = min(sources)\n', 1)),
        ('one lane\'s stores from two registers read across from the first',
         sub(FORWARD, "            if any(o[0] != 'reg' for _, o in origins) or len(\n"
                      "                    {o[1][0][1] for _, o in origins}) != 1:",
             "            if any(o[0] != 'reg' for _, o in origins):", 1)),
        ('one lane\'s stores of two values read across as the first',
         sub(FORWARD, '        if len({o[1].id for _, o in origins}) != 1:\n'
                      '            return False\n', '', 1)),
        ('a register every lane holds alike read across',
         sub(FORWARD, '            held = self._held_alike(origins)\n',
             '            held = None\n', 1)),
        ('a register every lane holds alike read only where the lanes go together',
         sub(FORWARD, "        if all(o[0] == 'reg' for _, o in origins):\n"
                      "            held = self._held_alike(origins)\n",
             "        if all(o[0] == 'reg' for _, o in origins) and self._converged(s):\n"
                      "            held = self._held_alike(origins)\n", 1)),
        ('a register of a lane\'s own taken for one every lane holds alike',
         sub(FORWARD, "                if (o[0] != 'value' or not flow.alike(o[1])\n",
             "                if (o[0] != 'value'\n", 1)),
        ('a register a trip before wrote taken for this trip\'s value',
         sub(FORWARD, '                        or not flow._one_trip(o[1], writer, n)):\n',
             '                        or False):\n', 1)),
        ('a named load read across',
         sub(FORWARD, "        if s.attr('extern') is not None:\n"
                      "            # Text names the load's value, and a broadcast does not keep it.\n"
                      "            return False\n", '', 1)),
        ('a value read across where it does not stand',
         sub(FORWARD, '            if value.type != s.target[0].type or not self._stands(value, s):',
             '            if value.type != s.target[0].type:', 1)),
        ('a broadcast of the multiplication\'s lanes taken for one of a lane',
         sub(FORWARD, "hint='fwd', whole=True)", "hint='fwd')", 1)),
        ('the read across the lanes off on AMD',
         sub(TARGET, '                               read_across=True,\n'
                     '                               keep_own=True),',
             '                               keep_own=True),', 1)),
        ('the read across the lanes asked of no vendor',
         sub(OPTIONS, "        rule=lambda target: target.prefs.placement.read_across,",
             "        default=False,", 1)),
        ('a broadcast of every lane not said to be alike',
         sub(BUILD, "attrs=(('crosslane', True), ('alike', True)))",
             "attrs=(('crosslane', True),))", 1)),
    ]),

    # A declaration (`IRBuilder.declare`) not the same on every lane, whatever
    # its uniformity: written through a reference -- AMD's DPP chain adds each
    # lane's products into its accumulator so -- and taken for the same,
    # `pir.forward` read another lane's store of it as the lane's own (R8c):
    # SeisSol's nodal face corrector on gfx942 and gfx90a at the defaults, on
    # every AMD target written out, read lane 0's accumulator for twelve
    # lanes' rows.  The tests that catch the mutant need no oracle.
    'declaredalike': ('tests/test_declared_accumulators.py -n 4', [
        ("a declaration the same on every lane as its uniformity says",
         sub(FLOW, '            elif d.op == Op.DECLARE:\n'
                   '                # Written through a reference: by every lane, its own.\n'
                   '                out = False\n', '', 1)),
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
    'stagedcopy': ('tests/test_staged_operand_written.py -n 4', [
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

    # The forward under the explicit vector: an access placed an element a
    # lane, and a load taking only the same vector.
    'vectors': ('tests/test_forward.py tests/test_esimd_emitter.py::'
                'test_a_tail_read_of_a_register_array_is_zero_past_its_lanes', [
        ('the vector placed as under SPMD',
         sub(FLOW, '        if self.simd:\n'
                   '            return self._place_vector(s, trip, mask)\n', '', 1)),
        ('a vector in memory placed at one element for every lane',
         sub(FLOW, "                step = s.attr('spacing', 1) if spread else 0\n",
             '                step = 0\n', 1)),
        ('a register vector placed from between two',
         sub(FLOW, '            if not spread or addr[-1] % self.threads:\n',
             '            if not spread:\n', 1)),
        ('an element every lane holds placed in a register vector',
         sub(FLOW, '            if not spread or addr[-1] % self.threads:\n',
             '            if addr[-1] % self.threads:\n', 1)),
        ('a vector of more lanes than the multiplication placed',
         sub(FLOW, '            if span > self.threads:\n'
                   '                return None\n', '', 1)),
        ('a vector placed in lanes past its own',
         sub(FLOW, '            mask &= (1 << span) - 1\n', '', 1)),
        ('a window\'s head placed whole',
         sub(FLOW, "                or s.attr('head') is not None\n", '', 1)),
        ('a tail placed past its lanes',
         sub(FLOW, '            mask &= (1 << valid) - 1\n', '', 1)),
        ('a tail stored into a register array placed for its lanes alone',
         sub(FLOW, '        if valid is not None and not (\n'
                   "                a.space is MemSpace.REGISTER and kind != 'read'):\n",
             '        if valid is not None:\n', 1)),
        ('a vector of several elements a lane placed',
         sub(FLOW, '                not isinstance(value, Value) or value.layout is None\n'
                   "                or getattr(value.type, 'length', None) is not None):",
             '                not isinstance(value, Value) or value.layout is None):', 1)),
        ('a select over the lanes not told apart',
         sub(FLOW, "        if (d is not None and d.op == 'select'\n",
             "        if (False and d is not None and d.op == 'select'\n", 1)),
        ("the lanes' own index not read as the lane",
         sub(SHARDS, '        if not self._simd or s.op != Op.RAWEXPR or s.args:\n',
             '        if True:\n', 1)),
        ("the lanes' own index not said",
         sub(BUILD, "            attrs=(('lanes', block),))", ')', 1)),
        ('a load of a vector under a mask taken',
         sub(FORWARD, '        if flow.simd and s.predicate is not None:\n',
             '        if False:\n', 1)),
        ('a number taken for a vector',
         sub(FORWARD, "        if flow.simd and 'const' in kinds:\n",
             '        if False:\n', 1)),
        ('a value of other lanes taken for a vector',
         sub(FORWARD, '        if self.flow.simd and (truth or v.layout != s.target[0].layout\n'
                      "                               or s.attr('valid') is not None):\n",
             '        if self.flow.simd and (truth\n'
             "                               or s.attr('valid') is not None):\n", 1)),
        ('a value taken for a tail',
         sub(FORWARD, "                               or s.attr('valid') is not None):\n",
             '                               ):\n', 1)),
        ('every lane of a vector asked of a vector of fewer',
         sub(FORWARD, '                lanes = (1 << v.lane_span()) - 1\n',
             '                lanes = self.flow.full\n', 1)),
        ('a tail asked of every lane of its vector',
         sub(FORWARD, '                return lanes if valid is None else lanes & ((1 << valid) - 1)\n',
             '                return lanes\n', 1)),
        ('the register read in a tail\'s place giving what it holds past it',
         sub(FORWARD, "                      or (k == 'valid' and self.flow.simd))\n",
             "                      or False)\n", 1)),
        ('a tail of a register array read whole',
         sub(Path('src/tensorforge/backend/pir/emit_esimd.py'), '        part = self._valid_width(s, v) if w > 1 else None\n',
             '        part = None\n', 1)),
        ('another lane read across under the explicit vector',
         sub(FORWARD, '                        exchange=exchange is not None and not simd\n',
             '                        exchange=exchange is not None\n', 1)),
        ('the forward under the explicit vector asked as under SPMD',
         sub(PIPE, '                                 simd=pc.explicit_simd,\n',
             '                                 simd=False,\n', 1)),
    ]),

    # The flow's broadcasts and what no lane changes, each placed once.
    'broadcasts': ('tests/test_flow.py', [
        ('a broadcast whose writing lane reads another lane\'s store',
         sub(FLOW, '                    own = lanes & (1 << lane) if lane >= 0 else 0\n',
             '                    own = 0\n', 1)),
        ('every lane of a broadcast reading its own store',
         sub(FLOW, '                    own = lanes & (1 << lane) if lane >= 0 else 0\n',
             '                    own = lanes\n', 1)),
        ('an access placed for nothing against the budget',
         sub(FLOW, '                placed[mask] = out\n'
                   '        self._spend(len(out))\n',
             '                placed[mask] = out\n'
             '        self._spend(0)\n', 1)),
        ('the loads fetched before kept by their lane group',
         sub(FLOW, '                    if found.writer != r.writer:\n',
             '                    if found.writer != r.writer or held != lanes:\n', 1)),
        ('what a lane changes kept for the next lane',
         sub(SHARDS, "        if 'x' not in self._leaves[operand.id]:\n"
                     '            return self.evaluate(operand, env, fixed)\n',
             '        if True:\n'
             '            return self.evaluate(operand, env, fixed)\n', 1)),
        ('every lane taken for the first',
         sub(SHARDS, '            # The thread index along `x`, or the lanes\' own (`_lanes`).\n'
                     '            out = lanes\n',
             '            out = (lanes[0],) * len(lanes)\n', 1)),
        ('a select over the lanes taking one arm for all of them',
         sub(SHARDS, '            if not isinstance(c, tuple):\n'
                     '                out = self.evaluate_lanes(a if c else b, env, lanes, memo,\n',
             '            if True:\n'
             '                out = self.evaluate_lanes(a if c else b, env, lanes, memo,\n', 1)),
    ]),

    # Memory kept in blocks, an access's lanes as one (`flow._Cells`).
    'cells': ('tests/test_flow.py', [
        ('a write taken for one of each element whoever wrote it after',
         sub(FLOW, '                    piece.bits &= ~bits\n'
                   '                    if not piece.bits:\n'
                   '                        continue\n',
             '                    pass\n', 1)),
        ('a write of other elements taken for the lanes\' own',
         sub(FLOW, '        return self is other and self.alone()\n',
             '        return self.alone()\n', 1)),
        ('what several lanes of a write store taken for the first lane\'s',
         sub(FLOW, '            last = self._last = {e2: lane for lane, _, e2 in self.each()}\n',
             '            last = self._last = {e2: lane for lane, _, e2 in\n'
             '                                 reversed(list(self.each()))}\n', 1)),
        ('a write of uncertain standing taken for certain',
         sub(FLOW, '                    if piece.conds <= conds:\n'
                   '                        found.append((block, hit, piece, maybe))\n',
             '                    if True:\n'
             '                        found.append((block, hit, piece, maybe))\n', 1)),
        ('an element keeping one write of uncertain standing more',
         sub(FLOW, '                if seen > _DEPTH:\n', '                if seen > _DEPTH + 1:\n', 1)),
        ('a lane of a write taken to replace what the lane before stored',
         sub(FLOW, '            if e in done:\n'
                   '                prior, sure = n, True\n'
                   '            else:\n',
             '            if False:\n'
             '                prior, sure = n, True\n'
             '            else:\n', 1)),
        ('a reach a loop tells apart left whole',
         sub(FLOW, '                reach.mask = lanes\n', '                pass\n', 1)),
        ('a forward dropped for every lane where some lanes lose it',
         sub(FLOW, '                    for part in self._parts(r):\n'
                   '                        if not part.certain:\n'
                   '                            m &= ~part.mask\n',
             '                    if not r.certain:\n'
             '                        m = 0\n', 1)),
        ('the run\'s writes of other elements of the block handed on',
         sub(FLOW, '                            hit = bits & wrote\n',
             '                            hit = wrote\n', 1)),
        # s7: the arms of the element check.
        ('the arms of any branch taken to exclude each other',
         sub(FLOW, "        if s.attr('guard') == 'element_blocks':\n"
                   "            # This run's arms, apart from another run's.\n",
             '        if True:\n'
             "            # This run's arms, apart from another run's.\n", 1)),
        ('the arms of every run of the branch taken for one',
         sub(FLOW, "            arm = ('arms', len(self._exclusive))\n",
             "            arm = ('arms', 0)\n", 1)),
        ('a write taken to exclude its own arm',
         sub(FLOW, '            if name in self._exclusive and (name, not value) in read:\n',
             '            if name in self._exclusive and (name, value) in read:\n', 1)),
    ]),

    # keep_own asks the body once, and rewrites it once.
    'ownonce': ('tests/test_keep_own.py', [
        ('what is nested left out of what a statement accesses',
         sub(CARRY, '                _, a, b = self._get(y)\n'
                    '                accessed |= a\n', '                _, a, b = self._get(y)\n', 1)),
        ('an access of a kept buffer left as it was',
         sub(CARRY, '            if fit is not None:\n'
                    '                instead[id(x)] = keeper._privatized_one(\n',
             '            if False:\n'
             '                instead[id(x)] = keeper._privatized_one(\n', 1)),
        ('a list rewritten without the images declared at its head',
         sub(CARRY, '        held[:0] = b.finish()\n', '        b.finish()\n', 1)),
    ]),

    # A store of a number nothing reads, taken behind the work it stands in.
    'sink': ('tests/test_sink.py', [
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

    # The host oracle's reads across the lanes of an expression the emitter
    # inlined.
    'lanereads': ('tests/test_vector_oracle.py -k expression', [
        ('an expression read across taken in the reading lane',
         sub(ORACLE, '            return peer.ev(_WAVE_TEXTS[int(name)])\n',
             '            return self.ev(_WAVE_TEXTS[int(name)])\n', 1)),
        ('an expression of the template form not read at all',
         sub(ORACLE, '            if not isinstance(name, str):\n'
                     '                return self.ev(_WAVE_TEXTS[int(name)])\n', '', 1)),
        ('an expression read across taken for a name',
         sub(ORACLE, "        if re.fullmatch(r'\\w+', text):", '        if True:', 1)),
    ]),

    # The host oracle's `mma.sync`, and what it found in NVIDIA's path.
    'mmaoracle': ('tests/test_mma_oracle.py', [
        ("the oracle's accumulator columns handed back swapped",
         sub(ORACLE, '                    r, c = g + 8 * (i // 2), 2 * t + i % 2\n',
             '                    r, c = g + 8 * (i // 2), 2 * t + 1 - i % 2\n', 1)),
        ("the oracle's B read along the row group",
         sub(ORACLE, '                    B[t + 4 * i][g] = read(it.ev(text))\n',
             '                    B[(t + 4 * i) % k][(g + 1) % n] = read(it.ev(text))\n',
             1)),
        ("the oracle's lower TF32 half dropped",
         sub(ORACLE, "            self.env[sp.group('lower')] = value - upper\n",
             "            self.env[sp.group('lower')] = 0.0\n", 1)),
        ('a window inside its first slot walked for its extent alone',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    M = ops.lead_first + ops.lead_elements\n',
             '    M = ops.lead_elements\n', 1)),
        ('a B fragment read where it lies past the rows of the operand',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    rows = min(ktile, depth - kbase)\n', '    rows = ktile\n', 1)),
        ('the wrap is dropped from the index',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    if mod is not None:', '    if False:', 1)),
        ('the stride is dropped from the index',
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '    if scale != 1:', '    if False:', 1)),
    ]),

    # Products that add into one output, summed in the D layout.
    'dchain': ('tests/test_d_chain.py', [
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
    # gfx1250's copy into the LDS: through its engine where it exists, each
    # wait counted on asynccnt, and the interpreter's model of it.
    'asynclds': ('tests/test_async_lds.py', [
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
    'buffers': ('tests/test_buffer_transfers.py', [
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
    # Intel's 2D block reads (`block_reads.load_block2d`): each limit its own
    # answer, the lanes' share, and both lowerings of the one statement.
    # An element's operands by 2D blocks (`Options.sycl_element_blocks`): the
    # check, the fallback, the reads the IR forwards, the slots a guard holds,
    # the promise and the surfaces.
    'elementblocks': ('tests/test_sycl_element_blocks.py', [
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

    'block2d': ('tests/test_block2d.py', [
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
    # gfx1250's tensor data mover: the engine and its counter, the copy by
    # the first wave, its descriptor's words, its waits, and the
    # interpreter's model of it.
    'tdm': ('tests/test_tdm.py tests/test_pir_engines.py', [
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
    'buflds': ('tests/test_buffer_lds.py', [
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
    # The matrix op (`Op.MATRIX_MAC`) on NVIDIA's engines: what it states,
    # the inline PTX the registry writes it as, and the figures read off it.
    'matrixnv': ('tests/test_matrix_mac.py', [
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
    'matrixamd': ('tests/test_matrix_mac.py', [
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
    # The wait a block of assembly owes the matrix instruction whose result it
    # reads, which hipcc keeps for the instructions it sees.
    'matrixresults': ('tests/test_dpp_block.py '
                      'tests/test_amd_fused_transpose_isa.py', [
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
    # Intel's DPAS on the matrix op: the SPMD call over the sub-group, the
    # explicit vector's written into the assignment to its accumulator, and
    # the figures it was counted under.
    'matrixintel': ('tests/test_matrix_mac.py', [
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
    # The readers of one operator table told apart under the SPMD DPAS path
    # (`Options.sycl_dpas_distinct_reads`): each copy's place among the copies
    # of its operator over its window, and the anchor of its own a later
    # reader reads the table at.  A mistake here merges the viscoelastic
    # derivative's tile reads again, or moves a kernel that has nothing to
    # tell apart, or reads the wrong tiles.
    'distinctreads': ('tests/test_sycl_dpas_reads.py', [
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
    # wgmma on the matrix op (engines phase 3b, part 1): the asynchronous
    # product of a warpgroup on sm_90a -- its descriptors, the text it is
    # written as inside its guard, the fence, the commit and the wait, what
    # it declares, the targets that have it, and the host oracle's model of
    # it (PTX's layouts, D landing at the wait, the operands checked there).
    # The compile checks need a local nvcc; the GPU cases an sm_90 part.
    'wgmma': ('tests/test_wgmma.py', [
        ('the instruction named with A\'s type for D\'s',
         sub(ENGINES, "            f'{_WGMMA_TYPES[d]}.{_WGMMA_TYPES[a]}.{_WGMMA_TYPES[b]}')\n",
             "            f'{_WGMMA_TYPES[a]}.{_WGMMA_TYPES[d]}.{_WGMMA_TYPES[b]}')\n", 1)),
        ('D numbered from A',
         sub(ENGINES, "    d = group(len(c), 0)\n    a_text = f'%{len(c)}' if shared_a else group(len(a), len(c))\n",
             "    d = group(len(c), len(a))\n    a_text = f'%{len(c)}' if shared_a else group(len(a), len(c))\n", 1)),
        ('a descriptor of A passed in a 32-bit register',
         sub(ENGINES, "                + [('l' if shared_a else 'r', v) for v in a]\n",
             "                + [('r', v) for v in a]\n", 1)),
        ('scale-d always 1',
         sub(ENGINES, "                    f'\"{d}, {a_text}, {b_text}, {int(scale)}, 1, 1{trans};\"')\n",
             "                    f'\"{d}, {a_text}, {b_text}, 1, 1, 1{trans};\"')\n", 1)),
        ('a flag passed for scale-d as the byte it is',
         sub(ENGINES, "        return (f'static_cast<uint32_t>({text})'\n",
             "        return (text\n", 1)),
        ('the product not volatile',
         sub(ENGINES, '                    asm_text(template, operands, spell, volatile=True),\n',
             '                    asm_text(template, operands, spell),\n', 1)),
        ('the product outside its guard',
         sub(ENGINES, "    return Lowered((f'#if defined({WGMMA_FEATURE})',\n",
             "    return Lowered((f'// {WGMMA_FEATURE}',\n", 1)),
        ('the guard any target\'s',
         sub(ENGINES, "WGMMA_FEATURE = '__CUDA_ARCH_FEAT_SM90_ALL'\n",
             "WGMMA_FEATURE = '__CUDA_ARCH__'\n", 1)),
        ('a product read as synchronous',
         sub(ENGINES, '    if asynchronous:\n        effect |= Effect.ASYNC\n',
             '    if False:\n        effect |= Effect.ASYNC\n', 1)),
        ('a descriptor of each lane taken for the warpgroup\'s',
         sub(ENGINES, '        if isinstance(v, Value) and v.uniformity <= Uniformity.LANE:\n',
             '        if False:\n', 1)),
        ("D's layout with the row's slot bit for the column's",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            + (Bit(Place.SLOT, 2),)\n'
             '            + tuple(Bit(Place.LANE, 1 << (5 + b)) for b in range(2)))\n'
             '    cols = ((Bit(Place.SLOT, 1),)\n',
             '            + (Bit(Place.SLOT, 1),)\n'
             '            + tuple(Bit(Place.LANE, 1 << (5 + b)) for b in range(2)))\n'
             '    cols = ((Bit(Place.SLOT, 2),)\n', 1)),
        ("A's layout with its warps as one",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            + (Bit(Place.SLOT, 1),)\n'
             '            + tuple(Bit(Place.LANE, 1 << (5 + b)) for b in range(2)))\n'
             '    cols = (tuple(Bit(Place.LANE, 1 << b) for b in range(2))\n',
             '            + (Bit(Place.SLOT, 1),))\n'
             '    cols = (tuple(Bit(Place.LANE, 1 << b) for b in range(2))\n', 1)),
        ('D declared the same in every lane taken',
         sub(ENGINES, '        if not isinstance(v, Value) or v.uniformity > Uniformity.LANE:\n',
             '        if not isinstance(v, Value):\n', 1)),
        ('a product the lowering refuses built',
         sub(BUILD, '        why = engines.wgmma_refusal(s)\n        if why is not None:\n            raise IRError(why)\n',
             '', 1)),
        ('the wait without its operand fence',
         sub(ENGINES, '    if registers:\n        lines += (operand_fence(registers, env.name),)\n',
             '    if False:\n        lines += (operand_fence(registers, env.name),)\n', 1)),
        ('the fence of registers without the compiler\'s half',
         sub(ENGINES, '    lines = (operand_fence(registers, env.name),) if registers else ()\n',
             '    lines = ()\n', 1)),
        ('the wait of wgmma not written',
         sub(ENGINES, "    if counter == 'wgmma':\n        return _wait_wgmma(s, env)\n",
             '', 1)),
        ('a commit of an engine without groups',
         sub(ENGINES, "    if engine not in COMMIT_ENGINES:\n"
                      "        return [f'{s.op}: {engine!r} commits no groups; '\n",
             "    if False:\n"
             "        return [f'{s.op}: {engine!r} commits no groups; '\n", 1)),
        ('the offsets of a descriptor swapped',
         sub(ENGINES, '    bits = (((desc.lbo >> 4) & 0x3FFF) << 16\n'
                      '            | ((desc.sbo >> 4) & 0x3FFF) << 32\n',
             '    bits = (((desc.sbo >> 4) & 0x3FFF) << 16\n'
             '            | ((desc.lbo >> 4) & 0x3FFF) << 32\n', 1)),
        ('wgmma\'s swizzle numbered as tcgen05\'s',
         sub(ENGINES, "_SWIZZLE_FIELD = {'wgmma': ({0: 0, 128: 1, 64: 2, 32: 3}, 62),\n",
             "_SWIZZLE_FIELD = {'wgmma': ({0: 0, 128: 2, 64: 1, 32: 3}, 62),\n", 1)),
        ('the swizzle without the row',
         sub(ENGINES, '    return address ^ (((address >> 7) & ((1 << bits) - 1)) << 4)\n',
             '    return address ^ (((address >> 4) & ((1 << bits) - 1)) << 4)\n', 1)),
        ('a swizzled row as wide as a core matrix\'s',
         sub(ENGINES, '    return (row // 8) * desc.sbo + (row % 8) * desc.swizzle + kb\n',
             '    return (row // 8) * desc.sbo + (row % 8) * 16 + kb\n', 1)),
        ('the reads through the descriptors not declared',
         sub(BUILD, '            accesses += self._descriptor_reads(\n',
             '            accesses += () and self._descriptor_reads(\n', 1)),
        ('a descriptor inlined into its product',
         sub(BUILD, "                      attrs=(('no_inline', True),))\n        self._desc_buffers[v.id]",
             "                      attrs=())\n        self._desc_buffers[v.id]", 1)),
        ('a swizzled descriptor over a buffer off its atom',
         sub(BUILD, '            if not placed or placed % align:\n',
             '            if False:\n', 1)),
        ('the wait of a body without copies dropped',
         sub(EMIT, "                and s.attr('engine') not in ('tdm',) + engines.REDUCE_ENGINES\n                and retires(s)):\n",
             "                and s.attr('engine') not in ('tdm',) + engines.REDUCE_ENGINES):\n", 1)),
        ('plain sm_90 taken for sm_90a',
         sub(TARGET, "        return (self.backend == 'cuda' and self.arch_specific()\n",
             "        return (self.backend == 'cuda'\n", 1)),
        ('an arch-specific target built with -arch',
         sub(Path('src/tensorforge/toolchain.py'),
             "            return [f'-gencode=arch=compute_{level}a,code=sm_{level}a']\n",
             "            return [f'-arch={arch}']\n", 1)),
        ('a warpgroup taken for whole where the multiplication is wider',
         sub(CORE, '                    if num_threads % (WARPGROUP_WAVES * wave) == 0\n',
             '                    if num_threads >= WARPGROUP_WAVES * wave\n', 1)),
        ('the interpreter writing D at the issue',
         sub(ORACLE, '            self._store_register(reg, _InFlight(text))\n',
             '            self._store_register(reg, value)\n', 1)),
        ('the interpreter not checking the operands at the wait',
         sub(ORACLE, '                for base, slot, value in reads:\n',
             '                for base, slot, value in ():\n', 1)),
        ('a wait retiring every group',
         sub(ORACLE, '        while len(self.wg_groups) > pending:\n',
             '        while len(self.wg_groups) > 0:\n', 1)),
        ('the rows of D laid out as A\'s',
         sub(ORACLE, '                    r = 16 * w + g + 8 * ((i % 4) // 2)\n',
             '                    r = 16 * w + g + 8 * (i % 2)\n', 1)),
        ('the columns of A laid out as D\'s',
         sub(ORACLE, '                        A[16 * w + g + 8 * (i % 2)][t + 4 * (i // 2)] = \\\n',
             '                        A[16 * w + g + 8 * (i % 2)][2 * t + i % 2] = \\\n', 1)),
        ('the oracle reading the offsets swapped',
         sub(ORACLE, '        lbo = ((layout >> 16) & 0x3FFF) << 4\n        sbo = ((layout >> 32) & 0x3FFF) << 4\n',
             '        sbo = ((layout >> 16) & 0x3FFF) << 4\n        lbo = ((layout >> 32) & 0x3FFF) << 4\n', 1)),
        ('the oracle reading without the swizzle',
         sub(ORACLE, '                address ^= ((address >> 7) & ((1 << bits) - 1)) << 4\n',
             '', 1)),
        ('the fence helper fencing nothing',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             '  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n',
             '', 1)),
        ('the wait helper leaving one group more in flight',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             'wgmma.wait_group.sync.aligned %0;" ::"n"(Pending) : "memory");\n',
             'wgmma.wait_group.sync.aligned %0;" ::"n"(Pending + 1) : "memory");\n', 1)),
    ]),
    # tcgen05 on the matrix op (engines phase 3b, part 2): the product of the
    # 5th generation tensor core on sm_100a, D in tensor memory -- the
    # instruction descriptor, the descriptor of tcgen05's format, the text
    # inside its guard, the tensor memory ops, the commit onto an mbarrier
    # and the wait for its phase, what each declares, the targets, and the
    # host oracle's model (the product in flight until the phase, the
    # warps' quarters of the lanes).  The compile checks need a local nvcc.
    'tcgen05': ('tests/test_tcgen05.py', [
        ('M and N swapped in the instruction descriptor',
         sub(ENGINES, '    return ((1 << 4) | (form << 7) | (form << 10) | ((n >> 3) << 17)\n            | ((m >> 4) << 24))\n',
             '    return ((1 << 4) | (form << 7) | (form << 10) | ((m >> 3) << 17)\n            | ((n >> 4) << 24))\n', 1)),
        ('D in FP16 by the instruction descriptor',
         sub(ENGINES, '    return ((1 << 4) | (form << 7) | (form << 10) | ((n >> 3) << 17)\n',
             '    return ((0 << 4) | (form << 7) | (form << 10) | ((n >> 3) << 17)\n', 1)),
        ("tcgen05's descriptor without its version",
         sub(ENGINES, "    if desc.form == 'tcgen05':\n        bits |= 1 << 46\n",
             "    if False:\n        bits |= 1 << 46\n", 1)),
        ("tcgen05's swizzle numbered as wgmma's",
         sub(ENGINES, "                  'tcgen05': ({0: 0, 128: 2, 64: 4, 32: 6}, 61)}\n",
             "                  'tcgen05': ({0: 0, 128: 1, 64: 2, 32: 3}, 61)}\n", 1)),
        ('A in tensor memory passed as a descriptor',
         sub(ENGINES, "                ('r', at(a, 'a_column')) if tmem_a else ('l', env.name(a)),\n",
             "                ('l', env.name(a)),\n", 1)),
        ('A in tensor memory read at no address',
         sub(ENGINES, "    a_text = '[%1]' if tmem_a else '%1'\n", "    a_text = '%1'\n", 1)),
        ('every thread issuing the product',
         sub(ENGINES, "                f'\"@e tcgen05.mma.cta_group::1.{kind} [%0], {a_text}, %2, '\n",
             "                f'\"tcgen05.mma.cta_group::1.{kind} [%0], {a_text}, %2, '\n", 1)),
        ('enable-input-d inverted',
         sub(ENGINES, "        head, predicate = '', str(int(enable))\n",
             "        head, predicate = '', str(1 - int(enable))\n", 1)),
        ('the product clobbering no memory',
         sub(ENGINES, "        template, operands, lambda x: x, volatile=True,\n        clobbers=('memory',)),)))\n",
             "        template, operands, lambda x: x, volatile=True,\n        clobbers=()),)))\n", 1)),
        ('the guard any target\'s',
         sub(ENGINES, "TCGEN05_FEATURE = 'TENSORFORGE_TCGEN05'\n", "TCGEN05_FEATURE = '__CUDA_ARCH__'\n", 1)),
        ('a load of a width the instruction lacks written',
         sub(ENGINES, "    count = len(names)\n    if count not in TMEM_COUNTS:\n",
             "    count = len(names)\n    if False:\n", 1)),
        ('the width of a load not checked',
         sub(ENGINES, '        if count not in TMEM_COUNTS:\n            diag.append(',
             '        if False:\n            diag.append(', 1)),
        ('the sides of the fence swapped',
         sub(ENGINES, "    side = {'before': 'Before', 'after': 'After'}.get(s.attr('side'))\n",
             "    side = {'before': 'After', 'after': 'Before'}.get(s.attr('side'))\n", 1)),
        ('a target without tcgen05 written for',
         sub(ENGINES, "    has = getattr(env.target, 'tcgen05', None)\n    if callable(has) and not has():\n",
             "    has = getattr(env.target, 'tcgen05', None)\n    if False:\n", 1)),
        ('A in tensor memory read from shared memory by the check',
         sub(ENGINES, '        spaces = [MemSpace.SHARED if src is Source.SHARED else MemSpace.TMEM\n',
             '        spaces = [MemSpace.SHARED if src is not Source.REGISTER else MemSpace.TMEM\n', 1)),
        ('the allocation slot taken for a window',
         sub(ALLOC, '               and t.type.space is not MemSpace.TMEM for t in s.target)\n',
             '               for t in s.target)\n', 1)),
        ('the wait making nothing in tensor memory valid',
         sub(BUILD, '            accesses = (tuple(Access(Effect.READ | Effect.WRITE,\n                                     MemSpace.TMEM, v) for v in tmem)\n',
             '            accesses = (()\n', 1)),
        ('sm_90a taken for a target with tcgen05',
         sub(TARGET, "                and getattr(self.hw, 'tmem_columns', None) is not None)\n",
             "                and (self.hw.sm_level() or 0) >= 90)\n", 1)),
        ('the interpreter not checking the operands at the phase',
         sub(ORACLE, "        for writes, reads, issued in landing:\n            for base, slot, value in reads:\n",
             "        for writes, reads, issued in landing:\n            for base, slot, value in ():\n", 1)),
        ('the interpreter reading a cell a product writes',
         sub(ORACLE, "            if cell in state['overlay']:\n                raise Abort(f'tensor memory at lane {lane}, column '\n",
             "            if False:\n                raise Abort(f'tensor memory at lane {lane}, column '\n", 1)),
        ('the rows of D along the columns',
         sub(ORACLE, "                cell = self._tmem_cell(r, d_column + c, stmt, 'D')\n",
             "                cell = self._tmem_cell(c, d_column + r, stmt, 'D')\n", 1)),
        ('a warp reaching every quarter',
         sub(ORACLE, '        if address >> 16 != quarter:\n', '        if False:\n', 1)),
        ('A in tensor memory read along the lanes',
         sub(ORACLE, "                    cell = self._tmem_cell(r + (a_address >> 16),\n                                           (a_address & 0xFFFF) + x // per,\n",
             "                    cell = self._tmem_cell(x // per + (a_address >> 16),\n                                           (a_address & 0xFFFF) + r,\n", 1)),
        ('tensor memory freed in flight taken',
         sub(ORACLE, "            if state['open'] or any(records for _, records\n                                    in state['bound']) \\\n                    or state['overlay']:\n",
             "            if False:\n", 1)),
        ('the commit helper committing nothing',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'), '    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::"\n'
                      '                 "cluster.b64 [%0];" ::"r"(bulk_shared_address(cursor.barrier))\n'
                      '                 : "memory");\n', '', 1)),
        ('the wait for a load waiting for nothing',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'), '  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");\n', '', 1)),
        ('no target taken for one with tcgen05',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'), '#define TENSORFORGE_TCGEN05 1\n', '', 1)),
    ]),
    # The Blackwell data-center family in the descriptions -- sm_100, sm_103,
    # sm_107 and sm_110 with their `a` and `f` targets, and sm_121: what the
    # rows state (tensor memory, shared memory and its opt-in, the
    # descriptor's address bits), the targets' tcgen05, register budgets and
    # columns, sm_101's refusal, nvcc's flags and the tensor memory checks,
    # the harness's cache key, the builder's columns, and what `cuda.h` makes
    # of each target.  The `cuda.h` checks need a local nvcc.
    'blackwell': ('tests/test_blackwell_family.py', [
        ('an f target taken for no family',
         sub(TARGET, "                and model.endswith('f'))\n",
             "                and model.endswith('F'))\n", 1)),
        ('tcgen05 on a part without tensor memory',
         sub(TARGET, "                and getattr(self.hw, 'tmem_columns', None) is not None)\n",
             "                and True)\n", 1)),
        ('tcgen05 on the plain targets',
         sub(TARGET, "        return (self.backend == 'cuda'\n                and (self.arch_specific() or self.family_specific())\n                and getattr(",
             "        return (self.backend == 'cuda'\n                and getattr(", 1)),
        ('no register budgets on the family targets',
         sub(TARGET, "                and (self.arch_specific() or self.family_specific()))\n",
             "                and self.arch_specific())\n", 1)),
        ('the exclusive columns never answered',
         sub(TARGET, '        if exclusive and wider is not None:\n', '        if False:\n', 1)),
        ('the exclusive columns answered for a plain allocation',
         sub(TARGET, '        if exclusive and wider is not None:\n',
             '        if wider is not None:\n', 1)),
        ('the columns read from the lanes',
         sub(Path('src/tensorforge/common/vm/hw_descr.py'),
             "    self.tmem_columns = _int_or_none(param_table.get('tmem_columns'))\n",
             "    self.tmem_columns = _int_or_none(param_table.get('tmem_lanes'))\n", 1)),
        ('the opt-in read as the planning limit',
         sub(Path('src/tensorforge/common/vm/hw_descr.py'),
             "        parseBytes(param_table['max_local_mem_size_per_block_oversized'])\n",
             "        parseBytes(param_table['max_local_mem_size_per_block'])\n", 1)),
        ('sm_101 refused without its new name',
         sub(Path('src/tensorforge/common/vm/hw_descr.py'), '  if arch in RENAMED:\n',
             '  if False:\n', 1)),
        ("sm_107's exclusive columns a plain allocation's",
         sub(Path('src/tensorforge/common/vm/hw_descr_db.yml'), '  tmem_exclusive_columns: 576\n',
             '  tmem_exclusive_columns: 512\n', 1)),
        ("sm_107's descriptor at 14 bits",
         sub(Path('src/tensorforge/common/vm/hw_descr_db.yml'), '  matrix_descriptor_address_bits: 15\n',
             '  matrix_descriptor_address_bits: 14\n', 1)),
        ('sm_107f described as sm_100',
         sub(Path('src/tensorforge/common/vm/hw_descr_db.yml'), '- arch: sm_107f\n  base: sm_107\n',
             '- arch: sm_107f\n  base: sm_100\n', 1)),
        ('Thor without tensor memory',
         sub(Path('src/tensorforge/common/vm/hw_descr_db.yml'),
             "  # sm_100's, presumably: tcgen05 is there, `.kind::i8` included.\n"
             '  tmem_lanes: 128\n  tmem_columns: 512\n', '', 1)),
        ('a family target built as an arch-specific one',
         sub(Path('src/tensorforge/toolchain.py'),
             "            return [f'-gencode=arch=compute_{level}f,code=sm_{level}f']\n",
             "            return [f'-gencode=arch=compute_{level}a,code=sm_{level}a']\n", 1)),
        ('a family target built as a part',
         sub(Path('src/tensorforge/toolchain.py'),
             "    return (arch.startswith('sm_') and arch.endswith('f')\n",
             "    return (arch.startswith('sm_') and arch.endswith('F')\n", 1)),
        ('the tensor memory checks on a target without tcgen05',
         sub(Path('src/tensorforge/toolchain.py'),
             '        return [self.TMEM_ACCESS_CHECK] if tcgen05 else []\n',
             '        return [self.TMEM_ACCESS_CHECK]\n', 1)),
        ('the tensor memory checks never built in',
         sub(Path('src/tensorforge/toolchain.py'),
             '        return self._target(arch) + self.check_flags(arch)\n',
             '        return self._target(arch)\n', 1)),
        ('the tensor memory checks on by default',
         sub(Path('src/tensorforge/toolchain.py'),
             "    return os.environ.get(name, '') in ('1', 'true', 'yes', 'on')\n",
             "    return os.environ.get(name, '1') in ('1', 'true', 'yes', 'on')\n", 1)),
        ("sm_101's report build back for Thor's",
         sub(Path('src/tensorforge/toolchain.py'),
             "    ARCH_SPECIFIC = ('sm_90', 'sm_100', 'sm_103', 'sm_107', 'sm_110',\n",
             "    ARCH_SPECIFIC = ('sm_90', 'sm_100', 'sm_103', 'sm_107', 'sm_101',\n", 1)),
        ('the harness keying a build with the checks as one without',
         sub(Path('tests/harness/toolchain.py'),
             '        if checks:\n            h.update(" ".join(checks).encode())\n',
             '        if False:\n            h.update(" ".join(checks).encode())\n', 1)),
        ('the builder allocating past its target',
         sub(BUILD, '        if reach is not None and columns > reach:\n', '        if False:\n', 1)),
        ("sm_107's family without tcgen05",
         sub(CUDA_H, '      __CUDA_ARCH_FAMILY_SPECIFIC__ == 1070 ||                                 \\\n',
             '', 1)),
        ("sm_110's family without tcgen05",
         sub(CUDA_H, '      __CUDA_ARCH_FAMILY_SPECIFIC__ == 1100))\n',
             '      __CUDA_ARCH_FAMILY_SPECIFIC__ == 1110))\n', 1)),
        ("sm_107's descriptor field cut to 14 bits",
         sub(CUDA_H, '#define TENSORFORGE_MATRIX_ADDRESS_BITS 15\n',
             '#define TENSORFORGE_MATRIX_ADDRESS_BITS 14\n', 1)),
        ("the 15 bits on sm_107a alone",
         sub(CUDA_H, '     __CUDA_ARCH_FAMILY_SPECIFIC__ == 1070)\n#define TENSORFORGE_MATRIX_ADDRESS_BITS 15\n',
             '     __CUDA_ARCH_FAMILY_SPECIFIC__ == 1071)\n#define TENSORFORGE_MATRIX_ADDRESS_BITS 15\n', 1)),
        ('the start address masked to 14 bits whatever the target',
         sub(CUDA_H, '          ((1ull << TENSORFORGE_MATRIX_ADDRESS_BITS) - 1ull));\n',
             '          0x3FFFull);\n', 1)),
    ]),
    # The tensor memory accelerator's copy of a box through a tensor map
    # (engine `tma`, `engines.TensorMap`) and of its reduction into the
    # tensor (`tma_reduce`): the swizzle forms, the map's rules, the copy's,
    # the stride check of a batch and its fallback, the text, the
    # interpreter's model, the launcher's parameter and the encoding in
    # `cuda_tma.h` -- the last caught on the local GPU (sm_90 or newer),
    # where the boxes run.
    'tma': ('tests/test_tma.py', [
        ('the 64-byte swizzle XORing with the row of 64 bytes',
         sub(ENGINES, '    return XorSwizzle(swizzle // 16, 16 // size, line=8)\n',
             '    return XorSwizzle(swizzle // 16, 16 // size)\n', 1)),
        ('the swizzle permuting elements rather than chunks',
         sub(ENGINES, '    return XorSwizzle(swizzle // 16, 16 // size, line=8)\n',
             '    return XorSwizzle(swizzle // 16, 1, line=8)\n', 1)),
        ('a buffer of another layout taking the box',
         sub(ENGINES, '    if t.swizzle != form:\n',
             '    if False:\n', 1)),
        ('a box off 16 bytes along its rows taken',
         sub(ENGINES, '            and (inner * tmap.elem.size()) % TMA_GLOBAL_ALIGN):\n',
             '            and False):\n', 1)),
        ('a box off 128 bytes in the buffer taken',
         sub(ENGINES, '        if (start * elem.size()) % TMA_SHARED_ALIGN:\n',
             '        if False:\n', 1)),
        ('a box past the buffer taken',
         sub(ENGINES, '        if start + need > t.volume:\n',
             '        if False:\n', 1)),
        ("a swizzled box's rows dense in shared memory",
         sub(ENGINES, '        return self.swizzle or self.box[-1] * self.elem.size()\n',
             '        return self.box[-1] * self.elem.size()\n', 1)),
        ('a box row wider than its swizzle taken',
         sub(ENGINES, '        if self.swizzle and inner > self.swizzle:\n',
             '        if False:\n', 1)),
        ('a stride off 16 bytes taken',
         sub(ENGINES, '            if (n * size) % TMA_GLOBAL_ALIGN or n * size >= TMA_STRIDE_LIMIT:\n',
             '            if n * size >= TMA_STRIDE_LIMIT:\n', 1)),
        ('the dense strides one element each',
         sub(ENGINES, '            step = None if step is None or n is None else step * n\n',
             '            step = None if step is None or n is None else step\n', 1)),
        ('the box announced in elements',
         sub(ENGINES, '        return volume * self.elem.size()\n',
             '        return volume\n', 1)),
        ('an array of pointers through a map',
         sub(ENGINES, '    if kind in (Addressing.PTR_BASED, Addressing.INDEXED_POINTER):\n        return ("an element',
             '    if False:\n        return ("an element', 1)),
        ('a stride bound at run time through a map',
         sub(ENGINES, "    if getattr(addressing, 'stride', None) is RUNTIME:\n",
             '    if False:\n', 1)),
        ('a window of several runs as one bulk copy',
         sub(ENGINES, '    elif not contiguous:\n',
             '    elif False:\n', 1)),
        ('the copy counted in commit groups',
         sub(ENGINES, "    TransferEngine('tma', (Op.COPY_ASYNC,), Completion.BARRIER,\n",
             "    TransferEngine('tma', (Op.COPY_ASYNC,), Completion.GROUP,\n", 1)),
        ('the swizzle row its width again',
         sub(CORE, '        return (g ^ ((g // self.span) % self.width)) * self.granule + r\n',
             '        return (g ^ ((g // self.width) % self.width)) * self.granule + r\n', 1)),
        ('a row as long as the width kept apart',
         sub(CORE, '            if self.line == self.width:\n',
             '            if False:\n', 1)),
        ('the builder selecting by the width',
         sub(BUILD, '        bits = swz.span.bit_length() - 1\n',
             '        bits = swz.width.bit_length() - 1\n', 1)),
        ('a copy into a buffer off the period taken',
         sub(BUILD, "        if not placed or placed % align:\n            raise IRError(f'a tensor copy into {dst}, which is not placed on '\n",
             "        if False:\n            raise IRError(f'a tensor copy into {dst}, which is not placed on '\n", 1)),
        ('the copy announcing the padded box',
         sub(BUILD, "                 ('width', tmap.box_bytes()),\n                 ('shape', tuple(tmap.box)), ('map', tmap))\n",
             "                 ('width', tmap.shared_bytes()),\n                 ('shape', tuple(tmap.box)), ('map', tmap))\n", 1)),
        ('a descriptor over a buffer of another swizzle',
         sub(BUILD, '        if form is not None and form != engines.swizzle_form(desc.swizzle,\n',
             '        if False and form != engines.swizzle_form(desc.swizzle,\n', 1)),
        ('the coordinates outermost first in the text',
         sub(EMIT, '                               for c in reversed(s.copy_src_index))\n',
             '                               for c in s.copy_src_index)\n', 1)),
        ('a copy through a map on a target without one',
         sub(EMIT, '            if target is None or not target.tensor_maps():\n',
             '            if False:\n', 1)),
        ('sm_80 taken for one with tensor maps',
         sub(TARGET, '        return self.bulk_copy_path()\n\n    def arch_specific(self) -> bool:\n',
             "        return self.backend == 'cuda'\n\n    def arch_specific(self) -> bool:\n", 1)),
        ('the interpreter not swizzling the box',
         sub(ORACLE, '            address ^= ((address >> 7) & ((1 << bits) - 1)) << 4\n            yield (',
             '            yield (', 1)),
        ('the interpreter swizzling relative to the box',
         sub(ORACLE, '            address = start + row * pitch + at[-1] * width\n            address ^= ((address >> 7) & ((1 << bits) - 1)) << 4\n',
             '            address = row * pitch + at[-1] * width\n            address ^= ((address >> 7) & ((1 << bits) - 1)) << 4\n            address += start\n', 1)),
        ('the interpreter filling zeros for NaN',
         sub(ORACLE, "        fill = float('nan') if tmap.nan else 0.0\n"
             '        tracker = self.mem.tracker\n',
             '        fill = 0.0\n        tracker = self.mem.tracker\n', 1)),
        ('the interpreter taking other bytes than the box',
         sub(ORACLE, "        if int(tl.group('bytes')) != volume * tmap.size:\n",
             '        if False:\n', 1)),
        ('the interpreter taking a box off 128 bytes',
         sub(ORACLE, '        if start % 128:\n',
             '        if False:\n', 1)),
        ('the interpreter taking a box off 16 bytes along its rows',
         sub(ORACLE, '        if (coords[-1] * tmap.size) % 16:\n',
             '        if False:\n', 1)),
        ('the interpreter reading the coordinates outermost first',
         sub(ORACLE, "        coords = [int(self.ev(c)) for c in _top_level(tl.group('coords'),\n                                                      ',')][::-1]\n",
             "        coords = [int(self.ev(c)) for c in _top_level(tl.group('coords'),\n                                                      ',')]\n", 1)),
        ('the launcher dropping the NaN fill',
         sub(KPARAMS, "        nan = ', true' if tmap.fill == 'nan' else ''\n",
             "        nan = ''\n", 1)),
        ('the map a by-value copy in the kernel',
         sub(KPARAMS, "        return f'{storage}const CUtensorMap {self.name}'\n",
             "        return f'const CUtensorMap {self.name}'\n", 1)),
        ("the extents in TensorForge's order to the driver",
         sub(Path('src/tensorforge/include/tensorforge_device/cuda_tma.h'), '    globalDim[d] = dims[Rank - 1 - d];\n',
             '    globalDim[d] = dims[d];\n', 1)),
        ("the strides in TensorForge's order to the driver",
         sub(Path('src/tensorforge/include/tensorforge_device/cuda_tma.h'), '    globalStrides[d] = strides[Rank - 2 - d] * sizeof(T);\n',
             '    globalStrides[d] = strides[d] * sizeof(T);\n', 1)),
        ('the 128-byte swizzle encoded as the 64-byte one',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda_tma.h'), 'swizzle == 128  ? CU_TENSOR_MAP_SWIZZLE_128B\n',
             'swizzle == 128  ? CU_TENSOR_MAP_SWIZZLE_64B\n', 1)),
        ('the NaN fill encoded as zeros',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda_tma.h'), '                   nanFill ? CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA\n',
             '                   nanFill ? CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE\n', 1)),
        ('the third coordinate the second in the copy',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda_tma.h'), '        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2),\n        "r"(bulk_shared_address(cursor.barrier))\n',
             '        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c2), "r"(c1),\n        "r"(bulk_shared_address(cursor.barrier))\n', 1)),
        ('a reduction every thread issues taken',
         sub(ENGINES, "        if copy.predicate is None:\n            return 'every thread would add the box: no thread issues it alone'\n",
             "        if False:\n            return 'every thread would add the box: no thread issues it alone'\n", 1)),
        ('a reduction of doubles taken',
         sub(ENGINES, 'TMA_REDUCE_TYPES = (Datatype.F32, Datatype.I32, Datatype.U32)\n',
             'TMA_REDUCE_TYPES = (Datatype.F32, Datatype.F64, Datatype.I32, Datatype.U32)\n', 1)),
        ('a reduction read for coordinates where its box is',
         sub(ENGINES, '    coords = copy.copy_dst_index if reduce else copy.copy_src_index\n',
             '    coords = copy.copy_src_index\n', 1)),
        ('the wait leaving a bulk group reading',
         sub(ENGINES, "        return Lowered((f'tensorforge::bulkWaitRead<{count}>();',))\n",
             "        return Lowered((f'tensorforge::bulkWaitRead<{count + 1}>();',))\n", 1)),
        ('the reduction issued by every thread',
         sub(BUILD, '                          pure=False, movable=True, predicate=issue,\n',
             '                          pure=False, movable=True, predicate=None,\n', 1)),
        ('the wait for a reduction dropped with the copies',
         sub(EMIT, "                and s.attr('engine') not in ('tdm',) + engines.REDUCE_ENGINES\n",
             "                and s.attr('engine') not in ('tdm', 'bulk_reduce')\n", 1)),
        ("the reduction's coordinates outermost first",
         sub(EMIT, '                               for c in reversed(s.copy_dst_index))\n',
             '                               for c in s.copy_dst_index)\n', 1)),
        ('a reduction deciding the copies of cp.async',
         sub(EMIT, "        copies = [c for c in copies if c.counter != 'bulk'\n                  and c.attr('engine') not in engines.REDUCE_ENGINES]\n",
             "        copies = [c for c in copies if c.counter != 'bulk']\n", 1)),
        ('a drain leaving the reductions reading',
         sub(EMIT, "            if cls == 'all' and self._reductions:\n",
             '            if False:\n', 1)),
        ('the interpreter writing the box over the tensor',
         sub(ORACLE, '                self._add(dst, at, value)\n',
             '                dst[at] = value\n', 1)),
        ('the interpreter letting the box go at the issue',
         sub(ORACLE, '                self._add(dst, at, value)\n        tracker = self.mem.tracker\n'
                     '        if tracker is not None:\n            tracker.reduce_issue(tracker.lane, slots)\n',
             '                self._add(dst, at, value)\n        tracker = self.mem.tracker\n'
             '        if tracker is not None:\n            pass\n', 1)),
        ('the interpreter taking a write over a box read',
         sub(ORACLE, '        if slot in self._reduce_flight:\n',
             '        if False:\n', 1)),
        ('the reduction closed into no group',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda_tma.h'), '      "r"(c0), "r"(c1), "r"(bulk_shared_address(src))\n      : "memory");\n  asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n',
             '      "r"(c0), "r"(c1), "r"(bulk_shared_address(src))\n      : "memory");\n', 1)),
    ]),
    # The multi-element layout's operator steps on the asynchronous matrix
    # engines (part 4): the engine's choice and the group's size, B's
    # canonical stage and its ring, the wgmma and tcgen05 lowerings and
    # their D, the fallback to mma_sync's tiling.  The numbers are the
    # host oracle's.
    'measync': ('tests/test_multi_element_async.py', [
        ('wgmma taken on a target without it',
         sub(Path('src/tensorforge/generators/element_group.py'), "    if target.wgmma():\n        return 'wgmma'\n",
             "    if True:\n        return 'wgmma'\n", 1)),
        ('tcgen05 for a step four elements overfill',
         sub(Path('src/tensorforge/generators/element_group.py'), '    if target.tcgen05() and MIN_ELEMENTS * width <= TCGEN05_ROWS:\n',
             '    if target.tcgen05():\n', 1)),
        ('a step wider than the instruction on it',
         sub(Path('src/tensorforge/generators/element_group.py'), '    if step.rows[1] - step.rows[0] > ASYNC_N:\n        return None\n',
             '    if False:\n        return None\n', 1)),
        ('the engine held for nothing',
         sub(Path('src/tensorforge/generators/element_group.py'), '    choice = engine or context.get_user_options().matrix_engine\n',
             "    choice = 'auto'\n", 1)),
        ('a group of parts of warpgroups',
         sub(Path('src/tensorforge/generators/element_group.py'), '            elements -= elements % WARPGROUP_WARPS\n',
             '            elements -= 0\n', 1)),
        ("tcgen05's lanes overfilled",
         sub(Path('src/tensorforge/generators/element_group.py'), '            elements = min(elements,\n                           TCGEN05_ROWS // (step.cols[1] - step.cols[0]))\n',
             '            elements = min(elements, elements)\n', 1)),
        ('the core matrices along K a row apart',
         sub(Path('src/tensorforge/generators/element_group.py'), '        return ((n // 8) * self.depth * 8 + (k // e) * 8 * e + (n % 8) * e\n',
             '        return ((n // 8) * self.depth * 8 + (k // e) * e + (n % 8) * e\n', 1)),
        ('the stride byte offset one core matrix',
         sub(Path('src/tensorforge/generators/element_group.py'), '        return self.depth * 8 * self.size\n',
             '        return 128\n', 1)),
        ('B in fragments for an asynchronous engine',
         sub(Path('src/tensorforge/generators/element_group.py'), "                      'canonical' if asynchronous else 'fragments',\n",
             "                      'fragments',\n", 1)),
        ('B reaching past its window where a descriptor reads it',
         sub(ME_SECTION, "                b.op('lt', BOOL, row, r1, hint='in'), hint='in'),\n",
             "                b.op('lt', BOOL, row, r1 + 2, hint='in'), hint='in'),\n", 1,
             within='MultiElementOperators._canonical')),
        ('B unsplit on the asynchronous engines',
         sub(Path('src/tensorforge/generators/element_group.py'), "                      split and step.lowering in ('mma_sync',)\n                      + ASYNC_LOWERINGS,\n",
             "                      split and step.lowering == 'mma_sync',\n", 1)),
        ('A unpitched for the asynchronous engines',
         sub(Path('src/tensorforge/generators/element_group.py'), "        if step.lowering not in ('mma_sync',) + ASYNC_LOWERINGS:\n",
             "        if step.lowering != 'mma_sync':\n", 1)),
        ("the fill without mma_sync's tiling behind",
         sub(Path('src/tensorforge/generators/element_group.py'), '    if tilings and asynchronous(tilings[0]):\n',
             '    if False:\n', 1)),
        ("the warpgroup's warps on the same rows",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "                   b.op('mul', INDEX, warp, 16, hint='m'), hint='m')\n",
             "                   b.op('mul', INDEX, warp, 0, hint='m'), hint='m')\n", 1)),
        ('D written over by every wgmma',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "                b.fence(FenceKind.REGISTERS, engine='wgmma', registers=own)\n                for ia, ib in plan.products:\n                    b.wgmma(n, halves[ia], bs[ib], accs,\n                            scale_d=0 if first else 1, layouts=layouts,\n",
             "                b.fence(FenceKind.REGISTERS, engine='wgmma', registers=own)\n                for ia, ib in plan.products:\n                    b.wgmma(n, halves[ia], bs[ib], accs,\n                            scale_d=0, layouts=layouts,\n", 1)),
        ("the products without A's lower half",
         sub(Path('src/tensorforge/generators/element_group.py'), '    return nvidia.TF32_PLAN if stage.split else TF32_HALVES_BY_WHOLE\n',
             "    return (nvidia.terms.TermPlan('3xtf32', nvidia.TF32_FORM, nvidia.TF32_FORM, ((0, 0), (0, 1)), (0, 0))\n"
             '            if stage.split else TF32_HALVES_BY_WHOLE)\n', 1)),
        ('no wait for the products',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "    b.matrix_wait('wgmma', keep, registers=registers,\n                  reads=[x for _, reads in done for x in reads])\n",
             '', 1)),
        ('D read with its last products in flight',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '            _wgmma_retire(b, flight, 0, accs)\n',
             '            _wgmma_retire(b, flight, 1, accs)\n', 1)),
        ('no fence of the registers',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "                b.fence(FenceKind.REGISTERS, engine='wgmma', registers=own)\n",
             '', 1)),
        ("the warp's tile rather than its warpgroup's",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "        tile = b.op('add', INDEX, wg, b.op('mul', INDEX, loop.induction,\n",
             "        tile = b.op('add', INDEX, warp, b.op('mul', INDEX, loop.induction,\n", 1)),
        # The converting ring's issue (`_tcgen05_resident`), on lines the
        # prepared ring's (`_tcgen05_ring`, ahead of it) does not share: a
        # count-1 anchor on a shared line mutates the copy these tests never
        # build.  opring mutates the prepared ring's.
        ("A's lower half at the upper's columns",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '        upper_at = columns[step.products.index(product)]\n        lower_at = upper_at + stage.depth\n',
             '        upper_at = columns[step.products.index(product)]\n        lower_at = upper_at\n', 1)),
        ('D written over by every tcgen05',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '                          enable_input_d=0 if first else 1,\n                          a_column=(upper_at, lower_at)[ia] + piece.k0 + kt,\n',
             '                          enable_input_d=0,\n                          a_column=(upper_at, lower_at)[ia] + piece.k0 + kt,\n', 1)),
        ('the products committed by nobody',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "            continue\n        b.commit_group('tcgen05', object=cursor, issue=issue)\n        if copy is not None and i + 1 < len(pieces):\n",
             "            continue\n        if copy is not None and i + 1 < len(pieces):\n", 1)),
        ('D read from its stage before the lane-holding warps wrote it',
         sub(ME_SECTION, "    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')\n    b.barrier(trip.meet)\n    threads = trip.group.threads * trip.group.elements\n",
             "    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')\n    threads = trip.group.threads * trip.group.elements\n", 1)),
        ('a band of warps the group does not hold whole storing A',
         sub(ME_SECTION, '    k_lo, k_hi = product.depth\n    bands = max(1, trip.group.elements // 4)\n',
             '    k_lo, k_hi = product.depth\n    bands = trip.group.elements // 4 + 1\n', 1)),
        ('every product\'s A at D\'s end in one round',
         sub(ME_SECTION, '            at.append(column)\n            column += 2 * depth\n',
             '            at.append(n)\n            column += 2 * depth\n', 1)),
        ('the chunk read where it is put',
         sub(ME_SECTION, '        if i + 1 < len(pieces):\n            ahead[i + 1] = fetch(i + 1)\n',
             '        if False:\n            ahead[i + 1] = fetch(i + 1)\n', 1)),
        ('a streamed step of one product taken apart',
         sub(ME_SECTION, '    return n + 2 * max(depths), tuple(n for _ in depths), False\n',
             '    return n + 2 * max(depths), tuple(n for _ in depths), len(depths) == 1\n', 1)),
        ('the tensor memory allocated again by a trip',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '    padded = M < TCGEN05_ROWS\n    tmem = trip.tmem\n',
             '    padded = M < TCGEN05_ROWS\n    tmem = b.tmem_alloc(256, arena=GeneralLexicon.TOTAL_SHR_MEM)\n', 1)),
        ('a D stage a tcgen05 step',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '    if trip.dstage is None:\n',
             '    if True:\n', 1)),
        ("the tensor memory's slot a warp's own",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '            columns, arena=GeneralLexicon.TOTAL_SHR_MEM) if columns else None\n',
             '            columns) if columns else None\n', 1)),
        ("the products' mbarrier a warp's own",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '                            participants=trip.meet,\n                            arena=GeneralLexicon.TOTAL_SHR_MEM)\n',
             '                            participants=trip.meet)\n', 1)),
        ('the tensor memory never freed',
         sub(Path('src/tensorforge/generators/generator.py'), '        self._section.post_ir.append(MultiElementRelease(self._context,\n                                                         operators))\n',
             '        pass\n', 1)),
        ('D\'s rows past the first two warps never loaded',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "    holds = b.op('lt', BOOL, trip.slot, 4, hint='lanes')\n",
             "    holds = b.op('lt', BOOL, trip.slot, 2, hint='lanes')\n", 1)),
        ('an accumulating step storing',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '                predicate=keep, atomic=not step.assigns)\n',
             '                predicate=keep, atomic=False)\n', 1)),
        ("B's lower half over its upper",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "                        b.op('add', INDEX, slot, cells, hint='s'))\n",
             '                        slot)\n', 1)),
        ('B staged without the proxy fence',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '            builder.fence(FenceKind.PROXY)\n        builder.barrier(Participants.BLOCK)\n',
             '        builder.barrier(Participants.BLOCK)\n', 1)),
        # B's zeros past the window's contraction: an input's padding holds
        # its column's first row, which the padded steps of K multiply by
        # them (`element_group.Stage`).  wgmma reads that padding through
        # ldmatrix (the chain's I); tcgen05 stores A's padding as zeros.
        ("B's padding ones",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'),
             "                         b.const(0.0, fp), hint='k')\n"
             "            # `(n / 8) depth 8 + (k / 4) 32 + (n % 8) 4 + k % 4`\n",
             "                         b.const(1.0, fp), hint='k')\n"
             "            # `(n / 8) depth 8 + (k / 4) 32 + (n % 8) 4 + k % 4`\n", 1)),
        ("a chunk's padding ones",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'),
             "        value = b.op('select', fp, inside, value, b.const(0.0, fp),\n"
             "                     hint='k')\n",
             "        value = b.op('select', fp, inside, value, b.const(1.0, fp),\n"
             "                     hint='k')\n", 1)),
        ("a held plan built on the target's engine",
         sub(Path('src/tensorforge/generators/generator.py'), "      engine = (None if element_group.asynchronous(planned)\n                else 'mma_sync')\n",
             '      engine = None\n', 1)),
        ("the ring left out of the block's room",
         sub(Path('src/tensorforge/generators/element_group.py'), '                       if s.terms is not None)\n                 + ring_volume(section))\n',
             '                       if s.terms is not None))\n', 1)),
        ('B whole tried before its stream',
         sub(Path('src/tensorforge/generators/element_group.py'), '            tilings.append(lower(section, context, split=True,\n                                 streamed=True, prepared=asked, star=star,\n                                 output=output))\n',
             '', 1)),
        ('a streamed stage staged whole besides',
         sub(Path('src/tensorforge/generators/element_group.py'), '        if self.streamed:\n            return 0\n',
             '', 1)),
        ("the plan's stream not built",
         sub(Path('src/tensorforge/generators/generator.py'), '          streamed=element_group.streamed(planned),\n',
             '          streamed=False,\n', 1)),
        ("a chunk's lower halves over its upper",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "            b.store(ring, _as_float(b, lower),\n                    b.op('add', INDEX, place, cells, hint='s'),\n                    predicate=live)\n",
             '            b.store(ring, _as_float(b, lower), place, predicate=live)\n', 1)),
        ("a chunk's rows of K read from the window's first",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), "        col = _index(b, 'add', k, d0 + k0, 'c')\n",
             "        col = _index(b, 'add', k, d0, 'c')\n", 1)),
        ("a chunk's core matrices the depth apart",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '                              sbo=self.rows * 8 * size, form=form)\n',
             '                              sbo=self.stage.stride, form=form)\n', 1)),
        ('every chunk in the first slot',
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '            at = (len(pieces) % RING_SLOTS) * slot\n',
             '            at = 0\n', 1)),
        ("wgmma's A at the product's first rows a chunk",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '            plan = _plan(stage)\n            k_lo = product.depth[0] + piece.k0\n',
             '            plan = _plan(stage)\n            k_lo = product.depth[0]\n', 1)),
        ("tcgen05's A at the product's first columns a chunk",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '                          a_column=(upper_at, lower_at)[ia] + piece.k0 + kt,\n',
             '                          a_column=(upper_at, lower_at)[ia] + kt,\n', 1)),
        ("no barrier behind wgmma's chunk",
         sub(Path('src/tensorforge/backend/instructions/compute/multi_element.py'), '            b.fence(FenceKind.PROXY)\n            b.barrier(trip.meet)\n        if flight:',
             '            b.fence(FenceKind.PROXY)\n        if flight:', 1)),
    ]),
    # The multi-element layout (`generators.element_group`, `compute.
    # multi_element`, `Trip.ELEMENT_GROUP`): the classification and its
    # steps, the fill rule, the option, the loop's group, and the lowerings
    # -- the FMA forms and the matrix tiling: the staging and the operators'
    # stages, the instructions' own barriers (a build without the barrier
    # optimization), the masks, each product's window, the contractions, D's
    # way to its buffer and to the output.  Three shapes: the volume, a chain
    # with the star at the end, and a reused intermediate.  The numbers are
    # the host oracle's and the local GPU's.
    'multielement': ('tests/test_multi_element.py', [
        ('a product adding outside its window',
         sub(ME_SECTION, '            if (product.rows, product.cols) == (rows, cols):\n',
             '            if True:\n', 1)),
        ('the element\'s write without its mask',
         sub(ME_SECTION, '            predicate = self.mask\n',
             '            predicate = None\n', 1)),
        ('every warp staging into the first slot',
         sub(ME_SECTION, "                                group.elements, hint='slot'))\n",
             "                                1, hint='slot'))\n", 1)),
        ('a step reading what the block has not finished writing',
         sub(ME_SECTION, '            if written & reads or dests & (written | read):\n',
             '            if dests & (written | read):\n', 1,
             within='MultiElementSection.gen_ir')),
        ('a step writing what the block has not finished reading',
         sub(ME_SECTION, '            if written & reads or dests & (written | read):\n',
             '            if written & reads:\n', 1,
             within='MultiElementSection.gen_ir')),
        ('the operators read before the block has copied them',
         sub(ME_SECTION, '        builder.barrier(Participants.BLOCK)\n        self._zero_big(builder)\n',
             '        self._zero_big(builder)\n', 1)),
        ('a trip\'s staging written over the last trip\'s reads',
         sub(ME_SECTION, '            builder.barrier(Participants.BLOCK)\n'
                         '        tokens = []\n',
             '            pass\n        tokens = []\n', 1)),
        ('an accumulating step assigning',
         sub(ME_SECTION, '        if not step.assigns:\n', '        if False:\n', 1,
             within='_Trip.write')),
        ('a buffer read at another height than staged',
         sub(ME_SECTION, "            b, row, col, (buffer.rows[0], buffer.cols[0]), buffer.pitch),\n",
             "            b, row, col, (buffer.rows[0], buffer.cols[0]), buffer.pitch + 1),\n", 1)),
        ('a short contraction cut short',
         sub(ME_SECTION, '        for k in range(lo, hi):\n',
             '        for k in range(lo, hi - 1):\n', 1)),
        ('a long contraction cut short',
         sub(ME_SECTION, '    with b.for_(lo, hi, 1, inits=(0.0,), types=(trip.fp,),\n',
             '    with b.for_(lo, hi - 1, 1, inits=(0.0,), types=(trip.fp,),\n', 1)),
        # The FMA form over the operators' nonzeros (`element_group.Terms`,
        # `multi_element._sparse`): the terms, their tables and their room,
        # the walk and its guards, and the emitter's count of it.
        ('the terms\' rows in their own order',
         sub(ME_GROUP, '                         key=lambda i: (-count[i], i)))\n',
             '                         key=lambda i: i))\n', 1)),
        ('an accumulating step walking rows without terms',
         sub(ME_GROUP, '                          if step.assigns or count[i]),\n',
             '                          if True),\n', 1)),
        ('an assigning step leaving its rows without terms unwritten',
         sub(ME_GROUP, '                          if step.assigns or count[i]),\n',
             '                          if count[i]),\n', 1)),
        ('a product\'s last column of nonzeros left out',
         sub(ME_GROUP, '        per.append({i: [k for k in range(k0, k1) if pattern.is_nz((i, k))]\n',
             '        per.append({i: [k for k in range(k0, k1 - 1) if pattern.is_nz((i, k))]\n', 1)),
        ('an operator\'s cells read transposed',
         sub(ME_GROUP, '    return (row - lower[0]) + (col - lower[1]) * int(tensor.bbox.sizes()[0])\n',
             '    return (col - lower[1]) + (row - lower[0]) * int(tensor.bbox.sizes()[0])\n', 1)),
        ('the terms taken where the zeros are not to be skipped',
         sub(ME_GROUP, "            terms=nonzero_terms(s) if sparse and lowering == 'fma'\n",
             "            terms=nonzero_terms(s) if lowering == 'fma'\n", 1)),
        ('the operators staged as stored beside their terms',
         sub(ME_GROUP, '                if step.terms is None:\n                    add(Stage(t))\n',
             '                if True:\n                    add(Stage(t))\n', 1)),
        ('the terms\' room left out of the group\'s',
         sub(ME_GROUP, '                 + sum(s.terms.volume for s in section.steps\n',
             '                 + 0 * sum(s.terms.volume for s in section.steps\n', 1)),
        ('a row\'s count where its first nonzero belongs',
         sub(ME_GROUP, '                                      for v in (firsts[p][s],\n'
                       '                                                self.counts[p][s]))))\n',
             '                                      for v in (self.counts[p][s],\n'
             '                                                firsts[p][s]))))\n', 1)),
        ('a lane walking one term past its row',
         sub(ME_SECTION, "                    held_here = b.op('lt', BOOL, t, terms_here, hint='in')\n",
             "                    held_here = b.op('le', BOOL, t, terms_here, hint='in')\n", 1)),
        ('the walk\'s guard claiming every lane of every step',
         sub(ME_SECTION, '                                      attrs=_lanes_active(sum(held),\n',
             '                                      attrs=_lanes_active(steps * live,\n', 1)),
        ('the last chunk\'s lanes past the outputs not held off',
         sub(ME_SECTION, "        if live < lanes:\n            with b.if_(b.op('lt', BOOL, o, count, hint='in'),\n",
             "        if False:\n            with b.if_(b.op('lt', BOOL, o, count, hint='in'),\n", 1)),
        ('a term reading the group operand a row off',
         sub(ME_SECTION, "                              group.rows[0], 'b')\n",
             "                              group.rows[0] - 1, 'b')\n", 1)),
        ('every product\'s values packed from the tables\' start',
         sub(ME_SECTION, "                        _index(b, 'add', e, base, 'e'))\n",
             '                        e)\n', 1)),
        ('every product walking from the first\'s nonzeros',
         sub(ME_SECTION, "                first_term = b.load(info, _index(b, 'add', at, 1 + 2 * p,\n",
             "                first_term = b.load(info, _index(b, 'add', at, 1,\n", 1)),
        ('the windows\' walk over the outputs past the last',
         sub(ME_SECTION, '        if count % lanes == 0:\n', '        if True:\n', 1)),
        ('a product\'s window guard claiming the whole step',
         sub(ME_SECTION, '                                  attrs=_lanes_active(window, count))\n',
             '                                  attrs=_lanes_active(count, count))\n', 1)),
        ('the tail of the outputs counted whole',
         sub(ME_SECTION, '                   attrs=_lanes_active(count, chunks * lanes)):\n',
             '                   attrs=_lanes_active(chunks * lanes, chunks * lanes)):\n', 1)),
        ('a step with terms read over its windows',
         sub(ME_SECTION, '    (_sparse if step.terms is not None else _per_output)(trip, step)\n',
             '    _per_output(trip, step)\n', 1)),
        ('an if with results losing its statement\'s attributes',
         sub(BUILD, '                               regions=regions, pure=False, movable=False,\n'
                    '                               attrs=self._attrs))\n',
             '                               regions=regions, pure=False, movable=False))\n', 1)),
        # The lanes form (`element_group.Lanes`, `multi_element._lanes`,
        # `Trip.LANE_GROUP`): its plan and cones, the walk, the row tiles,
        # the column's write-back, the traversal and the count.
        ('the lanes form taking a mixing product of an intermediate',
         sub(ME_GROUP, '                if p.first.tensor.is_tmp:\n',
             '                if False:\n', 1)),
        ('`auto` the lanes form',
         sub(ME_GROUP, "    return FMA_FORMS.get(getattr(context.target.hw, 'vendor', None), 'warp')\n",
             "    return FMA_FORMS.get(getattr(context.target.hw, 'vendor', None), 'lanes')\n", 1)),
        # `multi_element` `auto` (`element_group.auto_takes`, `AUTO_LANES`)
        # and the generator's gates it passes as `force` does.
        ('`auto` taking F64 on Intel',
         sub(ME_GROUP, "AUTO_LANES: Dict[str, Tuple[Datatype, ...]] = {'intel': (Datatype.F32,)}\n",
             "AUTO_LANES: Dict[str, Tuple[Datatype, ...]] = {'intel': (Datatype.F32, Datatype.F64)}\n", 1)),
        ('`auto` taking AMD\'s F32, which nothing has measured',
         sub(ME_GROUP, "AUTO_LANES: Dict[str, Tuple[Datatype, ...]] = {'intel': (Datatype.F32,)}\n",
             "AUTO_LANES: Dict[str, Tuple[Datatype, ...]] = {'intel': (Datatype.F32,),\n"
             "                                               'amd': (Datatype.F32,)}\n", 1)),
        ('`auto` taking several row ranges',
         sub(ME_GROUP, '    if len(lanes.ranges) > 1:\n        return None, (f\'the lanes form cuts the output into \'\n',
             '    if False:\n        return None, (f\'the lanes form cuts the output into \'\n', 1)),
        ('`auto` taking the lanes form where the warp form is asked for',
         sub(ME_GROUP, "    if context.get_user_options().multi_element_fma == 'warp':\n",
             '    if False:\n', 1)),
        ('`auto` in the option\'s FMA form',
         sub(ME_GROUP, "    group, why = fill(section, context, form=(\n"
                       "        'slots' if taken.mapping is not None else 'lanes'))\n",
             '    group, why = fill(section, context)\n', 1)),
        ('`force` under `auto`\'s rule',
         sub(ME_GROUP, "    if mode != 'force':\n        declined = ''\n",
             "    if True:\n        declined = ''\n", 1)),
        ('a kernel `auto` takes cut by fission',
         sub(GEN, "    if (opts.multi_element in ('force', 'auto')\n"
                  "        or element_group.tile_asked(self._context) == 'high'):\n",
             "    if (opts.multi_element == 'force'\n"
             "        or element_group.tile_asked(self._context) == 'high'):\n", 1)),
        ('a description `auto` takes reassociated',
         sub(GEN, "    elif (options.multi_element != 'auto'\n"
                  "          and element_group.tile_asked(context) != 'high'):\n      return False\n",
             '    else:\n      return False\n', 1)),
        ('a cone needing the rows it writes, not the ones it reads',
         sub(ME_GROUP, '                    here = {k for i in here for k, _ in nonzeros.get(i, ())}\n',
             '                    here = set(here)\n', 1)),
        ('a product reading the first write of a reused intermediate',
         sub(ME_GROUP, '            last[id(step.dest)] = step\n',
             '            last.setdefault(id(step.dest), step)\n', 1)),
        ('the plan\'s estimate without the row tile',
         sub(ME_GROUP, '                    + max(materialized, small * columns + row * tile))\n',
             '                    + max(materialized, small * columns + row))\n', 1)),
        ('the column classes past the block\'s warps',
         sub(ME_GROUP, '            kinds = max(1, min(classes, LANE_WARPS // count))\n',
             '            kinds = classes\n', 1)),
        ('a range cut by its work alone',
         sub(ME_GROUP, '        cuts = (lo,) + min(best[hi], key=lambda t: (t[0] + t[1], t[2]))[2]\n',
             '        cuts = (lo,) + min(best[hi], key=lambda t: (t[0], t[2]))[2]\n', 1)),
        ('a range cut where its two parts are closest',
         sub(ME_GROUP, '        cuts = (lo,) + min(best[hi], key=lambda t: (t[0] + t[1], t[2]))[2]\n',
             '        cuts = (lo,) + min(best[hi], key=lambda t: (t[1], t[2]))[2]\n', 1)),
        ('a range a lane does not hold',
         sub(ME_GROUP, '                        range(a, b), tile, columns, need) > limit):\n'
                       '                    break\n',
             '                        range(a, b), tile, columns, need) > limit):\n'
                       '                    pass\n', 1)),
        ('a range\'s work counting the cone its rows share again',
         sub(ME_GROUP, '                    work += sum(weight.get(i, 0) for i in rows - mine)\n'
                       '                    mine |= rows\n',
             '                    work += sum(weight.get(i, 0) for i in rows)\n'
                       '                    mine |= rows\n', 1)),
        ('a row of a tile read at its neighbour',
         sub(ME_SECTION, "        return b.extract(self.tiles[key], row - first, hint='e')\n",
             "        return b.extract(self.tiles[key], (row - first + 1) % self.width, hint='e')\n", 1)),
        ('a product of another column window counted in',
         sub(ME_SECTION, '        if product.cols == step.cols:\n            return value\n',
             '        if True:\n            return value\n', 1)),
        ('the output\'s column not read where its steps accumulate',
         sub(ME_SECTION, '            trip.acc[(i, j)] = (None if steps[0].assigns or late\n',
             '            trip.acc[(i, j)] = (None if True\n', 1)),
        ('a tile written where a row of it is not',
         sub(ME_SECTION, '            if claim is not None and all((r, j) in values for r in tile):\n',
             '            if claim is not None:\n', 1)),
        ('a lane\'s write without its mask',
         sub(ME_SECTION, '                    _address(b, tensor, i, col), predicate=predicate)\n',
             '                    _address(b, tensor, i, col))\n', 1)),
        # Not 'a walk sharing the last walk's reads' (`begin_operation`'s
        # `force` dropped, both of a walk's boundaries -- at its start, and
        # after a product of a held column -- with it): every lanes kernel
        # the tests build comes out the same but for its values' numbers on
        # sm_90, gfx942 and PVC -- a walk's reads are its own already
        # (`_LaneTrip.own`'s tiles, the walk's anchor) -- so no test can tell
        # it; it was missed since milestone 2.
        ('the columns\' loop not rolled',
         sub(ME_SECTION, "        with b.for_(0, passes, 1, hint='c', rolled=True, unroll=1) as loop:\n",
             "        with b.for_(0, passes, 1, hint='c', unroll=1) as loop:\n", 1)),
        ('the lane group starting at the warps\' rows',
         sub(BATCHLOOP, "            return f'{self._group_size} * ({lexic.block_idx_x})'\n",
             "            return f'{lexic.block_dim_y} * ({lexic.block_idx_x})'\n", 1)),
        ('the lane group\'s element the warp\'s',
         sub(BATCHLOOP, "            writer(f'const auto {self._lane()} = {lexic.thread_idx_x};')\n",
             "            writer(f'const auto {self._lane()} = {lexic.thread_idx_y};')\n", 1)),
        ('the lane group\'s trips not the block\'s',
         sub(BATCHLOOP, '        if self._mults_per_block == 1 or self._trip is Trip.LANE_GROUP or (\n',
             '        if self._mults_per_block == 1 or (\n', 1)),
        ('the lane groups a stride of warps apart',
         sub(GEN, "      stride = f'({lexic.grid_dim_x} * {self._element_group.elements})'\n",
             "      stride = f'({lexic.grid_dim_x} * {lexic.block_dim_y})'\n", 1)),
        ('the lanes form\'s flops a warp\'s for an element',
         sub(BOUND, '        lanes = group.warps\n', '        lanes = lanes\n', 1)),
        ('a step over its first product\'s rows only',
         sub(ME_GROUP, '        return _union([p.rows for p in self.products])\n',
             '        return self.products[0].rows\n', 1)),
        ('products into one destination never one step',
         sub(ME_GROUP, '        if (into and p.add and p.kind is into[0][0].kind\n'
                       '                and p.kind is not Kind.SCALE):\n',
             '        if False:\n', 1)),
        ('a step left open past a read of its destination',
         sub(ME_GROUP, '            if id(members[0].dest.tensor) in reads or dest in read_by:\n',
             '            if dest in read_by:\n', 1)),
        ('a step left open past a write of what it reads',
         sub(ME_GROUP, '            if id(members[0].dest.tensor) in reads or dest in read_by:\n',
             '            if id(members[0].dest.tensor) in reads:\n', 1)),
        ('an element\'s own operator taken for the batch\'s',
         sub(ME_GROUP, '    if tensor.addressing.kind is Addressing.NONE:\n',
             '    if False:\n', 1)),
        ('a small operand of any size',
         sub(ME_GROUP, '            if max(extents) > SMALL_EXTENT:\n',
             '            if False:\n', 1)),
        ('a group larger than the block\'s shared memory',
         sub(ME_GROUP, '                if (need <= budget\n',
             '                if (True\n', 1)),
        ('the work queue\'s loop taking a group',
         sub(ME_GROUP, '    if options.launch_control:\n', '    if False:\n', 1)),
        ('`auto` taking the layout as `force` does',
         sub(ME_GROUP, "    if mode != 'force':\n        declined = ''\n",
             "    if mode == 'never':\n        declined = ''\n", 1)),
        ('the layout on by default',
         sub(OPTIONS, "declare('multi_element',\n        default='off',\n",
             "declare('multi_element',\n        default='force',\n", 1)),
        ('a block of more than the group',
         sub(BATCHLOOP, '        if (self._trip is Trip.ELEMENT_GROUP\n                and mults != self._group_size + self._producer_rows):\n',
             '        if False:\n', 1)),
        ('the group\'s traversal one element a trip',
         sub(GEN, '      return self._element_group.elements\n', '      return 1\n', 1)),
        # The matrix tiling of operator steps.
        ('a product\'s B reaching past its window',
         sub(ME_SECTION, "                b.op('lt', BOOL, row, r1, hint='in'), hint='in'),\n",
             "                b.op('lt', BOOL, row, r1 + 2, hint='in'), hint='in'),\n", 1,
             within='MultiElementOperators._fragments')),
        ('B read from another lane\'s fragment',
         sub(ME_SECTION, "            'mul', INDEX, place, 32, hint='f'), trip.lane, hint='f'),\n",
             "            'mul', INDEX, place, 32, hint='f'), quad, hint='f'),\n", 1)),
        ('one product of a step tiled',
         sub(ME_SECTION, '            for p, product in enumerate(step.products):\n'
                         '                buffer = section.buffer(product.second.tensor)\n',
             '            for p, product in enumerate(step.products[:1]):\n'
             '                buffer = section.buffer(product.second.tensor)\n', 1)),
        ('a TF32 product left out',
         sub(ME_SECTION, '                for term, (fa, fb) in enumerate(products):\n',
             '                for term, (fa, fb) in enumerate(products[:1]):\n', 1)),
        ('D written past the step\'s rows',
         sub(ME_SECTION, "            live = b.op('lt', BOOL, n, height, hint='in')\n",
             "            live = b.op('lt', BOOL, n, height + 8, hint='in')\n", 1,
             within='_matrix')),
        ('D added into an intermediate the step assigns',
         sub(ME_SECTION, '            if step.dest.is_tmp and not step.assigns:\n',
             '            if step.dest.is_tmp:\n', 1)),
        ('an F64 step at sm_80\'s shape on sm_90',
         sub(ME_GROUP, '    return (16, 8, 4) if sm >= 90 else (8, 8, 4)\n',
             '    return (8, 8, 4)\n', 1)),
        ('the matrix switch ignored',
         sub(ME_GROUP, '    return MATRIX if asked is None else bool(asked)\n',
             '    return MATRIX\n', 1)),
        ('the FMA forms not tried where no tiling fits',
         sub(ME_GROUP, "    candidates.append(([lower(section, context, matrix=False)], None))\n", '', 1)),
        ('the halving stepping over the smallest group',
         sub(ME_GROUP, '            elements = max(MIN_ELEMENTS, elements // 2)\n',
             '            elements = elements // 2\n', 1)),
        # ldmatrix for A, B in fragment order.
        ('ldmatrix naming another column',
         sub(ME_SECTION, "        lcol = b.op('mul', INDEX, b.op('div', INDEX, trip.lane, 16,\n",
             "        lcol = b.op('mul', INDEX, b.op('div', INDEX, trip.lane, 8,\n", 1)),
        ('ldmatrix naming the rows of one half',
         sub(ME_SECTION, "        lrow = b.op('add', INDEX, b.op('rem', INDEX, trip.lane, 8, hint='l'),\n",
             "        lrow = b.op('add', INDEX, b.op('rem', INDEX, trip.lane, 4, hint='l'),\n", 1)),
        ('A read by lanes where ldmatrix could',
         sub(ME_SECTION, "    ldmatrix = step.lowering == 'mma_sync' and all(\n",
             "    ldmatrix = False and all(\n", 1)),
        ('ldmatrix stating another placement of its matrices',
         sub(ME_SECTION, "                                      origins=[a_cells[slot] for slot\n"
                         "                                               in sorted(a_cells)],\n",
             "                                      origins=[a_cells[slot] for slot\n"
             "                                               in (0, 2, 1, 3)],\n", 1)),
        ('the padding left as it was',
         sub(ME_SECTION, '            if buffer.pitch > buffer.height and not buffer.held:\n',
             '            if False:\n', 1, within='MultiElementSection.gen_ir')),
        ('a pitch not of 16-byte rows',
         sub(ME_GROUP, '            buffer, stride=n + (unit if (n // unit) % 2 == 0 else 0))\n',
             '            buffer, stride=n + 1)\n', 1)),
        ('the TF32 halves of B paired wrong',
         sub(ME_SECTION, '            return None, [(nvidia._as_tf32(b, regs[j]),\n'
                         '                           nvidia._as_tf32(b, regs[kregs + j]))\n',
             '            return None, [(nvidia._as_tf32(b, regs[kregs + j]),\n'
             '                           nvidia._as_tf32(b, regs[j]))\n', 1)),
        ('the unsplit B not tried where the halves cost a group',
         sub(ME_GROUP, '    elif split(tilings[0]):\n', '    elif False:\n', 1)),
        # D into the output from the accumulators, through the pointer tables.
        ('a masked element\'s pointer published',
         sub(ME_SECTION, "            word = b.op('select', WORD, self.mask, word, 0, hint='p')\n",
             '            pass\n', 1)),
        ('the pointers never published',
         sub(ME_SECTION, '        for tensor in section.pointer_tables:\n'
                         '            trip.publish(tensor)\n', '', 1,
             within='MultiElementSection.gen_ir')),
        ('a cell added where its element has no pointer',
         sub(ME_SECTION, "                    predicate=b.op('and', BOOL, live, held, hint='in'),\n",
             '                    predicate=live,\n', 1)),
        ('a cell added through its tile\'s first row\'s pointer',
         sub(ME_SECTION, '                if r0 not in pointers:\n',
             '                if not pointers:\n', 1)),
        ('the cells added into the warp\'s own element',
         sub(ME_SECTION, '                    pointers[r0] = trip.pointer(step.dest, e) + (col,)\n',
             '                    pointers[r0] = trip.pointer(step.dest, trip.slot) + (col,)\n', 1)),
        ('an accumulating step\'s cells stored over the output',
         sub(ME_SECTION, '                    atomic=not step.assigns)\n',
             '                    atomic=False)\n', 1)),
        ('an assigning step\'s cells added into the output',
         sub(ME_SECTION, '                    atomic=not step.assigns)\n',
             '                    atomic=True)\n', 1)),
        # The trip's operands by cp.async, a trip ahead (`pir.wrap`), in a
        # second stage where the options ask and the group has the room.
        ('the element group traversed as text',
         sub(BATCHLOOP, '        if ((self._narrow_group or (self._trip is Trip.ELEMENT_GROUP\n',
             '        if ((self._narrow_group or (False\n', 1)),
        ('the staging\'s ragged hop unguarded',
         sub(ME_SECTION, '                guard = (contextlib.nullcontext() if hop + lanes <= total\n',
             '                guard = (contextlib.nullcontext() if True\n', 1)),
        ('a pitched input copied over its box\'s rows',
         sub(ME_SECTION, '            total = pitch * width\n', '            total = height * width\n', 1)),
        ('the staged operands read before their copies land',
         sub(ME_SECTION, '        if tokens:\n            builder.wait(*tokens)\n',
             '        if False:\n            builder.wait(*tokens)\n', 1)),
        ('the second stage not counted',
         sub(ME_GROUP, '                      + section.inputs[:section.doubled])\n',
             '                      )\n', 1)),
        ('the second stage taken where it halves the group',
         sub(ME_GROUP, '                      for t in lowerings if t.doubled]\n',
             '                      for t in lowerings if False]\n', 1)),
        ('the copies a trip ahead where the plan declined their stage',
         sub(ME_SECTION, '                or second_stages(section, self._context) > section.doubled):\n',
             '                or False):\n', 1)),
        ('the plan\'s stage not the one the section is lowered with',
         sub(GEN, '          double=planned.doubled > 0, ring=planned.ring,\n',
             '          double=True, ring=planned.ring,\n', 1)),
        # Milestone 3, SYCL (DPC++ SPMD) and HIP: the targets, the matrix
        # tiling NVIDIA's, the lanes form's warp, budget and register file, its
        # numbers' source and its anchors, and what the generator keeps from
        # the layout's kernels -- the preload, the reassociation, the wave's
        # rows, the narrow group, fission.
        ('the layout under the explicit vector and AdaptiveCpp',
         sub(ME_GROUP, "TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'), ('oneapi', 'intel'))\n",
             "TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'), ('oneapi', 'intel'),\n"
             "           ('esimd', 'intel'), ('acpp', 'intel'))\n", 1)),
        # Not `if True`: `nvidia.sm_of` floors a model it does not know at
        # sm_75, short of the tiling's sm_80, so the guard's condition alone
        # changes no kernel; what it keeps off another vendor is a number.
        ('the matrix tiling off NVIDIA',
         sub(ME_GROUP, "          if getattr(context.target.hw, 'vendor', None) == 'nvidia' else 0)\n",
             "          if getattr(context.target.hw, 'vendor', None) == 'nvidia' else 80)\n", 1)),
        ('the lanes form\'s group a CUDA warp everywhere',
         sub(ME_GROUP, '    return int(context.target.hw.vec_unit_length)\n', '    return 32\n', 1)),
        ('the lanes form\'s warp of 32 lanes whatever its group',
         sub(ME_GROUP, '        return self.elements if self.lanes is not None else WARP_LANES\n',
             '        return WARP_LANES\n', 1)),
        ('Intel\'s lanes budgeted for the large file in the small one',
         sub(ME_GROUP, "        if lane_grf(context) in ('256', 'auto'):\n",
             "        if True:\n", 1)),
        ('Intel\'s lanes form in the small file where the option is open',
         sub(ME_GROUP, "    return '256' if grf == 'default' else grf\n",
             "    return grf\n", 1)),
        ('AMD\'s lanes budgeted for the AGPRs',
         sub(ME_GROUP, '        file = min(file, 1024)\n', '        pass\n', 1)),
        ('the lanes form\'s numbers literals on Intel',
         sub(ME_GROUP, "    'intel': {Datatype.F32: 'table', Datatype.F64: 'table'}}\n",
             "    'intel': {Datatype.F32: 'literal', Datatype.F64: 'literal'}}\n", 1)),
        # AMD's lanes form: F32 literals uncapped, F64 from memory, the
        # written values held where a walk holds a column, packed FP32 off.
        ('AMD\'s F32 numbers read from memory',
         sub(ME_GROUP, "    'amd': {Datatype.F32: 'literal', Datatype.F64: 'memory'},\n",
             "    'amd': {Datatype.F32: 'memory', Datatype.F64: 'memory'},\n", 1)),
        ('AMD\'s F64 numbers literals',
         sub(ME_GROUP, "    'amd': {Datatype.F32: 'literal', Datatype.F64: 'memory'},\n",
             "    'amd': {Datatype.F32: 'literal', Datatype.F64: 'literal'},\n", 1)),
        ('AMD\'s lanes literals capped by `inline_constants`',
         sub(ME_GROUP, "LANE_LITERALS = ('amd',)\n", 'LANE_LITERALS = ()\n', 1)),
        ('AMD\'s written values not held',
         sub(HIP_LEXIC, "    return f'tensorforge::opaque({value})'\n",
             '    return super().opaque_value(value)\n', 1)),
        ('a written value held where no walk holds a column',
         sub(ME_SECTION, '               if (trip.mask is not None and held_columns\n',
             '               if (trip.mask is not None and True\n', 1)),
        ('a written value held under numbers read from memory',
         sub(ME_SECTION, "                   and trip.values == 'literal'\n",
             '                   and True\n', 1)),
        ('AMD\'s lanes form not holding what it writes at F32',
         sub(ME_GROUP, "LANE_HOLDS = ('amd',)\n", 'LANE_HOLDS = ()\n', 1)),
        ('every written value held at F64 as well',
         sub(ME_GROUP, '            and context.fp_type is Datatype.F32\n',
             '            and True\n', 1)),
        ('the values held where the target has no packed FP32',
         sub(ME_GROUP, '            and context.target.packed_fma_width(Datatype.F32) >= 2)\n',
             '            and True)\n', 1)),
        ("the holds kept to CDNA, gfx125x's packed FP32 left to the vectorizer",
         sub(ME_GROUP, '            and context.target.packed_fma_width(Datatype.F32) >= 2)\n',
             '            and context.target.packed_fma_width(Datatype.F32) >= 2\n'
             '            and context.target.hw.gfx_level() < 0x1000)\n', 1)),
        ('a written value packed before it is held',
         sub(ME_SECTION, '                parts = [each(values[(r, j)]) for r in tile]\n',
             '                parts = [values[(r, j)] if values[(r, j)] is not None\n'
             '                         else b.const(0.0, fp) for r in tile]\n', 1)),
        ('a held tile held again around its values',
         sub(ME_SECTION, '                   and _holds(trip) is None) else None)\n',
             '                   and True) else None)\n', 1)),
        ('AMD\'s tiles read without the arithmetic before them',
         sub(HIP_LEXIC, "    return f'tensorforge::opaqueZeroAfter({value})'\n",
             '    return super().chained_zero(value)\n', 1)),
        ('the volume\'s tiles chained',
         sub(ME_SECTION, "        self.chain = (context.target.lexic.chained_zero('{0}') if held\n",
             "        self.chain = (context.target.lexic.chained_zero('{0}') if True\n", 1)),
        ('a tile chained to no product',
         sub(ME_SECTION, '            self.last = acc[(row, j)]\n', '            pass\n', 1)),
        ('the oracle reading `opaqueZeroAfter` as a call',
         sub(ORACLE, "    e = re.sub(r'\\btensorforge::opaqueZeroAfter\\s*\\(\\s*\\w+\\s*\\)', '0', e)\n", '', 1)),
        ('the oracle reading `opaque` as a call',
         sub(ORACLE, "    e = re.sub(r'\\btensorforge::opaque\\s*\\(', '(', e)\n", '', 1)),
        ('the operator\'s memory read as the description\'s numbers',
         sub(ME_SECTION, "        if self.values == 'memory':\n",
             "        if self.values == 'memory' and False:\n", 1)),
        ('a table\'s number broadcast from its block\'s first lane',
         sub(ME_SECTION, "        return b.lane_broadcast(self.block[1], at - first, lanes, hint='k')\n",
             "        return b.lane_broadcast(self.block[1], 0, lanes, hint='k')\n", 1)),
        ('a table read one block for all its numbers',
         sub(ME_SECTION, '        if self.block is None or self.block[0] != first:\n',
             '        if self.block is None:\n', 1)),
        ('no anchors off NVIDIA',
         sub(ME_GROUP, "LANE_ANCHORS = ('amd', 'intel')\n", "LANE_ANCHORS = ()\n", 1)),
        ('an element\'s rows read without the column\'s anchor',
         sub(ME_SECTION, '                source, self.anchored(_address(b, tensor, first, col)),\n',
             '                source, _address(b, tensor, first, col),\n', 1)),
        ('every walk at its pass\'s anchor',
         sub(ME_SECTION, '        if self.anchor_seed is None:\n            return\n        b = self.builder\n',
             '        if self.anchor_seed is None or self.anchor is not None:\n            return\n'
             '        b = self.builder\n', 1)),
        ('AMD\'s anchor a plain zero',
         sub(HIP_LEXIC, "    return 'tensorforge::opaqueZero()'\n", "    return '0'\n", 1)),
        ('the operators preloaded for the layout\'s kernels',
         sub(GEN, '      # one nothing reads.\n      self._preload_globals = False\n',
             '      # one nothing reads.\n', 1)),
        ('the lanes form\'s description reassociated on AMD',
         sub(GEN, '    if options.reassociate_products and not self._lanes_take(context):\n',
             '    if options.reassociate_products:\n', 1)),
        ('the lanes form\'s pointers read as the wave\'s',
         sub(GEN, '    if self._element_group is not None and self._element_group.lanes:\n'
                  '      return False\n    return (layout.whole_waves\n',
             '    return (layout.whole_waves\n', 1)),
        ('an element group asking for a group narrower than the block',
         sub(GEN, '                         narrow_group=self._element_group is None\n'
                  '                         and self._num_threads\n',
             '                         narrow_group=self._num_threads\n', 1)),
        ('a kernel the layout takes cut by fission',
         sub(GEN, '    if self._element_group is not None:\n'
                  '      # The multi-element layout\'s section is the kernel\'s whole list, which\n',
             '    if False:\n'
                  '      # The multi-element layout\'s section is the kernel\'s whole list, which\n', 1)),
        ('the lanes form\'s register file left to the option',
         sub(GEN, '      grf = element_group.lane_grf(self._context) or grf\n',
             '      pass\n', 1)),
        # Milestone 3b: the lanes form's FMAs as the one operation each is,
        # and its passes of several columns.
        ('the lanes form\'s FMAs infix where the target spells them fused',
         sub(ME_SECTION, "        self.fma_attrs = ((('fused', True), ('no_inline', True))\n",
             "        self.fma_attrs = (()\n", 1)),
        ('the lanes form\'s fused FMAs inlined into one expression',
         sub(ME_SECTION, "        self.fma_attrs = ((('fused', True), ('no_inline', True))\n",
             "        self.fma_attrs = ((('fused', True),)\n", 1)),
        ('a fused FMA spelled infix',
         sub(EMIT, '        if fused and lex is not None:\n', '        if False:\n', 1)),
        ('HIP\'s fused FMA not spelled',
         sub(HIP_LEXIC, "    return f'fma({a}, {b}, {c})'\n", '    return None\n', 1)),
        ('a pass\'s columns all its first',
         sub(ME_SECTION, "                           c0 + j * classes, 'p') for j in range(columns)]\n",
             "                           c0, 'p') for j in range(columns)]\n", 1)),
        ('a pass\'s columns sharing their small operands',
         sub(ME_SECTION, '                key = (id(p.second.tensor), q, self.slot)\n',
             '                key = (id(p.second.tensor), q)\n', 1)),
        ('a pass\'s columns sharing their own operands',
         sub(ME_SECTION, '            key = (id(product.second.tensor), row, self.slot)\n',
             '            key = (id(product.second.tensor), row)\n', 1)),
        ('a pass\'s output written to its first column',
         sub(ME_SECTION, '        col = trip.cols[j]\n', '        col = trip.cols[0]\n', 1)),
        # The sparse star: an element's small operand stored sparse, read
        # through a table of its cells' places.
        ('an operator stored sparse taken',
         sub(ME_GROUP, '                    and not (kind is Kind.MIXING and sub is second)):\n',
             '                    and False):\n', 1)),
        ('a small operand stored sparse refused',
         sub(ME_GROUP, '                    and not (kind is Kind.MIXING and sub is second)):\n',
             '                    and True):\n', 1)),
        ('a sparse operand staged as a box',
         sub(ME_SECTION, '            if buffer.tensor.is_dense():\n', '            if True:\n', 1)),
        ('a lane reading a sparse operand as a box',
         sub(ME_SECTION, '        if not tensor.is_dense():\n            return _sparse_read(',
             '        if False:\n            return _sparse_read(', 1)),
        ('a cell a sparse operand does not store read as stored',
         sub(ME_SECTION, "    return b.op('select', fp, stored, value, b.const(0.0, fp), hint=hint)\n",
             '    return value\n', 1)),
        ('a sparse operand\'s cells one place off',
         sub(ME_SECTION, '            out.append(int(tensor.linear_index(cell))\n',
             '            out.append(int(tensor.linear_index(cell)) + 1\n', 1)),
        # Milestone 3h: a chained section -- SeisSol's derivative -- in the
        # lanes form, its phases one after another in one warp.
        ('a scaled copy merged into the one before',
         sub(ME_GROUP, '                and p.kind is not Kind.SCALE):\n', '                ):\n', 1)),
        ('every scaled copy in the first phase',
         sub(ME_GROUP, '                (first if at < 0 else runs[at][1]).append(step)\n',
             '                first.append(step)\n', 1)),
        ('a scaled copy placed by what it reads alone',
         sub(ME_GROUP, '                    step.products[0].first.tensor, step.dest)), default=-1)\n',
             '                    step.products[0].first.tensor,)), default=-1)\n', 1)),
        ('an output read before its last write taken',
         sub(ME_GROUP, '            if max(writes[id(t)]) > n:\n', '            if False:\n', 1)),
        ('an output read where nothing wrote it taken',
         sub(ME_GROUP, '            if not any(_covers(r, rows) and _covers(c, cols)\n'
                       '                       for r, c in spans_of[id(t)]):\n',
             '            if False:\n', 1)),
        ('a window assigned outside a chain taken',
         sub(ME_GROUP, '    if windows and not chained:\n', '    if False:\n', 1)),
        ('a chained section in the warp form',
         sub(ME_GROUP, '    if section.chained:\n        # The warp form stages',
             '    if False:\n        # The warp form stages', 1)),
        ('`auto` taking a chained section',
         sub(ME_GROUP, "    if section.chained:\n        return None, ('`auto` takes no chained section",
             "    if False:\n        return None, ('`auto` takes no chained section", 1)),
        ('a phase in several classes',
         sub(ME_GROUP, '    if one_warp:\n        classes = 1\n', '    if one_warp:\n        pass\n', 1)),
        ('the factors not the kernel\'s symbols',
         sub(GEN, '                         + [t for t in section.scalars\n',
             '                         + [t for t in ()\n', 1)),
        ('a pass of copies alone computing',
         sub(ME_SECTION, '        self.computes = any(s.kind is not self.kinds.SCALE\n',
             '        self.computes = True or any(s.kind is not self.kinds.SCALE\n', 1)),
        ('the phase of copies alone dropped',
         sub(ME_SECTION, '        passes = [(sub, fused)]\n',
             '        passes = [(sub, fused if phase.main else ())]\n', 1)),
        ('the integral\'s sums dropped',
         sub(ME_SECTION, '        passes = [(sub, fused)]\n',
             '        passes = [(sub, () if phase.main else fused)]\n', 1)),
        ('the integral\'s sum of an order read back from memory',
         sub(ME_SECTION, '        held = trip.holds is not None and trip.holds is source\n',
             '        held = False\n', 1)),
        ('a scaled copy without its factor',
         sub(ME_SECTION, '        scale = None if p.second is None else _scalar(trip, p.second.tensor)\n',
             '        scale = None\n', 1)),
        ('a scaled sum assigning',
         sub(ME_SECTION, '                if p.add:\n                    old = trip.own(dest, i, trip.col)\n',
             '                if False:\n                    old = trip.own(dest, i, trip.col)\n', 1)),
        ('a scaled copy\'s products counted for the table',
         sub(ME_SECTION, '            if p.kind is self.kinds.OPERATOR)\n',
             '            if p.kind is not self.kinds.MIXING)\n', 1)),
        ('a table for a pass that reads no number',
         sub(ME_SECTION, '        if not self.sequence:\n', '        if False:\n', 1)),
        # The star step beside the matrix tiling, block-wide (`mix`).
        ('the star step a warp an element beside the tiling',
         sub(ME_GROUP, '    if any(s.lowering in MATRIX_LOWERINGS for s in steps):\n'
                       '        # The matrix tiling\'s mixing steps block-wide',
             '    if False:\n        # The matrix tiling\'s mixing steps block-wide', 1)),
        ('the three directions a pass each',
         sub(ME_SECTION, "        if (step.lowering == 'mix' and run and run[0].lowering == 'mix'\n",
             "        if (False and run and run[0].lowering == 'mix'\n", 1)),
        ('the group operand read an element at a time',
         sub(ME_SECTION, '        loads, stores = fits(source, rows[0]), [\n', '        loads, stores = False, [\n', 1)),
        ('the consumer\'s buffers written an element at a time',
         sub(ME_SECTION, '            fits(section.buffer(step.dest), rows[0]) for step in steps]\n',
             '            False for step in steps]\n', 1)),
        ('a row of A a thread, the block\'s other threads idle',
         sub(ME_SECTION, '    sets = threads // count\n', '    sets = 1\n', 1)),
        ('a row\'s element taken as the warp\'s',
         sub(ME_SECTION, "    e = b.op('div', INDEX, m, width, hint='e')\n    col = _index(",
             "    e = trip.slot\n    col = _index(", 1)),
        ('a block of rows a row off',
         sub(ME_SECTION, "            first = b.op('mul', INDEX, g, vec, hint='l')\n",
             "            first = b.op('add', INDEX, b.op('mul', INDEX, g, vec, hint='l'), 1, hint='l')\n", 1)),
        ('a block\'s rows held off a block early',
         sub(ME_SECTION, "                'lt', BOOL, first, height - v, hint='in')\n",
             "                'lt', BOOL, first, height - v - vec, hint='in')\n", 1)),
        # The copies of a trip, where pitched inputs go: an input has a
        # pitch only where the matrix tiling reads it, on NVIDIA from sm_80
        # on, where every dense input is copied by cp.async, and a group
        # operand is dense -- the loads and stores never stage one.
        ('a pitched input staged over its box\'s rows',
         sub(ME_SECTION, '            total = pitch * width\n',
             '            total = height * width\n', 1)),
        # The matrix tiling's kept tiles of B and its walk over units: a
        # warp's N tiles in slots, its M tiles in groups (`TileUnits`).
        ('a tile of zeros kept',
         sub(ME_GROUP, '    if not sparse or pattern is None:\n', '    if True:\n', 1)),
        ('a stored tile\'s B written to the next N tile',
         sub(ME_SECTION, "        nts = self._table('mbn', [nt for _, nt in stage.tiles])\n",
             "        nts = self._table('mbn', [nt + 1 for _, nt in stage.tiles])\n", 1)),
        ('a slot\'s tile read where it holds zeros',
         sub(ME_SECTION, "                              b.if_(b.op('ge', BOOL, place, 0, hint='in'))):\n",
             "                              b.if_(b.op('ge', BOOL, place, -1, hint='in'))):\n", 1)),
        ('a group\'s M tile past its unit kept',
         sub(ME_SECTION, "                            'lt', BOOL, mq, hi, hint='in'), b.op(\n",
             "                            'lt', BOOL, mq, b.op('add', INDEX, hi, 1, hint='g'), hint='in'), b.op(\n", 1)),
        # Not 'A split again for every slot' (`halves` None, so that each
        # slot's products split A themselves): the same values, and with one
        # slot a warp, the default, the same code -- a cost no test of the
        # numbers can see.  The split's reuse that changes values instead: an
        # M tile of the group multiplied with another's A.
        ('every M tile of a group multiplied with the first one\'s A',
         sub(ME_SECTION, '                                    else halves[q])\n',
             '                                    else halves[0])\n', 1)),
        ('a warp walking no unit',
         sub(ME_SECTION, "    with b.for_(read(t_warp, w, 'u'), read(t_warp, _index(b, 'add', w, 1,\n",
             "    with b.for_(read(t_warp, _index(b, 'add', w, 1, 'u'), 'u'), read(t_warp, _index(b, 'add', w, 1,\n", 1)),
        ('every unit to the first warp',
         sub(ME_GROUP, '            w = min(range(warps), key=lambda w: (load[w], w))\n',
             '            w = 0\n', 1)),
        ('the grid\'s rows below the step written',
         sub(ME_SECTION, '            if shift:\n', '            if False:\n', 1)),
        # A in TF32 halves (`element_group.Buffer.halves`): the star step
        # writes both halves of each value, the tiling reads both; the rule
        # that picks the buffers, the fill rule's order, the room.
        ('A in halves read as values and split again',
         sub(ME_SECTION, '                    if buffer.halves:\n'
                         '                        # A as its producer split it',
             '                    if False:\n'
             '                        # A as its producer split it', 1)),
        ('A\'s lower halves read from the upper block',
         sub(ME_SECTION, '                        lower = buffer.half_offset(trip.group.elements)\n',
             '                        lower = 0\n', 1)),
        ('the star step\'s lower halves stored over the upper',
         sub(ME_SECTION, "                              (_index(b, 'add', at,\n"
                         "                                      dest.half_offset(group.elements), 'a'),\n",
             '                              (at,\n', 1)),
        ('the upper halves stored as the values',
         sub(ME_SECTION, '                    writes = [(at, [_as_float(b, u) for u, _ in split]),\n',
             '                    writes = [(at, values),\n', 1)),
        ('the lower halves\' padding left unwritten',
         sub(ME_SECTION, '            if buffer.halves:\n'
                         '                b.store(target, zero, _index(\n',
             '            if False:\n'
             '                b.store(target, zero, _index(\n', 1)),
        ('A\'s halves taken where they cost the group',
         sub(ME_GROUP, '                out.extend(_halved(t, n) for n in range(most, -1, -1)\n',
             '                out.extend(_halved(t, n) for n in [most]\n', 1)),
        ('B\'s halves preferred to A\'s',
         sub(ME_GROUP, '                out.extend(_halved(t, n) for n in range(most, -1, -1)\n'
                       '                           for t in part)\n',
             '                out.extend(_halved(t, n) for t in part\n'
             '                           for n in range(most, -1, -1))\n', 1)),
        ('the room without the lower halves',
         sub(ME_GROUP, '    per_element = sum(b.room for b in section.inputs\n',
             '    per_element = sum(b.per_element for b in section.inputs\n', 1)),
        ('the lower halves an element\'s box past the upper',
         sub(ME_GROUP, '        return elements * self.per_element\n',
             '        return self.per_element\n', 1)),
        ('A in halves where the tiling writes it',
         sub(ME_GROUP, "             and writers.get(id(b.tensor)) == {'mix'}]\n",
             '             and bool(writers.get(id(b.tensor)))]\n', 1)),
        ('the buffers in halves the least read first',
         sub(ME_GROUP, '    found = [(-reads[id(b.tensor)], n, b)\n',
             '    found = [(reads[id(b.tensor)], n, b)\n', 1)),
        ('the section lowered without the plan\'s halves',
         sub(GEN, '          halves=element_group.halves(planned),\n',
             '          halves=0,\n', 1)),
        # The layout's switch for them (`HALVES`), off by default.
        ('A\'s halves on by default',
         sub(ME_GROUP, 'HALVES = False\n', 'HALVES = True\n', 1)),
        ('A\'s halves taken with the switch off',
         sub(ME_GROUP, '                if asynchronous(lowerings[0]) else HALVES):\n',
             '                if asynchronous(lowerings[0]) else True):\n', 1)),
    ]),
    # The consolidation of the engines layer (`pir/engines.py`).  Matrix
    # transfers: ldmatrix and stmatrix as transfer engines (`Op.MATRIX_LOAD`,
    # `Op.MATRIX_STORE`) -- the fragment layout they carry, what the
    # verifier holds them to, the text and the targets, the figures, the
    # builder, the oracle's model, and the helpers in `cuda.h`, the last
    # two caught on the local GPU (sm_90 or newer).  Copies that fill
    # (`copy_async`'s `valid`) and copies under a predicate of their own:
    # the engines that fill, the operand, the builder, the text and the
    # synchronous form, the oracle's model of both zero-fills, `pir.wrap`
    # taking both, and the helper (on the local GPU, sm_80 or newer).  A
    # buffer's own request of the transfer into it (`alloc`'s `ahead`):
    # what the builder takes, and which transfers wrap picks, at what stages.
    # RELAYOUT: AMD's relayouts as the calls they were, the relabel and its
    # solver, the shuffle and the oracle's reading of it.
    'pircons': ('tests/test_matrix_transfers.py tests/test_copy_fill.py '
                'tests/test_wrap_ahead.py tests/test_relayout.py '
                'tests/test_transfer_engines.py tests/test_block2d.py '
                'tests/test_wmma.py tests/test_cache_policies.py '
                'tests/test_amd_oracle.py::test_a_gather_of_an_expression_is_what_it_comes_to_in_that_lane '
                'tests/test_multi_element.py::test_ldmatrix_is_a_declared_read_of_its_buffer', [
        ('the rows of a matrix on the lane bits of its words',
         sub(ENGINES, '    rows = (tuple(Bit(Place.LANE, 4 << k) for k in range(3))\n',
             '    rows = (tuple(Bit(Place.LANE, 1 << k) for k in range(3))\n', 1)),
        ('a placement off the sums of its steps taken',
         sub(ENGINES, '        if at != want:\n            return None\n',
             '        if False:\n            return None\n', 1)),
        ('a gap of rows between the matrices taken',
         sub(ENGINES, '    if any(r != MATRIX_ROWS << k for k, (r, _) in enumerate(down)) or any(\n',
             '    if any(r % MATRIX_ROWS for k, (r, _) in enumerate(down)) or any(\n', 1)),
        ('a count the instruction lacks accepted',
         sub(ENGINES, "    if count not in MATRIX_TRANSFER_COUNTS:\n        return (f'{count!r} matrices;",
             "    if False:\n        return (f'{count!r} matrices;", 1)),
        ('a predicated transfer accepted',
         sub(ENGINES, "    if s.predicate is not None:\n        return ('every lane of the warp takes part",
             "    if False:\n        return ('every lane of the warp takes part", 1)),
        ('a register of 64 bits accepted',
         sub(ENGINES, '                and callable(size) and size() == 4):\n',
             '                and callable(size)):\n', 1)),
        ('a store held to the read of a load',
         sub(ENGINES, '    kind = Effect.READ if s.op == Op.MATRIX_LOAD else Effect.WRITE\n',
             '    kind = Effect.READ\n', 1)),
        ('stmatrix on the architecture of ldmatrix',
         sub(ENGINES, "MATRIX_TRANSFER_SM = {'ldmatrix': 75, 'stmatrix': 90}\n",
             "MATRIX_TRANSFER_SM = {'ldmatrix': 75, 'stmatrix': 75}\n", 1)),
        ('ldmatrix written for every backend',
         sub(ENGINES, "           units=0, pipe=_matrix_transfer_pipe,\n"
                      "           lower={'cuda': _lower_matrix_transfer,\n"
                      "                  '': _lower_matrix_transfer, '*': _no_matrix_transfer},\n",
             "           units=0, pipe=_matrix_transfer_pipe,\n"
             "           lower={'cuda': _lower_matrix_transfer,\n"
             "                  '': _lower_matrix_transfer, '*': _lower_matrix_transfer},\n", 1)),
        ('the registers of a load not declared',
         sub(ENGINES, "        return Lowered(tuple(f'{v.type.base.ctype()} {n}{{}};'\n"
                      "                             for v, n in zip(registers, names))\n"
                      "                       + (f'tensorforge::ldmatrixX{count}('\n",
             "        return Lowered((f'tensorforge::ldmatrixX{count}('\n", 1)),
        ('the registers of a store ahead of its row',
         sub(ENGINES, "    return Lowered((f'tensorforge::stmatrixX{count}({where}, '\n"
                      "                    f'{\", \".join(names)});',))\n",
             "    return Lowered((f'tensorforge::stmatrixX{count}({\", \".join(names)}, '\n"
             "                    f'{where});',))\n", 1)),
        ('a load of integers written for the float helpers',
         sub(ENGINES, "        if v.type.base != Datatype.F32:\n            raise IRError(f'{s.attr(\"engine\")} of",
             "        if False:\n            raise IRError(f'{s.attr(\"engine\")} of", 1)),
        ('ldmatrix counted as code',
         sub(ENGINES, '           units=0, pipe=_matrix_transfer_pipe,\n',
             '           units=1, pipe=_matrix_transfer_pipe,\n', 1)),
        ('stmatrix counted as no issue',
         sub(ENGINES, "    return 'shared.store' if s.op == Op.MATRIX_STORE else None\n",
             '    return None\n', 1)),
        ('the cover counting every engine op as one',
         sub(TRANSFERS, '            n += units_of(s)\n', '            n += 1\n', 1)),
        ('the read of ldmatrix declared as a write',
         sub(BUILD, '        access = Access(Effect.READ, self._space_of(base),\n'
                    '                        self.alias_root(base))\n'
                    '        self._emit_transfer(engines.matrix_load(',
             '        access = Access(Effect.WRITE, self._space_of(base),\n'
             '                        self.alias_root(base))\n'
             '        self._emit_transfer(engines.matrix_load(', 1)),
        ('a transfer the instruction is not built unrefused',
         sub(BUILD, '        why = engines.matrix_transfer_refusal(s)\n        if why is not None:\n',
             '        why = engines.matrix_transfer_refusal(s)\n        if False:\n', 1)),
        ('the fragment layout of a placement dropped',
         sub(BUILD, '        return self._swizzled(base, index), layout\n',
             '        return self._swizzled(base, index), None\n', 1)),
        ('a row of a swizzled buffer not permuted',
         sub(BUILD, '        return self._swizzled(base, index), layout\n',
             '        return index, layout\n', 1)),
        ('a permutation that splits a row taken',
         sub(BUILD, '        self._check_width(base, engines.MATRIX_ROW_BYTES // elem.size())\n',
             '', 1)),
        ('the oracle loading a row of the wrong lanes',
         sub(ORACLE, '            self.env[parts[i]] = rows[8 * i + t // 4][t % 4]\n',
             '            self.env[parts[i]] = rows[8 * i + t % 8][t % 4]\n', 1)),
        ('the oracle storing a word of the wrong lane',
         sub(ORACLE, '            base[at + w] = lanes[4 * r + w].ev(parts[2 + i])\n',
             '            base[at + w] = lanes[4 * w + r].ev(parts[2 + i])\n', 1)),
        ('the oracle taking a warp that is not whole',
         sub(ORACLE, "        if len(lanes) != 32:\n            raise Abort(f'{what} with",
             "        if False:\n            raise Abort(f'{what} with", 1)),
        ('the helper of two matrices loading one',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             '  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"\n',
             '  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0,%1}, [%2];\\n"\n', 1)),
        ('the helper of four stores storing a register twice',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             '               "r"(__float_as_uint(r2)), "r"(__float_as_uint(r3))\n'
             '               : "memory");\n',
             '               "r"(__float_as_uint(r1)), "r"(__float_as_uint(r3))\n'
             '               : "memory");\n', 1)),
        ('the store helper trapping on sm_90',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             '__device__ __forceinline__ void stmatrixX1(float *base, int index, float r0) {\n'
             '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n',
             '__device__ __forceinline__ void stmatrixX1(float *base, int index, float r0) {\n'
             '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000\n', 1)),
        # Copies that fill, and copies under a predicate of their own.
        ('cp.async filling with nothing',
         sub(ENGINES, "                   fill='zero'),\n", "                   fill=None),\n", 1)),
        ('a fill of another value than its engine writes accepted',
         sub(ENGINES, '    if fill != fill_of(engine):\n', '    if False:\n', 1)),
        ('a fill under a condition that is no boolean accepted',
         sub(ENGINES, "            and getattr(getattr(t, 'base', None), 'name', None) == 'BOOL'):\n",
             '            ):\n', 1)),
        ('the condition of a fill taken for an index',
         sub(CORE, "        end = (len(self.args) - (self.attr('fill') is not None)\n",
             "        end = (len(self.args)\n", 1)),
        ('a copy that fills read as one that does not',
         sub(CORE, "        return self.args[-1] if self.attr('fill') is not None else None\n",
             '        return None\n', 1)),
        ('a fill through an engine without one built',
         sub(BUILD, '            why = engines.fill_refusal(s)\n            if why is not None:\n'
                    "                raise IRError(f'a copy that fills: {why}')\n",
             '            why = engines.fill_refusal(s)\n            if False:\n'
             "                raise IRError(f'a copy that fills: {why}')\n", 1)),
        ('the zero-filled tail of a copy that fills read',
         sub(Path('src/tensorforge/common/vm/lexic/cuda_lexic.py'),
             "              f'({valid}) ? {nbytes - zfill}u : 0u);')\n",
             "              f'({valid}) ? {nbytes}u : 0u);')\n", 1)),
        ('a copy that fills reading where its condition fails',
         sub(Path('src/tensorforge/common/vm/lexic/cuda_lexic.py'),
             "              f'({valid}) ? {nbytes - zfill}u : 0u);')\n",
             "              f'({valid}) ? 0u : {nbytes - zfill}u);')\n", 1)),
        ('the copies of AMD filling',
         sub(Path('src/tensorforge/common/vm/lexic/hip_lexic.py'),
             '    if zfill or valid is not None:\n', '    if zfill:\n', 1)),
        ('a synchronous copy that fills reading everywhere',
         sub(EMIT, "                    w(f'{dst_b}[{dst_a}] = ({valid}) ? {src_b}[{src_a}] : '\n"
                   "                      f'{zero};')\n",
             "                    w(f'{dst_b}[{dst_a}] = {src_b}[{src_a}];')\n", 1)),
        ('the oracle copying what a copy fills',
         sub(ORACLE, '                dst[di + k] = src[si + k] if k < read // width else 0.0\n',
             '                dst[di + k] = src[si + k]\n', 1)),
        ("the oracle reading the pipeline's zero-filled tail",
         sub(ORACLE, "            read = nbytes - int(self.ev(groups['zfill']))\n",
             '            read = nbytes\n', 1)),
        ("wrap dropping a copy's own predicate behind the flag",
         sub(WRAP, "                both = b.op('and', BOOL, cond, s.predicate, hint='g')\n"
                   '                return list(b.finish()) + [replace(s, predicate=both)]\n',
             "                both = b.op('and', BOOL, cond, s.predicate, hint='g')\n"
             '                return list(b.finish()) + [replace(s, predicate=cond)]\n', 1)),
        ('wrap refusing a predicated copy again',
         sub(WRAP, "        # guard where there is one (`_Rewrite._guarded`).\n\n",
             "        # guard where there is one (`_Rewrite._guarded`).\n"
             "        if any(x.predicate is not None for x in walk_stmts(tuple(t.pieces))\n"
             "               if x.op is Op.COPY_ASYNC):\n"
             "            raise Refusal('a copy of the transfer is predicated already')\n\n", 1)),
        ('the helper of a copy that fills reading every byte',
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             '                 "l"(from), "r"(srcBytes)\n', '                 "l"(from), "r"(16u)\n', 1)),
        # A buffer's own request of the transfer into it (`alloc`'s `ahead`).
        ('a ring of three stages asked for and taken',
         sub(BUILD, '    if stages not in AHEAD_STAGES:\n', '    if False:\n', 1)),
        ('a second stage asked for a register buffer and taken',
         sub(BUILD, '    if stages > 1 and space != MemSpace.SHARED:\n', '    if False:\n', 1)),
        ('a distance that is no count of transfers taken',
         sub(BUILD, '    if not isinstance(distance, int) or isinstance(distance, bool) \\\n',
             '    if False and not isinstance(distance, int) or isinstance(distance, bool) \\\n', 1)),
        ("a buffer's request not said",
         sub(BUILD, "            attrs = attrs + (('ahead', _ahead(ahead, space)),)\n",
             "            _ahead(ahead, space)\n", 1)),
        ("wrap counting every transfer at the pass's distance",
         sub(WRAP, '            if count.get(key, 0) < (distance if asked is None else asked[1]):\n',
             '            if count.get(key, 0) < distance:\n', 1)),
        ('wrap counting the places of the transfers it takes alone',
         sub(WRAP, '            if count.get(key, 0) < (distance if asked is None else asked[1]):\n'
                   '                picked.append(t)\n'
                   '            count[key] = count.get(key, 0) + 1\n',
             '            if count.get(key, 0) < (distance if asked is None else asked[1]):\n'
             '                picked.append(t)\n'
             '                count[key] = count.get(key, 0) + 1\n', 1)),
        ("wrap giving every buffer the pass's stages",
         sub(WRAP, '        stages = self.stages if asked is None else asked[0]\n',
             '        stages = self.stages\n', 1)),
        ('the windows of a second stage asking again',
         sub(WRAP, "                     if k not in ('identity', 'stages', 'extern', 'ahead')]\n",
             "                     if k not in ('identity', 'stages', 'extern')]\n", 1)),
        # RELAYOUT (`engines.RELAYOUT_STRATEGIES`): AMD's relayouts as the
        # calls they were, the relabel, the shuffle.
        ('a broadcast within a row counted as crossing the rows',
         sub(ENGINES, "    return 'xlane.wide' if int(params['threads']) > 16 else 'xlane'\n",
             "    return 'xlane.wide' if int(params['threads']) >= 16 else 'xlane'\n", 1)),
        ('a relabel counted as an instruction',
         sub(ENGINES, '        pipe=_no_issue, units=0,\n', '        pipe=_no_issue, units=1,\n', 1)),
        ('a relabel moving elements between lanes accepted',
         sub(ENGINES, '        if at_s.lane != at_t.lane or at_s.element != at_t.element:\n',
             '        if at_s.element != at_t.element:\n', 1)),
        ('a lane bit relabeled onto another lane bit',
         sub(ENGINES, '                   if c.place is b.place and c.weight == b.weight]\n',
             '                   if c.place is b.place][:1]\n', 1)),
        ('a relabel written in the order of its source',
         sub(ENGINES, "        for v, at in zip(s.target, s.attr('order')):\n",
             '        for at, v in enumerate(s.target):\n', 1)),
        ('a transpose without its writes declared accepted',
         sub(ENGINES, '        regs = list(s.args[:written])\n',
             '        regs = [a.base for a in s.accesses]\n', 1)),
        ('a transpose declared as writing nothing',
         sub(ENGINES, "    if op == Op.RELAYOUT and dict(attrs).get('written'):\n",
             "    if False:\n", 1)),
        ('two broadcasts of other lanes shared',
         sub(BUILD, '                         extra=(strategy, tuple(sorted(params.items())),\n',
             '                         extra=(strategy, (),\n', 1)),
        ("a transpose's outputs not pinned",
         sub(BUILD, '        for w in written:\n            self.pin(w)\n        return self.emit(engines.relayout(\n',
             '        return self.emit(engines.relayout(\n', 1)),
        ("demand reading every lane of a relayout's source",
         sub(DEMAND, '            elif u.op == Op.RELAYOUT:\n', '            elif False:\n', 1)),
        ('the code of a relayout counted without the statement',
         sub(EMIT, '        self._record_code(op, s)\n', '        self._record_code(op)\n', 1)),
        ("the oracle's gather ending at the first closing parenthesis",
         sub(ORACLE, "            depth += (e[j] == '(') - (e[j] == ')')\n            if e[j] == ',' and depth == 1:\n",
             "            depth -= e[j] == ')'\n            if e[j] == ',' and depth == 1:\n", 1)),
        # The block reads in the transfer registry (`block`, `block2d`), and
        # every transfer held to a registered engine of its op.
        ('a transfer through no engine accepted',
         sub(ENGINES, '    found = TRANSFER_ENGINES.get(engine)\n    if found is None:\n',
             '    found = TRANSFER_ENGINES.get(engine)\n    if False:\n', 1)),
        ('a transfer through an engine of another op accepted',
         sub(ENGINES, '    if s.op not in found.ops:\n        return f', '    if False:\n        return f', 1)),
        ('the verifier not asking the engine of a transfer',
         sub(PASSES, '        why = engines.transfer_engine_refusal(s)\n        if why is not None:\n            diag.append(why)\n',
             '', 1)),
        ('a 2D block read through the block messages',
         sub(BLOCKS, "        attrs=(('engine', 'block2d'), ('shape', (rows, cols)),\n",
             "        attrs=(('engine', 'block'), ('shape', (rows, cols)),\n", 1)),
        # AMD's WMMA on the matrix op (`wmma`, `wmma_gfx1250`), issued from
        # the catalog's rows (`MatrixOp.mac`).
        ("a WMMA of RDNA through the MFMA's engine",
         sub(PKG / 'catalog.py', "            engine, modifiers = 'wmma', ()\n",
             "            engine, modifiers = 'mfma', ()\n", 1)),
        ("gfx1250's WMMA through RDNA's engine",
         sub(PKG / 'catalog.py', "            engine = 'wmma_gfx1250'\n",
             "            engine = 'wmma'\n", 1)),
        ("a WMMA's modifier stated as zero whatever was asked",
         sub(PKG / 'catalog.py', "            modifiers = tuple((name, int(wmma.get(name, 0)))\n",
             "            modifiers = tuple((name, 0)\n", 1)),
        ('modifiers on a WMMA of RDNA let through',
         sub(PKG / 'catalog.py', "            engine, modifiers = 'wmma', ()\n            if wmma:\n",
             "            engine, modifiers = 'wmma', ()\n            if False:\n", 1)),
        ("a modifier gfx1250's WMMA lacks let through",
         sub(PKG / 'catalog.py', "            if unknown:\n                raise ValueError(f'{self.builtin} has no modifier",
             "            if False:\n                raise ValueError(f'{self.builtin} has no modifier", 1)),
        ("a WMMA's layouts left behind",
         sub(PKG / 'catalog.py', "            modifiers=modifiers, layouts=vendor_layouts(self), term=term,\n",
             "            modifiers=modifiers, layouts=None, term=term,\n", 1)),
        ("gfx1250's modifiers out of their places among the operands",
         sub(ENGINES, "        args = [flag('a_neg'), a, flag('b_neg'), b,\n",
             "        args = [a, flag('a_neg'), flag('b_neg'), b,\n", 1)),
        ("a WMMA's flags written as numbers",
         sub(ENGINES, "            return 'true' if modifiers.get(name, 0) else 'false'\n",
             "            return '1' if modifiers.get(name, 0) else '0'\n", 1)),
        ('a WMMA lowered off HIP',
         sub(ENGINES, '    if env.family and env.family not in AMD_FAMILIES:\n'
             "        raise IRError(f'a WMMA on",
             "    if False:\n        raise IRError(f'a WMMA on", 1)),
        ("RDNA's WMMA spelled as gfx1250's",
         sub(ENGINES, "def _lower_wmma(s: Stmt, env: Spelling) -> Lowered:\n    return _wmma_call(s, env, gfx1250=False)\n",
             "def _lower_wmma(s: Stmt, env: Spelling) -> Lowered:\n    return _wmma_call(s, env, gfx1250=True)\n", 1)),
        # Cache policies on transfers (`engines.CACHE_POLICIES`): the kinds of
        # hint as they were, L2's through a policy, a box under one.
        ('an L2 policy spelled as the L1 bypass',
         sub(Path('src/tensorforge/common/vm/lexic/cuda_lexic.py'),
             "      evict = self._l2_evict(nontemporal)\n      if evict is not None:\n        return f'tensorforge::ldL2",
             "      evict = self._l2_evict(nontemporal)\n      if False:\n        return f'tensorforge::ldL2", 1)),
        ('an L2 policy before sm_80',
         sub(ENGINES, '                and level is not None and level >= self.sm\n',
             '                and level is not None\n', 1)),
        ('an L2 policy on a wide value',
         sub(ENGINES, '                and length == 1 and datatype in L2_HINT_TYPES)\n',
             '                and datatype in L2_HINT_TYPES)\n', 1)),
        ('a bare request taken as streaming',
         sub(ENGINES, "    return 'cg' if request is True else request\n",
             "    return 'cs' if request is True else request\n", 1)),
        ('a request for no policy of a load taken',
         sub(ENGINES, "    if policy is None or not {'scalar', 'vector'} & set(policy.engines):\n",
             '    if False:\n', 1)),
        ("the verifier not asking a transfer's cache policy",
         sub(PASSES, '        why = engines.cache_refusal(s)\n        if why is not None:\n            diag.append(why)\n',
             '', 1)),
        ('a policy of another engine taken',
         sub(ENGINES, "    if engine not in policy.engines:\n        return (f'{s.op} through {engine} with the cache policy",
             "    if False:\n        return (f'{s.op} through {engine} with the cache policy", 1)),
        ("a box's policy left off its copy",
         sub(EMIT, "            evict = engines.l2_evict_of(s.attr('cache'))\n",
             '            evict = None\n', 1)),
        ("the oracle's box without its policy's template",
         sub(ORACLE, r"    r'^tensorforge::tmaLoad\s*(?:<\s*[\w:]+\s*>\s*)?\(\s*(?P<cursor>\w+)\s*,'" + "\n",
             r"    r'^tensorforge::tmaLoad\s*\(\s*(?P<cursor>\w+)\s*,'" + "\n", 1)),
        ("createpolicy's priorities swapped",
         sub(Path('src/tensorforge/include/tensorforge_device/cuda.h'),
             '  if constexpr (P == L2Evict::Last) {\n',
             '  if constexpr (P == L2Evict::First) {\n', 1)),
        ('a store under a policy passed over by the oracle',
         sub(ORACLE, '        sl = _STORE_L2.match(stmt)\n', '        sl = None\n', 1)),
    ]),
    # An `if` whose first arm writes nothing: the writer leaves that arm out,
    # its head with it, and the second is written under the negated
    # condition rather than as an `else` of nothing (`Emitter._emit_if`).
    'emitarms': ('tests/test_emit_empty_arm.py', [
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
    # Programmatic Dependent Launch (`Options.programmatic_launch`): the wait
    # for the grid launched ahead, where it stands (`pir.griddep`), the
    # launch, and the targets and launches it is for.
    'pdl': ('tests/test_programmatic_launch.py', [
        ('the wait behind the first access it is for',
         sub(GRIDDEP, '            return body[:i] + (engines.grid_wait(),) + body[i:], True\n',
             '            return body[:i + 1] + (engines.grid_wait(),) + body[i + 1:], True\n', 1)),
        ('an operand the kernel writes read ahead of the wait',
         sub(GRIDDEP, '    if id(tensor) in writes:\n        return False\n', '', 1)),
        ('every operand read ahead of the wait',
         sub(GRIDDEP, "    return bool(getattr(tensor, 'time_invariant', False))\n",
             '    return True\n', 1)),
        ('the caller\'s statement of an invariant operand ignored',
         sub(GRIDDEP, "    return bool(getattr(tensor, 'time_invariant', False))\n",
             '    return False\n', 1)),
        ('opaque text read as touching nothing',
         sub(GRIDDEP, '    if collect_effect((s,)) & Effect.UNKNOWN:\n        return True\n', '', 1)),
        ('an access of no operand read as free',
         sub(GRIDDEP, '        if not tensors or not all(free(t, writes) for t in tensors):\n',
             '        if tensors and not all(free(t, writes) for t in tensors):\n', 1)),
        ('an access in an unknown space read as free',
         sub(GRIDDEP, '_SPACES = (MemSpace.GLOBAL, MemSpace.UNKNOWN)\n',
             '_SPACES = (MemSpace.GLOBAL,)\n', 1)),
        ('shared memory read as another kernel\'s',
         sub(GRIDDEP, '        if a.space not in _SPACES:\n            continue\n', '', 1)),
        ('the wait written as nothing on CUDA',
         sub(ENGINES, "    return Lowered(('tensorforge::gridDependencyWait();',))\n",
             '    return Lowered()\n', 1)),
        ('the oracle not reading the wait',
         sub(ORACLE, "    r'|tensorforge::gridDependencyWait'\n", '', 1)),
        ('no wait placed',
         sub(GEN, '    if not self._programmatic():\n      return\n    from tensorforge.backend.pir import griddep\n',
             '    return\n    from tensorforge.backend.pir import griddep\n', 1)),
        ('the ordinary launch for a programmatic kernel',
         sub(GEN, '        if self._programmatic():\n          return lexic.get_programmatic_launch_code(\n',
             '        if False:\n          return lexic.get_programmatic_launch_code(\n', 1)),
        ('a programmatic launch below sm_90',
         sub(GEN, '    if nvidia.sm_of(self._context) < 90:\n      return False\n    return not self._launch.cooperative\n',
             '    return not self._launch.cooperative\n', 1)),
        ('a programmatic launch off CUDA',
         sub(GEN, "    if (target.backend != 'cuda'\n        or getattr(target.hw, 'vendor', None) != 'nvidia'):\n      return False\n",
             '', 1)),
        ('a cooperative kernel launched programmatically',
         sub(GEN, '    return not self._launch.cooperative\n', '    return True\n', 1)),
        ('the launch spelled without its function',
         sub(CUDA_LEXIC, '    return (f"tensorforge::launchProgrammatic({func_name}, {grid}, {block}, "\n',
             '    return (f"{func_name}<<<{grid}, {block}, "\n', 1)),
        ('the wait compiled out on sm_90',
         sub(CUDA_H, '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.wait;"',
             '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000\n  asm volatile("griddepcontrol.wait;"', 1)),
        ('a flag word read ahead of the wait',
         sub(GRIDDEP, "    if any(x.attr('text_reads') in _SPACES for x in walk_stmts((s,))):\n        return True\n",
             '', 1)),
        ('the read a text states left unrecorded',
         sub(BUILD, "            stated = ((('text_reads', space),)\n"
                    "                      if space is not None and kind & Effect.READ else ())\n",
             '            stated = ()\n', 1)),
        ('the runtime\'s launch helper launching plainly',
         sub(CUDA_H, '  return cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);\n',
             '  kernel<<<grid, block, shared, stream>>>(std::forward<Args>(args)...);\n'
             '  return cudaGetLastError();\n', 1)),
    ]),
    # A grid barrier as a launch boundary (`GridBarrierDescr` without
    # `Options.cooperative_grid`): the cut, each launch's kernel, grid and
    # wait, and the cooperative launch behind the option.
    'launchcut': ('tests/test_launch_boundary.py '
                  '--deselect tests/test_launch_boundary.py::test_gpu_two_launches_compute_what_the_cooperative_one_does '
                  'tests/test_kernels.py::test_barriers_cases_construct_and_generate '
                  'tests/test_launch_control.py::test_a_grid_barrier_is_a_launch_boundary_of_two_queues', [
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
    'launchgrid': ('tests/test_launch_grid.py -n 4', [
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
    'sharedorder': ('tests/test_launch_shared_order.py', [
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
    # The multi-element layout's producer (`Options.element_producer`): the
    # ring's protocol as the section writes it, the roles, the producer's
    # copies and the traversal it shares with the element warps.  The host
    # oracle's numbers, races and waits.
    'producer': ('tests/test_element_producer.py', [
        ('the producer waiting for its consumers\' parity',
         sub(BUILD, "            'sub', INDEX, 1, parity, hint='free'), writes=writes, reads=reads,\n",
             "            'add', INDEX, 0, parity, hint='free'), writes=writes, reads=reads,\n", 1)),
        ('the slot\'s bytes announced short',
         sub(ME_SECTION, '            nbytes += elements * width * rows * section.dtype.size()\n',
             '            nbytes += elements * width * (rows - 4) * section.dtype.size()\n', 1)),
        ('a slot given back by the first lane alone',
         sub(ME_SECTION, "        b.barrier(Participants.WAVE)\n        b.ring_release(ring, slot,",
             "        b.ring_release(ring, slot,", 1)),
        ('the bytes announced ahead of the lanes\' stores',
         sub(ME_SECTION, "        b.barrier(Participants.WAVE)\n        b.ring_publish(ring, slot,",
             "        b.ring_publish(ring, slot,", 1)),
        ('a slot free once one element warp is done',
         sub(ME_SECTION, "            'me', section.ring, full=1, empty=elements,\n",
             "            'me', section.ring, full=1, empty=1,\n", 1)),
        ('every trip in the first slot',
         sub(ME_SECTION, "                hint=_hint('r', buffer.tensor), stages=section.ring,\n                stage=slot, identity",
             "                hint=_hint('r', buffer.tensor), stages=section.ring,\n                stage=0, identity", 1)),
        ('the producer\'s rows starting a group of their own',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "            start = f'{self._group_size} * ({lexic.block_idx_x})'\n",
             "            pass\n", 1)),
        ('the traversal striding the block\'s rows',
         sub(GEN, "      stride = f'({lexic.grid_dim_x} * {self._element_group.elements})'\n    if not offset:",
             "      stride = f'({lexic.grid_dim_x} * {lexic.block_dim_y})'\n    if not offset:", 1)),
        ('a column copied without its rounding',
         sub(ME_GROUP, '    return -(-buffer.height // 4) * 4\n',
             '    return buffer.height\n', 1)),
        ('the element warps meeting the block',
         sub(ME_SECTION, '        trip.meet = Participants.ROLE\n',
             '        trip.meet = Participants.BLOCK\n', 1,
             within='MultiElementSection._ring')),
        ('the slot zeroed nowhere',
         sub(ME_SECTION, "                    builder.store(window, builder.const(0.0, fp),\n                                  loop.induction)\n",
             "                    pass\n", 1)),
        ('the copies\' column a pitch apart in the source too',
         sub(ME_SECTION, "                    dst_index=(_index(b, 'add', base, c * buffer.pitch,\n",
             "                    dst_index=(_index(b, 'add', base, c * (buffer.pitch + 4),\n", 1)),
        ('the intermediates\' padding left as the kernel finds it',
         sub(ME_SECTION, '        for buffer in padded:\n            self._pad(trip, buffer)\n',
             '', 1)),
        ('the producer\'s copies not waited for',
         sub(ME_SECTION, '            b.wait(*copies)\n', '', 1)),
        ('every element\'s cells into the first box',
         sub(ME_SECTION, "                base = b.op('mul', INDEX, mine, buffer.per_element, hint='b')\n",
             "                base = 0\n", 1)),
        ('a hop of the producer\'s lanes skipped',
         sub(ME_SECTION, "                for hop in range(0, total, per):\n",
             "                for hop in range(0, total, 2 * per):\n", 1)),
        # A sparse star's stored cells (`_stored_cells`): each from its place
        # among the stored entries to where the element's box holds it.
        ('a sparse star\'s cells read at their place in the box',
         sub(ME_SECTION, "            place = places[(row - lower[0]) + (col - lower[1]) * height]\n",
             "            place = ((row - lower[0]) + (col - lower[1]) * height\n"
             "                     if places[(row - lower[0]) + (col - lower[1]) * height] >= 0\n"
             "                     else -1)\n", 1)),
        ('a sparse star\'s cells written at their place among the stored',
         sub(ME_SECTION, "                out.append(((row - buffer.rows[0])\n"
                         "                            + (col - buffer.cols[0]) * buffer.pitch, place))\n",
             "                out.append((place, place))\n", 1)),
    ]),
    # The ring of mbarriers and the roles in PIR (`IRBuilder.mbarrier_ring`,
    # `roles`), the register budget, and the host oracle's ring model, as
    # tests/test_mbarrier_ring.py builds them without the multi-element
    # layout.
    'ring': ('tests/test_mbarrier_ring.py', [
        ('the empty side read as the full one',
         sub(ENGINES, "    offset = obj.slots if s.attr('side') == 'empty' else 0\n",
             '    offset = 0\n', 1)),
        ("a round's parity the trip's own",
         sub(BUILD, "        parity = self.op('rem', INDEX, self.op(\n"
                    "            'div', INDEX, trip, ring.slots, hint=f'{hint}p'), 2,\n"
                    "            hint=f'{hint}p')\n",
             "        parity = self.op('rem', INDEX, trip, 2, hint=f'{hint}p')\n", 1)),
        ("the empty barriers counting the full side's arrivals",
         sub(ENGINES, '            f\'{s.attr("empty")});\',\n',
             '            f\'{s.attr("full")});\',\n', 1)),
        ("a role's barrier outside the roles let through",
         sub(PASSES, '            if role_level is None:\n',
             '            if False:\n', 1)),
        ("the slot's bytes announced as a plain arrival",
         sub(ENGINES, "        if tx:\n            return Lowered((f'tensorforge::mbarrierExpect('\n",
             "        if False:\n            return Lowered((f'tensorforge::mbarrierExpect('\n", 1)),
        ('an arrival past the count let through',
         sub(ORACLE, "        if state['pending'] <= 0:\n",
             '        if False:\n', 1)),
        ("no barrier behind the ring's arming",
         sub(BUILD, "                                 leader=leader, extern=f'{name}_ring'))\n"
                    "        b.barrier(Participants.BLOCK)\n",
             "                                 leader=leader, extern=f'{name}_ring'))\n", 1)),
        ('a register budget where the target moves none',
         sub(ENGINES, "    if env.family != 'cuda' or target is None or not getattr(\n",
             "    if False and not getattr(\n", 1)),
    ]),
    # The asynchronous engines' B prepared at generation and streamed
    # through the operator ring (`Options.matrix_ring` `prepared`,
    # `multi_element._OperatorRing`): the producer's waits, the consumers'
    # releases, the bytes, the table's numbers and layout, the trip's head.
    'opring': ('tests/test_operator_ring.py::test_every_element_of_two_trips_on_the_oracle '
               'tests/test_operator_ring.py::test_every_element_with_own_barriers_on_the_oracle '
               'tests/test_operator_ring.py::test_a_slot_is_read_only_where_its_chunk_landed '
               'tests/test_operator_ring.py::test_the_ring_over_several_rounds_of_trips_on_the_oracle '
               'tests/test_operator_ring.py::test_the_table_holds_what_the_converting_ring_puts '
               'tests/test_operator_ring.py::test_the_table_is_zero_outside_the_windows '
               'tests/test_operator_ring.py::test_the_oracle_refuses_a_copy_past_a_table '
               'tests/test_operator_ring.py::test_a_resident_table_is_each_stage_in_its_canonical_layout '
               'tests/test_operator_ring.py::test_the_kernel_copies_b_and_converts_none_of_it '
               'tests/test_operator_ring.py::test_the_commit_onto_a_rings_slot_is_its_empty_side', [
        ('the producer copying into a slot it did not wait for',
         sub(ME_SECTION, "        b.ring_acquire(self.ring, slot, parity, writes=[self.storage])\n", '', 1)),
        ("tcgen05's products never giving their slot back",
         sub(ME_SECTION, "            b.ring_release(self.ring, slot, issue, engine='tcgen05')\n", '', 1)),
        # measync's mutations of the converting ring's issue, on the
        # prepared ring's own copies of its lines.
        ("the prepared ring's A lower half at the upper's columns",
         sub(ME_SECTION, '            upper_at = columns[step.products.index(piece.product)]\n'
                         '            lower_at = upper_at + stage.depth\n',
             '            upper_at = columns[step.products.index(piece.product)]\n'
             '            lower_at = upper_at\n', 1)),
        ('D written over by every tcgen05 of the prepared ring',
         sub(ME_SECTION, '                              enable_input_d=0 if first else 1,\n'
                         '                              a_column=(upper_at, lower_at)[ia]\n',
             '                              enable_input_d=0,\n'
             '                              a_column=(upper_at, lower_at)[ia]\n', 1)),
        ("the prepared ring's products committed by nobody",
         sub(ME_SECTION, '            continue\n'
                         "        b.commit_group('tcgen05', object=cursor, issue=issue)\n"
                         "        b.matrix_wait('tcgen05', object=cursor, reads=reads, tmem=[tmem])\n",
             '            continue\n'
             "        b.matrix_wait('tcgen05', object=cursor, reads=reads, tmem=[tmem])\n", 1)),
        ('D written over by every wgmma of the prepared ring',
         sub(ME_SECTION, '                plan = _plan(stage)\n'
                         '                for ia, ib in plan.products:\n'
                         '                    b.wgmma(n, halves[ia], bs[ib], accs,\n'
                         '                            scale_d=0 if first else 1, layouts=layouts,\n',
             '                plan = _plan(stage)\n'
             '                for ia, ib in plan.products:\n'
             '                    b.wgmma(n, halves[ia], bs[ib], accs,\n'
             '                            scale_d=0, layouts=layouts,\n', 1)),
        ("wgmma's A at the product's first rows of a prepared chunk",
         sub(ME_SECTION, '            source = trip.buffers[id(product.second.tensor)]\n'
                         '            k_lo = product.depth[0] + piece.k0\n',
             '            source = trip.buffers[id(product.second.tensor)]\n'
             '            k_lo = product.depth[0]\n', 1)),
        ("a chunk's bytes announced short",
         sub(ME_SECTION, '                      tx=self.volumes[j] * Datatype.F32.size(),\n',
             '                      tx=(self.volumes[j] - 4) * Datatype.F32.size(),\n', 1)),
        ("the table's halves swapped",
         sub(Path('src/tensorforge/common/matrix/forms.py'), '        laid[p * size + slots] = parts[p]\n',
             '        laid[p * size + slots] = parts[form.parts - 1 - p]\n', 1)),
        ("the table's core matrices along K packed",
         sub(Path('src/tensorforge/common/matrix/forms.py'), '    return (n // 8) * rows * 8 + (k // e) * 8 * e + (n % 8) * e + k % e\n',
             '    return (n // 8) * rows * 8 + (k // e) * e + (n % 8) * rows + k % e\n', 1)),
        ("the table's numbers past the window's contraction",
         sub(ME_GROUP, '            if col >= d1:\n                continue\n', '', 1)),
        ("wgmma's slot given back ahead of the wait for its products",
         sub(ME_SECTION, '            flight = _wgmma_retire(b, flight, ring.hold - 1, accs)\n'
                 '            ring.release(trip, i - ring.hold + 1, base)\n',
             '            ring.release(trip, i - ring.hold + 1, base)\n'
             '            flight = _wgmma_retire(b, flight, ring.hold - 1, accs)\n', 1)),
        ("wgmma's slot given back by its first lane alone",
         sub(ME_SECTION, '        b.barrier(Participants.WAVE)\n'
                 "        b.ring_release(self.ring, slot,\n",
             "        b.ring_release(self.ring, slot,\n", 1)),
        ("the trip's head filling every slot",
         sub(ME_SECTION, '            for j in range(min(self.lead, len(self.chunks))):\n',
             '            for j in range(min(self.lead + 1, len(self.chunks))):\n', 1)),
        ("the trip's first chunks never filled",
         sub(ME_SECTION, '        for ring in trip.rings.values():\n            ring.head(trip)\n', '', 1)),
        ("a product's A written over its products in flight",
         sub(ME_SECTION, "        turns = not apart and not last and any(\n"
                 "            k0 == 0 for _, k0, _ in ring.chunks[i + 1])\n",
             '        turns = False\n', 1)),
        ("the rounds of a trip counted from the block's first",
         sub(ME_SECTION, "        return _index(b, 'mul', _index(b, 'add', _index(\n"
                 "            b, 'mul', trips, self.passes, 'g'), pass_, 'g'), count, 'g')\n",
             "        return _index(b, 'mul', pass_, count, 'g')\n", 1)),
        ('a resident stage read before its copy landed',
         sub(ME_SECTION, '                    builder.wait(builder.copy_bulk(\n', '                    (builder.copy_bulk(\n', 1)),
        ('the oracle landing no product a ring commit bound',
         sub(ORACLE, "            self._tc_land(f'mbar:{key[0]}:{key[1]}')\n            return\n",
             '            return\n', 1)),
        ('the oracle taking a table copy past its end',
         sub(ORACLE, "    if isinstance(src, list) and not (0 <= at and at + count <= len(src)):\n",
             '    if False:\n', 1)),
    ]),
    # A for the asynchronous engines written once by the star step
    # (`Options.matrix_star`): the halves read unsplit, and the star step
    # folded into the engine's operand memory (`element_group.fuse`,
    # `multi_element._tcgen05_star`, `_wgmma_star`).
    'opstar': ('tests/test_folded_star.py::test_the_folded_star_frees_the_buffers_of_a '
               'tests/test_folded_star.py::test_the_folded_star_needs_b_resident_or_prepared '
               'tests/test_folded_star.py::test_b_keeps_its_halves_ahead_of_a '
               'tests/test_folded_star.py::test_the_folded_kernel_stores_a_where_the_engine_reads_it '
               'tests/test_folded_star.py::test_the_folded_star_over_two_trips_on_the_oracle '
               'tests/test_folded_star.py::test_the_folded_star_reads_only_what_was_written '
               'tests/test_folded_star.py::test_the_halves_over_two_trips_on_the_oracle '
               'tests/test_folded_star.py::test_the_halves_give_d_bit_for_bit '
               'tests/test_folded_star.py::test_several_folded_steps_build', [
        ("every folded step's A ring under one name",
         sub(ME_SECTION, "    areas = b.mbarrier_ring(f'ta{section.steps.index(step)}', slots,\n",
             "    areas = b.mbarrier_ring('ta', slots,\n", 1)),
        ("a band's A handed over short",
         sub(ME_SECTION, "    areas = b.mbarrier_ring(f'ta{section.steps.index(step)}', slots,\n"
                         "                            full=128, empty=1,\n",
             "    areas = b.mbarrier_ring(f'ta{section.steps.index(step)}', slots,\n"
             "                            full=96, empty=1,\n", 1)),
        ('a band writing a slot the products still read',
         sub(ME_SECTION, "            b.ring_acquire(self.areas, slot, parity)\n", '', 1)),
        # measync's mutations of `_tcgen05_a` and `_tcgen05`, on the fold's
        # own copies of their lines.
        ('a band of warps the group does not hold whole storing the folded A',
         sub(ME_SECTION, '        bands = max(1, trip.group.elements // 4)\n'
                         "        band = b.op('div', INDEX, trip.slot, 4, hint='band')\n",
             '        bands = trip.group.elements // 4 + 1\n'
             "        band = b.op('div', INDEX, trip.slot, 4, hint='band')\n", 1)),
        ('the tensor memory allocated again by a folded trip',
         sub(ME_SECTION, '        self.tmem = trip.tmem\n',
             '        self.tmem = b.tmem_alloc(256, arena=GeneralLexicon.TOTAL_SHR_MEM)\n', 1)),
        ("a block's lower halves over its upper ones",
         sub(ME_SECTION, '            b.tmem_st(tmem, self.column(at, p, 1),\n',
             '            b.tmem_st(tmem, self.column(at, p, 0),\n', 1)),
        ("every block's products reading the first slot's A",
         sub(ME_SECTION, '                              a_column=self.column(at, p, ia) + shift,\n',
             '                              a_column=self.column(self.columns[0], p, ia)\n'
             '                              + shift,\n', 1, within='_Fold.issue')),
        ("wgmma's slot of A written while its products are in flight",
         sub(ME_SECTION, '            flight = _wgmma_retire(b, flight, hold - 1, accs)\n'
                         '            if ring is not None:\n'
                         '                ring.release(trip, j - hold + 1, base)\n',
             '            flight = _wgmma_retire(b, flight, hold, accs)\n'
             '            if ring is not None:\n'
             '                ring.release(trip, j - hold + 1, base)\n', 1)),
        ("wgmma's stores of A not fenced for the async proxy",
         sub(ME_SECTION, '                                     \'as\'), mine, \'as\'), align=16)\n'
                         '        b.fence(FenceKind.PROXY)\n',
             '                                     \'as\'), mine, \'as\'), align=16)\n', 1)),
        ('the held intermediates counted in the room',
         sub(ME_GROUP, '        if self.held:\n            return 0\n', '', 1)),
        ('the folded star taking B through the converting ring',
         sub(ME_GROUP, '    if any(st.streamed and not st.prepared for st in stages):\n',
             '    if False:\n', 1)),
        ("tcgen05's A halves split again",
         sub(ME_SECTION, '            if lower is not None:\n'
                         '                # Both halves as the star step split them\n',
             '            if False:\n'
             '                # Both halves as the star step split them\n', 1)),
        ("wgmma's lower halves read where the upper ones are",
         sub(ME_SECTION, "            b, 'add', at, buffer.half_offset(trip.group.elements), 'a'),\n",
             "            b, 'add', at, 0, 'a'),\n", 1)),
        ("A's halves ahead of B's on the asynchronous engines",
         sub(ME_GROUP, '                     if run and asynchronous(run[0]) else [list(run)])\n',
             '                     if False else [list(run)])\n', 1)),
        ('the folded star over B read whole',
         sub(ME_GROUP, "    if not all(st.split for st in stages):\n        return ('B is read whole",
             "    if False:\n        return ('B is read whole", 1)),
        ('no unfolded tiling behind the fold',
         sub(ME_GROUP, '            tilings += [lower(section, context, split=True,\n'
                       '                              streamed=streamed(t), prepared=asked,\n'
                       '                              output=output)\n'
                       '                        for t in list(tilings) if t.star]\n', '', 1)),
        ("the star's numbers of the next column",
         sub(ME_SECTION, "        column = _index(b, 'add', b.op('rem', INDEX, row, self.width,\n",
             "        column = _index(b, 'add', b.op('rem', INDEX, _index(b, 'add', row, 1, 'p'), self.width,\n", 1)),
    ]),
    # A matrix step's D added into the element's output by bulk reductions
    # (`Options.matrix_output`, `element_group.output_refusal`,
    # `multi_element._bulk_output`).
    'opbulk': ('tests/test_bulk_output.py::test_every_matrix_lowering_takes_the_bulk_output '
               'tests/test_bulk_output.py::test_a_target_without_the_bulk_copy_keeps_the_reductions '
               'tests/test_bulk_output.py::test_the_refusals_say_why '
               'tests/test_bulk_output.py::test_the_bulk_output_costs_no_group_size '
               'tests/test_bulk_output.py::test_the_staged_columns '
               'tests/test_bulk_output.py::test_f64_columns_are_sixteen_bytes_too '
               'tests/test_bulk_output.py::test_the_kernel_adds_by_bulk_reductions '
               'tests/test_bulk_output.py::test_every_element_of_two_trips_on_the_oracle '
               'tests/test_bulk_output.py::test_the_reductions_own_wait_and_barrier_on_the_oracle '
               'tests/test_bulk_output.py::test_a_staged_column_written_again_before_the_wait_is_a_race '
               'tests/test_bulk_output.py::test_a_body_whose_one_copy_is_a_bulk_reduction_keeps_its_wait '
               'tests/test_bulk_output.py::test_the_window_is_bit_for_bit_and_the_rest_gets_plus_zero', [
        ('the staged columns not fenced for the async proxy',
         sub(ME_SECTION, '    b.fence(FenceKind.PROXY)\n'
                         '    b.barrier(trip.meet)\n'
                         '    pointer = _bound(b, trip.symbols[id(tensor)])\n',
             '    b.barrier(trip.meet)\n'
             '    pointer = _bound(b, trip.symbols[id(tensor)])\n', 1)),
        ('the reductions issued before the element warps meet',
         sub(ME_SECTION, '    b.fence(FenceKind.PROXY)\n'
                         '    b.barrier(trip.meet)\n'
                         '    pointer = _bound(b, trip.symbols[id(tensor)])\n',
             '    b.fence(FenceKind.PROXY)\n'
             '    pointer = _bound(b, trip.symbols[id(tensor)])\n', 1)),
        ('the staged columns written again before the reductions read them',
         sub(ME_SECTION, '                          dst_index=(dst,), src_index=(src,))\n'
                         '    b.wait(token)\n',
             '                          dst_index=(dst,), src_index=(src,))\n', 1)),
        # tma's mutations of the interpreter's and the emitter's reductions,
        # on the bulk reduction's own lines.
        ("the interpreter letting a bulk reduction's run go at the issue",
         sub(ORACLE, '            self._add(dst, di + k, value)\n        tracker = self.mem.tracker\n'
                     '        if tracker is not None:\n            tracker.reduce_issue(tracker.lane, slots)\n',
             '            self._add(dst, di + k, value)\n        tracker = self.mem.tracker\n'
             '        if tracker is not None:\n            pass\n', 1)),
        ('the wait for a bulk reduction dropped with the copies',
         sub(EMIT, "                and s.attr('engine') not in ('tdm',) + engines.REDUCE_ENGINES\n",
             "                and s.attr('engine') not in ('tdm', 'tma_reduce')\n", 1)),
        ('the rows outside the windows left as they were',
         sub(ME_SECTION, '        for r in list(range(0, begin)) + list(range(end, hi - lo)):\n',
             '        for r in []:\n', 1)),
        ("D's cells a row down in the staged columns",
         sub(ME_SECTION, "    at = _index(b, 'add', b.op('mul', INDEX, m, stride, hint='d'),\n"
                         "                _index(b, 'add', n, shift, 'd'), 'd')\n",
             "    at = _index(b, 'add', b.op('mul', INDEX, m, stride, hint='d'),\n"
             "                _index(b, 'add', n, shift + 1, 'd'), 'd')\n", 1)),
        ("tcgen05's rows of D from the span's first row",
         sub(ME_SECTION, '                    staged[shift + c0 + j] = value\n',
             '                    staged[c0 + j] = value\n', 1)),
        ("the box's last column left out",
         sub(ME_SECTION, '        elems, src = width * stride, ',
             '        elems, src = (width - 1) * stride, ', 1)),
        ('a masked element adding into the output',
         sub(ME_SECTION, '    if trip.mask is not None:\n'
                         "        issue = b.op('and', BOOL, issue, trip.mask, hint='issue')\n"
                         '    token = b.reduce_bulk(',
             '    token = b.reduce_bulk(', 1)),
        ("the staged columns an even number of sixteen bytes apart",
         sub(ME_GROUP, '    stride = _round(hi - lo, unit)\n    if (stride // unit) % 2 == 0:\n        stride += unit\n'
                       '    return lo, hi, stride\n',
             '    stride = _round(hi - lo, unit)\n    return lo, hi, stride\n', 1)),
        ("two steps' reductions into one output",
         sub(ME_GROUP, '    if writers > 1:\n', '    if writers > 2:\n', 1)),
        ('the bulk output where a step reads the output',
         sub(ME_GROUP, '    if any(sub.tensor is tensor for s in section.steps for p in s.products\n',
             '    if False and any(sub.tensor is tensor for s in section.steps for p in s.products\n', 1)),
        ('an output on eight bytes',
         sub(ME_GROUP, '    if align < 16:\n', '    if align < 8:\n', 1)),
        ('the staged columns left out of the room',
         sub(ME_GROUP, '    operators += output_volume(section, elements)\n', '', 1)),
        ('the bulk output at the cost of the group',
         sub(ME_GROUP, '        lowerings[:] = [twin for t in lowerings\n'
                       '                        for twin in _output_twins(t)]\n', '', 1)),
    ]),
    # F32's accuracy first in the multi-element plans: no asynchronous
    # engine reads an operand in TF32 alone unless the options let it
    # (`element_group.tf32_refusal`, `prefer_mma_sync`, `async_terms`).
    'opprec': ('tests/test_precision_first.py', [
        ('the check passing every plan',
         sub(ME_GROUP, "            full = set(BF16X6_PLAN.products if stage.form != '3xtf32'\n",
             "            return None\n"
             "            full = set(BF16X6_PLAN.products if stage.form != '3xtf32'\n", 1)),
        ("a whole B's two terms taken for 3xTF32's three",
         sub(ME_GROUP, '    return nvidia.TF32_PLAN if stage.split else TF32_HALVES_BY_WHOLE\n',
             '    return nvidia.TF32_PLAN\n', 1)),
        ('the option ignored',
         sub(ME_GROUP, "    return bool(getattr(context.get_user_options(), 'matrix_tf32_operands',\n",
             "    return False and bool(getattr(context.get_user_options(), 'matrix_tf32_operands',\n", 1)),
        ('the asynchronous engine whatever group mma_sync holds',
         sub(ME_GROUP, '    return min(mma_elements, cap) > asynchronous_elements\n',
             '    return False\n', 1)),
        ("mma_sync's group not held to the engine's lane limit",
         sub(ME_GROUP, '    return min(mma_elements, cap) > asynchronous_elements\n',
             '    return mma_elements > asynchronous_elements\n', 1)),
        ("the generator's check of the plan dropped",
         sub(GEN, '    if refused is not None:\n      raise InternalError(',
             '    if False:\n      raise InternalError(', 1)),
        ("the kernel's comment silent on the engine declined",
         sub(ME_GROUP, '    notes = [section.engine_note] if section.engine_note else []\n',
             '    notes = []\n', 1)),
    ]),
    # The term plan (`pir.terms`): an emulated product's products, their
    # order, partials and epilogue stated once, the paths issuing a plan's
    # products and `check_plans` reading them back off the kernels; the
    # derived forms the tables are made in (`common.matrix.forms`).
    'terms': ('tests/test_term_plan.py tests/test_derived_forms.py', [
        ('a plan short of its last product',
         sub(Path('src/tensorforge/backend/pir/terms.py'),
             '    return TermPlan(name, a, b, pairs, (0,) * len(pairs), Epilogue.NONE,\n',
             '    pairs = pairs[:-1]\n'
             '    return TermPlan(name, a, b, pairs, (0,) * len(pairs), Epilogue.NONE,\n', 1)),
        ('the epilogue without the leading partial',
         sub(Path('src/tensorforge/backend/pir/terms.py'),
             '        return add(partials[0], correction)\n',
             '        return correction\n', 1)),
        ('check_plans silent on a run out of its order',
         sub(Path('src/tensorforge/backend/pir/terms.py'),
             '            if (len(terms) % len(want) or tuple(terms) != want * whole):\n',
             '            if False:\n', 1)),
        ('the order split.products is asked for ignored',
         sub(Path('src/tensorforge/backend/instructions/compute/split.py'),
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
    # (`pir.terms.bf16x6`) and the restart of a partial (`TermPlan.restart`),
    # their classes (`ACCURACY` by the restart, `product_accuracy`), the
    # engines' accumulation models and a plan's D on them
    # (`reference.accumulation`), the packed triple (`forms.BF16_PACKED`,
    # `canonical_k_major` by size, `k_pairs`, `prepare.bf16_bits`).
    'bfarith': ('tests/test_term_plan.py tests/test_derived_forms.py '
                'tests/test_accumulation_model.py -n 4', [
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
    # NVIDIA's asynchronous engines over BF16 (6xBF16's products): K 16,
    # `kind::f16` and its format in the instruction descriptor, wgmma's
    # transposes, A in tensor memory two to a column and A from registers
    # refused, the descriptors over the product's element, the builder's
    # shapes; the oracle's reading of the operands, of the statements and of
    # the split, and its accumulation model per engine.
    'bfengines': ('tests/test_tcgen05.py tests/test_wgmma.py -n 4', [
        ("BF16's K that of TF32",
         sub(ENGINES, 'ASYNC_K = {Datatype.TF32: 8, Datatype.BF16: 16}\n',
             'ASYNC_K = {Datatype.TF32: 8, Datatype.BF16: 8}\n', 1)),
        ('BF16 under kind::tf32',
         sub(ENGINES, "                 Datatype.BF16: ('kind::f16', 1)}\n",
             "                 Datatype.BF16: ('kind::tf32', 1)}\n", 1)),
        ("BF16's operands in TF32's format",
         sub(ENGINES, "                 Datatype.BF16: ('kind::f16', 1)}\n",
             "                 Datatype.BF16: ('kind::f16', 2)}\n", 1)),
        ("tcgen05's K not checked",
         sub(ENGINES, '            and shape[1] in TCGEN05_N and shape[2] == k):\n',
             '            and shape[1] in TCGEN05_N):\n', 1)),
        ("wgmma's K not checked",
         sub(ENGINES, '            and shape[1] in WGMMA_N and shape[2] == k):\n',
             '            and shape[1] in WGMMA_N):\n', 1)),
        ("BF16's wgmma without its transposes",
         sub(ENGINES, "    trans = ', 0, 0' if _async_element(s.attr('types')) is Datatype.BF16 \\\n",
             "    trans = '' if _async_element(s.attr('types')) is Datatype.BF16 \\\n", 1)),
        ("BF16's A from registers taken",
         sub(ENGINES, '    if src_a is Source.REGISTER and element is not Datatype.TF32:\n',
             '    if False:\n', 1)),
        ('a BF16 a column of tensor memory',
         sub(ENGINES, "        columns['a_column'] = (a, shape[2] * element.size() // 4)\n",
             "        columns['a_column'] = (a, shape[2])\n", 1)),
        ('a descriptor over another element taken',
         sub(ENGINES, '        if v.type.elem != element:\n', '        if False:\n', 1)),
        ("N a value: the descriptor in TF32's format",
         sub(ENGINES, '        fixed = tcgen05_idesc((shape[0], 0, shape[2]), element)\n',
             '        fixed = tcgen05_idesc((shape[0], 0, shape[2]))\n', 1)),
        ("the builder's tcgen05 at TF32's K",
         sub(BUILD, "            'tcgen05', (128, int(widest), engines.ASYNC_K.get(element, 8)),\n",
             "            'tcgen05', (128, int(widest), 8),\n", 1)),
        ("the builder's wgmma at TF32's K",
         sub(BUILD, "            'wgmma', (64, int(n), engines.ASYNC_K.get(element, 8)),\n",
             "            'wgmma', (64, int(n), 8),\n", 1)),
        ('a BF16 element read as the low half of its slot',
         sub(ORACLE, '    return _bf16_bits(_word(value) >> 16)\n', '    return _bf16_bits(_word(value))\n', 1)),
        ("the halves of A's column in tensor memory swapped",
         sub(ORACLE, '                               else _bf16_half(value, x % per))\n',
             '                               else _bf16_half(value, 1 - x % per))\n', 1)),
        ("a column of A's in tensor memory one BF16",
         sub(ORACLE, "            per = 1 if element == 'tf32' else 2\n", '            per = 1\n', 1)),
        ('a BF16 element four bytes through a descriptor',
         sub(ORACLE, "        size, read = {'tf32': (4, _tf32), 'bf16': (2, _bf16)}[element]\n",
             "        size, read = {'tf32': (4, _tf32), 'bf16': (4, _bf16)}[element]\n", 1)),
        ("kind::f16's descriptor read in TF32's format",
         sub(ORACLE, "                            'f16': ('bf16', 1, 16)}[mm.group('kind')]\n",
             "                            'f16': ('bf16', 2, 16)}[mm.group('kind')]\n", 1)),
        ("the oracle's wgmma over BF16 at K 8",
         sub(ORACLE, "            depth = {'tf32': 8, 'bf16': 16}.get(wg.atype)\n",
             "            depth = {'tf32': 8, 'bf16': 8}.get(wg.atype)\n", 1)),
        ("BF16's transposes not read",
         sub(ORACLE, "    if len(fields) != 6 + len(trans) or fields[4:] != ['1', '1'] + trans:\n",
             "    if len(fields) != 6 + len(trans) or fields[4:6] != ['1', '1']:\n", 1)),
        ("the split's remainder not carried",
         sub(ORACLE, '        x = _to_float32(x - _bf16_bits(h))\n', '        x = _to_float32(x)\n', 1)),
        ('BF16 rounded with its ties away',
         sub(ORACLE, '    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF\n',
             '    return ((bits + 0x8000) >> 16) & 0xFFFF\n', 1)),
        ("the split's first value in the high half",
         sub(ORACLE, '                self.env[sb.group(name)] = low | high << 16\n',
             '                self.env[sb.group(name)] = high | low << 16\n', 1)),
        ("an engine's accumulation model never asked",
         sub(ORACLE, '    model = ACCUMULATION.get(engine)\n', '    model = None\n', 1)),
        ("the model's accumulator dropped",
         sub(ORACLE, '    start = np.zeros(len(products)) if current is None else np.asarray(\n',
             '    start = np.zeros(len(products)) if True else np.asarray(\n', 1)),
    ]),
    # `splitFloatBF16x3` and `packBF16x2` in `cuda.h`, run on a local GPU of
    # sm_80 or newer (the harness's `target`: found, or handed in by
    # `TF_TEST_TARGETS_JSON`) both ways -- `cvt.rn.bf16x2.f32`, and the
    # integer rounding of sm_75's PTX -- against the oracle's split.  Without
    # such a GPU none is caught.
    'bfsplit': ('tests/test_tcgen05.py -k split', [
        ("cvt's sources in the order the halves are",
         sub(CUDA_H, '  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(word) : "f"(second), "f"(first));\n',
             '  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(word) : "f"(first), "f"(second));\n', 1)),
        ("the integer rounding's halves swapped",
         sub(CUDA_H, '  return half(first) | (half(second) << 16);\n', '  return half(second) | (half(first) << 16);\n', 1)),
        ("the integer rounding's ties away",
         sub(CUDA_H, '    return ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) & 0xFFFFu;\n',
             '    return ((bits + 0x8000u) >> 16) & 0xFFFFu;\n', 1)),
        ("the second value's remainder off the first's term",
         sub(CUDA_H, '  const float s1 = second - __uint_as_float(hi & 0xFFFF0000u);\n',
             '  const float s1 = second - __uint_as_float(hi << 16);\n', 1)),
        ('the last term with the middle one left in',
         sub(CUDA_H, '  lo = packBF16x2(r1 - __uint_as_float(mid << 16),\n', '  lo = packBF16x2(r1,\n', 1)),
    ]),
    # The high-order tile in 6xBF16 (`Options.matrix_split`, step 7): the
    # split's constants and option, the plan -- its stages, products, tensor
    # memory, rings and chunks of I -- the prepared table of words, A's split
    # and stores on both engines, the descriptors over words, the oracle's
    # reading of them and of the table, the kernel's notes.
    'bftile': ('tests/test_hiorder_tile.py tests/test_tcgen05.py '
               'tests/test_accuracy.py -k 6xbf16 -n 8', [
        ("6xBF16's block of K 3xTF32's eight rows",
         sub(ME_GROUP, "SPLIT_ROWS = {'3xtf32': 8, '6xbf16': 16, BF16X6_2: 16, BF16X6_BLOCK: 16}\n",
             "SPLIT_ROWS = {'3xtf32': 8, '6xbf16': 8, BF16X6_2: 16, BF16X6_BLOCK: 16}\n", 1)),
        ('a BF16 term four bytes',
         sub(ME_GROUP, '        return SPLIT_BYTES[self.form] if self.split else 4\n',
             '        return 4\n', 1)),
        ('the split 6xBF16 by default',
         sub(OPTIONS, "declare('matrix_split',\n        default='3xtf32',\n",
             "declare('matrix_split',\n        default='6xbf16',\n", 1)),
        ("auto taken for a split of its own",
         sub(ME_GROUP, "    if asked == 'auto':\n        return False\n    getter = ",
             '    getter = ', 1)),
        ("6xBF16's B multiplied by 3xTF32's plan",
         sub(ME_GROUP, "    if stage.split and stage.form != '3xtf32':\n        return BF16X6_PLAN\n",
             '', 1)),
        ('one slot of D before two of A in 6xBF16',
         sub(ME_GROUP, "        tries = ((2, STAR_SLOTS['tcgen05']), (2, 2),\n"
                       "                 (1, STAR_SLOTS['tcgen05']), (1, 2))\n",
             "        tries = ((2, STAR_SLOTS['tcgen05']), (1, STAR_SLOTS['tcgen05']),\n"
             "                 (1, 2))\n", 1)),
        ("tensor memory's slots of A 3xTF32's two parts",
         sub(ME_SECTION, '        slot = parts * PART_UNITS * len(step.products)\n',
             '        slot = 2 * PART_UNITS * len(step.products)\n', 1)),
        ("B's ring in 6xBF16 on tcgen05 down to two slots",
         sub(ME_GROUP, "    last = 0 if split != '3xtf32' and engine == 'tcgen05' else 1\n",
             '    last = 1\n', 1)),
        ("I's chunks of eight rows in 6xBF16",
         sub(ME_GROUP, '    chunk = _round(input_chunk(probe, context), SPLIT_ROWS[split])\n',
             '    chunk = input_chunk(probe, context)\n', 1)),
        ("B's chunks of eight rows in 6xBF16",
         sub(ME_GROUP, '        block = SPLIT_ROWS[stages[0].form]\n',
             '        block = STAR_ROWS\n', 1)),
        ("a chunk counted in BF16 terms, not words",
         sub(ME_GROUP, '                  else stages[piece[0]].width) * stages[piece[0]].size // 4\n',
             '                  else stages[piece[0]].width)\n', 1)),
        ("wgmma's slots of A counted as 3xTF32's",
         sub(ME_GROUP, '        parts = _step_stages(section, step)[0].parts\n'
                       '        total += (groups',
             '        parts = 2\n'
             '        total += (groups', 1)),
        ("B's table laid out as TF32's",
         sub(ME_GROUP, '                         forms.canonical_k_major(rows, hi - lo, stage.size))\n',
             '                         forms.canonical_k_major(rows, hi - lo))\n', 1)),
        ("B's terms paired the higher K in the low half",
         sub(ME_GROUP, '            laid = (laid[0::2].astype(np.uint32)\n'
                       '                    | (laid[1::2].astype(np.uint32) << 16))\n',
             '            laid = (laid[1::2].astype(np.uint32)\n'
             '                    | (laid[0::2].astype(np.uint32) << 16))\n', 1)),
        ("6xBF16's table of floats",
         sub(ME_GROUP, "    if _step_stages(section, step)[0].form != '3xtf32':\n        return Datatype.U32\n",
             '', 1)),
        ("A's pairs the higher K first",
         sub(Path('src/tensorforge/backend/instructions/compute/primitives/nvidia.py'),
             '            for first, second in zip(variables[0::2], variables[1::2])]\n',
             '            for first, second in zip(variables[1::2], variables[0::2])]\n', 1)),
        ("the fold's blocks 3xTF32's eight rows",
         sub(ME_SECTION, "        _, _, self.k = matrix_shape('tcgen05', 100, self.form)\n",
             "        _, _, self.k = matrix_shape('tcgen05', 100)\n", 1)),
        ("every BF16 term of A into the first part's columns",
         sub(ME_SECTION, '            b.tmem_st(tmem, self.column(at, p, part),\n',
             '            b.tmem_st(tmem, self.column(at, p, 0),\n', 1)),
        ("a product's A in tensor memory two parts behind the one before",
         sub(ME_SECTION, '        offset = self.parts * self.part_columns * p + self.part_columns * part\n',
             '        offset = 2 * self.part_columns * p + self.part_columns * part\n', 1)),
        ("the group loop's products' A two parts apart",
         sub(ME_SECTION, '            a_offset = stage.parts * PART_UNITS * p + PART_UNITS * ia\n'
                         '            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,\n',
             '            a_offset = 2 * PART_UNITS * p + PART_UNITS * ia\n'
             '            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,\n', 1)),
        ("a piece's parts a float a cell apart",
         sub(ME_SECTION, '        half = self.rows * self.width * size // 4\n',
             '        half = self.rows * self.width\n', 1)),
        ("wgmma's thread's second quad of K its first",
         sub(ME_SECTION, "                    'k'), live, chunk) for r0 in (0, 4)]\n",
             "                    'k'), live, chunk) for r0 in (0, 0)]\n", 1)),
        ("wgmma's products' parts of A two apart",
         sub(ME_SECTION, "                                       at + (parts * p + part) * half, 'as'),\n",
             "                                       at + (2 * p + part) * half, 'as'),\n", 1)),
        ("the group loop's thread's first quad of K its second",
         sub(ME_SECTION, '                     for r0 in (0, 4)]\n',
             '                     for r0 in (4, 4)]\n', 1)),
        ("BF16's descriptors over words refused",
         sub(BUILD, '        words = desc.elem is Datatype.BF16 and elem.size() == 4\n',
             '        words = False\n', 1)),
        ('the oracle reading words as BF16 elements',
         sub(ORACLE, "        unit = 4 if element == 'bf16' and first.unit == 4 else size\n",
             '        unit = size\n', 1)),
        ("a table's unsigned words not read",
         sub(ORACLE, "        return int(text.rstrip('uU'))\n", '        return int(text)\n', 1)),
        ('the kernel silent on the split',
         sub(ME_GROUP, '    return notes + split_notes(section, context)\n', '    return notes\n', 1)),
        ('the split not named for what asked for the class',
         sub(GEN, "'tensor_cores', 'matrix_tf32_operands', 'matrix_split',\n",
             "'tensor_cores', 'matrix_tf32_operands',\n", 1)),
        ("the kernel's word on tcgen05's named 6xBF16 sums the rows past's",
         sub(ME_GROUP, "    if sums_spill_inline(section):\n"
                       "        return (f'; its sums named: a block of {block_rows(section)} rows '\n"
                       "                f'of K, which inline spills (`matrix_star_sums` `auto`)')\n", "", 1)),
    ]),
    # The high-order tile in 6xBF16 of two accumulators (`6xbf16/2`, step 8):
    # its restart, plan, tensor memory and registers; tcgen05's D big beside
    # D, its ring between the mma warp and the epilogue, the drains, zeroing
    # and meeting; wgmma's D big and total in registers, drained behind the
    # wait and met at a pass's end; the refusals; the accuracy at physical
    # magnitudes on the host and on the oracle.
    'bf2tile': ('tests/test_hiorder_tile.py tests/test_split_accuracy.py '
                '-k two_accumulators -n 8', [
        ("the restart the options ask for ignored",
         sub(ME_GROUP, "    return SPLIT_RESTART if asked == 'auto' else int(asked)\n",
             '    return SPLIT_RESTART\n', 1)),
        ("a stage's plan never restarted",
         sub(ME_GROUP, '        return bf16x6_2_plan(stage.restart)\n',
             '        return bf16x6_2_plan(0)\n', 1)),
        ("D big's columns not counted in tensor memory",
         sub(ME_GROUP, '            if (dslots + 1) * tile_n + aslots * slot <= budget:\n',
             '            if dslots * tile_n + aslots * slot <= budget:\n', 1)),
        ("the passes over N counting one set of registers",
         sub(ME_GROUP, '    return max(-(-sets * n // (2 * TILE_ACCUMULATORS)), -(-n // ASYNC_N),\n',
             '    return max(-(-n // (2 * TILE_ACCUMULATORS)), -(-n // ASYNC_N),\n', 1)),
        ("D big's ring without its mbarriers in shared memory",
         sub(ME_GROUP, '        operators += 2 * (section.tile.dslots + drained) * 8 // size\n',
             '        operators += 2 * section.tile.dslots * 8 // size\n', 1)),
        ("a reduction a cell asked for taken under 6xbf16/2",
         sub(ME_GROUP, "        if output_asked(context) == 'red':\n", '        if False:\n', 1)),
        ("D big over D's first slot",
         sub(ME_SECTION, '    return -(-(step.rows[1] - step.rows[0]) // n_) * n_ * tile.dslots\n',
             '    return 0\n', 1)),
        ("A's ring over D big",
         sub(ME_SECTION, '            big = n if _big_column(section, step) is not None else 0\n',
             '            big = 0\n', 1)),
        ("a period's leading products written fresh",
         sub(ME_SECTION, '                              enable_input_d=1,\n',
             '                              enable_input_d=0,\n', 1)),
        ("the group loop's leading products into D",
         sub(ME_SECTION, '                      d_column=column, term=(ia, ib), plan=plan,\n',
             '                      d_column=span, term=(ia, ib), plan=plan,\n', 1)),
        ("one period a trip on tcgen05",
         sub(ME_SECTION, '        self.periods = (-(-self.blocks // self.restart) if self.restart\n',
             '        self.periods = (1 if self.restart\n', 1)),
        ("D big's ring's rounds the trips alone",
         sub(ME_SECTION, "            b, 'mul', trips, self.periods, 'tb'), k, 'tb'), 2, hint='tbp')\n",
             "            b, 'mul', trips, 1, 'tb'), k, 'tb'), 2, hint='tbp')\n", 1)),
        ("D big not zeroed behind a drain",
         sub(ME_SECTION, '        b.tmem_st(trip.tmem, fold.big + c0, [zero] * count)\n', '', 1)),
        ("a trip's first drain added to the box",
         sub(ME_SECTION, '            if k:\n', '            if True:\n', 1)),
        ("the drains' total left out of the meeting",
         sub(ME_SECTION, "                        lead = b.op('add', trip.fp, b.extract(\n"
                         "                            total, i, hint='tt'), lead, hint='tt')\n",
             "                        lead = lead\n", 1)),
        ("a drain's total read and written back a vector at a time",
         sub(ME_SECTION, 'DRAIN_GROUP = 8\n', 'DRAIN_GROUP = 1\n', 1)),
        ("the meeting's total read and written back a vector at a time",
         sub(ME_SECTION, 'MEET_GROUP = 4\n', 'MEET_GROUP = 1\n', 1)),
        ("a drain's group of totals read where its first vector is",
         sub(ME_SECTION, "                totals = [b.load(box, where, type_=vector, align=16,\n",
             "                totals = [b.load(box, wheres[0], type_=vector, align=16,\n", 1)),
        ("the meeting's group of sums written where the group's last ones go",
         sub(ME_SECTION, '            for cell, where, total in zip(group, wheres, totals):\n'
                         '                values = []\n',
             '            for cell, where, total in zip(group, wheres[::-1], totals):\n'
             '                values = []\n', 1, within='_tile_output')),
        ("wgmma's D big drained over its total",
         sub(ME_SECTION, '            b.accumulate(total, acc)\n',
             '            b.assign(total, acc)\n', 1)),
        ("wgmma's D big not zeroed behind a drain",
         sub(ME_SECTION, '            b.accumulate(total, acc)\n'
                         '            b.assign(acc, b.const(0.0, fp))\n',
             '            b.accumulate(total, acc)\n', 1)),
        ("wgmma's partials met without the total",
         sub(ME_SECTION, '            b.accumulate(total, lead)\n'
                         '            b.accumulate(acc, total)\n',
             '            b.accumulate(acc, lead)\n', 1)),
        ("wgmma's drains a sum of the registers as values, the first drain's for every one",
         sub(ME_SECTION, '            b.accumulate(total, acc)\n',
             "            b.assign(total, b.op('add', fp, total, acc, hint='ct'))\n", 1)),
        ("wgmma's meetings a sum of the registers as values, the first pass's for every one",
         sub(ME_SECTION, '            b.accumulate(total, lead)\n'
                         '            b.accumulate(acc, total)\n',
             "            b.assign(acc, b.op('add', fp, b.op('add', fp, total, lead, hint='ct'),\n"
             "                                acc, hint='c'))\n", 1)),
        # The oracle refuses a read of a register a wgmma in flight writes
        # (`kernel_eval._InFlight`); CUDA 12.4's ptxas builds the kernel and
        # says nothing, so the build test cannot see it.
        ("wgmma's written-out pass's last products left in flight ahead of D's read",
         sub(ME_SECTION, "            # The pass's every product retired: its D whole.\n"
                         "            flight = _wgmma_retire(b, flight, 0, accs)\n",
             "            # The pass's every product retired: its D whole.\n"
             "            flight = _wgmma_retire(b, flight, 1, accs)\n", 1)),
    ]),
    # The high-order tile in 6xBF16 of one accumulator a block
    # (`6xbf16/block`, step 11a): its plan and class, issued term by term over
    # the members; tcgen05's D in two halves of N, a slot of the drains' ring
    # each, a part's first product writing it from nothing, the drains of
    # each block's span and the meeting the last drain.
    'bfblock': ('tests/test_hiorder_tile.py tests/test_split_accuracy.py '
                'tests/test_accuracy.py -k accumulator_a_block -n 8', [
        ("the products member by member",
         sub(ME_SECTION, '                fresh = True\n'
                         '                for ia, ib in plan.products:\n'
                         '                    for p, stage in enumerate(ring.stages):\n',
             '                fresh = True\n'
             '                for p, stage in enumerate(ring.stages):\n'
             '                    for ia, ib in plan.products:\n', 1)),
        # The line alone is `_Fold.issue`'s first, the blocks written out,
        # which no block split takes: the call's line before makes it ours.
        ("a block's first product into a part adding to the block before's",
         sub(ME_SECTION, '                        b.tcgen05(width, tmem, bs[p][ib], tmem, issue=issue,\n'
                         '                                  enable_input_d=0 if fresh else 1,\n',
             '                        b.tcgen05(width, tmem, bs[p][ib], tmem, issue=issue,\n'
             '                                  enable_input_d=1,\n', 1)),
        ("the first block's drain dropped from the total",
         sub(ME_SECTION, '    held = {shift + c for c0, c1 in fold.spans[:k]\n',
             '    held = {shift + c for c0, c1 in fold.spans[1:k]\n', 1)),
        ("a half's products waiting on the other half's slot",
         sub(ME_SECTION, '            b.ring_acquire(fold.tb, slot, parity, form=_wait_form(trip))\n',
             '            b.ring_acquire(fold.tb, 0, parity, form=_wait_form(trip))\n', 1)),
        ("a drain's slot given back ahead of its loads",
         subs(ME_SECTION,
              ('        loaded = {}\n        for r, (c0, c1) in enumerate(spans):\n',
               '        loaded = {}\n        if spans:\n            give_back(half)\n'
               '        for r, (c0, c1) in enumerate(spans):\n'),
              ('                if c >= c1 and r == len(spans) - 1:\n'
               '                    give_back(half)\n', ''))),
        ("a drain reading all of D, the columns other blocks wrote too",
         sub(ME_SECTION, '    first, last = fold.spans[k]\n', '    first, last = 0, end\n', 1)),
        ("the drains' total left out of a cell",
         sub(ME_SECTION, "                    old = (b.extract(total, i, hint='tt')\n"
                         "                           if cell + i in held else None)\n",
             '                    old = None\n', 1)),
        ("the tile's restart 2",
         sub(ME_GROUP, '    if split == BF16X6_BLOCK:\n        return 1\n',
             '    if split == BF16X6_BLOCK:\n        return 2\n', 1)),
        ("the plan restarted every two blocks",
         sub(TERMS, "                    (0,) * len(products), Epilogue.NONE, Datatype.F32, (1,),\n",
             "                    (0,) * len(products), Epilogue.NONE, Datatype.F32, (2,),\n", 1)),
        ("a half of N past the instruction's sixteen columns",
         sub(ME_GROUP, '        half = -(-tile_n // 32) * 16\n', '        half = tile_n // 2\n', 1)),
    ]),
    # The stacked emulated table (`stacked.EMULATED_TILES`): the 32-wide
    # tiles' own M order of D, gfx950's two quads a lane, their `__bf16`
    # vectors, the asked tile, the padded ninth column.
    'bf16tiles': ('tests/test_amd_stacked.py -k tile', [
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
    # The host oracle's arms of an `if` as coroutines that hand over at a
    # pending ring wait (`kernel_eval.Lockstep._arms`, `COROUTINE_ARMS`).
    'oraclearms': ('tests/test_oracle_roles.py tests/test_mbarrier_ring.py', [
        ('a pending ring wait not seen',
         sub(ORACLE, "        return state['phases'] % 2 == int(self.ev(m.group('parity'))) & 1\n",
             '        return False\n', 1)),
        ("a pending wait's parity the other way round",
         sub(ORACLE, "        return state['phases'] % 2 == int(self.ev(m.group('parity'))) & 1\n",
             "        return state['phases'] % 2 != int(self.ev(m.group('parity'))) & 1\n", 1)),
        ('the arms of an if whole one after the other',
         sub(ORACLE, '                if COROUTINE_ARMS and len(arms) == 2 and taken and other:\n',
             '                if False:\n', 1)),
        ('arms left waiting where none went on',
         sub(ORACLE, '            if running and self.steps == before:\n'
                     '                yield waits[id(running[0])]\n',
             '            if running and self.steps == before:\n'
             '                break\n', 1)),
    ]),
    # The lanes form's slot form (`multi_element_fma` `slots`,
    # `element_group.SlotMapping`, `plan_exchange`, `slots_plan`,
    # `multi_element._SlotTrip`, the loop's lane map): its plan, its
    # exchange, the lane's coefficients, the column's write-back, the
    # binding of a lane's element.
    'slots': ('tests/test_slot_mapping.py tests/test_batch_parts.py '
              'tests/test_nodal_predictor.py::test_the_branch_s_predictor_is_a_chained_section -n 8', [
        ('the exchange taking its needs unrotated',
         sub(ME_GROUP, '                       key=lambda x: ((x - quantity) % quantities, x))\n',
             '                       key=lambda x: x)\n', 1)),
        ("a shuffle reading the first element's lane",
         sub(ME_GROUP, '            sources[k][lane] = mapping.place(element, x)[0]\n',
             '            sources[k][lane] = mapping.place(0, x)[0]\n', 1)),
        ('a shuffle fewer than a lane needs',
         sub(ME_GROUP, '    count = max((len(n) for n in needs.values()), default=0)\n',
             '    count = max((len(n) for n in needs.values()), default=1) - 1\n', 1)),
        ("a sparse operand's cell taken as stored",
         sub(ME_GROUP, '    return tensor.is_dense() or bool(tensor.spp.is_nz((row, col)))\n',
             '    return True\n', 1)),
        ('a lane needing its own column from another',
         sub(ME_GROUP, '                    if k != col and _possible(p.second.tensor, k, col):\n',
             '                    if _possible(p.second.tensor, k, col):\n', 1)),
        ("a product's own term left out",
         sub(ME_GROUP, '        terms.append(-1)\n', '        pass\n', 1)),
        ('every shuffle taken to bring every lane something',
         sub(ME_GROUP, '        return all(self.received[shuffle][lane] >= 0\n',
             '        return True or all(self.received[shuffle][lane] >= 0\n', 1)),
        ('the slot form taken on SYCL',
         sub(ME_GROUP, "SLOT_TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'))\n",
             "SLOT_TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'), ('oneapi', 'intel'))\n", 1)),
        ('the slot form refused on HIP',
         sub(ME_GROUP, "SLOT_TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'))\n",
             "SLOT_TARGETS = (('cuda', 'nvidia'),)\n", 1)),
        ('the lead over a warp of 32 on a wave of 64',
         sub(ME_GROUP, '    return lane_elements(context)\n\n\ndef slot_rows(',
             '    return 32\n\n\ndef slot_rows(', 1)),
        ("the shuffle over 32 lanes whatever the lead's warp",
         sub(ME_SECTION, "                    'shfl', {'width': self.mapping.width},\n",
             "                    'shfl', {'width': 32},\n", 1)),
        ('the slot form taking o8 on AMD',
         sub(ME_GROUP, "SLOT_ROWS: Dict[str, int] = {'amd': 56}\n", 'SLOT_ROWS: Dict[str, int] = {}\n', 1)),
        ('the row bound taken on every vendor',
         sub(ME_GROUP, '    return SLOT_ROWS.get(getattr(context.target.hw, \'vendor\', None))\n',
             '    return 56\n', 1)),
        ('the row bound asked for ignored',
         sub(ME_GROUP, "    if asked != 'auto':\n        return int(asked) or None\n",
             "    if False:\n        return int(asked) or None\n", 1)),
        ('a chained section planned whole',
         sub(ME_GROUP, '    if section.chained:\n        return _chained_slots(section, context)\n',
             '    if False:\n        return _chained_slots(section, context)\n', 1)),
        ("a phase's copies left out",
         sub(ME_SECTION, '        trip.fused = tuple(phase.scales)\n        _slots(trip)\n',
             '        trip.fused = ()\n        _slots(trip)\n', 1)),
        ("a held output's copy reading the phase's sums alone",
         sub(ME_SECTION, '    trip.acc = values\n', '    pass\n', 1)),
        ('copies alone computed as a column',
         sub(ME_SECTION, '    if trip.computes:\n        _slot_column(trip)\n',
             '    if True:\n        _slot_column(trip)\n', 1)),
        ('an intermediate mixed in slots',
         sub(ME_GROUP, '                if mixed.is_tmp:\n', '                if False:\n', 1)),
        ("the table read by the slots",
         sub(ME_GROUP, "    if lane_values(context) == 'table':\n", '    if False:\n', 1)),
        ("the slot form's warps one a block",
         sub(ME_GROUP, "            # The slot form's: a warp is a group of its own elements.\n"
                       "            return self.units\n",
             '            return 1\n', 1)),
        ("the slot form's warp as wide as its group",
         sub(ME_GROUP, '            return self.lanes.mapping.width\n',
             '            return self.elements\n', 1)),
        ("a lane's coefficients all at its own quantity",
         sub(ME_SECTION, "                row = _index(b, 'add', got, self.origin, 'g')\n",
             '                row = self.column\n', 1)),
        ('a shuffle reading the lane itself',
         sub(ME_SECTION, "                    self.brought(tensor, row, -1), self.source(term),\n",
             "                    self.brought(tensor, row, -1), self.lane,\n", 1)),
        ('the zero where a lane receives nothing the other way round',
         sub(ME_SECTION, "                    valid = b.op('ne', BOOL, source, self.lane, hint='v')\n",
             "                    valid = b.op('eq', BOOL, source, self.lane, hint='v')\n", 1)),
        ("a row's accumulations inlined into the write",
         sub(ME_SECTION, '        self.fma_attrs = tuple(dict(self.fma_attrs, no_inline=True).items())\n',
             '        self.fma_attrs = self.fma_attrs\n', 1)),
        ('the sums started at the output read ahead of the walk',
         sub(ME_SECTION, '    trip.acc = {(i, 0): None for i in write}\n',
             '    trip.acc = {(i, 0): trip.own(tensor, i, trip.col) for i in write}\n', 1)),
        ('a tile the column writes in part written row by row',
         sub(ME_SECTION, '            kept |= {r for r in range(first, first + trip.width)\n'
                         '                     if r not in write}\n',
             '            kept |= set()\n', 1)),
        ('the idle lanes holding an element',
         sub(BATCHLOOP, "            cond = f'{lexic.thread_idx_x} < {elements * lanes} && {cond}'\n",
             '            cond = cond\n', 1)),
        ("every warp the block's first elements",
         sub(BATCHLOOP, "            writer(f'const auto {self._lane()} = {elements} * '\n"
                        "                   f'{lexic.thread_idx_y} + {lexic.thread_idx_x} / {lanes};')\n",
             "            writer(f'const auto {self._lane()} = '\n"
             "                   f'{lexic.thread_idx_x} / {lanes};')\n", 1)),
        ('the loop without its lane map',
         sub(GEN, '                         lane_map=self._lane_map())\n',
             '                         lane_map=None)\n', 1)),
        ('a description the slot form takes reassociated',
         sub(GEN, "      if element_group.fma_form(context) not in ('lanes', 'slots'):\n",
             "      if element_group.fma_form(context) != 'lanes':\n", 1)),
        ("the slot form's register caps not tried",
         sub(TUNING, '    if _slot_form(descrs, context):\n', '    if False:\n', 1)),
        ("the slot form's caps short of the one that binds",
         sub(TUNING, 'SLOT_MIN_BLOCKS = (1, 2, 3)\n', 'SLOT_MIN_BLOCKS = (1, 2)\n', 1)),
        # The dense exchange as broadcasts (`element_group.BROADCASTS`): the
        # planner's rule, the own term, the computed source, the coefficient's
        # row.
        ('the dense exchange planned by needs',
         sub(ME_GROUP, '    if BROADCASTS and quantities > 1 and all(\n',
             '    if False and quantities > 1 and all(\n', 1)),
        ('every exchange planned as broadcasts',
         sub(ME_GROUP, '            len(needs.get(lane, ())) == quantities - 1\n',
             '            True\n', 1)),
        ('a broadcast keeping its own term',
         sub(ME_GROUP, '    if not exchange.broadcast and any(\n', '    if any(\n', 1)),
        ('a broadcast reading the lane after',
         sub(ME_SECTION, "            self.sources[shuffle] = _index(self.builder, 'add', self.first,\n"
                         "                                           shuffle, 'src')\n",
             "            self.sources[shuffle] = _index(self.builder, 'add', self.first,\n"
             "                                           shuffle + 1, 'src')\n", 1)),
        ("a broadcast's coefficient at the lane's own quantity",
         sub(ME_SECTION, '                row = term + self.origin\n', '                row = self.column\n', 1)),
        ('a broadcast read from a table of source lanes',
         sub(ME_SECTION, '        if shuffle not in self.sources and self.exchange.broadcast:\n',
             '        if False:\n', 1)),
        # Where the output is read (`Options.slot_output_read`) and the grid
        # that covers the batch in one round (`Options.one_round_grid`).
        ('the output read behind the walk with nothing around it',
         subs(ME_SECTION, ('    old = {} if masked else read()\n', '    old = {}\n'),
              ('    values = added(old)\n', '    values = added(read())\n'))),
        ('the masked block never taken',
         sub(ME_SECTION, "    masked = (slot_read(trip.section, trip.context) == 'masked'\n",
             "    masked = (False and slot_read(trip.section, trip.context) == 'masked'\n", 1)),
        ("the masked block's stores guarded again",
         sub(ME_SECTION, '            _write(trip, tensor, rows, added(read()), masked=False)\n',
             '            _write(trip, tensor, rows, added(read()))\n', 1)),
        ("a phase whose copies read its column masked",
         sub(ME_SECTION, '              and trip.mask is not None and not trip.fused)\n',
             '              and trip.mask is not None)\n', 1)),
        ('the masked block reading the output twice',
         sub(ME_SECTION, '            _write(trip, tensor, rows, added(read()), masked=False)\n',
             '            _write(trip, tensor, rows, added({i: b.op(\'add\', fp, v, v) for i, v in read().items()}), masked=False)\n', 1)),
        ('one round asked and the occupancy grid taken',
         sub(GEN, '                    and not self._grid_one_round()))\n', '                    ))\n', 1)),
        ('one round asked together with a resident grid',
         sub(GEN, '    if options.one_round_grid is True and options.resident_grid > 0:\n',
             '    if False:\n', 1)),
        ('one round under `auto` refusing a resident grid',
         sub(GEN, '    if options.one_round_grid is True and options.resident_grid > 0:\n',
             '    if options.one_round_grid and options.resident_grid > 0:\n', 1)),
        ("one round's launch said to loop",
         sub(GEN, '            self._grid_one_round()\n            and self._context.get_user_options().resident_grid <= 0\n',
             '            False\n            and self._context.get_user_options().resident_grid <= 0\n', 1)),
        # `multi_element=auto` on NVIDIA (`element_group.AUTO_SLOTS`,
        # `FORM_CHOICES`), the slot form's defaults (`slot_read`,
        # `slot_one_round`) and its knobs (`tuning.SLOT_OUTPUT_READS`).
        ('`auto` not taking the slot form on NVIDIA',
         sub(ME_GROUP, '    if (context.target.backend, vendor) in AUTO_SLOT_TARGETS:\n'
                       '        if section.dtype not in AUTO_SLOTS.get(vendor, ()):\n',
             '    if False:\n'
             '        if section.dtype not in AUTO_SLOTS.get(vendor, ()):\n', 1)),
        ("`auto`'s table read on HIP",
         sub(ME_GROUP, "AUTO_SLOT_TARGETS = (('cuda', 'nvidia'),)\n",
             "AUTO_SLOT_TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'))\n", 1)),
        ('`auto` taking no F64 on NVIDIA',
         sub(ME_GROUP, "    'nvidia': (Datatype.F32, Datatype.F64)}\n", "    'nvidia': (Datatype.F32,)}\n", 1)),
        ('`auto` taking the slot form where another form is asked for',
         sub(ME_GROUP, "        if asked not in ('auto', 'slots'):\n", '        if False:\n', 1)),
        ('a measured loss not declined',
         sub(ME_GROUP, '        if decline is not None:\n            return None, decline.why\n',
             '        if False:\n            return None, decline.why\n', 1)),
        ("one target's decline on every target",
         sub(ME_GROUP, '                and (entry.archs is None\n', '                and (True\n', 1)),
        ('a decline at every element type',
         sub(ME_GROUP, '        if (entry.signature == signature and section.dtype in entry.dtypes\n',
             '        if (entry.signature == signature\n', 1, within='form_choice')),
        ("the stars' storage left out of the signature",
         sub(ME_GROUP, '            kinds.count(Kind.OPERATOR), Cones(section).rows[1], bool(sparse))\n',
             '            kinds.count(Kind.OPERATOR), Cones(section).rows[1], False)\n', 1)),
        ('a held F32 section read masked',
         sub(ME_GROUP, "        return 'masked' if section.dtype is Datatype.F64 else 'ahead'\n",
             "        return 'masked'\n", 1)),
        ("GH200's short outputs read masked",
         sub(ME_GROUP, "    if _gh200_rules(context) and not long:\n        return 'ahead'\n",
             "    if False:\n        return 'ahead'\n", 1)),
        ('every target reading short outputs ahead',
         sub(ME_GROUP, "    if _gh200_rules(context) and not long:\n        return 'ahead'\n",
             "    if not long:\n        return 'ahead'\n", 1)),
        ('GH200\'s rules on every target',
         sub(ME_GROUP, '    return any(arch.startswith(a) for a in SLOT_GH200_RULES)\n', '    return True\n', 1)),
        ('a section holding columns not seen',
         sub(ME_GROUP, '    held = any((cones.source(p) is not None\n', '    held = False and any((cones.source(p) is not None\n', 1)),
        ('the placement asked for not taken',
         sub(ME_GROUP, "    asked = context.get_user_options().slot_output_read\n    if asked != 'auto':\n        return asked\n",
             "    asked = context.get_user_options().slot_output_read\n    if False:\n        return asked\n", 1)),
        ("the slot form's grid by occupancy unless asked",
         sub(ME_GROUP, '    if _gh200_rules(context):\n        return True\n    held, long = _slot_shape(group.section)\n'
                       '    return held or long\n',
             '    return False\n', 1)),
        ("GB200's grid in one round everywhere",
         sub(ME_GROUP, '    return held or long\n', '    return True\n', 1)),
        ("GH200's grid by GB200's rule",
         sub(ME_GROUP, '    if _gh200_rules(context):\n        return True\n', '    if False:\n        return True\n', 1)),
        ('a kernel without the slot form taken for one round',
         sub(ME_GROUP, '    if group is None or group.lanes is None or group.lanes.mapping is None:\n        return False\n',
             '    if group is None:\n        return False\n', 1)),
        ("the slot form's placements not tried",
         sub(TUNING, "        knobs.append(Knob('slot_output_read', lambda c: SLOT_OUTPUT_READS))\n", '', 1)),
        ("the slot form's grids not tried",
         sub(TUNING, "        knobs.append(Knob('one_round_grid', lambda c: (False, True)))\n", '', 1)),
    ]),
    # --- warp roles (tensorforge-roles) ------------------------------------- #
    # A block in N roles (`pir.roles`, `IRBuilder.split_roles`): the chain of
    # links, each role's barrier id, the verifier's and the placement's
    # reading of the chain, and the roles' register budgets.
    'roles': ('tests/test_roles.py '
              'tests/test_element_producer.py::test_the_producers_registers_go_to_the_element_warps '
              'tests/test_element_producer.py::test_the_moves_stay_in_the_blocks_registers '
              'tests/test_element_producer.py::test_the_kernel_moves_the_registers_once '
              'tests/test_mbarrier_ring.py -n 6', [
        ("a role's id stepping past its range's first warp",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             "        steps = ''.join(f' + ({self.warp} >= {lo})' for lo in self.starts)\n",
             "        steps = ''.join(f' + ({self.warp} > {lo})' for lo in self.starts)\n", 1)),
        ("a middle role's condition its range's start alone",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             "        return b.op('and', BOOL, b.op('ge', BOOL, warp, lo, hint=role.name),\n",
             "        return b.op('ge', BOOL, warp, lo, hint=role.name)\n"
             "        return b.op('and', BOOL, b.op('ge', BOOL, warp, lo, hint=role.name),\n", 1)),
        ("every link of the chain carrying the whole split",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             "                    movable=False, attrs=(('roles', tuple(roles[k:])),))\n",
             "                    movable=False, attrs=(('roles', tuple(roles)),))\n", 1)),
        ("a chain a statement broke let through",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '    if (len(rest) != 1 or not is_split(rest[0])\n',
             '    if False and (len(rest) != 1 or not is_split(rest[0])\n', 1)),
        ("a region built with the next role current",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '        b._roles.append(split.roles[i])\n',
             '        b._roles.append(split.roles[(i + 1) % len(split.roles)])\n', 1)),
        ("the moves past the block's pool let through",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '    if held > entry * split.warps * wave:\n',
             '    if False:\n', 1)),
        ("a moving role of no whole warpgroups let through",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '        if count != entry and (lo % WARPGROUP_WARPS\n',
             '        if False and (lo % WARPGROUP_WARPS\n', 1)),
        ("the takers' share of the SM's registers, not the block's",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '    gained = (entry * total - given) // sum(t for _, t in takers) // 8 * 8\n',
             '    gained = (registers - given) // sum(t for _, t in takers) // 8 * 8\n', 1)),
        ("the registers raised before the block met",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '    b.barrier(Participants.BLOCK)\n    for role in split.roles:\n',
             '    for role in split.roles:\n', 1)),
        ("the conditions of every role but the first",
         sub(BUILD, '                 for role in split.roles[:-1]]\n',
             '                 for role in split.roles[1:]]\n', 1)),
        ("another role's barrier in a role let through",
         sub(PASSES, '            elif (obj.ident, obj.threads) != (role.ident, role.threads):\n',
             '            elif False:\n', 1)),
        ("the verifier reading no chain's shape",
         sub(PASSES, '                why = role_split.chain_refusal(s)\n',
             '                why = None\n', 1)),
        ("a later link's roles reached at its condition's level",
         sub(PASSES, '                inner_role = reachable_at if role_level is None \\\n'
                     '                    else role_level\n',
             '                inner_role = reachable_at\n', 1)),
        ("every role's hazards met on the first role's barrier",
         sub(BARRIERS, '            def make(block, role=role):\n',
             '            def make(block, role=s.attr(\'roles\')[0]):\n', 1)),
        ("the accesses across the roles of the first role's writes alone",
         sub(BARRIERS, '        for i, (_, writes_a) in enumerate(roles):\n',
             '        for i, (_, writes_a) in enumerate(roles[:1]):\n', 1)),
        ("the state past a split of its first two roles' ends",
         sub(BARRIERS, '        for end in ends[1:]:\n',
             '        for end in ends[1:2]:\n', 1)),
    ]),
    # The ring as one object (`engines.RingSpec`, `IRBuilder.ring_acquire`
    # and its kin, `pir.rings`): its description, the scope every statement
    # on it states, its acts held to its roles, and the hand-offs a pass
    # reads.
    'ringobj': ('tests/test_ring_object.py tests/test_mbarrier_ring.py -n 6', [
        ("a ring's description not carried by its object",
         sub(ENGINES, "    return SyncObjectType(scope, kind, Participants.BLOCK, slots=int(slots),\n"
                      "                          ring=spec)\n",
             "    return SyncObjectType(scope, kind, Participants.BLOCK, slots=int(slots))\n", 1)),
        ("a ring's waits stating no scope",
         sub(ENGINES, "    attrs = (('object', ring), ('side', side), ('scope', _ring_scope(ring)))\n"
                      "    if form is not None:\n",
             "    attrs = (('object', ring), ('side', side))\n    if form is not None:\n", 1)),
        ("a cluster's scope spelled as the block's",
         sub(ENGINES, '    if scope is not None and scope is not SyncScope.BLOCK:\n',
             '    if False:\n', 1)),
        ("a role's acts read the other way round",
         sub(ENGINES, "        producer = (side == 'empty') == waits\n",
             "        producer = (side == 'full') == waits\n", 1)),
        ('a producer among its own consumers let through',
         sub(ENGINES, '            if producer in consumers:\n',
             '            if False:\n', 1)),
        ("a commit onto a slot read as a publish",
         sub(Path('src/tensorforge/backend/pir/rings.py'), "        return 'release', 'empty'\n",
             "        return 'publish', 'full'\n", 1)),
        ("a split's later roles' hand-offs given to its first",
         sub(Path('src/tensorforge/backend/pir/rings.py'),
             '                    for r, region in regions:\n'
             '                        visit(region.body, r.name)\n',
             '                    for r, region in regions:\n'
             '                        visit(region.body, regions[0][0].name)\n', 1)),
        ("a publish's bytes read as none",
         sub(Path('src/tensorforge/backend/pir/rings.py'), "        return int(s.attr('tx') or 0)\n",
             '        return 0\n', 1)),
        ("a publish of other bytes than its round's let through",
         sub(Path('src/tensorforge/backend/pir/rings.py'),
             "    if act == 'publish' and spec.tx and int(s.attr('tx') or 0) != spec.tx:\n",
             '    if False:\n', 1)),
        ("the verifier asking no ring's roles",
         sub(PASSES, '        why = ring_acts.refusal(s, None if role is None else role.name)\n',
             '        why = None\n', 1)),
        ('a ring set up without the roles it names',
         sub(BUILD, '                                producer, tuple(consumers), int(tx),\n',
             '                                None, (), int(tx),\n', 1)),
        ("an engine's release written as an arrival",
         sub(BUILD, '        if engine is not None:\n'
                    '            return self.commit_group(engine, object=ring, issue=issue,\n',
             '        if False:\n'
             '            return self.commit_group(engine, object=ring, issue=issue,\n', 1)),
        ("the producer's ring naming no roles",
         sub(ME_SECTION, "            arena=GeneralLexicon.TOTAL_SHR_MEM, producer='producer',\n"
                         "            consumers=('elements',))\n",
             '            arena=GeneralLexicon.TOTAL_SHR_MEM)\n', 1)),
        # The release point (`RingSpec.hold`, `Options.matrix_ring_hold`).
        ("a ring held past its slots",
         sub(ENGINES, '        if not 1 <= int(self.hold) <= int(self.slots):\n',
             '        if not 1 <= int(self.hold):\n', 1)),
        ("a ring's hold not carried to its description",
         sub(BUILD, '                                kind, scope, int(hold), tuple(waiters),\n',
             '                                kind, scope, 1, tuple(waiters),\n', 1)),
        ("wgmma's slot given back a chunk past the one its wait retired",
         sub(ME_SECTION, '            ring.release(trip, i - ring.hold + 1, base)\n',
             '            ring.release(trip, i - ring.hold + 2, base)\n', 1)),
        ("the wait behind a wgmma chunk leaving its hold in flight",
         sub(ME_SECTION, '            flight = _wgmma_retire(b, flight, ring.hold - 1, accs)\n',
             '            flight = _wgmma_retire(b, flight, ring.hold, accs)\n', 1)),
        ("the slots still held behind the last chunk never given back",
         sub(ME_SECTION, '    for i in range(max(0, len(ring.chunks) - ring.hold + 1),\n',
             '    for i in range(max(0, len(ring.chunks) - 1),\n', 1)),
        ("the first thread filling past the slot given back",
         sub(ME_SECTION, "        return self.slots - self.hold + (self.step.lowering != 'tcgen05')\n",
             "        return self.slots - self.hold + 1 + (self.step.lowering != 'tcgen05')\n", 1)),
        ("the first thread's lead blind to the hold",
         sub(ME_SECTION, "        return self.slots - self.hold + (self.step.lowering != 'tcgen05')\n",
             "        return self.slots - 2 + (self.step.lowering != 'tcgen05')\n", 1)),
        ("wgmma's folded star waiting as before whatever the hold",
         sub(ME_SECTION, '    hold = slots if ring is None else ring.hold\n',
             '    hold = slots\n', 1)),
        ("a hold its rings refuse taken by the plan",
         sub(ME_GROUP, '    taken = int(hold) if hold_refusal(section, int(hold)) is None else 0\n',
             '    taken = int(hold)\n', 1)),
        ("wgmma's folded star holding B past A's slots",
         sub(ME_GROUP, '        if folded(section, step) and hold > STAR_SLOTS[step.lowering]:\n',
             '        if False:\n', 1)),
    ]),
    # The roles and rings on AMD and Intel (`pir.roles.roles_refusal`,
    # `engines.ring_kind`): gfx1250's role objects and the rings of LDS
    # counters on the host oracle, CDNA's and SPMD's refusals, PVC's named
    # barriers in the text.
    'roleslower': ('tests/test_roles_lowerings.py -n 6', [
        ("every role of gfx1250 meeting on the first object",
         sub(ENGINES, "            return (f'tensorforge::syncNamedBarrier(&{ROLE_OBJECTS}'\n"
                      "                    f'[{obj.ident}]);')\n",
             "            return (f'tensorforge::syncNamedBarrier(&{ROLE_OBJECTS}'\n"
             "                    f'[0]);')\n", 1)),
        ("an LDS ring's empty side counting the full side's arrivals",
         sub(ENGINES, "        f'    tensorforge::ldsRingInit(&{ring}[{obj.slots} + r], '\n"
                      "        f'{s.attr(\"empty\")});',\n",
             "        f'    tensorforge::ldsRingInit(&{ring}[{obj.slots} + r], '\n"
             "        f'{s.attr(\"full\")});',\n", 1)),
        ("an LDS ring's wait for the first phase's parity always",
         sub(ENGINES, "        return Lowered((f'tensorforge::ldsRingWait({_ring_barrier(s, env)}, '\n"
                      "                        f'{env.name(s.args[1])});',))\n",
             "        return Lowered((f'tensorforge::ldsRingWait({_ring_barrier(s, env)}, '\n"
             "                        f'0);',))\n", 1)),
        ("an LDS ring's arrival with bytes let through",
         sub(ENGINES, "        if s.attr('tx'):\n"
                      "            raise IRError(f'{s.op} of {s.attr(\"tx\")} bytes on a ring of LDS '\n",
             "        if False:\n"
             "            raise IRError(f'{s.op} of {s.attr(\"tx\")} bytes on a ring of LDS '\n", 1)),
        ("the roles' objects counted in the split's order, not their ids'",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '    ordered = sorted(split.roles, key=lambda r: r.warps[0])\n',
             '    ordered = list(split.roles)\n', 1)),
        ("a second split's objects let through on gfx1250",
         sub(BUILD, '        elif self._role_objects != split.ident:\n',
             '        elif False:\n', 1)),
        ('CDNA refusing roles for want of objects alone',
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             "        if str(hw.model).startswith('gfx9'):\n"
             "            return CDNA_REFUSAL\n", '', 1)),
        ("a PVC ring's empty sides on its full sides' ids",
         sub(ENGINES, "    return obj.ring.ident + (obj.slots if side == 'empty' else 0)\n",
             '    return obj.ring.ident\n', 1)),
        ("the consumers' first release on the full sides",
         sub(ENGINES, "    return _stmt(Op.ARRIVE, (('object', ring), ('side', 'empty'),\n",
             "    return _stmt(Op.ARRIVE, (('object', ring), ('side', 'full'),\n", 1)),
        ("PVC's roles named by the split's id of each thread, a value",
         sub(BUILD, '                split, first=self._named_take(len(split.roles)),\n'
                    '                constant=True)\n',
             '                split, first=self._named_take(len(split.roles)))\n', 1)),
        ("every role's constant id the first role's",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '            r._replace(ident=str(self.id_of(r.name)) if self.constant\n',
             '            r._replace(ident=str(self.first) if self.constant\n', 1)),
        ("PVC's named barriers let through whatever the IGC",
         sub(ENGINES, 'PVC_NAMED_BARRIERS: Optional[bool] = None\n',
             'PVC_NAMED_BARRIERS: Optional[bool] = True\n', 1)),
        ("a PVC role split let through where its barriers hang",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             '        why = engines.pvc_named_refusal()\n        if why is not None:\n            return why\n',
             '', 1)),
        ("no IGC to ask taken for one that writes the gateway message",
         sub(ENGINES, '    return PVC_UNPROBED if form is None else PVC_REFUSAL\n',
             '    return None if form is None else PVC_REFUSAL\n', 1)),
        ("IGC 1.0.15468's signal taken for the gateway message",
         sub(Path('src/tensorforge/toolchain.py'), "        return 'flag-producers'\n",
             "        return 'gateway'\n", 1)),
        ("a PVC ring's helper told one slot more",
         sub(ENGINES, "    at = (f'{named_ring_id(obj, side)}, {obj.slots}, {counts[0]}, '\n",
             "    at = (f'{named_ring_id(obj, side)}, {obj.slots + 1}, {counts[0]}, '\n", 1)),
        ("a PVC ring's side counted as the other side",
         sub(ENGINES, "    counts = ((spec.full, full) if side == 'full' else (spec.empty, empty))\n",
             "    counts = ((spec.empty, empty) if side == 'full' else (spec.full, full))\n", 1)),
        ("the kernel's named barriers never counted",
         sub(BUILD, '        if self._named:\n', '        if False:\n', 1)),
        ("SPMD refused for no reason of its own",
         sub(Path('src/tensorforge/backend/pir/roles.py'),
             "    if fam == 'sycl':\n        return SPMD_REFUSAL\n", '', 1)),
        ('a ring of mbarriers below sm_90 let through',
         sub(ENGINES, '        if level is None or level < 90:\n', '        if False:\n', 1)),
        ("the oracle's arms never handing over at an LDS ring's wait",
         sub(ORACLE, "_RING_WAITS = ('tensorforge::mbarrierWait', "
                     "'tensorforge::ldsRingWait')\n",
             "_RING_WAITS = ('tensorforge::mbarrierWait',)\n", 1)),
    ]),
    # The three-role demonstrator (`Options.matrix_roles`,
    # `multi_element._tcgen05_roles`): each role's acts, the rings named to
    # their roles, the mma role's D and output, the plan's refusals and the
    # oracle's landing of products across roles.
    'threeroles': ('tests/test_three_roles.py -n 6', [
        ("the operator role filling no chunk",
         sub(ME_SECTION, '                ring.fill(trip, j, base, issue)\n',
             '                pass\n', 1)),
        ("the mma role giving no slot of B back behind its blocks",
         sub(ME_SECTION, '            if j >= hold - 1:\n'
                         '                ring.release(trip, j - hold + 1, base, issue)\n',
             '            if False:\n'
             '                ring.release(trip, j - hold + 1, base, issue)\n', 1)),
        ("the mma role's last held slots of B never given back",
         sub(ME_SECTION, '        for j in range(max(0, fold.blocks - hold + 1), fold.blocks):\n'
                         '            ring.release(trip, j, base, issue)\n', '', 1)),
        ("A's ring named to no roles",
         sub(ME_SECTION, "    fold = _Fold(trip, step, M, producer='star', consumers=('mma',))\n",
             '    fold = _Fold(trip, step, M)\n', 1,
             within='_tcgen05_roles')),
        ("B's ring named to no roles in the three roles",
         sub(ME_SECTION, "            named = (dict(producer='operator', consumers=('mma',))\n",
             '            named = (dict()\n', 1)),
        ("every row's output through the group's first element",
         sub(ME_SECTION, "    source = b.op('select', SIZE, held, e, group, hint='e')\n",
             '    source = group\n', 1)),
        ("the epilogue's rows by the warp, not its quarter",
         sub(ME_SECTION, "        'rem', INDEX, b.thread_id('y'), 4, hint='q'), 32, hint='m'),\n",
             "        'rem', INDEX, b.thread_id('y'), 8, hint='q'), 32, hint='m'),\n", 1)),
        ("the star warps' staging not met behind the last trip's bands",
         sub(ME_SECTION, "            # every element's rows.\n            b.barrier(Participants.ROLE)\n",
             "            # every element's rows.\n", 1)),
        ("the mma role's barrier ahead of the next trip's products dropped",
         sub(ME_SECTION, "        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')\n"
                         '        b.barrier(Participants.ROLE)\n',
             "        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')\n", 1)),
        ("D read ahead of the wait for its products",
         sub(ME_SECTION, "        b.commit_group('tcgen05', object=cursor, issue=issue)\n"
                         "        b.matrix_wait('tcgen05', object=cursor, tmem=[trip.tmem])\n"
                         "        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')\n"
                         '        _tcgen05_role_epilogue(trip, step, M)\n',
             "        b.commit_group('tcgen05', object=cursor, issue=issue)\n"
             "        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')\n"
             '        _tcgen05_role_epilogue(trip, step, M)\n', 1)),
        ("roles where the star step is not folded",
         sub(ME_GROUP, "    if not folded(section, step):\n"
                       "        return ('the star step is not folded into the operator step '\n",
             '    if False:\n'
             "        return ('the star step is not folded into the operator step '\n", 1)),
        ("roles on wgmma",
         sub(ME_GROUP, "    if step.lowering != 'tcgen05':\n"
                       "        return (f'the step is {step.lowering}\\'s; three roles are tcgen05\\'s '\n",
             '    if False:\n'
             "        return (f'the step is {step.lowering}\\'s; three roles are tcgen05\\'s '\n", 1)),
        ("the comment's mma warps from the operator's",
         sub(ME_GROUP, '        mma = e + OPERATOR_WARPS\n', '        mma = e\n', 1)),
        ("the generator lowering the section again without its roles",
         sub(GEN, '          output=element_group.output_of(planned), roles=planned.roles)\n',
             '          output=element_group.output_of(planned))\n', 1)),
        ("the oracle's check of a landing product counted as an access",
         sub(ORACLE, '                if not _same(self.mem.peek(base, slot), value):\n',
             '                if not _same(self.mem.read(base, slot), value):\n', 1)),
    ]),
    # --- the high-order tile, H1: dense rows, consumer warpgroups (tensorforge-hotile)
    'hirows': ('tests/test_hiorder_tile.py -n 6', [
        ("a tile's rows of A from the instruction's 64, not its elements'",
         sub(ME_SECTION, "    m = _index(b, 'add', r, tile.used * t, 'm')\n",
             "    m = _index(b, 'add', r, tile.m * t, 'm')\n", 1)),
        ("a tile's rows of D from the instruction's 64, not its elements'",
         sub(ME_SECTION, "                      _index(b, 'add', local, tile.used * t, 'm'), M,\n",
             "                      _index(b, 'add', local, tile.m * t, 'm'), M,\n", 1)),
        ("the tile's rings counting a warpgroup's arrival, not a warp's",
         sub(ME_SECTION, '    return (WARPGROUP_WARPS * tiles,\n', '    return (tiles,\n', 1)),
        ("the inputs staged by the operator ring's warp",
         sub(ME_SECTION, '                              bound[MASK_KEY], warp=first)\n',
             '                              bound[MASK_KEY], warp=first + 1)\n', 1)),
        ("a tile's role counting half its threads",
         sub(ME_SECTION, "    roles = tuple(Role(f'tile{t}', lanes * WARPGROUP_WARPS,\n",
             "    roles = tuple(Role(f'tile{t}', lanes * 2,\n", 1)),
        ("both tiles' A in one buffer",
         sub(ME_SECTION, '                _wgmma_tile(trip, step, t, areas[t], done)\n',
             '                _wgmma_tile(trip, step, t, areas[0], done)\n', 1)),
        ("the input slot given back behind the first block of A",
         sub(ME_SECTION, '            if last and j + 1 == end:\n'
                         "                # Every read of the trip's inputs is behind: the slot back.\n",
             '            if j == first:\n'
             "                # Every read of the trip's inputs is behind: the slot back.\n", 1)),
        ("a tile's rows past its elements taken as theirs",
         sub(ME_GROUP, '        return self.per * self.width\n',
             '        return self.per * self.width + 1\n', 1)),
        ("the block's rows an element's in the tile's layout",
         sub(ME_GROUP, '        return 0 if rowless(self.section) else self.elements\n',
             '        return self.elements\n', 1)),
        ("one consumer warpgroup fewer than the options give",
         sub(ME_GROUP, '    for tiles in range(consumers, 0, -1):\n',
             '    for tiles in range(consumers - 1, 0, -1):\n', 1)),
        ("the generator lowering the section again without its tile",
         sub(GEN, '      if planned.tile is not None:\n'
                  "        # The high-order tile's own lowering (`element_group.tile_plan`).\n",
             '      if False:\n'
             "        # The high-order tile's own lowering (`element_group.tile_plan`).\n", 1)),
        ("the batch loop's rows of a block all an element's",
         sub(BATCHLOOP, '            if mults != self._element_rows + self._producer_rows:\n',
             '            if mults != self._group_size + self._producer_rows:\n', 1)),
    ]),
    # --- the high-order tile, H2: B in kept spans (tensorforge-hotile)
    'hispans': ('tests/test_hiorder_tile.py -n 6', [
        ("a span starting where its first entry is, off the engine's granule",
         sub(ME_GROUP, '    lo = found[0] - found[0] % granule\n', '    lo = found[0]\n', 1)),
        ("a span's last granule dropped",
         sub(ME_GROUP, '    hi = min(stage.width, -(-(found[-1] + 1) // granule) * granule)\n',
             '    hi = min(stage.width, (found[-1] + 1) // granule * granule)\n', 1)),
        ("the first block's first piece not whole",
         sub(ME_GROUP, '            if not out and not pieces:\n                span = (0, stages[p].width)\n',
             '', 1)),
        ("every block's first piece whole",
         sub(ME_GROUP, '            if not out and not pieces:\n                span = (0, stages[p].width)\n',
             '            if not pieces:\n                span = (0, stages[p].width)\n', 1)),
        ("the spans the options ask for not the tile's on wgmma",
         sub(ME_GROUP, "        tile = TileRows('wgmma', width, max(1, per), tiles,\n"
                       "                        spans_asked(context), groups,\n",
             "        tile = TileRows('wgmma', width, max(1, per), tiles,\n"
                       "                        'dense', groups,\n", 1)),
        ("the spans kept where known zeros are not skipped",
         sub(ME_GROUP, "    if not getattr(options, 'skip_known_zeros', True):\n        return 'dense'\n", '', 1)),
        ("an inactive group taken",
         sub(ME_GROUP, '        if empty:\n            return (f\'block{"s" if len(empty) > 1 else ""} \'\n',
             '        if False:\n            return (f\'block{"s" if len(empty) > 1 else ""} \'\n', 1)),
        ("the table's span read from the stage's first row",
         sub(ME_GROUP, '            for n in range(lo, hi):\n', '            for n in range(0, hi - lo):\n', 1)),
        ("a chunk counted at its stages' widths",
         sub(ME_GROUP, '               * ((piece[4] - piece[3]) if len(piece) > 3\n',
             '               * ((piece[4] - piece[3]) if False\n', 1)),
        ("a piece's lower halves past the stage's width, not its span's",
         sub(ME_SECTION, '        half = self.rows * self.width * size // 4\n',
             '        half = self.rows * self.stage.width * size // 4\n', 1)),
        ("a chunk's pieces the stage's width apart in its slot",
         sub(ME_SECTION, '            offset += stage.parts * rows * (hi - lo) * stage.size // 4\n',
             '            offset += stage.parts * rows * stage.width * stage.size // 4\n', 1)),
        ("a wgmma span's products into D's registers of its columns, not from the first",
         sub(ME_SECTION, '                span = accs[:piece.width // 2]\n',
             '                span = accs[piece.lo // 2:(piece.lo + piece.width) // 2]\n', 1)),
        ("a wgmma span short of its stage's last row",
         sub(ME_GROUP, '            if tile is not None and tile.descending:\n'
                       '                # On to the stage\'s last row, the first of the descending\n'
                       '                # order (`TileRows.descending`).\n'
                       '                span = (span[0], stages[p].width)\n', '', 1)),
        ("the wgmma spans' tiles laid first first in the table",
         sub(ME_GROUP, '        if section.tile is not None and section.tile.descending:\n'
                       '            # The span\'s tiles of N last first (`TileRows.descending`).\n',
             '        if False:\n'
             '            # The span\'s tiles of N last first (`TileRows.descending`).\n', 1)),
        ("D's columns read back in the ascending order on wgmma",
         sub(ME_SECTION, "                       phi - 8 * (i // 4 + 1) + i % 2, hint='n')\n",
             "                       phi - (phi - plo) + 8 * (i // 4) + i % 2, hint='n')\n", 1)),
        ("a span's products into D's slot's first columns on tcgen05",
         sub(ME_SECTION, "                                  'add', INDEX, d_base, piece.lo, hint='dc'),\n",
             "                                  'add', INDEX, d_base, 0, hint='dc'),\n", 1)),
        ("a span multiplied at the step's N on tcgen05",
         sub(ME_SECTION, '                    b.tcgen05(n if piece.width == piece.stage.width\n'
                         '                              and not piece.lo else piece.width, tmem,\n',
             '                    b.tcgen05(n, tmem,\n', 1)),
        ("the spans' option defaulting to dense",
         sub(OPTIONS, "declare('matrix_spans',\n        default='kept',\n",
             "declare('matrix_spans',\n        default='dense',\n", 1)),
    ]),
    # --- the high-order tile, H3: the group engine on wgmma (tensorforge-hotile)
    'higroups': ('tests/test_hiorder_tile.py tests/test_tcgen05.py -n 6', [
        ("every block's A into the first slot",
         sub(ME_SECTION, "        at = b.op('mul', INDEX, b.op('rem', INDEX, j, slots, hint='gs'),\n",
             "        at = b.op('mul', INDEX, b.op('rem', INDEX, j, 1, hint='gs'),\n", 1)),
        ("every block mixing the first rows of K",
         sub(ME_SECTION, "                    'mul', INDEX, block, rows_k, hint='k'), hint='k'), live,\n",
             "                    'mul', INDEX, block, 0, hint='k'), hint='k'), live,\n", 1)),
        ("every block dispatched at the first block's width",
         sub(ME_SECTION, "            f'{table}[{{0}}]', j, type_=INDEX, pure=True, movable=True,\n",
             "            f'{table}[{{0}}]', 0, type_=INDEX, pure=True, movable=True,\n", 1)),
        ("the dispatch on a width ptxas cannot tell is the warp's alike",
         sub(ME_SECTION, "        eighths = b.lane_broadcast(b.rawexpr(\n"
                         "            f'{table}[{{0}}]', j, type_=INDEX, pure=True, movable=True,\n"
                         "            hint='gw'), 0, 32, hint='gw')\n",
             "        eighths = b.rawexpr(\n"
             "            f'{table}[{{0}}]', j, type_=INDEX, pure=True, movable=True,\n"
             "            hint='gw')\n", 1)),
        ("a product's lower halves of B read where its upper ones are",
         sub(ME_SECTION, "                'mul', INDEX, part, parts * p + k, hint='gb'), hint='gb'),\n"
                         "                                desc=bdesc, hint='b')\n",
             "                'mul', INDEX, part, parts * p, hint='gb'), hint='gb'),\n"
             "                                desc=bdesc, hint='b')\n", 1)),
        ("the loop's wait leaving every block in flight",
         sub(ME_SECTION, "        b.matrix_wait('wgmma', hold - 1, reads=[\n",
             "        b.matrix_wait('wgmma', hold, reads=[\n", 1)),
        ("the chunk in hand given back behind the wait",
         sub(ME_SECTION, "                ring.release(trip, b.op('sub', INDEX, j, hold - 1,\n"
                         "                                        hint='gr'), base)\n",
             "                ring.release(trip, b.op('sub', INDEX, j, 0,\n"
             "                                        hint='gr'), base)\n", 1)),
        ("the dispatch's leaves the narrowest width's alone",
         sub(ME_SECTION, "        b.fence(FenceKind.REGISTERS, engine='wgmma', registers=accs)\n"
                         '        for width in sorted(set(widths)):\n',
             "        b.fence(FenceKind.REGISTERS, engine='wgmma', registers=accs)\n"
             '        for width in sorted(set(widths))[:1]:\n', 1)),
        ("each of the loop's products writing D fresh",
         sub(ME_SECTION, '                        b.wgmma(width, [a[ia]], bs[ib], accs[:width // 2],\n'
                         '                                scale_d=1, layouts=shapes, term=(ia, ib),\n',
             '                        b.wgmma(width, [a[ia]], bs[ib], accs[:width // 2],\n'
             '                                scale_d=0, layouts=shapes, term=(ia, ib),\n', 1)),
        ("the group loop left to the compiler to unroll",
         sub(ME_SECTION, "    with b.for_(first, first + taken, unroll=1, hint='g') as loop:\n",
             "    with b.for_(first, first + taken, unroll=True, hint='g') as loop:\n", 1)),
        # tcgen05's group engine
        ("tcgen05's block products into D's first columns",
         sub(ME_SECTION, '                      d_column=lo, term=(ia, ib), plan=plan,\n',
             '                      d_column=0, term=(ia, ib), plan=plan,\n', 1)),
        ("tcgen05's blocks at the widest N",
         sub(ME_SECTION, '            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,\n'
                         '                      enable_input_d=fresh if first else 1,\n',
             '            b.tcgen05(widths[-1], tmem, bs[ib], tmem, issue=issue,\n'
             '                      enable_input_d=fresh if first else 1,\n', 1)),
        ("the star role's loop taking a slot of A not given back",
         sub(ME_SECTION, '        b.ring_acquire(self.areas, slot, parity=parity)\n', '', 1)),
        ("tcgen05's every block writing D fresh",
         sub(ME_SECTION, '                      enable_input_d=fresh if first else 1,\n',
             '                      enable_input_d=0 if first else 1,\n', 1)),
        ("tcgen05's lower halves of A read where the upper ones are",
         sub(ME_SECTION, '            a_offset = stage.parts * PART_UNITS * p + PART_UNITS * ia\n'
                         '            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,\n',
             '            a_offset = stage.parts * PART_UNITS * p\n'
             '            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,\n', 1)),
        ("tcgen05's lower halves of B read where the upper ones are",
         sub(ME_SECTION, "            'mul', INDEX, part, stage.parts * p + k, hint='gb'), hint='gb'),\n"
                         "                            desc=desc, hint='b')\n",
             "            'mul', INDEX, part, stage.parts * p, hint='gb'), hint='gb'),\n"
             "                            desc=desc, hint='b')\n", 1)),
        ("the star role's loop mixing the first rows of K",
         sub(ME_SECTION, "        k0 = b.op('mul', INDEX, j, self.rows_k, hint='k')\n",
             "        k0 = b.op('mul', INDEX, j, 0, hint='k')\n", 1)),
        ("a slot of A's ring used once a trip in the loop's parity",
         sub(ME_SECTION, "            'mul', INDEX, trips, uses, hint='ta'), b.op(\n",
             "            'mul', INDEX, trips, 1, hint='ta'), b.op(\n", 1)),
        # the PIR's values of N and of the columns (tcgen05, tmem_st)
        ("a value of N put into the descriptor unshifted",
         sub(ENGINES, "                      f'>> 3) << 17)')\n",
             "                      f') << 17)')\n", 1)),
        ("a column that is a value left out of its address",
         sub(ENGINES, "            text += f' + static_cast<uint32_t>({env.name(runtime[key])})'\n",
             '            pass\n', 1)),
        ("a store's column that is a value stored as a column's value",
         sub(ENGINES, "    values = s.args[2:] if s.attr('runtime_column') else s.args[1:]\n",
             '    values = s.args[1:]\n', 1)),
        ("the widths of a value of N unchecked",
         sub(ENGINES, '        if not widths or any(w not in TCGEN05_N for w in widths) \\\n',
             '        if not widths or False \\\n', 1)),
        ("a value of N's statement as wide as its narrowest width",
         sub(BUILD, '            widest = max(int(w) for w in widths)\n',
             '            widest = min(int(w) for w in widths)\n', 1)),
        ("the groups the options ask for not the tile's on wgmma",
         sub(ME_GROUP, "        groups = tile_groups('wgmma', context, tiles,\n"
                       "                             step.rows[1] - step.rows[0])\n",
             "        groups = 'loop'\n", 1)),
        ("a block's products at their own spans in the loop",
         sub(ME_GROUP, "        if pieces and tile is not None and tile.groups == 'loop':\n",
             '        if False:\n', 1)),
        ("the groups' option defaulting to written out",
         sub(OPTIONS, "declare('matrix_groups',\n        default='auto',\n",
             "declare('matrix_groups',\n        default='unrolled',\n", 1)),
    ]),
    # --- the high-order tile, H3c: tcgen05's own layout, D in two slots (tensorforge-hotile)
    'hioverlap': ('tests/test_hiorder_tile.py -n 6', [
        ("every trip's D in the first slot",
         sub(ME_SECTION, "        dbase = b.op('mul', INDEX, dslot, n, hint='db')\n",
             "        dbase = b.op('mul', INDEX, dslot, 0, hint='db')\n", 1)),
        ("the mma warp not waiting for D's slot back",
         sub(ME_SECTION, '                    b.ring_acquire(dring, dslot, dparity,\n'
                         '                                   form=_wait_form(trip))\n', '', 1)),
        ("the epilogue reading D ahead of its products",
         sub(ME_SECTION, '            b.ring_take(dring, dslot, dparity)\n', '', 1)),
        ("the products committed onto D's empty side",
         sub(ME_SECTION, "                b.commit_group('tcgen05', object=dring, issue=issue,\n"
                         "                               slot=dslot, side='full')\n",
             "                b.commit_group('tcgen05', object=dring, issue=issue,\n"
             "                               slot=dslot, side='empty')\n", 1)),
        ("the epilogue reading the first slot of D",
         sub(ME_SECTION, '            _tcgen05_role_epilogue(trip, step, M, base=dbase)\n',
             '            _tcgen05_role_epilogue(trip, step, M, base=None)\n', 1)),
        ("A's ring behind one slot of D",
         sub(ME_SECTION, '            n = n * section.tile.dslots + big\n', '            n = n + big\n', 1)),
        ("D's slots one where two fit",
         sub(ME_GROUP, '    return 2 if 2 * tile_n + ring <= budget else 1\n', '    return 1\n', 1)),
        ("the budget of tensor memory past a block's",
         sub(ME_GROUP, 'TMEM_BUDGET = 512\n', 'TMEM_BUDGET = 1024\n', 1)),
        ("the bands the options ask for not the tile's",
         sub(ME_GROUP, "        bands = min(int(getattr(context.get_user_options(), 'matrix_bands',\n"
                       "                                TILE_BANDS)), aslots)\n",
             '        bands = min(TILE_BANDS, aslots)\n', 1)),
        ("the star bands from the element count",
         sub(ME_SECTION, '            # The high-order tile\'s star bands (`TileRows.bands`).\n'
                         '            bands = trip.section.tile.bands\n',
             '            # The high-order tile\'s star bands (`TileRows.bands`).\n'
             '            bands = bands\n', 1)),
        ("the inputs' ring filled by wgmma's producer role",
         sub(ME_SECTION, "        producer = 'input' if section.tile.engine == 'tcgen05' else 'producer'\n",
             "        producer = 'producer'\n", 1)),
        ("a commit onto a ring's full side taken for a release",
         sub(Path('src/tensorforge/backend/pir/rings.py'),
             "            return 'publish', 'full'\n",
             "            return 'release', 'empty'\n", 1)),
        # the epilogue by bulk reductions
        ("the tile's warps taken by their element, past the elements",
         sub(ME_SECTION, "        self.slot = (builder.thread_id('y') if _rowless(self.section) else\n",
             "        self.slot = (builder.thread_id('y') if False else\n", 1)),
        ("the tile's bulk epilogue asked and a reduction a cell taken",
         sub(ME_GROUP, "    output = 'red' if tile is None else tile.output\n",
             "    output = 'red'\n", 1)),
        ("a row of D staged one column of the box past its own",
         sub(ME_SECTION, "    at = b.op('mul', INDEX, row, stride, hint='d')\n    staged = {}\n",
             "    at = b.op('mul', INDEX, row + 1, stride, hint='d')\n    staged = {}\n", 1)),
        ("D's slot given back ahead of its last loads",
         subs(ME_SECTION,
              ("        column = b.op('add', INDEX, base, c0, hint='dc')\n",
               "        if not c0:\n            release()\n"
               "        column = b.op('add', INDEX, base, c0, hint='dc')\n"),
              ('        if c0 >= end:\n            # The row of D in registers: the slot back to the mma warp.\n'
               '            release()\n', ''))),
        ("the box's stores not fenced for the async proxy",
         sub(ME_SECTION, "    b.fence(FenceKind.PROXY)\n    b.barrier(Participants.ROLE)\n"
                         "    element = b.op('div', INDEX, row, width, hint='e')\n",
             "    b.barrier(Participants.ROLE)\n"
             "    element = b.op('div', INDEX, row, width, hint='e')\n", 1)),
        ("a masked element's columns added too",
         sub(ME_SECTION, "    issue = b.op('and', BOOL, live, held, hint='issue')\n",
             '    issue = live\n', 1)),
        ("an element's box added by each of its columns' threads",
         sub(ME_SECTION, "        issue = b.op('and', BOOL, issue, b.op('eq', BOOL, quantity, 0,\n",
             "        issue = b.op('or', BOOL, issue, b.op('eq', BOOL, quantity, 0,\n", 1)),
        ("the tile's reductions not waited for",
         sub(ME_SECTION, "    # The reductions' reads of the box done, in the thread that issued them.\n"
                         "    b.wait(token)\n",
             '', 1)),
        ("a thread's lane of tensor memory its warp's, not its quarter's",
         sub(ME_SECTION, "    quarter = b.op('rem', INDEX, b.thread_id('y'), 4, hint='q')\n",
             "    quarter = b.op('rem', INDEX, b.thread_id('y'), 8, hint='q')\n", 1,
             within='_tile_output')),
        ("the box written again ahead of the reductions' reads",
         sub(ME_SECTION, "    # The box's next writes, the next trip's, behind every reduction's reads\n"
                         "    # of it: an element's box is read by one thread and written by all of\n"
                         "    # its columns'.\n    b.barrier(Participants.ROLE)\n",
             '', 1)),
        ("a load of tensor memory at a value column at its first",
         sub(ENGINES, "        return _stmt(Op.TMEM_LD, (('column', 0), ('runtime_column', True)),\n"
                      "                     args=(tmem, column), target=tuple(targets),\n",
             "        return _stmt(Op.TMEM_LD, (('column', 0),),\n"
             "                     args=(tmem,), target=tuple(targets),\n", 1)),
    ]),
    # --- the high-order tile, H3d: the tiles by cluster launch control (tensorforge-hotile)
    'hisched': ('tests/test_hiorder_tile.py -n 6', [
        ("the fetcher publishing the static stride where its launch claims",
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             '                         self.claiming, tile, self.grid, self.tiles,\n',
             '                         False, tile, self.grid, self.tiles,\n', 1)),
        ("every warp reading the round after the one published",
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        slot, parity = b.ring_round(self.ring, trips, hint='tq')\n"
             "        b.ring_take(self.ring, slot, parity, reads=[self.ids])\n",
             "        slot, parity = b.ring_round(self.ring, trips + 1, hint='tq')\n"
             "        b.ring_take(self.ring, slot, parity, reads=[self.ids])\n", 1)),
        ("a claimed tile ending the loop",
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "            loop.exit_when(writer.op('lt', BOOL, nxt, 0, hint='drained'))\n",
             "            loop.exit_when(writer.op('ge', BOOL, nxt, 0, hint='drained'))\n", 1)),
        ("the carried trip count left where it was",
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "                'shl', SIZE, writer.op('add', SIZE, trips, 1, hint='trips'),\n",
             "                'shl', SIZE, writer.op('add', SIZE, trips, 0, hint='trips'),\n", 1)),
        ("the rings' trips the static grid's in the scheduled loop",
         sub(ME_SECTION, '    if TRIPS_KEY in bound:\n        trip.trips = b.op(',
             '    if False:\n        trip.trips = b.op(', 1)),
        ("the fetcher never claiming",
         sub(ME_SECTION, '                scheduled[0].claim(b, lane0)\n',
             '                pass\n', 1)),
        ("the next tile never published",
         sub(ME_SECTION, '                scheduled[0].publish(b, trips, scheduled[1], lane0)\n',
             '                pass\n', 1)),
        ("a block a tile under clc not launched",
         sub(GEN, '          num_blocks = tiles\n          if self._tile_schedule() == \'auto\' and bounded:\n',
             "          num_blocks = f'std::min(gridsize, {stacks})'\n"
             "          if self._tile_schedule() == 'auto' and bounded:\n", 1)),
        ("auto's blocks a tile from one wave on",
         sub(GEN, "            num_blocks = (f'({tiles} >= 2 * gridsize ? {tiles} : '\n",
             "            num_blocks = (f'({tiles} >= gridsize ? {tiles} : '\n", 1)),
        ("the schedule taken where the target has no launch control",
         sub(ME_GROUP, "    if asked == 'static' or engine != 'tcgen05' \\\n"
                       "            or not context.target.launch_control():\n",
             "    if asked == 'static' or engine != 'tcgen05':\n", 1)),
        ("the schedule the options ask for not the tile's",
         sub(ME_GROUP, "                        tile_schedule('tcgen05', context),\n",
             "                        'static',\n", 1)),
        ("the schedule's shared memory not counted",
         sub(ME_GROUP, '        operators += SCHEDULE_BYTES // size\n', '        pass\n', 1)),
        ("a claim granted twice on the oracle",
         sub(ORACLE, '            if cta in cancelled or cta == block:\n',
             '            if cta == block:\n', 1)),
        ("a cancelled block run on the oracle",
         sub(ORACLE, "            if cta in getattr(mem, 'tile_cancelled', ()):\n",
             '            if False:\n', 1)),
    ]),
    # --- the high-order tile, H4: orders 10 and 12 -- wgmma's passes over N, tcgen05's products cut at 256
    # (tensorforge-hotile)
    'hipasses': ('tests/test_hiorder_tile.py -n 6', [
        ("every pass from the stage's first row",
         sub(ME_GROUP, '    return tuple((min(width, units * p // passes * granule),\n',
             '    return tuple((min(width, 0),\n', 1)),
        ("a pass's pieces not cut to its rows",
         sub(ME_GROUP, '            span = (max(span[0], plo), min(span[1], phi))\n',
             '            span = span\n', 1)),
        ("a pass's first piece not whole over the pass",
         sub(ME_GROUP, '            if not out and not pieces:\n                span = (plo, phi)\n',
             '            if False:\n                span = (plo, phi)\n', 1)),
        ("a pass's spans on wgmma short of its last row",
         sub(ME_GROUP, '            if tile.descending:\n                span = (span[0], phi)\n',
             '            if tile.descending:\n                span = (span[0], span[1])\n', 1)),
        ("one pass where D does not fit the registers",
         sub(ME_GROUP, '    return max(-(-sets * n // (2 * TILE_ACCUMULATORS)), -(-n // ASYNC_N),\n'
                       '               least)\n',
             '    return 1\n', 1)),
        ("the passes the options force ignored",
         sub(ME_GROUP, '    if asked:\n        return asked\n', '', 1)),
        ("wgmma's steps wider than an instruction refused",
         sub(ME_GROUP, "        # Its passes over N (`tile_passes`).\n        return 'wgmma'\n",
             "        # Its passes over N (`tile_passes`).\n        return None\n", 1)),
        ("a pass's D not zeroed in the loop",
         sub(ME_SECTION, '            for acc in accs:\n                b.assign(acc, b.const(0.0, fp))\n',
             '            pass\n', 1)),
        ("the input slot given back behind every pass",
         sub(ME_SECTION, '                          done if last else None, accs,\n',
             '                          done, accs,\n', 1)),
        ("a pass's blocks read at the chunks' index",
         sub(ME_SECTION, '    stride = blocks != list(range(len(chunks)))\n', '    stride = False\n', 1)),
        ("a pass's releases counted from the trip's first chunk",
         sub(ME_SECTION, "            with b.if_(b.op('ge', BOOL, j, first + hold - 1, hint='gr')):\n",
             "            with b.if_(b.op('ge', BOOL, j, hold - 1, hint='gr')):\n", 1)),
        ("a chunk's B at its block's first piece's offset",
         sub(ME_SECTION, '                starts = [offsets[tuple(chunk[0])] for chunk in chunks]\n',
             '                starts = starts\n', 1)),
        ("a pass's D read past its rows",
         sub(ME_SECTION, '        for i in range(_round_up(phi - plo, n_) // 2):\n',
             '        for i in range(widest // 2):\n', 1)),
        ("a pass's D read with its products in flight",
         sub(ME_SECTION, '            # The pass\'s every product retired: its D whole.\n'
                         '            flight = _wgmma_retire(b, flight, 0, accs)\n',
             '            # The pass\'s every product retired: its D whole.\n'
             '            flight = flight\n', 1)),
        ("tcgen05's wide products uncut",
         sub(ME_SECTION, '                if wide > TCGEN05_N_MAX:\n', '                if False:\n', 1,
             within='_Fold.issue')),
        ("tcgen05's cut products at the piece's first columns",
         sub(ME_SECTION, "                        cut = piece.descriptors(b, k0 + kt, 'tcgen05', c0)\n",
             "                        cut = piece.descriptors(b, k0 + kt, 'tcgen05', 0)\n", 1)),
        ("A's two slots where four do not fit beside D",
         sub(ME_GROUP, "    tries = ((2, STAR_SLOTS['tcgen05']), (1, STAR_SLOTS['tcgen05']), (1, 2))\n",
             "    tries = ((2, STAR_SLOTS['tcgen05']), (1, STAR_SLOTS['tcgen05']))\n", 1)),
        ("B's ring's slots the options' alone",
         sub(ME_GROUP, '    return tuple(range(asked, last, -1)) or (asked,)\n', '    return (asked,)\n', 1)),
    ]),
    # wgmma's tile in 6xbf16 in two passes past BF16X6_TWO_PASS_ROWS rows of
    # N (step 11c): o10 two, o8 one, 3xTF32 as before.
    'twopass': ('tests/test_hiorder_tile.py::test_wgmma_s_tile_in_6xbf16_past_o8_takes_two_passes '
                'tests/test_hiorder_tile.py::test_tensor_memory_and_registers_of_6xbf16_of_two_accumulators -n 4', [
        ("the passes asked at least ignored",
         sub(ME_GROUP, '-(-n // ASYNC_N),\n               least)\n', '-(-n // ASYNC_N))\n', 1)),
        ("6xbf16 at o10 in one pass",
         sub(ME_GROUP, 'BF16X6_TWO_PASS_ROWS = 128\n', 'BF16X6_TWO_PASS_ROWS = 256\n', 1)),
        ("6xbf16 at o8 in two passes",
         sub(ME_GROUP, 'BF16X6_TWO_PASS_ROWS = 128\n', 'BF16X6_TWO_PASS_ROWS = 112\n', 1)),
        ("3xTF32 at o10 in two passes",
         sub(ME_GROUP, "                         2 if split == '6xbf16' and rows > BF16X6_TWO_PASS_ROWS\n",
             "                         2 if rows > BF16X6_TWO_PASS_ROWS\n", 1)),
    ]),
    # The 6xBF16 splits' old spellings refused, naming the new one, by the
    # parser and where the options were given as such (step R:
    # `options.MATRIX_SPLIT_RENAMED`); a plan's name built the count first,
    # as `pir.terms.ACCURACY` reads it (step R2: the AMD lane-batched
    # emulation's, the stacked scheme's).
    'splitnames': ('tests/test_hiorder_tile.py::test_the_old_split_spellings_are_refused_naming_the_new '
                   'tests/test_term_plan.py::test_the_lane_batched_emulation_names_its_plan_as_its_class_reads_it '
                   '-n 4', [
        ("the lane-batched emulation's plan named its type first",
         sub(PKG / 'codegen.py', "    plan = term_plans.plan(f'{len(split.products(terms))}x{op.a.dtype.name.lower()}',\n",
             "    plan = term_plans.plan(f'{op.a.dtype.name.lower()}x{len(split.products(terms))}',\n", 1)),
        ("the stacked scheme's plan named the old way",
         sub(PKG / 'stacked.py', "BF16X6 = terms.plan('6xbf16', terms.Form(Datatype.BF16, BF16_TERMS),\n",
             "BF16X6 = terms.plan('bf16x6', terms.Form(Datatype.BF16, BF16_TERMS),\n", 1)),
        ("an old split spelling not told apart",
         sub(OPTIONS, "  if key in MATRIX_SPLIT_RENAMED:\n", "  if False:\n", 1)),
        ("the refusal naming the old spelling",
         sub(OPTIONS, "                     f'{MATRIX_SPLIT_RENAMED[key]} now')\n",
             "                     f'{key} now')\n", 1)),
        ("the parser leaving the refusal out",
         sub(OPTIONS, "  refuse_renamed_split(text)\n", "", 1)),
        ("the tile's split taking an old spelling given as such",
         sub(ME_GROUP, "    refuse_renamed_split(asked)\n", "", 1)),
    ]),
    'hichunks': ('tests/test_hiorder_tile.py -n 6', [
        ('I whole where it has more rows than a chunk',
         sub(ME_GROUP, '    return asked or TILE_CHUNK\n',
             '    return 0\n', 1)),
        ("a chunk's rows past I's box",
         sub(ME_GROUP, '    return tuple((lo, min(lo + rows, buffer.rows[1]))\n',
             '    return tuple((lo, lo + rows)\n', 1)),
        ('the chunks not counted in shared memory',
         sub(ME_GROUP, '        per_element += tile.cslots * chunk_floats(\n',
             '        per_element += 0 * tile.cslots * chunk_floats(\n', 1)),
        ("the chunk ring's mbarriers not counted",
         sub(ME_GROUP, '        operators += 2 * tile.cslots * 8 // size\n',
             '        operators += 0\n', 1)),
        ('I in every slot of the input ring beside its chunks',
         sub(ME_GROUP, '        per_element -= chunked.room + (section.ring - 1) * chunked.per_element\n',
             '', 1)),
        ("a trip's chunks only its first pass's",
         sub(ME_GROUP, '    for first, count in tile_pass_chunks(section, step):\n        seen: List[int] = []\n',
             '    for first, count in tile_pass_chunks(section, step)[:1]:\n        seen: List[int] = []\n', 1)),
        ("every block its pass's first to read its chunk",
         sub(ME_GROUP, '            out.append((h, at + order.index(h), i == 0 or hs[i - 1] != h,\n',
             '            out.append((h, at + order.index(h), True,\n', 1)),
        ("every block its pass's last to read its chunk",
         sub(ME_GROUP, '                        i + 1 == len(hs) or hs[i + 1] != h))\n',
             '                        True))\n', 1)),
        ("a block's chunk counted in blocks",
         sub(ME_GROUP, '    per = section.tile.chunk // rows\n    chunks = tile_chunks(section, step)\n    out: List[Tuple[int, int, bool, bool]] = []\n',
             '    per = 1\n    chunks = tile_chunks(section, step)\n    out: List[Tuple[int, int, bool, bool]] = []\n', 1)),
        ('no input streamed in chunks',
         sub(ME_GROUP, '    if section.tile is None or not section.tile.chunk:\n        return None\n    return star_operand(section)\n',
             '    if True:\n        return None\n    return star_operand(section)\n', 1)),
        ("an element's chunk at its whole I's offset",
         sub(ME_SECTION, "        'mul', INDEX, element, chunks.per_element, hint='b'), hint='b'), row,\n",
             "        'mul', INDEX, element, group.per_element, hint='b'), hint='b'), row,\n", 1)),
        ("a chunk's rows read from I's first row",
         sub(ME_SECTION, "        'mul', INDEX, element, chunks.per_element, hint='b'), hint='b'), row,\n        chunks.rows)\n",
             "        'mul', INDEX, element, chunks.per_element, hint='b'), hint='b'),\n        group.rows[0], chunks.rows)\n", 1)),
        ("a chunk's columns at I's pitch",
         sub(ME_SECTION, "        'mul', INDEX, element, chunks.per_element, hint='b'), hint='b'), row,\n        chunks.rows)\n",
             "        'mul', INDEX, element, chunks.per_element, hint='b'), hint='b'), row,\n        group.pitch)\n", 1)),
        ("every chunk copied from I's first row",
         sub(ME_SECTION, '                src_index=(_address(b, buffer.tensor, lo,\n',
             '                src_index=(_address(b, buffer.tensor, buffer.rows[0],\n', 1)),
        ("a chunk's columns copied into one",
         sub(ME_SECTION, "                    dst_index=(_index(b, 'add', start, c * chunks.rows,\n"
                         "                                      'd'),),\n",
             '                    dst_index=(start,),\n', 1)),
        ("the producer not waiting for a chunk's slot back",
         sub(ME_SECTION, '            b.ring_acquire(chunks.ring, slot, parity,\n                           writes=[chunks.storage])\n',
             '', 1)),
        ("every chunk's bytes announced as a whole chunk's",
         sub(ME_SECTION, '                           tx=elements * chunks.width * rows\n',
             '                           tx=elements * chunks.width * chunks.rows\n', 1)),
        ("a trip's rounds of chunks counted from the ring's first",
         sub(ME_SECTION, "        return _index(trip.builder, 'mul', _trip_count(trip),\n                      len(self.order), 'ic')\n",
             '        return 0\n', 1)),
        ("wgmma's blocks written out reading a chunk before it lands",
         sub(ME_SECTION, '                if take:\n                    chunks.take(trip, cslot, cparity)\n',
             '                if False:\n                    chunks.take(trip, cslot, cparity)\n', 1)),
        ("wgmma's blocks written out giving a chunk back at its first",
         sub(ME_SECTION, '            if chunks is not None and give:\n',
             '            if chunks is not None and take:\n', 1)),
        ("wgmma's group loop reading a chunk before it lands",
         sub(ME_SECTION, '            ichunks.take(trip, cslot, cparity)\n',
             '', 1)),
        ("wgmma's group loop a round a block",
         sub(ME_SECTION, "        rounds = trip.table('tq', [r[1] for r in reads_of])\n",
             "        rounds = trip.table('tq', list(range(len(reads_of))))\n", 1)),
        ("wgmma's group loop giving a chunk back every block",
         sub(ME_SECTION, "        gives = trip.table('tr', [int(r[3]) for r in reads_of])\n",
             "        gives = trip.table('tr', [1 for r in reads_of])\n", 1)),
        ("wgmma's input slot back behind the blocks with I in chunks",
         sub(ME_SECTION, '    if trip.chunks is not None:\n        # I streams in chunks through a ring of its own: the input slot\n',
             '    if False:\n        # I streams in chunks through a ring of its own: the input slot\n', 1)),
        ("tcgen05's bands keeping every chunk",
         sub(ME_SECTION, '                                   (cat, chunks.row(b, h)))\n                chunks.release(trip, cslot)\n',
             '                                   (cat, chunks.row(b, h)))\n', 1)),
        ("tcgen05's bands from the chunk's first block",
         sub(ME_SECTION, "                start = b.op('add', INDEX, lo, b.op('rem', INDEX, b.op(\n",
             "                start = b.op('add', INDEX, band, b.op('rem', INDEX, b.op(\n", 1)),
        ("tcgen05's bands on past the chunk",
         sub(ME_SECTION, "                end = b.op('min', INDEX, b.op('add', INDEX, lo, per,\n                                               hint='he'), self.blocks,\n                           hint='he')\n",
             '                end = self.blocks\n', 1)),
        ("tcgen05's bands reading a chunk before it lands",
         sub(ME_SECTION, "                chunks.take(trip, cslot, cparity)\n                lo = b.op('mul', INDEX, h, per, hint='hl')\n",
             "                lo = b.op('mul', INDEX, h, per, hint='hl')\n", 1)),
        ("tcgen05's written-out bands giving a chunk back at its first",
         sub(ME_SECTION, '                    if chunks is not None and (j % per == per - 1\n',
             '                    if chunks is not None and (j % per == 0\n', 1)),
        ("tcgen05's input slot back behind the blocks with I in chunks",
         sub(ME_SECTION, '            held = fold.rows(trip, M)\n            if trip.chunks is not None:\n',
             '            held = fold.rows(trip, M)\n            if False:\n', 1)),
    ]),
    'foldslots': ('tests/test_three_roles.py tests/test_hiorder_tile.py -n 6', [
        ("the bands' slots of A in turn between roles",
         sub(ME_SECTION, "        if named:\n            # Between roles, each slot one band's (`_fold_bands`): a slot's\n",
             "        if False:\n            # Between roles, each slot one band's (`_fold_bands`): a slot's\n", 1)),
        ("a slot of A more than the bands own alike",
         sub(ME_SECTION, '            self.slots = bands * (self.slots // bands)\n',
             '            self.slots = bands * (self.slots // bands) + 1\n', 1)),
        ("the bands counted in eights of the element warps",
         sub(ME_SECTION, '    return max(1, trip.group.elements // 4)\n',
             '    return max(1, trip.group.elements // 8)\n', 1)),
        ("the tile's bands past A's slots",
         sub(ME_GROUP, "                                TILE_BANDS)), aslots)\n",
             "                                TILE_BANDS)), 4)\n", 1)),
        ("the tile's slots of A past the bands' own",
         sub(ME_GROUP, '        owned = bands * (aslots // bands)\n',
             '        owned = aslots\n', 1)),
    ]),
    'hiout': ('tests/test_hiorder_tile.py -n 6', [
        ("wgmma's staged rows at the step's first row of the output",
         sub(ME_SECTION, '    shift = step.rows[0] - first - lo\n    count = _round_up(phi - plo, 8) // 2\n',
             '    shift = 0\n    count = _round_up(phi - plo, 8) // 2\n', 1)),
        ("wgmma's staged rows no cell of the pass is left as they were",
         sub(ME_SECTION, '                if blanks:\n                    with b.if_(lead):\n',
             '                if False:\n                    with b.if_(lead):\n', 1)),
        ("wgmma's staged rows not fenced for the async proxy",
         sub(ME_SECTION, "            b.fence(FenceKind.PROXY)\n            b.barrier(Participants.WAVE)\n"
                         "            local = _index(b, 'add', b.op('add', INDEX, b.op(\n",
             "            b.barrier(Participants.WAVE)\n"
             "            local = _index(b, 'add', b.op('add', INDEX, b.op(\n", 1)),
        ("a round's reductions not waited for on wgmma",
         sub(ME_SECTION, "            # it; the warp's barrier hands them to its next round's stores.\n            b.wait(token)\n",
             "            # it; the warp's barrier hands them to its next round's stores.\n", 1)),
        # Not "the warpgroup not meeting behind wgmma's last round": without
        # that barrier PIR's barrier pass places the warpgroup's own ahead of
        # the next blocks' writes of A's slots -- an equivalent mutant.
        ("a masked element's row added on wgmma",
         sub(ME_SECTION, "                'and', BOOL, inside, held, hint='issue'), hint='issue')\n",
             "                'and', BOOL, inside, inside, hint='issue'), hint='issue')\n", 1)),
        ("every quad staging its rows in every round on wgmma",
         sub(ME_SECTION, "            mine = b.op('and', BOOL, b.op('ge', BOOL, quad, g0, hint='qr'),\n",
             "            mine = b.op('and', BOOL, b.op('ge', BOOL, quad, 0, hint='qr'),\n", 1)),
        ("wgmma's staged rows an even number of sixteen bytes apart",
         sub(ME_GROUP, '    stride = _round(max(hi - lo, unit), unit)\n    if (stride // unit) % 2 == 0:\n'
                       '        stride += unit\n',
             '    stride = _round(max(hi - lo, unit), unit)\n', 1)),
        ("a pass's rows added at the output's first on wgmma",
         sub(ME_SECTION, '                                  dst_index=(_address(b, tensor, first + lo,\n',
             '                                  dst_index=(_address(b, tensor, first,\n', 1)),
        ("wgmma's tile declining the bulk epilogue",
         sub(ME_GROUP, "        return 'bulk' if output_asked(context) == 'bulk' else 'red'\n",
             "        return 'red'\n", 1)),
        ("wgmma's staged rows counted in shared memory",
         sub(ME_GROUP, "        if section.tile is not None and section.tile.engine == 'wgmma':\n"
                       "            # Staged in the warpgroups' slots of A (`wgmma_bulk_geometry`).\n"
                       "            continue\n", '', 1)),
    ]),
    # wgmma's tile taking I whole where it fits, in chunks where it does not
    # (`Options.matrix_input_chunks` `auto`, `element_group.tile_plan`); the
    # tests of the plan's I alone.
    'hiwhole': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_wgmma_takes_i_whole_where_it_keeps_the_elements',
        'test_wgmma_at_high_orders',
        'test_on_wgmma_two_consumer_warpgroups_of_seven_elements',
        'test_one_consumer_warpgroup_where_the_options_say_so',
        'test_the_chunk_ring_s_text',
        'test_i_in_chunks_where_it_has_more_rows_than_one',
        'test_the_groups_option_defaults_to_what_each_engine_measured',
        'test_the_rings_hand_over_between_the_roles',
        )) + ' -n 6', [
        ("wgmma's auto in chunks",
         sub(ME_GROUP, '        if chunk and chunks_asked(context) == 0:\n', '        if False:\n', 1)),
        ("wgmma's auto whole where whole fits no group",
         sub(ME_GROUP, '            if whole[0] is not None and (\n                    chosen[0] is None\n'
             '                    or whole[0].elements >= chosen[0].elements):\n                return whole\n',
             '            if True:\n                return whole\n', 1)),
        ("wgmma's chunks asked taken whole first",
         sub(ME_GROUP, '        if chunk and chunks_asked(context) == 0:\n',
             '        if chunk and chunks_asked(context) >= 0:\n', 1)),
        ("wgmma's chunks without their ring's slots",
         sub(ME_GROUP, '                                  (chunk, cslots), split)\n',
             '                                  (chunk, 0), split)\n', 1)),
    ]),
    # The high-order tile's mma warp on tcgen05 issuing by the lane
    # elect.sync picks, the trip in one branch of its own (`Options.
    # matrix_issue` `elect`, `element_group.tile_issue`, `kernel_eval.
    # Interp._elect`).
    # The tests of the issue alone: its mutants reach nothing the
    # tile's other tests build.
    'hiissue': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_the_issue_options_parse',
        'test_the_issue_the_options_ask_for',
        'test_the_tables_the_options_ask_for',
        'test_the_loop_s_tables_in_constant_memory',
        'test_the_elect_issue_text',
        'test_the_oracle_elects_a_converged_warp_s_lowest_lane',
        'test_the_elect_issue_on_the_oracle',
        'test_the_elect_issue_over_o8_s_blocks_on_the_oracle',
        'test_the_elect_issue_builds',
        )) + ' -n 4', [
        ("the issue the first lane's under elect",
         sub(ME_GROUP, "    return 'elect' if asked == 'auto' else asked\n",
             "    return 'elect' if asked == 'auto' else 'thread'\n", 1)),
        ("wgmma's tile taking elect",
         sub(ME_GROUP, "    if engine != 'tcgen05':\n        return 'thread'\n    asked = issue_asked(context)\n",
             "    asked = issue_asked(context)\n", 1)),
        ("thread by default",
         sub(OPTIONS, "declare('matrix_issue',\n        default='auto',\n",
             "declare('matrix_issue',\n        default='thread',\n", 1)),
        ("the elected lane's trip in no branch of its own",
         sub(ME_SECTION, '                branch = b.if_(issue)\n',
             '                branch = contextlib.nullcontext()\n', 1)),
        ("the branch the first lane's under elect",
         sub(ME_SECTION, "                issue = b.rawexpr('tensorforge::electOne()', type_=BOOL,\n"
                         "                                  hint='elect', uniform=Uniformity.LANE,\n"
                         "                                  crosslane=True)\n",
             '                issue = lane0\n', 1)),
        ("the group loop's products under the first lane's predicate",
         sub(ME_SECTION, '                    _tcgen05_groups(trip, step, fold, operator, base, trips,\n'
                         '                                    issue, d_base=dbase)\n',
             '                    _tcgen05_groups(trip, step, fold, operator, base, trips,\n'
                         '                                    lane0, d_base=dbase)\n', 1)),
        # Not "B's last chunks given back by the first lane": the tile's
        # hold on tcgen05 is 1, and no chunk is left behind the blocks to
        # give back -- an equivalent mutant.
        ("D's commit by the first lane",
         sub(ME_SECTION, "                b.commit_group('tcgen05', object=dring, issue=issue,\n",
             "                b.commit_group('tcgen05', object=dring, issue=lane0,\n", 1)),
        ("every lane elected on the device",
         sub(CUDA_H, '               "elect.sync _|e, 0xffffffff;\\n"\n',
             '               "setp.eq.u32 e, 0, 0;\\n"\n', 1)),
        ("the oracle electing the warp's highest lane",
         sub(ORACLE, "            picked = run.wave_cache[('elect', warp)] = min(lanes)\n",
             "            picked = run.wave_cache[('elect', warp)] = max(lanes)\n", 1)),
        ("the oracle electing in a warp short of lanes",
         sub(ORACLE, "            if len(lanes) != Races.WARP:\n",
             "            if not lanes:\n", 1)),
        ("the oracle electing every lane",
         sub(ORACLE, '        return self.lane == picked\n', '        return True\n', 1)),
        ("the oracle not reading the elect",
         sub(ORACLE, "    e = re.sub(r'\\btensorforge::electOne\\s*\\(\\s*\\)', 'ELECT()', e)\n", '', 1)),
        ("the comment silent on the elect",
         sub(ME_GROUP, "        out += (' -- the lane elect.sync picks, the trip in one branch of '\n"
                       "                'its own')\n",
             "        out += ''\n", 1)),
        ("wgmma's tile silent on the elect it declines",
         sub(ME_GROUP, "    if asked not in ('auto', section.tile.issue):\n",
             '    if False:\n', 1)),
        ("the group loop's tables in global memory under constant",
         sub(ME_GROUP, "    return 'constant' if asked == 'auto' else asked\n",
             "    return 'constant' if asked == 'auto' else 'device'\n", 1)),
        ("wgmma's loop taking constant tables",
         sub(ME_GROUP, "    if engine != 'tcgen05' or groups != 'loop':\n",
             "    if groups != 'loop':\n", 1)),
        ("the written-out blocks taking constant tables",
         sub(ME_GROUP, "    if engine != 'tcgen05' or groups != 'loop':\n",
             "    if engine != 'tcgen05':\n", 1)),
        ("wgmma's tile silent on the tables it declines",
         sub(ME_GROUP, "    if tables not in ('auto', 'device'):\n", '    if False:\n', 1)),
        ("the comment silent on the constant tables",
         sub(ME_GROUP, "            f'width' + (', its tables in constant memory'\n",
             "            f'width' + (''\n", 1)),
        ("the group loop reading its tables from global memory",
         sub(ME_SECTION, "    space = 'constant' if trip.section.tile.tables == 'constant' else None\n",
             '    space = None\n', 1)),
        ("the constant tables named as global memory's",
         sub(ME_SECTION, "    if space == 'constant':\n        prefix += 'c'\n", '', 1)),
        ("the definitions dropping a table's space",
         sub(GEN, '      space = entry[3] if len(entry) > 3 else None\n', '      space = None\n', 1)),
        ("CUDA's constant tables in global memory",
         sub(CUDA_LEXIC, "    storage = '__constant__' if space == 'constant' else '__device__'\n",
             "    storage = '__device__'\n", 1)),
    ]),
    # The high-order tile's rings on tcgen05 numbered by the trip, the group
    # loop written out a slot of both at a time, the slots numbers in it
    # (`Options.matrix_slots` `trip`, `element_group.tile_slots`,
    # `tile_depth`, `multi_element._OperatorRing._by_trip`, `_Fold.round_at`).
    # The tests of the numbering alone, as `hiissue`'s.
    'hislots': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_the_issue_options_parse',
        'test_the_slots_the_options_ask_for',
        'test_the_ring_model_numbers_b_s_ring_by_the_trip',
        'test_the_slots_by_the_trip_text',
        'test_the_slots_by_the_trip_on_the_oracle',
        'test_the_slots_by_the_trip_over_o8_s_blocks_on_the_oracle',
        'test_the_slots_by_the_trip_build',
        )) + ' -n 6', [
        ("B's ring by its rounds under trip",
         sub(ME_GROUP, "    return slots_asked(context) if engine == 'tcgen05' else 'round'\n",
             "    return 'round'\n", 1)),
        ("wgmma's tile taking trip",
         sub(ME_GROUP, "    return slots_asked(context) if engine == 'tcgen05' else 'round'\n",
             '    return slots_asked(context)\n', 1)),
        ("trip by default",
         sub(OPTIONS, "declare('matrix_slots',\n        default='round',\n",
             "declare('matrix_slots',\n        default='trip',\n", 1)),
        ("the group loop's body once under trip",
         sub(ME_GROUP, '    return math.lcm(tile.aslots, max(1, section.ring_slots))\n',
             '    return 1\n', 1)),
        ("the group loop written out by A's slots alone",
         sub(ME_GROUP, '    return math.lcm(tile.aslots, max(1, section.ring_slots))\n',
             '    return tile.aslots\n', 1)),
        ("B's slot the first where its block's is a number",
         sub(ME_SECTION, '            s_ = chunk % slots\n', '            s_ = 0\n', 1)),
        ("B's parity without the trip's rounds",
         sub(ME_SECTION, '            uses = -(-(count - s_) // slots)\n', '            uses = 0\n', 1)),
        ("B's parity without the loop's base",
         sub(ME_SECTION, "                b, 'add', b.op('div', INDEX, i, slots, hint='bkr'),\n",
             "                b, 'add', 0,\n", 1)),
        ("A's parity without the trip's rounds in the written-out loop",
         sub(ME_SECTION, '        s_ = offset % self.slots\n        uses = -(-(self.blocks - s_) // self.slots)\n',
             '        s_ = offset % self.slots\n        uses = 0\n', 1)),
        ("A's parity without the loop's base",
         sub(ME_SECTION, "        within = _index(b, 'add', b.op('div', INDEX, base, self.slots,\n",
             "        within = _index(b, 'add', b.op('mul', INDEX, base, 0,\n", 1)),
        ("the bodies past the last block unguarded",
         sub(ME_SECTION, '            past = count % depth and offset >= count % depth\n',
             '            past = False\n', 1)),
        ("the written-out loop stepping a block at a time",
         sub(ME_SECTION, "    with b.for_(0, count, depth, unroll=1, hint='g') as loop:\n",
             "    with b.for_(0, count, 1, unroll=1, hint='g') as loop:\n", 1)),
        ("B's ring by its rounds in the lowering under trip",
         sub(ME_SECTION, "        if tile is not None and tile.slots == 'trip':\n"
                         "            return self._by_trip(trip, i, offset)\n", '', 1)),
        ("the comment silent on B's numbering",
         sub(ME_GROUP, "    return ', block j its slot j modulo the slots every trip, as A\\'s'\n",
             "    return ''\n", 1)),
        ("the comment silent on the loop's bodies",
         sub(ME_GROUP, "    return f', its body {depth} times, a slot of the rings\\' each'\n",
             "    return ''\n", 1)),
        ("wgmma's tile silent on the numbering it declines",
         sub(ME_GROUP, '    if slots != section.tile.slots:\n', '    if False:\n', 1)),
        ("the ring model's two sides numbering alike",
         sub(Path('tests/ring_model.py'),
             '    made, used = ((numbering, numbering) if isinstance(numbering, str)\n',
             '    made, used = ((numbering, numbering) if True\n', 1)),
    ]),
    # A's ring and B's as one on tcgen05's tile, a wait and a commit a block
    # (`Options.matrix_handoffs` `one`, `TileRows.handoffs`, `_Fold.shared`,
    # `engines.RingSpec.producers`), and the mma warp's waits by a
    # suspend-time hint and by test_wait (`Options.matrix_wait`,
    # `engines.RING_WAIT_FORMS`).
    'hihandoff': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_the_issue_options_parse',
        'test_the_handoffs_the_options_ask_for',
        'test_one_ring_for_a_and_b_text',
        'test_one_ring_hands_over_between_its_roles',
        'test_one_ring_s_wait_makes_b_s_slot_visible',
        'test_the_wait_forms_text',
        'test_a_ring_s_wait_by_a_form_of_its_own',
        'test_one_ring_for_a_and_b_on_the_oracle',
        )) + ' -n 6', [
        ('one ring declined on tcgen05',
         sub(ME_GROUP, "    return handoffs_asked(context) if engine == 'tcgen05' else 'two'\n",
             "    return 'two'\n", 1)),
        ("wgmma's tile taking one ring",
         sub(ME_GROUP, "    return handoffs_asked(context) if engine == 'tcgen05' else 'two'\n",
             '    return handoffs_asked(context)\n', 1)),
        ('the wait asked declined on tcgen05',
         sub(ME_GROUP, "    return wait_asked(context) if engine == 'tcgen05' else 'try'\n",
             "    return 'try'\n", 1)),
        ("wgmma's tile taking the wait asked",
         sub(ME_GROUP, "    return wait_asked(context) if engine == 'tcgen05' else 'try'\n",
             '    return wait_asked(context)\n', 1)),
        ('one ring by default',
         sub(OPTIONS, "declare('matrix_handoffs',\n        default='two',\n",
             "declare('matrix_handoffs',\n        default='one',\n", 1)),
        ('a suspended wait by default',
         sub(OPTIONS, "declare('matrix_wait',\n        default='try',\n",
             "declare('matrix_wait',\n        default='suspend',\n", 1)),
        ("the handoffs' parse taking any word",
         sub(OPTIONS, '  if value not in MATRIX_HANDOFFS:\n',
             '  if False:\n', 1)),
        ("the wait's parse taking any word",
         sub(OPTIONS, '  if value not in MATRIX_WAITS:\n',
             '  if False:\n', 1)),
        ("one ring with B's numbered by its rounds",
         sub(ME_GROUP, "                        slots=('trip' if handoffs == 'one'\n",
             "                        slots=('round' if handoffs == 'one'\n", 1)),
        ("one ring with B's slots as the plan tries them",
         sub(ME_GROUP, "        for operators in ((owned,) if handoffs == 'one'\n",
             "        for operators in (operator_slots_tried(context) if handoffs == 'one'\n", 1)),
        ('the comment silent on the one ring',
         sub(ME_GROUP, "    if tile.handoffs == 'one':\n        return (",
             '    if False:\n        return (', 1)),
        ('the comment silent on the suspended wait',
         sub(ME_GROUP, "        out += ', waiting by try_wait with a suspend-time hint'\n",
             "        out += ''\n", 1)),
        ('the comment silent on the test_wait spin',
         sub(ME_GROUP, "        out += ', waiting by test_wait in a spin'\n",
             "        out += ''\n", 1)),
        ("wgmma's tile silent on the handoffs it declines",
         sub(ME_GROUP, '    if handoffs != section.tile.handoffs:\n',
             '    if False:\n', 1)),
        ("wgmma's tile silent on the wait it declines",
         sub(ME_GROUP, '    if wait != section.tile.wait:\n',
             '    if False:\n', 1)),
        ("the one ring's full side the band's alone",
         sub(ME_SECTION, '                    full = 128 + 1\n',
             '                    full = 128\n', 1)),
        ("the one ring's full side the operator warp's alone",
         sub(ME_SECTION, '                    full = 128 + 1\n',
             '                    full = 1\n', 1)),
        ("the one ring's producer the operator warp alone",
         sub(ME_SECTION, "                    named = dict(producer=('star', 'operator'),\n",
             "                    named = dict(producer='operator',\n", 1)),
        ("A's own ring kept under one",
         sub(ME_SECTION, "        self.shared = (section.tile is not None\n                       and section.tile.handoffs == 'one')\n",
             '        self.shared = False\n', 1)),
        ("A's waits and commits on a ring of their own beside the one",
         sub(ME_SECTION, '            self.areas = self.ring.ring\n',
             '            self.areas = _fold_ring(trip, step, self.slots, named)\n', 1)),
        ("the one wait not making B's slot visible in the written-out blocks",
         sub(ME_SECTION, '                        writes=[ring.storage] if self.shared else (),\n',
             '                        writes=(),\n', 1)),
        ("the one wait not making B's slot visible in the loop",
         sub(ME_SECTION, '                    writes=[ring.storage] if fold.shared else (), form=form)\n',
             '                    writes=(), form=form)\n', 1)),
        ("B's wait of its own kept in the loop under one",
         sub(ME_SECTION, '    if not fold.shared:\n        with b.if_(issue):\n',
             '    if True:\n        with b.if_(issue):\n', 1)),
        ("B's wait of its own kept in the written-out blocks under one",
         sub(ME_SECTION, '                              wait=not self.shared, form=form)\n',
             '                              wait=True, form=form)\n', 1)),
        ("the elected lane's wait for B taken where none is asked",
         sub(ME_SECTION, '        elif wait:\n            with b.if_(issue):\n',
             '        else:\n            with b.if_(issue):\n', 1)),
        ("B's slot given back besides the one commit in the loop",
         sub(ME_SECTION, "    if fold.shared:\n        # The one commit gives B's slot back with A's.\n        return\n",
             "    if False:\n        # The one commit gives B's slot back with A's.\n        return\n", 1)),
        ("B's slots given back besides the one commit in the written-out blocks",
         sub(ME_SECTION, '                        if j >= hold - 1 and not fold.shared:\n',
             '                        if j >= hold - 1:\n', 1)),
        # Not "B's last slots given back besides the one commit": the tile's
        # hold on tcgen05 is 1, and no slot of B's is left behind the blocks
        # to give back -- an equivalent mutant.
        ("the mma warp's waits by try_wait again whatever is asked",
         sub(ME_SECTION, '    return tile.wait\n',
             '    return None\n', 1)),
        ("D's slot back by try_wait again",
         sub(ME_SECTION, '                    b.ring_acquire(dring, dslot, dparity,\n                                   form=_wait_form(trip))\n',
             '                    b.ring_acquire(dring, dslot, dparity)\n', 1)),
        ("A's wait by try_wait again in the loop",
         sub(ME_SECTION, '                    writes=[ring.storage] if fold.shared else (), form=form)\n',
             '                    writes=[ring.storage] if fold.shared else ())\n', 1)),
        ("A's wait by try_wait again in the written-out blocks",
         sub(ME_SECTION, '                        writes=[ring.storage] if self.shared else (),\n                        form=form)\n',
             '                        writes=[ring.storage] if self.shared else ())\n', 1)),
        ("B's wait by try_wait again in the loop",
         sub(ME_SECTION, '            b.ring_take(ring.ring, bslot, bparity, writes=[ring.storage],\n                        form=form)\n',
             '            b.ring_take(ring.ring, bslot, bparity, writes=[ring.storage])\n', 1)),
        ("B's wait by try_wait again in the written-out blocks",
         sub(ME_SECTION, '        return [(piece, 0) for piece in ring.take(trip, j, base, issue,\n                                                  wait=wait, form=form)]\n',
             '        return [(piece, 0) for piece in ring.take(trip, j, base, issue,\n                                                  wait=wait)]\n', 1)),
        ("the elected lane's wait for B by try_wait again",
         sub(ME_SECTION, '                b.ring_take(self.ring, slot, parity, writes=[self.storage],\n                            form=form)\n',
             '                b.ring_take(self.ring, slot, parity, writes=[self.storage])\n', 1)),
        ("a wait's form left off its statement",
         sub(ENGINES, "        attrs += (('form', form),)\n",
             '        attrs += ()\n', 1)),
        ("a wait's form spelled as try_wait again",
         sub(ENGINES, "    wait = RING_WAIT_FORMS.get(s.attr('form'), 'mbarrierWait')\n",
             "    wait = 'mbarrierWait'\n", 1)),
        ('a wait by a form it has not let through',
         sub(ENGINES, '        if form not in RING_WAIT_FORMS:\n',
             '        if False:\n', 1)),
        ("the suspended wait spelled as test_wait's",
         sub(ENGINES, "RING_WAIT_FORMS = {'suspend': 'mbarrierWaitSuspend', 'test': 'mbarrierWaitTest'}\n",
             "RING_WAIT_FORMS = {'suspend': 'mbarrierWaitTest', 'test': 'mbarrierWaitTest'}\n", 1)),
        ("the builder's take dropping its form",
         sub(BUILD, "        return self.ring_wait(ring, 'full', slot, parity, writes=writes,\n                              reads=reads, form=form)\n",
             "        return self.ring_wait(ring, 'full', slot, parity, writes=writes,\n                              reads=reads)\n", 1)),
        ("the builder's acquire dropping its form",
         sub(BUILD, "            'sub', INDEX, 1, parity, hint='free'), writes=writes, reads=reads,\n            form=form)\n",
             "            'sub', INDEX, 1, parity, hint='free'), writes=writes, reads=reads)\n", 1)),
        ("the builder's wait dropping its form",
         sub(BUILD, '                                           accesses, form=form))\n',
             '                                           accesses))\n', 1)),
        ("a ring's second producer refused",
         sub(ENGINES, '        return tuple(self.producer)\n',
             '        return tuple(self.producer[:1])\n', 1)),
        ("a ring's producers compared as one",
         sub(ENGINES, '        if producer and role not in self.producers:\n',
             '        if producer and role != self.producer:\n', 1)),
        ('the oracle not reading the wait forms',
         sub(ORACLE, "    rf'^tensorforge::(?:mbarrier|ldsRing)Wait(?:Suspend|Test)?\\s*\\(\\s*{_MB}'\n",
             "    rf'^tensorforge::(?:mbarrier|ldsRing)Wait\\s*\\(\\s*{_MB}'\n", 1)),
    ]),
    # The device's waits of `Options.matrix_wait` (`cuda.h`'s
    # `mbarrierWaitSuspend` and `mbarrierWaitTest`), read back from the
    # build's SASS.
    'hiwaitbuild': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_one_ring_build',
        'test_the_wait_forms_build',
        )) + ' -n 3', [
        ('the suspended wait without its hint',
         sub(CUDA_H, '                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n"\n',
             '                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n"\n', 1)),
        ("the suspended wait's hint nothing",
         sub(CUDA_H, '                   "r"(0x989680u)\n',
             '                   "r"(0u)\n', 1)),
        ("test_wait's spin a try_wait",
         sub(CUDA_H, '                 "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\n"\n',
             '                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n"\n', 1)),
    ]),
    # The tile's bulk copies of I by the lane elect.sync picks, every
    # element's (`Options.matrix_input_issue` `elect`, `TileRows.inputs`,
    # `multi_element._input_issue`, `_input_issuers`), and the next trip's I
    # asked of L2 a trip ahead (`Options.matrix_input_ahead` `l2`,
    # `TileRows.ahead`, `batch_loop.AHEAD_KEY`, `_reach_ahead`,
    # `_prefetch_ahead`).
    'hiinputs': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_the_input_issue_option_parses',
        'test_the_input_issue_the_options_ask_for',
        'test_the_input_issue_text',
        'test_the_input_ahead_the_options_ask_for',
        'test_the_input_ahead_text',
        'test_the_input_issue_on_the_oracle',
        )) + ' -n 6', [
        ("each element's lane's copies by default",
         sub(OPTIONS, "declare('matrix_input_issue',\n        default='auto',\n",
             "declare('matrix_input_issue',\n        default='lane',\n", 1)),
        ("the input issue's parse taking any word",
         sub(OPTIONS, '  if value not in MATRIX_INPUT_ISSUES:\n',
             '  if False:\n', 1)),
        ("the elected lane's copies declined",
         sub(ME_GROUP, "        return 'elect'\n    return asked\n",
             "        return 'elect'\n    return 'lane'\n", 1)),
        ("wgmma's producer not taking the elected lane",
         sub(ME_GROUP, "                        inputs=tile_input_issue('wgmma', context, chunk),\n",
             "                        inputs='lane',\n", 1)),
        ("tcgen05's input warp not taking the elected lane",
         sub(ME_GROUP, "                        inputs=tile_input_issue('tcgen05', context, chunk),\n",
             "                        inputs='lane',\n", 1)),
        ("the comment silent on the elected lane's copies",
         sub(ME_GROUP, "    if tile.inputs == 'elect':\n        out += ",
             '    if False:\n        out += ', 1)),
        ('no lane elected for the copies',
         sub(ME_SECTION, "    if tile is None or tile.inputs != 'elect':\n        return None\n",
             '    if True:\n        return None\n', 1)),
        ("every element's copies into the first element's slot",
         sub(ME_SECTION, '                                     section.dtype), e * per_element, issue))\n',
             '                                     section.dtype), 0, issue))\n', 1)),
        ("the elected lane's elements past the batch read",
         sub(ME_SECTION, "        chosen = builder.op('select', SIZE, active_of(builder, element),\n                            element, group, hint='e')\n",
             '        chosen = element\n', 1)),
        ("the group's last element left uncopied",
         sub(ME_SECTION, "    for e in range(elements):\n        element = builder.op('add', SIZE, group, e, hint='e')\n",
             "    for e in range(elements - 1):\n        element = builder.op('add', SIZE, group, e, hint='e')\n", 1)),
        ("the chunks' bytes announced by the first lane under elect",
         sub(ME_SECTION, '        first = issue if issue is not None else b.op(\n',
             '        first = b.op(\n', 1)),
        ("the input ring's bytes announced by the first lane under elect",
         sub(ME_SECTION, '        b.ring_publish(ring, slot, issue if issue is not None else b.op(\n',
             '        b.ring_publish(ring, slot, b.op(\n', 1)),
        ("the next trip's I asked of L2 by default",
         sub(OPTIONS, "declare('matrix_input_ahead',\n        default='off',\n",
             "declare('matrix_input_ahead',\n        default='l2',\n", 1)),
        ("the look-ahead's parse taking any word",
         sub(OPTIONS, '  if value not in MATRIX_INPUT_AHEADS:\n',
             '  if False:\n', 1)),
        ('the look-ahead declined everywhere',
         sub(ME_GROUP, "    return input_ahead_asked(context) if schedule == 'static' else 'off'\n",
             "    return 'off'\n", 1)),
        ('the look-ahead taken where the tiles go by claims',
         sub(ME_GROUP, "    return input_ahead_asked(context) if schedule == 'static' else 'off'\n",
             '    return input_ahead_asked(context)\n', 1)),
        ('the comment silent on the look-ahead',
         sub(ME_GROUP, "    if tile.ahead == 'l2':\n        out += ",
             '    if False:\n        out += ', 1)),
        ('the comment silent on the look-ahead it declines',
         sub(ME_GROUP, '    if asked == section.tile.ahead:\n        return []\n',
             '    if True:\n        return []\n', 1)),
        ('no pointer of the next trip loaded',
         sub(ME_SECTION, "        if tile is None or tile.ahead != 'l2':\n            return None\n",
             '        if True:\n            return None\n', 1)),
        ("this trip's group asked for again",
         sub(BATCHLOOP, "        ahead = writer.op('add', SIZE, group, step, hint='gn')\n",
             "        ahead = writer.op('add', SIZE, group, 0, hint='gn')\n", 1)),
        ("the next trip's group past the batch's end",
         sub(BATCHLOOP, "        return writer.op('select', SIZE, inside, ahead, group, hint='gn')\n",
             '        return ahead\n', 1)),
        ('every other line of I asked of L2',
         sub(ME_SECTION, '        line = max(1, 128 // self._group.section.dtype.size())\n',
             '        line = max(1, 256 // self._group.section.dtype.size())\n', 1)),
        ('the hints of every lane',
         sub(ME_SECTION, "                               level='l2', predicate=mine)\n",
             "                               level='l2', predicate=None)\n", 1)),
        ("every lane the next group's first element",
         sub(ME_SECTION, "        element = b.op('add', SIZE, group, lane, hint='en')\n",
             "        element = b.op('add', SIZE, group, 0, hint='en')\n", 1)),
    ]),
    # The elected lane's copies read back from the builds.
    'hiinputsbuild': ('tests/test_hiorder_tile.py::test_the_input_issue_builds -n 2', [
        ("the elected lane's pointers held over the chunks' rounds",
         sub(ME_SECTION, '        once = issuers() if issue is None else None\n',
             '        once = issuers()\n', 1)),
    ]),
    # Scaled products (H10-1, `element_group.Product.scalar`): yateto's
    # alpha classified, the lanes form and its slot form scaling each
    # product by its factor -- a number folded or multiplied in, a scalar
    # handed to the kernel multiplied into the operand -- and the other
    # forms refusing it.
    'scaledproducts': ('tests/test_scaled_products.py -n 6', [
        ("a scaled product's factor dropped by the classification",
         sub(ME_GROUP, "        products.append(Product(op, kind, first, second, op.dest, op.add,\n"
                       "                                scalar=factor))\n",
             "        products.append(Product(op, kind, first, second, op.dest, op.add,\n"
             "                                scalar=None))\n", 1)),
        ("a scaled product refused as before",
         sub(ME_GROUP, "        factor = _product_factor(op)\n        if len(op.ops) != (2 if factor is None else 3):\n",
             "        factor = None\n        if len(op.ops) != (2 if factor is None else 3):\n", 1)),
        ("the products' factors handed to the kernel not among the section's scalars",
         sub(ME_GROUP, "        if p.scalar is not None and not any(\n"
                       "                t is p.scalar.tensor for t in scalars):\n"
                       "            scalars.append(p.scalar.tensor)\n",
             "", 1)),
        ("the warp form takes a scaled product",
         sub(ME_GROUP, "    scaled = scaled_product(section)\n    if scaled is not None:\n"
                       "        # The lanes form and its slot form scale a product by its factor\n",
             "    scaled = None\n    if scaled is not None:\n"
             "        # The lanes form and its slot form scale a product by its factor\n", 1)),
        ("the lanes form's mixing without its factor",
         sub(ME_SECTION, "                if p.scalar is not None:\n"
                         "                    # A scaled product: its factor in the small operand's\n",
             "                if False:\n"
             "                    # A scaled product: its factor in the small operand's\n", 1)),
        ("the slot form's mixing without its factor",
         sub(ME_SECTION, "                if p.scalar is not None:\n"
                         "                    # A scaled product: its factor in the lane's\n",
             "                if False:\n"
             "                    # A scaled product: its factor in the lane's\n", 1)),
        ("an operator product's factor handed to the kernel not multiplied in",
         sub(ME_SECTION, "                if scaled and not folded:\n"
                         "                    x = self.scaled(product, k, x)\n",
             "", 1)),
        ("an operator product's number not folded with its factor",
         sub(ME_SECTION, "                    v = self.number(product, i, k, value * _factor_value(\n"
                         "                        product) if folded else value)\n",
             "                    v = self.number(product, i, k, value)\n", 1)),
        ("a folded factor multiplied in besides",
         sub(ME_SECTION, "                if scaled and not folded:\n"
                         "                    x = self.scaled(product, k, x)\n",
             "                if scaled:\n"
             "                    x = self.scaled(product, k, x)\n", 1)),
        ("one factor for every product",
         sub(ME_SECTION, "        key = ('factor', id(product.scalar.tensor))\n",
             "        key = ('factor', 0)\n", 1)),
        ("a scaled operand taken for every contraction index",
         sub(ME_SECTION, "        key = (id(product), k, self.slot)\n        if key not in self.times:\n",
             "        key = (id(product), self.slot)\n        if key not in self.times:\n", 1)),
    ]),
    # Scaled products in the high-order tile (H10-2): the factors of a folded
    # product's star step and of the product itself in its A
    # (`compute.multi_element._star_numbers`, `_star_factor`), on both
    # engines, and the tile taking a scaled section.
    'scaledtile': ('tests/test_scaled_products.py -n 6', [
        ("the tile refuses a scaled product again",
         sub(ME_GROUP, "    a whole element, its columns at most 64.\"\"\"\n"
                       "    if section.dtype is not Datatype.F32:\n",
             "    a whole element, its columns at most 64.\"\"\"\n"
             "    if scaled_product(section) is not None:\n        return 'scaled'\n"
             "    if section.dtype is not Datatype.F32:\n", 1)),
        ("the folded A without its factors",
         sub(ME_SECTION, "        factor = _star_factor(trip, m, p)\n        if factor is not None:\n",
             "        factor = _star_factor(trip, m, p)\n        if False:\n", 1)),
        ("the star step's factor dropped from the folded A",
         sub(ME_SECTION, "    factors = [_scalar(trip, p.scalar.tensor) for p in (mixing, product)\n",
             "    factors = [_scalar(trip, p.scalar.tensor) for p in (product,)\n", 1)),
        ("the product's own factor dropped from the folded A",
         sub(ME_SECTION, "    factors = [_scalar(trip, p.scalar.tensor) for p in (mixing, product)\n",
             "    factors = [_scalar(trip, p.scalar.tensor) for p in (mixing,)\n", 1)),
        ("two factors taken for one",
         sub(ME_SECTION, "    return trip.builder.op('mul', trip.fp, factors[0], factors[1], hint='f')\n",
             "    return factors[0]\n", 1)),
        ("each product's A scaled by the first product's factors",
         sub(ME_SECTION, "        factor = _star_factor(trip, m, p)\n",
             "        factor = _star_factor(trip, star_mixes(section, step)[0].products[0], step.products[0])\n", 1)),
    ]),
    # `auto`'s input issue (`element_group.tile_input_issue`, J5): the elected
    # lane on tcgen05, each element's lane on wgmma.
    'hiinputsauto': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_the_input_issue_option_parses',
        'test_the_input_issue_the_options_ask_for',
        )) + ' -n 2', [
        ("auto's copies each element's lane's on tcgen05",
         sub(ME_GROUP, "        return 'elect'\n    return asked\n",
             "        return 'elect' if engine == 'wgmma' else 'lane'\n    return asked\n", 1)),
        ("auto's copies each element's lane's on wgmma where I is whole",
         sub(ME_GROUP, "        return 'elect'\n    return asked\n",
             "        return 'elect' if engine == 'tcgen05' else 'lane'\n    return asked\n", 1)),
        ("auto passed on to the lowering as asked",
         sub(ME_GROUP, "    if asked == 'auto':\n        # The elected lane where I is whole, on wgmma too:",
             "    if False:\n        # The elected lane where I is whole, on wgmma too:", 1)),
        ("the options' issue unread",
         sub(ME_GROUP, "    return getattr(context.get_user_options(), 'matrix_input_issue', 'auto')\n",
             "    return 'auto'\n", 1)),
    ]),
    # The tile's defaults on tcgen05 after J7 (D7b): `auto`'s copies of I's chunks by every lane, the chunks' odd
    # stride, D by a column's bulk reductions at every order.
    'tiledefaults7': ('tests/test_tile_defaults_j7.py -n 4', [
        ("auto's elected lane on wgmma's chunks too",
         sub(ME_GROUP, "    if asked == 'auto' and engine == 'wgmma' and chunk:\n",
             "    if False:\n", 1)),
        ("auto's every lane nowhere",
         sub(ME_GROUP, "    if asked == 'auto' and engine == 'tcgen05' and chunk:\n",
             "    if False:\n", 1)),
        ("auto's every lane where I is whole too",
         sub(ME_GROUP, "    if asked == 'auto' and engine == 'tcgen05' and chunk:\n",
             "    if asked == 'auto' and engine == 'tcgen05':\n", 1)),
        ("auto's stride packed",
         sub(ME_GROUP, "    return 'odd' if asked == 'auto' else asked\n",
             "    return 'packed' if asked == 'auto' else asked\n", 1)),
        ("auto's stride declined with a word where I is whole",
         sub(ME_GROUP, "    if input_stride_asked(context) not in ('auto', tile.stride):\n",
             "    if input_stride_asked(context) != tile.stride:\n", 1)),
        ("auto's box at o8 again",
         sub(ME_GROUP, "    # cell (`TILE_OUTPUT_KEEP`).\n    return 'bulk'\n",
             "    # cell (`TILE_OUTPUT_KEEP`).\n    return 'box' if 64 <= rows < 168 else 'bulk'\n", 1)),
        ("the stride's default packed",
         sub(OPTIONS, "declare('matrix_input_stride',\n        default='auto',\n",
             "declare('matrix_input_stride',\n        default='packed',\n", 1)),
    ]),
    # tcgen05's `auto` taking I whole where its last chunk takes less than a
    # block of K and whole keeps the elements and the epilogue's form of I
    # in chunks (`element_group.tile_plan`, J4b).
    'hitcwhole': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_tcgen05_takes_i_whole_where_its_last_chunk_is_short',
        'test_wgmma_takes_i_whole_where_it_keeps_the_elements',
        )) + ' -n 2', [
        ("tcgen05's auto in chunks",
         sub(ME_GROUP, '    if (chunk and chunks_asked(context) == 0 and chosen[0] is not None\n',
             '    if (False\n', 1)),
        ("tcgen05's chunks asked taken whole where the last is short",
         sub(ME_GROUP, '    if (chunk and chunks_asked(context) == 0 and chosen[0] is not None\n',
             '    if (chunk and chosen[0] is not None\n', 1)),
        ("tcgen05's whole taken whatever its last chunk takes",
         sub(ME_GROUP, '            and last[1] - last[0] < SPLIT_ROWS[split]):\n',
             '            and True):\n', 1)),
        ("tcgen05's first chunk weighed for its last",
         sub(ME_GROUP, '    last = input_chunks(star_operand(probe), chunk)[-1] if chunk else None\n',
             '    last = input_chunks(star_operand(probe), chunk)[0] if chunk else None\n', 1)),
        ("tcgen05's whole taken where it takes elements",
         sub(ME_GROUP, '                and whole[0].elements >= chosen[0].elements\n',
             '                and True\n', 1)),
        ("tcgen05's whole taken where it changes the epilogue's form",
         sub(ME_GROUP, '                and whole[0].section.tile.output\n'
                       '                == chosen[0].section.tile.output):\n',
             '                and True):\n', 1)),
    ]),
    # The high-order tile's defaults on tcgen05, as a GB200 measured them
    # (`Options.matrix_bands`, `Options.matrix_output` `auto`,
    # `element_group.tile_output`, `tile_plan`'s weighing of the bulk
    # reductions against a reduction a cell).
    'hiauto': ('tests/test_hiorder_tile.py -n 6', [
        ("three star bands by default",
         sub(OPTIONS, "declare('matrix_bands',\n        default=2,\n",
             "declare('matrix_bands',\n        default=3,\n", 1)),
        ("the plan's own bands three",
         sub(ME_GROUP, 'TILE_BANDS = 2\n', 'TILE_BANDS = 3\n', 1)),
        ("auto's box at o8 again",
         sub(ME_GROUP, "    # cell (`TILE_OUTPUT_KEEP`).\n    return 'bulk'\n",
             "    # cell (`TILE_OUTPUT_KEEP`).\n    return 'box' if 64 <= rows < 168 else 'bulk'\n", 1)),
        ("auto a reduction a cell on the tile too",
         sub(ME_GROUP, "    asked = output_asked(context)\n    if asked != 'auto':\n        return asked\n",
             "    asked = output_asked(context)\n    if asked != 'auto':\n        return asked\n    return 'red'\n", 1)),
        ("a bulk or box asked taken as auto",
         sub(ME_GROUP, "    asked = output_asked(context)\n    if asked != 'auto':\n        return asked\n",
             "    asked = output_asked(context)\n    if asked == 'red':\n        return asked\n", 1)),
        ("wgmma's tile given auto's bulk reductions",
         sub(ME_GROUP, "        return 'bulk' if output_asked(context) == 'bulk' else 'red'\n",
             "        return 'bulk' if output_asked(context) in ('bulk', 'auto') else 'red'\n", 1)),
        ("auto's bulk reductions kept where they take elements",
         sub(ME_GROUP, '        if red[0] is not None and (\n                chosen[0] is None or\n',
             '        if False and (\n                chosen[0] is None or\n', 1)),
        ("auto's bulk reductions kept at any loss of elements",
         sub(ME_GROUP, 'TILE_OUTPUT_KEEP = 0.75\n', 'TILE_OUTPUT_KEEP = 0.0\n', 1)),
        ("auto's bulk reductions only where they keep every element",
         sub(ME_GROUP, 'TILE_OUTPUT_KEEP = 0.75\n', 'TILE_OUTPUT_KEEP = 1.0\n', 1)),
        ("the tile's epilogue from the options, not its plan",
         sub(ME_GROUP, "    output = 'red' if tile is None else tile.output\n",
             "    output = 'red' if tile is None else output_asked(context)\n", 1)),
        ("auto's notes on a kernel without the tile",
         sub(ME_GROUP, "        asked = section.tile.output if section.tile is not None else 'red'\n",
             "        asked = section.tile.output if section.tile is not None else 'bulk'\n", 1)),
        ("the loop by default",
         sub(OPTIONS, "declare('matrix_groups',\n        default='auto',\n",
             "declare('matrix_groups',\n        default='loop',\n", 1)),
        ("auto's groups one loop on wgmma too",
         sub(ME_GROUP, "    return 'unrolled' if tiles == 1 or rows <= TILE_UNROLLED_ROWS else 'loop'\n",
             "    return 'loop'\n", 1)),
        ("auto's groups written out on tcgen05 too",
         sub(ME_GROUP, "    if engine != 'wgmma':\n        return 'loop'\n",
             "    if engine != 'wgmma':\n        return 'unrolled'\n", 1)),
        ("two warpgroups' blocks written out past o8",
         sub(ME_GROUP, "    return 'unrolled' if tiles == 1 or rows <= TILE_UNROLLED_ROWS else 'loop'\n",
             "    return 'unrolled'\n", 1)),
        ("one warpgroup's blocks in the loop past o8",
         sub(ME_GROUP, "    return 'unrolled' if tiles == 1 or rows <= TILE_UNROLLED_ROWS else 'loop'\n",
             "    return 'unrolled' if rows <= TILE_UNROLLED_ROWS else 'loop'\n", 1)),
        ("the written-out rows' bound past o10",
         sub(ME_GROUP, 'TILE_UNROLLED_ROWS = 128\n', 'TILE_UNROLLED_ROWS = 256\n', 1)),
        ("a loop or written-out groups asked taken as auto",
         sub(ME_GROUP, "    asked = groups_asked(context)\n    if asked != 'auto':\n        return asked\n",
             "    asked = groups_asked(context)\n    if asked == 'never':\n        return asked\n", 1)),
    ]),    # `multi_element=auto`'s table (H10-3): the forms its rows name, the
    # fallback where the tile refuses (`auto_plan`), the table NVIDIA's
    # (`form_choice`), the tile asked for without `force` (`plan`), on its
    # engine whatever `matrix_engine` says (`tile_lowered`), the generator's
    # gates for it, and what the kernel's comment says.
    'formchoice': ('tests/test_form_choices.py -n 6', [
        ("a row's tile not tried",
         sub(ME_GROUP, "    if form == 'tile':\n        split = tile_split(context, section)\n",
             "    if False:\n        split = tile_split(context, section)\n", 1)),
        ("the row's fallback left to auto's rule",
         sub(ME_GROUP, "        form = choice.fallback\n", "        form = None\n", 1)),
        ("the table on every target",
         sub(ME_GROUP, "    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:\n        return None\n"
                       "    arch = str(getattr(context.target.hw, 'model', ''))\n",
             "    if False:\n        return None\n"
             "    arch = str(getattr(context.target.hw, 'model', ''))\n", 1)),
        ("the tile asked for refused under `off`",
         sub(ME_GROUP, "    if mode not in ('force', 'auto') and not asked:\n        return None, ''\n",
             "    if mode not in ('force', 'auto'):\n        return None, ''\n", 1)),
        ("the tile asked for left to `auto`'s table",
         sub(ME_GROUP, "        if asked:\n            group, declined = fill(section, context, form='tile')\n",
             "        if False:\n            group, declined = fill(section, context, form='tile')\n", 1)),
        ("the tile's step on the engine the options say",
         sub(ME_GROUP, "    lowered = lower(section, context, split=True, engine='auto',\n",
             "    lowered = lower(section, context, split=True, engine=None,\n", 1)),
        ("the tile's form falling through to the fill rule's",
         sub(ME_GROUP, "        if form == 'tile':\n            # An F64 section's steps are DMMA's: the refusal's own words\n",
             "        if False:\n            # An F64 section's steps are DMMA's: the refusal's own words\n", 1)),
        ("auto's tile without its row",
         sub(ME_GROUP, "                return dataclasses.replace(group, form_note=(\n"
                       "                    f'the high-order tile ({by})')), ''\n",
             "                return group, ''\n", 1)),
        ("auto's line on why not written",
         sub(GEN, "      if self._element_group.form_note:\n",
             "      if False:\n", 1)),
        ("the tile's notes only where it is asked for",
         sub(ME_GROUP, "    asked = tile_asked(context)\n    tile = group.section.tile\n    if tile is None:\n"
                       "        if asked == 'off':\n",
             "    asked = tile_asked(context)\n    if asked == 'off':\n        return []\n"
             "    tile = group.section.tile\n    if tile is None:\n        if asked == 'off':\n", 1)),
        ("the folded star unsaid where the tile implies it",
         sub(ME_GROUP, "    if star_asked(context) != 'engine' and section.tile is None:\n",
             "    if star_asked(context) != 'engine':\n", 1)),
        ("B prepared unsaid where the tile implies it",
         sub(ME_GROUP, "    if not ring_asked(context) and section.tile is None:\n",
             "    if not ring_asked(context):\n", 1)),
        ("the asked tile's kernel cut by fission",
         sub(GEN, "    if (opts.multi_element in ('force', 'auto')\n"
                  "        or element_group.tile_asked(self._context) == 'high'):\n",
             "    if (opts.multi_element in ('force', 'auto')\n        or False):\n", 1)),
        ("the asked tile's description reassociated",
         sub(GEN, "          and element_group.tile_asked(context) != 'high'):\n      return False\n",
             "          and True):\n      return False\n", 1)),
        ("the request's reason not kept for auto's group",
         sub(ME_GROUP, "            group = dataclasses.replace(group, tile_note=declined)\n",
             "            group = dataclasses.replace(group, tile_note='')\n", 1)),
        ("an F64 refusal in the steps' count",
         sub(ME_GROUP, "            return None, (tile_refusal(section, context)\n"
                       "                          if section.dtype is not Datatype.F32 else why)\n",
             "            return None, why\n", 1)),
        ("a tile's row with the per-element fallback not a decline",
         sub(ME_GROUP, "    if entry is not None and 'element' in (entry.form, entry.fallback):\n",
             "    if entry is not None and entry.form == 'element':\n", 1)),
        ("the o8 volume's row the slot form",
         sub(ME_GROUP, "    FormChoice((False, 3, 3, 120, False), (Datatype.F32,), TILE_ARCHS,\n"
                       "               'tile',\n",
             "    FormChoice((False, 3, 3, 120, False), (Datatype.F32,), TILE_ARCHS,\n"
                       "               'slots',\n", 1)),
        ("the premultiplied localFluxAll's o6 fallback the slot form",
         sub(ME_GROUP, "               'form 1.29x and 1.54x (Horizon 108215, Vista 1173095)',\n"
                       "               'element'),\n",
             "               'form 1.29x and 1.54x (Horizon 108215, Vista 1173095)',\n"
             "               'slots'),\n", 1)),
        ("the tile's rows on sm_120 too",
         sub(ME_GROUP, "TILE_ARCHS = ('sm_90', 'sm_100')\n", "TILE_ARCHS = ('sm_90', 'sm_100', 'sm_120')\n", 1)),
        ("a row's columns not keyed",
         sub(ME_GROUP, "            if entry.columns is not None and not (\n",
             "            if False and not (\n", 1)),
        ("a row's nonzeros not keyed",
         sub(ME_GROUP, "                if numbers > entry.numbers:\n", "                if False:\n", 1)),
        ("the most nonzeros a row holds for outside it",
         sub(ME_GROUP, "                if numbers > entry.numbers:\n",
             "                if numbers >= entry.numbers:\n", 1)),
        ("a kernel its launch masks in the group auto takes",
         sub(ME_GROUP, "        if masked:\n            return None, (", "        if False:\n            return None, (", 1)),
        ("a kernel of a frontend that says nothing of a mask taken for a masked one",
         sub(GEN, "                              masked=self._flags is FlagMode.REQUIRED)\n",
             "                              masked=self._flags is not FlagMode.ABSENT)\n", 1)),
    ]),    # How accurate the arithmetic TensorForge chooses has to be (H10-3a,
    # `Options.accuracy`): each plan's class (`pir.terms.ACCURACY`), a
    # kernel's from its bodies, auto's tile rows' fallbacks under `ffma`,
    # the tuner's matrix path at F32 kept to the class, the kernel's comment
    # where what the options asked for is below it.
    'accuracy': ('tests/test_accuracy.py -n 6', [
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
         sub(TERMS, "            if (ACCURACY_CLASSES.index(level)\n                    > ACCURACY_CLASSES.index(worst)):\n",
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
    'accuracyopt': ('tests/test_accuracy.py '
                    'tests/test_pvc_table.py::test_a_form_below_the_accuracy_asked_gives_way '
                    'tests/test_pvc_table.py::test_no_dpas_under_ffma_strict -n 4', [
        ("better and ffma-strict no values of the option",
         sub(OPTIONS, "ACCURACY = ('relaxed', 'ffma', 'better', 'ffma-strict')\n",
             "ACCURACY = ('relaxed', 'ffma')\n", 1)),
        ("ffma-strict admitting a split",
         sub(TERMS, "        if split:\n            return False\n", "        if False:\n            return False\n", 1)),
        ("better's floor its own class",
         sub(TERMS, "    elif asked == 'better':\n        asked = 'ffma'\n", "", 1)),
        ("a body's products of every class counted better",
         sub(TERMS, "    return any(product_accuracy(s.attr('plan'), vendor) == 'better'\n",
             "    return any(product_accuracy(s.attr('plan'), vendor) != 'relaxed'\n", 1)),
        ("a body's split products counted whole",
         sub(TERMS, "            if s.op == Op.MATRIX_MAC and s.attr('plan') is not None:\n",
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
         sub(GEN, "    split = terms.body_split(bodies) if asked == 'ffma-strict' else None\n",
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
    'accdefaults': ('tests/test_accuracy_defaults.py -n 4', [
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
    # SeisSol's padding poisoned on the oracle (tests/test_poisoned_padding.py):
    # the slot form's write-back of a tile it straddles, and its scaled
    # copies' rows -- a padding row copied into a logical cell.
    'padding': ('tests/test_poisoned_padding.py -n 6', [
        ("the slot form's straddled tile written back with zeros",
         sub(ME_SECTION, "            values[(i, 0)] = (part if i not in old else old[i] if part is None\n",
             "            values[(i, 0)] = (part if i not in old else None if part is None\n", 1)),
        ("a scaled copy over its source's stored rows",
         sub(ME_SECTION, "        rows = range(int(p.first.bbox.lower()[0]),\n                     int(p.first.bbox.upper()[0]))\n",
             "        rows = range(int(p.first.bbox.lower()[0]),\n                     int(source.bbox.upper()[0]))\n", 1)),
    ]),    # merge_variants=auto deferred to the multi-element plan (H10-4):
    # `element_group.merge_refusal`, `Generator._auto_merge`, its note, and
    # the tuner's merge knob (`tuning._mergeable`).
    'mergedefer': ('tests/test_merge_deferral.py -n 6', [
        ("the deferral dropped",
         sub(GEN, "    if refused is not None:\n      self._merge_note = refused\n      return False\n",
             "    if False:\n      self._merge_note = refused\n      return False\n", 1)),
        ("a merge probe built anyway",
         sub(GEN, "      self._merge_note = refused\n      return False\n",
             "      self._merge_note = refused\n", 1)),
        ("every form the same",
         sub(ME_GROUP, "    if theirs == mine:\n        return None\n", "    if True:\n        return None\n", 1)),
        ("deferred for auto alone",
         sub(ME_GROUP, "    mode = context.get_user_options().multi_element\n"
                       "    if mode not in ('force', 'auto') and tile_asked(context) != 'high':\n        return None\n"
                       "    mine = plan_form(plan(given, context))\n",
             "    mode = context.get_user_options().multi_element\n"
             "    if mode != 'auto':\n        return None\n"
             "    mine = plan_form(plan(given, context))\n", 1)),
        ("the merge's line not written",
         sub(GEN, "    if self._merge_note is not None:\n      writer(f'// merge_variants=auto: {self._merge_note}')\n",
             "    if False:\n      writer(f'// merge_variants=auto: {self._merge_note}')\n", 1)),
        ("the tuner's merge knob deaf to the plan",
         sub(TUNING, "    return element_group.merge_refusal(_flat(descrs), _flat(rolled),\n"
                     "                                       context) is None\n",
             "    return True\n", 1)),
    ]),
    # The lane as a value of the batch loop (`Options.sycl_lane_anchor`):
    # where the anchor goes, where it must not, and the listing reader the
    # rows of a table of choices are measured with.
    'laneanchor': ('tests/test_lane_anchor.py', [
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
         sub(PASSES, "            if s.attr('lane_anchor'):\n                reached = ",
             '            if False:\n                reached = ', 1)),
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
    'starsums': ('tests/test_star_sums.py -n 4', [
        ("no sum named",
         sub(ME_SECTION, "    attrs = (('no_inline', True),) if named else ()\n", "    attrs = ()\n", 1)),
        ("tcgen05's blocks' sums inline",
         sub(ME_SECTION, "                accs[p][r] = _star_link(b, fp, w, xs[r], accs[p][r],\n"
                         "                                        named and i == last)\n",
             "                accs[p][r] = _star_link(b, fp, w, xs[r], accs[p][r],\n"
             "                                        False)\n", 1)),
        ("the quads' sums inline",
         sub(ME_SECTION, "                accs[p][v] = _star_link(b, fp, w, xs[v], accs[p][v],\n"
                         "                                        named and i == last)\n",
             "                accs[p][v] = _star_link(b, fp, w, xs[v], accs[p][v],\n"
             "                                        False)\n", 1)),
        ("a quad's first link named, not its last",
         sub(ME_SECTION, "    accs = [[None] * 4 for _ in step.products]\n    named = _star_named(trip, step)\n"
                         "    last = len(range(*lead.depth)) - 1\n",
             "    accs = [[None] * 4 for _ in step.products]\n    named = _star_named(trip, step)\n"
             "    last = 0\n", 1)),
        ("every sum named",
         sub(ME_SECTION, "    return star_sums(trip.section, step, trip.context) == 'named'\n",
             "    return star_sums(trip.section, step, trip.context) != 'never'\n", 1)),
        ("any form parses",
         sub(OPTIONS, "  if value not in MATRIX_STAR_SUMS:\n", "  if False:\n", 1)),
    ]),
    'tiledefaults': ('tests/test_tile_defaults.py '
                     'tests/test_hiorder_tile.py::test_the_kernel_says_how_the_tile_splits_in_6xbf16 '
                     'tests/test_hiorder_tile.py::test_the_star_sums_auto_writes_by_split -n 4', [
        ("the sums inline by default",
         sub(OPTIONS, "declare('matrix_star_sums',\n        default='auto',\n",
             "declare('matrix_star_sums',\n        default='inline',\n", 1)),
        ("the threshold a share wider",
         sub(ME_GROUP, "STAR_SUMS_PAST = 0.1\n", "STAR_SUMS_PAST = 0.12\n", 1)),
        ("the rows past counted to the block's start",
         sub(ME_GROUP, "    return rows, -rows % block\n", "    return rows, rows % block\n", 1)),
        ("named outside the tile",
         sub(ME_GROUP, "    if section.tile is None:\n        return 'inline'\n    if sums_spill_inline(section):\n",
             "    if sums_spill_inline(section):\n", 1)),
        ("tcgen05's 6xBF16 sums by the rows past",
         sub(ME_GROUP, "    if sums_spill_inline(section):\n        return 'named'\n", "", 1)),
        ("wgmma's 6xBF16 sums named whatever the rows past",
         sub(ME_GROUP, "            and (tile.engine == 'tcgen05' or tile.split == BF16X6_2))\n",
             "            and tile.engine in ('tcgen05', 'wgmma'))\n", 1)),
        ("wgmma's 6xbf16/2 sums by the rows past",
         sub(ME_GROUP, "            and (tile.engine == 'tcgen05' or tile.split == BF16X6_2))\n",
             "            and tile.engine == 'tcgen05')\n", 1)),
        ("wgmma's 6xbf16 sums by a tenth",
         sub(ME_GROUP, 'STAR_SUMS_PAST_BF16X6 = 0.2\n', 'STAR_SUMS_PAST_BF16X6 = 0.1\n', 1)),
        ("every split's sums by a fifth",
         sub(ME_GROUP, "    return (STAR_SUMS_PAST_BF16X6 if split_of(section) == '6xbf16'\n",
             "    return (STAR_SUMS_PAST_BF16X6 if True\n", 1)),
        ("the sums' share in the note a tenth in 6xbf16",
         sub(ME_GROUP, "    part = 'a fifth' if split_of(section) == '6xbf16' else 'a tenth'\n",
             "    part = 'a tenth'\n", 1)),
        ("3xTF32's blocks of eight named on tcgen05 whatever the rows past",
         sub(ME_GROUP, "    return (tile is not None and block_rows(section) > STAR_ROWS\n",
             "    return (tile is not None and block_rows(section) >= STAR_ROWS\n", 1)),
        ("the asked inline overridden on tcgen05's 6xBF16",
         sub(ME_GROUP, "    asked = star_sums_asked(context)\n    if asked != 'auto':\n        return asked\n"
                       "    if section.tile is None:\n        return 'inline'\n",
             "    asked = star_sums_asked(context)\n    if sums_spill_inline(section):\n        return 'named'\n"
             "    if asked != 'auto':\n        return asked\n    if section.tile is None:\n        return 'inline'\n", 1)),
        ("the kernel silent on the sums",
         sub(ME_GROUP, "                         f'{_star_sums_note(section, step, context)}')\n",
             "                         f'')\n", 1)),
        ("tcgen05's issue by its first lane under auto",
         sub(ME_GROUP, "    return 'elect' if asked == 'auto' else asked\n",
             "    return 'thread' if asked == 'auto' else asked\n", 1)),
        ("tcgen05's tables in global memory under auto",
         sub(ME_GROUP, "    return 'constant' if asked == 'auto' else asked\n",
             "    return 'device' if asked == 'auto' else asked\n", 1)),
        ("wgmma's tile declining auto's issue",
         sub(ME_GROUP, "    if asked not in ('auto', section.tile.issue):\n",
             "    if asked != section.tile.issue:\n", 1)),
    ]),
    'inputptrs': ('tests/test_input_pointers.py -n 4', [
        ("every round's pointers derived again",
         sub(ME_SECTION, "        if issue is not None and chunks.table is not None:\n",
             "        if False:\n", 1)),
        ("the table under each element's lane",
         sub(ME_GROUP, "    if inputs != 'elect' or not chunk:\n        return 'round'\n"
                       "    return input_pointers_asked(context)\n",
             "    if not chunk:\n        return 'round'\n"
             "    return input_pointers_asked(context)\n", 1)),
        ("the table under I whole",
         sub(ME_GROUP, "    if inputs != 'elect' or not chunk:\n        return 'round'\n"
                       "    return input_pointers_asked(context)\n",
             "    if inputs != 'elect':\n        return 'round'\n"
             "    return input_pointers_asked(context)\n", 1)),
        ("the table's bytes not counted",
         sub(ME_GROUP, "              else int(section.tile.pointers == 'trip'))\n",
             "              else 0)\n", 1)),
        ("a masked element's entry its own",
         sub(ME_SECTION, "            own = _element_pointer(b, self._context, symbol, source,\n"
                         "                                   section.dtype)\n",
             "            own = _element_pointer(b, self._context, symbol, element,\n"
             "                                   section.dtype)\n", 1)),
        ("a round reading the next element's entry",
         sub(ME_SECTION, "                return [(_table_pointer(b, symbol, chunks.table, e,\n",
             "                return [(_table_pointer(b, symbol, chunks.table,\n"
             "                                        (e + 1) % elements,\n", 1)),
        ("the table by default",
         sub(OPTIONS, "declare('matrix_input_pointers',\n        default='round',\n",
             "declare('matrix_input_pointers',\n        default='trip',\n", 1)),
    ]),
    'inputlanes': ('tests/test_input_lanes.py -n 4', [
        ("lanes copied as before",
         sub(ME_SECTION, "        if section.tile.inputs == 'lanes':\n            self._produce_chunk_lanes(",
             "        if False:\n            self._produce_chunk_lanes(", 1)),
        ("no lane waiting for its copies",
         sub(ME_SECTION, "                                elems=vec, threads=lanes))\n                b.wait(*copied)\n",
             "                                elems=vec, threads=lanes))\n", 1)),
        ("an element's lanes on one run",
         sub(ME_SECTION, "                    run = _index(b, 'add', share, k, 'q')\n",
             "                    run = _index(b, 'add', 0, k, 'q')\n", 1)),
        ("a masked element's copies its own",
         sub(ME_SECTION, "        pointer = _element_pointer(b, self._context, symbol, source,\n"
                         "                                   section.dtype)\n"
                         "        base = b.op('mul', INDEX, mine, chunks.per_element, hint='b')\n",
             "        pointer = _element_pointer(b, self._context, symbol, element,\n"
             "                                   section.dtype)\n"
             "        base = b.op('mul', INDEX, mine, chunks.per_element, hint='b')\n", 1)),
        ("a column a run short",
         sub(ME_SECTION, "                                    b, 'add', row, c * chunks.rows, 'd'),\n",
             "                                    b, 'add', row, c * (chunks.rows - vec), 'd'),\n", 1)),
        ("lanes where I is whole",
         sub(ME_GROUP, "    if asked == 'lanes' and chunk == 0:\n        # `lanes` declined where I is whole",
             "    if False:\n        # `lanes` declined where I is whole", 1)),
        ("a declined lanes each element's lane on tcgen05 too",
         sub(ME_GROUP, "        # 115998: 3.08 against 2.30 ns an element).\n        asked = 'auto'\n",
             "        # 115998: 3.08 against 2.30 ns an element).\n        return 'lane'\n", 1)),
        ("the declined lanes' note each element's lane's copies on tcgen05 too",
         sub(ME_GROUP, "                 if tile.inputs == 'elect' else\n",
             "                 if False else\n", 1)),
        ("the last chunk's last run left out",
         sub(ME_SECTION, "                    inside = (contextlib.nullcontext() if k + per <= runs\n"
                         "                              else b.if_(b.op('lt', BOOL, run, runs,\n",
             "                    inside = (contextlib.nullcontext() if k + per <= runs\n"
             "                              else b.if_(b.op('lt', BOOL, run, runs - 1,\n", 1)),
    ]),
    'inputstride': ('tests/test_input_stride.py -n 4', [
        ("the stride rounded to any number of sixteen bytes",
         sub(ME_GROUP, "    return (units + 1 - units % 2) * unit\n", "    return units * unit\n", 1)),
        ("the slots packed whatever the stride",
         sub(ME_SECTION, "        per = chunk_floats(tile, width, section.dtype.size())\n",
             "        per = tile.chunk * width\n", 1)),
        ("the pad not in the group's shared memory",
         sub(ME_GROUP, "        per_element += tile.cslots * chunk_floats(\n            tile, chunked.cols[1] - chunked.cols[0], size)\n",
             "        per_element += tile.cslots * tile.chunk * (chunked.cols[1]\n"
             "                                                   - chunked.cols[0])\n", 1)),
        ("the stride where I is whole",
         sub(ME_GROUP, "    if not chunk:\n        return 'packed'\n    asked = input_stride_asked(context)\n",
             "    asked = input_stride_asked(context)\n", 1)),
        ("the comment silent on the stride",
         sub(ME_GROUP, "             f'bytes from the next' if tile.stride == 'odd' else '')\n",
             "             f'bytes from the next' if False else '')\n", 1)),
        ("packed by default",
         sub(OPTIONS, "declare('matrix_input_stride',\n        default='auto',\n",
             "declare('matrix_input_stride',\n        default='packed',\n", 1)),
    ]),
    # FORM_CHOICES' sparse twins: the derivative at o8 with its stars sparse per element on GH200, the volume at o10
    # and o12 with its stars sparse on the tile.
    'formsparse': ('tests/test_form_choices.py -n 4', [
        ("the sparse derivative at o8 in the slot form",
         sub(ME_GROUP, "    FormChoice((True, 21, 21, 120, True), (Datatype.F32,), ('sm_90',),\n               'element',\n",
             "    FormChoice((True, 21, 21, 120, True), (Datatype.F32,), ('sm_90',),\n               'slots',\n", 1)),
        ("the sparse derivative's row on every target",
         sub(ME_GROUP, "    FormChoice((True, 21, 21, 120, True), (Datatype.F32,), ('sm_90',),\n",
             "    FormChoice((True, 21, 21, 120, True), (Datatype.F32,), None,\n", 1)),
        ("the sparse volume at o10 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 3, 3, 220, True), (Datatype.F32,), TILE_ARCHS, 'tile',\n",
             "    FormChoice((False, 3, 3, 220, True), (Datatype.F32,), TILE_ARCHS, 'slots',\n", 1)),
        ("the sparse volume's row at o12 the dense twin's",
         sub(ME_GROUP, "    FormChoice((False, 3, 3, 364, True), (Datatype.F32,), TILE_ARCHS, 'tile',\n",
             "    FormChoice((False, 3, 3, 364, False), (Datatype.F32,), TILE_ARCHS, 'tile',\n", 1)),
    ]),
    # tools/seissol_export.py: the first captures' defaults, byte for byte,
    # a build's own settings passed and recorded, and a family's members
    # named by yateto's index of them, as SeisSol calls them.
    'export': ('tests/test_seissol_export.py', [
        ('another host by default',
         sub(EXPORT, "host = option('--host', 'hsw')\n", "host = option('--host', 'skx')\n", 1)),
        ('another rule by default',
         sub(EXPORT, "dr_quad = option('--dr-quad', 'stroud', ", "dr_quad = option('--dr-quad', 'dunavant', ", 1)),
        ('the premultiplication flags swapped',
         sub(EXPORT, "sys.argv.append('--enable_premultiply_flux' if premultiply == 'on' "
                     "else '--disable_premultiply_flux')\n",
             "sys.argv.append('--disable_premultiply_flux' if premultiply == 'on' "
             "else '--enable_premultiply_flux')\n", 1)),
        ('the premultiplication recorded the other way',
         sub(EXPORT, "    config['premultiply_flux'] = premultiply == 'on'\n",
             "    config['premultiply_flux'] = premultiply == 'off'\n", 1)),
        ('the gemm tools recorded where nobody gave them',
         sub(EXPORT, "if gemm_tools is not None:\n    config['gemm_tools'] = gemm_tools\n",
             "config['gemm_tools'] = gemm_tools\n", 1)),
        ('the pretty format without its newline',
         sub(EXPORT, "json.dumps(blob, indent=2) + '\\n' if pretty", "json.dumps(blob, indent=2) if pretty", 1)),
        ("the first captures' source changed",
         sub(EXPORT, "'seissol/yateto 50200d3, interface 7; recorded by tools/seissol_export.py')",
             "'seissol/yateto 50200d3; recorded by tools/seissol_export.py')", 1)),
        ('the yateto beside the codegen not imported',
         sub(EXPORT, "    sys.path.insert(0, os.path.abspath(yateto_dir))\n", "    pass\n", 1)),
        ('a value out of its choices taken',
         sub(EXPORT, "    if choices is not None and value not in choices:\n", "    if False:\n", 1)),
        ('members numbered as handed over by default',
         sub(EXPORT, "member_order = option('--member-order', 'seissol', ",
             "member_order = option('--member-order', 'iteration', ", 1)),
        ('a member named by its place in the hand-over',
         sub(EXPORT, "            names = [f'{name}[{g}]' for g in groups]\n",
             "            names = [f'{name}[{i}]' for i, g in enumerate(groups)]\n", 1)),
        ('the outline a description came in not remembered',
         sub(EXPORT, "        outline_of[id(description)] = outline\n", "        pass\n", 1)),
        ('the new numbering not recorded',
         sub(EXPORT, "    config['member_order'] = 'seissol'\n", "    pass\n", 1)),
        ('the numbering recorded for the old order too',
         sub(EXPORT, "if member_order == 'seissol':\n    # The committed", "if True:\n    # The committed", 1)),
    ]),

    # The PVC table (`Options.pvc_table`): the key -- the operations and how
    # every operand is stored and laid out, not its values -- who gets a row,
    # the IGC gate DPAS rows and explicit requests go by, the FMA path's
    # columns, the accuracy class, the table's own check, and the rows' rule
    # (`choose`): the fastest by floors of the configurations 5 % ahead of
    # today's text both ways.
    'pvctable': ('tests/test_pvc_table.py', [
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
         sub(PVC_TABLE, "    options = {option: value for option, value in row.fma_options().items()\n"
                        "               if option not in own}\n", "    options = {}\n", 1)),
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
         sub(PVC_TABLE, "    return (getattr(target, 'backend', None) == 'oneapi'\n",
             "    return True or (getattr(target, 'backend', None) == 'oneapi'\n", 1)),
    ]),

    # A clearing store into shared memory zeroes whole rounds of the lanes
    # under DPC++'s SPMD lowering (`StoreRegToShr._whole_rounds`): no round
    # split between two complementary guards, the other lowerings' text as it
    # was, only where both nests give a row the same lane, and only where the
    # buffer has rows past the store's on the lane axis.
    'wholerounds': ('tests/test_store_clear_rounds.py', [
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

    # `Options.unguard_window_loads` `auto`: the window loads unguarded under
    # the IGCs that miscompile the guarded write (`load.UNGUARD_REVISIONS`),
    # by the build number of the ocloc's NEO revision, and nowhere else.
    'unguardrule': ('tests/test_convert_lane_guards.py', [
        ('the 2.40.13 revision dropped',
         sub(LOAD, "UNGUARD_REVISIONS = ('39758', '39395')\n", "UNGUARD_REVISIONS = ('39758',)\n", 1)),
        ('every revision unguarded',
         sub(LOAD, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             "  return revision is not None\n", 1)),
        ('the revision compared whole',
         sub(LOAD, "  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS\n",
             "  return revision is not None and revision in UNGUARD_REVISIONS\n", 1)),
    ]),

    # The PVC table's columns under IGC 2.42.6: one measured build a path --
    # the cut alone, a DPAS row's window with DPAS, the variant switch on its
    # row alone -- and the cut the fission column builds
    # (`generator.reread_cuts`): before every step where an operator is read
    # again, over the same window or at all.
    'pvccols': ('tests/test_pvc_table.py tests/test_fission_rereads.py', [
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

    # A store into global memory zeroes the rounds its data starts or ends
    # inside ahead of the data under DPC++'s SPMD lowering
    # (`StoreRegToGlb._rounds_first`): no round split between two
    # complementary guards, the zeros never after the data, the other
    # lowerings' text as it was, one lane a row, zeros only where promised,
    # and only rounds that have both.
    'glbrounds': ('tests/test_store_glb_rounds.py', [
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
        'tests/test_full_lane_tails.py::test_a_tail_is_written_whole_where_its_rounds_are_all_the_store_s '
        'tests/test_full_lane_tails.py::test_the_rows_before_a_slice_stay_as_they_were -n 4', [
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
    'elltables': ('tests/test_ell_tables.py -n 4', [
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
         sub(MULTILINEAR, "        entries = (len(cols) + len(weights)) // block\n",
             "        entries = len(cols) // block\n", 1)),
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
         sub(MULTILINEAR, "                if not plan.held:\n                    anchor = _ell_anchor(writer)\n",
             "                if False:\n                    anchor = _ell_anchor(writer)\n", 1)),
        ("a held read indexed by the loop too",
         sub(MULTILINEAR, "                if not plan.held:\n                    anchor = _ell_anchor(writer)\n",
             "                if True:\n                    anchor = _ell_anchor(writer)\n", 1)),
        ("the loop's zero not a zero",
         sub(MULTILINEAR, "    return writer.op('shr', INDEX, batch, 63, hint='ellz')\n",
             "    return writer.op('shr', INDEX, batch, 0, hint='ellz')\n", 1)),
    ]),
    # wgmma's `auto` I whole only where it keeps the elements a trip (H9b).
    'wgchunks': (' '.join(f'tests/test_hiorder_tile.py::{t}' for t in (
        'test_wgmma_takes_i_whole_where_it_keeps_the_elements', 'test_wgmma_at_high_orders')) + ' -n 4', [
        ("I whole wherever it fits, as before",
         sub(ME_GROUP, "            if whole[0] is not None and whole[0].elements >= most:\n",
             "            if whole[0] is not None:\n", 1)),
        ("auto's chunks without their ring's slots",
         sub(ME_GROUP, "                                        width, per, (chunk, cslots), split)\n",
             "                                        width, per, (chunk, 0), split)\n", 1)),
        ("the elements a trip counted for one warpgroup",
         sub(ME_GROUP, "            most = max(1, per) * int(getattr(context.get_user_options(),\n",
             "            most = max(1, per) or int(getattr(context.get_user_options(),\n", 1)),
    ]),
    # FORM_CHOICES from SeisSol's own kernels (the seissol63 set): neighboringFlux at o8 on GB200 on the tile, the
    # fluxes in F64 per element where the slot form lost, the slot form's wins recorded.
    'formseissol63': ('tests/test_form_choices.py -n 4', [
        ("neighboringFlux at o8 on GB200 in the slot form again",
         sub(ME_GROUP, "               'tile',\n"
                       "               'neighboringFlux premultiplied at o8 in F32 on GB200, 1936 and '\n",
             "               'slots',\n"
             "               'neighboringFlux premultiplied at o8 in F32 on GB200, 1936 and '\n", 1)),
        ("its fallback the per-element kernel",
         sub(ME_GROUP, "               'tile of [0] 0.706 (Horizon 117336)', 'slots',\n",
             "               'tile of [0] 0.706 (Horizon 117336)', 'element',\n", 1)),
        ("localFluxAll at o6 in F64 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), None, 'element',\n",
             "    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), None, 'slots',\n", 1)),
        ("neighboringFlux at o8 in F64 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 1, 1, 120, False), (Datatype.F64,), None, 'element',\n",
             "    FormChoice((False, 1, 1, 120, False), (Datatype.F64,), None, 'slots',\n", 1)),
        ("the F64 rows on GH200 and GB200 alone",
         sub(ME_GROUP, "    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), None, 'element',\n",
             "    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), TILE_ARCHS, 'element',\n", 1)),
        ("localFluxAll at o4 per element",
         sub(ME_GROUP, "    FormChoice((False, 4, 4, 20, False), (Datatype.F32,), TILE_ARCHS, 'slots',\n",
             "    FormChoice((False, 4, 4, 20, False), (Datatype.F32,), TILE_ARCHS, 'element',\n", 1)),
        ("localFluxAll premultiplied at o6 in F64 per element",
         sub(ME_GROUP, "    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), TILE_ARCHS, 'slots',\n",
             "    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), TILE_ARCHS, 'element',\n", 1)),
        ("its slot form the acoustic one's alone",
         sub(ME_GROUP, "               'acoustic 0.19 and 0.45 (Horizon 150377, Vista 1261133)',\n"
                       "               numbers=5000),\n",
             "               'acoustic 0.19 and 0.45 (Horizon 150377, Vista 1261133)',\n"
             "               numbers=5000, columns=FEW),\n", 1)),
        ("neighboringFlux[11] at o7 on GB200 taken for [0], too sparse for the slot form",
         sub(ME_GROUP, "work=7056, numbers=1200, columns=MANY),\n", "work=7056, columns=MANY),\n", 1)),
        ("neighboringFlux[1] at o8 in F64 per element",
         sub(ME_GROUP, "               '1.35x and 1.29x (Horizon 151954, Vista 1263411)', work=14400,\n"
                       "               numbers=4400),\n",
             "               '1.35x and 1.29x (Horizon 151954, Vista 1263411)', work=14400,\n"
             "               numbers=2000),\n", 1)),
        ("neighboringFlux[1] at o8 in F32 on GH200 per element",
         sub(ME_GROUP, "               'time, [11], 6996 of them, 1.93x (Vista 1265158, 1265720)',\n"
                       "               work=14400, numbers=4400),\n",
             "               'time, [11], 6996 of them, 1.93x (Vista 1265158, 1265720)',\n"
             "               work=14400, numbers=2000),\n", 1)),
        ("neighboringFlux[0] at o8 in F32 on GH200 in the slot form",
         sub(ME_GROUP, "'acoustic 0.84 (Vista 1265720)', work=14400, numbers=2000,\n",
             "'acoustic 0.84 (Vista 1265720)', work=14400, numbers=1000,\n", 1)),
        ("neighboringFlux[6] at o8 in F32 on GH200, acoustic, in the slot form",
         sub(ME_GROUP, "               '1265158, 1265720, 1265780)', work=14400, numbers=7000,\n",
             "               '1265158, 1265720, 1265780)', work=14400,\n", 1)),
    ]),
    # The rows measured a relation at a time (Horizon 153171, 153183, 153599, Vista 1265158, 1265720, 1265780): each
    # holds up to the nonzeros that part the relations, for the columns and on the GPU it names.
    'formrelations': ('tests/test_form_choices.py -n 4', [
        ("the premultiplied neighboringFlux at o4 in F64 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 1, 1, 20, False), (Datatype.F64,), TILE_ARCHS,\n"
                       "               'element',\n",
             "    FormChoice((False, 1, 1, 20, False), (Datatype.F64,), TILE_ARCHS,\n"
             "               'slots',\n", 1)),
        ("the acoustic one per element with it",
         sub(ME_GROUP, "               'and 0.89-0.92', work=400, columns=MANY),\n",
             "               'and 0.89-0.92', work=400),\n", 1)),
        ("every relation at o5 in F64 on GH200 taken for [0]",
         sub(ME_GROUP, "work=1225, numbers=300),\n", "work=1225),\n", 1)),
        ("every relation at o6 on GH200 taken for [0]",
         sub(ME_GROUP, "               '1265720)', work=3136, numbers=600),\n",
             "               '1265720)', work=3136),\n", 1)),
        ("[0] at o6 on GB200 per element for an acoustic element too",
         sub(ME_GROUP, "               '153171)', work=3136, numbers=600, columns=MANY),\n",
             "               '153171)', work=3136, numbers=600),\n", 1)),
        ("the slot form at o6 in F32 past [1]'s nonzeros",
         sub(ME_GROUP, "               'and 0.91 on GH200 (Horizon 153171, Vista 1265720)', work=3136,\n"
                       "               numbers=1000),\n",
             "               'and 0.91 on GH200 (Horizon 153171, Vista 1265720)', work=3136),\n", 1)),
        ("[1] at o7 in F32 on GH200 per element",
         sub(ME_GROUP, "work=7056, numbers=1400, columns=MANY),\n", "work=7056, numbers=1300, columns=MANY),\n", 1)),
        ("every relation at o7 in F64 on GH200, acoustic, taken for [0]",
         sub(ME_GROUP, "work=7056, numbers=1200, columns=FEW),\n", "work=7056, columns=FEW),\n", 1)),
        ("two factors, [12] at o4 in F64 on GH200 in the slot form",
         sub(ME_GROUP, "               '1265158, 1265720)', numbers=150),\n",
             "               '1265158, 1265720)', numbers=100),\n", 1)),
        ("two factors, [3] at o5 in F64 on GH200 in the slot form",
         sub(ME_GROUP, "               numbers=500),\n", "               numbers=400),\n", 1)),
        ("two factors, an acoustic element at o5 in F64 on GB200 per element",
         sub(ME_GROUP, "numbers=380, columns=MANY),\n", "numbers=380),\n", 1)),
        ("two factors, [12] at o6 in F64 on GB200 in the slot form",
         sub(ME_GROUP, "               numbers=800, columns=FEW),\n",
             "               numbers=600, columns=FEW),\n", 1)),
        ("two factors, [12] at o6 in F32 in the slot form",
         sub(ME_GROUP, "               '153183, Vista 1265158, 1265720)', numbers=800),\n",
             "               '153183, Vista 1265158, 1265720)', numbers=600),\n", 1)),
        ("two factors, the elastic element at o6 in F32 on GH200 in the slot form",
         sub(ME_GROUP, "               'the per-element kernel\\'s time (Vista 1265158, 1265720)',\n"
                       "               columns=FEW),\n",
             "               'the per-element kernel\\'s time (Vista 1265158, 1265720)'),\n", 1)),
        ("two factors, [12] at o7 in the slot form",
         sub(ME_GROUP, "numbers=1500, columns=FEW),\n", "numbers=1000, columns=FEW),\n", 1)),
        ("two factors, [12] at o8 in the slot form",
         sub(ME_GROUP, "               numbers=2600, columns=FEW),\n",
             "               numbers=2000, columns=FEW),\n", 1)),
    ]),
    # The rows keyed by the operator work they measured (`FormChoice.work`, `WORK_SPAN`, `operator_work`): SeisSol's
    # DR fluxes on the nodal branch past neighboringFlux's row at o6, and the rows of their own (the nodal study, N1,
    # N1b).
    'formwork': ('tests/test_form_work.py -n 4', [
        ("no key: a row for every size",
         sub(ME_GROUP, "            if entry.work is not None:\n", "            if False:\n", 1)),
        ("the span's ends outside it",
         sub(ME_GROUP, "                if not (entry.work / WORK_SPAN <= work\n"
             "                        <= entry.work * WORK_SPAN):\n",
             "                if not (entry.work / WORK_SPAN < work\n"
             "                        < entry.work * WORK_SPAN):\n", 1)),
        ("a section past a keyed row takes no later row",
         sub(ME_GROUP, "                        <= entry.work * WORK_SPAN):\n                    continue\n",
             "                        <= entry.work * WORK_SPAN):\n                    return None\n", 1)),
        ("a span of 3: neighboringFlux's row at o6 takes nodalFlux",
         sub(ME_GROUP, "WORK_SPAN = 1.5\n", "WORK_SPAN = 3.0\n", 1)),
        ("a span of 1: the measured work alone",
         sub(ME_GROUP, "WORK_SPAN = 1.5\n", "WORK_SPAN = 1.0\n", 1)),
        ("the work over the rows alone",
         sub(ME_GROUP, "    return sum((p.rows[1] - p.rows[0]) * (p.depth[1] - p.depth[0])\n",
             "    return sum((p.rows[1] - p.rows[0])\n", 1)),
        ("the work over the depth alone",
         sub(ME_GROUP, "    return sum((p.rows[1] - p.rows[0]) * (p.depth[1] - p.depth[0])\n",
             "    return sum((p.depth[1] - p.depth[0])\n", 1)),
        ("the mixing products counted too",
         sub(ME_GROUP, "               for p in section.products if p.kind is Kind.OPERATOR)\n",
             "               for p in section.products)\n", 1)),
        ("row 23 unkeyed: the DR fluxes at o6 per element again",
         sub(ME_GROUP, "               'refuses it, the tile 3.16x and 2.27x', work=3136),\n",
             "               'refuses it, the tile 3.16x and 2.27x'),\n", 1)),
        ("neighboringFlux's tile row at o8 on GB200 keyed again: the DR fluxes off the tile",
         sub(ME_GROUP, "               'mixed), so it stays per element through the fallback',\n"
             "               'slots'),\n",
             "               'mixed), so it stays per element through the fallback',\n"
             "               'slots', work=14400),\n", 1)),
        ("row 23 keyed at twice its work",
         sub(ME_GROUP, "               'refuses it, the tile 3.16x and 2.27x', work=3136),\n",
             "               'refuses it, the tile 3.16x and 2.27x', work=6272),\n", 1)),
    ]),
    # The rows of SeisSol's kernels on the nodal branch, each keyed by its operator work: its DR fluxes, the
    # plasticity's conversions and the DR's addVelocity (the nodal study's M1-M3, Horizon 133292, Vista 1216364; N1b).
    'formnodal': ('tests/test_form_work.py tests/test_form_choices.py -n 4', [
        ("localFluxNodal at o6 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64), None,\n"
             "               'element',\n",
             "    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64), None,\n"
             "               'slots',\n", 1)),
        ("localFluxNodal's row at nodalFlux's work",
         sub(ME_GROUP, "               work=1176),\n", "               work=1848),\n", 1)),
        ("nodalFlux at o6 in F64 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 1, 1, 56, False), (Datatype.F64,), None, 'element',\n",
             "    FormChoice((False, 1, 1, 56, False), (Datatype.F64,), None, 'slots',\n", 1)),
        ("nodalFlux at o8 on GH200 per element",
         sub(ME_GROUP, "    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_90',), 'tile',\n",
             "    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_90',), 'element',\n", 1)),
        ("GH200's tile row at localFluxNodal's work",
         sub(ME_GROUP, "               'element', work=7320),\n", "               'element', work=4320),\n", 1)),
        ("plConvertToModal at o6 in F64 in the slot form",
         sub(ME_GROUP, "    FormChoice((False, 0, 1, 56, False), (Datatype.F64,), None, 'element',\n",
             "    FormChoice((False, 0, 1, 56, False), (Datatype.F64,), None, 'slots',\n", 1)),
        ("plConvertToNodal's row at o6 for every size",
         sub(ME_GROUP, "               'Vista 1216364), 1.73x in F64 on GB200 (Horizon 150529)',\n"
                       "               work=4424),\n",
             "               'Vista 1216364), 1.73x in F64 on GB200 (Horizon 150529)'),\n", 1)),
        ("plConvertToNodal at o4 per element on GB200 too",
         sub(ME_GROUP, "    FormChoice((True, 0, 1, 24, False), (Datatype.F32,), ('sm_90',),\n",
             "    FormChoice((True, 0, 1, 24, False), (Datatype.F32,), None,\n", 1)),
        ("addVelocity's row in F64 for every size",
         sub(ME_GROUP, "               'Vista 1216364)', work=4320),\n", "               'Vista 1216364)'),\n", 1)),
    ]),
    # An element's tensor read, then added into (`classify`'s `updated`): the nodal branch's fused predictor, SeisSol's
    # derivative with the volume's sum of the orders added into `Q`, which the lanes forms build -- the lanes form its
    # first order's add into `Q` in a pass after the order's columns (`_chained`'s `late`) -- and `auto` takes as the
    # derivative (`read_then_added`; the nodal study, N3; group readauto).
    'readupdate': ('tests/test_read_update.py -n 4', [
        ("an element's tensor read, then added into, refused",
         sub(ME_GROUP, "            if id(t) in updated:\n", "            if False:\n", 1)),
        ("an assignment after a read taken",
         sub(ME_GROUP, "               if all(products[m].add for m in ns)\n", "               if True\n", 1)),
        ("a read after the first add taken",
         sub(ME_GROUP, "               and not any(id(sub.tensor) == key for q in products[ns[0]:]\n",
             "               and not any(id(sub.tensor) == key for q in products[len(products):]\n", 1)),
        ("a read between two adds taken",
         sub(ME_GROUP, "               and not any(id(sub.tensor) == key for q in products[ns[0]:]\n",
             "               and not any(id(sub.tensor) == key for q in products[ns[-1]:]\n", 1)),
        ("the copies' phase after the orders'",
         sub(ME_GROUP, "        return tuple(phases + [Phase(main, tuple(scales))\n"
                       "                               for main, scales in runs])\n",
             "        return tuple([Phase(main, tuple(scales))\n"
             "                      for main, scales in runs] + phases)\n", 1)),
        ("a step writing what an open one reads run ahead of it",
         sub(ME_GROUP, "            if id(members[0].dest.tensor) in reads or dest in read_by:\n",
             "            if id(members[0].dest.tensor) in reads:\n", 1)),
        ("an add into an element's tensor from zero",
         sub(ME_SECTION, "                    old = trip.own(dest, i, trip.col)\n",
             "                    old = b.const(0.0, fp)\n", 1)),
        ("a tensor written with no read before it counted as read, then added into",
         sub(ME_GROUP, "        if not dest.is_tmp and id(dest) in read and id(dest) not in written:\n",
             "        if not dest.is_tmp and id(dest) not in read and id(dest) not in written:\n", 1)),
        ("the lanes form's add into what its phase reads in the phase's column passes",
         sub(ME_SECTION, "        late = tuple(s for s in phase.scales if id(s.dest) in read)\n",
             "        late = ()\n", 1)),
        ("the lanes form's pass of late adds ahead of its phase's",
         sub(ME_SECTION, "            passes.append((_copies(group, late), late))\n",
             "            passes.insert(0, (_copies(group, late), late))\n", 1)),
        ("the lanes form's late add in its phase's column passes too",
         sub(ME_SECTION, "        fused = tuple(s for s in phase.scales if all(s is not x for x in late))\n",
             "        fused = tuple(phase.scales)\n", 1)),
    ]),
    # `auto` takes a section that reads an element's tensor, then adds into it, as the section of its signature
    # (`AUTO_READ_THEN_ADDED`): the nodal branch's predictor, as its GPU builds hand it over (its stars sparse), in the
    # derivative's forms, its comment saying so -- and what keeps the branch's other predictors per element under it,
    # poroelastic's read of `dQ(1)` where nothing wrote it and the fused viscoelastic one's mixing of `Q`'s anelastic
    # columns (R1; the nodal study's admission plan).
    'readauto': ('tests/test_nodal_predictor.py -n 4', [
        ("`auto` declining a section that reads a tensor, then adds into it",
         sub(ME_GROUP, "AUTO_READ_THEN_ADDED = True\n", "AUTO_READ_THEN_ADDED = False\n", 1)),
        ("`auto`'s comment silent on the tensor read, then added into",
         sub(ME_GROUP, "    if group is not None and added is not None:\n", "    if False:\n", 1)),
        ("`auto`'s comment on the add for every section it takes",
         sub(ME_GROUP, "    if group is not None and added is not None:\n", "    if group is not None:\n", 1)),
        ("the predictor's stars counted dense: the rows of the derivative with dense stars",
         sub(ME_GROUP, "    sparse = any(not p.other.tensor.is_dense() for p in products\n"
                       "                 if p.kind is Kind.MIXING)\n",
             "    sparse = False\n", 1)),
        ("the fused viscoelastic predictor's mixing of other columns than the output's taken by the slot form",
         sub(ME_GROUP, "                if p.depth != (first, last):\n", "                if False:\n", 1)),
        ("the poroelastic predictor's read of dQ(1) where nothing wrote it taken",
         sub(ME_GROUP, "            if not any(_covers(r, rows) and _covers(c, cols)\n"
                       "                       for r, c in spans_of[id(t)]):\n",
             "            if False:\n", 1)),
    ]),
    # A `Data` symbol -- its numbers in the code -- made with its view (R8): a section that stages its batch-constant
    # operands (`preload_globals`, AMD's default) binds only what it leaves in memory, and a lane reading the symbol
    # at its row takes the rows from the view (`Generator._numbers_view`): SeisSol's nodal DR kernels (nodalFlux,
    # the face corrector, the derivative of 27290581f) refused on every AMD target without it, and an identity's
    # reduction over a constant `inline_constants` took as literals.  Each mutant has a test of its own.
    'dataview': ('tests/test_staged_data_symbols.py -n 4', [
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
    # What `classify` takes of the nodal branch's corrector (R2b, R3): scaled copies into intermediates, its jump of a
    # face's two traces, values the lanes forms compute and no chained copies; an operator stored sparse that carries
    # its numbers, the reflection that brings the neighbour's trace into the cell's parametrisation; and what it
    # still refuses there (the nodal study's admission plan).  Each mutant has a test of its own: a variant of the
    # captured corrector the others leave alone (`test_nodal_corrector.VARIANTS`).
    'nodaladmit': ('tests/test_nodal_corrector.py -n 4', [
        ("copies into an intermediate refused",
         sub(ME_GROUP, "                if not t.is_tmp and _addressed(t) is not None:\n",
             "                if t.is_tmp or _addressed(t) is not None:\n", 1)),
        ("an intermediate copied into an element's tensor taken",
         sub(ME_GROUP, "        if why:\n            return [], [], refused + why\n", "", 1)),
        ("an operator stored sparse taken without its numbers",
         sub(ME_GROUP, "        walked = (first if kind is Kind.OPERATOR\n"
                       "                  and first.tensor.has_values() else None)\n",
             "        walked = first if kind is Kind.OPERATOR else None\n", 1)),
        ("the reflection stored sparse refused",
         sub(ME_GROUP, "            if sub is walked:\n                continue\n",
             "            if False:\n                continue\n", 1)),
        ("a copy into an intermediate a chained section's copy",
         sub(ME_GROUP, "        return any(s.kind is Kind.SCALE and not s.dest.is_tmp\n",
             "        return any(s.kind is Kind.SCALE\n", 1)),
    ]),
    # The corrector in the forms (R3, R4): the warp form and the tiles leave copies into intermediates and operators
    # stored sparse to the lanes forms (`lanes_only`); the slot form holds a column of an intermediate a copy computes
    # for the shuffles, not of one an operator step does, and copies the output's columns and no mixing step's rows
    # (`copy_refusal`); the cones add a step onto the value it accumulates into (`Cones.prior`) and walk an operator
    # step's value into the copy that takes it alone (`walks_into`); the estimate counts the held rows
    # (`mixed_rows`); the walk holds the column while the product or the output's mixing runs (`_LaneTrip.hold`),
    # copies scaled, reads an operator stored sparse at its entry where it reads memory; a phase that reads another's
    # intermediate refused (`phase_refusal`).  And `auto`'s picks of such sections (Horizon 139553, Vista 1243959): no
    # row of FORM_CHOICES naming one on NVIDIA; one that mixes an intermediate in the slot form up to o6's 56 rows of
    # output and per element past them on every NVIDIA target (`AUTO_LANES_ONLY_ROWS`), one that mixes none where it
    # won alone (`AUTO_LANES_ONLY_UNMIXED`: GB200 to 56 rows, at 56 in F64 the elastic one, GH200 nowhere); the
    # table's own sections as before.  Each mutant has a test of its own.
    'nodalslots': ('tests/test_nodal_corrector.py tests/test_nodal_corrector_oracle.py -n 4', [
        ("the warp form and the tile taking a copy into an intermediate",
         sub(ME_GROUP, "        if p.kind is Kind.SCALE and p.dest.tensor.is_tmp:\n"
                       "            return (f'{p.dest.tensor.alias} (+)= {p.first.tensor.alias}, a '\n",
             "        if False:\n"
             "            return (f'{p.dest.tensor.alias} (+)= {p.first.tensor.alias}, a '\n", 1)),
        ("the warp form and the tile taking an operator stored sparse",
         sub(ME_GROUP, "        if p.kind is Kind.OPERATOR and not p.first.tensor.is_dense():\n",
             "        if False:\n", 1)),
        ("the slot form holding an operator step's intermediate for the shuffles",
         sub(ME_GROUP, "                    if source is None or source.kind is not Kind.SCALE:\n",
             "                    if source is None:\n", 1)),
        ("a copy of other columns than the output's taken",
         sub(ME_GROUP, "        if p.cols != cones.cols:\n", "        if False:\n", 1)),
        ("a copy of a mixing step's value taken",
         sub(ME_GROUP, "        if source is not None and source.kind is Kind.MIXING:\n"
                       "            return (f'{p.dest.tensor.alias} copies {p.first.tensor.alias}, '\n",
             "        if False:\n"
             "            return (f'{p.dest.tensor.alias} copies {p.first.tensor.alias}, '\n", 1)),
        ("an add into an intermediate onto nothing",
         sub(ME_GROUP, "                self.priors[id(step)] = last[id(step.dest)]\n", "                pass\n", 1)),
        ("the reflected trace held beside the jump it is added to",
         sub(ME_GROUP, "        return (step.kind is Kind.SCALE and product.second is None\n",
             "        return (False and product.second is None\n", 1)),
        ("a scaled add walked into the jump unscaled",
         sub(ME_GROUP, "        return (step.kind is Kind.SCALE and product.second is None\n",
             "        return (step.kind is Kind.SCALE\n", 1)),
        ("the jump not held for the shuffles of the product that reads its flux",
         sub(ME_SECTION, "            kept = self.hold(self.cones.source(p))\n", "            kept = []\n", 1)),
        ("the held rows left out of the estimate",
         sub(ME_GROUP, "    held += cones.mixed_rows()\n", "    held += 0\n", 1)),
        ("an operator stored sparse read from memory as a box",
         sub(ME_SECTION, "                  else int(tensor.linear_index((row, k))))\n",
             "                  else _address(b, tensor, row, k))\n", 1)),
        ("a scaled copy's factor left out",
         sub(ME_SECTION, "            scale = None if p.second is None else _scalar(self,\n"
                         "                                                          p.second.tensor)\n",
             "            scale = None\n", 1)),
        ("the jump not held for the output's own mixing",
         sub(ME_SECTION, "    kept = trip.hold(step)\n", "    kept = []\n", 1)),
        ("a phase reading another's intermediate taken",
         sub(ME_GROUP, "            if tensor.is_tmp and cones.source(p) is None:\n", "            if False:\n", 1)),
        ("the lanes form refusing a copy for numbers it carries none of",
         sub(ME_GROUP, "            if p.kind is Kind.SCALE:\n                continue\n"
                       "            tensor = p.first.tensor\n",
             "            if False:\n                continue\n"
             "            tensor = p.first.tensor\n", 1)),
        ("`auto` taking the slot form of a section that mixes an intermediate past its rows",
         sub(ME_GROUP, "        if rows > AUTO_LANES_ONLY_ROWS:\n", "        if False:\n", 1)),
        ("`auto` declining a section that mixes an intermediate at o6's 56 rows",
         sub(ME_GROUP, "        if rows > AUTO_LANES_ONLY_ROWS:\n", "        if rows >= AUTO_LANES_ONLY_ROWS:\n", 1)),
        ("FORM_CHOICES naming such a section: localFluxAll's row takes the corrector at o6 in F64",
         sub(ME_GROUP, "    if lanes_only_nvidia(section, context):\n        return None\n",
             "    if False:\n        return None\n", 1)),
        ("every NVIDIA section taken for one only the lanes forms take, the table's own too",
         sub(ME_GROUP, "    return lanes_only(section) is not None\n", "    return True\n", 1)),
        ("the Taylor expansion taken for a section that mixes an intermediate",
         sub(ME_GROUP, "    return any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n",
             "    return True or any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n", 1)),
        ("the corrector taken for a section that mixes none",
         sub(ME_GROUP, "    return any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n",
             "    return False and any(p.kind is Kind.MIXING and p.first.tensor.is_tmp\n", 1)),
        ("the Taylor expansion at o4 in F32 on GB200 per element",
         sub(ME_GROUP, "    LanesOnlyWin('sm_100', Datatype.F32, (1, AUTO_LANES_ONLY_ROWS)),\n",
             "    LanesOnlyWin('sm_100', Datatype.F32, (56, 56)),\n", 1)),
        ("the elastic Taylor expansion at o6 in F64 on GB200 per element",
         sub(ME_GROUP, "    LanesOnlyWin('sm_100', Datatype.F64, (56, 56), MANY),\n)\n", ")\n", 1)),
        ("the columns of a win not read: the acoustic one at o6 in F64 in the slot form",
         sub(ME_GROUP, "           and (won.columns is None\n                or won.columns[0] <= columns <= won.columns[1])\n",
             "", 1)),
        ("the Taylor expansion on GH200 in the slot form, where GB200 won",
         sub(ME_GROUP, "    if any(arch.startswith(won.arch) and won.dtype is section.dtype\n",
             "    if any(won.dtype is section.dtype\n", 1)),
    ]),
    # `Options.form_dispatch` (R5a): beside the slot form `auto` takes, the per-element kernel where a row of
    # `element_group.DISPATCH_CHOICES` names the section -- its signature, columns, work, lanes_only, element type and
    # architecture (R5V2, Horizon 141985) -- built with every operand stored as the form stores it, and the launcher
    # and `launch_config_<kernel>` handing it the rounds the row names; `off`, and no part of the options line.
    # Each mutant has a test of its own.
    'formdispatch': ('tests/test_form_dispatch.py -n 4', [
        ("the last element of the last round handed to the form",
         sub(GEN, "          writer(f'below = {elements} * held + 1;')\n",
             "          writer(f'below = {elements} * held;')\n", 1)),
        ("the rounds counted in blocks, not in their elements",
         sub(GEN, "      elements = (self._dispatch_row.rounds * launch.mults_per_block\n",
             "      elements = (self._dispatch_row.rounds\n", 1)),
        ("one round whatever the row says",
         sub(GEN, "      elements = (self._dispatch_row.rounds * launch.mults_per_block\n",
             "      elements = (launch.mults_per_block\n", 1)),
        ("a per-element kernel whose grid covers the batch taken",
         sub(GEN, "    if why is None and twin._one_round(twin._launch.cooperative):\n",
             "    if False:\n", 1)),
        ("launch_config reporting the form's launch where the per-element kernel runs",
         sub(GEN, "      if self._small is not None:\n        with writer.If(self._dispatch_test(counts)):\n"
                  "          writer(f'return launch_config_",
             "      if False:\n        with writer.If(self._dispatch_test(counts)):\n"
             "          writer(f'return launch_config_", 1)),
        ("`off` building the per-element kernel too",
         sub(GEN, "        or self._small_pick is not None or opts.form_dispatch != 'auto'\n",
             "        or self._small_pick is not None or False\n", 1)),
        ("the output's columns not keyed: the elastic sections take the acoustic rows",
         sub(ME_GROUP, "        if entry.columns is not None and not (\n"
                       "                entry.columns[0] <= columns <= entry.columns[1]):\n",
             "        if False:\n", 1)),
        ("the output's rows not keyed: a row for the orders to o6 at every order",
         sub(ME_GROUP, "        if entry.rows is not None and signature[3] > entry.rows:\n", "        if False:\n", 1)),
        ("the parts of a signature a row leaves compared",
         sub(ME_GROUP, "        if any(want is not None and want != have\n", "        if any(want != have\n", 1)),
        ("a row of no rounds left to the rows after it",
         sub(ME_GROUP, "        return entry if entry.rounds else None\n",
             "        if entry.rounds:\n            return entry\n", 1)),
        ("the per-element kernel built with the caller's options alone, the operators packed",
         sub(GEN, "  asked.update(ELEMENT_OPTIONS)\n", "  asked.update(multi_element='off')\n", 1)),
        ("a per-element kernel taken whatever it stores",
         sub(GEN, "      if tuple(getattr(twin, field) for field in _STORAGE_FIELDS) != state:\n"
                  "        return f'storage of {tensor.alias}', None\n",
             "      if False:\n        return f'storage of {tensor.alias}', None\n", 1)),
        ("only the lanes forms' sections not keyed: localFluxAll takes the corrector's row",
         sub(ME_GROUP, "        if entry.lanes_only is not None and entry.lanes_only != only:\n",
             "        if False:\n", 1)),
        ("the operator work not keyed: localFluxNodal takes nodalFlux's row",
         sub(ME_GROUP, "        if entry.work is not None and not (\n", "        if False and not (\n", 1)),
        ("the rows on every architecture",
         sub(ME_GROUP, "                 and any(arch.startswith(a) for a in entry.archs))\n",
             "                 and True)\n", 1)),
        ("the rows on GB200 alone",
         sub(ME_GROUP, "_GB_GH = ('sm_100', 'sm_90')\n", "_GB_GH = ('sm_100',)\n", 1)),
        ("`off` in the options line, renaming every kernel",
         sub(OPTIONS, "        parse=parse_form_dispatch,\n        codegen=False,\n",
             "        parse=parse_form_dispatch,\n        codegen=True,\n", 1)),
        ("a launch boundary taken",
         sub(GEN, "    if len(gen._launch_groups()) != 1:\n      return 'launches'\n",
             "    if False:\n      return 'launches'\n", 1)),
    ]),
    # The Bernstein basis' predictor in the slot form (R5b): a chained section's phases by data flow
    # (`GroupSection.phases`, `_feeding`) -- the volume's Horner sums wait for the phase into `Q` that reads them, a
    # step left out that would read a later value keeps its run whole, an assignment ends what fed it; the copy after
    # the raise (`_raised_first`) where a section reads an element's tensor and then adds into it; `auto` where GB200
    # measured it (`AUTO_LANES_ONLY_ADDED`) and the batch it dispatches below.  Each mutant has a test of its own.
    'bernpred': ('tests/test_bernstein_predictor.py -n 4', [
        ("a run's phase kept whole, as `_steps` closed it",
         sub(ME_GROUP, "                mine = _feeding(run)\n", "                mine = {id(s) for s in run}\n", 1)),
        ("a step left out that reads a later value of an intermediate",
         sub(ME_GROUP, "        if any(id(later.dest) in reads for later in run[i + 1:]\n"
                       "               if id(later) in needed):\n",
             "        if False:\n", 1)),
        ("an assignment not ending what the steps before it fed",
         sub(ME_GROUP, "        if step.assigns:\n            wanted.discard(id(step.dest))\n",
             "        if False:\n            wanted.discard(id(step.dest))\n", 1)),
        ("the copy left ahead of the raise",
         sub(ME_GROUP, "    if updated:\n        products = _raised_first(products)\n",
             "    if False:\n        products = _raised_first(products)\n", 1)),
        ("the copy moved after the raise, the add flags not with it",
         sub(ME_GROUP, "        out[n] = dataclasses.replace(raised, add=False)\n"
                       "        out[n + 1] = dataclasses.replace(copied, add=True)\n",
             "        out[n] = raised\n        out[n + 1] = copied\n", 1)),
        ("the copy after the raise in every section, the Taylor expansion's too",
         sub(ME_GROUP, "    if updated:\n        products = _raised_first(products)\n",
             "    if True:\n        products = _raised_first(products)\n", 1)),
        ("the predictor's rule on every architecture",
         sub(ME_GROUP, "    LanesOnlyWin('sm_100', Datatype.F32, (56, 56), FEW),\n"
                       "    LanesOnlyWin('sm_100', Datatype.F64, (56, 56)),\n",
             "    LanesOnlyWin('', Datatype.F32, (56, 56), FEW),\n    LanesOnlyWin('', Datatype.F64, (56, 56)),\n", 1)),
        ("the elastic predictor at o6 in F32 in the slot form",
         sub(ME_GROUP, "    LanesOnlyWin('sm_100', Datatype.F32, (56, 56), FEW),\n",
             "    LanesOnlyWin('sm_100', Datatype.F32, (56, 56)),\n", 1)),
        ("the predictor taken for a section that mixes none and adds into nothing",
         sub(ME_GROUP, "    added = read_then_added(section)\n    table, name, what = (\n",
             "    added = None\n    table, name, what = (\n", 1)),
        ("the predictor's rounds halved",
         sub(ME_GROUP, "                   'slots', 7,\n"
                       "                   'the Bernstein basis\\' predictor and Taylor expansion at '\n",
             "                   'slots', 3,\n"
             "                   'the Bernstein basis\\' predictor and Taylor expansion at '\n", 1)),
    ]),
    # A sum's numbers made ones its instructions hold: the factor its numbers share and the runs it is cut into, what a
    # sum is and what ends it, what a scaled one costs, what stands in its place, which target holds which number, and
    # that the pass runs over the batch loop's body.
    'immediates': ('tests/test_immediates.py -n 4', [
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
         sub(ABSTR, "early_forward=early, own=own, numbers=numbers,\n", "early_forward=early, own=own,\n", 1)),
    ]),
    # Reads of a register written in place are never shared, merged or hoisted across the write: the builder's keys
    # carry a written value's writes so far, a read shared from ahead of a loop that writes it is refused where the
    # loop closes, a discarded attempt leaves both as they were; `cse` keys by the same writes, `licm` and
    # `converge_crosslane` leave a read of what their region writes where it stands.
    'cseguard': ('tests/test_pir_cse_guard.py -n 4', [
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
         sub(PASSES, "            out.append(replace(s, regions=tuple(regions)))\n            _bump(versions, written)\n",
             "            out.append(replace(s, regions=tuple(regions)))\n", 1)),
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
    # Two loads one round of the forward of memory takes, of which only one may be (`_Forward._clashes`): a load
    # taken from the registers of a load the round rebuilt onto lanes nothing read, and a load rebuilt onto such
    # lanes whose registers a load the round took reads.  One mutant a half, each caught by a test of its own: the
    # first by the image the walk meets first (and SeisSol's poroelastic predictor at order 3 on the oracle), the
    # second by the read of column 0 a loop's trip takes from the image the trip before staged.
    'fetchclash': ('tests/test_forward_clash.py::test_a_load_of_a_column_is_not_taken_from_an_image_the_round_rebuilt'
                   ' tests/test_forward_clash.py::test_an_image_a_load_is_taken_from_is_not_rebuilt_onto_unread_lanes'
                   ' tests/test_forward_clash.py::test_the_space_time_predictor_is_what_its_description_says[3]', [
        ("a load taken from registers a load the round rebuilt onto unread lanes",
         sub(FORWARD, "            if load is not None and self.loose.get(load, 0) & lanes:\n",
             "            if False:\n", 1)),
        ("a load rebuilt onto unread lanes whose registers a load the round took reads",
         sub(FORWARD, "                    if self.relied.get(store, 0) & rest & m:\n",
             "                    if False:\n", 1)),
    ]),
    # A register image filled flat from packed storage -- an element's operand stored sparse, read across the lanes
    # on AMD and Intel's SPMD lowering -- read at a row a lane picks (R6): the gather and the identity's diagonal
    # decline it (`_second_operand_flat`; SeisSol's nodal `fsgKernel` on every AMD target), an image laid out by its
    # box they still read, and the two-level lead reads it a fixed entry a block of lanes (`_linear_per_block`;
    # SeisSol's Bernstein derivative on PVC).  And the oracle's DPP multiply-adds, which run the AMD builds: a lane
    # of the row read, every lane's value before the line.  Each mutant has a test of its own.
    'flatimage': ('tests/test_flat_register_images.py -n 4', [
        ("the gather reading a flat image",
         sub(MULTILINEAR, "        if self._second_operand_flat():\n            return None\n"
                          "        if list(symbol.lead_dims) != [kpos] or symbol.lead_width != 1:\n",
             "        if list(symbol.lead_dims) != [kpos] or symbol.lead_width != 1:\n", 1)),
        ("the diagonal reading a flat image",
         sub(MULTILINEAR, "        if value is None or self._second_operand_flat():\n",
             "        if value is None:\n", 1)),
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
    'packreads': ('tests/test_operand_packing.py tests/test_fission_orders.py -n 4', [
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
    'packreadsauto': ('tests/test_operand_packing.py::test_how_a_run_is_read_where_nobody_asks '
                      'tests/test_operand_packing.py::test_a_run_is_read_as_the_caller_asks '
                      'tests/test_operand_packing.py::test_a_way_to_read_a_run_that_does_not_exist_is_refused '
                      'tests/test_operand_packing.py::test_the_max_1550_reads_whole_blocks_unasked '
                      'tests/test_pvc_table.py::test_the_rows_as_they_stand '
                      'tests/test_pvc_table.py::test_the_anchor_for_the_drivers_compiler_costs_the_reference_nothing '
                      'tests/test_pvc_table.py::test_the_order_8_derivative_is_read_in_blocks_with_the_anchor_alone', [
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
         sub(TARGET, "spmd_block_runs=False, pack_reads='held')\n", "spmd_block_runs=False)\n", 1)),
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
    # The table's column that keeps a kernel's packed operands `held` where both compilers together are faster so, and
    # the caller's word on it, which leaves the row's other columns.
    'heldrows': ('tests/test_pvc_table.py::test_the_table_refuses_what_it_cannot_mean '
                 'tests/test_pvc_table.py::test_the_anchor_for_the_drivers_compiler_costs_the_reference_nothing '
                 'tests/test_pvc_table.py::test_a_kernel_is_held_where_that_is_faster_for_both_compilers_together '
                 'tests/test_pvc_table.py::test_a_row_says_how_its_kernels_operands_are_read '
                 'tests/test_pvc_table.py::test_a_held_row_is_the_text_with_held_operands '
                 'tests/test_pvc_table.py::test_a_caller_says_how_operands_are_read_and_keeps_the_row', [
        ("the column passed over",
         sub(PVC_TABLE, "               if option not in own}\n",
             "               if option not in own and option not in CALLERS_OWN}\n", 1)),
        ("no row for a caller who says how operands are read",
         sub(PVC_TABLE, "CALLERS_OWN: Tuple[str, ...] = ('pack_reads',)\n", "CALLERS_OWN: Tuple[str, ...] = ()\n", 1)),
        ("the row's word before the caller's",
         sub(PVC_TABLE, "               if option not in own}\n", "               }\n", 1)),
        ("a row that says another way than held",
         sub(PVC_TABLE, "        if row.pack_reads not in (None, 'held'):\n", "        if False:\n", 1)),
        ("a kernel held that the two compilers together lose by",
         sub(PVC_TABLE, "'held over blocks x0.922 [0.929] under", "'held over blocks x0.922 [0.959] under", 1)),
        ("a measured row without the column",
         sub(PVC_TABLE, "           lane_anchor=True, dpas_window=True, pack_reads='held'),\n",
             "           lane_anchor=True, dpas_window=True),\n", 1)),
        ("the anchor with held operands where it costs the reference IGC",
         sub(PVC_TABLE, "held with a over held x1.008 [1.007]", "held with a over held x1.018 [1.007]", 1)),
    ]),
    # `Options.ceiling_dispatch`: the kernel's body a second time under launch bounds that leave a thread fewer
    # registers, which bounds and for which kernels, and the launcher that takes that function past three rounds.
    'ceilingdispatch': ('tests/test_ceiling_dispatch.py -n 4', [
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
        ("the margin above the need instead of below it",
         sub(CEILING, "        if blocks is not None or left >= need - MARGIN:\n",
             "        if blocks is not None or left >= need + MARGIN:\n", 1)),
        ("a ceiling for a body smaller than any measured",
         sub(CEILING, "    if blocks is None and need < LEAST:\n", "    if False:\n", 1)),
        ("more blocks than the shared memory has room for",
         sub(CEILING, "    if held is not None:\n        most = min(most, held)\n", "", 1)),
        ("a second function with every register the first one has",
         sub(CEILING, "            return (None if left >= hw.max_reg_per_thread // 4\n"
                      "                    else Ceiling(count, left))\n",
             "            return Ceiling(count, left)\n", 1)),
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
        ("the slot form's bodies by the rule of the per-element kernels",
         sub(GEN, "      if blocks is None and self._element_group is not None:\n"
                  "        blocks = ceiling.slot_blocks(self._context.target.hw, need,\n"
                  "                                     self._context.fp_type)\n", "", 1)),
        ("a second function for every body in the slot form",
         sub(CEILING, "    return (SLOT_BLOCKS if any(least <= need <= most for least, most in bands)\n",
             "    return (SLOT_BLOCKS if bands\n", 1)),
        ("the band of single precision for double",
         sub(CEILING, "             if str(hw.model).startswith(arch) and size == fp_type.size()]\n",
             "             if str(hw.model).startswith(arch) and size == 4]\n", 1)),
        ("GB200's bands of the slot form for every GPU",
         sub(CEILING, "             if str(hw.model).startswith(arch) and size == fp_type.size()]\n",
             "             if size == fp_type.size()]\n", 1)),
        ("the slot form's second function launched for as many rounds",
         sub(GEN, "             '< (count + round.first - 1) / round.first;')\n",
             "             '<= (count + round.first - 1) / round.first;')\n", 1)),
        ("a round that is full taken for one more",
         sub(GEN, "      writer('return (count + round.second - 1) / round.second '\n",
             "      writer('return (count + round.second) / round.second '\n", 1)),
        ("a round of the slot form counted in its blocks' warps",
         sub(GEN, "    elements = self._element_group.elements\n",
             "    elements = self._launch.mults_per_block\n", 1, within='Generator._generate_fewer_rounds')),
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
        ("the last element of the third round handed to the second function",
         sub(GEN, "          writer(f'from = static_cast<std::size_t>({elements}) * smCount * '\n"
                  "                 f'held + 1;')\n",
             "          writer(f'from = static_cast<std::size_t>({elements}) * smCount * '\n"
             "                 f'held;')\n", 1)),
        ("the ceiling's rounds counted in blocks, not in their elements",
         sub(GEN, "    elements = (ceiling.ROUNDS * launch.mults_per_block\n"
                  "                * max(1, self._stack))\n",
             "    elements = ceiling.ROUNDS * max(1, self._stack)\n", 1)),
        ("a second function launched that the compiler spilled for",
         sub(GEN, "    return (f'heldLarge > held && localLarge <= local + '\n"
                  "            f'{ceiling.SPILL}')\n",
             "    return 'heldLarge > held'\n", 1)),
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
         sub(GEN, "      if self._ceiling is not None and not large:\n        with writer.If(self._large_test(counts)):\n",
             "      if False:\n        with writer.If(self._large_test(counts)):\n", 1)),
        ("the option in the line of the options",
         sub(OPTIONS, "        parse=parse_ceiling_dispatch,\n        codegen=False,\n",
             "        parse=parse_ceiling_dispatch,\n        codegen=True,\n", 1)),
        ("the oracle reading the names of every kernel of the file",
         sub(ORACLE, "    return src if head < 0 or behind < 0 else src[:behind]\n",
             "    return src\n", 1)),
    ]),
    # The same where the tuner has picked a kernel for large batches and one for small ones, each a single function.
    'ceilingtuned': ('tests/test_batch_dispatch.py::'
                     'test_the_launcher_hands_small_batches_to_the_second_kernel', [
        ("a kernel the tuner picked given a second function",
         sub(GEN, "    if self._tuned is not None or (self._small is not None and not slots):\n"
                  "      return 'the tuner picked its kernels'\n", "", 1)),
        ("the tuner's kernel of small batches given a second function",
         sub(GEN, "      small._may_ceiling = False\n", "", 1)),
    ]),
}

#: What a test is told of the machine.  Wrong, it is skipped where it could
#: run, or launches where it must not, and either way the run is green.
MACHINE = Path('tests/harness/machine.py')
GPU_DETECT = Path('tests/harness/gpu_detect.py')
CONFTEST = Path('tests/conftest.py')
GROUPS['machine'] = ('tests/test_machine.py tests/test_gpu_detect.py', [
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


LOCK = Path('.mutation-in-progress')

#: The harness's own timeout (`MUTANT_TIMEOUT`): a hung run counted as caught
#: and named apart, its session stopped.  Beside the runner it mutates rather
#: than in the table.  `tests/test_mutation_harness.py` hangs a synthetic
#: group on purpose; run this with `TF_MUTANT_TIMEOUT` set, or the mutation
#: that drops the timeout waits out that group's ten minutes.
GROUPS['mutanttimeout'] = ('tests/test_mutation_harness.py', [
    ('a hung run counted as missed',
     sub(Path('tools/mutation_check.py'),
         "        return 'caught (timed out)'\n", "        return 'missed'\n", 1)),
    ('a hung run not named apart',
     sub(Path('tools/mutation_check.py'),
         "                TIMED_OUT_MUTANTS.append(f'{group}: {name}')\n", '', 1)),
    ('the hung session left running',
     sub(Path('tools/mutation_check.py'),
         '        os.killpg(proc.pid, signal.SIGKILL)\n', '        proc.kill()\n', 1)),
    ('the timeout never applied',
     sub(Path('tools/mutation_check.py'),
         '    if MUTANT_TIMEOUT is None:\n        return subprocess.run(',
         '    if True:\n        return subprocess.run(', 1)),
])

#: The harness's baseline (`run`): each group's target run unmutated before
#: its mutations, a target that fails making the group VOID.  Beside the
#: runner it mutates, as the timeout's group is; each mutation is caught by a
#: test of its own in `tests/test_mutation_harness.py`.
GROUPS['mutantbaseline'] = ('tests/test_mutation_harness.py', [
    ('the baseline skipped',
     sub(Path('tools/mutation_check.py'),
         '    base = _run_tests(target)\n',
         "    base = subprocess.CompletedProcess(target, 0, '', '')\n", 1)),
    ('the baseline run and its result ignored',
     sub(Path('tools/mutation_check.py'),
         '    if base.returncode != 0:\n', '    if False:\n', 1)),
    ('a target timing out unmutated taken as passing',
     sub(Path('tools/mutation_check.py'),
         '    if base.returncode != 0:\n',
         '    if base.returncode not in (0, TIMED_OUT):\n', 1)),
    ('a void group counted as caught',
     sub(Path('tools/mutation_check.py'),
         '        return 0, len(mutations)\n',
         '        return len(mutations), len(mutations)\n', 2)),
    ('a void group not named',
     sub(Path('tools/mutation_check.py'),
         "        VOID_GROUPS.append(f'{group} ({len(mutations)} mutants)')\n",
         '', 2)),
    ('a target whose tests are all skipped taken as passing',
     sub(Path('tools/mutation_check.py'),
         '    if _none_ran(base):\n', '    if False:\n', 1)),
    ('a target with one test skipped taken as all skipped',
     sub(Path('tools/mutation_check.py'),
         "    return 'skipped' in ended and not (\n"
         "        ended.keys() & {'passed', 'xfailed', 'xpassed'})\n",
         "    return 'skipped' in ended\n", 1)),
    ('a missed mutation silent about the tests skipped',
     sub(Path('tools/mutation_check.py'),
         '            if skipped and not hit:\n', '            if False:\n', 1)),
    ('a result held back until the run ends',
     sub(Path('tools/mutation_check.py'),
         '    print(line, flush=True)\n', '    print(line)\n', 1)),
    ('exit 0 despite a void group',
     sub(Path('tools/mutation_check.py'),
         '    return 0 if hit == total and not VOID_GROUPS else 1\n',
         '    return 0 if hit == total else 1\n', 1)),
])

#: A mutation is to leave a file that can be imported (`_applied`), whether
#: it lies in a statement or takes the start of one away.
GROUPS['mutantpython'] = ('tests/test_mutation_harness.py', [
    ('a mutation that leaves no Python made',
     sub(Path('tools/mutation_check.py'),
         "    wrong = (_no_python(text, out, first, last) if path.suffix == '.py'\n",
         "    wrong = (None if path.suffix == '.py'\n", 1)),
    ('a change that no statement is around not read',
     sub(Path('tools/mutation_check.py'),
         '    pieces = [out]\n    if around:\n',
         '    pieces = [out] if around else []\n    wrong = None\n    if around:\n', 1)),
    ('a method read as if it stood at the margin',
     sub(Path('tools/mutation_check.py'),
         "        pieces.insert(0, 'if True:\\n' + piece if piece[:1] == ' ' else piece)\n",
         '        pieces = [piece]\n', 1)),
])

#: And to stand where its name says (`_one_place`, `_span`): the line it
#: changes is the only one like it, or the function that has it is named.
GROUPS['mutantplace'] = ('tests/test_mutation_harness.py', [
    ('every place changed where one is meant',
     sub(Path('tools/mutation_check.py'),
         '    if count and found and found != count:\n', '    if False:\n', 1)),
    ('the places of an anchor among several not counted',
     sub(Path('tools/mutation_check.py'),
         '            _one_place(path, out.count(old), 1)\n', '', 1)),
    ('the places of a pattern not counted',
     sub(Path('tools/mutation_check.py'),
         '        _one_place(path, found, count)\n', '', 1)),
    ('the function that is named not looked at',
     sub(Path('tools/mutation_check.py'),
         '        start, end = _span(path, text, within)\n',
         '        start, end = 0, len(text)\n', 1)),
    ('a method known by its own name',
     sub(Path('tools/mutation_check.py'),
         "            name = inside + part.name if hasattr(part, 'name') else None\n",
         "            name = getattr(part, 'name', None)\n", 1)),
    ('the first function of a name taken',
     sub(Path('tools/mutation_check.py'),
         '    if len(spans) != 1:\n', '    if not spans:\n', 1)),
])

#: What a caller is told this TensorForge does, by name and backend
#: (`interop.supports`): SeisSol generates its face traces and its plasticity
#: by the answer, so a yes where the kernels are not checked, or a no where
#: they are, changes what it generates.
GROUPS['features'] = ('tests/test_features.py', [
    ('row_blocks answered no under every backend',
     sub(INTEROP, "FEATURES = {'row_blocks': frozenset({'cuda'}),",
         "FEATURES = {'row_blocks': frozenset(),", 1)),
    ('row_blocks answered yes under ESIMD, which refuses it',
     sub(INTEROP, "{'row_blocks': frozenset({'cuda'})",
         "{'row_blocks': frozenset({'cuda', 'esimd'})", 1)),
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
    ('any name answered yes under CUDA',
     sub(INTEROP, '    return backend in FEATURES.get(feature, ())\n',
         "    return backend == 'cuda'\n", 1)),
    ('the backend not asked',
     sub(INTEROP, '    return backend in FEATURES.get(feature, ())\n',
         '    return feature in FEATURES\n', 1)),
])

#: What an option holds of a value the caller passed: a switch passed as a
#: number, and a number where the option counts.
GROUPS['optionvalues'] = ('tests/test_options.py', [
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
    'tests/test_merged_recurrences.py tests/test_merged_guards.py '
    'tests/test_rotation_slots.py -n 4', [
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

#: A sum started from `0.0 * X` (SeisSol's LSW friction kernel): the product
#: added on with an operand that stores nothing adds zero and is dropped, and
#: an assignment of one stays, writing its zeros.
GROUPS['zeroproduct'] = ('tests/test_zero_product.py -n 4', [
    ('an add of a product with an operand that stores nothing kept',
     sub(LEGALIZE, '      if isinstance(descr, MultilinearDescr) and _adds_zero(descr):\n'
                   '        continue\n', '', 1)),
    ('an assignment of a product with an operand that stores nothing dropped',
     sub(LEGALIZE, '  return bool(d.add) and any(\n', '  return any(\n', 1)),
])

#: Where a list may be cut into runs of the batch: whatever reads a temporary
#: keeps the cut away from it (`generator.fission_cuts`), not a product's
#: operands alone.
GROUPS['fissioncuts'] = ('tests/test_fission.py -n 4', [
    ('the condition an operation runs under not counted',
     sub(GEN, '                 for view in (*op.reads(), *op.condition_reads()))\n',
         '                 for view in op.reads())\n', 1)),
    ("a product's operands alone counted",
     sub(GEN, '                 for view in (*op.reads(), *op.condition_reads()))\n',
         "                 for view in (*(getattr(op, 'ops', None) or ()),\n"
         '                              *op.condition_reads()))\n', 1)),
])

#: The host oracle's models of what an AMD build's products take
#: (`kernel_eval`): the wave's matrix instructions with their modifiers, the
#: tile exchanges, the row share, the swaps and masked merges, the BF16 split
#: and packing, and the reads of a lane that takes no part.
GROUPS['amdoracle'] = ('tests/test_amd_oracle.py -n 4', [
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
GROUPS['amdformula'] = ('tests/test_amd_layouts.py -n 4', [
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

#: A kernel handed over as terms: whoever wrote the call never learns how the
#: kernel wants its operands stored, so none may be given an order of its own
#: or a packing, whatever the environment asks for.
GROUPS['termstorage'] = ('tests/test_term_interface.py', [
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

#: A sparse factor whose first entry is not in row 0, or not in column 0: its
#: pattern is asked in the tensor's rows, and what a lane reads is counted
#: from the box.
GROUPS['sparsebox'] = ('tests/test_sparse_box.py -n 4', [
    ('the pattern asked in the rows of the box',
     sub(SYM, '            runIdx[leadidx] = offset + i\n',
         '            runIdx[leadidx] = i\n', 1)),
    ('the entry of a run\'s first row looked up in the rows of the box',
     sub(SYM, '              runIdx[leadidx] = offset + rngS\n',
         '              runIdx[leadidx] = rngS\n', 1)),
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

#: The cases' inputs and references, which only a machine with a GPU would
#: otherwise notice, and the oracle run that holds the kernels to them.
GROUPS['casereferences'] = (
    'tests/test_case_references.py tests/test_kernels.py -n 4', [
        ("a case's inputs drawn from a hash salted anew in every process",
         sub(Path('tests/harness/runner.py'),
             '    digest = hashlib.sha256(f"{name}\\0{arch}".encode()).digest()\n'
             '    return int.from_bytes(digest[:4], "little")\n',
             '    return abs(hash((name, arch))) & 0xFFFFFFFF\n', 1)),
        ('an operand transposed by `target` and by `permute`',
         sub(Path('tests/harness/runner.py'),
             'permute=[list(range(len(t))) for t in d.target]',
             'permute=d.permute', 1)),
        ('a vector the batch shares read as one of each element',
         sub(Path('tests/cases/lead_window_spans_two_blocks.py'),
             '"bij,k->bijk", inputs["A"], inputs["v"][0]',
             '"bij,bk->bijk", inputs["A"], inputs["v"].reshape(BATCH, -1)', 1)),
        ('a destination added to looked for among the inputs',
         sub(Path('tests/cases/lead_window_spans_two_blocks.py'),
             'np.array(dest_in, copy=True)', 'np.array(inputs["D"])', 1)),
        ('any result taken for the reference',
         sub(Path('tests/harness/runner.py'),
             '    return RunResult(ok, ', '    return RunResult(True, ', 1)),
        ('one element of the batch run on the oracle',
         sub(Path('tests/harness/oracle.py'),
             'elements=batch', 'elements=1', 1)),
    ])

#: The barrier objects of multiplications wider than a wave: the prologue and
#: the rendezvous as the compiler builds them.  The header's need `hipcc`:
#: without one the tests that read the machine code are skipped.
GROUPS['namedbarriers'] = ('tests/test_named_barriers.py -n 4', [
    ('the objects given a count of one wave',
     sub(HIP, '  __builtin_amdgcn_s_barrier_init(barrier, Waves);\n',
         '  __builtin_amdgcn_s_barrier_init(barrier, 1);\n', 1)),
    ('the objects joined ahead of the block\'s barrier',
     sub(HIP, '  __syncthreads();\n  __builtin_amdgcn_s_barrier_join(barrier);\n',
         '  __builtin_amdgcn_s_barrier_join(barrier);\n  __syncthreads();\n', 1)),
    ('a rendezvous without its signal',
     sub(HIP, '  __builtin_amdgcn_s_barrier_signal_var(barrier, 0);\n'
              '  __builtin_amdgcn_s_barrier_wait(1);\n',
         '  __builtin_amdgcn_s_barrier_wait(1);\n', 1)),
    ('the count in lanes',
     sub(HIP_LEXIC, 'joinNamedBarrier<{num_threads // wave}>(',
         'joinNamedBarrier<{num_threads}>(', 1)),
])

#: What the hardware table says an AMD part has.
GROUPS['amdtable'] = ('tests/test_amd_caps.py -n 4', [
    ('the cache beside gfx1250\'s LDS given to a block as well',
     sub(Path('src/tensorforge/common/vm/hw_descr_db.yml'),
         '  max_local_mem_size_per_block: 320kB\n',
         '  max_local_mem_size_per_block: 384kB\n', 1)),
])

#: That a matrix instruction's wave runs in step (`amd.convergence`), and the
#: oracle's refusal of one part of whose wave a condition holds off
#: (`Lockstep.outside`).
GROUPS['amdinstep'] = (
    'tests/test_amd_wave_in_step.py tests/test_amd_oracle.py -n 4', [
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

GROUPS['amdflat'] = ('tests/test_flat_register_images.py -n 4', [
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

#: What a large test leaves behind in its process.
GROUPS['clearing'] = ('tests/test_machine.py', [
    ('what a large test leaves kept',
     sub(MACHINE, '        if held() > self.held + LEFT:\n',
         '        if False:\n', 1)),
    ('what is free kept by the allocator',
     sub(MACHINE, '                trim(0)\n', '                pass\n', 1)),
])

#: How many processes `-n auto` starts.  One too many and the system kills
#: one, or the machine no longer answers: the run ends without a result.
GROUPS['workers'] = ('tests/test_machine.py', [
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
GROUPS['knownfailures'] = ('tests/test_known_failures.py --runxfail -n 4', [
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
    ('the collected tests not remembered, so that no entry is missed',
     sub(Path('tests/conftest.py'),
         '    config.stash[COLLECTED] = set(ids)\n',
         '    config.stash[COLLECTED] = set()\n', 1)),
])

#: The parts of a run (`--part`): a test in none of them is one that no
#: machine runs.
GROUPS['parts'] = ('tests/test_known_failures.py --runxfail -n 4', [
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
    ('what a part leaves out not said',
     sub(CONFTEST, '        config.hook.pytest_deselected(items=left)\n', '',
         1)),
])

#: That what a kernel reads from shared memory it has written, asked of the
#: text of every lowering.
GROUPS['sharedwindows'] = ('tests/test_shared_windows.py -n 4', [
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

#: That a compiler which is not there, or cannot say, leaves a test skipped and
#: not failed.
GROUPS['compilers'] = (
    'tests/test_compilers_asked_for.py tests/test_syntax.py::'
    'test_a_toolkit_older_than_the_runtime_s_header_is_not_an_answer', [
    ('a name the environment gives taken for a program',
     sub(Path('tests/harness/toolchain.py'),
         'return shutil.which(named) if named else None', 'return named', 1)),
    ('a toolkit that takes no kernel taken for a verdict on one',
     sub(Path('tests/harness/syntax.py'),
         '    if _NO_SUCH_HEADER in lowered:\n', '    if False:\n', 1)),
])

#: That what a body reads twice for the registers' sake is read twice by the
#: compiler too, and only that is fenced.
GROUPS['keptrereads'] = ('tests/test_kept_rereads.py', [
    ('a load read again on purpose not told from one that is not',
     sub(BUILD, "                attrs += [('reread', True)]\n",
         '                pass\n', 1)),
    ('the operations of a group of elements fenced apart',
     sub(BUILD, "            if getattr(self.context, 'reread_per_operation', "
                "False):\n", '            if True:\n', 1)),
    ('the loads of one operation fenced from each other',
     sub(EMIT, '        if self._readers.get(base, frozenset()) - '
               '{operation}:\n',
         '        if self._readers.get(base):\n', 1)),
    ('a buffer no other operation read fenced for those one did',
     sub(EMIT, '        if self._readers.get(base, frozenset()) - '
               '{operation}:\n',
         '        if frozenset().union(*self._readers.values()) - '
         '{operation}:\n', 1)),
    ('a second fence for the second buffer',
     sub(EMIT, '                self.writer(fence)\n'
               '                self._readers = {}\n',
         '                self.writer(fence)\n'
         '                self._readers.pop(base)\n', 1)),
    ('a fence under a condition counted behind it',
     sub(EMIT, '        for base, readers in before.items():\n',
         '        for base, readers in ():\n', 1)),
    ('what a region read forgotten behind it',
     sub(EMIT, '        for base, readers in before.items():\n',
         '        self._readers = {}\n'
         '        for base, readers in before.items():\n', 1)),
    ('a rendezvous not taken for a fence',
     sub(EMIT, '                # no compiler takes a value across it.\n'
               '                self._readers = {}\n',
         '                pass\n', 1)),
    ("the fence ptxas's own, which nvcc does not see",
     sub(CUDA_LEXIC, "    return 'asm volatile(\"\" ::: \"memory\");'\n",
         "    return 'asm volatile(\"\");'\n", 1)),
    ('AMD told as well',
     sub(HIP_LEXIC, "    # up to 12 %.\n    return None\n",
         "    # up to 12 %.\n    return super().reread_fence()\n", 1)),
    ('nvcc under HIP not told',
     sub(HIP_LEXIC, "      return super().reread_fence(num_threads, hw)\n",
         "      return None\n", 1)),
    ('ptxas not kept from the reads',
     sub(EMIT, "            lanes = (getattr(self.context, 'mult_lanes', None)\n"
               '                     if self._converged else None)\n',
         '            lanes = None\n', 1)),
    ('a rendezvous under a condition of a lane',
     sub(EMIT, "            lanes = (getattr(self.context, 'mult_lanes', None)\n"
               '                     if self._converged else None)\n',
         "            lanes = getattr(self.context, 'mult_lanes', None)\n", 1)),
    ('half a warp waiting for the whole of it',
     sub(CUDA_LEXIC, '      if num_threads < wave:\n'
                     '        return self.sync_mult(num_threads, hw)\n'
                     "    return 'asm",
         '      if num_threads < wave:\n'
         '        return self.sync_simd()\n'
         "    return 'asm", 1)),
])

#: A body near the register file is written in its own order, one for a group
#: of elements fenced.
GROUPS['textorder'] = (
    'tests/test_text_order.py tests/test_pin_loads.py '
    'tests/test_lanes_rule.py'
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
         sub(GEN, '                  self._element_group is not None)\n',
             '                  False)\n', 1)),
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

#: What the tests of staged operands and of the loop around them read off the
#: text.
GROUPS['stagedtext'] = (
    'tests/test_flag_modes.py tests/test_preload_lead_origin.py '
    'tests/test_preload_prologue.py tests/test_esimd_staging.py '
    'tests/test_wrap_loads.py::test_pass_is_inert_when_disabled -n 4', [
        ('a mask the caller promised checked for null',
         sub(Path('src/tensorforge/backend/instructions/batch_loop.py'),
             "        if self._flags is FlagMode.OPTIONAL:\n"
             "            read = f'{flags} == nullptr ? 1 : {read}'\n",
             "        if True:\n"
             "            read = f'{flags} == nullptr ? 1 : {read}'\n", 1)),
        ('the image a destination was staged in not found again',
         sub(MLB, '    return (offset - shift - theta) % span == 0\n',
             '    return False\n', 1)),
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

#: What holds SeisSol's kernels against NumPy.  Broken, it would find every
#: one of them right, or excuse the ones that are not.
NUMBERS = Path('tests/test_seissol_numbers.py')
EVALUATE = Path('tests/harness/evaluate.py')
SUBJECT = Path('tests/harness/subject.py')
HOST_RUN = Path('tests/harness/oracle.py')
LEDGER = Path('tests/harness/ledger.py')
GROUPS['numbersharness'] = ('tests/test_numbers_harness.py -n 4', [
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
     sub(HOST_RUN, 'cells[start:start + per] = True', 'cells[:] = True', 1)),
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
    'tests/test_numbers_harness.py::test_an_operation_is_left_out_where_its_'
    'guard_does_not_hold '
    'tests/test_numbers_harness.py::test_an_operation_under_two_guards_runs_'
    'where_both_hold '
    'tests/test_numbers_harness.py::test_a_guard_asks_for_the_condition_as_it_'
    'is_by_then '
    'tests/test_plasticity_numbers.py::test_a_cell_is_found_by_its_number', [
        ('an operation computed whatever its guard says',
         sub(EVALUATE, 'return _guarded(d, step) if d.guarded() else step',
             'return step', 1)),
        ('a condition that must not hold taken for one that must',
         sub(EVALUATE, 'bool(arrays[name].flat[0]) is not negated\n',
             'bool(arrays[name].flat[0])\n', 1)),
        ('one condition of a guard asked',
         sub(EVALUATE, 'for literal in d.condition]',
             'for literal in d.condition[:1]]', 1)),
        ('a guard asked of what its condition holds instead',
         sub(EVALUATE, '            if value in over:\n',
             '            if False:\n', 1)),
        ('a cell numbered as its element is',
         sub(SUBJECT, "_rng('cells', batch).permutation(2 * batch)[:batch]",
             'np.arange(batch)', 1)),
    ])

#: How far a number is from the one wanted, where a test or a tool of the
#: host oracle asks for itself, and one that asks past a NaN again.
COMPARE = Path('tests/harness/compare.py')
CORPUS_CHECK = Path('tools/host/corpus_check.py')
GROUPS['distances'] = (
    'tests/test_compare.py tests/test_host_reference.py', [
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
         sub(Path('tests/test_trip_shards.py'),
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

#: Who says which tests cannot see a wrong number.
BLIND_TESTS = Path('tools/host/blind_tests.py')
GROUPS['blindtests'] = ('tests/test_host_reference.py -k blind', [
    ('two builds spoiled alike',
     sub(BLIND_TESTS, 'self._random.uniform(1000, 2000)', '1000', 1)),
    ('a large number moved within its tolerance',
     sub(BLIND_TESTS, ' * max(1, abs(value))', '', 1)),
    ('every cell for the one stored last',
     sub(BLIND_TESTS, "or self.by == 'last' and at != self._stored",
         'or False', 1)),
    ('a zero for the last number stored',
     sub(BLIND_TESTS, ' and _number(value) and value != 0:', ':', 1)),
    ('a test that asked for nothing named',
     sub(BLIND_TESTS, "if dict(report.user_properties).get('evaluations'))",
         "if dict(report.user_properties))", 1)),
    ('what the tests before it asked for counted as well',
     sub(BLIND_TESTS, '    _spoiler.asked = 0\n', '    pass\n', 1)),
    ('a run that did not come to its end taken for one that did',
     sub(BLIND_TESTS, 'return 0 if status in (0, 1) else status',
         'return status or 5', 1)),
])

GROUPS['benchcheck'] = ('tests/test_bench_partition.py -k checksum', [
    ('a checksum that is no number ending the campaign',
     sub(Path('tools/bench/run.py'), '            except json.JSONDecodeError:\n',
         '            except KeyError:\n', 1)),
])

#: And what it finds: defects that leave the code compiling and the numbers
#: of SeisSol's kernels wrong.  A few quick kernels of the ones in every run.
NO_ZEROS = ('the zeros of an assignment not written',
            sub(STORE, '    if src_bbox.rank() == 0:\n'
                       '      return\n'
                       '    gaps = [', '    return\n    gaps = [', 1))
GROUPS['seissolnumbers'] = (' '.join(
    'tests/test_seissol_numbers.py::test_a_kernel_computes_what_its_'
    f'description_says[{kernel}]' for kernel in (
        'acoustic-linearck-o3-s-gpu_volume-default',
        'acoustic-linearck-o6-d-gpu_derivativeTaylorExpansion-default',
        'elastic-linearck-o5-d-gpu_volume-slots',
        'poroelastic-stp-o3-d-gpu_localFluxAll-default',
        'seissol63/oneapi/viscoelastic-3-d-s1-gpu_volumeExt-default',
        'viscoacoustic-linearck-o5-d-gpu_localFluxAll-default')) + ' -n 4', [
    NO_ZEROS,
    ('two buffers of a multiplication in the same bytes',
     sub(ALLOC, '        taken = sorted((placed[n], placed[n] + by_bit[n].size)',
         '        taken = sorted((placed[n], placed[n]) ', 1)),
    ('what an operand holds for the next element read from this one',
     sub(WRAP, '        tail_copy.given(l.k, l.next)\n',
         '        tail_copy.given(l.k, l.k)\n', 1)),
    ('the first operand of a merged run taken in another order',
     sub(Path('src/tensorforge/generators/rolling.py'),
         '        variants.append(Variant(stand_in, tuple(column)))\n',
         '        variants.append(Variant(stand_in, tuple(\n'
         '            column if index else reversed(column))))\n', 1)),
    ('a read of what another lane wrote not waited for',
     sub(BARRIERS, '            for hit in hits:\n                needed = True',
         '            for hit in ():\n                needed = True', 1)),
    ('an entry of another lane read from the lane itself in the slot form',
     sub(ME_SECTION,
         '                    self.brought(tensor, row, -1), '
         'self.source(term),\n',
         '                    self.brought(tensor, row, -1), self.lane,\n', 1)),
])

#: The same asked of every kernel (`--seissol`), here of one configuration.
GROUPS['seissolall'] = (
    'tests/test_seissol_numbers.py --seissol -m not(gpu) -n 4 '
    '-k viscoacoustic-linearckanelastic-o3-d', [NO_ZEROS])

#: And on a device, for what the oracle does not see: the launch, the
#: compiler and the header.  Without a GPU the tests skip, and the mutants
#: survive.
GROUPS['seissoldevice'] = (
    'tests/test_seissol_numbers.py -m gpu -k gpu_volume', [
        NO_ZEROS,
        ('shared memory for half of the block',
         sub(GEN, "      writer(f'config.sharedMemBytes = {shmemsize};')\n",
             "      writer(f'config.sharedMemBytes = {shmemsize} / 2;')\n", 1)),
    ])

#: Stores of the same bits, which the race tracker does not hold against each
#: other (`kernel_eval.Races`), and the limit a caller sets.
GROUPS['samebits'] = (' '.join('tests/test_races.py::test_' + name for name in (
        'lanes_that_store_the_same_bits_do_not_race',
        'a_bit_of_difference_is_a_race',
        'what_comes_behind_such_stores_lies_behind_each',
        'each_of_them_lies_behind_what_the_first_replaced',
        'a_store_over_an_unordered_read_is_a_race_whatever_it_stores',
        'the_bits_of_a_copy_are_not_asked',
        'a_run_is_given_up_at_the_limit_the_caller_sets')), [
    ('two numbers compared and not their bits',
     sub(ORACLE, "return struct.pack('<d', a) == struct.pack('<d', b)",
         'return a == b', 1)),
    ('any two stores taken for the same',
     sub(ORACLE, '                and _same_bits(was, value))\n',
         '                )\n', 1)),
    ('of the stores of the same bits only the last one kept',
     sub(ORACLE, 'self._writes[slot] = (*apart, (self.lane, self.time))',
         'self._writes[slot] = ((self.lane, self.time),)', 1)),
    ('a further store of the same bits not asked what it lies behind',
     sub(ORACLE, 'replaced, seen = self._before[slot]',
         'replaced, seen = (), {}', 1)),
    ('what a number replaced forgotten when it is stored again',
     sub(ORACLE, '        if not same:\n            self._before[slot]',
         '        if not same or not apart:\n            self._before[slot]',
         1)),
    ('a copy taken for a store of its bits',
     sub(ORACLE, '        self._writes[slot] = ((lane, self.time),)\n'
                 '        self._reads.pop(slot, None)\n'
                 '        self._before.pop(slot, None)\n',
         '        self._writes[slot] = ((lane, self.time),)\n'
         '        self._reads.pop(slot, None)\n', 1)),
    ('a store over an unordered read let pass where it changes nothing',
     sub(ORACLE, '        for other, when in self._reads.get(slot, {}).items():'
                 '\n', '        for other, when in (\n'
         '                {} if same else self._reads.get(slot, {})).items():'
         '\n', 1)),
    ("the caller's limit kept from the lanes that run together",
     sub(ORACLE, 'interp = Interp(mem, env, limit)\n                    '
                 'interp.wave', 'interp = Interp(mem, env)\n'
         '                    interp.wave', 1)),
    ("the caller's limit kept from a lane alone",
     sub(ORACLE, 'interp = Interp(mem, env, limit)\n    try:',
         'interp = Interp(mem, env)\n    try:', 1)),
])

#: The tensors in global memory, which the race tracker watches as it does
#: shared memory, the fence of a wave's lanes, and atomic additions
#: (`kernel_eval.Races`).
GROUPS['globalraces'] = (' '.join(
    ['tests/test_races.py::test_' + name for name in (
        'every_memory_the_lanes_share_is_watched',
        'what_a_lane_has_to_itself_is_not_watched',
        'a_barrier_orders_both_memories',
        'a_race_in_global_memory_names_the_cell_and_both_lines',
        'a_line_that_reads_two_tensors_is_reported_for_each',
        'what_another_multiplication_loads_of_a_tensor_it_drops',
        'a_multiplication_is_as_wide_as_the_launch_has_it',
        'a_lane_without_an_element_drops_what_it_loads',
        'the_mask_is_asked_in_every_trip',
        'what_is_loaded_ahead_is_for_the_element_ahead',
        'a_group_past_the_end_has_no_first_element',
        'a_load_taken_out_of_its_guard_is_dropped_outside',
        'what_nothing_reads_of_a_vector_is_dropped',
        'what_is_loaded_behind_such_a_vector_counts',
        'warps_that_share_the_elements_hand_rows_to_each_other',
        'within_a_wave_a_fence_of_the_compiler_is_the_barrier',
        'a_fence_orders_the_memory_it_names',
        'nothing_else_is_one',
        'a_fence_waits_for_nobody_and_orders_those_that_reach_it',
        'atomic_additions_need_no_order_among_each_other',
        'each_of_them_needs_it_with_what_is_no_addition',
        'what_is_no_addition_needs_it_with_them',
        'an_addition_behind_a_store_lies_behind_it',
        'lanes_that_read_their_own_rows_need_no_barrier',
        'a_barrier_missing_in_global_memory_is_reported',
        'a_slot_without_an_element_reads_the_rows_of_the_first',
        'lanes_beyond_the_rows_load_the_first_cell_for_nothing')]
    + ['tests/test_multi_element.py::'
       'test_a_row_of_the_next_warp_that_comes_along_is_not_read',
       'tests/test_numbers_harness.py::'
       'test_the_oracle_is_told_how_many_lanes_a_wave_has']), [
    ('the tensors in global memory not watched',
     sub(ORACLE, '        return key if known else None\n',
         '        return None\n', 1)),
    ('the entries of a table of pointers not watched',
     sub(ORACLE, r"_TENSOR = re.compile(r'm\d+(?:@\d+)?')",
         r"_TENSOR = re.compile(r'm\d+')", 1)),
    ("a lane's own array taken for a tensor by its name",
     sub(ORACLE, 'bool(self._TENSOR.fullmatch(base))',
         'bool(self._TENSOR.match(base))', 1)),
    ('a race that does not say what lies behind it',
     sub(ORACLE, '                               self._said[when]))',
         "                               ''))", 1)),
    ('one report for all the tensors a line reads',
     sub(ORACLE, 'key = (kind, buffer, self.statement, lane, other)',
         'key = (kind, self.statement, lane, other)', 1)),
    ('what another multiplication drops held against the stores',
     sub(ORACLE, 'return (self.lanes is not None and isinstance(slot, tuple)',
         'return (False and isinstance(slot, tuple)', 1)),
    ("the same ahead of two stores of one number",
     sub(ORACLE, '            for other, when in seen.items():\n'
                 '                if not (self._ordered(slot, other, when)\n'
                 '                        or self._dropped(slot, other)):',
         '            for other, when in seen.items():\n'
         '                if not self._ordered(slot, other, when):', 1)),
    ("another multiplication's loads of shared memory let pass",
     sub(ORACLE, 'return (self.lanes is not None and isinstance(slot, tuple)',
         'return (self.lanes is not None', 1)),
    ('all the lanes of a block taken for one multiplication',
     sub(ORACLE,
         '        mem.tracker = Races(lanes=own, text=body)\n    if strays ',
         '        mem.tracker = Races(text=body)\n    if strays ', 1)),
    ('those of every block but the first as well',
     sub(ORACLE, '                mem.tracker = Races(lanes=own, text=body)\n'
                 '            groups = []',
         '                mem.tracker = Races(text=body)\n'
         '            groups = []', 1)),
    ('the elements that the warps of a block share taken for their own',
     sub(ORACLE, 'own = None if Races._MASK.search(body) else lanes',
         'own = lanes', 1)),
    ('the mask of a lane without an element not asked',
     sub(ORACLE, "        if kind == 'mask':\n"
                 '            tracker.mask(stmt, lanes)\n'
                 "        elif kind == 'first':\n",
         "        if kind == 'first':\n", 1)),
    ('a lane without an element that never gets one',
     sub(ORACLE, "            (without.discard if it.env[said.group('name')]\n"
                 '             else without.add)(it.lane)\n',
         "            if not it.env[said.group('name')]:\n"
         '                without.add(it.lane)\n', 1)),
    ('what is loaded ahead taken for the element at hand',
     sub(ORACLE, "ahead.group(1) if ahead else ''", "''", 1)),
    ('the first group of a loop taken for the own of every lane',
     sub(ORACLE, "or which == 'peel_' and self.lane in self._past)",
         'or False)', 1)),
    ('a lane without a first group taken for one without a next',
     sub(ORACLE, "or which == 'peel_' and self.lane in self._past)",
         'or which and self.lane in self._past)', 1)),
    ("the next round of a run taken for the next element",
     sub(ORACLE, r"r'\b(peel_|wrap_)glb_m\d'", r"r'\b(peel_|wrap_)glb_'", 1)),
    ('what a lane loads outside its guard held against the stores',
     sub(ORACLE, 'tracker.outside = guard is not None and not it.ev(guard)',
         'tracker.outside = False', 1)),
    ('a load taken out of its guard let pass inside it as well',
     sub(ORACLE, 'tracker.outside = guard is not None and not it.ev(guard)',
         'tracker.outside = guard is not None', 1)),
    ('what nothing reads of a vector held against the stores',
     sub(ORACLE, 'tracker.unread = k not in tracker.parts',
         'tracker.unread = False', 1)),
    ('a number that the kernel reads taken for one that nothing reads',
     sub(ORACLE, 'tracker.unread = k not in tracker.parts',
         'tracker.unread = True', 1)),
    ('a number of a vector that is also used whole let pass',
     sub(ORACLE, 'if at.count(None) == 1}', 'if at}', 1)),
    ('a number of one vector dropped in the next as well',
     sub(ORACLE, '        tracker.unread = False\n        return Vec(loaded)',
         '        return Vec(loaded)', 1)),
    ('what a lane without an element loads of shared memory let pass',
     sub(ORACLE, 'if isinstance(slot, tuple) and self._for_none():',
         'if self._for_none():', 1)),
    ('a release alone taken for a hand-over',
     sub(ORACLE, '__ATOMIC_(?:ACQ_REL|SEQ_CST)', '__ATOMIC_(?:ACQ_REL|'
                 'SEQ_CST|RELEASE)', 1)),
    ('an acquire alone taken for a hand-over',
     sub(ORACLE, '__ATOMIC_(?:ACQ_REL|SEQ_CST)', '__ATOMIC_(?:ACQ_REL|'
                 'SEQ_CST|ACQUIRE)', 1)),
    ('a fence at any scope taken for one of a wave',
     sub(ORACLE, '"wavefront"(?P<of>', '"\\w+"(?P<of>', 1)),
    ('a fence that waits for the lanes that do not reach it',
     sub(ORACLE, "            return 'fence'\n", "            return 'barrier'"
                 "\n", 1)),
    ('the lanes of all waves ordered by the fence of one',
     sub(ORACLE, '                tracker.fence([it.lane for it in lanes\n'
                 '                               if it.lane // it.wave == wave]'
                 ', stmt)',
         '                tracker.fence([it.lane for it in lanes], stmt)', 1)),
    ('a wave of 64 lanes on every target',
     sub(ORACLE, '            for wave in sorted({it.lane // it.wave for it in '
                 'lanes}):\n                tracker.fence([it.lane for it in '
                 'lanes\n                               if it.lane // it.wave '
                 '== wave], stmt)',
         '            for wave in sorted({it.lane // 64 for it in lanes}):\n'
         '                tracker.fence([it.lane for it in lanes\n'
         '                               if it.lane // 64 == wave], stmt)', 1)),
    ('a fence of one memory taken for one of all',
     sub(ORACLE, '        for met in ([self._fenced.setdefault(kind, {}) for '
                 'kind in kinds]\n                    or [self._met]):',
         '        for met in [self._met]:', 1)),
    ('a fence of one memory that orders nothing',
     sub(ORACLE, "        met = self._fenced.get('global' if isinstance(slot, "
                 "tuple)\n                               else 'local')\n",
         '        met = None\n', 1)),
    ('the two memories of a fence mixed up',
     sub(ORACLE, "self._fenced.get('global' if isinstance(slot, tuple)\n"
                 "                               else 'local')",
         "self._fenced.get('local' if isinstance(slot, tuple)\n"
         "                               else 'global')", 1)),
    ('an atomic addition taken for a load and a store',
     sub(ORACLE, '            tracker.adding = True\n',
         '            tracker.adding = False\n', 1)),
    ('a store behind additions taken for one more of them',
     sub(ORACLE, 'same = self.adding and slot in self._added',
         'same = slot in self._added', 1)),
    ('the additions ahead of a store remembered behind it',
     sub(ORACLE, '            (self._added.add if self.adding else '
                 'self._added.discard)(slot)\n',
         '            if self.adding:\n                self._added.add(slot)\n',
         1)),
    ("a wave's lanes kept from the oracle",
     sub(Path('tests/harness/oracle.py'),
         'wave=gen._context.target.hw.vec_unit_length', 'wave=64', 1)),
])


#: A sum an intermediate gathers and the cell takes once (the nodal branch's
#: corrector, its four faces): products into the cell, summed before the
#: value it held in every form, and what is no such sum refused with what is
#: in the way; and the reason in the comment of a kernel built per element.
GROUPS['gathered'] = (
    ' '.join(f'tests/test_nodal_corrector.py::{t}' for t in (
        'test_a_sum_the_cell_takes_once_is_the_same_section',
        'test_a_sum_the_cell_is_assigned_assigns_it',
        'test_what_is_no_sum_the_cell_takes_once',
        'test_a_refusal_behind_a_sum_names_the_operation_handed_over',
        'test_a_kernel_built_per_element_says_why'))
    + ' tests/test_nodal_corrector_oracle.py::'
      'test_the_cell_takes_a_sum_whole -n 4', [
        ('the copy taken for the sum of its products where it is scaled',
         sub(ME_GROUP, '        if copy.second is not None:\n'
                       "            why = 'the copy is scaled'\n        elif (",
             '        if (', 1)),
        ('a sum of products of two kinds taken',
         sub(ME_GROUP, '        elif (len({products[m].kind for m in members}) > 1\n'
                       '              or products[first].kind is Kind.SCALE):\n',
             '        elif False:\n', 1)),
        ('an intermediate something else reads taken for the sum alone',
         sub(ME_GROUP, '            if m != n and any(sub.tensor is held for sub in q.operands):\n',
             '            if False:\n', 1)),
        ('an intermediate added into behind the copy taken',
         sub(ME_GROUP, '            if m > n and q.dest.tensor is held:\n', '            if False:\n', 1)),
        ('the cell written between the sum and its copy',
         sub(ME_GROUP, '            if first <= m < n and (q.dest.tensor is dest or any(\n',
             '            if False and (q.dest.tensor is dest or any(\n', 1)),
        ('a copy of a part of the sum taken for all of it',
         sub(ME_GROUP, "        if not why and not all(\n"
                       "                _covers(window[axis], _range(products[m].dest, axis))\n",
             "        if False and not all(\n"
             "                _covers(window[axis], _range(products[m].dest, axis))\n", 1)),
        ('a part of the cell assigned for all of it',
         sub(ME_GROUP, '        if not why and not copy.add and not (_whole(copy.dest) and all(\n',
             '        if False and not (_whole(copy.dest) and all(\n', 1)),
        ('a sum of more than one step taken',
         sub(ME_GROUP, '        if len(steps) > 1:\n', '        if False:\n', 1)),
        ('a sum nothing begins taken from the first operation on',
         sub(ME_GROUP, "        if not begins:\n"
                       "            return [], [], f'{refused}nothing assigns it before'\n"
                       "        first = begins[-1]\n",
             '        first = begins[-1] if begins else 0\n', 1)),
        ("the sum's first product assigning the cell the sum is added to",
         sub(ME_GROUP, '            add=copy.add or m != first) for m in members}\n',
             '            add=products[m].add) for m in members}\n', 1)),
        ("the sum's first product added to the cell the sum is assigned to",
         sub(ME_GROUP, '            add=copy.add or m != first) for m in members}\n',
             '            add=True) for m in members}\n', 1)),
        ('the sum left in the section unmarked',
         sub(ME_GROUP, '    gathered = len(at) < len(ops)\n', '    gathered = False\n', 1)),
        ("a refusal's operation counted without the copies",
         sub(ME_GROUP, "                return None, (f'operation {at[n]} adds into {t.alias}, '\n",
             "                return None, (f'operation {n} adds into {t.alias}, '\n", 1)),
        ("the lanes form's columns started from the cell's value",
         sub(ME_SECTION, '    late = trip.section.gathered and not steps[0].assigns\n', '    late = False\n', 1)),
        ("the lanes form adding the cell's value to a sum it is assigned",
         sub(ME_SECTION, '    late = trip.section.gathered and not steps[0].assigns\n',
             '    late = trip.section.gathered\n', 1)),
        ("the kernel's comment without the reason",
         sub(GEN, '    elif self._group_refusal:\n', '    elif False:\n', 1)),
        ('the reason asked once a build has packed its operands',
         sub(GEN, '    self._ask_refusal()\n', '', 1)),
        ('a reason written where the options ask for no layout',
         sub(ME_GROUP, "    if mode not in ('force', 'auto') and not asked:\n        return None, ''\n",
             "    if mode not in ('force', 'auto') and not asked:\n        return None, 'not asked for'\n", 1)),
    ])

#: The temporaries a merged run turns through shared buffers: what the
#: rotation lays them out over, which runs are left written out, the check
#: behind the build, and the rules both play a list through by.  The slow test
#: is SeisSol's kernel on the oracle; the lists show every one of these.
ROLLING = Path('src/tensorforge/generators/rolling.py')
ROTATION = Path('src/tensorforge/analysis/rotation.py')
GROUPS['rotation'] = (
    'tests/test_merged_rotation.py --deselect=tests/test_merged_rotation.py::'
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

#: What a kernel reads of an operand against what the host is told to store:
#: the builds of one list on the same tensors, the kernel that is another
#: generator's, the constants read under two names, the members a merged run
#: reads through a stand-in, and the check behind the build.  The slow test
#: is SeisSol's kernel on the oracle; the lists show every one of these.
GROUPS['asread'] = (
    'tests/test_storage_as_read.py --deselect=tests/test_storage_as_read.py::'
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
     sub(GEN, '      self._build_beside(probe)\n    except Exception:\n'
              '      _store_as(given)\n',
         '      probe.generate()\n    except Exception:\n'
         '      _store_as(given)\n', 1)),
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
     sub(ANTIUNIFY, '        stored=(held, *(getattr(tensor, field, None)\n'
                    '                        for field in STORAGE_FIELDS)),\n',
         '        stored=tuple(getattr(tensor, field, None)\n'
         '                     for field in STORAGE_FIELDS),\n', 1)),
    ('members of a run stored each in a way of its own',
     sub(ANTIUNIFY, '        stored=(held, *(getattr(tensor, field, None)\n'
                    '                        for field in STORAGE_FIELDS)),\n',
         '        stored=(held,),\n', 1)),
    ('how the members are stored not compared',
     sub(ANTIUNIFY, "'box', 'offset', 'sliced', 'stored')",
         "'box', 'offset', 'sliced')", 1)),
    ('the headers of the generator asked rather than of the one that built',
     sub(GEN, '  @_of_the_build\n  def get_target_headers',
         '  def get_target_headers', 1)),
])

#: A result for a tensor that is not stored as the cells of its box, refused
#: before anything is built (`Generator._check_destinations`).
GROUPS['resultsstored'] = (
    'tests/test_storage_as_read.py -k stored -n 4', [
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

#: The copies of operands in shared memory that a guarded run makes, given up
#: where it ends.
SCOPES = Path('src/tensorforge/backend/scopes.py')
GROUPS['guardedcopies'] = ('tests/test_guarded_copies.py -n 4', [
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

#: A write over bytes that another buffer was written on.
GROUPS['writtenbytes'] = ('tests/test_pir_barriers.py', [
    ('bytes written over what another buffer was stored in',
     sub(BARRIERS, '                if (other != key and here is not None '
                   'and there is not None\n',
         '                if (False and here is not None '
         'and there is not None\n', 1)),
    ('two stores into one buffer kept apart',
     sub(BARRIERS, '                if (other != key and here is not None '
                   'and there is not None\n',
         '                if (here is not None and there is not None\n', 1)),
    ('a buffer of several windows taken to sit in the first',
     sub(BARRIERS, '                self.places[key] = (ext[0], None, None)\n',
         '                pass\n', 1)),
])

#: What an operation writes over the copy of a tensor, a merged run too, and a
#: part of a temporary, beside the group `stagedcopy`'s whole writes and
#: slices.
POINTERS = Path(
    'src/tensorforge/backend/instructions/builders/ptr_manip_builder.py')
GROUPS['copywrites'] = ('tests/test_staged_operand_written.py -n 4', [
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
GROUPS['stageroom'] = ('tests/test_stage_room.py -n 4', [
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

#: Two products under conditions, taken for one another's, or with a temporary
#: between them that holds less than the rewritten ones run over, or put into
#: the order with more multiplications.
REASSOCIATE = Path('src/tensorforge/generators/reassociate.py')
GROUPS['guardedpairs'] = ('tests/test_reassociate.py -n 4', [
    ('a pair taken whatever its conditions',
     sub(REASSOCIATE, '    if not _guard(first) <= _guard(second):\n'
                      '        return None\n', '', 1)),
    ('a pair refused unless both run under the same',
     sub(REASSOCIATE, '    if not _guard(first) <= _guard(second):\n',
         '    if _guard(first) != _guard(second):\n', 1)),
    ('the first product run in every element',
     sub(REASSOCIATE, '        out[i].condition = first.condition\n', '', 1)),
    ('the second product run in every element',
     sub(REASSOCIATE, '        out[j].condition = second.condition\n', '', 1)),
    ('a temporary with some of the rows taken for one with all of them',
     sub(REASSOCIATE, '_holds(_rows(first.dest), _rows(x), _columns(a))',
         'True', 1)),
    ('a temporary with some of the columns taken for one with all of them',
     sub(REASSOCIATE, '_holds(_columns(first.dest), _columns(s),\n'
                      '                       _columns(second.dest))',
         'True', 1)),
    ('a temporary stored by its cells taken for one with all of them',
     sub(REASSOCIATE, 't.is_dense()\n            and ', '', 1)),
    ('a pair refused though its sum takes the rows there are',
     sub(REASSOCIATE, '_rows(x), _columns(a))', '_rows(x), _rows(x))', 1)),
    ('a pair refused though its result takes the columns there are',
     sub(REASSOCIATE, '_columns(s),\n                       '
                      '_columns(second.dest))',
         '_columns(s),\n                       _columns(s))', 1)),
    ('a pair rewritten into more multiplications',
     sub(REASSOCIATE, '    if _needs_more(first, second):\n'
                      '        return None\n', '', 1)),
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

#: A contraction whose boxes leave an index nothing to run over.
POINTWISE = Path(
    'src/tensorforge/backend/instructions/builders/pointwise_builders.py')
DESCRIPTIONS = Path('src/tensorforge/generators/descriptions.py')
GROUPS['boxesapart'] = (
    'tests/test_boxes_apart.py tests/test_zero_product.py -n 4', [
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
PLAN = Path('src/tensorforge/backend/section_plan.py')
GROUPS['guardedtemporaries'] = (
    'tests/test_guarded_temporaries.py tests/test_section_plan.py -n 4', [
    ('a write under a condition taken to happen in every element',
     sub(PLAN, '        return frozenset(literal.key() for literal in '
               'descr.condition or ())\n', '        return frozenset()\n', 1)),
    ('a condition the use stands under taken for open',
     sub(PLAN, '                for tensor, version, negated in under}\n',
         '                for tensor, version, negated in ()}\n', 1)),
    ('a condition and its opposite taken for one',
     sub(PLAN, '                   if all(fell[tensor, version] == negated\n',
         '                   if all(fell[tensor, version]\n', 1)),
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
     sub(GEN, 'build(zeros_over(dest.tensor, plan.dest_union(dest.tensor)))',
         'build(zeros_over(dest.tensor, dest.storage_box()))', 1)),
    ('the zeros ahead not written',
     sub(GEN, '          build(zeros_over(dest.tensor, '
              'plan.dest_union(dest.tensor)))\n', '          pass\n', 1)),
    ('the buffer of zeros laid out for the store behind them',
     sub(PLAN, '        if key in self._zero_first or key in self._zero_ahead:\n',
         '        if key in self._zero_first:\n', 1)),
])

#: A product under a guard: told how far its region is entered together before
#: it is planned, and planned for the first arrangement of its target that
#: those threads can run without their neighbors in the wave.
CONDITIONAL = Path('src/tensorforge/backend/instructions/control/conditional.py')
ABSTRACT = Path('src/tensorforge/backend/instructions/abstract_instruction.py')

GROUPS['guardedproducts'] = ('tests/test_guarded_products.py -n 4', [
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
     sub(ABSTRACT, '  return asked is not None and asked > region\n',
         '  return asked is not None and asked >= region\n', 1)),
    ('`verify` with a comparison of its own',
     sub(Path('src/tensorforge/backend/opt/inspect.py'),
         '        if reached_apart(conv, max_barrier_scope):\n',
         '        if conv is not None and conv >= max_barrier_scope:\n', 1)),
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
    'tests/test_amd_wmma.py tests/test_demand.py -n 4', [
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
    'tests/test_amd_wmma_bf16.py --deselect='
    'tests/test_amd_wmma_bf16.py::test_a_kernel_builds_for_its_target -n 4', [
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
    'tests/test_amd_wave_order.py tests/test_pir_engines.py '
    'tests/test_amd_stacked.py::'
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

# An operand is stored for a matrix path only where that path computes the
# whole product with it: what is asked before the order is offered, and the
# nest's own check.
AMD_PATHS = Path('src/tensorforge/backend/instructions/compute/primitives/amd'
                 '/__init__.py')
GROUPS['preparedorders'] = ('tests/test_prepared_orders.py -n 4', [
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
    'tests/test_lanes_past_rows.py tests/test_full_lane_tails.py '
    'tests/test_promised_zeros.py -n 4', [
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
         sub(SYM, '          size = self._data_end(\n'
                  '              index[leadidx],\n'
                  '              offset + self.data_view.get_dim_size(leadidx)) - offset\n',
             '          size = self.data_view.get_dim_size(leadidx)\n', 1)),
        ('a read held to the rows not said to be',
         sub(SYM, '    if read and (valid is not None or lead.unstored):\n',
             '    if read and lead.unstored:\n', 1)),
        ('a read of every lane taken for one held to the rows',
         sub(PASSES, "    if stored is not None or s.attr('unstored'):\n",
             '    if stored is not None:\n', 1)),
    ])

#: What an older compiler does not know stands where it does not read it.
GROUPS['olderclang'] = (
    'tests/test_buffer_transfers.py -k without_buffer_resources', [
    ('the buffer resources whatever the compiler',
     sub(HIP, '#if defined(__HIP_PLATFORM_AMD__) &&                          '
              '                 \\\n'
              '    __has_builtin(__builtin_amdgcn_make_buffer_rsrc)\n',
         '#if defined(__HIP_PLATFORM_AMD__)\n', 1)),
])
GROUPS['olderdpcpp'] = (
    'tests/test_block_reads.py -k an_older_release', [
    ('a run read with group_load whatever the release',
     sub(SPMD_H, '#if __LIBSYCL_MAJOR_VERSION >= 8\n', '#if 1\n', 1)),
    ('the release asked by the extension\'s macro',
     sub(SPMD_H, '#if __LIBSYCL_MAJOR_VERSION >= 8\n',
         '#ifdef SYCL_EXT_ONEAPI_GROUP_LOAD_STORE\n', 1)),
])

# A packed tensor that is both operands of a product is read by its rows and by
# its entries, each from a copy filled so; and a product of nothing has no
# block to lay out.
GROUPS['readtwice'] = ('tests/test_operand_read_twice.py -n 4', [
    ('a copy filled the other way taken for the one asked for',
     sub(MLB, '    if copy.flat != self._filled_flat(i, lead_pos):\n'
         '      return False\n', '', 1)),
    ('how a copy is filled not noted',
     sub(MLB, ', list(shift),\n                flat=linearize)',
         ', list(shift))', 1)),
])

# The launch asks for what the lanes read past the block's last buffer
# (`pir.reach`), and the host oracle says of an access that is outside.
REACH = Path('src/tensorforge/backend/pir/reach.py')
GROUPS['sharedreach'] = ('tests/test_shared_reach.py -n 4', [
    ('the launch asks for the buffers alone',
     sub(GEN, 'min(buffers + section.overrun, limit)', 'buffers', 1)),
    ('the launch asks for more than a block can have',
     sub(GEN, 'max(buffers, min(buffers + section.overrun, limit))',
         'buffers + section.overrun', 1)),
    ('the shards take the room of what is read past the end',
     sub(GEN, 'per_mult * mults + self._overrun(body)) * size',
         'per_mult * mults) * size', 1)),
    ('a buffer of the block\'s last multiplication taken for one with '
     'another behind it',
     sub(REACH, "window.start + (threads['y'] - 1) * window.stride",
         'window.start', 1)),
    ('the first multiplication asked for the last',
     sub(REACH, "env.get('y', threads['y'] - 1)", "env.get('y', 0)", 1)),
    ('the lanes of an else arm taken for those of the other',
     sub(REACH, '(p.cond, not arm)', '(p.cond, True)', 1)),
    ('the condition of a load itself not asked',
     sub(REACH, '    if s.predicate is not None:\n'
         '        conditions.append((s.predicate, True))\n', '', 1)),
    ('a condition that cannot be read taken for one nobody meets',
     sub(REACH, '        except _NotStatic:\n            continue\n',
         '        except _NotStatic:\n            return None\n', 1)),
    ('the first stage of a ring asked for the last',
     sub(REACH, "int(base) + (s.attr('stages') - 1) * int(step)",
         'int(base)', 1)),
    ('the tables of the file not read',
     sub(REACH, 'return self._tables.get(named.group(1)) if named else None',
         'return None', 1)),
    ('every number of a table taken for one that is asked for',
     sub(REACH, '            ends = _ends(s, index, parents, indices, window, '
         'threads)\n',
         '            ends = ((0, window.start + between[1] * window.size)\n'
         '                    if between else _ends(\n'
         '                        s, index, parents, indices, window, '
         'threads))\n', 1)),
    ('the last trips of a loop left out',
     sub(REACH, '                                     max(trips[0], '
         'trips[-1]))\n',
         '                                     min(trips[0], trips[-1]))\n',
         1)),
    ('the elements of a wide load counted as one',
     sub(REACH, 'room = end * unit - width * window.size',
         'room = end * unit - window.size', 1)),
    ('a message of the explicit vector counted as one element',
     sub(REACH, '        if simd and _lanes(index) == 1:\n',
         '        if False:\n', 1)),
    ('the lanes counted that a message does not fill',
     sub(REACH, "lanes = s.attr('valid') or _lanes(s.target[0])",
         'lanes = _lanes(s.target[0])', 1)),
    ('the lanes of a spaced message taken for neighbors',
     sub(REACH, '(lanes - 1) * apart', '(lanes - 1) * width', 1)),
    ('the lanes counted that a gather does not fill',
     sub(REACH, "min(s.attr('valid') or threads['x'], threads['x'])",
         "threads['x']", 1)),
    ('a part of an element past the end dropped',
     sub(REACH, '-(-(farthest - room) // unit)',
         '(farthest - room) // unit', 1)),
    ('an element of another type taken for one of the kernel\'s',
     sub(REACH, 'elem.size(), value.hint or str(value))',
         'unit, value.hint or str(value))', 1)),
    ('the oracle silent about a read outside',
     sub(ORACLE, "            self._stray('reads', key[1])\n",
         '            pass\n', 1)),
    ('the oracle silent about a write outside',
     sub(ORACLE, "            self._stray('writes', key[1])\n",
         '            pass\n', 1)),
    ('the oracle silent about what is ahead of the start',
     sub(ORACLE, 'not 0 <= key[1] < self.end', 'not key[1] < self.end')),
    ('the first access of a statement kept in place of the farthest',
     sub(ORACLE, '        if found.beyond > known.beyond:\n',
         '        if False:\n', 1)),
    ('the end of a whole block taken for that of a part',
     sub(ORACLE, 'return int(m.group(1)) - (launched - mults) * min(windows)',
         'return int(m.group(1))', 1)),
    ('the windows of a SYCL kernel looked for in its own words',
     sub(Path('tests/harness/oracle.py'),
         'gen.get_launcher(), kernel, mults)',
         'gen.get_launcher(), gen.get_kernel(), mults)', 1)),
    ('a launch of more shared memory than a block has called right',
     sub(HOST_RUN, '(launch.shared_bytes, hw.', '(0, hw.', 1)),
    ('a launch of more threads than a block has called right',
     sub(HOST_RUN, '(launch.threads_per_block, hw.', '(0, hw.', 1)),
    ('what the device refuses of a launch kept to itself',
     sub(HOST_RUN, '        strays += refused(gen)\n', '', 1)),
    ('what the device refuses of a small list kept to itself',
     sub(Path('tests/small_lists.py'),
         '        strays += oracle.refused(generator)\n', '', 1)),
    ('a kernel that leaves its memory called right',
     sub(SUBJECT, 'self.tensors or self.races or self.strays)',
         'self.tensors or self.races)', 1)),
    ('a small list that leaves its memory called right',
     sub(Path('tests/small_lists.py'),
         "{'shared memory': [str(s) for s in strays]} if strays else {}",
         '{}', 1)),
    ('a case that leaves its memory passed',
     sub(Path('tests/harness/runner.py'), '    if strays:\n',
         '    if False:\n', 1)),
])

# The block has room ahead of its first buffer for what a lane's vector
# reads there (`pir.reach`, `pir.allocate`).
GROUPS['roomahead'] = (
    'tests/test_shared_reach.py tests/test_pir_allocate.py -k ahead -n 4', [
    ('no room ahead of the first buffer',
     sub(GEN, '      ahead = self._reach(body).ahead\n',
         '      ahead = 0\n', 1)),
    ('the shards placed without it',
     sub(GEN, '      ahead = self._reach(body).ahead\n',
         '      ahead = 0 if shards else self._reach(body).ahead\n', 1)),
    ('a read whose interval ends in the memory not asked where it starts',
     sub(REACH, '                window.first + (between[0] + skipped)'
         ' * window.size >= 0\n                and ', '                ', 1)),
    ('the last multiplication asked for the first',
     sub(REACH, "env.get('y', 0)", "env.get('y', threads['y'] - 1)", 1)),
    ('the last stage of a ring asked for the first',
     sub(REACH, '_Window((start + int(base)) * unit,',
         '_Window((start + int(offset)) * unit,', 1)),
    ('a part of an element ahead of the start dropped',
     sub(REACH, '-((nearest + skipped * window.size) // unit)',
         '-(nearest + skipped * window.size) // unit', 1)),
    ('the lanes a message leaves out taken for lanes that read',
     sub(REACH, "skipped = (s.attr('head') or 0) * apart", 'skipped = 0', 1)),
    ('the lanes a message leaves out next to each other where they are not',
     sub(REACH, "(s.attr('head') or 0) * apart", "(s.attr('head') or 0)", 1)),
    ('the lanes a gathering message leaves out taken for lanes that read',
     sub(REACH, "range(s.attr('head') or 0,", 'range(0,', 1)),
    ('what a message leaves out forgotten where the interval does not end it',
     sub(REACH, '(nearest + skipped * window.size)', 'nearest', 1)),
    ('the room not aligned where the block has no buffer',
     sub(ALLOC, '_aligned(front, max(1, block_align))', 'front', 1)),
    ('the room given to buffers back to back alone',
     sub(ALLOC, ' live, offsets,\n            end_block)',
         ' live, offsets)', 1)),
    ('a buffer on the end of the room and off its own alignment',
     sub(ALLOC, '        at = _aligned(front, b.align)\n',
         '        at = front\n', 1)),
])

# The multiplications of a wave read a constant of the batch in the one
# copy the block has of it (`MatmulOperands.B_shard`).
GROUPS['onecopy'] = ('tests/test_amd_stacked.py -k the_wave_reads -n 4', [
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
         '                              nontemporal=nontemp, cells=cells, shift=away,\n',
         '                              nontemporal=nontemp, cells=cells,\n', 1)),
])

# A packed operand's copy in shared memory is on the lanes that read it.
GROUPS['sharedrun'] = ('tests/test_sparse_layout.py -n 4', [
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

# No lane reads global memory behind an operator (`pir.reach.stop_at_end`).
GROUPS['pastend'] = ('tests/test_global_reach.py -n 4', [
    ('the lanes past the rows not stopped',
     sub(GEN, 'self._stopped_at_end(self._single_mult_barriers(body))',
         'self._single_mult_barriers(body)', 1)),
    ('the lanes stopped one number behind the last',
     sub(REACH, "at, end - 1, hint='a')", "at, end, hint='a')", 1)),
    ('the lanes stopped one number ahead of the last',
     sub(REACH, "at, end - 1, hint='a')", "at, end - 2, hint='a')", 1)),
    ('the lanes stopped that a condition holds to the rows',
     sub(REACH, '        if reached is None or reached[1] + width <= end:\n',
         '        if reached is None:\n', 1)),
    ('the numbers of a wide load behind its first not counted',
     sub(REACH, '        if reached is None or reached[1] + width <= end:\n',
         '        if reached is None or reached[1] < end:\n', 1)),
    ('the numbers of a wide load all read where its first is',
     sub(REACH, "b.op('add', INDEX, index, n, hint='a') if n else index",
         'index', 1)),
    ('the alignment of a wide load claimed for each of its numbers',
     sub(REACH, "if width == 1 or k != 'align')))", ')))', 1)),
    ('a member of a run stopped where the longest ends',
     sub(REACH, 'end = (min(members) if members',
         'end = (max(members) if members', 1)),
])

# A kernel does not depend on whose integers describe it.
GROUPS['plainints'] = ('tests/test_plain_integers.py -n 4', [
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

COST = Path('src/tensorforge/analysis/cost.py')

#: What generating a kernel computes, counted (`test_generation_work`), and
#: the arithmetic its decisions are weighed by (`test_cost_model`).
GROUPS['generationwork'] = (
    'tests/test_generation_work.py tests/test_cost_model.py -n 4', [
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
     sub(COST, '    total = 0\n    for descr in descr_list:\n'
               '        counts = _arithmetic(',
         '    return list_cost(descr_list).flops\n'
         '    total = 0\n    for descr in descr_list:\n'
         '        counts = _arithmetic(', 1)),
    ('the runs to merge weighed by the whole cost',
     sub(GEN, '      return size * list_flops(list(descrs)) / whole\n',
         '      from tensorforge.analysis.cost import list_cost\n'
         '      return size * list_cost(list(descrs)).flops / whole\n', 2)),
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

#: That a build is left out only where it would repeat the one before it, and
#: that no name tells of it.
GROUPS['buildsleftout'] = (
    'tests/test_reread_over_budget.py tests/test_generation_work.py -n 4', [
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

#: That the build `fission='auto'` reads the code of is the kernel where it is
#: not cut, and only there, and says what the kernel would.
GROUPS['probekept'] = (
    'tests/test_fission_probe_storage.py tests/test_generation_work.py -n 4', [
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
    'tests/test_generation_work.py tests/test_shard_loads.py -n 4', [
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

#: That a flow runs only for a pass that has a statement to ask it about.
GROUPS['flowsasked'] = (
    'tests/test_generation_work.py tests/test_accumulate_atomically.py '
    'tests/test_sink.py -n 4', [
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

#: What a flow does once for all the trips of a loop, and for all the
#: accesses that reach the same.
GROUPS['flowtrips'] = ('tests/test_flow.py -n 4', [
    ('an access no trip moves placed again every trip',
     sub(FLOW, '                placed[mask] = out\n', '                pass\n', 1)),
    ('an access a trip moves taken to stay where the first trip had it',
     sub(FLOW, '                     None if moves or leaves - _LANE else {})\n',
         '                     None if moves else {})\n', 1)),
    ('the buffer of the first trip taken for the one of every trip',
     sub(FLOW, '        moves = any(i in env for i in named[3])\n',
         '        moves = False\n', 1)),
    ('what an index came to in one trip taken for the next one',
     sub(FLOW, '        return _Trip({**self.env, induction: hop},\n'
               '                     self.hops + ((induction, hop),))\n',
         '        out = _Trip({**self.env, induction: hop},\n'
         '                    self.hops + ((induction, hop),))\n'
         '        out.values, out.lanes = self.values, self.lanes\n'
         '        return out\n', 1)),
    ('every trip looking through the list it runs',
     sub(FLOW, '        if steps is None:\n'
               '            steps = self._steps[id(stmts)] = self._steps_of(stmts)\n',
         '        if True:\n'
         '            steps = self._steps_of(stmts)\n', 1)),
    ('a guard of the trip taken for what it was in the first',
     sub(FLOW, '        key = (cond.id, mask) if len(leaves) == 1 else None\n',
         '        key = (cond.id, mask)\n', 1)),
    ('the induction of a loop taken for what a statement computes',
     sub(FLOW, '                            defs=targets)\n',
         '                            defs=self.defs)\n', 1)),
    ('a wide access taken for a narrow one from the same start',
     sub(FLOW, '        key = (starts, width, mask)\n',
         '        key = (starts, mask)\n', 1)),
    ('lanes with others between them taken for a run of lanes',
     sub(FLOW, '        elif w == 1 and _consecutive(self.starts) '
               'and _consecutive(self.lanes):\n',
         '        elif w == 1 and _consecutive(self.starts):\n', 1)),
    ('a load of a register answered for where nobody asks',
     sub(FLOW, '                if self._registers_too '
               'or isinstance(read[0][1], _Cells):\n',
         '                if True:\n', 1)),
])

#: That a nest's repeated accesses are copied where a copy is what building
#: them once more adds, and only there (`pir.repeats`).
GROUPS['repeats'] = ('tests/test_repeats.py -n 4', [
    ('what a nest asks for again built every time',
     sub(REPEATS, '        if made.steps is None:\n', '        if True:\n', 1)),
    ('a copy written behind a change of what it goes by',
     sub(REPEATS, '        if made.epoch != writer._epoch:\n'
                  '            return False\n', '', 1)),
    ('a copy written in a loop opened since',
     sub(REPEATS, '            if scope.loop:\n'
                  '                return False\n', '', 1)),
    ('a copy written behind the scope of the first',
     sub(REPEATS, '                return False\n        return False\n',
         '                return False\n        return True\n', 1)),
    ('what the first adds besides taken for what it adds each time',
     sub(REPEATS, 'if made.tries < 2\n', 'if made.tries < 1\n', 1)),
    ('one transfer written again under its tag',
     sub(REPEATS, '        if (writer._next_transfer != tags\n'
                  '                or [t.id', '        if ([t.id', 1)),
    ('a number that no statement shows left out',
     sub(REPEATS, '        if (writer._next_transfer != tags\n'
                  '                or [t.id for s in added for t in s.target]\n'
                  '                != list(range(last + 1, '
                  'writer.last_number() + 1))):\n',
         '        if writer._next_transfer != tags:\n', 1)),
    ('what the asker computed from the value it hands over taken as ahead',
     sub(REPEATS, '            return (not isinstance(x, Value) '
                  'or x.id <= newest\n                    or x.id in found)\n',
         '            return (not isinstance(x, Value) or x.id in found\n'
         '                    or x.id <= last and x.id not in places)\n', 1)),
    ('the value handed over the first time written every time',
     subs(REPEATS, ('        newest = last if given is None else '
                    'given.id - 1\n', '        newest = last\n'),
          ('        places = {} if given is None else {given.id: _GIVEN}\n',
           '        places = {}\n'))),
    ('arithmetic the builder shares written again',
     sub(REPEATS, '            if (len(s.target) == 1 '
                  'and s.target[0].id in shared\n'
                  '                    and all([same(x) for x in s.args])):\n',
         '            if False:\n', 1)),
    ('arithmetic over what is read anew taken for shared',
     sub(REPEATS, '            if (len(s.target) == 1 '
                  'and s.target[0].id in shared\n'
                  '                    and all([same(x) for x in s.args])):\n',
         '            if len(s.target) == 1 and s.target[0].id in shared:\n',
         1)),
    ('a tuple of values handed back as the first gave it',
     sub(REPEATS, '        if out is not None and not isinstance(out, Value):\n'
                  '            return out\n', '', 1)),
    ('the value handed over handed back as one of its own',
     sub(REPEATS, '        if place == _GIVEN:\n            return out\n', '',
         1)),
    ('a guard written again without what it holds',
     sub(REPEATS, '            if (s.op not in _COPIED '
                  'or not same(s.predicate)\n',
         '            if (not same(s.predicate)\n', 1)),
    ('a predicate of its own kept from the first',
     sub(REPEATS, '            if (s.op not in _COPIED '
                  'or not same(s.predicate)\n',
         '            if (s.op not in _COPIED\n', 1)),
    ('an operand that is another each time kept from the first',
     sub(REPEATS, '                    or not all([same(x) or x.id in places '
                  'for x in s.args])\n', '', 1)),
    ('an access through a pointer of its own kept from the first',
     sub(REPEATS, '                    or not all([same(a.base) '
                  'for a in s.accesses])\n', '', 1)),
    ('a value named in an attribute kept from the first',
     sub(REPEATS, '                    or not all([same(x) for _, v in s.attrs\n'
                  '                                for x in _named(v)])\n', '',
         1)),
    ('a declared name declared again',
     sub(REPEATS, "                    or any([name == 'extern' "
                  "for name, _ in s.attrs])\n", '', 1)),
    ('a value named in text kept from the first',
     sub(REPEATS, '                    or (s.text is not None\n'
                  '                        and any([name in s.text '
                  'for name in names]))):\n', '                    ):\n', 1)),
    ('arithmetic the asker may have done as well done again',
     sub(REPEATS, '                    and not {at for _, at in own} '
                  '- {_GIVEN, place}):\n', '                    and False):\n',
         1)),
    ('arithmetic over what it hands back done again',
     sub(REPEATS, '                    and not {at for _, at in own} '
                  '- {_GIVEN, place}):\n',
         '                    and not {at for _, at in own} - {_GIVEN}):\n',
         1)),
    ('a value of another kind written as the first was',
     sub(REPEATS, '        if given is not None and _said(given) '
                  '!= made.given:\n            return build()\n', '', 1)),
    ('a value written in place not told of',
     sub(BUILD, '                if not written or not '
                'isinstance(a.base.type, BufferType):\n',
         '                if (not written\n'
         '                        and isinstance(a.base.type, BufferType)):\n',
         1)),
    ('the first write of an image not told of',
     sub(BUILD, '                if not written or not '
                'isinstance(a.base.type, BufferType):\n',
         '                if not isinstance(a.base.type, BufferType):\n', 1)),
    ('arithmetic over an image between two writes taken for one',
     sub(BUILD, '        # writes alone say nothing (`_wrote`).\n'
                '        self._epoch += 1\n',
         '        # writes alone say nothing (`_wrote`).\n', 1)),
    ('what another operation reads taken for the read of the one before',
     sub(BUILD, '        self._joined += 1\n        self._epoch += 1\n',
         '        self._joined += 1\n', 1)),
    ('what an attempt taken back computed taken to be there',
     sub(BUILD, '        del scope.body[mark:]\n        self._epoch += 1\n',
         '        del scope.body[mark:]\n', 1)),
    ('what is noted outside the body not told of',
     sub(BUILD, '        self._undo.append(undo)\n        self._epoch += 1\n',
         '        self._undo.append(undo)\n', 1)),
    ('a body of another width taken for this one',
     sub(MULTILINEAR, '                return ((*what, width, '
                      '*[names[at] for at in places])\n',
         '                return ((*what, *[names[at] for at in places])\n',
         1)),
    ('the steps of one body taken for one another',
     sub(MULTILINEAR, '                cells = [cell(places, i, c)\n',
         '                cells = [cell(places, i)\n', 1)),
    ('an operand taken for another one read at the same index',
     sub(MULTILINEAR, '                cells = [cell(places, i, c)\n',
         '                cells = [cell(places, c)\n', 1)),
    ('a partial sum read as the output is',
     sub(MULTILINEAR, "            value = again(cell(written_at, 'load', "
                      "turn),\n",
         "            value = again(cell(written_at, 'load'),\n", 1)),
    ('a partial sum written where the output is',
     sub(MULTILINEAR, "            again(cell(written_at, 'store', turn),\n",
         "            again(cell(written_at, 'store'),\n", 1)),
    ('the sum of the first step written at every step',
     sub(MULTILINEAR, '                  lambda: image.store(writer, '
                      'self._context, total, ns, False),\n'
                      '                  given=total)\n',
         '                  lambda: image.store(writer, self._context, total, '
         'ns, False))\n', 1)),
    ('a pack read for another body taken for the one of this',
     sub(MULTILINEAR, '                    v = again(None if (i, c) in packs '
                      'else at,\n',
         '                    v = again(at,\n', 1)),
    ('whether a cell is zero asked every time it is read',
     sub(MULTILINEAR, '            if cell not in zeros:\n',
         '            if True:\n', 1)),
    ('a cell the image does not hold taken for one it does',
     sub(SYM, '    return x._key() + (x._unstored,)\n',
         '    return x._key()\n', 1)),
    ('one element of a distributed dimension taken for the number',
     sub(SYM, '    return (int(x),)\n', '    return int(x)\n', 1)),
    ('a layout noted at every store',
     sub(SYM, '    if layout is None or layout == self.layout:\n'
              '      return\n    if writer is not None and hasattr(writer, '
              "'on_rollback'):\n",
         '    if layout is None:\n'
         "      return\n    if writer is not None and hasattr(writer, "
         "'on_rollback'):\n", 1)),
    ("a layout of numpy's integers taken for one of Python's",
     sub(SYM, '@lru_cache(maxsize=None, typed=True)\n'
              'def _one_axis(', '@lru_cache(maxsize=None)\n'
              'def _one_axis(', 1)),
])


def _recover():
    """Undo a run that was killed before its `finally` could run.

    `git checkout --` rather than the recorded text: the lock survives because
    the process did not, so whatever it was holding in memory is gone.  Only
    the paths named in the lock are touched, so unrelated edits in the working
    tree are left alone.
    """
    if not LOCK.exists():
        return
    paths = [p for p in LOCK.read_text().split('\n') if p]
    print(f'a previous run was killed with {len(paths)} file(s) mutated; '
          f'restoring from git:')
    for p in paths:
        print(f'  {p}')
    if paths:
        subprocess.run(['git', 'checkout', '--', *paths], check=False)
    LOCK.unlink()
    print()


def _say(line):
    """A line of the run, out as soon as it is known: a run takes hours, and a
    file holds back what is printed into it until a block of it is full."""
    print(line, flush=True)


def run(group, target, mutations):
    """Each of `mutations` made in turn and `target` run on it, the file
    restored after each: (caught, count).  First the target unmutated, the
    baseline: where it fails -- a timeout included -- every mutation would
    fail it too and be reported caught, so the group is VOID instead: no
    mutation of it made or run, (0, count), the group in `VOID_GROUPS`.  So
    is one whose tests are all skipped here, for want of a compiler or a
    device: they pass with every mutation, which would read as missed."""
    _say(f'\n=== {group}  ({target})')
    base = _run_tests(target)
    if base.returncode != 0:
        if base.returncode == TIMED_OUT:
            why = 'timed out' + (f' after {MUTANT_TIMEOUT:g} s'
                                 if MUTANT_TIMEOUT else '')
        else:
            why = f'pytest exit {base.returncode}'
        _say(f'  *** VOID ***: the target fails unmutated ({why}); none of '
             f'the {len(mutations)} mutations made or run, none caught:')
        for line in _failures(base):
            _say(f'    {line}')
        VOID_GROUPS.append(f'{group} ({len(mutations)} mutants)')
        return 0, len(mutations)
    if _none_ran(base):
        _say(f'  *** VOID ***: every test of the target is skipped here; '
             f'none of the {len(mutations)} mutations made or run')
        VOID_GROUPS.append(f'{group} ({len(mutations)} mutants)')
        return 0, len(mutations)
    _say('  the target passes unmutated')
    originals = {}
    caught = 0
    timed = []
    try:
        for name, make in mutations:
            try:
                path, text = make()
            except AssertionError as exc:
                _say(f'  {name:56s} SKIPPED: {exc}')
                continue
            originals.setdefault(path, path.read_text())
            LOCK.write_text('\n'.join(str(p) for p in originals))
            path.write_text(text)
            r = _run_tests(target)
            said = verdict(r.returncode)
            hit = said.startswith('caught')
            caught += hit
            if r.returncode == TIMED_OUT:
                timed.append(name)
                TIMED_OUT_MUTANTS.append(f'{group}: {name}')
            line = said if hit else f'*** {said.upper()} ***'
            skipped = _outcomes(r).get('skipped')
            if skipped and not hit:
                # Whether a test is missing, or only what the tests that
                # would see it need.
                line += f' ({skipped} tests of the target skipped here)'
            _say(f'  {name:56s} {line}')
            for p, t in originals.items():
                p.write_text(t)
            originals.clear()
            LOCK.unlink(missing_ok=True)
    finally:
        for p, t in originals.items():
            p.write_text(t)
        LOCK.unlink(missing_ok=True)
    if timed:
        limit = f' after {MUTANT_TIMEOUT:g} s' if MUTANT_TIMEOUT else ''
        _say(f'  {len(timed)} timed out{limit}, counted as caught: '
             f'{", ".join(timed)}')
    return caught, len(mutations)


def _dry_run(wanted):
    """Report anchors that no longer match, without running a test.

    Applying a mutation costs a full test run; checking that its anchor is
    still findable costs a string search.  The second is the part that rots,
    and separating them is what lets a test assert freshness without taking
    minutes.
    """
    stale = 0
    for group in wanted:
        target, mutations = GROUPS[group]
        for name, mutation in mutations:
            try:
                # `make()` computes the mutated text and writes nothing, so
                # asking it is enough and there is nothing to undo.
                mutation()
            except AssertionError as exc:
                print(f'  {group}: {name}: {exc}')
                stale += 1
    print(f'\n{stale} anchor(s) no longer match')
    return 1 if stale else 0


def main():
    _recover()
    argv = sys.argv[1:]
    dry = '--dry-run' in argv
    if dry:
        argv = [a for a in argv if a != '--dry-run']
    wanted = argv or list(GROUPS)
    for group in wanted:
        if group not in GROUPS:
            print(f'unknown group {group!r}; have: {", ".join(GROUPS)}')
            return 2
    if dry:
        return _dry_run(wanted)
    total = hit = 0
    for group in wanted:
        target, mutations = GROUPS[group]
        c, n = run(group, target, mutations)
        hit += c
        total += n
    timed = (f', {len(TIMED_OUT_MUTANTS)} of them timed out: '
             f'{"; ".join(TIMED_OUT_MUTANTS)}' if TIMED_OUT_MUTANTS else '')
    void = (f'; VOID, their target failing or skipped unmutated: '
            f'{"; ".join(VOID_GROUPS)}' if VOID_GROUPS else '')
    print(f'\n{hit}/{total} mutations caught{timed}{void}')
    return 0 if hit == total and not VOID_GROUPS else 1


if __name__ == '__main__':
    sys.exit(main())

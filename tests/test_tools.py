# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The diagnostics still measure what they claim to.

A diagnostic that reaches into generator internals can stop measuring without
failing.  `tools/ir_opacity.py` wraps `pir.optimize` in `_counting_optimize`;
were the wrapper to name the parameters rather than forward them, an argument
added to `optimize` would raise one `TypeError` per case -- inside a `try`
whose whole purpose is to keep a case that does not generate from stopping
the sweep, so every case would be swallowed into a `did not generate:` list a
hundred entries long.

The output would stay plausible throughout: a table, a corpus line and a
percentage, the percentage of nothing.  A wrong number that looks like a
number is the failure mode worth guarding, because nobody re-derives a
diagnostic they have no reason to doubt.

Six tools reach into generator internals -- `ir_opacity` patches
`pir.optimize`, four censuses wrap builder methods and one reads what the
wrap pass records -- and all six can break exactly this way when the thing
they reach into changes shape.  So the check
is the same for all of them: run it over one case in ten, which is enough to
see that, and insist that these generated and that it counted something.
These are smoke tests, not assertions about the numbers.  Pinning the counts
would mean re-recording them on every legitimate change, which is how a test
gets deleted.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

#: These generate a few hundred kernels between them, so the file costs some
#: minutes.  Marked slow so a working run is one deselect away, and left in
#: the default set because a diagnostic nobody runs is one nobody trusts.
pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"


def _run(name, *args, timeout=900):
    proc = subprocess.run([sys.executable, str(TOOLS / name), *args],
                          capture_output=True, text=True, cwd=ROOT,
                          timeout=timeout)
    assert proc.returncode in (0, 1), (
        f"{name} exited {proc.returncode}\n{proc.stderr[-2000:]}")
    return proc.stdout


def _census(tool, *targets):
    """What a census says of one case in ten, all of which generated.

    The failure mode above is every case reported as not generating.  Each of
    the cases generates on each target that is asked for here, so what a tool
    could not generate is a defect: of its wrapper where everything is on the
    list, of the generator where one case is.  Compared with the cases on
    disk, as a sweep that found none would have no failure to report either.
    """
    out = _run(tool, "--every", "10",
               *(word for name in targets for word in ("--target", name)))
    m = re.search(r"corpus: (\d+) cases x (\d+) targets, (\d+) generated, "
                  r"(\d+) failed", out)
    assert m, f"the corpus summary line is gone:\n{out[-1500:]}"
    cases, asked, generated, failed = (int(g) for g in m.groups())

    on_disk = len(list((ROOT / "tests" / "cases").rglob("*.py")))
    assert cases == -(-on_disk // 10), out[-1500:]
    assert generated == cases * asked, (
        f"{tool} reports {failed} of {cases * asked} as not generating. "
        f"If the generator takes them, the tool has stopped measuring -- "
        f"check that its wrapper still matches the signature it wraps.\n"
        f"{out[-1500:]}")
    return out


@pytest.fixture(scope="module")
def opacity():
    return _census("ir_opacity.py")


def test_ir_opacity_attributes_what_it_counts(opacity):
    """A site table of one row means the attribution collapsed, which has its
    own way of going wrong: `_site` walks out of the builder frames, and a
    module moving can leave every node attributed to the same place."""
    section = opacity.split("REACH CODEGEN", 1)
    assert len(section) == 2, "the site table is gone"
    rows = [ln for ln in section[1].splitlines()
            if re.match(r"^\S+\.py:\w+\s", ln)]
    assert len(rows) >= 3, f"only {len(rows)} distinct sites:\n{section[1]}"


def test_no_site_label_is_ambiguous(opacity):
    """A bare `__init__.py:gen_ir` can name two different files at once.  A
    label that does not identify a file is not attribution."""
    labels = re.findall(r"^(\S+\.py:\w+)\s", opacity, re.M)
    bare = [l for l in labels if l.startswith("__init__.py:")]
    assert not bare, f"ambiguous site labels: {sorted(set(bare))}"


@pytest.mark.parametrize("tool,counted,targets", [
    # A target of each kind that is written another way.
    ("layout_census.py", r"distinct layouts produced: (\d+)",
     ["hip/gfx90a", "hip/gfx942", "hip/gfx1100", "hip/gfx1251"]),
    # The ones with MFMA.
    ("operand_layouts.py", r"(\d+)  mfma A: ",
     ["hip/gfx908", "hip/gfx90a", "hip/gfx942"]),
    ("wrap_census.py", r"(\d+) transfers and loops over", []),
    ("buffer_spans.py", r"(\d+) buffer occurrences", []),
    ("overlap_census.py", r"(\d+) consecutive group pairs", []),
])
def test_the_censuses_still_see_something(tool, counted, targets):
    """Each reaches into the generator and would report an empty corpus if
    what it reaches into were renamed, without any error to notice."""
    out = _census(tool, *targets)
    found = re.search(counted, out)
    assert found, f"{tool} produced nothing recognizable:\n{out[-800:]}"
    assert int(found[1]) > 0, f"{tool} counted nothing:\n{out[-800:]}"


def test_the_runner_agrees_with_the_suite():
    """`tools/syntax_check.py` and `test_syntax.py` read one list.

    A runner that knew nothing of what the suite marks xfail would print those
    snapshots as failures every time.  A check with standing reds is a check
    nobody reads, which is the whole reason the xfail table exists on the test
    side.
    """
    from harness import syntax

    out = _run("syntax_check.py")
    m = re.search(r"(\d+) well-formed, (\d+) ill-formed, (\d+) known-bad", out)
    assert m, f"the summary line changed:\n{out[-600:]}"
    well_formed, ill_formed, known = (int(g) for g in m.groups())

    assert known == len(syntax.NOT_YET_ESIMD), (
        f"the runner counted {known} tracked failures, the list has "
        f"{len(syntax.NOT_YET_ESIMD)}")
    assert ill_formed == 0, (
        "a snapshot stopped compiling and is not in the tracked list")
    for name in syntax.NOT_YET_ESIMD:
        assert name in out, f"{name} is tracked but was not reported"


def test_the_runner_reports_a_tracked_failure_apart(tmp_path, monkeypatch,
                                                    capsys):
    """Three kernels in place of the recorded ones: one that compiles, one
    that does not, and one that does not and is on the list."""
    import runpy

    from harness import syntax
    if syntax.compiler() is None:
        pytest.skip("no host C++ compiler")
    for name, kernel in (("good.cuda", "void k() {}"),
                         ("bad.hip", "void k() { undeclared(); }"),
                         ("tracked.esimd", "void k() { undeclared(); }")):
        (tmp_path / f"{name}.cpp").write_text(f"// === kernel ===\n{kernel}\n")
    monkeypatch.setattr(syntax, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setitem(syntax.NOT_YET_ESIMD, "tracked.esimd.cpp",
                        "the reason why")
    monkeypatch.setattr(sys, "argv", ["syntax_check.py"])
    with pytest.raises(SystemExit) as left:
        runpy.run_path(str(ROOT / "tools" / "syntax_check.py"))
    out = capsys.readouterr().out
    assert left.value.code == 1
    assert "1 well-formed, 1 ill-formed, 1 known-bad" in out, out
    assert "tracked.esimd.cpp: known, the reason why" in out


def test_every_mutation_still_applies():
    """A skipped mutation tests nothing, and reads almost like a pass.

    The harness prints `SKIPPED: the code has moved` when an anchor no longer
    matches, or matches at several places, which is it working -- but in a
    list of three and a half thousand the line goes by, and the check it stood
    for is quietly gone.

    Only that each anchor is still findable, not that the mutation is caught:
    the full harness takes minutes and a test that slow gets deselected, while
    `--dry-run` is a string search.  Finding the anchor is the part that rots.
    """
    out = _run("mutation_check.py", "--dry-run", timeout=300)
    # A table that does not even load reports no stale anchor either: after
    # a merge left a group's list open, every group failed and this passed.
    # The dry run's closing count says it got through the table.
    assert "\n0 anchor(s) no longer match\n" in out, out[-2000:]


def test_every_group_of_mutations_has_a_name_of_its_own():
    """The table is a dictionary, and a second group of a name takes the
    first one's place without a word: its mutations are never run again."""
    tree = ast.parse((TOOLS / "mutation_check.py").read_text())
    names = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if getattr(target, "id", None) == "GROUPS":
                names += [key.value for key in node.value.keys]
            elif (isinstance(target, ast.Subscript)
                  and getattr(target.value, "id", None) == "GROUPS"):
                names.append(target.slice.value)
    assert len(names) > 200
    assert sorted(set(names)) == sorted(names)


def test_no_shared_access_costs_more_than_four_bank_cycles():
    """A permutation that stops being applied is noticed nowhere else.

    `pir.banks.propose` finds the windows that want one in the body built
    without.  In the corpus those hold a product that the next one reads
    transposed: the lanes write it along the rows and read it along the
    columns.  `chain_five` and the three `slicing/register_operand` cases do,
    and without the permutation their reads are 8- and 32-way, every lane in
    one bank with a different address.  It gets lost where the decision is
    dropped, and where `_permute_granule` asks whether the source has a PIR
    buffer, which a register never has, in place of the loader's own answer.

    Nothing would fail.  The kernels stay correct, the snapshots re-record
    cleanly, and the only symptom is a number in a tool nobody has reason to
    run.  So the number is a test.

    A ceiling, not an exact count: the census moves whenever a case is added,
    and pinning it would mean re-recording on every unrelated change.  What
    must not happen is a *class* of conflict appearing.
    """
    import re

    out = _run("bank_conflicts.py")
    counts = {int(m.group(2)): int(m.group(1))
              for m in re.finditer(r'^\s*(\d+)\s+(\d+)-way\s*$', out, re.M)}
    assert counts, f"the census printed no histogram:\n{out[-800:]}"
    worst = max(counts)
    assert worst <= 4, (
        f"{counts[worst]} accesses cost {worst} bank cycles; the worst was 4. "
        f"A permutation is probably not being applied.\n{out[-600:]}")


def test_the_corpus_check_compares_something_and_agrees():
    """`host/corpus_check.py` builds a kernel of the corpus written out and
    merged, and compares each build with NumPy and with the other.

    A check that stops finding the outputs where the oracle leaves them -- a
    buffer the builds no longer name alike, a table element it does not look
    under -- reads every slot as it was before the kernel ran, on both sides,
    and the builds agree with each other about nothing.  NumPy still computes
    the products, so the slots have to be there, and agree with it.  And a
    build asked to merge that merged nothing -- an option read as something
    the generator does not take for it -- is the list written out, which
    agrees with the list written out: so the merged build has to hold a run.
    """
    import re

    out = _run("host/corpus_check.py", "tools/bench/data/elastic-4-d-s1.json",
               "gpu_localFluxAll")
    found = re.findall(r'runs: (\d+); numpy: (\d+)/(\d+) disagree', out)
    assert len(found) == 2, out[-800:]
    assert all(bad == '0' and int(slots) > 0 for _, bad, slots in found), out
    assert [int(runs) > 0 for runs, _, _ in found] == [False, True], out


def test_the_corpus_check_reads_a_compressed_capture():
    """The captures of current SeisSol are stored through lzma, and every
    other reader of the corpus takes them as they are."""
    out = _run("host/corpus_check.py",
               "tools/bench/data/seissol63/cuda/elastic-3-s-s1.json.xz",
               "gpu_volume")
    found = re.findall(r'numpy: (\d+)/(\d+) disagree', out)
    assert len(found) == 2, out[-800:]
    assert all(bad == '0' and int(slots) > 0 for bad, slots in found), out

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The wrap-around schedule, checked on the generated text.

The interesting property is not that the pass runs but that the buffer it
wraps still holds the right element.  That takes four things holding together:

* the declaration leaves the loop, or the value written at the tail of
  iteration ``k`` is not there at the head of ``k + 1``;
* a peeled transfer fills the buffer before the loop, addressed from the
  thread's first element;
* the in-loop transfer is addressed from the *lookahead* index;
* the wrapped write lands after the buffer's **last** read, not merely after
  its first -- a buffer read in two slots stays live between them, and
  wrapping to the first read overwrites what the second still wants.

The pass places every transfer by dependence, at the tail, where the last one
holds by construction.  The tests still check it at several ``move_distance``s,
since the distance decides how many transfers wrap, and a violation computes
wrong numbers without anything raising.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator

CASES = Path(__file__).parent / "cases"

# Four products in a row with register transfers between them on both
# backends; the shape the ADER derivative chain has.  On gfx90a a matrix
# instruction multiplies in every lane of the wave, whatever the lanes' masks
# say, so the multiplications of a wave traverse the batch in step, a group of
# rows a trip.
CHAIN = "chain_five.py"


def _generate(case_file: str, backend: str, arch: str, **opts) -> str:
    path = CASES / case_file
    spec = importlib.util.spec_from_file_location("tf_wrap__" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Context(arch=arch, backend=backend,
                  fp_type=getattr(mod, "DTYPE", None),
                  options=Options(**opts))
    gen = Generator(mod.descr_list(), ctx)
    gen.generate()
    return gen.get_kernel()


def _loop_start(lines) -> int:
    # `batchId0` is the induction value's *hint*, not its name, since the
    # addresses in the body take the index as an operand -- so the emitter
    # puts the value id in front of it.  Of a group of rows the index is the
    # first one's, `batchIdGroup0`.
    return next(i for i, l in enumerate(lines)
                if re.search(r"for \(size_t \w*batchId(Group)?0\b", l))


def _wrapped_buffers(kernel: str):
    """Register buffers the pass moved, read back off the generated text."""
    return sorted({m.group(1) for m in
                   re.finditer(r'\bwrap_glb_\w+\[', kernel)} |
                  {m.group(1) for m in
                   re.finditer(r'(\br\d+)\[[^\]]*\]\s*=', kernel)})


# ---------------------------------------------------------------------- #
# the transform
# ---------------------------------------------------------------------- #

#: What the pass adds: the pointers of the next element and of the peel ahead
#: of the loop, and what says whether the two are switched on -- the flag
#: words the loop carries, or, over groups of rows, the lane's own row asked.
_OF_THE_PASS = {
    'cuda': ('wrap_glb_', 'peel_glb_', 'flagWord'),
    'hip': ('wrap_glb_', 'peel_glb_', 'wrap_batchIdActive0',
            'peel_batchIdActive0'),
}


@pytest.mark.parametrize("backend,arch", [("hip", "gfx90a"), ("cuda", "sm_86")])
def test_pass_is_inert_when_disabled(backend, arch):
    """It is on by default on both, so a build without it is one that asks:
    nothing the pass adds is left in it, and the default holds all of it."""
    off = _generate(CHAIN, backend, arch, enable_wrap_loads=False)
    assert not [name for names in _OF_THE_PASS.values() for name in names
                if name in off]
    default = _generate(CHAIN, backend, arch)
    assert all(name in default for name in _OF_THE_PASS[backend])
    assert default == _generate(CHAIN, backend, arch, enable_wrap_loads=True)


@pytest.mark.parametrize("backend,arch", [("hip", "gfx90a"), ("cuda", "sm_86")])
def test_wrapped_declaration_leaves_the_loop(backend, arch):
    kernel = _generate(CHAIN, backend, arch,
                       enable_wrap_loads=True, move_distance=1)
    lines = kernel.splitlines()
    loop = _loop_start(lines)
    wrapped = [m.group(1) for m in re.finditer(r'wrap_glb_(\w+)', kernel)]
    assert wrapped, "expected chain_five to have something to wrap"

    for name in {m.group(1) for m in re.finditer(r'\b(r\d+)\[\d+\]\s*=', kernel)}:
        decls = [i for i, l in enumerate(lines)
                 if re.search(rf'\b(float|double) {name}\[', l)]
        writes_in_loop = [i for i, l in enumerate(lines)
                          if i > loop and re.search(rf'\b{name}\[[^\]]*\]\s*=', l)]
        writes_before = [i for i, l in enumerate(lines)
                         if i < loop and re.search(rf'\b{name}\[[^\]]*\]\s*=', l)]
        if not writes_before:
            continue                      # not a wrapped buffer
        assert decls and decls[0] < loop, (
            f'{name} is filled before the loop but declared inside it')
        assert writes_in_loop, f'{name} is peeled but never refilled'


@pytest.mark.parametrize("backend,arch", [("hip", "gfx90a"), ("cuda", "sm_86")])
def test_peeled_and_wrapped_transfers_use_the_right_element(backend, arch):
    """On the loop over the elements: AMD's too, where one multiplication
    fills the wave."""
    lanes = {"lanes_per_mult": 64} if backend == "hip" else {}
    kernel = _generate(CHAIN, backend, arch,
                       enable_wrap_loads=True, move_distance=1, **lanes)
    # `= (cast)&m1[...]` on a backend whose pointers carry an address space:
    # the address is generic and the declaration is not, so the cast is part
    # of the binding rather than an artifact of one vendor's spelling.
    peeled = re.findall(r'peel_glb_\w+ = (?:\([^)]*\))?&\w+\[([^\]]+)\]',
                        kernel)
    wrapped = re.findall(r'wrap_glb_\w+ = (?:\([^)]*\))?&\w+\[([^\]]+)\]',
                         kernel)
    assert peeled, 'no peeled pointer emitted'
    assert wrapped, 'no lookahead pointer emitted'
    # `batchId1` before the loop is `batchId_start` clamped into range, and it
    # is the clamped one the peel has to name: the peel runs ahead of the size
    # guard, and `batchId_start` is bounded by the launch geometry rather than
    # by the element count; test_peel_bounds.py pins why it must not be
    # `batchId_start`.  Inside the loop the same name means
    # `clamp(batchId0 + stride)`, which is what the wrapped transfer wants --
    # hence `batchId1` on both lines, meaning two different things either side
    # of the loop header.
    assert all('batchId1' in a for a in peeled), peeled
    assert all('batchId1' in a for a in wrapped), wrapped
    # ...and they are two different values, both with the hint: the peel's is
    # the section's binding ahead of the loop, the wrapped transfer's the
    # loop's own.
    named = r'\bv\d+_batchId1\b'
    peel_values = {v for a in peeled for v in re.findall(named, a)}
    wrap_values = {v for a in wrapped for v in re.findall(named, a)}
    assert len(peel_values) == 1 and len(wrap_values) == 1, (peeled, wrapped)
    assert not peel_values & wrap_values, (peeled, wrapped)


def test_a_wave_in_step_peels_and_wraps_the_rows_of_its_own_lanes():
    """Over groups of rows a lane peels its row of the first group and wraps
    the same row of the next one, where that row is an element of the batch
    that is switched on.  Where it is not, the address is the first one's of
    the group, which is an element for certain."""
    kernel = _generate(CHAIN, "hip", "gfx90a",
                       enable_wrap_loads=True, move_distance=1)
    for kind, group in (('peel', 'batchIdGroup0First'), ('wrap', 'groupNext')):
        indices = re.findall(
            rf'{kind}_glb_\w+ = (?:\([^)]*\))?&\w+\[([^\]]+)\]', kernel)
        assert indices, f'no pointer of the {kind} emitted'
        for index in indices:
            active, row, first = re.match(
                r'\((\w+) \? (\w+) : (\w+)\) \* ', index).groups()
            assert active == f'{kind}_batchIdActive0'
            assert re.fullmatch(rf'v\d+_{group}', first), index
            assert re.search(rf'size_t {row} = {first} \+ v\d+_batchIdLane0;',
                             kernel), index
            assert re.search(rf'const bool {active} = {row} < numElements0 && '
                             rf'.*flags0\[{row}\]', kernel), index


@pytest.mark.parametrize("d", [1, 2, 4, 8])
@pytest.mark.parametrize("backend,arch", [("hip", "gfx90a"), ("cuda", "sm_86")])
def test_wrapped_write_lands_after_the_last_read(d, backend, arch):
    """A wrapped write after the buffer's last read, not merely its first.

    A buffer read in two slots with its wrapped write between them hands the
    second read the *next* element's data.  Nothing raises, the kernel just
    computes the wrong answer, which is why this is asserted on every distance
    rather than the default.
    """
    kernel = _generate(CHAIN, backend, arch,
                       enable_wrap_loads=True, move_distance=d)
    lines = kernel.splitlines()
    loop = _loop_start(lines)

    def written(name, inside):
        return [i for i, l in enumerate(lines)
                if (i > loop) == inside
                and re.search(rf'\b{name}\[[^\]]*\]\s*=', l)]

    names = {m.group(1) for m in re.finditer(r'\b(r\d+)\[', kernel)}
    wrapped = {n for n in names if written(n, False) and written(n, True)}

    def hands_on(i):
        """Does line `i` read a value that the next line stores into a
        wrapped buffer?  A second staging of the same operand, which the
        pseudo-IR fills from the first, reads the next element's data, for
        the next element."""
        m = re.match(r'\s*(?:float|double) (\w+) = r\d+\[', lines[i])
        return bool(m) and i + 1 < len(lines) and any(
            re.match(rf'\s*{w}\[[^\]]*\]\s*=\s*{m.group(1)};', lines[i + 1])
            for w in wrapped)

    for name in wrapped:
        writes = written(name, True)
        reads = [i for i, l in enumerate(lines)
                 if i > loop and re.search(rf'=\s*[^=]*\b{name}\[', l)
                 and not hands_on(i)]
        if not reads:
            continue
        assert max(reads) < min(writes), (
            f'{name} is read at line {max(reads)} after its wrapped write at '
            f'{min(writes)}: the read sees the next element')


def test_single_iteration_loop_is_left_alone(monkeypatch):
    """`SINGLE` has no next element and no back edge to wrap across.

    Forced, because no configuration reaches it today: the generator takes the
    grid-stride loop unless it takes the launch queue (`prefer_persistent =
    not launch_control`).  Taken as it comes, `square_notrans` is a grid-stride
    loop, which placing by dependence wraps, as it should -- so a test that did
    not force the mode would not be looking at `SINGLE` at all.
    """
    from tensorforge.backend.instructions.batch_loop import LoopMode
    monkeypatch.setattr(Generator, "_batch_loop_mode",
                        lambda self: LoopMode.SINGLE)
    kernel = _generate("square_notrans.py", "hip", "gfx90a",
                       enable_wrap_loads=True)
    assert not re.search(r"for \(size_t", kernel), (
        "expected a single-iteration body, got a batch loop")
    assert 'wrap_glb_' not in kernel
    assert 'peel_glb_' not in kernel


def test_a_loop_over_groups_of_rows_is_wrapped_a_group_ahead(monkeypatch):
    """`local_flux` at 16 lanes on the MMA path traverses a group of rows,
    the fragment product being the whole wave's: its transfer goes one group
    ahead, from the next group's index, and the peel fetches for the first
    group.  The same case on the FFMA path has no group and goes one element
    ahead.  What the group's moved transfers compute is checked on the host
    oracle in `test_group_wrap.py`."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    monkeypatch.setattr(nvidia, "ENABLED", True)
    grouped = _generate("local_flux.py", "cuda", "sm_120",
                        lanes_per_mult=16)
    assert re.search(r"for \(size_t \w*batchIdGroup0\b", grouped), (
        "expected the MMA path at 16 lanes to traverse a group of rows")
    assert 'wrap_glb_' in grouped and 'peel_glb_' in grouped
    assert re.search(r"\w+_groupNext = ", grouped)
    assert re.search(r"\w+_batchIdGroup0First = ", grouped)
    monkeypatch.setattr(nvidia, "ENABLED", False)
    plain = _generate("local_flux.py", "cuda", "sm_120", lanes_per_mult=16)
    assert not re.search(r"batchIdGroup0\b", plain)
    assert 'wrap_glb_' in plain and 'peel_glb_' in plain


@pytest.mark.parametrize("backend,arch,block", [("cuda", "sm_86", False),
                                                ("esimd", "pvc", True)])
def test_the_next_elements_pointer_is_followed_where_its_flag_holds(
        backend, arch, block):
    """`addressing_ptr_based` reads its operands through the elements' own
    pointers, and the next element's may be one a masked element does not
    have.  Into registers the flag is in the predicate of each load; under
    the explicit vector, whose loads fill a vector a uniform predicate does
    not mask, the transfer is in a block."""
    kernel = _generate("addressing_ptr_based.py", backend, arch)
    lines = kernel.splitlines()
    loads = [i for i, l in enumerate(lines)
             if "r0 = load{g>r}(wrap_glb_" in l]
    assert loads
    blocks = [i for i in loads if "if (allowed_next)" in lines[i - 1]]
    assert bool(blocks) == block
    if not block:
        assert re.search(r"allowed_next \? \(__ldcg\(&wrap_glb_", kernel)


# ---------------------------------------------------------------------- #
# pipelines
# ---------------------------------------------------------------------- #

def test_a_copy_wraps_in_a_pipeline_of_its_own():
    """`transfer_pipelines`: the first transfer of `chain_five`'s body is a
    load into registers and its first copy into shared memory comes later.
    With a pipeline for every memory path, the default, the copy is the first
    of its own and goes one element ahead as well; in one pipeline it is the
    second transfer and stays."""
    path = _generate(CHAIN, "cuda", "sm_86")
    one = _generate(CHAIN, "cuda", "sm_86", transfer_pipelines="one")

    def wrapped(kernel):
        return re.findall(r'__pipeline_memcpy_async\([^;]*\bwrap_glb_', kernel)
    assert wrapped(path) and not wrapped(one)


def test_an_unknown_pipeline_is_refused():
    with pytest.raises(ValueError, match="transfer_pipelines"):
        _generate(CHAIN, "cuda", "sm_86", transfer_pipelines="lanes")


# ---------------------------------------------------------------------- #
# issued early
# ---------------------------------------------------------------------- #

def _guard_span(lines):
    """The lines of the element guard of the loop: from `if (allowed)` to
    the brace that closes it, and the `else` behind it if there is one."""
    start = next(i for i, l in enumerate(lines)
                 if re.search(r"if \(allowed\)", l))
    depth = 0
    for i in range(start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0 and i > start:
            return start, i
    raise AssertionError("the guard does not close")


def test_the_next_elements_registers_are_loaded_inside_the_guard():
    """`wrap_early`, the default: the transfer into registers for the next
    element goes behind the last read of its buffer inside the element
    guard, and a masked element issues it in the guard's other arm."""
    lines = _generate(CHAIN, "cuda", "sm_86").splitlines()
    start, end = _guard_span(lines)
    loads = [i for i, l in enumerate(lines)
             if re.search(r"=\s*(__ldcg\()?&?wrap_glb_\w+\[", l)]
    assert any(start < i < end for i in loads), (
        "no load for the next element inside the guard")
    assert "else" in lines[end] or "else" in lines[end + 1]


def test_the_next_elements_registers_are_loaded_at_the_tail_unless_asked():
    lines = _generate(CHAIN, "cuda", "sm_86",
                      wrap_early=False).splitlines()
    start, end = _guard_span(lines)
    loads = [i for i, l in enumerate(lines)
             if re.search(r"=\s*(__ldcg\()?&?wrap_glb_\w+\[", l)]
    assert loads and all(i > end for i in loads)


def _early_gap(kernel):
    """Lines from the last read of the buffer the next element's load into
    registers fills to that load."""
    lines = kernel.splitlines()
    at = next(i for i, l in enumerate(lines)
              if re.search(r"// \w+ = load\{g>r\}\(wrap_glb_", l))
    name = re.search(r"// (\w+) = load", lines[at]).group(1)
    last = max(i for i in range(at) if re.search(rf"=\s*{name}\[", lines[i]))
    return at - last


def test_issued_early_a_load_keeps_no_more_cover_than_it_needs():
    """`issue_cover`: at 0 the next element's load goes right behind the
    last read of its buffer; the rest of the element is more cover than the
    default asks for, and there it goes further down."""
    assert _early_gap(_generate(CHAIN, "cuda", "sm_86", issue_cover=0)) == 1
    assert _early_gap(_generate(CHAIN, "cuda", "sm_86")) > 100

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Host-only regression tests for silent-wrong-value codegen.

Every property here is one whose violation produces plausible-looking code and
wrong numbers.  None needs a GPU to pin down: each is either a numeric
statement the host interpreter can make or a statement about the generated
code itself -- such as which dimension a register staging spreads across
lanes.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import re
from pathlib import Path

import pytest

from harness import UNSUPPORTED
from harness.compare import apart
from tensorforge.backend.instructions.memory.load import GlbToRegLoader
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

CASES = Path(__file__).parent / "cases"


def _load(name):
    path = next(iter(sorted(CASES.rglob(f"{name}.py"))), CASES / f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"tf_regr__{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _generate(name, backend="cuda", arch="sm_86"):
    mod = _load(name)
    ctx = Context(arch=arch, backend=backend, fp_type=mod.DTYPE)
    gen = Generator(mod.descr_list(), ctx)
    gen.generate()
    return gen


@pytest.mark.parametrize("backend", ["oneapi", "esimd", "cuda"])
def test_a_packed_register_image_is_read_step_by_step_at_k_width_2(backend):
    """SeisSol's damage `derivative` at k_width 2.  The reduction packs two
    steps of an operand into one vector read (`_k_packs`), and under oneapi
    one operand is a register image filled from packed storage -- whose
    entries sit where `store_linear` put them, one fixed entry per read.
    Those steps are read one by one rather than refused with a
    GenerationError."""
    import seissol_suite as fx
    from tensorforge.common.context import Options
    from tensorforge.frontend.yateto import DescriptionReader

    system, config = "damage-nonlinearck", "damage-nonlinearck-o4-s"
    descrs = DescriptionReader(None, {}).read(
        fx.description(system, config, "gpu_derivative"))[0]
    arch = "sm_80" if backend == "cuda" else "pvc"
    ctx = Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                  options=Options(k_width=2))
    gen = Generator(descrs, ctx)
    gen.generate()
    assert gen.get_kernel()


def _walk(instrs):
    for ins in instrs or []:
        yield ins
        for attr in ("_instructions", "instructions", "_region"):
            sub = getattr(ins, attr, None)
            if isinstance(sub, (list, tuple)):
                yield from _walk(sub)


def _register_loaders(gen):
    section = gen._section
    stream = list(section.global_ir) + list(section.stream)
    return [i for i in _walk(stream) if isinstance(i, GlbToRegLoader)]


def _destination(src, seed, tid, preset=None):
    mem = kernel_eval.evaluate(src, tid=tid, seed=seed, globals_only=True,
                               preset=preset)
    return {k: v for k, v in mem.items() if k[0] == "m0"}


# ----------------------------------------------------------------------
# The accumulator has to carry forward
# ----------------------------------------------------------------------

@pytest.mark.parametrize("term", range(4))
def test_every_accumulated_term_reaches_the_destination(term):
    """Zeroing any one term's operand must move the result.

    A reference-free sensitivity test, which is what this failure needs: a
    kernel that loses terms can be internally consistent and lose only *some*
    of them.  With a stale bias the destination would hold the first write
    plus the last term, so zeroing an operand of any term in between would
    leave the output bit-identical.
    """
    src = _generate("accumulate_chain").get_kernel()
    # operand order in the launcher is dest, then (a, b) per descriptor
    operand = f"m{1 + 2 * term}"
    for seed in (7, 101):
        for tid in (0, 3, 11):
            base = _destination(src, seed, tid)
            zeroed = _destination(src, seed, tid, preset={operand: 0.0})
            assert zeroed != base, (
                f"term {term} ({operand}) does not affect the destination: "
                f"its contribution is being overwritten rather than "
                f"accumulated")


def _code(src):
    """The kernel without its comments: they say what each operation asked
    for, and a store the pseudo-IR took back is still among them."""
    return re.sub(r"//[^\n]*", "", src)


def _accesses(src, name):
    """`(writes, reads)` of the kernel through the pointer `name`: an
    element assigned or read through it, or a vector copied to it or from
    it (ESIMD)."""
    code = _code(src)
    writes = reads = 0
    for m in re.finditer(rf"(?<![\w.]){re.escape(name)}\[[^\]]*\]", code):
        if re.match(r"\s*=(?!=)", code[m.end():]):
            writes += 1
        else:
            reads += 1
    writes += len(re.findall(rf"\.copy_to\({re.escape(name)}\b", code))
    reads += len(re.findall(rf"\.copy_from\({re.escape(name)}\b", code))
    return writes, reads


def test_accumulation_chain_stores_once():
    """The chain stays in registers: one store, no reload of the destination.

    Not a correctness statement on its own --- with the invalidation in place
    the store/reload form computes the right answer too --- but the round trip
    per term is the cost the writers-vs-boxes distinction exists to avoid, and
    it is what makes a stale bias reachable at all.
    """
    src = _generate("accumulate_chain").get_kernel()
    assert _accesses(src, "glb_m0") == (1, 0), _accesses(src, "glb_m0")


# ----------------------------------------------------------------------
# The register lane axis has to follow the lead index
# ----------------------------------------------------------------------

@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_lead_index_off_dim0_is_lane_resident(backend, arch):
    """A staged operand spreads the dimension carrying the lead index.

    Operand ``A`` of this case is ``[1, 20]`` with the contraction index on
    dimension 0 and the destination's lead index on dimension 1.  Staging it
    with dimension 0 across lanes would put the lane-distributed index into
    the register axis; ``Symbol.load`` would then find a loop constant where
    it expects the lane axis and emit a cross-lane broadcast, handing every
    lane element ``[0, 0]``.
    """
    gen = _generate("lead_index_off_dim0", backend, arch)
    loaders = _register_loaders(gen)
    assert loaders, "expected the operand to be staged in registers"
    assert any(ldr._dest.lead_dims == [1] for ldr in loaders), (
        "no register image spreads dimension 1 across lanes: "
        + repr([(l._dest.name, l._dest.lead_dims) for l in loaders]))


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_lead_index_off_dim0_needs_no_cross_lane_read(backend, arch):
    """...and therefore reads its own lane, with no shuffle at all.

    The user-visible form of the same statement.  Checking the operand's own
    register array rather than the whole kernel matters: the *other* operand
    carries no lead index and is broadcast entirely legitimately, so a blanket
    search for cross-lane primitives would report it.  The failure looks like
    ``readlane(r0[0], 0)`` on CUDA and ``broadcast<32, 1, 0>(r0[0])`` on HIP,
    i.e. one element standing in for twenty.
    """
    gen = _generate("lead_index_off_dim0", backend, arch)
    staged = [ldr for ldr in _register_loaders(gen)
              if list(ldr._bbox.sizes()) == [1, 20]]
    assert staged, "expected operand A to be staged in registers"
    name = staged[0]._dest.name
    src = gen.get_kernel()
    shuffle = re.compile(
        rf"(?:readlane|readfirstlane|__shfl\w*|broadcast\s*<[^>]*>)"
        rf"\s*\(\s*{re.escape(name)}\[")
    hit = shuffle.search(src)
    assert hit is None, (
        f"{name} holds the lead index lane by lane, but it is read through a "
        f"cross-lane primitive: {src[hit.start():hit.start() + 60]!r}"
        if hit else "")


# ----------------------------------------------------------------------
# Every result has to reach memory
# ----------------------------------------------------------------------

_COMPUTE = re.compile(r"//\s*(\w+) = \+\((?P<ops>[^)]*)\) \+ (?:None|name: (\w+))")
# `glb_mN = store{r>g}(rM);` but `sN = store{r>s}(localShrMem0, rM);`
_STORED = re.compile(r"//\s*\w+ = store\{r>[gs]\}\((?:\w+,\s*)?(\w+)\)")


def _dropped_results(src):
    """Result arrays that are neither stored nor read again.

    A multilinear writes into a register array; that array then has to be
    stored, handed to a later step as its bias, or consumed as an operand.
    One that is none of those has been computed and thrown away, which is what
    a lost write looks like from the outside --- no crash, no diagnostic, just
    a term missing from the answer.

    ``auto& irN = rM;`` is deliberately not counted as a use: that is how a
    compute writes its result in place, i.e. a definition.
    """
    produced, consumed = [], set()
    for match in _COMPUTE.finditer(src):
        produced.append(match.group(1))
        consumed.update(re.findall(r"\b[rs]\d+\b", match.group("ops")))
        if match.group(3):
            consumed.add(match.group(3))
    consumed.update(_STORED.findall(src))
    return [r for r in produced if r not in consumed]


# ----------------------------------------------------------------------
# A sliced write covers its slice, and only its slice
# ----------------------------------------------------------------------

_STORE_HEAD = re.compile(r"//\s*(glb_\w+) = store\{r>g\}\((\w+)\);")
_FOR_BOUNDS = re.compile(r"for \(int32_t \w+ = (-?\d+); \w+ < (-?\d+);")
# The literal is typed (`0.0f`, not `0`): the neutral element comes from
# `writer.const(..., ftype)`.  And the subscript is an expression
# (`glb_m0[(v6_lead + v163_lead)]`), not a named temporary: a global store is
# an `Op.STORE`, and the emitter inlines an address with one use instead of
# naming it.
#
# Both are spellings.  What this test is about is that the columns get
# *defined*, so the pattern says "some subscript" rather than enumerating the
# shapes a subscript can take.
_ZERO_TO_GLOBAL = re.compile(r"\bglb_\w+\[[^\]]+\] = 0(?:\.0+[fF]?)?;")


def _store_loops(src):
    """Per global store: the bounds of the loops it walks.

    The emitted store is a lead loop over thread-blocks plus one counted loop
    per remaining dimension.  Reading the bounds back is the cheapest exact
    statement about *which* elements a store touches --- a slice written at the
    wrong offset, or one that spills past its box, shows up here and nowhere
    else short of running the kernel.

    The loops enclosing the store itself: another transfer may be scheduled
    between its comment and its body -- the next element's load, in a wave
    group's loop -- and its loops are not the store's.
    """
    lines = src.splitlines()
    out = []
    for i, line in enumerate(lines):
        head = _STORE_HEAD.search(line)
        if not head:
            continue
        write = re.compile(rf"\b{head.group(1)}\[.*\]\s*=[^=]")
        at = next((j for j in range(i + 1, min(len(lines), i + 40))
                   if write.search(lines[j])), None)
        bounds = []
        if at is not None:
            depth = len(lines[at]) - len(lines[at].lstrip())
            for j in range(at - 1, i, -1):
                indent = len(lines[j]) - len(lines[j].lstrip())
                m = _FOR_BOUNDS.search(lines[j])
                if m and indent < depth:
                    bounds.insert(0, (int(m.group(1)), int(m.group(2))))
                    depth = indent
        out.append((head.group(2), bounds))
    return out


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_eqspp_window_write_defines_the_whole_tensor(backend, arch):
    """No slicing offset: the box is the eqspp window, the rest is zero.

    ``sliced_write`` assigns ``D[:, 6:13]`` with no offset, so it addresses
    ``D`` itself and its box is the range yateto knows the result can be
    nonzero in.  Columns 0..5 are therefore zero, not unspecified --- and
    nothing else in the kernel writes them, so this store has to.  The
    poroelastic space-time predictor reads them straight back.
    """
    src = _generate("sliced_write", backend, arch).get_kernel()
    assert _ZERO_TO_GLOBAL.search(src), (
        "columns outside the eqspp window are left as they were; nothing "
        "else defines them")

    stores = _store_loops(src)
    assert len(stores) == 1, f"expected one store, got {len(stores)}"
    _, bounds = stores[0]
    assert bounds and bounds[0] == (0, 1), (
        f"the destination spans one thread-block on the lead axis, "
        f"the store walks {bounds[0] if bounds else None}")


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_view_write_touches_nothing_outside_its_slice(backend, arch):
    """With an offset the destination is a slice and owns only its own box.

    The mirror image of the case above, and the reason the two cannot share a
    rule: ``kernel_0bf208a83b`` writes ``m2`` column by column through views,
    and zero-filling around any one of them wipes the other twelve.
    """
    src = _generate("sliced_write_view", backend, arch).get_kernel()
    assert not _ZERO_TO_GLOBAL.search(src), (
        "a slice is zero-filling around itself; the rest of the tensor "
        "belongs to other descriptors")


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_sliced_accumulation_writes_every_term(backend, arch):
    """Slicing and accumulation together still write every term.

    Each slice is stored behind the term that computes it.  Held back to be
    stored later, one per tensor, the next slice of the same tensor would
    displace it, and one term would end up in a register array nothing ever
    reads.
    """
    src = _generate("sliced_accumulate", backend, arch).get_kernel()
    dropped = _dropped_results(src)
    assert not dropped, f"result(s) computed and discarded: {dropped}"
    assert src.count("store{r>g}") == 3, (
        f"three writes were produced, {src.count('store{r>g}')} reach memory")
    assert not _ZERO_TO_GLOBAL.search(src), (
        "an accumulation is zero-filling around its slice")


# ----------------------------------------------------------------------
# A load may not be overtaken by a store to what it reads
# ----------------------------------------------------------------------

_GLB_LOAD = re.compile(r"//\s*(\w+) = load\{g>r\}\((glb_\w+)\);")
_GLB_STORE = re.compile(r"//\s*(glb_\w+) = store\{r>g\}\((\w+)\);")
_USE = re.compile(r"//\s*(\w+) = \+\(([^)]*)\)(?: \+ name: (\w+))?")


def _stale_reads(src):
    """Loads whose tensor is stored to before the loaded value is consumed.

    `enable_move_loads` issues a transfer early and leaves its wait where the
    read is (`pir.move`).  Between the two positions nothing may write what
    it reads, or the consumer gets the value from before that write.  Reading
    the emitted order back is an exact test: the transfer is where the
    comment sits.
    """
    seq = []
    for line in src.splitlines():
        t = line.strip()
        m = _GLB_LOAD.match(t)
        if m:
            seq.append(("load", m.group(1), m.group(2)))
            continue
        m = _GLB_STORE.match(t)
        if m:
            seq.append(("store", m.group(1), m.group(2)))
            continue
        m = _USE.match(t)
        if m:
            read = set(re.findall(r"\b[rs]\d+\b", m.group(2)))
            if m.group(3):
                read.add(m.group(3))
            seq.append(("compute", m.group(1), read))

    stale = []
    for i, (kind, reg, tensor) in enumerate(seq):
        if kind != "load":
            continue
        for j in range(i + 1, len(seq)):
            if seq[j][0] == "compute" and reg in seq[j][2]:
                if any(k == "store" and t == tensor
                       for k, t, _ in seq[i + 1:j]):
                    stale.append((reg, tensor))
                break
    return stale


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_accumulated_tensor_is_read_after_its_last_write(backend, arch):
    src = _generate("accumulate_then_read", backend, arch).get_kernel()
    stale = _stale_reads(src)
    assert not stale, (
        "load(s) hoisted above a store to the same tensor, so the consumer "
        f"sees a value from before that store: {stale}")


@pytest.mark.parametrize("name", ["accumulate_chain", "sliced_accumulate",
                                  "sliced_write", "sliced_write_view",
                                  "accumulate_then_read"])
@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_no_stale_global_read(name, backend, arch):
    """The same invariant across every case that writes a tensor twice."""
    src = _generate(name, backend, arch).get_kernel()
    assert not _stale_reads(src)


# ----------------------------------------------------------------------
# The harness has to compare the buffer the reference describes
# ----------------------------------------------------------------------

def _all_case_paths():
    return sorted(p for p in (CASES).rglob("*.py") if p.name != "__init__.py")


@pytest.mark.parametrize("path", _all_case_paths(), ids=lambda p: p.stem)
def test_case_names_a_single_output(path):
    """A case that writes several tensors must say which one it means.

    `reference()` returns one array and receives one `dest_in`, so the
    snapshot handed to it and the buffer read back afterwards have to be the
    same operand.  Chosen independently --- the input preparation taking the
    last sink, the comparison the first --- they would agree only as long as
    every case had exactly one.  A case with two would then have its
    intermediate compared against a reference for its result, and report a
    kernel bug that is not there.
    """
    from harness import driver_emit

    mod = _load(path.stem)
    if not hasattr(mod, "descr_list"):
        pytest.skip("not a case module")
    ctx = Context(arch="sm_86", backend="cuda", fp_type=getattr(mod, "DTYPE", None))
    try:
        gen = Generator(mod.descr_list(), ctx)
        gen.generate()
    except UNSUPPORTED:
        pytest.skip("case does not generate on this target")
    sinks = [o.alias or o.kernel_name
             for o in driver_emit.collect_operands(gen) if o.is_sink]
    assert sinks, "a case has to write something"
    declared = getattr(mod, "OUTPUT", None)
    if len(sinks) > 1:
        assert declared in sinks, (
            f"{mod.NAME} writes {sinks}; set OUTPUT to the one reference() "
            f"returns (currently {declared!r})")
    elif declared is not None:
        assert declared in sinks, f"{mod.NAME}: OUTPUT={declared!r} is not a sink"


# ----------------------------------------------------------------------
# A store may not read past its accumulator
# ----------------------------------------------------------------------

_REG_DECL = re.compile(r"float (r\d+)\[(\d+)\]")
_LOCAL = re.compile(r"int32_t (\w+) = (.+);$")
_SRC_READ = re.compile(r"float value = (r\d+)\[(\w+)\];")


def _expand(expr, env):
    for _ in range(14):
        new = re.sub(r"\b(v\d+\w*)\b",
                     lambda m: f"({env[m.group(1)]})" if m.group(1) in env
                     else m.group(1), expr)
        if new == expr:
            return new
        expr = new
    return expr


def _out_of_range_reads(src):
    """Register-array indices a global store uses that the array does not have.

    The accumulator's size is right there in its declaration, and the store's
    index expressions are local, so the check is exact: expand the local
    `int32_t` assignments, evaluate at every corner of the loop nest, and
    compare against the declared length.  A store that believes it holds more
    than it does shows up here as an index past the end --- and, on the way
    out, as elements written that were never computed.
    """
    lines = src.splitlines()
    sizes = {m.group(1): int(m.group(2))
             for m in (_REG_DECL.search(l) for l in lines) if m}
    bad = []
    for i, line in enumerate(lines):
        if not _STORE_HEAD.search(line):
            continue
        env, ranges = {}, []
        for follow in lines[i + 1:i + 400]:
            t = follow.strip()
            if _STORE_HEAD.search(t) or re.match(r"//\s*\w+ = (load|\+\()", t):
                break
            m = _FOR_BOUNDS.search(t)
            if m:
                var = re.search(r"int32_t (\w+) =", t).group(1)
                ranges.append((var, int(m.group(1)), int(m.group(2)) - 1))
                continue
            m = _LOCAL.match(t)
            if m:
                env[m.group(1)] = m.group(2)
            m = _SRC_READ.match(t)
            if not m:
                continue
            reg, idx = m.group(1), _expand(m.group(2), env)
            idx = re.sub(r"\(threadIdx\.x % \d+\)", "0", idx)
            names = [v for v, _, _ in ranges]
            for combo in itertools.product(*[(lo, hi) for _, lo, hi in ranges]):
                try:
                    value = eval(idx, {"__builtins__": {}}, dict(zip(names, combo)))
                except Exception:
                    break
                if reg in sizes and not 0 <= value < sizes[reg]:
                    bad.append((reg, value, sizes[reg]))
    return bad


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_narrow_write_does_not_claim_the_whole_tensor(backend, arch):
    """A write must not adopt the box of an image staged for a wider read.

    Adopting the data view of a register image staged for reading ``D``
    wide would make a one-element accumulator claim thirteen, and the store
    would write all thirteen columns.
    """
    src = _generate("narrow_write_after_wide_read", backend, arch).get_kernel()
    bad = _out_of_range_reads(src)
    assert not bad, f"store reads past its accumulator: {bad[:5]}"

    stores = _store_loops(src)
    narrow = stores[0]
    assert len(narrow[1]) == 2 and narrow[1][1] == (0, 1), (
        f"the write covers one column; the store walks {narrow[1]}")


@pytest.mark.parametrize("name", ["accumulate_chain", "sliced_accumulate",
                                  "sliced_write", "sliced_write_view",
                                  "accumulate_then_read",
                                  "narrow_write_after_wide_read"])
@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_no_store_reads_past_its_accumulator(name, backend, arch):
    src = _generate(name, backend, arch).get_kernel()
    assert not _out_of_range_reads(src)


# ----------------------------------------------------------------------
# The accumulation bias must come from where the result goes
# ----------------------------------------------------------------------

_ADDR_DEF = r"int32_t {name} = ([^;]+);"


def _resolved_address(lines, name, depth=8):
    """The address expression for `name`, with intermediates substituted in.

    Address arithmetic is SSA, so a shift and the term that follows it land
    in different statements::

        int32_t v629_a = v625_off + ((v614_n1 + 8) * 32);
        int32_t v630_a = v629_a + (v615_n2 * 416);

    Reading only the statement the load names would miss the `+ 8` entirely
    and report a correct kernel as a wrong one.  Substituting transitively
    asks the question the test means to ask -- does the address the bias is
    read through carry the offset, anywhere along the way.
    """
    if not re.fullmatch(r"v\d+_\w+", name.strip()):
        # A single-use address is folded into its subscript, since it is an
        # operand rather than a name inside a string, so the load may hand us
        # `(v322_lead + 384)` instead of a name to look up.  Substituting into
        # it is the same question; there is just one fewer hop to start from.
        expr = name
    else:
        expr = None
        for line in lines:
            m = re.search(_ADDR_DEF.format(name=re.escape(name)), line)
            if m:
                expr = m.group(1)
                break
        if expr is None:
            return None
    for _ in range(depth):
        names = [n for n in re.findall(r"\bv\d+_\w+\b", expr)]
        grown = expr
        for n in names:
            for line in lines:
                m = re.search(_ADDR_DEF.format(name=re.escape(n)), line)
                if m:
                    grown = grown.replace(n, f"({m.group(1)})")
                    break
        if grown == expr:
            break
        expr = grown
    return expr


# The bias is the epilogue's operand (`MultilinearEpilogue`): its comment
# names the destination, the accumulator, any scalar factors and the bias,
# and the loops that follow it are the lanes that use the bias.
_BIAS = re.compile(r"//\s*(\w+) = \w+(?: \* \w+)* \+ (\w+)\s*$")
_GUARD_LINE = re.compile(r"if \((.+)\) \{")
# The read is an SSA value, so its name varies; the pair this test needs is
# which symbol is read, and through which address.
# The subscript may be a name or a folded expression: `s0[v298_a]` and
# `s0[(v322_lead + 384)]` are the same read, and which one appears depends on
# whether the address has more than one use.
_OLDVALUE = re.compile(r"\bfloat \w+ = (\w+)\[([^\]]+)\];")


def _predictor_descrs():
    """The space-time predictor's inner loop, reduced to four descriptors.

        t             = A x v                    (temporary, whole box)
        D[10:20, 12] += t[10:20, 12] x M0
        t[10:20, 8]  += s1 * D[10:20, 12] * s2   (read-modify-write on t)
        D[10:20, 11] += t[10:20, 11] x M1

    Every write slices the *lead* dimension, which pins the accumulator's
    origin, and `D` is read back in between.  That combination is what the
    three tests below need, and nothing in `cases/` produces it.
    """
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import MultilinearDescr

    M, N, T, LO, HI = 32, 13, 4, 10, 20

    def tensor(shape, alias, is_tmp=False, addressing=Addressing.PTR_BASED):
        return Tensor(shape, addressing,
                      BoundingBox([0] * len(shape), list(shape)),
                      alias=alias, is_tmp=is_tmp, datatype=Datatype.F32)

    def sliced(t, col):
        return SubTensor(t, BoundingBox([0, 0, 0], [HI - LO, 1, T]),
                         [LO, col, 0], sliced=True)

    a = tensor([M, N], "A")
    v = tensor([T], "v", addressing=Addressing.NONE)
    d = tensor([M, N, T], "D")
    t = tensor([M, N, T], "t", is_tmp=True, addressing=Addressing.STRIDED)
    s1 = tensor([], "s1", addressing=Addressing.SCALAR)
    s2 = tensor([], "s2", addressing=Addressing.SCALAR)

    def contract(dest_col, src_col, mat):
        return MultilinearDescr(
            dest=sliced(d, dest_col), ops=[sliced(t, src_col), SubTensor(mat)],
            target=[[0, 1, -1], [-1, 2]], permute=[[0, 1, 2], [0, 1]], add=True)

    return [
        MultilinearDescr(dest=SubTensor(t), ops=[SubTensor(a), SubTensor(v)],
                         target=[[0, 1], [2]], permute=[[0, 1], [0]]),
        contract(12, 12, tensor([T, T], "M0")),
        MultilinearDescr(dest=sliced(t, 8),
                         ops=[SubTensor(s1), sliced(d, 12), SubTensor(s2)],
                         target=[[], [0, 1, 2], []],
                         permute=[[], [0, 1, 2], []], add=True),
        contract(11, 11, tensor([T, T], "M1")),
    ]


def _predictor_source(backend, arch, **options):
    ctx = Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                  options=Options(**options))
    gen = Generator(_predictor_descrs(), ctx)
    gen.generate()
    return gen.get_kernel()


def _guard_after(lines, index):
    for line in lines[index + 1:index + 8]:
        m = _GUARD_LINE.search(line)
        if m:
            return re.sub(r"v\d+_lead", "LEAD", m.group(1))
    return None


# CUDA only: a vendor with atomic updates takes the `can_use_atomic`
# path instead, where the accumulation has no bias operand at all.
@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86")])
def test_bias_is_loaded_by_the_lanes_that_use_it(backend, arch):
    """The destination preload runs on the same lanes as the compute.

    `GlbToRegLoader` consumes a slicing offset while loading, so the image sits
    at origin 0 and element `s` lands in lane `s % T`.  Theta, though, is
    pinned on the destination's offset and shifts the whole lead loop by it.
    With the two out of step the lanes that do the arithmetic would never load
    a bias and the ones that load it would do nothing: `+=` would quietly
    become `=`.
    """
    src = _predictor_source(backend, arch)
    lines = src.splitlines()
    loads = {m.group(1): i for i, l in enumerate(lines)
             for m in [re.match(r"\s*//\s*(\w+) = load\{g>r\}\(glb_\w+\);", l)] if m}
    checked = 0
    for i, line in enumerate(lines):
        m = _BIAS.search(line)
        if not m or m.group(2) not in loads:
            continue
        checked += 1
        assert _guard_after(lines, loads[m.group(2)]) == _guard_after(lines, i), (
            f"{m.group(2)} is loaded by different lanes than the compute that "
            f"uses it as bias: load guard "
            f"{_guard_after(lines, loads[m.group(2)])!r} vs compute guard "
            f"{_guard_after(lines, i)!r}")
    assert checked, "expected at least one register-resident bias"


# CUDA only: a vendor with atomic updates takes the `can_use_atomic`
# path instead, where the accumulation has no bias operand at all.
@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86")])
def test_shared_bias_carries_the_destination_offset(backend, arch):
    """A destination read live out of shared memory needs its slicing offset.

    `_get_target_symbol` falls back to the destination symbol itself for a
    shared temporary, and the compute then addresses it with its own loop
    indices.  The store adds the descriptor's offset on the way out; the read
    has to as well, or the accumulation takes its bias from the wrong
    elements --- `t[10:20, 8] += ...` would read `t[0:10, 0]`.
    """
    # The pair asked about is the builder's: the bias it reads and the store
    # of the sum.  Where nothing reads that sum, the body drops the store
    # (`pir.forward`), which says nothing about either address; and where
    # every lane reads only what it wrote, the buffer is kept in registers
    # (`pir.carry.keep_own`), which has no address at all.
    src = _predictor_source(backend, arch, forward_memory=False,
                            keep_own=False)
    lines = src.splitlines()
    checked = 0
    for i, line in enumerate(lines):
        m = _BIAS.search(line)
        if not m or not m.group(2).startswith("s"):
            continue
        sym = m.group(2)
        read = next((_OLDVALUE.search(x) for x in lines[i:i + 400]
                     if _OLDVALUE.search(x)
                     and _OLDVALUE.search(x).group(1) == sym), None)
        assert read is not None, f"no bias read from {sym}"
        addr = _resolved_address(lines[i:i + 400], read.group(2))
        assert addr is not None
        checked += 1
        # the store that follows addresses the same symbol; both must agree
        store = next((x for x in lines[i:i + 500] if f"{sym}[" in x and "] = " in x
                      and "oldvalue" not in x), None)
        assert store is not None, f"no store back to {sym}"
        shifts = set(re.findall(r"\+ (\d+)\)", addr))
        assert shifts, (
            f"the bias read from {sym} carries no slicing offset "
            f"({addr.strip()}); the store does")
    assert checked, "expected a shared-memory bias"


# ----------------------------------------------------------------------
# What a writer actually writes decides whether a tensor is sliced
# ----------------------------------------------------------------------

@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_partial_writes_accumulate_into_the_whole_image(backend, arch):
    """Successive partial writes, then a read of the union.

    `t = Q; t += F0; t += F1; O = t x M`, where every descriptor declares the
    whole of `t` --- that is what yateto emits --- but `_analyze` intersects
    the range down to what each operand supports, so the accumulations write
    half of it.  Judged on the declared boxes those look like one writer
    covering everything; kept in registers on that basis, the image left
    behind would hold only the last writer's rows, while the read that follows
    wants the union.

    Each accumulation writes the whole image: its own rows from the product,
    the others from the image the assignment left.  So no term goes out on its
    own; the numbers are `test_kernels`'s to check.
    """
    src = _generate("partial_writes_read_whole", backend, arch).get_kernel()
    writes, _ = _accesses(src, "s0")
    assert writes <= 1, (
        "the partial writes are staged out one by one; the chain should "
        "accumulate into the register image the assignment left")


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a"),
                                          ("oneapi", "pvc"), ("esimd", "pvc")])
def test_a_narrowing_accumulation_chain_is_stored_once(backend, arch):
    """`D = Q; D += F0; D += F1; D += F2`, each term over fewer rows.

    The shape of the ADER Taylor expansion into a global output.  Stored after
    every term and read back for the next one, it would take three global
    round trips per element.
    """
    gen = _generate("accumulate_narrowing_chain", backend, arch)
    writes, reads = _accesses(gen.get_kernel(), "glb_m0")
    # A store per register block the 20 rows span, each block's rows once:
    # one block at 32 lanes, two at the 16 Intel's SPMD lowering takes
    # (`Preferences.lanes_per_mult`) -- rows 0-15 from the chain's image,
    # 16-19 from the assignment's, which no term reaches.
    blocks = -(-20 // gen._num_threads)
    assert writes == blocks, f"stored {writes} times over {blocks} blocks"
    assert not reads, "the output is read back after it was stored"


# ----------------------------------------------------------------------
# A lead window may span more than one register block
# ----------------------------------------------------------------------

@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_accumulator_is_sized_for_every_block_it_spans(backend, arch):
    """The result array holds as many slots as the store walks.

    With 32 lanes, `D[20:35, 12] += ...` covers lanes 20..31 of one register
    block and lanes 0..2 of the next, so the accumulator needs two slots per
    remaining index.  `_analyze` works that out and the store walks both.
    Adding theta to a box that already carries it --- the bias image is staged
    in the tensor's own lead coordinates --- would size the array for one.  At
    order 4 that would not show: every window falls inside one block, and the
    double count cancels.

    The host interpreter does not enforce array bounds, so the emitted numbers
    do not give this away; the store's indices against the declared length do.
    """
    src = _generate("lead_window_spans_two_blocks", backend, arch).get_kernel()
    bad = _out_of_range_reads(src)
    assert not bad, f"store reads past its accumulator: {bad[:5]}"


@pytest.mark.parametrize("theta,blocks", [(0, 1), (4, 1), (20, 2), (30, 2)])
def test_accumulator_slot_count_follows_the_window(theta, blocks):
    """However the window falls, the array and the inner buffer agree.

    The inner buffer is sized from the range `_analyze` computed, the result
    array from the box; they describe the same thing and have to agree.
    Sweeping theta pins both the straddling case and the one-block case, where
    a double count would cancel.
    """
    module = _load("lead_window_spans_two_blocks")
    descrs = module.descr_list()
    # move the window without rebuilding the case
    dest = descrs[-1].dest
    dest.offset[0] = theta
    for op in descrs[-1].ops:
        if getattr(op, "offset", None) and len(op.offset) == 3:
            op.offset[0] = theta

    ctx = Context(arch="sm_86", backend="cuda", fp_type=Datatype.F32)
    gen = Generator(descrs, ctx)
    gen.generate()
    src = gen.get_kernel()

    sizes = {m.group(1): int(m.group(2))
             for m in (re.search(r"float (i?r\d+)\[(\d+)\]", l)
                       for l in src.splitlines()) if m}
    inner = {k: v for k, v in sizes.items() if k.startswith("ir")}
    assert inner, "expected an inner accumulation buffer"
    for name, size in inner.items():
        outer = sizes.get(name[1:])
        assert outer == size, (
            f"{name[1:]} holds {outer} slots but {name} holds {size}; "
            f"the store walks {size // blocks} indices over {blocks} block(s)")
    assert not _out_of_range_reads(src)


# --------------------------------------------------------------------------- #
# Tensor.data is an ndarray of the tensor's shape
# --------------------------------------------------------------------------- #

def test_a_scalar_operand_reaches_the_kernel():
    """`alpha != 1` builds a synthetic `SCALAR` tensor to carry the constant.

    Its `data` is read back through `value()`, which indexes by coordinate
    tuple -- `()` for a rank-0 tensor.  A list answers that with a TypeError,
    and a membership test such as `realindex in self.data` in front of it
    would hide that: on a list it tests the *elements* and never matches a
    coordinate, so every lookup would fall through to `None`.
    """
    import numpy as np

    from tensorforge.common.matrix.tensor import Tensor
    from tensorforge.common.basic_types import Addressing

    scalar = Tensor([], Addressing.SCALAR, data=np.array(13.0))
    assert scalar.value(()) == pytest.approx(13.0)

    source = _generate("csa_alpha").get_kernel()
    assert "13" in source, "the constant never reached the generated kernel"


@pytest.mark.parametrize("data,why", [
    ([13.0], "a list cannot be indexed by a coordinate tuple"),
    (13.0, "a bare float has no shape"),
])
def test_data_that_is_not_an_array_is_rejected_at_construction(data, why):
    """Checked, not coerced.

    An `np.asarray` in the constructor would accept these and leave the caller
    unfixed, giving the requirement two homes.  The error names the tensor,
    so the caller is findable from the message alone.
    """
    from tensorforge.common.matrix.tensor import Tensor
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.exceptions import GenerationError

    with pytest.raises(GenerationError, match="must be an ndarray"):
        Tensor([], Addressing.SCALAR, data=data)


def test_data_of_the_wrong_shape_is_rejected_at_construction():
    """`np.array([alpha])` is shape `(1,)`; the tensor is `()`.  Close enough
    to pass an `isinstance`, and wrong at every index."""
    import numpy as np

    from tensorforge.common.matrix.tensor import Tensor
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.exceptions import GenerationError

    with pytest.raises(GenerationError, match="has shape"):
        Tensor([], Addressing.SCALAR, data=np.array([13.0]))


# ----------------------------------------------------------------------
# An index no operand carries is a broadcast, not a missing index
# ----------------------------------------------------------------------

_REG_DECL_ANY = re.compile(r"float (i?r\d+)\[(\d+)\]")
_FOR_DECL = re.compile(r"for \(int32_t (\w+) = (-?\d+); \w+ < (-?\d+);")
_INT_ASSIGN = re.compile(r"int32_t (\w+) = (.+);$")
_REG_ACCESS = re.compile(r"\b(i?r\d+)\[(\w+)\]")


def _register_bounds(src):
    """(too short, over-allocated) for every register array in a kernel.

    Names in the generated code are unique, so the loop ranges and the
    `int32_t` assignments can be collected once and every access resolved
    against them.  This catches what the numeric oracle cannot: the host
    interpreter keeps registers in an unbounded dict, so a short array reads
    and writes past its end and still gets the right answer, while on a GPU
    `float r5[1]` is one register and index 2 is whatever follows it.
    """
    lines = src.splitlines()
    sizes, ranges, env = {}, {}, {}
    for line in lines:
        t = line.strip()
        m = _REG_DECL_ANY.search(t)
        if m:
            sizes[m.group(1)] = int(m.group(2))
        m = _FOR_DECL.search(t)
        if m:
            ranges[m.group(1)] = (int(m.group(2)), int(m.group(3)) - 1)
            continue
        m = _INT_ASSIGN.match(t)
        if m:
            env[m.group(1)] = m.group(2)

    def expand(expr):
        for _ in range(16):
            new = re.sub(r"\b(v\w+)\b",
                         lambda mm: f"({env[mm.group(1)]})"
                         if mm.group(1) in env else mm.group(1), expr)
            if new == expr:
                return new
            expr = new
        return expr

    used = {}
    for line in lines:
        if _REG_DECL_ANY.search(line):
            continue                       # `float r0[1]{};` is not an access
        for m in _REG_ACCESS.finditer(line):
            name, idx = m.group(1), m.group(2)
            if name not in sizes:
                continue
            expr = re.sub(r"\(threadIdx\.x % \d+\)", "0", expand(idx))
            expr = re.sub(r"threadIdx\.x", "0", expr)
            loop_vars = [v for v in set(re.findall(r"\b(v\w+)\b", expr))
                         if v in ranges]
            if len(loop_vars) > 6:
                continue
            for combo in itertools.product(
                    *[range(ranges[v][0], ranges[v][1] + 1) for v in loop_vars]):
                try:
                    val = eval(expr, {"__builtins__": {}},
                               dict(zip(loop_vars, combo)))
                except Exception:
                    break
                if isinstance(val, int):
                    used[name] = max(used.get(name, -1), val)
    short = [(n, used[n] + 1, sizes[n]) for n in used if used[n] >= sizes[n]]
    over = [(n, used[n] + 1, sizes[n]) for n in used if used[n] + 1 < sizes[n]]
    return short, over


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_broadcast_covers_the_destination(backend, arch):
    """An index no operand carries still has to be iterated.

    `t4[32x3] = t2[32]` has one operand targeting `[0]`, so nothing in the
    operation mentions index 1.  Taking the rank from the operands alone would
    lose the index: the loop nest would run over `n0` and write one slot per
    lead block where three are needed.  The destination decides how many
    indices are written; an operand that lacks one is read at the same address
    for every value of it, which is the broadcast.
    """
    src = _generate("broadcast_then_accumulate", backend, arch).get_kernel()
    ranges = re.findall(r"//\s*(\[\(.*?\)\]) \[", src)
    assert ranges, "no compute ranges in the generated source"
    # exactly one operation here has a rank-1 destination (`t2 = A`); every
    # other writes the rank-2 `t4` or `O`.  A second rank-1 one would be the
    # broadcast's index going missing.
    rank1 = [r for r in ranges if "), (" not in r]
    assert len(rank1) == 1, (
        f"{len(rank1)} operations cover one index where only `t2 = A` should: "
        f"{ranges}")


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_register_arrays_match_what_is_written(backend, arch):
    """...and the arrays are sized for it.

    Sized from the rank-1 image left behind --- what it reads, not what it
    writes --- the accumulation onto the broadcast would come out with one slot
    where the store walks three.  One array too short, one too long.
    """
    src = _generate("broadcast_then_accumulate", backend, arch).get_kernel()
    short, over = _register_bounds(src)
    assert not short, f"register array(s) too short: {short}"
    assert not over, f"register array(s) over-allocated: {over}"


def test_broadcast_accumulation_is_refused_rather_than_miscompiled():
    """`add` as a list is accepted, and rejected when it cannot be honored.

    yateto states `add` as a bool today; the array form is meant to say which
    of the destination's indices the tensor being added carries.  `prev` here
    is the destination read back, at the destination's full rank, so there is
    nothing to index it with along an index it does not have.  Say so instead
    of reading somewhere else.
    """
    from tensorforge.common.exceptions import GenerationError

    module = _load("broadcast_then_accumulate")
    ctx = Context(arch="sm_86", backend="cuda", fp_type=Datatype.F32)

    agrees = module.descr_list()
    next(d for d in agrees if d.add).add_dims = [0, 1]
    Generator(agrees, ctx).generate()      # same as the bool, so it builds

    partial = module.descr_list()
    next(d for d in partial if d.add).add_dims = [0]
    with pytest.raises(GenerationError, match="broadcast accumulation"):
        Generator(partial, ctx).generate()


# ----------------------------------------------------------------------
# A pointwise operation reads and writes a slice where the slice is
# ----------------------------------------------------------------------

def _kernel_names(src):
    """Alias -> kernel parameter name, from the kernel's metadata line."""
    meta = json.loads(re.search(r"tensorforge-meta: (.*)", src).group(1))
    return {op["alias"]: op["name"] for op in meta["operands"]}


def _run_wave(gen, seed):
    """The kernel's memory after one wave, and the inputs it started from."""
    lanes, _ = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(gen.get_kernel(), lanes, seed=seed,
                                    globals_only=True)
    return mem, kernel_eval.Slot(seed)


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_elementwise_reads_a_slice_at_its_offset(backend, arch):
    """`max(IA[:, 17:], I[:, 17:])` reads columns 17 and 18, not 0 and 1.

    Indexing the operands by their box alone would drop the slicing offset,
    and SeisSol's damage `accumulateIntegrals` would take the maximum of two
    columns the sum before it has just overwritten.  The multilinear store
    back applies the offset, so the wrong values would land in the right
    columns and nothing else would change.
    """
    case = _load("sliced_max")
    gen = _generate("sliced_max", backend, arch)
    names = _kernel_names(gen.get_kernel())
    ia, i = names["IA"], names["I"]
    mem, before = _run_wave(gen, seed=7)
    wrong = []
    for c in range(case.N):
        for r in range(case.M):
            idx = r + case.M * c
            a, b = before.read(ia, idx), before.read(i, idx)
            want = a + b if c < case.CUT else max(a, b)
            got = mem.get((ia, idx))
            if got is None or apart(got, want) > 1e-9:
                wrong.append((r, c))
    assert not wrong, (f"{len(wrong)} entries of IA are wrong, first "
                       f"{wrong[:4]}")


@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_reduction_reads_a_slice_at_its_offset(backend, arch):
    """`D[r] = sum(A[r, 17:19])` sums columns 17 and 18.

    A `ReductionInstruction` that dropped the offset the same way would read
    columns 0 and 1.
    """
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.common.operation import AddOperator
    from tensorforge.generators.descriptions import ReductionDescr

    def tensor(shape, alias):
        return Tensor(list(shape), Addressing.STRIDED,
                      BoundingBox([0] * len(shape), list(shape)),
                      alias=alias, datatype=Datatype.F32)

    a, d = tensor([64, 19], "A"), tensor([64], "D")
    descr = ReductionDescr(
        SubTensor(d), SubTensor(a, BoundingBox([0, 0], [64, 2]), [0, 17]),
        [1], AddOperator())
    gen = Generator([descr], Context(arch=arch, backend=backend,
                                     fp_type=Datatype.F32))
    gen.generate()
    names = _kernel_names(gen.get_kernel())
    mem, before = _run_wave(gen, seed=7)
    wrong = []
    for r in range(64):
        got = mem.get((names["D"], r))
        want = (before.read(names["A"], r + 64 * 17)
                + before.read(names["A"], r + 64 * 18))
        if got is None or apart(got, want) > 1e-9:
            wrong.append(r)
    assert not wrong, f"rows {wrong[:8]} summed the wrong columns"


# ----------------------------------------------------------------------
# A term of scalars alone accumulates the empty product
# ----------------------------------------------------------------------

@pytest.mark.parametrize("backend,arch", [("cuda", "sm_86"), ("hip", "gfx90a")])
def test_a_term_of_scalars_alone_is_their_product(backend, arch):
    """`O[i] += 3 * 2` adds 6 to every entry, not 0.

    Every operand of the term is a scalar, so none is left to accumulate and
    the accumulator is never written.  An epilogue that read it anyway would
    scale its zero, which in SeisSol's damage step turns `1 - B` into `-B`.
    """
    case = _load("scalar_broadcast")
    gen = _generate("scalar_broadcast", backend, arch)
    names = _kernel_names(gen.get_kernel())
    out, b = names["O"], names["B"]
    mem, before = _run_wave(gen, seed=11)
    wrong = []
    for r in range(case.M):
        want = before.read(b, r) + case.A * case.B
        got = mem.get((out, r))
        if got is None or apart(got, want) > 1e-6 * max(1.0, abs(want)):
            wrong.append((r, got, want))
    assert not wrong, f"{len(wrong)} entries of O are wrong, first {wrong[:3]}"


# ----------------------------------------------------------------------
# A contraction window past the first block of lanes
# ----------------------------------------------------------------------

def _one_lane_window(backend, arch):
    """`C = A[0:1, 1:3] B[1:3, :]`: one row, so one lane a multiplication,
    and a contraction window from depth 1 -- the last product of SeisSol's
    time derivative taken on its own (`kDivMT(k) x dQ(k)` at the highest `k`,
    `tools/bench/suites/seissolsplit.py`).  At one lane every row is a block,
    so the window starts past the first one.

    Built here rather than kept as a case: under ESIMD its staging copy into
    shared memory is spelled as a cast of an SLM offset (`test_esimd_slm`),
    a defect of its own that the case corpus would carry as a standing red.
    """
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr
    rows, cols, lo, hi = 1, 9, 1, 3
    a = Tensor([rows, 4], Addressing.NONE, BoundingBox([0, lo], [rows, hi]),
               alias="A", datatype=Datatype.F32)
    b = Tensor([4, cols], Addressing.STRIDED, BoundingBox([lo, 0], [hi, cols]),
               alias="B", datatype=Datatype.F32)
    c = Tensor([rows, cols], Addressing.STRIDED,
               BoundingBox([0, 0], [rows, cols]), alias="C",
               datatype=Datatype.F32)
    gen = Generator([GemmDescr(False, False, SubTensor(a), SubTensor(b),
                               SubTensor(c), alpha=1.0, beta=0.0)],
                    Context(arch=arch, backend=backend, fp_type=Datatype.F32))
    gen.generate()
    return gen, rows, cols, lo, hi


@pytest.mark.parametrize("backend,arch", [("hip", "gfx90a"), ("hip", "gfx942"),
                                          ("hip", "gfx1150"), ("cuda", "sm_86")])
def test_a_window_past_the_first_block_pairs_each_step_with_its_row(backend,
                                                                     arch):
    """The one-lane product (`_one_lane_window`), on the host against the
    product of its inputs.

    On AMD the DPP chain read `B`'s register image from the block holding the
    first step and counted that block a second time through `kx`, pairing
    `A[0, k]` with `B[k + 1, :]` -- the derivative split into its products
    was 0.9 to 15 % off on MI210 at every order.  The whole block runs
    (`block=True`): `A` is copied into shared memory by every thread its
    share.
    """
    gen, rows, cols, lo, hi = _one_lane_window(backend, arch)
    assert gen.lanes.num_threads == 1
    names = _kernel_names(gen.get_kernel())
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(gen.get_kernel(), lanes, seed=5,
                                    globals_only=True, mults=mults,
                                    block=True)
    before = kernel_eval.Slot(5)
    depth = hi - lo
    wrong = []
    for j in range(cols):
        for i in range(rows):
            want = sum(before.read(names["A"], i + k * rows)
                       * before.read(names["B"], k + j * depth)
                       for k in range(depth))
            got = mem.get((names["C"], i + j * rows))
            if got is None or apart(got, want) > 1e-6 * max(1.0, abs(want)):
                wrong.append((i, j, got, want))
    assert not wrong, f"{len(wrong)} entries of C are wrong, first {wrong[:3]}"


@pytest.mark.parametrize("shape", ["one lane", "tc_window_past_block"])
@pytest.mark.parametrize("arch", ["gfx90a", "gfx942", "gfx1150"])
def test_the_matrix_paths_count_from_the_block_holding_the_first_step(
        monkeypatch, shape, arch):
    """`MatmulOperands.kx` is where the window's first step lies in the block
    `B` is read from, not the step: every path reads `B` a block at a time
    from that block (`unwindK`) and the lead operand `kx` steps later.  The
    two agree while the window starts in the first block; these start in the
    second -- one lane from depth 1, eight lanes from depth 9 -- which the
    host cannot run through the DPP and MFMA intrinsics.  The GPU runs of
    `tc_window_past_block` can (`test_kernels`)."""
    from tensorforge.backend.instructions.compute.primitives import amd
    seen = []
    real = amd.matmul

    def spy(writer, ops, ctx, span):
        seen.append((ops.kx, ops.threads * ops.lead_width))
        return real(writer, ops, ctx, span)
    monkeypatch.setattr(amd, "matmul", spy)
    if shape == "one lane":
        lo = _one_lane_window("hip", arch)[3]
    else:
        lo = _load(shape).LO
        _generate(shape, "hip", arch)
    assert seen, "no matrix path was asked"
    assert all(kx == lo % span for kx, span in seen), seen

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The lane as a value of the batch loop (`Options.sycl_lane_anchor`).

Under DPC++'s SPMD lowering the lane is `item.get_local_id(2)`, the same in
every trip of the batch loop, and IGC's first attempt computes everything it
decides -- guards, index sums, selects, 64-bit addresses of the
batch-constant operators -- ahead of the loop and holds it through it.  The
anchor spells it inside the loop as `item.get_local_id(2) + (size_t)(b >> 63)`
with `b` the loop's index: zero for every element, invariant no longer.

What a wrong answer would come from:

* the anchor where the index is not in scope, or on the wrong loop's index;
* a lane left bare inside the loop -- the macro layer writes some of its
  spellings as text (`_linear_idx`, `Symbol`'s clamped reads), which the IR
  never sees;
* the anchor in the IR, where the passes that read the lane would no longer
  find it (`block_reads._lane_offset`: the sub-group runs);
* a shift that is not zero for every element;
* nothing left in the loop to anchor: a pass took ahead of the loop what the
  lane decides, or had the loop read it from there -- the numbers stay right,
  and the anchor is without effect;
* anything at all where it was not asked for: off by default, on DPC++'s SPMD
  lowering alone, never under `sycl_dpas`.

`tools/igc_listing.py`, which reads what IGC made of a kernel, is checked as
well.  The fast checks come first, SeisSol's kernels last.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import warnings
from pathlib import Path

import pytest

from tensorforge import toolchain
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype

ROOT = Path(__file__).resolve().parent.parent

LANE = 'item.get_local_id(2)'
HEAD = re.compile(r'for \(size_t (v\d+_batchId\d+) = ')
ANCHORED = re.compile(r'\(item\.get_local_id\(2\) \+ \(size_t\)\(('
                      r'v\d+_batchId\d+) >> 63\)\)')


@pytest.fixture(autouse=True)
def _no_ocloc(monkeypatch):
    """No `ocloc` to ask, as in `test_sycl_dpas`: what the generator writes
    does not depend on the test machine's IGC."""
    monkeypatch.setattr(toolchain, 'intel_dpas_tf32', lambda *a, **k: None)


def _ctx(backend='oneapi', arch='pvc', dtype=Datatype.F32, **options):
    from tensorforge.common.context import Context, Options
    return Context(arch=arch, backend=backend, fp_type=dtype,
                   options=Options(**options))


#: How a kernel is told which elements to leave out (`Generator`'s `attrs`):
#: not at all, which is how SeisSol asks for nearly every kernel; by a mask
#: that may be null, for a caller without attributes; by one that is there.
#: With a mask the loop's body is a branch, without one the loop's own.
MASKS = {'no mask': {}, 'a mask that may be null': None,
         'a mask': {'flags': True}}


def _kernel(descrs, ctx, attrs=None):
    from tensorforge.generators.generator import Generator
    gen = Generator(descrs, ctx, attrs=attrs)
    with contextlib.redirect_stdout(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen.get_kernel()


def _case(name):
    path = ROOT / 'tests' / 'cases' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'anchor_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod.descr_list()


def _seissol(system, kernel, order=6, precision='s'):
    import seissol_suite as fx
    spec = importlib.util.spec_from_file_location(
        'anchor_corpus_check', ROOT / 'tools' / 'host' / 'corpus_check.py')
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    description = fx.description(system, f'{system}-o{order}-{precision}',
                                 kernel)
    dtype = Datatype.F64 if precision == 'd' else Datatype.F32
    return host.Kernel(description, dtype, 'pvc').descrs()


def _neighbor_flux_ext():
    """The kernel the anchor was measured on first: viscoelastic order 6,
    `neighborFluxExt[0]`, whose seven sub-group runs moved IGC's first
    attempt under its retry threshold."""
    return _seissol('viscoelastic-linearckanelastic', 'gpu_neighborFluxExt[0]')


def _plain(text):
    """The text with the kernel's name and the options line out of it: both
    say which options a kernel was built with, which is not the question."""
    text = re.sub(r'kernel_[0-9a-f]{16}', 'kernel_HASH', text)
    text = re.sub(r'// options:[^\n]*', '// options: X', text)
    return re.sub(r'tensorforge-meta: [^\n]*', 'tensorforge-meta: X', text)


def _lanes(text):
    """Per spelling of the lane: the batch loop it is inside (None outside
    every one) and the loop index it is anchored on (None for a bare one),
    from the text and its braces, outside comments."""
    found, stack, depth = [], [], 0
    for line in text.split('\n'):
        code = line.split('//')[0]
        inside = stack[-1][0] if stack else None
        for m in ANCHORED.finditer(code):
            found.append((inside, m.group(1)))
        found.extend((inside, None)
                     for _ in range(ANCHORED.sub('', code).count(LANE)))
        head = HEAD.search(code)
        for c in code:
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                while stack and depth < stack[-1][1]:
                    stack.pop()
        if head:
            stack.append((head.group(1), depth))
    return found


_MADE = re.compile(r'^\s*(?:const )?[\w:]+(?:<[^;=]*>)? (\w+) = (.*);')
_NAME = re.compile(r'\bv\d+\w*')


def _held(text):
    """The values made from the lane ahead of a batch loop and read in it,
    from the text and its braces: what a trip takes from ahead of the loop
    and the kernel holds through all of them."""
    made, held, stack, depth = set(), set(), [], 0
    for line in text.split('\n'):
        code = line.split('//')[0]
        if stack:
            held.update(made.intersection(_NAME.findall(code)))
        elif m := _MADE.match(code):
            if LANE in m.group(2) or made.intersection(
                    _NAME.findall(m.group(2))):
                made.add(m.group(1))
        head = HEAD.search(code)
        for c in code:
            depth += (c == '{') - (c == '}')
            while stack and depth < stack[-1]:
                stack.pop()
        if head:
            stack.append(depth)
    return sorted(held)


# --------------------------------------------------------------------------
# The writer and the comment split
# --------------------------------------------------------------------------

def test_the_writer_rewrites_inside_and_only_inside():
    """Lines and block heads alike: a head waits for the block's first line
    (`Writer.speculate`) and is rewritten as it is set aside; a block that
    stays empty is left out, head and all, as without a rewrite."""
    w = Writer()
    w('a x;')
    with w.rewriting(lambda line: line.replace('x', 'y')):
        with w.If('x'):
            w('b x;')
        with w.If('x'):
            pass
        w('d x;')
    w('e x;')
    assert w.get_src() == 'a x;\nif (y) {\n  b y;\n}\nd y;\ne x;\n'


def test_the_writer_without_a_rewrite_writes_what_it_is_given():
    w = Writer()
    text = 'float v = item.get_local_id(2); // item.get_local_id(2)'
    w(text)
    assert w.get_src() == text + '\n'


@pytest.mark.parametrize('line,split', [
    ('a = b;', ('a = b;', '')),
    ('a = b; // c', ('a = b; ', '// c')),
    ('s = "//"; // c', ('s = "//"; ', '// c')),
    ("c = '/'; // d", ("c = '/'; ", '// d')),
    ('s = "\\"//"; x', ('s = "\\"//"; x', '')),
])
def test_a_comment_is_split_off_outside_literals(line, split):
    """The anchor leaves comments alone, and a `//` inside a literal is
    none."""
    from tensorforge.backend.pir.emit import _split_line_comment
    assert _split_line_comment(line) == split


# --------------------------------------------------------------------------
# tools/igc_listing.py
# --------------------------------------------------------------------------

_LISTING = """\
//.kernel _ZTS32kernel_kernel_0123456789abcdef_k
//.thread_config numGRF=256, numAcc=8
//.instCount 9
//.spill size 512
//.spill GRF est. ref count 12
        mov (16|M0)              r10.0<1>:f    0.0:f
_0_000:
(W)     mad (16|M0)              r20.0<1>:f    r10.0<1;0>:f      r30.0<1;0>:f      r40.0<1;0>:f
(W)     mad (16|M0)              r21.0<1>:f    r20.0<1;0>:f      r31.0<1;0>:f      r41.0<1;0>:f
(W)     mad (16|M0)              r22.0<1>:f    r21.0<1;0>:f      r32.0<1;0>:f      r42.0<1;0>:f
(W)     mad (16|M0)              r23.0<1>:f    r50.0<1;0>:f      r33.0<1;0>:f      r43.0<1;0>:f
(W)     send.dc0 (16|M0)         null     r0      r60:4   0x0  0x020F300A // wr:1h+4, rd:0; hword scratch block write x8 //  scratch space spill:  from offset[0x32]; ; $2
(f0.0)  goto.b (16|M0)                       _0_001            _0_000
_0_001:
        mov (16|M0)              r11.0<1>:f    r23.0<1;1,0>:f
"""


def _igc_listing():
    spec = importlib.util.spec_from_file_location(
        'anchor_igc_listing', ROOT / 'tools' / 'igc_listing.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_listing_reader():
    """Four `mad`s in the loop, two of them reading the previous one's
    result as their accumulator; the header's figures; the loop's one
    scratch write; a first attempt."""
    got = _igc_listing().stats(_LISTING, 'OCL_asm0_simd16_entry_0001.asm')
    assert got['kernel'] == '_ZTS32kernel_kernel_0123456789abcdef_k'
    assert (got['num_grf'], got['inst_count'], got['spill_size'],
            got['spill_refs']) == (256, 9, 512, 12)
    assert got['loop_found'] and got['loop_inst'] == 6
    assert (got['mad'], got['mad_chained'], got['chain_share']) == (4, 2, 0.5)
    assert (got['loop_spills'], got['loop_fills']) == (1, 0)
    assert got['retry'] is False


def test_the_listing_reader_tells_a_retry_and_no_chains():
    text = _LISTING.replace('r20.0<1;0>:f      r31', 'r51.0<1;0>:f      r31')
    text = text.replace('r21.0<1;0>:f      r32', 'r52.0<1;0>:f      r32')
    got = _igc_listing().stats(text, 'OCL_asm0_1_simd16_entry_0001.asm')
    assert got['retry'] is True
    assert (got['mad_chained'], got['chain_share']) == (0, 0.0)


_VISA = """\
.version 4.2
.kernel "_ZTS32kernel_kernel_0123456789abcdef_k"
.function "_main_0"
_main_0:
.decl V0032 v_type=G type=d num_elts=16 align=wordx32 alias=<%r0, 0>
.decl V0034 v_type=G type=uq num_elts=1 align=qword
.decl V0040 v_type=G type=f num_elts=16 align=wordx32
.decl V0041 v_type=G type=f num_elts=16 align=wordx32
.decl V0042 v_type=G type=d num_elts=16 align=wordx32 alias=<V0041, 0>
.decl V0043 v_type=G type=f num_elts=16 align=wordx32
.decl V0044 v_type=G type=d num_elts=16 align=wordx32 alias=<V0043, 0>
.decl P1 v_type=P num_elts=16
.input V0034 offset=288 size=8
    lsc_load.ugm (M1, 16)  V0040:d32  flat[V0034]:a64                            /// $1
    cmp.lt (M1, 16) P1 V0032(0,0)<1;1,0> 0x3:d                                   /// $2
    mov (M1, 16) V0042(0,0)<1> V0032(0,0)<1;1,0>                                 /// $3
    (!P1) goto (M1, 16) _0_001                                                   /// $4
    mad (M1, 16) V0040(0,0)<1> V0040(0,0)<1;1,0> V0041(0,0)<1;1,0> V0043(0,0)<1;1,0> /// $5
_0_001:
    lsc_store.ugm (M1, 16)  flat[V0034]:a64  V0040:d32                           /// $6
    ret (M1, 1)                                                                  /// $7
"""


def test_the_registers_nothing_writes():
    """What the `mad` adds is read and never written.  What the load hands
    back is, a register written under another name, and an argument; a
    register of the hardware's is no variable of the kernel's."""
    unwritten = _igc_listing().unwritten
    assert unwritten(_VISA) == ['V0043']
    mended = _VISA.replace(
        '    (!P1) goto', '    mov (M1, 16) V0044(0,0)<1> 0x0:d\n    (!P1) goto')
    assert mended != _VISA and unwritten(mended) == []
    # The data of a store, an address and a predicate are read as well.
    assert unwritten(_without(mended, 1, 5)) == ['V0040']
    assert unwritten(_without(mended, 2)) == ['P1']
    assert unwritten(mended.replace('.input V0034 offset=288 size=8\n', '')
                     ) == ['V0034']


def _without(visa, *steps):
    """`visa` less the instructions of these numbers."""
    ends = tuple(f'/// ${step}' for step in steps)
    return '\n'.join(l for l in visa.split('\n') if not l.endswith(ends))


def test_a_branch_that_decides_nothing_reads_no_predicate():
    """IGC leaves branches behind whose arms are both empty, on a predicate
    nothing writes.  Where an arm holds an instruction the lanes differ by the
    predicate."""
    unwritten = _igc_listing().unwritten
    visa = _without(_VISA.replace('V0043(', 'V0041('), 2)
    assert unwritten(visa) == ['P1']
    assert unwritten(_without(visa, 5)) == []
    # As it writes them: the way ahead jumps, the other falls through.
    arms = ('_0_002:\n    goto (M1, 1) _0_003    /// $8\n_0_001:\n'
            '_0_003:\n')
    both = _without(visa, 5).replace('_0_001:\n', arms)
    assert '_0_003' in both and unwritten(both) == []
    one = visa.replace('_0_001:\n', arms)
    assert '_0_003' in one and unwritten(one) == ['P1']
    # What some lanes jump over is in the arm of the others.
    inner = visa.replace('.decl P1 ', '.decl P2 v_type=P num_elts=16\n.decl P1 ')
    inner = inner.replace('    (!P1) goto', '    setp (M1_NM, 16) P2 0x5:ud    /// $8\n'
                          '    (!P1) goto')
    inner = inner.replace('    mad (', '    (P2) goto (M1, 16) _0_001    /// $9\n'
                          '    mad (')
    assert inner.count('P2') == 3 and unwritten(inner) == ['P1']
    # A loop with nothing in it comes to an end here as well.
    assert unwritten(both.replace('goto (M1, 1) _0_003', 'goto (M1, 1) _0_002')
                     ) == ['P1']


def test_a_dump_with_a_register_nothing_writes_fails_the_check(tmp_path,
                                                               capsys):
    main = _igc_listing().main
    listing = tmp_path / 'OCL_asm0_simd16_entry_0001.asm'
    listing.write_text(_LISTING)
    visa = listing.with_suffix('.visaasm')
    # No vISA text beside the listing: nothing says the kernel is whole.
    assert main([str(tmp_path)]) == 0 and main(['--check', str(tmp_path)]) == 1
    assert capsys.readouterr().out.count('"unwritten": null') == 2
    visa.write_text(_VISA)
    assert main(['--check', str(tmp_path)]) == 1
    assert '"unwritten": ["V0043"]' in capsys.readouterr().out
    visa.write_text(_VISA.replace('V0043(', 'V0041('))
    assert main(['--check', str(tmp_path)]) == 0
    assert capsys.readouterr().out == ''
    assert main([str(tmp_path)]) == 0
    assert '"unwritten": []' in capsys.readouterr().out


# --------------------------------------------------------------------------
# The anchor on a small case: off by default, what it writes
# --------------------------------------------------------------------------

def test_off_by_default(monkeypatch):
    monkeypatch.delenv('TF_SYCL_LANE_ANCHOR', raising=False)
    ctx = _ctx()
    assert ctx.get_user_options().sycl_lane_anchor is False
    src = _kernel(_case('local_flux'), ctx)
    assert LANE in src and not ANCHORED.search(src)


def test_the_anchor_is_zero_for_every_element():
    """The index shifted down by 63 bits, as a `size_t`: the batch index is
    a `size_t` below 2^63, so the term is zero and the lane's value is the
    lane's."""
    src = _kernel(_case('local_flux'), _ctx(sycl_lane_anchor=True))
    terms = re.findall(r'item\.get_local_id\(2\) \+ ([^;\]]*?>> \d+\)\))', src)
    assert terms and all(
        re.fullmatch(r'\(size_t\)\(v\d+_batchId\d+ >> 63\)\)', t)
        for t in terms), terms
    head = HEAD.search(src)
    assert head and f'size_t {head.group(1)} = ' in src


def test_only_the_lane_changes():
    """The anchored text is the plain one once the anchor is taken out."""
    plain = _kernel(_case('local_flux'), _ctx())
    anchored = _kernel(_case('local_flux'), _ctx(sycl_lane_anchor=True))
    assert anchored != plain
    assert _plain(ANCHORED.sub(LANE, anchored)) == _plain(plain)


def test_an_anchored_kernel_parses():
    """With the index in scope wherever it is named."""
    from harness import syntax
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    src = _kernel(_case('local_flux'), _ctx(sycl_lane_anchor=True))
    result = syntax.check_source(src, shim=syntax.SYCL_SHIM)
    assert result.ok, result.errors()


# --------------------------------------------------------------------------
# What the lane decides stays in the loop that is to spell it
# --------------------------------------------------------------------------

def _loop_body(anchor, ahead=False):
    """A batch loop whose body stores at a place the lane decides and at one
    it does not, `ahead` of it the lane's place computed once already: the
    body as the passes get it."""
    from tensorforge.backend.pir.build import IRBuilder
    from tensorforge.backend.pir.core import INDEX, SIZE, MemSpace, Uniformity
    from tensorforge.backend.pir.passes import flatten_scopes
    b = IRBuilder(fptype=Datatype.F32)
    out = b.alloc(Datatype.F32, (4096,), MemSpace.GLOBAL, hint='out')
    count = b.extern_value('numElements0', SIZE)

    def place():
        return b.op('add', INDEX, b.op('mul', INDEX, b.thread_id('x'), 5), 3)
    if ahead:
        with b.AnonymousScope():
            b.store(out, b.const(0.0), place())
    with b.for_('start', count, 'stride', hint='batchId0', index_type=SIZE,
                uniform=Uniformity.MULT, lane_anchor=anchor) as loop:
        b.store(out, b.const(1.0), b.op('add', SIZE, place(), loop.induction))
        b.store(out, b.const(2.0), b.op('add', SIZE,
                                        b.op('mul', SIZE, count, 7),
                                        loop.induction))
    return flatten_scopes(b.finish())


def _split(body):
    """What is computed ahead of the loop and what in it: the operations, a
    call by what it calls (`thread_idx_x`, the lane)."""
    from tensorforge.backend.pir.core import Op
    at = next(i for i, s in enumerate(body) if s.op == Op.FOR)
    return tuple([s.attr('callee') or s.op for s in part]
                 for part in (body[:at], body[at].regions[0].body))


def test_the_code_motion_leaves_the_lane_in_an_anchored_loop():
    """What the lanes agree on goes ahead of the loop as ever."""
    from tensorforge.backend.pir.passes import licm
    ahead, inside = _split(licm(_loop_body(anchor=True)))
    assert 'thread_idx_x' not in ahead and ahead.count('mul') == 1
    assert inside.count('thread_idx_x') == 1 and inside.count('mul') == 1
    ahead, inside = _split(licm(_loop_body(anchor=False)))
    assert 'thread_idx_x' in ahead and ahead.count('mul') == 2
    assert 'thread_idx_x' not in inside and 'mul' not in inside


def test_an_anchored_loop_reads_no_place_of_the_lane_from_ahead_of_it():
    """The same place computed ahead of the loop is another value for it:
    merged, the loop would have none of its own left to anchor."""
    from tensorforge.backend.pir.passes import cse
    _, inside = _split(cse(cse(_loop_body(anchor=True, ahead=True))))
    assert inside.count('thread_idx_x') == 1 and inside.count('mul') == 2
    _, inside = _split(cse(cse(_loop_body(anchor=False, ahead=True))))
    assert 'thread_idx_x' not in inside and inside.count('mul') == 1


@pytest.mark.parametrize('deep', [False, True])
def test_a_place_of_the_lane_is_hidden_from_the_anchored_loop_alone(deep):
    """However far ahead of it the place was computed, and from the loops in
    it as well.  Those behind the place it forms read that one, and what is
    behind it the one from ahead of it."""
    from tensorforge.backend.pir.build import IRBuilder
    from tensorforge.backend.pir.core import (INDEX, SIZE, MemSpace, Op,
                                              Uniformity, walk_stmts)
    from tensorforge.backend.pir.passes import cse, flatten_scopes
    b = IRBuilder(fptype=Datatype.F32)
    out = b.alloc(Datatype.F32, (4096,), MemSpace.GLOBAL, hint='out')
    count = b.extern_value('numElements0', SIZE)

    def store(value):
        with b.AnonymousScope():
            b.store(out, b.const(value),
                    b.op('mul', INDEX, b.thread_id('x'), 5))
    store(0.0)
    with b.for_(0, 4) if deep else contextlib.nullcontext():
        with b.for_('start', count, 'stride', hint='batchId0',
                    index_type=SIZE, uniform=Uniformity.MULT,
                    lane_anchor=True):
            with b.for_(0, 4):
                store(1.0)
            store(2.0)
            with b.for_(0, 4):
                store(3.0)
    store(4.0)
    body = cse(flatten_scopes(b.finish()))
    loops = [s.regions[0].body for s in walk_stmts(body) if s.op == Op.FOR]
    assert [[s.op for s in walk_stmts(part)].count('mul')
            for part in (body, *loops[-3:])] == [3, 2, 1, 0]


# --------------------------------------------------------------------------
# Where it does not go
# --------------------------------------------------------------------------

@pytest.mark.parametrize('backend,arch', [('cuda', 'sm_86'),
                                          ('hip', 'gfx90a'),
                                          ('esimd', 'pvc'),
                                          ('acpp', 'pvc')])
def test_other_lowerings_are_not_touched(backend, arch):
    """The explicit vector holds every lane in one work-item, and
    AdaptiveCpp's lowering of the same device was not measured."""
    plain = _kernel(_case('local_flux'), _ctx(backend, arch))
    asked = _kernel(_case('local_flux'),
                    _ctx(backend, arch, sycl_lane_anchor=True))
    assert _plain(asked) == _plain(plain)


def test_not_under_dpas():
    """The DPAS tiles have an anchor of their own, and the exchange reads
    the lane through the whole body: anchored, the order-6
    `neighborFluxExt[0]` spilled 11456 B where it spills 6464 B."""
    from tensorforge.backend.instructions.compute.primitives import \
        intel_spmd
    plain = _kernel(_case('local_flux'), _ctx(lanes_per_mult=16,
                                              sycl_dpas=True))
    asked = _kernel(_case('local_flux'), _ctx(lanes_per_mult=16,
                                              sycl_dpas=True,
                                              sycl_lane_anchor=True))
    assert f'{intel_spmd.DPAS}(' in plain
    assert _plain(asked) == _plain(plain)


# --------------------------------------------------------------------------
# SeisSol's kernels: every lane, the text spellings, the runs
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    'descrs,attrs',
    [(lambda: _case('local_flux'), MASKS['no mask']),
     *((_neighbor_flux_ext, mask) for mask in MASKS.values())],
    ids=['local_flux-no mask', *(f'neighborFluxExt-{m}' for m in MASKS)])
def test_every_lane_in_a_batch_loop_is_anchored_on_its_index(descrs, attrs):
    """And no trip reads what the lane decides from ahead of the loop, where
    it is held through all of them.  Without the anchor it is: the body of a
    kernel without a mask is the loop's own, and what does not depend on the
    element is computed once."""
    src = _kernel(descrs(), _ctx(sycl_lane_anchor=True), attrs)
    lanes = _lanes(src)
    inside = [(loop, on) for loop, on in lanes if loop is not None]
    assert inside, 'no lane inside a batch loop to anchor'
    assert all(on == loop for loop, on in inside), inside
    assert all(on is None for loop, on in lanes if loop is None), lanes
    assert not _held(src)
    assert bool(_held(_kernel(descrs(), _ctx(), attrs))) == (attrs == {})


def test_the_lanes_the_macro_layer_wrote_as_text_are_anchored_too():
    """The order-6 viscoelastic `local` reads a three-element operand at a
    clamped lane (`Symbol`'s text, which the IR never sees) beside the lane
    the IR declares: both anchored."""
    src = _kernel(_seissol('viscoelastic-linearckanelastic', 'gpu_local'),
                  _ctx(sycl_lane_anchor=True))
    lanes = _lanes(src)
    text_lanes = [line for line in src.split('\n')
                  if ANCHORED.search(line) and '_lead = ' not in line]
    assert text_lanes, 'no lane written as text in the batch loop'
    assert all(on == loop for loop, on in lanes if loop is not None), lanes


def test_the_runs_are_read_as_before():
    """At the emission, not in the IR: `block_reads` finds the same lanes
    and makes the same sub-group runs."""
    plain = _kernel(_neighbor_flux_ext(), _ctx())
    anchored = _kernel(_neighbor_flux_ext(), _ctx(sycl_lane_anchor=True))
    runs = plain.count('tensorforge::subGroupRun<')
    assert runs > 0
    assert anchored.count('tensorforge::subGroupRun<') == runs

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Global transfers through AMD's buffer instructions (`pir.buffers`,
`Options.buffer_transfers`).

An access the engine takes names a resource over its binding and the engine
(`resource`, `engine='buffer'`), and its predicate becomes an offset past
the resource: a load under one is no select, a store under one no branch.
Which accesses: 4, 8 or 16 bytes a lane of 32- or 64-bit numbers, in global
memory, through a binding the wave holds alike, with whatever cache policy
they ask for, and an atomic add where the target's engine has one -- the
rest stays what it was, and with the switch off everything does.
"""

from __future__ import annotations

import contextlib
import io
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorforge.backend import atomics, pir
from tensorforge.backend.pir import (BOOL, INDEX, SIZE, BufferType, IRBuilder,
                                     MemSpace, Op, ScalarType)
from tensorforge.backend.pir.buffers import buffer_base, wave_level
from tensorforge.backend.pir.core import Uniformity, walk_stmts
from tensorforge.backend.pir.engines import (TRANSFER_ENGINES, Completion,
                                             ResourceType, kept_facts)
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval as ke

F32 = Datatype.F32
F64 = Datatype.F64

#: Every target with a table of its own, and the lanes of its waves.
TARGETS = {'gfx90a': 64, 'gfx942': 64, 'gfx950': 64, 'gfx1100': 32,
           'gfx1150': 32, 'gfx1201': 32, 'gfx1250': 32, 'gfx1251': 32}


def _context(backend='hip', arch='gfx942', **options):
    return Context(arch=arch, backend=backend, fp_type=F32,
                   options=Options(**options) if options else None)


class _Named:
    """A symbol: what the accesses through a binding are recorded against, or
    what an access names in place of its binding.  The pass reads only whether
    the kernel takes its numbers rather than its address.  A class and not a
    `SimpleNamespace`, as the passes keep symbols in sets."""
    stype = None
    datatype = F32

    def __init__(self, name, by_value=False):
        self.name = name
        self.obj = SimpleNamespace(passed_by_value=by_value)


def _binding(builder, name, index, extent=64, writable=False, by_value=False,
             space=MemSpace.GLOBAL, elem=F32):
    """`glb_<name>`: one batch element of the operand, its pointer computed
    from the element index -- declared, as `ptr_manip` declares it, with no
    level of its own."""
    return builder.decl_expr(
        f'const {elem.ctype()} *const glb_{name}',
        f'&{name}[{{0}} * {extent}]',
        BufferType(elem, (extent,), space, readonly=not writable),
        _Named(name, by_value), space=space, args=(index,),
        extern=f'glb_{name}')


def _body(level=Uniformity.MULT, **binding):
    """A guarded load, a wide load, a hinted load and a guarded store,
    through bindings computed from an element index of `level`."""
    b = IRBuilder(fptype=F32, context=_context())
    element = b.extern_value('batchId0', SIZE, uniform=level)
    src = _binding(b, 'm1', element, **binding)
    dst = _binding(b, 'm0', element, writable=True)
    lane = b.thread_id('x')
    guard = b.op('lt', BOOL, lane, 9, hint='g')
    value = b.load(src, lane, predicate=guard, hint='v')
    wide = b.load(src, b.op('mul', INDEX, lane, 4), type_=ScalarType(F32, 4),
                  align=16, hint='w')
    hinted = b.load(src, b.op('add', INDEX, lane, 32), nontemporal='cs',
                    hint='h')
    total = b.op('add', ScalarType(F32), value, hinted)
    b.store(dst, total, lane, predicate=guard)
    b.store(dst, wide, b.op('add', INDEX, lane, 16), align=16)
    return b, b.finish()


def _source(body, context=None) -> str:
    writer = Writer()
    pir.emit(body, writer, context or _context())
    return writer.get_src()


def _through(body):
    return [s for s in walk_stmts(body) if s.attr('engine') == 'buffer']


# -- the engine -------------------------------------------------------------- #

def test_the_engine_is_a_synchronous_one_of_loads_and_stores():
    engine = TRANSFER_ENGINES['buffer']
    assert engine.ops == (Op.LOAD, Op.STORE)
    assert engine.completes is Completion.SYNC
    assert Op.RESOURCE in Op.KNOWN


def test_only_amd_has_buffer_resources():
    assert _context('hip', 'gfx942').target.buffer_resources()
    assert _context('hip', 'gfx1150').target.buffer_resources()
    assert not _context('cuda', 'sm_86').target.buffer_resources()
    assert not _context('oneapi', 'pvc').target.buffer_resources()
    assert _context('cuda', 'sm_86').target.lexic.buffer_resource_type() is None


def test_the_wave_level_is_the_multiplication_where_it_fills_waves():
    assert wave_level(64, 64) is Uniformity.MULT
    assert wave_level(128, 64) is Uniformity.MULT
    assert wave_level(32, 32) is Uniformity.MULT
    assert wave_level(32, 64) is Uniformity.MULTGROUP
    assert wave_level(48, 32) is Uniformity.MULTGROUP
    assert wave_level(None, 64) is Uniformity.MULTGROUP


# -- the pass ---------------------------------------------------------------- #

def test_accesses_go_through_a_resource_behind_their_binding():
    b, body = _body()
    out = pir.buffer_transfers(body, b.scratch, threads=64, wave=64)
    pir.verify(out)
    resources = {}
    for at, r in enumerate(out):
        if r.op != Op.RESOURCE:
            continue
        # Right behind the declaration of what it is made over.
        assert out[at - 1].target == (r.args[0],)
        assert r.args[1] == 64 * 4
        assert isinstance(r.target[0].type, ResourceType)
        assert r.target[0].type.elem is F32
        assert r.pure and r.movable and not r.accesses
        resources[r.target[0].id] = r.args[0]
    assert len(resources) == 2
    through = _through(out)
    assert [s.op for s in through] == [Op.LOAD] * 3 + [Op.STORE] * 2
    for s in through:
        assert resources[s.attr('resource').id] is s.args[0]
    # The hinted load goes the same way and still says what it asks for.
    assert [s.attr('cache') for s in through] == [None, None, 'cs', None, None]


def test_a_guard_is_an_offset_and_not_a_select_or_a_branch():
    b, body = _body()
    src = _source(pir.buffer_transfers(body, b.scratch, threads=64, wave=64))
    rsrc = re.findall(r'tensorforge::BufferResource (\w+) = '
                      r'tensorforge::bufferResource\(glb_m(\d), 256\);', src)
    assert sorted(m for _, m in rsrc) == ['0', '1'], src
    names = {m: name for name, m in rsrc}
    guard = re.search(r'bool (\w+) = ', src).group(1)
    assert re.search(rf'float \w+ = tensorforge::bufferLoad<float>\('
                     rf'{names["1"]}, [^;]*, {guard}\);', src), src
    assert re.search(rf'tensorforge::VectorT<float, 4> \w+ = tensorforge::'
                     rf'bufferLoad<float, 4>\({names["1"]}, [^;]*\);', src), src
    assert re.search(rf'tensorforge::bufferStore<float>\({names["0"]}, '
                     rf'[^;]*, {guard}\);', src), src
    assert re.search(rf'tensorforge::bufferStore<float, 4>\({names["0"]}, ',
                     src), src
    assert re.search(rf'float \w+ = tensorforge::bufferLoad<float, 1, true>\('
                     rf'{names["1"]}, [^;]*\);', src), src
    assert 'if (' not in src and '?' not in src, src
    assert 'nontemporal' not in src and 'glb_m1[' not in src, src


def test_a_binding_the_wave_does_not_hold_alike_stays_global():
    """32 lanes on a wave of 64: two elements share the wave, and their
    bindings differ in it.  A batch-constant operator does not."""
    b, body = _body()
    assert pir.buffer_transfers(body, b.scratch, threads=32, wave=64) is body
    b, body = _body(level=Uniformity.GRID)
    out = pir.buffer_transfers(body, b.scratch, threads=32, wave=64)
    assert len(_through(out)) == 5


def test_a_binding_is_as_uniform_as_what_it_is_computed_from():
    """The declaration states the grid's level; the lane index it reads
    makes it the lane's."""
    b = IRBuilder(fptype=F32, context=_context())
    src = _binding(b, 'm1', b.thread_id('x'))
    assert src.uniformity is Uniformity.GRID
    b.load(src, 0)
    body = b.finish()
    assert pir.buffer_transfers(body, b.scratch, threads=64, wave=64) is body


def test_what_the_engine_does_not_spell_stays_global():
    b = IRBuilder(fptype=F32, context=_context())
    element = b.extern_value('batchId0', SIZE, uniform=Uniformity.GRID)
    src = _binding(b, 'm1', element)
    lane = b.thread_id('x')
    guard = b.op('lt', BOOL, lane, 9)
    b.load(src, lane, predicate=guard, other=b.const(1.0))  # its own zero
    b.load(src, lane, type_=ScalarType(Datatype.F64))     # converted
    half = BufferType(Datatype.F16, (64,), MemSpace.GLOBAL, readonly=True)
    small = b.decl_expr('const half *const glb_h', '&h[{0}]', half,
                        _Named('h'), args=(element,), extern='glb_h')
    b.load(small, lane)                                    # 2 bytes
    shared = _binding(b, 's', element, space=MemSpace.SHARED)
    b.load(shared, lane)                                   # not global
    by_value = _binding(b, 'a', element, by_value=True)
    b.load(by_value, lane)                                 # an argument
    body = b.finish()
    out = pir.buffer_transfers(body, b.scratch, threads=64, wave=64)
    taken = _through(out)
    # A scalar of another type converts, as an assignment does.
    assert len(taken) == 1 and taken[0].target[0].type.base is Datatype.F64


def _hinted_stores(arch, **request):
    """The text of a store asking the caches for `request`, through the
    engine."""
    b = IRBuilder(fptype=F32, context=_context(arch=arch))
    dst = _binding(b, 'm0', b.extern_value('batchId0', SIZE), writable=True)
    b.store(dst, b.const(1.0), b.thread_id('x'), **request)
    out = pir.buffer_transfers(b.finish(), b.scratch, threads=64, wave=64)
    pir.verify(out)
    assert len(_through(out)) == 1
    return _source(out, _context(arch=arch))


def test_a_store_asks_the_caches_for_what_its_hint_asks_for():
    """Under a policy the target spells, both of them in one way; one it does
    not (`evict_last`, a policy operand of NVIDIA's) is written plainly, as a
    global store is."""
    for policy in ('cg', 'cs'):
        assert 'tensorforge::bufferStore<float, 1, true>(' in _hinted_stores(
            'gfx942', nontemporal=policy)
    assert 'tensorforge::bufferStore<float>(' in _hinted_stores(
        'gfx942', nontemporal='evict_last')
    assert 'tensorforge::bufferStore<float>(' in _hinted_stores('gfx942')


def _adding(arch, elem=F32, length=None, nontemporal=False):
    """A guarded store that adds to what memory holds, behind the pass."""
    context = Context(arch=arch, backend='hip', fp_type=elem)
    b = IRBuilder(fptype=elem, context=context)
    dst = _binding(b, 'm0', b.extern_value('batchId0', SIZE), writable=True,
                   elem=elem)
    lane = b.thread_id('x')
    value = b.extern_value('v', ScalarType(elem, length))
    b.store(dst, value, lane, predicate=b.op('lt', BOOL, lane, 9, hint='g'),
            atomic=True, nontemporal=nontemporal,
            align=length and length * elem.size())
    wave = TARGETS[arch]
    out = pir.buffer_transfers(b.finish(), b.scratch, threads=wave, wave=wave)
    pir.verify(out)
    return _through(out), out, context


@pytest.mark.parametrize('arch', TARGETS)
def test_an_atomic_add_goes_through_the_engine_where_it_has_one(arch):
    """F32 on every target here, F64 on CDNA and gfx125x alone."""
    taken, out, context = _adding(arch)
    assert len(taken) == 1
    src = _source(out, context)
    assert re.search(r'^ *tensorforge::bufferAdd<float>\(\w+, threadIdx.x, v, '
                     r'\(?threadIdx.x < 9\)?\);', src, re.M), src
    assert 'if (' not in src and 'atomic' not in src, src
    taken, _, _ = _adding(arch, F64)
    assert len(taken) == (0 if arch.startswith(('gfx11', 'gfx1201')) else 1)


def test_an_atomic_add_is_one_number_and_takes_no_hint():
    """There is no wide one, and a global one takes no hint either."""
    assert not _adding('gfx942', length=2)[0]
    taken, out, context = _adding('gfx942', nontemporal='cs')
    assert len(taken) == 1
    assert 'tensorforge::bufferAdd<float>(' in _source(out, context)


def test_a_vector_of_another_element_is_not_reinterpreted():
    b = IRBuilder(fptype=F32, context=_context())
    element = b.extern_value('batchId0', SIZE)
    src = _binding(b, 'm1', element)
    b.load(src, 0, type_=ScalarType(Datatype.I32, 2), align=8)
    body = b.finish()
    load = next(x for x in body if x.op == Op.LOAD)
    assert buffer_base(load) is None


def test_an_access_through_the_symbol_takes_the_binding_of_its_name():
    """Written `glb_m0[...]`, the store reaches what `glb_m0` is declared as
    where it stands -- and not where a window of the same name in a region
    hides it, which it does in that region only."""
    b = IRBuilder(fptype=F32, context=_context())
    element = b.extern_value('batchId0', SIZE)
    _binding(b, 'm0', element, writable=True)
    symbol = _Named('glb_m0')
    lane = b.thread_id('x')
    b.store(symbol, b.const(1.0), lane, space=MemSpace.GLOBAL)
    with b.If(b.op('lt', BOOL, lane, 9)):
        _binding(b, 'm0', element, space=MemSpace.SHARED)
        b.store(symbol, b.const(2.0), lane, space=MemSpace.GLOBAL)
    b.store(symbol, b.const(3.0), lane, space=MemSpace.GLOBAL)
    body = b.finish()
    out = pir.buffer_transfers(body, b.scratch, threads=64, wave=64)
    stores = [s for s in walk_stmts(out) if s.op == Op.STORE]
    assert [s.attr('engine') for s in stores] == ['buffer', None, 'buffer']
    src = _source(out)
    assert re.search(r'tensorforge::bufferStore<float>\(\w+, threadIdx.x, '
                     r'1.0f\);', src), src
    assert 'glb_m0[threadIdx.x] = 2.0f;' in src, src


def test_a_resource_is_no_register_and_keeps_no_fact_of_a_redirect():
    b, body = _body()
    out = pir.buffer_transfers(body, b.scratch, threads=64, wave=64)
    assert pir.pressure(out) == pir.pressure(body)
    for s in _through(out):
        assert kept_facts(s) == tuple((k, v) for k, v in s.attrs
                                      if k == 'width')


# -- generated kernels ------------------------------------------------------- #

def _generator(backend='hip', arch='gfx942', beta=0.0, dtype=F32, **options):
    """`C = A B (+ C)`, `B` an operator of the batch: its reads are the
    operator's, and with no cache hint asked for (`cache_hints`) the
    element's reads and its store are plain ones."""
    def tensor(alias, rows, cols, addressing=Addressing.STRIDED):
        return Tensor([rows, cols], addressing,
                      BoundingBox([0, 0], [rows, cols]), alias=alias,
                      datatype=dtype)
    a = tensor('A', 56, 9)
    b = tensor('B', 9, 9, Addressing.NONE)
    c = tensor('C', 56, 9)
    generator = Generator([GemmDescr(False, False, SubTensor(a), SubTensor(b),
                                     SubTensor(c), alpha=1.0, beta=beta)],
                          Context(arch=arch, backend=backend, fp_type=dtype,
                                  options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()):
        generator.generate()
    return generator


def _gemm(*args, **options):
    return _generator(*args, **options).get_kernel()


def _code(text):
    """The kernel without its comments, which name the options, and without
    its name, which is a hash of them."""
    return re.sub(r'kernel_\w+', 'kernel', re.sub(r'//[^\n]*', '', text))


def test_the_switch_off_or_off_amd_changes_nothing():
    assert 'buffer' not in _code(_gemm(lanes_per_mult=64))
    for backend, arch in (('cuda', 'sm_86'), ('oneapi', 'pvc')):
        assert (_code(_gemm(backend, arch, buffer_transfers=True))
                == _code(_gemm(backend, arch)))


@pytest.mark.parametrize('arch,lanes', [('gfx942', 64), ('gfx1150', 32)])
def test_a_kernel_a_wave_wide_reads_and_writes_through_resources(arch, lanes):
    src = _gemm('hip', arch, buffer_transfers=True, lanes_per_mult=lanes,
                cache_hints='none')
    assert re.search(r'tensorforge::bufferResource\(glb_m\d+, \d+\)', src), src
    assert 'tensorforge::bufferStore<float>' in src, src
    assert 'tensorforge::bufferLoad<float>' in src, src


def _numbers(generator, wave):
    """What the kernel leaves in global memory, on the host's oracle, for
    the elements of one block."""
    lanes, mults = ke.launch_geometry(generator.get_launcher())
    races = []
    mem = ke.evaluate_wave(generator.get_kernel(), lanes, seed=3, mults=mults,
                           elements=mults, block=True, globals_only=True,
                           races=races, wave=wave)
    assert not races
    return mem


@pytest.mark.parametrize('dtype', [F32, F64], ids=['f32', 'f64'])
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150', 'gfx1201',
                                  'gfx1250', 'gfx1251'])
def test_a_kernel_computes_the_same_either_way(arch, dtype):
    """At the default hints, and onto what the output holds: the reads
    under a policy, the padding's guards and the atomic adds."""
    asked = dict(arch=arch, beta=1.0, dtype=dtype, lanes_per_mult=TARGETS[arch])
    plain = _generator(**asked)
    through = _generator(buffer_transfers=True, **asked)
    src = _code(through.get_kernel())
    assert '__builtin_nontemporal_load' in plain.get_kernel()
    assert '__builtin_nontemporal_load' not in src
    assert re.search(r'bufferLoad<\w+, \d, true>', src), src
    # RDNA adds no double in global memory: a load, a sum and a store.
    adds = dtype is F32 or arch.startswith(('gfx9', 'gfx125'))
    assert ('bufferAdd<' in src) == adds and 'atomic' not in src, src
    numbers = _numbers(through, TARGETS[arch])
    assert numbers == _numbers(plain, TARGETS[arch])
    assert len(numbers) >= 56 * 9


def test_the_interpreter_checks_every_element_of_an_access():
    """A resource of ten numbers: a wide load and a wide store across its
    end reach the ones inside; an add reaches it or does not."""
    seed = ke.Slot(3)
    src = """void k() {
  tensorforge::BufferResource r = tensorforge::bufferResource(m1, 40);
  tensorforge::BufferResource w = tensorforge::bufferResource(m0, 40);
  tensorforge::VectorT<float, 4> v = tensorforge::bufferLoad<float, 4, true>(r, 8);
  tensorforge::bufferStore<float, 4, true>(w, 7, v);
  tensorforge::bufferAdd<float>(w, 2, 5.0f);
  tensorforge::bufferAdd<float>(w, 3, 5.0f, false);
  tensorforge::bufferAdd<float>(w, 10, 5.0f);
}"""
    mem = ke.evaluate_wave(src, 1, seed=3, globals_only=True)
    assert {at: x for (name, at), x in mem.items() if name == 'm0'} == {
        2: seed.read('m0', 2) + 5.0, 7: seed.read('m1', 8),
        8: seed.read('m1', 9), 9: 0.0}


def _assemble(source, arch, tmp_path):
    from harness import syntax
    from tensorforge import toolchain
    hipcc = syntax.device_compiler('hip')
    if hipcc is None:
        pytest.skip('hipcc not found')
    path = tmp_path / f'{arch}.hip'
    path.write_text('#include "tensorforge_device/hip.h"\n' + source)
    run = subprocess.run([hipcc, '-O3', '-std=c++17', f'--offload-arch={arch}',
                          '-I', toolchain.include_dir(), '--cuda-device-only',
                          '-S', '-o', '-', str(path)],
                         capture_output=True, text=True, timeout=600)
    if run.returncode and re.search(r'unsupported .*architecture|'
                                    r'invalid offload arch', run.stderr):
        pytest.skip(f'hipcc does not know {arch}')
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


@pytest.mark.parametrize('arch,lanes', [('gfx942', 64), ('gfx950', 64),
                                        ('gfx1150', 32), ('gfx1250', 32)])
def test_the_resource_is_a_scalar_and_the_guard_no_branch(arch, lanes,
                                                         tmp_path):
    """Compiled: buffer instructions on a resource in scalar registers, with
    no loop around them that reads it a lane at a time -- no more
    `v_readfirstlane` than the kernel has without them -- and nothing in
    `soffset`, which the range check leaves out."""
    isa = _assemble(_gemm('hip', arch, buffer_transfers=True,
                          lanes_per_mult=lanes, cache_hints='none'), arch,
                    tmp_path)
    plain = _assemble(_gemm('hip', arch, lanes_per_mult=lanes,
                            cache_hints='none'), arch, tmp_path)
    ops = re.findall(r'^\s+(buffer_(?:load|store)_\w+)\s+([^\n]*)', isa, re.M)
    assert ops, isa[-2000:]
    for name, operands in ops:
        parts = [p.strip() for p in operands.split(',')]
        assert parts[2].startswith('s['), (name, operands)
        assert parts[3].split()[0] in ('0', 'null'), (name, operands)
    assert isa.count('v_readfirstlane') == plain.count('v_readfirstlane')


@pytest.mark.parametrize('arch', TARGETS)
def test_a_lane_held_off_gets_an_offset_past_every_resource(arch, tmp_path):
    """Compiled: one selection by the guard, between nothing and 2^31 more
    bytes, which the load and the store under it share, and no branch.  The
    word between them stays the word it is: nothing converts it."""
    isa = _assemble("""
__global__ void k(const float *in, float *out, int n) {
  const bool keep = threadIdx.x < n;
  const float x = tensorforge::bufferLoad<float>(
      tensorforge::bufferResource(in, 4096), threadIdx.x, keep);
  tensorforge::bufferStore<float>(tensorforge::bufferResource(out, 4096),
                                  threadIdx.x, x, keep);
}
""", arch, tmp_path)
    # gfx9's instruction takes no such literal: there it is the bits of 1
    # reversed, in a register.
    far = {'0x80000000', *re.findall(r'v_bfrev_b32_e32 (v\d+), 1\b', isa)}
    chosen = re.findall(r'v_cndmask_b32\w* v\d+, (\w+), 0, vcc', isa)
    assert len(chosen) == 1 and chosen[0] in far, isa
    assert 's_cbranch' not in isa and 'v_cvt' not in isa, isa
    if arch.startswith(('gfx11', 'gfx1201')):
        # And the resource says that the bytes of an access are checked:
        # OOB_SELECT is 3, bits 28 and 29 of its last word (AMD "RDNA3"
        # instruction set architecture, 9.4.1, table 46).
        words = re.findall(r's_mov_b32 s\d+, (0x[0-9a-f]+)', isa)
        assert {int(word, 16) >> 28 & 3 for word in words} == {3}, isa


#: What an instruction asks the caches for, behind its operands.
_POLICY = re.compile(r'\b(?:glc|slc|dlc|scc|nt|sc[01]|th:\w+|scope:\w+)')


def _policies(isa, op):
    """The policies of the instructions `op` names, a regular expression."""
    return [tuple(_POLICY.findall(operands)) for operands in re.findall(
        rf'^\s+(?:{op})\w*\s+([^\n;]*)', isa, re.M)]


@pytest.mark.parametrize('arch', TARGETS)
def test_a_hint_asks_the_caches_for_the_same_either_way(arch, tmp_path):
    """Compiled: the words behind a nontemporal load and store of the buffer
    engine are those clang writes for a global one."""
    isa = _assemble(r"""
using namespace tensorforge;
__global__ void k(const float *in, float *out, const double *din,
                  double *dout) {
  const int t = threadIdx.x;
  __builtin_nontemporal_store(__builtin_nontemporal_load(&in[t]), &out[t]);
  const auto from = bufferResource(din, 4096), into = bufferResource(dout, 4096);
  bufferStore<double, 1, true>(into, t, bufferLoad<double, 1, true>(from, t));
  bufferStore<double, 2>(into, 2 * t, bufferLoad<double, 2>(from, 2 * t));
}
""", arch, tmp_path)
    for access in ('load', 'store'):
        plain, = _policies(isa, f'global_{access}')
        hinted, unhinted = _policies(isa, f'buffer_{access}')
        assert plain and hinted == plain and not unhinted, isa


@pytest.mark.parametrize('dtype', [F32, F64], ids=['f32', 'f64'])
@pytest.mark.parametrize('arch', TARGETS)
def test_an_add_is_seen_as_far_as_a_global_one(arch, dtype, tmp_path):
    """Compiled: one instruction that returns nothing, no loop around a
    compare-and-swap, and the scope clang writes for the global add the
    generator asks for -- the device's, from gfx12 on."""
    context = _context(arch=arch)
    if not atomics.native_add(context.target, dtype):
        pytest.skip(f'{arch} adds no {dtype.ctype()} atomically')
    name = dtype.ctype()
    plain = context.target.lexic.atomic_store(
        context, 'out[threadIdx.x]', 'in[threadIdx.x]', None, dtype)
    isa = _assemble(f"""
__global__ void k(const {name} *in, {name} *out) {{ {plain} }}
__global__ void b(const {name} *in, {name} *out, int n) {{
  tensorforge::bufferAdd<{name}>(tensorforge::bufferResource(out, 4096),
                                 threadIdx.x, in[threadIdx.x], threadIdx.x < n);
}}
""", arch, tmp_path)
    kind = f'f{8 * dtype.size()}'
    plain, = _policies(isa, f'global_atomic_add_{kind}')
    through, = _policies(isa, f'buffer_atomic_add_{kind}')
    assert through == plain, isa
    assert plain == (('scope:SCOPE_DEV',) if arch.startswith('gfx12') else ())
    assert 'cmpswap' not in isa and 's_cbranch' not in isa, isa


@pytest.mark.parametrize('beta,helper', [(0.0, 'bufferStore<float>'),
                                         (1.0, 'bufferAdd<float>')])
def test_the_host_shim_takes_the_helpers(beta, helper):
    """Hinted loads with the stores, and with the adds, of a kernel."""
    from harness import syntax
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    src = _gemm('hip', 'gfx942', beta=beta, buffer_transfers=True,
                lanes_per_mult=64)
    assert f'tensorforge::{helper}(' in src, src
    assert re.search(r'tensorforge::bufferLoad<float, \d, true>\(', src), src
    result = syntax.check_source(src, shim=syntax.shim_for('hip'))
    assert result.ok, result.errors()


@pytest.mark.parametrize('helper', ['bufferLoad', 'bufferStore', 'bufferAdd'])
def test_the_host_shim_declares_a_helper_in_the_header_s_words(helper):
    """The template's parameters, the arguments and their defaults: one that
    only the header has is one the host's syntax check would not know."""
    from harness import syntax
    from tensorforge import toolchain

    def parameters(path):
        found = re.findall(rf'^template <([^<>]*)>\n[^;{{}}]*?\b{helper}'
                           rf'\(([^)]*)\)', path.read_text(), re.M)
        assert len(found) == 1, (path, found)
        return [' '.join(part.split()) for part in found[0]]

    header = Path(toolchain.include_dir()) / 'tensorforge_device' / 'hip.h'
    assert parameters(syntax.SHIM) == parameters(header)


#: Through the helpers on a device: a guarded lane and one past the resource
#: read zero and write nothing, and the words are the numbers -- read back as
#: they were stored, not converted from the integers the builtins return.
_DEVICE_CHECK = r"""
#include "tensorforge_device/hip.h"
#include <cstdio>

__global__ void k(const float *in, float *out, const double *din,
                  double *dout, int n) {
  const auto ri = tensorforge::bufferResource(in, 256 * 4);
  const auto ro = tensorforge::bufferResource(out, 256 * 4);
  const auto rdi = tensorforge::bufferResource(din, 128 * 8);
  const auto rdo = tensorforge::bufferResource(dout, 128 * 8);
  const int t = threadIdx.x;
  const bool g = t < n;
  const float a = tensorforge::bufferLoad<float>(ri, t, g);
  const float past = tensorforge::bufferLoad<float>(ri, t + 256);
  const auto b = tensorforge::bufferLoad<float, 4>(ri, 4 * t);
  tensorforge::bufferStore<float>(ro, t, a + past, g);
  tensorforge::bufferStore<float>(ro, t + 64, b[0] + b[1] + b[2] + b[3]);
  tensorforge::bufferStore<float>(ro, t + 1000, 99.0f);
  const double e = tensorforge::bufferLoad<double>(rdi, t, g);
  const auto f = tensorforge::bufferLoad<double, 2>(rdi, 2 * (t % 32));
  tensorforge::bufferStore<double>(rdo, t, e, g);
  tensorforge::bufferStore<double, 2>(rdo, 64 + 2 * (t % 32), f, t < 32);
}

int main() {
  const int n = 40;
  float in[256], out[256 + 1100];
  double din[128], dout[128];
  for (int i = 0; i < 256; ++i) in[i] = i + 1.5f;
  for (int i = 0; i < 256 + 1100; ++i) out[i] = -1.0f;
  for (int i = 0; i < 128; ++i) { din[i] = 0.5 * i + 1; dout[i] = -1.0; }
  float *dIn, *dOut;
  double *dDin, *dDout;
  if (hipMalloc(&dIn, sizeof in) || hipMalloc(&dOut, sizeof out) ||
      hipMalloc(&dDin, sizeof din) || hipMalloc(&dDout, sizeof dout) ||
      hipMemcpy(dIn, in, sizeof in, hipMemcpyHostToDevice) ||
      hipMemcpy(dOut, out, sizeof out, hipMemcpyHostToDevice) ||
      hipMemcpy(dDin, din, sizeof din, hipMemcpyHostToDevice) ||
      hipMemcpy(dDout, dout, sizeof dout, hipMemcpyHostToDevice)) {
    printf("SKIP no device\n");
    return 0;
  }
  k<<<1, 64>>>(dIn, dOut, dDin, dDout, n);
  if (hipMemcpy(out, dOut, sizeof out, hipMemcpyDeviceToHost) ||
      hipMemcpy(dout, dDout, sizeof dout, hipMemcpyDeviceToHost)) {
    printf("FAIL copy\n");
    return 1;
  }
  int bad = 0;
  for (int t = 0; t < 64; ++t) {
    bad += out[t] != (t < n ? in[t] : -1.0f);
    bad += out[t + 64] != in[4 * t] + in[4 * t + 1] + in[4 * t + 2] +
                              in[4 * t + 3];
    bad += out[t + 1000] != -1.0f;
    bad += dout[t] != (t < n ? din[t] : -1.0);
  }
  for (int t = 0; t < 32; ++t) {
    bad += dout[64 + 2 * t] != din[2 * t];
    bad += dout[65 + 2 * t] != din[2 * t + 1];
  }
  printf("%s %d\n", bad ? "FAIL" : "OK", bad);
  return bad != 0;
}
"""


def test_the_helpers_on_a_device(tmp_path):
    from harness import syntax
    from harness.gpu_detect import detect_amd
    from tensorforge import toolchain
    gpus = detect_amd()
    if not gpus:
        pytest.skip('no AMD device')
    hipcc = syntax.device_compiler('hip')
    if hipcc is None:
        pytest.skip('hipcc not found')
    path = tmp_path / 'check.hip'
    path.write_text(_DEVICE_CHECK)
    exe = tmp_path / 'check'
    build = subprocess.run([hipcc, '-O3', '-std=c++17',
                            f'--offload-arch={gpus[0].arch}', '-I',
                            toolchain.include_dir(), '-o', str(exe), str(path)],
                           capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(exe)], capture_output=True, text=True,
                         timeout=120)
    if run.stdout.startswith('SKIP'):
        pytest.skip(run.stdout.strip())
    assert run.returncode == 0 and run.stdout.startswith('OK'), run.stdout

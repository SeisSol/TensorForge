# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A value `IRBuilder.declare` makes is not the same on every lane.

`pir.flow._Alike` answers whether a value is the same on every lane of the
multiplication, and `pir.forward` acts on the answer: a load of what another
lane stored reads what its own lane stored where that is such a value
(`Flow._same_on_every_lane`), and with `Options.forward_across` -- AMD's
default -- every lane reads its own register where the registers the stores
read hold one (`_Forward._held_alike`).  A declaration has no operands and,
unless its caller says otherwise, the uniformity `GRID`, so it was taken for
one.  But what it holds is written through a reference: AMD's DPP chain
declares its accumulators and adds each lane's products into them with
`fmacdpp` (`primitives.amd.codegen._scalar_chain`), and so do the matrix
paths, the exchange and Intel's SPMD DPAS.

SeisSol's nodal face corrector gathers twelve lanes' rows of such
accumulators into one lane through shared memory -- `_tmp7[l, n] =
_tmp6[l, k, n] faceRotated[n, k]` with `k` in `[0, 1)`, after
`faceRotated = faceValues faceT` -- and every AMD build that forwards across
the lanes dropped the store and read lane 0's own accumulator for all twelve
rows: 180 of the 288 cells of `Q` wrong (gfx942 and gfx90a at the defaults,
every AMD target written out).  The two operations alone (`ACROSS`) do the
same: eleven of twelve cells of `Y` wrong, all but the one row lane 0 holds.
NVIDIA declares its accumulators per lane (`primitives.nvidia._PER_LANE`)
since its own `m8n8k4` epilogue went the same way.

The host oracle runs a HIP build's DPP chain where it models one (R6's
`kernel_eval`); without it those tests are skipped and the text says the
rest: no register entry of a gather set from one accumulator, the gather's
stores into shared memory kept.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import lzma
import pathlib
import re
import sys
import warnings

import pytest

from harness.compare import apart
from tensorforge.backend.pir import IRBuilder, verify
from tensorforge.backend.pir.core import (INDEX, SIZE, BufferType, Effect,
                                          MemSpace, Op, ScalarType,
                                          Uniformity, walk_stmts)
from tensorforge.backend.pir.flow import Flow
from tensorforge.backend.pir.forward import forward_memory
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

ROOT = pathlib.Path(__file__).resolve().parent.parent
HOST = ROOT / 'tools' / 'host'
if str(HOST) not in sys.path:
    sys.path.insert(0, str(HOST))
import corpus_check  # noqa: E402

F32 = Datatype.F32
REAL = ScalarType(F32)
LANES = 32
# No hyphen: seissol_suite takes every `*-*.json.xz` there for a system's.
FIXTURE = (pathlib.Path(__file__).parent / 'fixtures' / 'seissol'
           / 'nodaldr.json.xz')
#: A register array's entry at a loop index set from an accumulator: one
#: lane's accumulator spread over the rows of a gather, `r19[v3653_i0] =
#: v3543_acc;`.
SPREAD = re.compile(r'\br\d+\[v\d+_i\d+\] = v\d+_acc;')
#: A store into a buffer of shared memory, `s5[(v3_lead + (v8_i1 * 12))] = ...`.
SHARED_STORE = re.compile(r'^\s*s\d+\[[^\]]*\]\s*=[^=]', re.M)
needs_dpp = pytest.mark.skipif(
    not hasattr(kernel_eval, '_dpp_statement'),
    reason='the host oracle models no fused DPP multiply-add (R6 does)')


# -- the pseudo-IR ---------------------------------------------------------- #

class _Body:
    """`p`, a number a lane in global memory, and `s`, a buffer of the
    multiplication's shared memory with an element a lane."""

    def __init__(self):
        b = self.b = IRBuilder(fptype=F32, arena='shrMem')
        k = b.extern_value('element', SIZE, uniform=Uniformity.MULT,
                           hint='k')
        self.p = b.decl_expr(
            'float *const __restrict__ glb_m1', '&m1[{0} * 32]',
            BufferType(F32, (LANES,), MemSpace.GLOBAL), 'm1', args=(k,),
            kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb_m1',
            extern='glb_m1')
        self.lane = b.op('rem', INDEX, b.thread_id('x'), LANES, hint='lead')
        self.s = b.alloc(F32, (LANES,), MemSpace.SHARED, hint='s',
                         extern='s0', arena='shrMem')

    def accumulator(self):
        """An accumulator declared and added into through a reference with
        what the lane loaded, as the DPP chain does (`fmacdpp`)."""
        b = self.b
        acc = b.declare(REAL, hint='acc')
        x = b.load(self.p, self.lane)
        b.call_stmt('tensorforge::fmacdpp16<0>', acc, x, x, writes=(acc,))
        return acc

    def finish(self):
        body = self.b.finish()
        verify(body)
        return body


def _shared_loads(body):
    return [s for s in walk_stmts(body) if s.op == Op.LOAD and s.accesses
            and s.accesses[0].space is MemSpace.SHARED]


def test_a_declaration_is_not_the_same_on_every_lane():
    """Declared with the default uniformity, which says `GRID`, and added
    into lane by lane: not the same on every lane, nor what is computed
    from it -- while a value of numbers every lane holds alike is."""
    t = _Body()
    b = t.b
    acc = t.accumulator()
    alpha = b.extern_value('alpha', REAL, uniform=Uniformity.MULT,
                           hint='alpha')
    alike = b.op('mul', REAL, alpha, 2.0, hint='u')
    scaled = b.op('mul', REAL, acc, alike, hint='v')
    b.store(t.p, scaled, t.lane)
    flow = Flow(t.finish(), LANES, 'shrMem', values=True, before=False)
    assert acc.uniformity is Uniformity.GRID
    assert not flow.alike(acc)
    assert not flow.alike(scaled)
    assert flow.alike(alike)


@pytest.mark.parametrize('exchange', [None, LANES],
                         ids=['own', 'across'])
@pytest.mark.parametrize('held', ['value', 'register'])
def test_another_lanes_store_of_a_declaration_keeps_the_load(held, exchange):
    """Every lane stores its accumulator -- the value, or a register it
    went into -- and reads the next lane's: the load stays, with the
    exchange (`forward_across`) and without."""
    t = _Body()
    b = t.b
    acc = t.accumulator()
    value = acc
    if held == 'register':
        r = b.alloc(F32, (1,), MemSpace.REGISTER, hint='r0', extern='r0',
                    init='{}')
        b.store(r, acc, 0)
        value = b.load(r, 0)
    b.store(t.s, value, t.lane)
    following = b.op('rem', INDEX, b.op('add', INDEX, t.lane, 1), LANES,
                     hint='n')
    b.store(t.p, b.load(t.s, following), t.lane)
    out = forward_memory(t.finish(), b.scratch, threads=LANES, arena='shrMem',
                         exchange=exchange)
    verify(out)
    assert _shared_loads(out)


# -- the generator ---------------------------------------------------------- #

def _tensor(name, shape, kind):
    return {'name': name, 'addressing': 'n*N+o&' if kind == 'tmp' else 'n&+o&',
            'residence': 'memory', 'datatype': 'f32',
            'storage': {'shape': shape, 'type': 'bbox',
                        'start': [0] * len(shape), 'sizes': shape},
            'values': None, 'alignment': 0,
            'flags': {'temporary': kind == 'tmp', 'constant': False}}


def _scalar(name):
    return {'name': name, 'addressing': '', 'residence': 'argument',
            'datatype': 'f32', 'storage': {'shape': [], 'type': 'full'},
            'alignment': 0, 'values': {'kind': 'entries', 'data': [[[], 1.0]]},
            'flags': {'temporary': False, 'constant': True}}


def _ref(name, indices, upper):
    return {'name': name, 'indices': indices,
            'bbox': [[0] * len(upper), upper], 'offset': [0] * len(upper),
            'offset_from': None, 'sliced': False}


def _linear(alpha):
    return {'alpha': {'name': alpha, 'indices': [], 'bbox': None,
                      'offset': None, 'offset_from': None, 'sliced': False},
            'add': False}


def _across(rows):
    """The corrector's two operations alone: `R = V F` (12 x 9, a row a
    lane, the DPP chain), then `Y[l, n] = S[l, k, n] R[n, k]` with `k` in
    `[0, 1)`: lane `l` of `Y` reads row `n` of `R` from lane `n`."""
    tensors = [_tensor('V', [12, 9], 'in'), _tensor('F', [9, 9], 'in'),
               _tensor('R', [12, 9], 'tmp'), _tensor('S', [rows, 1, 12], 'in'),
               _tensor('Y', [rows, 12], 'in'), _scalar('_scalar0'),
               _scalar('_scalar1')]
    operations = [
        {'type': 'multilinear', 'result': _ref('R', ['n', 'k'], [12, 9]),
         'args': [_ref('V', ['n', 'q'], [12, 9]), _ref('F', ['q', 'k'], [9, 9])],
         'condition': [], 'permute': [[0, 1], [0, 1]],
         'target': [[0, -1], [-1, 1]], 'linear': _linear('_scalar0')},
        {'type': 'multilinear', 'result': _ref('Y', ['l', 'n'], [rows, 12]),
         'args': [_ref('S', ['l', 'k', 'n'], [rows, 1, 12]),
                  _ref('R', ['n', 'k'], [12, 1])],
         'condition': [], 'permute': [[0, 1, 2], [0, 1]],
         'target': [[0, -1, 1], [1, -1]], 'linear': _linear('_scalar1')}]
    return {'version': 7, 'tensors': tensors, 'operations': operations}


#: The variants: one lane of `Y`, as in the corrector, and three.
ACROSS = {'k1': 1, 'l3': 3}


@functools.lru_cache(maxsize=None)
def _blob():
    return json.loads(lzma.open(FIXTURE, 'rt').read())


def _description(name):
    if name in ACROSS:
        return _across(ACROSS[name])
    return _blob()['descriptions'][name]


def _generate(name, arch, **options):
    descrs = DescriptionReader(None, {}).read(
        copy.deepcopy(_description(name)))[0]
    generator = Generator(descrs, Context(arch=arch, backend='hip',
                                          fp_type=F32,
                                          options=Options(**options)))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        generator.generate()
    return generator


@functools.lru_cache(maxsize=None)
def _text(name, arch, across=True):
    options = {} if across else {'forward_across': False}
    return _generate(name, arch, **options).get_kernel()


def _gathers_from_shared_memory(name, arch):
    text, plain = _text(name, arch), _text(name, arch, across=False)
    assert not SPREAD.findall(plain)
    assert not SPREAD.findall(text), SPREAD.findall(text)[:3]
    assert len(SHARED_STORE.findall(text)) == len(
        SHARED_STORE.findall(plain)) > 0
    return text


@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1250'])
@pytest.mark.parametrize('name', sorted(ACROSS))
def test_the_two_operations_gather_the_other_lanes_rows(name, arch):
    """At the defaults (`forward_across`) the lanes' rows of `R` go through
    shared memory as without the option, and no lane reads its own
    accumulator in place of another's."""
    assert 'fmacdpp' in _gathers_from_shared_memory(name, arch)


@pytest.mark.parametrize('arch', ['gfx942', 'gfx90a'])
def test_the_correctors_gather_reads_the_other_lanes(arch):
    """SeisSol's corrector at the defaults, merged, as the nodal branch
    builds it for MI300A and MI250X: its six gathers a face read the twelve
    lanes' accumulators where they stored them."""
    _gathers_from_shared_memory('gpu_faceCorrectors', arch)


def _on_the_oracle(kernel, arch, **options):
    """What a HIP build leaves in the outputs on the host oracle, from the
    memory `corpus_check.Kernel.run` gives a CUDA build: (alias, slot) ->
    value."""
    gen = Generator(kernel.descrs(), Context(arch=arch, backend='hip',
                                             fp_type=kernel._dtype,
                                             options=Options(**options)))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    names, tensors = {}, {}
    for outer in gen.descr_list:
        for d in outer.operations():
            for m in d.matrix_list():
                t = getattr(m, 'tensor', m)
                if not getattr(t, 'is_variant', False):
                    names.setdefault(t.name, t.alias)
                    tensors.setdefault(t.name, t)
    canonical = {n: kernel._name(a) for n, a in names.items()}
    preset = {canonical[n]: [float(v) for v in t.storage_values()]
              for n, t in tensors.items()
              if t.addressing == Addressing.NONE
              and t.storage_values() is not None}
    src = re.sub(r'\bm\d+\b', lambda m: canonical.get(m.group(0), m.group(0)),
                 gen.get_kernel())
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(src, lanes, seed=corpus_check.SEED,
                                    globals_only=True, mults=mults,
                                    block=True, preset=preset)
    out = {}
    for alias in kernel.written:
        tensor = kernel.tensors[alias]
        if tensor.is_tmp:
            continue
        sub = kernel._sub(tensor)
        base = kernel._name(alias) + (f'@{sub}' if sub else '')
        for slot in corpus_check._slots(tensor):
            value = mem.get((base, slot))
            out[(alias, slot)] = (kernel.initial(alias, slot)
                                  if value is None else value)
    return out


def _right(name, arch, **options):
    kernel = corpus_check.Kernel(copy.deepcopy(_description(name)), F32,
                                 'sm_90a')
    assert kernel.unevaluable is None
    want = kernel.expected()
    got = _on_the_oracle(kernel, arch, **options)
    scale = max(abs(w) for w in want.values())
    wrong = [k for k in want if apart(got[k], want[k]) > 1e-9 * scale]
    assert not wrong, (len(wrong), len(want), wrong[:4])


@needs_dpp
@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1250'])
@pytest.mark.parametrize('name', sorted(ACROSS))
def test_the_two_operations_on_the_oracle(name, arch):
    """At the defaults `Y` is NumPy's, every cell -- not eleven of twelve
    off, lane 0's row of `R` read for every row."""
    _right(name, arch)


@pytest.mark.oracle
@needs_dpp
@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1250'])
def test_the_corrector_written_out_on_the_oracle(arch):
    """The corrector written out, its operators in memory (`merge_variants`
    and `preload_globals` off, which the oracle can run): `Q` NumPy's --
    not 180 of its 288 cells off."""
    _right('gpu_faceCorrectors', arch, merge_variants=False,
           preload_globals=False)

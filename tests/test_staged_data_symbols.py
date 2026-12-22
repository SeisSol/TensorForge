# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand whose numbers are in the code -- a `Data` symbol -- read at a
lane's row in a section that stages its batch-constant operands.

A `Data` symbol has no memory: nothing stages it and nothing points to it.
A section that stages its operands into shared memory (`preload_globals`,
every AMD target's default) binds only the operands it leaves in memory
(`Generator._emit_global_ir`), so an instruction reads the `Data` symbol
where it stands -- and a read at a lane's row (`Symbol._encode_lead_values`)
takes the rows from the symbol's view, which only a binding gave it.  The
symbol is now made with it (`Generator._numbers_view`): its tensor's whole
shape, as the binding gives it.

SeisSol's nodal branch (27290581f, the nodal study's captures) has its
dynamic rupture kernels read tensors whose numbers are in the code along the
lanes: `nodalFlux` multiplies `faultFluxCoefficients` by
`faultFluxStructure`, an entry or two a face side, along the result's first
index, and the face corrector and the derivative read theirs so too.  Every
AMD target refused them wherever their batch-constant operands fit the block
-- 358 builds of the study's corpus on gfx942 and gfx1250, every nodal-DR
setup on MI300A -- with `'NoneType' object has no attribute
'get_dim_offsets'`.
`fixtures/seissol/nodaldr.json.xz` holds three of those kernels of the
capture nod-elastic-o4-s.  Built, a lane selects the literal of its row
exactly as on NVIDIA, which binds the symbol: the same selects, the same
numbers.

The same read of a broadcast constant `inline_constants` took as literals
(`Generator._embed_constants`): an identity's reduction reads it at the
lane's row (`identity_reduction`).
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
import warnings

import numpy as np
import pytest

from tensorforge.backend.instructions.builders.ptr_manip_builder import \
    GetElementPtrBuilder
from tensorforge.backend.scopes import Scopes
from tensorforge.backend.symbol import Symbol, SymbolType
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

# No hyphen: seissol_suite takes every `*-*.json.xz` there for a system's.
FIXTURE = (pathlib.Path(__file__).parent / 'fixtures' / 'seissol'
           / 'nodaldr.json.xz')
KERNELS = ('gpu_nodalFlux[0]', 'gpu_faceCorrectors', 'gpu_derivative')
AMD = ('gfx942', 'gfx1250')
#: A lane's selection of a literal by its row, as `_encode_lead_values`
#: writes it -- the condition inline, `float v58_masked = (v46_lead == 0) ?
#: -1.0f : 0.0f;`, or named, `bool v49_cond = v17078_lead == 0;` and
#: `float v52_masked = v49_cond ? -1.0f : 0.0f;` -- and a chain of them, its
#: last alternative another select or zero.
_COND = re.compile(r'\bbool (v\d+_cond) = \(?v\d+_lead == (\d+)\)?;')
_MASKED = re.compile(r'\b(?:float|double) (v\d+_masked) = (.*?);')
_STEP = re.compile(r'^(v\d+_cond|\(v\d+_lead == \d+\)) \? ([-+.\deEfF]+) : (.*)$')
N = 8


@functools.lru_cache(maxsize=None)
def _blob():
    return json.loads(lzma.open(FIXTURE, 'rt').read())


def _generate(descrs, arch, backend='hip', staged=None, **options):
    """`descrs` built for `arch`; `staged`, a list, collects whether each
    section staged its operands (`_emit_global_ir` returning True)."""
    generator = Generator(descrs, Context(arch=arch, backend=backend,
                                          fp_type=Datatype.F32,
                                          options=Options(**options)))
    original = Generator._emit_global_ir

    def spy(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if staged is not None:
            staged.append(out)
        return out
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        Generator._emit_global_ir = spy
        try:
            generator.generate()
        finally:
            Generator._emit_global_ir = original
    return generator


@functools.lru_cache(maxsize=None)
def _built(name, arch, backend='hip'):
    """The fixture's kernel `name` built for `arch` at the defaults, and
    whether each section staged its operands."""
    descrs = DescriptionReader(None, {}).read(
        copy.deepcopy(_blob()['descriptions'][name]))[0]
    staged = []
    kernel = _generate(descrs, arch, backend, staged).get_kernel()
    return kernel, tuple(staged)


def _selects(kernel):
    """The lanes' selections of literals by their rows: each chain of
    selects as the set of its `(row, literal)`, the names left out."""
    conds = dict((name, int(row)) for name, row in _COND.findall(kernel))
    masked = dict(_MASKED.findall(kernel))

    def chain(text):
        text = text.strip()
        while text.startswith('(') and text.endswith(')') and \
                _closes_last(text):
            text = text[1:-1].strip()
        if re.fullmatch(r'0(\.0*)?[fF]?', text):
            return frozenset()
        if text in masked:
            return chain(masked[text])
        step = _STEP.match(text)
        if step is None:
            return None
        cond, literal, rest = step.groups()
        row = conds.get(cond)
        if row is None:
            found = re.fullmatch(r'\(v\d+_lead == (\d+)\)', cond)
            row = int(found.group(1)) if found else None
        tail = chain(rest)
        if row is None or tail is None:
            return None
        return tail | {(row, literal)}

    inner = {m for text in masked.values() for m in re.findall(
        r'\bv\d+_masked\b', text)}
    chains = (chain(text) for name, text in masked.items()
              if name not in inner)
    return {c for c in chains if c}


def _closes_last(text):
    """Whether the parenthesis `text` opens with is the one it ends with."""
    depth = 0
    for i, c in enumerate(text):
        depth += c == '('
        depth -= c == ')'
        if depth == 0:
            return i == len(text) - 1
    return False


def test_the_fixture_reads_code_tensors_along_the_lanes():
    """Each kernel reads a tensor whose numbers are in the code with its
    result's first index -- the index the lanes run along."""
    blob = _blob()
    assert blob['config']['variant'] == 'nod-elastic-o4-s'
    for name in KERNELS:
        description = blob['descriptions'][name]
        code = {t['name'] for t in description['tensors']
                if t.get('residence') == 'code' and t['storage']['shape']}
        assert any(a['name'] in code
                   and op['result']['indices'][0] in a['indices']
                   for op in description['operations']
                   for a in op.get('args', [])), name


@pytest.mark.parametrize('arch', AMD)
@pytest.mark.parametrize('name', KERNELS)
def test_it_builds_with_its_operands_staged(name, arch):
    """At the defaults, the batch-constant operands staged: the build that
    stopped at the code tensor's read."""
    kernel, staged = _built(name, arch)
    assert kernel
    assert True in staged


@pytest.mark.parametrize('arch', AMD)
@pytest.mark.parametrize('name', KERNELS)
def test_the_lanes_select_the_literals_nvidia_selects(name, arch):
    """A lane takes its row's number from the selects `_encode_lead_values`
    writes, the same as on NVIDIA, which stages nothing and binds the symbol
    -- nodalFlux[0]: `faultFluxStructure(0)`'s -1 at row 0, (1)'s at rows 1
    and 2, (3)'s at row 6."""
    want = _selects(_built(name, 'sm_90a', 'cuda')[0])
    assert want
    assert _selects(_built(name, arch)[0]) == want
    if name == 'gpu_nodalFlux[0]':
        assert want == {frozenset({(0, '-1.0f')}),
                        frozenset({(1, '-1.0f'), (2, '-1.0f')}),
                        frozenset({(6, '-1.0f')})}


def test_the_view_is_the_one_a_binding_gives():
    """The tensor's whole shape from zero, as `GetElementPtrBuilder` gives
    the `Data` symbol it binds: a lane then selects among the same rows
    whether the section binds the symbol or reads it where it stands."""
    values = np.zeros((9, 12))
    values[3, 5] = 2.0
    tensor = Tensor([9, 12], Addressing.NONE, BoundingBox([3, 5], [4, 6]),
                    alias='S', datatype=Datatype.F32, data=values,
                    residence=Residence.CODE)
    tensor.name = 'm0'
    scopes = Scopes()
    builder = GetElementPtrBuilder(
        Context(arch='sm_90a', backend='cuda', fp_type=Datatype.F32), scopes)
    builder.build(Symbol('m0', SymbolType.Data, tensor))
    bound = scopes.get_symbol(tensor).data_view
    made = Generator._numbers_view(tensor)
    assert list(made.shape) == list(bound.shape) == [9, 12]
    assert made.get_dim_offsets() == bound.get_dim_offsets() == [0, 0]
    assert [made.get_dim_size(i) for i in range(2)] == [9, 12]


def _identity_times(b_tensor):
    """`C[b] = I B`: `I` the identity in memory, with its numbers -- a
    batch-constant operand the section stages, whose product the identity
    reduction collapses to `I[i,i] B[i,j]`, reading `B` at the lane's row."""
    identity = SubTensor(Tensor([N, N], Addressing.NONE,
                                BoundingBox([0, 0], [N, N]), alias='I',
                                datatype=Datatype.F32, data=np.eye(N)))
    out = SubTensor(Tensor([N, N], Addressing.STRIDED,
                           BoundingBox([0, 0], [N, N]), alias='C',
                           datatype=Datatype.F32))
    return [GemmDescr(False, False, identity, SubTensor(b_tensor), out)]


def _numbers():
    values = np.zeros((N, N))
    values[0, 0] = 0.5
    values[1, 2] = -1.0
    values[5, 3] = 2.0
    values[7, 7] = 3.0
    return values


def _right_on_the_oracle(generator):
    """`C` as the host oracle runs the kernel: `B`'s numbers, row by row --
    `I B` with `I` the identity."""
    lanes, mults = kernel_eval.launch_geometry(generator.get_launcher())
    mem = kernel_eval.evaluate_wave(generator.get_kernel(), lanes, seed=3,
                                    globals_only=True, mults=mults)
    tensors = {m.tensor.alias: m.tensor for d in generator.descr_list
               for op in d.operations() for m in op.matrix_list()}
    c = tensors['C']
    got = np.array([[mem.get((c.name, i + j * N), np.nan) for j in range(N)]
                    for i in range(N)])
    assert np.array_equal(got, _numbers()), got


@pytest.mark.parametrize('arch', ['gfx942', 'gfx1150'])
def test_an_inlined_constant_read_at_the_lanes_row(arch):
    """`B` a broadcast constant with its numbers, which `inline_constants`
    takes as literals: a `Data` symbol the identity reduction reads at the
    lane's row, the identity staged."""
    b = Tensor([N, N], Addressing.NONE, BoundingBox([0, 0], [N, N]),
               alias='B', datatype=Datatype.F32, data=_numbers())
    staged = []
    generator = _generate(_identity_times(b), arch, staged=staged)
    symbol = next(s for s in generator._scopes.get_global_scope().values()
                  if s.obj.alias == 'B')
    assert symbol.stype is SymbolType.Data and symbol.inlined
    assert True in staged
    _right_on_the_oracle(generator)


@pytest.mark.parametrize('arch', ['gfx942', 'gfx1150'])
def test_a_code_tensor_read_at_the_lanes_row(arch):
    """The same product, `B`'s numbers in the code."""
    b = Tensor([N, N], Addressing.NONE, BoundingBox([0, 0], [N, N]),
               alias='B', datatype=Datatype.F32, data=_numbers(),
               residence=Residence.CODE)
    staged = []
    generator = _generate(_identity_times(b), arch, staged=staged)
    assert True in staged
    _right_on_the_oracle(generator)

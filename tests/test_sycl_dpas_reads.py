# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The readers of one operator table told apart under `sycl_dpas`
(`Options.sycl_dpas_distinct_reads`, `intel_spmd._Product._anchor`).

The copies of one operator over one window are one table, and every reader
of a table read it at the same addresses: the compiler merged a later
reader's tile reads into the first's -- reads of constant memory -- and held
the tiles between them.  SeisSol's viscoelastic derivative multiplies the
same `kDivMT` windows in every step, and IGC 2.41.5 kept 180 of its 450 tile
reads at order 6 and spilled what it held (1.8x the FMA path's time, against
0.71x with every read in place; Max 1550).

What is held here, on the generated text, every variable expanded to its
definition: no two tile reads of one batch loop are one expression; the
first reader of a table reads as it did; a later reader differs from it in
its anchor and nowhere else; the kernels whose tables have one reader each
are the same text either way.  What the device makes of it is measured on
the Max 1550.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import io
import re
import warnings
from pathlib import Path

import pytest

from tensorforge import toolchain
from tensorforge.common.basic_types import Datatype

ROOT = Path(__file__).resolve().parent.parent
VISCO = 'viscoelastic-linearckanelastic'
ELASTIC = 'elastic-linearck'


@pytest.fixture(autouse=True)
def _no_ocloc(monkeypatch):
    """Every build as on a machine with no `ocloc` to ask."""
    monkeypatch.setattr(toolchain, 'intel_dpas_tf32', lambda *a, **k: None)


def _descrs(system, order, kernel, precision='s'):
    import seissol_suite as fx
    spec = importlib.util.spec_from_file_location(
        'reads_corpus_check', ROOT / 'tools' / 'host' / 'corpus_check.py')
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    description = fx.description(system, f'{system}-o{order}-{precision}',
                                 kernel)
    dtype = Datatype.F64 if precision == 'd' else Datatype.F32
    return host.Kernel(description, dtype, 'pvc').descrs()


@functools.lru_cache(maxsize=None)
def _build(system, order, kernel, backend='oneapi', arch='pvc', **options):
    """The kernel's text, generated once per set of options: header, launcher,
    kernel and the tables the file defines.  An address is one sum unless
    `lane_bases` is asked for: by itself it is chosen by the machine's `ocloc`.
    """
    from tensorforge.common.context import Context, Options
    from tensorforge.generators.generator import Generator
    ctx = Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                  options=Options(**{'lane_bases': False, **options}))
    gen = Generator(_descrs(system, order, kernel), ctx)
    with contextlib.redirect_stdout(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    built = gen.built
    return '\n'.join([gen.get_header() or '', gen.get_launcher() or '',
                      gen.get_kernel() or '']
                     + list(built.module_table_definitions()))


def _plain(text):
    """The text without what names the options it was built with."""
    return re.sub(r'kernel_[0-9a-f]{16}|// options:[^\n]*', '', text)


_DEF = re.compile(r'^\s*(?:const )?(?:float|int32_t|bool|size_t|'
                  r'tensorforge::NativeFloat\d+) (v\d+_\w+) = (.*);$')
_LOOP = re.compile(r'for \(size_t v\d+_batchId0 = ')
_VEC = re.compile(r'\*\(tensorforge::NativeFloat8\*\)&'
                  r'(glb_TENSORFORGE_OPERATOR_COPY_\d+)\[(.*)\]$')
_BLOCK = re.compile(r'tensorforge::dpasBlock2d\(item\.get_sub_group\(\), '
                    r'(glb_TENSORFORGE_OPERATOR_COPY_\d+), (.*)\)$')
_COPY = re.compile(r'(glb_TENSORFORGE_OPERATOR_COPY_\d+) = &(tf_op_\w+)\[0\]')
_COPY_USED = re.compile(r'(glb_TENSORFORGE_OPERATOR_COPY_\d+) = &')


def _reads(text):
    """Every tile read of the kernel, by batch loop: `(copy, table, index)`,
    the index with every variable expanded to its definition -- but the tile
    anchor, `batchId >> 63`, which is `ANCHOR`, and a reader's own anchor,
    that times `k`, which is `ANCHOR*k`."""
    lines = text.split('\n')
    defs, tables = {}, {}
    for line in lines:
        m = _DEF.match(line)
        if m:
            defs[m.group(1)] = m.group(2)
        m = _COPY.search(line)
        if m:
            tables[m.group(1)] = m.group(2)
    memo = {name: 'ANCHOR' for name, expr in defs.items()
            if re.fullmatch(r'v\d+_batchId0 >> 63', expr)}
    for name, expr in defs.items():
        m = re.fullmatch(r'(v\d+_\w+) \* (\d+)', expr)
        if m and memo.get(m.group(1)) == 'ANCHOR':
            memo[name] = f'ANCHOR*{m.group(2)}'

    def expand(name, depth=0):
        if name not in memo:
            expr = defs.get(name, name)
            memo[name] = expr if depth > 40 else re.sub(
                r'\bv\d+_\w+\b',
                lambda mm: ('(' + expand(mm.group(0), depth + 1) + ')'
                            if mm.group(0) in defs else mm.group(0)), expr)
        return memo[name]

    loops, out = -1, {}
    for line in lines:
        if _LOOP.search(line):
            loops += 1
            continue
        m = _DEF.match(line)
        if not m:
            continue
        read = _VEC.match(m.group(2)) or _BLOCK.match(m.group(2))
        if read:
            index = re.sub(r'\bv\d+_\w+\b',
                           lambda mm: '(' + expand(mm.group(0)) + ')',
                           read.group(2))
            # The batch loop's index under one name: its number is not part of
            # the address.
            index = re.sub(r'\bv\d+_batchId0\b', 'batchId0', index)
            out.setdefault(loops, []).append(
                (read.group(1), tables[read.group(1)], index))
    return out


def _first_readers(reads):
    """The copy that reads each table first, by batch loop."""
    firsts = {}
    for loop, items in reads.items():
        for copy, table, _ in items:
            firsts.setdefault((loop, table), copy)
    return set(firsts.values())


_OWN = re.compile(r'ANCHOR\*\d+')


@pytest.mark.parametrize('block2d', [False, True], ids=['tiles', 'block2d'])
def test_no_two_tile_reads_of_a_loop_are_one_expression(block2d):
    """The viscoelastic derivative reads one `kDivMT` window in every step:
    with the readers told apart every tile read of a batch loop is an
    expression of its own, and with the one anchor the later steps' reads
    are the first step's."""
    told = _reads(_build(VISCO, 4, 'gpu_derivative', sycl_dpas=True,
                         sycl_dpas_block2d=block2d))
    one = _reads(_build(VISCO, 4, 'gpu_derivative', sycl_dpas=True,
                        sycl_dpas_block2d=block2d,
                        sycl_dpas_distinct_reads=False))
    assert told and sum(map(len, told.values())) == sum(map(len, one.values()))
    for loop, items in told.items():
        keys = [(table, index) for _, table, index in items]
        assert len(set(keys)) == len(keys)
    repeated = sum(len(items) - len({(t, i) for _, t, i in items})
                   for items in one.values())
    assert repeated > 0


_FROM_A_LANE = re.compile(
    r'const float \* (v\d+_glb_TENSORFORGE_OPERATOR_COPY_\d+_lane) = '
    r'\((glb_TENSORFORGE_OPERATOR_COPY_\d+) \+ ')


def test_reads_from_a_lanes_place_are_told_apart_as_well():
    """With the lane's part of an address on a pointer (`Options.lane_bases`)
    a reader's anchor stays in what is left of the index: read from the table
    itself instead of from the lane's place in it, no two are one expression
    either."""
    text = _build(VISCO, 4, 'gpu_derivative', sycl_dpas=True, lane_bases=True)
    places = dict(_FROM_A_LANE.findall(text))
    assert set(places.values()) == set(_COPY_USED.findall(text))
    for name, copy in places.items():
        text = text.replace(f'&{name}[', f'&{copy}[')
    told = _reads(text)
    assert told
    for items in told.values():
        keys = [(table, index) for _, table, index in items]
        assert len(set(keys)) == len(keys)
        assert all('ANCHOR' in index for _, index in keys)


@pytest.mark.parametrize('block2d', [False, True], ids=['tiles', 'block2d'])
def test_the_first_reader_of_a_table_reads_as_before(block2d):
    told = _reads(_build(VISCO, 4, 'gpu_derivative', sycl_dpas=True,
                         sycl_dpas_block2d=block2d))
    one = _reads(_build(VISCO, 4, 'gpu_derivative', sycl_dpas=True,
                        sycl_dpas_block2d=block2d,
                        sycl_dpas_distinct_reads=False))
    firsts = _first_readers(told)
    assert firsts == _first_readers(one)
    for loop in told:
        mine = [r for r in told[loop] if r[0] in firsts]
        before = [r for r in one[loop] if r[0] in firsts]
        assert mine and mine == before


def test_a_later_reader_differs_from_the_first_in_its_anchor_alone():
    """A reader after a table's first reads the first's tiles at an anchor of
    its own -- the anchor, `batchId >> 63`, times `k + 1`: zero for every
    element -- and its addresses are the first reader's in every other term.
    The first reader's are at the anchor itself."""
    told = _reads(_build(VISCO, 4, 'gpu_derivative', sycl_dpas=True))
    firsts = _first_readers(told)
    for loop, items in told.items():
        by_copy = {}
        for copy, table, index in items:
            by_copy.setdefault((table, copy), []).append(index)
        first = {table: indices for (table, copy), indices in by_copy.items()
                 if copy in firsts}
        later = {key: indices for key, indices in by_copy.items()
                 if key[1] not in firsts}
        assert later
        for indices in first.values():
            assert all('ANCHOR' in i and not _OWN.search(i) for i in indices)
        for (table, copy), indices in later.items():
            assert all(_OWN.search(i) for i in indices)
            assert ([_OWN.sub('ANCHOR', i) for i in indices]
                    == first[table])


@pytest.mark.parametrize('system,order,kernel', [
    (ELASTIC, 6, 'gpu_derivative'),
    (ELASTIC, 4, 'gpu_localFluxAll'),
    (VISCO, 4, 'gpu_neighborFluxExt[0]'),
    (VISCO, 4, 'gpu_fluxLocalAll'),
    (VISCO, 6, 'gpu_volumeExt')])
def test_kernels_whose_tables_have_one_reader_are_the_same_text(system, order,
                                                                 kernel):
    """The elastic derivative reads each `kDivMT` over windows that shrink
    from step to step -- a table each -- and the fluxes and volumes read
    every operator once: none has a second reader, and the text is the same
    with the readers told apart or not."""
    told = _build(system, order, kernel, sycl_dpas=True)
    assert 'dpasTF32(' in told
    assert _plain(told) == _plain(_build(system, order, kernel, sycl_dpas=True,
                                         sycl_dpas_distinct_reads=False))


@pytest.mark.parametrize('backend,arch,options', [
    ('oneapi', 'pvc', {}),
    ('cuda', 'sm_90', {'tensor_cores': True, 'mma_operator_copies': True})],
    ids=['spmd', 'cuda-copies'])
def test_without_dpas_the_switch_changes_nothing(backend, arch, options):
    told = _build(VISCO, 4, 'gpu_derivative', backend=backend, arch=arch,
                  **options)
    assert 'dpasTF32(' not in told
    assert _plain(told) == _plain(_build(VISCO, 4, 'gpu_derivative',
                                         backend=backend, arch=arch,
                                         sycl_dpas_distinct_reads=False,
                                         **options))

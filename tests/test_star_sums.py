# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The folded star step's sums (`Options.matrix_star_sums`,
`compute.multi_element._star_link`): each sum of a thread's row of A is
kept by a select -- zero past the products' contraction and on a row past
the group.  `inline` writes the sum into the select, and nvcc compiles
that as a branch around the sum: every sum a region of its own, its FMAs
one dependent chain.  `named` keeps the sum in a variable of its own ahead
of the select, which nvcc compiles as an FSEL.  `auto`, the default, picks
between them by the rows past the contraction (test_tile_defaults.py).

What is checked here: the option; the kernel's text -- no sum in a select,
as many selects of a name as the sums `inline` writes into theirs -- for
tcgen05's folded star and the high-order tile on both engines, in its group
loop and written out; the host oracle bit for bit what the sums inline
give; the build for sm_100a, the star bands' block loop without a branch
around a sum; and on a GH200 or a GB200 the tile bit for bit what the sums
inline give.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

import test_hiorder_tile as hot
import test_multi_element as me
import test_multi_element_async as tma
from harness import machine

#: The asynchronous engines, B prepared (`test_folded_star.AUTO`).
AUTO = {'matrix_engine': 'auto', 'matrix_ring': 'prepared'}
#: A sum written into the select that keeps it -- `v8_in ? (v3_s * v5_x +
#: (...)) : 0.0f` -- and the select of a sum's name in its place.
INLINE = re.compile(r'\? \([^;?]*\* [^;?]*\) : 0\.0f')
NAMED = re.compile(r'\b\w+_in \? \w+_y : 0\.0f')


def test_the_option_parses():
    from tensorforge.common.options import parse_matrix_star_sums
    assert [parse_matrix_star_sums(t) for t in ('Inline', ' named',
                                                'AUTO')] == [
        'inline', 'named', 'auto']
    with pytest.raises(ValueError):
        parse_matrix_star_sums('bare')


@pytest.mark.parametrize('arch,options,sums', [
    ('sm_100a', {'matrix_star': 'engine', **AUTO}, 252),
    ('sm_100a', hot.HIGH, 24),
    ('sm_100a', {**hot.HIGH, 'matrix_groups': 'unrolled'}, 252),
    ('sm_90a', hot.HIGH, 264),
    ('sm_90a', {**hot.HIGH, 'matrix_groups': 'loop'}, 24)],
    ids=['tcgen05-folded', 'tcgen05-loop', 'tcgen05-unrolled',
         'wgmma-unrolled', 'wgmma-loop'])
def test_named_sums_are_selected_by_name(arch, options, sums):
    """o8: no sum in a select and each select of a name, as many as the
    sums `inline` writes into theirs: a block of K's 24 in a group loop;
    eleven blocks' written out, the twelve rows past K of tcgen05's last
    zeros without a select (`_star_block`), wgmma's selected as in the loop
    (`_star_quad`)."""
    plain = tma._kernel(arch, 'volume', 8, 's', matrix_star_sums='inline',
                        **options).get_kernel()
    src = tma._kernel(arch, 'volume', 8, 's', matrix_star_sums='named',
                      **options).get_kernel()
    assert len(INLINE.findall(plain)) == sums
    assert not NAMED.search(plain)
    assert not INLINE.search(src)
    assert len(NAMED.findall(src)) == sums


def test_wgmma_s_folded_star_names_its_sums_either_way():
    """wgmma's folded star outside the tile names every link of its sums
    as it is: the option leaves its kernel as it was."""
    texts = [re.sub(r'kernel_kernel_\w+|// options: .*', '', tma._kernel(
        'sm_90a', 'volume', 8, 's', matrix_star='engine',
        matrix_star_sums=sums, **AUTO).get_kernel())
        for sums in ('inline', 'named')]
    assert texts[0] == texts[1]
    assert len(NAMED.findall(texts[0])) == 132


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_named_sums_on_the_oracle(arch, groups):
    """The tile over two trips, the second's elements masked past the
    batch, against NumPy on the host oracle and without a race -- bit for
    bit what the sums inline give: the same select of the same sum."""
    _, named = hot._on_the_oracle(arch, 4, 17, matrix_groups=groups,
                                  matrix_star_sums='named')
    _, inline = hot._on_the_oracle(arch, 4, 17, matrix_groups=groups,
                                   matrix_star_sums='inline')
    assert (named == inline).all()


@pytest.mark.oracle
def test_tcgen05_s_folded_star_named_on_the_oracle():
    """tcgen05's folded star outside the tile, o6 on the host oracle:
    NumPy's numbers, every output bit for bit what the sums inline give."""
    options = {**AUTO, 'matrix_star': 'engine'}
    got, want = me._oracle_outputs('volume', 's', 'sm_100a', {
        **options, 'matrix_star_sums': 'named'})
    plain, _ = me._oracle_outputs('volume', 's', 'sm_100a', options)
    assert [key for key in want if got[key] != plain[key]] == []
    scale = max(abs(v) for v in want.values())
    assert max(abs(got[key] - want[key]) for key in want) <= 1e-6 * scale


def _star_loop(sass: str) -> list:
    """The star bands' block loop of a tcgen05 kernel's SASS: from the
    target of the backward branch behind the last store into tensor memory
    (STTM) to that branch -- the loop that holds the stores."""
    ops = [(int(m.group(1), 16), m.group(2).strip()) for m in re.finditer(
        r'/\*([0-9a-f]{4,})\*/\s+([^;]*);', sass)]
    stores = [i for i, (_, op) in enumerate(ops) if 'STTM' in op]
    for j in range(stores[-1], len(ops)):
        back = re.search(r'\bBRA\s+(?:`\(\S+\)\s*)?0x([0-9a-f]+)', ops[j][1])
        if back and int(back.group(1), 16) <= ops[stores[0]][0]:
            start = next(i for i, (at, _) in enumerate(ops)
                         if at >= int(back.group(1), 16))
            return [op for _, op in ops[start:j + 1]]
    raise AssertionError('no backward branch behind the stores')


@pytest.mark.toolchain
@pytest.mark.parametrize('options', [{'matrix_issue': 'thread',
                                      'tile_tables': 'device'},
                                     {'matrix_issue': 'elect',
                                      'tile_tables': 'constant'}],
                         ids=['thread-device', 'elect-constant'])
def test_named_sums_build_without_branches(options, tmp_path):
    """o8 built for sm_100a: the star bands' block loop, 24 sums of nine
    terms, an FSEL a sum and none of them in a branch's region (from BSSY
    to its BSYNC: the one left is the slot's wait), nothing spilled in it
    -- inline, nvcc branched around each of the 24 (with `elect` and
    `constant` 469 instructions, 128 registers and 24 bytes of stack
    against 357, 127 and none)."""
    sass, _ = hot._ptxas('sm_100a', tmp_path, matrix_star_sums='named',
                         **options)
    loop = _star_loop(sass)
    assert sum(op.startswith('FFMA') for op in loop) == 24 * 8
    assert sum(op.startswith('FSEL') for op in loop) == 24
    regions, branched = 0, 0
    for op in loop:
        regions += op.startswith('BSSY') - op.startswith('BSYNC')
        branched += bool(regions) and op.startswith(('FFMA', 'FMUL'))
    assert branched == 0
    assert not any(re.match(r'(?:@!?U?P\w+\s+)?(?:LDL|STL)\b', op)
                   for op in loop)


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
@pytest.mark.parametrize('order', [8, 12])
def test_named_sums_on_the_gpu(order, groups, target, cache_root,
                               tensorforge_include):
    """On a GH200 (wgmma) or a GB200 (tcgen05): the high-order tile with
    its sums named, bit for bit what the sums inline give over the same
    elements, a batch ending in a partial group."""
    if target.backend != 'cuda' or target.arch not in ('sm_90', 'sm_100'):
        pytest.skip('no GPU with wgmma or tcgen05')
    import numpy as np
    from harness import driver_emit
    from harness.runner import execute
    special = dataclasses.replace(target, arch=target.arch + 'a')
    machine.nvcc(special.arch)
    builds = [me._generate(me._descrs('volume', order, 's'), me._context(
        special.arch, 's', multi_element='force', **hot.HIGH,
        matrix_groups=groups, matrix_star_sums=sums))
        for sums in ('named', 'inline')]
    batch = 4099
    rng = np.random.default_rng(23)
    inputs = {}
    for op in driver_emit.collect_operands(builds[0]):
        if op.is_scalar or not op.is_source:
            continue
        key = op.alias or op.kernel_name
        if op.values is not None:
            inputs[key] = np.asarray(op.values, dtype=np.float32).reshape(
                op.shape, order='F')[None]
            continue
        rows = 1 if op.addressing == 'none' else batch
        inputs[key] = rng.standard_normal((rows, *op.shape)).astype(
            np.float32)
    got, want = (execute(gen, special, cache_root, tensorforge_include,
                         batch, inputs, runtime_timeout=300.0)
                 for gen in builds)
    assert set(got) == set(want)
    for name in want:
        assert np.array_equal(got[name], want[name]), name

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How far apart the elements' chunks of I lie in a slot of the high-order
tile's ring of them (`Options.matrix_input_stride`, `element_group.
chunk_floats`): `packed`, an element's rows of K times I's columns from the
next -- 1152 bytes at o8, a multiple of 128, so that the star bands' 16-byte
reads of a warp's elements meet in the same banks -- or `odd`, rounded up to
an odd number of sixteen bytes, 1168 at o8, each element's reads on banks of
their own.

What is checked here: the option; the rounding; the plan -- the stride taken
where I streams in chunks, on both engines, declined with the kernel's word
where I is whole, the pad in the group's shared memory; the kernel's text --
the slots, the copies and the bands' reads all at the stride, the comment
saying so; the host oracle over three trips, the last one's elements masked
past the batch, on both engines and with every copy path, bit for bit what
`packed` gives; and on a GH200 or a GB200 the tile bit for bit what `packed`
gives.
"""

from __future__ import annotations

import dataclasses
import re
import types

import pytest

import test_hiorder_tile as hot
import test_multi_element as me
import test_multi_element_async as tma
from harness import machine
from tensorforge.generators import element_group as eg

#: wgmma's tile with I in chunks, where auto takes it whole at o8.
WGMMA = {'matrix_input_chunks': 32}


def test_the_option_defaults_to_auto():
    """`auto`, the default since J7 (`test_tile_defaults_j7.py`): `odd`
    where I streams in chunks."""
    from tensorforge.common.options import (parse_matrix_input_stride,
                                            registry)
    assert registry()['matrix_input_stride'].default == 'auto'
    assert [parse_matrix_input_stride(t) for t in ('Packed', ' odd', 'AUTO')
            ] == ['packed', 'odd', 'auto']
    with pytest.raises(ValueError):
        parse_matrix_input_stride('padded')


@pytest.mark.parametrize('rows,width,size,packed,odd', [
    (32, 9, 4, 288, 292), (8, 9, 4, 72, 76), (36, 9, 4, 324, 324),
    (20, 9, 4, 180, 180), (32, 9, 8, 288, 290)])
def test_the_stride_rounds_to_an_odd_number_of_sixteen_bytes(rows, width,
                                                             size, packed,
                                                             odd):
    """o8's 32 rows of nine floats, 72 sixteen-byte units, 73 apart; o4's
    eight rows, 18 units, 19; 81 and 45 units odd already; in doubles 144
    units, 145."""
    tile = types.SimpleNamespace(chunk=rows, stride='packed')
    assert eg.chunk_floats(tile, width, size) == packed
    tile.stride = 'odd'
    floats = eg.chunk_floats(tile, width, size)
    assert floats == odd and (floats * size // 16) % 2 == 1


@pytest.mark.parametrize('arch,options,taken', [
    ('sm_100a', {}, 'odd'), ('sm_90a', WGMMA, 'odd'),
    ('sm_100a', {'matrix_input_chunks': 'whole'}, 'packed'),
    ('sm_90a', {}, 'packed')], ids=['tcgen05', 'wgmma', 'tcgen05-whole',
                                    'wgmma-whole'])
def test_the_stride_where_i_streams_in_chunks(arch, options, taken):
    """`odd` where I streams in chunks, on both engines, its pad -- 16
    bytes an element a slot, 448 at o8 -- in the group's shared memory;
    declined where I is whole, the kernel saying why."""
    asked = {**options, 'matrix_input_stride': 'odd'}
    group = hot._group(8, arch, **asked)
    tile = group.section.tile
    assert tile.stride == taken
    notes = eg.tile_notes(group, me._context(
        arch, 's', multi_element='force', **{**hot.HIGH, **asked}))
    declined = [n for n in notes if n.startswith('matrix_input_stride=')]
    plain = hot._group(8, arch, **options, matrix_input_stride='packed')
    more = (eg.shared_bytes(group.section, group.elements)
            - eg.shared_bytes(plain.section, plain.elements))
    if taken == 'odd':
        assert declined == []
        assert more == 16 * group.elements * tile.cslots == 448
    else:
        assert declined == ['matrix_input_stride=odd declined: I is whole']
        assert more == 0


@pytest.mark.parametrize('arch,options', [
    ('sm_100a', {}), ('sm_100a', {'matrix_input_issue': 'lanes'}),
    ('sm_90a', WGMMA), ('sm_90a', {**WGMMA, 'matrix_input_issue': 'elect',
                                   'matrix_input_pointers': 'trip'})],
    ids=['tcgen05-elect', 'tcgen05-lanes', 'wgmma-lane', 'wgmma-table'])
def test_the_kernel_lays_the_chunks_at_the_stride(arch, options):
    """o8: an element's chunk 292 floats from the next where `packed` has
    288 -- in the slots, the copies and the bands' reads alike, none at 288
    left -- and the comment saying so."""
    plain = tma._kernel(arch, 'volume', 8, 's', **hot.HIGH,
                        matrix_input_stride='packed', **options).get_kernel()
    src = tma._kernel(arch, 'volume', 8, 's', **hot.HIGH,
                      matrix_input_stride='odd', **options).get_kernel()
    assert len(re.findall(r'\* 288\b', plain)) == len(
        re.findall(r'\* 292\b', src)) > 0
    assert not re.search(r'\* 288\b', src)
    assert 'an element\'s chunk 1168 bytes from the next' in src


@pytest.mark.oracle
@pytest.mark.parametrize('arch,options', [
    ('sm_100a', {'matrix_input_issue': 'elect'}),
    ('sm_100a', {'matrix_input_issue': 'lanes'}),
    ('sm_90a', {'matrix_input_issue': 'lane'}),
    ('sm_90a', {'matrix_input_issue': 'elect',
                'matrix_input_pointers': 'trip'})],
    ids=['tcgen05-elect', 'tcgen05-lanes', 'wgmma-lane', 'wgmma-table'])
def test_the_stride_on_the_oracle(arch, options):
    """o4's I in chunks of eight -- 72 floats an element, 76 apart -- over
    three trips, the last one's elements masked past the batch, every copy
    path: against NumPy and without a race, bit for bit what `packed`
    gives."""
    common = dict(matrix_input_chunks=8, **options)
    _, plain = hot._on_the_oracle(arch, 4, 31, matrix_input_stride='packed',
                                  **common)
    gen, got = hot._on_the_oracle(arch, 4, 31, matrix_input_stride='odd',
                                  **common)
    assert gen.built._element_group.section.tile.stride == 'odd'
    assert (got == plain).all()


@pytest.mark.parametrize('order', [8, 12])
def test_the_stride_on_the_gpu(order, target, cache_root,
                               tensorforge_include):
    """On a GB200 (tcgen05, as the options leave its copies) or a GH200
    (wgmma, I in chunks of 32): the tile with its chunks at the odd stride,
    bit for bit what `packed` gives over the same elements, a batch ending
    in a partial group."""
    if target.backend != 'cuda' or target.arch not in ('sm_90', 'sm_100'):
        pytest.skip('no GPU with wgmma or tcgen05')
    import numpy as np
    from harness import driver_emit
    from harness.runner import execute
    special = dataclasses.replace(target, arch=target.arch + 'a')
    machine.nvcc(special.arch)
    chunks = WGMMA if special.arch == 'sm_90a' else {}
    builds = [me._generate(me._descrs('volume', order, 's'), me._context(
        special.arch, 's', multi_element='force', **hot.HIGH, **chunks,
        matrix_input_stride=stride)) for stride in ('odd', 'packed')]
    assert [g.built._element_group.section.tile.stride
            for g in builds] == ['odd', 'packed']
    batch = 4099
    rng = np.random.default_rng(37)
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

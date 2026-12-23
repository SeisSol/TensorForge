# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The high-order tile's chunks of I by every lane of the warp that stages
them (`Options.matrix_input_issue` `lanes`, `element_group.TileRows.inputs`,
`MultiElementOperators._produce_chunk_lanes`): lane `l` takes element
`l % E` of the group's `E`, its pointer loaded once a trip, and with the
other `32 // E` lanes of that element every `32 // E`-th run of 16 bytes of
each column of the chunk, an asynchronous copy a run (cp.async,
LDGSTS.E.BYPASS.128) -- where the lane `elect.sync` picks issues a bulk copy
an element's column, 378 a trip at o8, their addresses built in uniform
registers.  Each lane waits for its own copies, the warp meets, and its
first lane hands the chunk over on the slot's full side, no bytes announced.

What is checked here: the option; the plan -- `lanes` on both engines where
I streams in chunks, the engine's own issue where I is whole (the elected
lane on tcgen05, each element's lane on wgmma), with the kernel's word on
why, and no table of pointers beside it; the
kernel's text; the host oracle over three trips, the last one's elements
masked past the batch, and over two passes, against NumPy and without a
race, bit for bit what the elected lane's copies give on tcgen05 and each
element's lane's on wgmma; the build for sm_100a; and on a GB200 or a GH200
the tile bit for bit what those give.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

import test_hiorder_tile as hot
import test_multi_element as me
import test_multi_element_async as tma
from harness import machine
from tensorforge.generators import element_group as eg

#: What each engine's copies of I are compared with: auto's on each.
AGAINST = {'sm_100a': 'elect', 'sm_90a': 'lane'}


def _kernel(arch, order=8, **options):
    return tma._kernel(arch, 'volume', order, 's', **hot.HIGH, **options)


def test_the_option_takes_lanes():
    from tensorforge.common.options import (parse_matrix_input_issue,
                                            registry)
    assert registry()['matrix_input_issue'].default == 'auto'
    assert parse_matrix_input_issue(' Lanes') == 'lanes'


@pytest.mark.parametrize('arch,options,taken,notes', [
    ('sm_100a', {}, 'lanes', []),
    ('sm_90a', {'matrix_input_chunks': 32}, 'lanes', []),
    ('sm_100a', {'matrix_input_chunks': 'whole'}, 'elect',
     ['matrix_input_issue=lanes declined: I is whole, every element\'s '
      'bulk copies by the lane elect.sync picks']),
    ('sm_90a', {}, 'elect',
     ['matrix_input_issue=lanes declined: I is whole, every element\'s '
      'bulk copies by the lane elect.sync picks']),
    ('sm_100a', {'matrix_input_pointers': 'trip'}, 'lanes',
     ['matrix_input_pointers=trip declined: every lane copies a share of '
      'its own element\'s chunk, its pointer in hand'])],
    ids=['tcgen05', 'wgmma', 'tcgen05-whole', 'wgmma-whole', 'pointers'])
def test_lanes_where_i_streams_in_chunks(arch, options, taken, notes):
    """`lanes` where I streams in chunks, on both engines; where I is
    whole, the engine's own issue as `auto` takes it -- the elected lane on
    both, where on tcgen05 each element's lane's copies ran 1.34x its time
    at o6 (J7, Horizon 115998), on wgmma auto's I whole at o8 -- and no
    table of pointers under it, the kernel saying why; and what `auto`
    takes there: where I streams in chunks every lane's copies on tcgen05
    (`test_tile_defaults_j7.py`) and each element's lane on wgmma, the
    elected lane where it is whole."""
    asked = {**options, 'matrix_input_issue': 'lanes'}
    group = hot._group(8, arch, **asked)
    assert group.section.tile.inputs == taken
    assert group.section.tile.pointers == 'round'
    said = eg.tile_notes(group, me._context(
        arch, 's', multi_element='force', **{**hot.HIGH, **asked}))
    assert [n for n in said if n.startswith('matrix_input_')] == notes
    auto = hot._group(8, arch, **options).section.tile
    assert auto.inputs == (('lanes' if arch == 'sm_100a' else 'lane')
                           if auto.chunk else 'elect')


@pytest.mark.parametrize('arch', ['sm_100a', 'sm_90a'])
def test_a_declined_lanes_is_auto_s_kernel(arch):
    """o6, I whole on both engines: `lanes` asked, the kernel `auto`'s but
    for the options line and the note that says why -- the elected lane's
    copies on tcgen05, as J7 found them needed (each element's lane's ran
    1.34x their time, Horizon 115998)."""
    def text(**options):
        src = tma._kernel(arch, 'volume', 6, 's', **hot.HIGH,
                          **options).get_kernel()
        return [re.sub(r'kernel_[0-9a-f]{16}', 'kernel', line)
                for line in src.splitlines()
                if '// options:' not in line
                and 'matrix_input_issue=lanes declined' not in line]
    assert text(matrix_input_issue='lanes') == text()


@pytest.mark.parametrize('arch,options', [('sm_100a', {}),
                                          ('sm_90a',
                                           {'matrix_input_chunks': 32})],
                         ids=['tcgen05', 'wgmma'])
def test_the_lanes_text(arch, options):
    """o8, three chunks of 32, 32 and 20 rows a trip: every lane's 16-byte
    copies, 36, 36 and 27 statements -- an element's two lanes eight runs
    of a column, the last chunk's five -- where the elected lane's 378 bulk
    copies of I were; each lane its element's pointer once a trip, the
    group's first where it is masked; each lane's wait for its copies a
    round; the kernel saying so."""
    plain = _kernel(arch, matrix_input_issue='elect', **options).get_kernel()
    src = _kernel(arch, matrix_input_issue='lanes', **options).get_kernel()
    copies = len(re.findall(r'__pipeline_memcpy_async\([^;]*, 16\);', src))
    assert copies == 36 + 36 + 27
    assert not re.search(r'__pipeline_memcpy_async\([^;]*, 16\);', plain)
    assert plain.count('bulkCopyOn(') - src.count('bulkCopyOn(') == 378
    (derived,) = re.findall(r'&m0\[\((\w+) \? (\w+) : (\w+)\)\]', src)
    assert derived[2].endswith('_batchIdGroup0')
    assert (src.count('__pipeline_wait_prior(0);')
            - plain.count('__pipeline_wait_prior(0);')) == 3
    assert 'I\'s chunks by every lane, 16 bytes a copy' in src


@pytest.mark.oracle
@pytest.mark.parametrize('arch,options', [
    ('sm_100a', {'matrix_groups': 'loop'}),
    ('sm_100a', {'matrix_groups': 'unrolled'}),
    ('sm_90a', {'matrix_groups': 'loop'}),
    ('sm_90a', {'matrix_groups': 'unrolled'}),
    ('sm_90a', {'matrix_groups': 'loop', 'matrix_passes': 2})],
    ids=['tcgen05-loop', 'tcgen05-unrolled', 'wgmma-loop', 'wgmma-unrolled',
         'wgmma-passes'])
def test_lanes_on_the_oracle(arch, options):
    """o4's I in chunks of eight -- the last two rows, one run -- over three
    trips, the last one's elements masked past the batch, and over two
    passes, each reading its chunks again: against NumPy and without a
    race -- a consumer's read of a run no lane's wait landed is one -- bit
    for bit what auto's copies give on the engine."""
    common = dict(matrix_input_chunks=8, **options)
    _, plain = hot._on_the_oracle(arch, 4, 31,
                                  matrix_input_issue=AGAINST[arch], **common)
    gen, got = hot._on_the_oracle(arch, 4, 31, matrix_input_issue='lanes',
                                  **common)
    assert gen.built._element_group.section.tile.inputs == 'lanes'
    assert (got == plain).all()


@pytest.mark.toolchain
def test_the_lanes_build(tmp_path):
    """o8 built for sm_100a with `elect` and the tables in constant memory
    otherwise: I's chunks a 16-byte copy a lane's run (LDGSTS.E.BYPASS.128)
    -- 99 -- and none of them a bulk copy, 378 fewer UBLKCP."""
    counts = {}
    for issue in ('elect', 'lanes'):
        (tmp_path / issue).mkdir()
        sass, report = hot._ptxas('sm_100a', tmp_path / issue,
                                  matrix_input_issue=issue,
                                  matrix_issue='elect',
                                  tile_tables='constant')
        counts[issue] = (tma._count(sass, 'LDGSTS.E.BYPASS.128'),
                         tma._count(sass, 'UBLKCP'))
        for code in ('C7510', 'C7511', 'C7514', 'C7517', 'C7519'):
            assert code not in report, report[-2000:]
    assert counts['lanes'][0] - counts['elect'][0] == 99
    assert counts['elect'][1] - counts['lanes'][1] == 378


@pytest.mark.parametrize('order', [8, 12])
def test_lanes_on_the_gpu(order, target, cache_root, tensorforge_include):
    """On a GB200 (tcgen05) or a GH200 (wgmma, I in chunks of 32): the tile
    with every lane's copies of I, bit for bit what auto's copies give --
    the elected lane's on tcgen05, each element's lane's on wgmma -- over
    the same elements, a batch ending in a partial group."""
    if target.backend != 'cuda' or target.arch not in ('sm_90', 'sm_100'):
        pytest.skip('no GPU with wgmma or tcgen05')
    import numpy as np
    from harness import driver_emit
    from harness.runner import execute
    special = dataclasses.replace(target, arch=target.arch + 'a')
    machine.nvcc(special.arch)
    chunks = {'matrix_input_chunks': 32} if special.arch == 'sm_90a' else {}
    builds = [me._generate(me._descrs('volume', order, 's'), me._context(
        special.arch, 's', multi_element='force', **hot.HIGH, **chunks,
        matrix_input_issue=issue))
        for issue in ('lanes', AGAINST[special.arch])]
    assert [g.built._element_group.section.tile.inputs for g in builds] == [
        'lanes', AGAINST[special.arch]]
    batch = 4099
    rng = np.random.default_rng(31)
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

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The elements' pointers of the high-order tile's chunks of I once a trip
(`Options.matrix_input_pointers`, `element_group.TileRows.pointers`):
where the lane `elect.sync` picks copies I's chunks (`matrix_input_issue`
`elect`, auto's on tcgen05), every round of chunks derives every element's
pointer again, every lane alike -- its flag, the select of the group's
first element for a masked one, its pointer: two dependent global loads an
element a round.  `trip` has each element's lane load its own once a trip
into a table of the group's in shared memory (`_InputChunks.table`), 8
bytes an element, which every round reads back.

What is checked here: the option; the plan -- the table where the elected
lane copies I in chunks, on both engines, declined with a note where each
element's lane copies its own or I is whole, and its bytes in the group's
shared memory; the kernel's text -- each element's pointer derived once a
trip, read back from the table each round; the host oracle over three
trips, the last one's elements masked past the batch, against NumPy and
without a race, bit for bit what `round` gives; the build for sm_100a; and
on a GH200 or a GB200 the tile bit for bit what `round` gives.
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

#: The elected lane's copies of I in chunks on wgmma, where auto takes each
#: element's lane's and I whole at o8.
WGMMA = {'matrix_input_issue': 'elect', 'matrix_input_chunks': 32}

#: The elected lane's copies of I's chunks on tcgen05, where auto takes every
#: lane's since J7 (`test_tile_defaults_j7.py`).
TCGEN05 = {'matrix_input_issue': 'elect'}


def _kernel(arch, order=8, **options):
    return tma._kernel(arch, 'volume', order, 's', **hot.HIGH, **options)


def test_the_option_defaults_to_each_round():
    from tensorforge.common.options import (parse_matrix_input_pointers,
                                            registry)
    assert registry()['matrix_input_pointers'].default == 'round'
    assert [parse_matrix_input_pointers(t) for t in ('Round', ' trip')] == [
        'round', 'trip']
    with pytest.raises(ValueError):
        parse_matrix_input_pointers('once')


@pytest.mark.parametrize('arch,options,taken,why', [
    ('sm_100a', TCGEN05, 'trip', None),
    ('sm_100a', {'matrix_input_issue': 'lane'}, 'round',
     'each element\'s lane issues its own copies, its pointer in hand'),
    ('sm_100a', {'matrix_input_chunks': 'whole'}, 'round',
     'I is whole, copied once a trip'),
    ('sm_90a', WGMMA, 'trip', None),
    ('sm_90a', {'matrix_input_chunks': 32}, 'round',
     'each element\'s lane issues its own copies, its pointer in hand')],
    ids=['tcgen05', 'tcgen05-lane', 'tcgen05-whole', 'wgmma-elect',
         'wgmma-lane'])
def test_the_table_where_the_elected_lane_copies_chunks(arch, options, taken,
                                                       why):
    """`trip` taken where the elected lane copies I in chunks -- asked for
    on both engines -- and declined with the kernel's word on why
    elsewhere; the table's 8 bytes an element in the group's shared
    memory."""
    asked = {**options, 'matrix_input_pointers': 'trip'}
    group = hot._group(8, arch, **asked)
    assert group.section.tile.pointers == taken
    notes = eg.tile_notes(group, me._context(
        arch, 's', multi_element='force', **{**hot.HIGH, **asked}))
    declined = [n for n in notes if n.startswith('matrix_input_pointers=')]
    if why is None:
        assert declined == []
        plain = hot._group(8, arch, **options)
        assert plain.section.tile.pointers == 'round'
        assert (eg.shared_bytes(group.section, group.elements)
                - eg.shared_bytes(plain.section, plain.elements)
                == 8 * group.elements)
    else:
        assert declined == [f'matrix_input_pointers=trip declined: {why}']


@pytest.mark.parametrize('arch,options', [('sm_100a', TCGEN05),
                                          ('sm_90a', WGMMA)],
                         ids=['tcgen05', 'wgmma'])
def test_each_pointer_derived_once_a_trip(arch, options):
    """o8, three chunks of I a trip: each element's pointer to I derived
    once a trip, by its own lane into the table -- the flag and the select
    of the group's first element with it -- where `round` derives all
    fourteen again each round; every round reading the fourteen back."""
    plain = _kernel(arch, **options).get_kernel()
    src = _kernel(arch, matrix_input_pointers='trip', **options).get_kernel()
    rounds = 3
    assert len(re.findall(r'&m0\[\(', plain)) == 14 * rounds
    # The lane's own element, or the group's first where it is masked.
    (derived,) = re.findall(r'&m0\[\((\w+) \? (\w+) : (\w+)\)\]', src)
    assert derived[2].endswith('_batchIdGroup0')
    assert src.count('reinterpret_cast<int64_t>(') == 1
    assert len(re.findall(r'reinterpret_cast<const float\*>\(\w+\)',
                          src)) == 14 * rounds
    assert ('the elements\' pointers loaded once a trip into a table every '
            'round reads') in src


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_table_on_the_oracle(arch, groups):
    """o4's I in chunks of eight over three trips, the last one's elements
    masked past the batch: the table filled each trip -- a masked element's
    entry the group's first element's pointer -- and read back each round,
    against NumPy and without a race, bit for bit what `round` gives."""
    options = dict(matrix_input_issue='elect', matrix_input_chunks=8,
                   matrix_groups=groups)
    _, plain = hot._on_the_oracle(arch, 4, 31, **options)
    gen, got = hot._on_the_oracle(arch, 4, 31, matrix_input_pointers='trip',
                                  **options)
    assert gen.built._element_group.section.tile.pointers == 'trip'
    assert (got == plain).all()


@pytest.mark.toolchain
def test_the_table_builds(tmp_path):
    """o8 built for sm_100a with `elect` and the tables in constant memory:
    the elements' pointers -- the kernel's 64-bit global loads -- once a
    trip, where `round` loads them each of the three rounds: at least the
    two later rounds' fourteen fewer (44 against 6 with nvcc 13.5)."""
    loads = {}
    for pointers in ('round', 'trip'):
        (tmp_path / pointers).mkdir()
        sass, report = hot._ptxas('sm_100a', tmp_path / pointers,
                                  matrix_input_pointers=pointers,
                                  matrix_issue='elect',
                                  tile_tables='constant', **TCGEN05)
        loads[pointers] = len(re.findall(r'\bLDG\.E\.64\b', sass))
        for code in ('C7510', 'C7511', 'C7514', 'C7517', 'C7519'):
            assert code not in report, report[-2000:]
    assert loads['round'] - loads['trip'] >= 14 * (3 - 1)


@pytest.mark.parametrize('order', [8, 12])
def test_the_table_on_the_gpu(order, target, cache_root,
                              tensorforge_include):
    """On a GB200 (tcgen05, the elected lane's copies asked for) or a GH200
    (wgmma, asked for, I in chunks): the tile with its pointers
    once a trip, bit for bit what `round` gives over the same elements, a
    batch ending in a partial group."""
    if target.backend != 'cuda' or target.arch not in ('sm_90', 'sm_100'):
        pytest.skip('no GPU with wgmma or tcgen05')
    import numpy as np
    from harness import driver_emit
    from harness.runner import execute
    special = dataclasses.replace(target, arch=target.arch + 'a')
    machine.nvcc(special.arch)
    options = WGMMA if special.arch == 'sm_90a' else TCGEN05
    builds = [me._generate(me._descrs('volume', order, 's'), me._context(
        special.arch, 's', multi_element='force', **hot.HIGH, **options,
        matrix_input_pointers=pointers)) for pointers in ('trip', 'round')]
    assert [g.built._element_group.section.tile.pointers
            for g in builds] == ['trip', 'round']
    batch = 4099
    rng = np.random.default_rng(29)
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

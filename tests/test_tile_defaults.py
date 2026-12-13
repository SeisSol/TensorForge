# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The high-order tile's defaults after J6b (Horizon 115402, Vista 1186668):
the folded star's sums named where few rows of K lie past the contraction
(`Options.matrix_star_sums` `auto`, `element_group.star_sums`), and on
tcgen05 the mma warp's issue by the lane elect.sync picks with the group
loop's tables in constant memory (`Options.matrix_issue` and
`Options.tile_tables` `auto`) -- wgmma's tile as it was.

What is checked here: the options' defaults; the star sums' rule at its
threshold, a contraction just under and just over a tenth of it past it,
and at the orders' own; the kernel's word on the choice and its reason,
and none outside the tile, which keeps its sums inline; the issue and the
tables each engine takes, and no note on wgmma for `auto`.
"""

from __future__ import annotations

import types

import pytest

import test_hiorder_tile as hot
import test_multi_element as me
import test_multi_element_async as tma
from tensorforge.generators import element_group as eg

#: A context whose options ask `auto` of the star sums.
AUTO = types.SimpleNamespace(get_user_options=lambda: types.SimpleNamespace(
    matrix_star_sums='auto'))


def _step(rows, start=0):
    """A folded star step whose products contract `rows` rows of K."""
    return types.SimpleNamespace(products=[types.SimpleNamespace(
        depth=(start, start + rows))])


def test_the_options_default_to_auto():
    from tensorforge.common.options import (parse_matrix_issue,
                                            parse_tile_tables, registry)
    for name in ('matrix_star_sums', 'matrix_issue', 'tile_tables'):
        assert registry()[name].default == 'auto'
    assert parse_matrix_issue(' Auto') == 'auto'
    assert parse_tile_tables('auto') == 'auto'


@pytest.mark.parametrize('rows,past,form', [
    (65, 7, 'inline'), (73, 7, 'named'), (35, 5, 'inline'), (10, 6, 'inline'),
    (84, 4, 'named'), (165, 3, 'named'), (286, 2, 'named'), (56, 0, 'named'),
    (120, 0, 'named')])
def test_the_star_sums_rule_at_its_threshold(rows, past, form):
    """`auto` in the tile: named unless the rows of K past the contraction,
    to the end of its last block of eight, are more than a tenth of it --
    65 rows (seven past, 10.8 %) inline and 73 (seven past, 9.6 %) named,
    either side of the threshold; the volume's 35 at o6 inline, o4's 10
    too; 84, 165 and 286 from o8 on named, and the fluxes' whole blocks."""
    step = _step(rows, start=3)
    assert eg.star_rows(step) == (rows, past)
    tile = types.SimpleNamespace(tile=types.SimpleNamespace(split='3xtf32'))
    assert eg.star_sums(tile, step, AUTO) == form
    assert eg.star_sums(types.SimpleNamespace(tile=None), step,
                        AUTO) == 'inline'


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_tile_says_how_it_writes_its_sums(arch):
    """The kernel's word: at o6 inline, five rows past 35, more than a
    tenth; at o8 named, four past 84; as asked where the options ask; and
    outside the tile no word, its sums inline as before."""
    notes = {}
    for order, options in ((6, {}), (8, {}), (6, {'matrix_star_sums':
                                                  'named'})):
        src = tma._kernel(arch, 'volume', order, 's', **hot.HIGH,
                          **options).get_kernel()
        (note,) = [line.strip() for line in src.splitlines()
                   if line.strip().startswith('// star step:')]
        notes[order, bool(options)] = note
    assert notes[6, False].endswith(
        '; its sums inline: 5 rows of K past the 35 it contracts, more than '
        'a tenth of them (`matrix_star_sums` `auto`)')
    assert notes[8, False].endswith(
        '; its sums named: 4 rows of K past the 84 it contracts, a tenth of '
        'them or fewer (`matrix_star_sums` `auto`)')
    assert notes[6, True].endswith('; its sums named, as asked')
    if arch == 'sm_100a':
        src = tma._kernel(arch, 'volume', 8, 's', matrix_star='engine',
                          matrix_ring='prepared').get_kernel()
        (note,) = [line for line in src.splitlines()
                   if '// star step:' in line]
        assert 'its sums' not in note


@pytest.mark.parametrize('groups,issue,tables', [('loop', 'elect',
                                                  'constant'),
                                                 ('unrolled', 'elect',
                                                  'device')])
def test_tcgen05_s_tile_elects_its_issue(groups, issue, tables):
    """tcgen05 as `auto` leaves it: the elected lane's issue, the group
    loop's tables in constant memory (none where the blocks are written
    out); what the options ask where they ask."""
    tile = hot._group(8, 'sm_100a', matrix_groups=groups).section.tile
    assert (tile.issue, tile.tables) == (issue, tables)
    asked = hot._group(8, 'sm_100a', matrix_groups=groups,
                       matrix_issue='thread', tile_tables='device')
    assert (asked.section.tile.issue, asked.section.tile.tables) == (
        'thread', 'device')


def test_wgmma_s_tile_as_it_was():
    """wgmma under `auto`: the warpgroup's issue, the tables in global
    memory, and no word of either declined -- which an option asked for
    still gets."""
    for groups in ('loop', 'unrolled'):
        group = hot._group(8, 'sm_90a', matrix_groups=groups)
        assert (group.section.tile.issue, group.section.tile.tables) == (
            'thread', 'device')
        notes = eg.tile_notes(group, me._context(
            'sm_90a', 's', multi_element='force',
            **{**hot.HIGH, 'matrix_groups': groups}))
        assert not [n for n in notes if 'declined' in n]
    asked = {'matrix_issue': 'elect', 'tile_tables': 'constant'}
    notes = eg.tile_notes(hot._group(8, 'sm_90a', **asked), me._context(
        'sm_90a', 's', multi_element='force', **{**hot.HIGH, **asked}))
    assert [n.split(':')[0] for n in notes if 'declined' in n] == [
        'matrix_issue=elect declined', 'tile_tables=constant declined']

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The room an operand's copy in shared memory is given, for each kind of copy
there is.

`GlbToShrLoader` copies an operand as memory holds it -- its whole box, or the
stored entries of a compressed one --, into rows with a pad behind them
(`Options.stage_row_bytes`), or cell by cell, where a product is stated to take
the operand transposed (`GemmDescr(trans_b=True)`; yateto states the axes, and
the copy stays as the operand lies).  A compressed operand was given the room
of its stored entries in every case, and the cell-by-cell copy wrote its whole
box: `C = A B^T` with 45 of 81 cells stored reached 36 elements into the stage
of the product behind it.  And that product was wrong itself, because its
reader looked for the entries where the pattern has them.

The room is now what the copy fills (`_filled`), and a compressed operand is
copied as it lies whichever way it is taken.
"""

from __future__ import annotations

import pytest

from small_lists import Operations, transfers

N = 9
#: Two blocks on the diagonal: 45 cells of 81.
BLOCKS = [(i, j) for j in range(N) for i in range(N) if (i < 6) == (j < 6)]

#: The cells `B` holds, whether the product takes it transposed, the options,
#: and the elements its copy fills.
KINDS = {
    'its box': (None, False, {}, N * N),
    'its box in padded rows': (None, False, {'stage_row_bytes': 128}, 16 * N),
    'its box cell by cell': (None, True, {}, N * N),
    'its entries': (BLOCKS, False, {}, len(BLOCKS)),
    'its entries transposed': (BLOCKS, True, {}, len(BLOCKS)),
}


def _products(cells, transposed):
    """`C = A B` and `D = A E` behind it, whose stage is the next one."""
    ops = Operations(shapes={name: (N, N) for name in 'ABCDE'},
                     cells={'B': cells} if cells else {})
    ops.product('C', 'A', 'B', permuted='B' if transposed else ())
    ops.product('D', 'A', 'E')
    return ops


@pytest.mark.parametrize('kind', KINDS)
def test_a_copy_has_the_room_it_fills(kind):
    cells, transposed, options, filled = KINDS[kind]
    ops = _products(cells, transposed)
    [copy] = transfers(ops.build('sm_90', **options), ops.tensors['B'])
    assert copy._shm_volume == filled


@pytest.mark.parametrize('kind', KINDS)
def test_and_leaves_the_next_one_alone(kind):
    """Both products are NumPy's, and no two accesses of shared memory meet
    without a barrier between them, as an overrun meets the next copy."""
    cells, transposed, options, _ = KINDS[kind]
    races = []
    assert _products(cells, transposed).wrong('sm_90', races=races,
                                              **options) == {}
    assert races == []


@pytest.mark.parametrize('arch', ['sm_80', 'sm_100', 'sm_120'])
def test_the_transposed_entries_on_the_other_parts(arch):
    assert _products(BLOCKS, True).wrong(arch) == {}


def test_an_operand_taken_both_ways_is_copied_once():
    """The copy is the same whichever way it is read, and so either product
    may make it."""
    for first, second in ((('B',), ()), ((), ('B',))):
        ops = Operations(shapes={name: (N, N) for name in 'ABCD'},
                         cells={'B': BLOCKS})
        ops.product('C', 'A', 'B', permuted=first)
        ops.product('D', 'A', 'B', permuted=second)
        assert len(transfers(ops.build('sm_90'), ops.tensors['B'])) == 1
        assert ops.wrong('sm_90') == {}

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which rows of a sparse pattern one address reads
(`SparsityPattern.runs_in`), and where each entry of a box lies
(`SparsityPattern.places_in`).

Held against what the pattern says of one entry at a time, on patterns drawn
at random; and by example what a rotation of the stresses and velocities comes
to, two blocks along the diagonal, stored by its columns and by its rows.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import (BoundingBoxSPP, FullSPP, ListSPP,
                                           MaskSPP, Run)

DRAWS = 1500


def _blocks(draw, shape):
    """A mask of up to three blocks, at times with an entry more or less."""
    mask = np.zeros(shape, dtype=bool, order='F')
    for _ in range(draw.choice([1, 1, 2, 3])):
        ends = [np.sort(draw.integers(0, extent + 1, 2)) for extent in shape]
        mask[tuple(slice(*end) for end in ends)] = True
    if draw.random() < 0.3:
        at = tuple(draw.integers(0, shape))
        mask[at] = not mask[at]
    return mask


def _pattern(draw):
    """A pattern of any kind and its shape."""
    shape = tuple(int(n) for n in draw.integers(2, 7, draw.integers(1, 4)))
    kind = draw.integers(6)
    if kind == 0:
        return FullSPP(shape), shape
    if kind == 1:
        ends = [np.sort(draw.choice(extent + 1, 2, replace=False)).tolist()
                for extent in shape]
        return BoundingBoxSPP(BoundingBox(*map(list, zip(*ends)))), shape
    mask = _blocks(draw, shape)
    if kind == 2:
        return MaskSPP(mask), shape
    cells = [tuple(cell) for cell in np.argwhere(mask).tolist()]
    if kind == 3:                                  # the first axis fastest
        cells.sort(key=lambda cell: cell[::-1])
    elif kind == 4:                                # in no order
        cells = [cells[i] for i in draw.permutation(len(cells))]
    return ListSPP(cells, shape), shape


def _box(draw, spp, shape):
    """A box in it, at times one of no extent, or one that reaches past it;
    every other time a small one that begins at an entry."""
    stored = spp.entries_in([0] * len(shape), shape)
    if stored and draw.random() < 0.5:
        lower = stored[draw.integers(len(stored))]
        return list(lower), [low + int(draw.integers(1, 4)) for low in lower]
    ends = [np.sort(draw.integers(0, extent + 2, 2)) for extent in shape]
    return ([int(low) for low, _ in ends], [int(high) for _, high in ends])


def _asked(spp, lower, upper):
    """The place of every entry of the box that is stored, one by one."""
    return {index: spp.linear_index(index)
            for index in itertools.product(*map(range, lower, upper))
            if spp.is_nz(index)}


def test_an_entry_of_a_box_lies_where_the_pattern_says():
    draw, stored = np.random.default_rng(8), 0
    for _ in range(DRAWS):
        spp, shape = _pattern(draw)
        lower, upper = _box(draw, spp, shape)
        asked = _asked(spp, lower, upper)
        places = spp.places_in(lower, upper)
        assert places.shape == tuple(u - l for l, u in zip(lower, upper))
        for at, place in np.ndenumerate(places):
            index = tuple(l + i for l, i in zip(lower, at))
            assert place == asked.get(index, -1), (index, shape)
        stored += len(asked)
    assert stored


def _one_sum(places, box):
    """Whether entries lie at all the places of `box`, and at a sum of steps:
    as the best such sum says, by least squares."""
    if set(places) != set(itertools.product(*box)):
        return False
    ways = np.array([(1, *index) for index in places], dtype=float)
    memory = np.array(list(places.values()), dtype=float)
    steps = np.linalg.lstsq(ways, memory, rcond=None)[0]
    return np.abs(ways @ steps - memory).max() < 1e-6


@pytest.mark.parametrize('apart', [True, False])
def test_the_runs_of_a_box_read_all_that_is_stored(apart):
    """Every row that has entries is in one run, which finds each of them;
    and there are none only where a row alone is no sum of steps."""
    draw = np.random.default_rng(31)
    none = several = spread = 0
    for _ in range(DRAWS):
        spp, shape = _pattern(draw)
        lower, upper = _box(draw, spp, shape)
        axis = int(draw.integers(len(shape)))
        others = [range(l, u) for a, (l, u) in enumerate(zip(lower, upper))
                  if a != axis]
        rows = {}
        for index, place in _asked(spp, lower, upper).items():
            rest = index[:axis] + index[axis + 1:]
            rows.setdefault(index[axis], {})[rest] = place
        runs = spp.runs_in(lower, upper, axis, apart=apart)
        if runs is None:
            assert not all(_one_sum(row, others) for row in rows.values())
            none += 1
            continue
        read = []
        for run in runs:
            assert run.first < run.end
            assert apart or run.steps[axis] == 1
            assert {type(n) for n in (*run[:3], *run.steps)} == {int}
            corner = list(lower)
            corner[axis] = run.first
            for row in range(run.first, run.end):
                read.append(row)
                assert set(rows[row]) == set(itertools.product(*others))
                for rest, place in rows[row].items():
                    index = rest[:axis] + (row,) + rest[axis:]
                    assert place == run.place + sum(
                        step * (i - low) for step, i, low
                        in zip(run.steps, index, corner))
        assert read == sorted(rows)
        # as few as they go into: no two that lie side by side are one
        for one, two in zip(runs, runs[1:]):
            assert not (one.end == two.first and one.steps == two.steps
                        and two.place - one.place
                        == one.steps[axis] * (two.first - one.first))
        several += len(runs) > 1
        spread += any(run.steps[axis] != 1 for run in runs)
    assert none > 50 and several > 10, (none, several)
    assert (spread > 10) if apart else not spread, spread


# -- by example ------------------------------------------------------------- #

#: Two blocks along the diagonal, 6 x 6 and 3 x 3, by columns.
ROTATION = [(r, c) for c in range(6) for r in range(6)] + [
    (r, c) for c in range(6, 9) for r in range(6, 9)]


def test_a_block_stored_by_its_columns_is_one_run():
    spp = ListSPP(ROTATION, (9, 9))
    assert spp.runs_in((0, 0), (6, 6), 0) == [Run(0, 6, 0, (1, 6))]
    # The rows below it hold nothing in these columns.
    assert spp.runs_in((0, 0), (9, 6), 0) == [Run(0, 6, 0, (1, 6))]
    assert spp.runs_in((0, 6), (9, 9), 0) == [Run(6, 9, 36, (1, 3))]
    # Of one column there is no step to the next.
    assert spp.runs_in((0, 7), (9, 8), 0) == [Run(6, 9, 39, (1, 0))]


def test_a_block_stored_by_its_rows_is_one_run_of_rows_apart():
    spp = ListSPP([(c, r) for r, c in ROTATION], (9, 9))
    assert spp.runs_in((0, 0), (6, 6), 0) == [Run(0, 6, 0, (6, 1))]
    assert spp.runs_in((0, 0), (6, 6), 0, apart=False) == [
        Run(row, row + 1, 6 * row, (1, 1)) for row in range(6)]


def test_no_run_reads_a_row_that_lacks_an_entry_of_the_box():
    """Both blocks at once: no row has an entry in every column."""
    spp = ListSPP(ROTATION, (9, 9))
    assert spp.runs_in((0, 0), (9, 9), 0) is None
    assert spp.runs_in((0, 5), (9, 7), 0) is None
    diagonal = ListSPP([(i, i) for i in range(9)], (9, 9))
    assert diagonal.runs_in((0, 0), (9, 9), 0) is None
    assert diagonal.runs_in((0, 4), (9, 5), 0) == [Run(4, 5, 4, (1, 0))]


def test_a_row_that_no_step_leads_along_is_no_run():
    """Rows 0 and 1 of three columns, the last entry of row 0 stored behind
    row 1."""
    spp = ListSPP([(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (0, 2)], (2, 3))
    assert spp.runs_in((0, 0), (2, 3), 0) is None
    assert spp.runs_in((1, 0), (2, 3), 0) == [Run(1, 2, 2, (1, 1))]
    assert spp.runs_in((0, 0), (2, 2), 0) == [Run(0, 2, 0, (2, 1))]


def test_rows_with_steps_of_their_own_are_runs_of_their_own():
    spp = ListSPP([(0, 0), (1, 0), (1, 1), (0, 1)], (2, 2))
    for apart in (True, False):
        assert spp.runs_in((0, 0), (2, 2), 0, apart=apart) == [
            Run(0, 1, 0, (1, 3)), Run(1, 2, 1, (1, 1))]


def test_a_box_in_which_nothing_is_stored_has_no_runs():
    spp = ListSPP(ROTATION, (9, 9))
    assert spp.runs_in((6, 0), (9, 6), 0) == []
    assert spp.runs_in((0, 0), (9, 0), 0) == []

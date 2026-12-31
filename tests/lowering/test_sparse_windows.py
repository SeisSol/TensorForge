# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand stored by its nonzeros that the lanes read in a loop.

Its rows are the lanes' and its columns a loop's, or several loops'.  Where
one address reaches all the entries of that window, by a step for every loop
(`SparsityPattern.runs_in`), they are read at it: a block of a rotation, by
its columns or by its rows.  Where none does, each trip picks the entry it is
at, by a branch for every one of them -- which on Intel is written out trip
by trip (`Options.write_out_picks`).  IGC keeps such a loop, and sends the
lanes past the last row on ahead of the others into the broadcasts behind it:
SeisSol's tractions of a fault face were wrong by that on the Max 1550.

Held against NumPy on the host oracle, with every lane in lockstep: which it
computes right either way, so the text is looked at as well.
"""
from __future__ import annotations

import re

import pytest

import esimd_text
from harness import oracle
from small_lists import Operations
from tensorforge.common.basic_types import Datatype

#: Two blocks along the diagonal, 6 x 6 and 3 x 3, by columns: how stresses
#: and velocities turn into a face's system.
BLOCKS = [(r, c) for c in range(6) for r in range(6)] + [
    (r, c) for c in range(6, 9) for r in range(6, 9)]
BY_ROWS = [(c, r) for r, c in BLOCKS]
#: No rule to it.
RAGGED = [(r, c) for c in range(9) for r in range(9)
          if (r * r + 3 * c) % 7 < 3]
#: Three rows, none, and three more.
SPLIT = [(r, c) for c in range(9) for r in (0, 1, 2, 5, 6, 7)]


def _operations(cells, constants='W D', **how):
    return Operations(
        temporaries='T', constants=constants, datatype=Datatype.F32,
        shapes={name: (9, 9) for name in 'RDTBPS'} | {'W': (10, 9),
                                                      'Q': (10, 9)},
        cells={'R': cells, 'D': [(i, i) for i in range(9)]}, **how)


def _turned(cells, first=0, end=9, **how):
    """`Q = W (R D)`: the rows `first` to `end - 1` and as many columns of
    `R` alone, into a temporary that all lanes read then."""
    ops = _operations(cells, **how)
    window = first, end
    ops.windowed('T', 'R', 'D', rows=window, columns=window, inner=window)
    ops.windowed('Q', 'W', 'T')
    return ops


def _summed(cells, **how):
    """`P += R B`: a sum over its columns."""
    ops = _operations(cells, **how)
    ops.windowed('P', 'R', 'B', add=True)
    return ops


def _twice(cells, **how):
    """`P = d R; S = R B`."""
    ops = _operations(cells, **how)
    ops.scaled('P', 'R', 'D', (0, 0))
    ops.windowed('S', 'R', 'B')
    return ops


#: By name: the list, and whether one address reaches all that it reads.
LISTS = {
    'a block by columns': (lambda **how: _turned(BLOCKS, 0, 6, **how), True),
    'a block by rows': (lambda **how: _turned(BY_ROWS, 0, 6, **how), True),
    'the other block': (lambda **how: _turned(BLOCKS, 6, 9, **how), True),
    'rows with a gap': (lambda **how: _turned(SPLIT, **how), True),
    'a sum over a gap': (lambda **how: _summed(SPLIT, **how), True),
    'both blocks': (lambda **how: _turned(BLOCKS, **how), False),
    'both by rows': (lambda **how: _turned(BY_ROWS, **how), False),
    'a sum over both': (lambda **how: _summed(BLOCKS, **how), False),
    'read twice': (lambda **how: _twice(BLOCKS, **how), False),
    'no rule': (lambda **how: _turned(RAGGED, **how), False),
}

TARGETS = [('sm_90a', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi'),
           ('pvc', 'acpp')]


def _built(ops, arch, backend, **options):
    if backend == 'cuda':
        options.setdefault('multi_element', 'off')
    return ops.build(arch, backend=backend, **options)


def _picks(gen):
    """The branches in the text of `gen` that ask which trip of a loop it is,
    and how often it reads `R`, or its copy."""
    text = gen.get_kernel()
    loops = set(re.findall(r'\bfor \(\w+ (\w+) = ', text))
    asked = re.findall(r'\bif \(\(*(\w+) == \d+\)', text)
    operator, = {op.tensor.name for d in gen.descr_list for op in d.ops
                 if op is not None and op.tensor.alias == 'R'}
    reads = re.findall(rf'= \w*glb_{operator}\[', text)
    return [name for name in asked if name in loops], len(reads)


def _right(ops, gen):
    races = []
    assert ops.wrong_in(gen, races=races, within=1e-5) == {}
    assert not races, races[0]


every_list = pytest.mark.parametrize('name', LISTS)
every_target = pytest.mark.parametrize('arch,backend', TARGETS)


@every_target
@every_list
def test_the_lanes_have_the_operands_numbers(name, arch, backend,
                                             monkeypatch):
    """Of each element's own and of one that the batch shares: of that no
    lane reads a cell which the storage has not."""
    make, _ = LISTS[name]
    ops = make()
    _right(ops, _built(ops, arch, backend))
    ops = make(constants='W D R')
    gen = _built(ops, arch, backend)
    seen = oracle.watched(monkeypatch)
    _right(ops, gen)
    operator = ops.tensors['R']
    assert seen[operator.name] <= set(range(operator.storage_volume()))


@every_target
@every_list
def test_an_entry_is_picked_only_where_no_address_reaches_it(name, arch,
                                                             backend):
    make, reached = LISTS[name]
    picks, reads = _picks(_built(make(), arch, backend))
    assert bool(picks) is not (reached or arch == 'pvc')
    if reached and backend == 'cuda' and 'sum' not in name:
        # one for all of a run of rows
        assert reads == (2 if 'gap' in name else 1)


@every_target
def test_the_option_writes_out_what_picks(arch, backend):
    """On any target and on none: the numbers are the same."""
    make, _ = LISTS['both blocks']
    for asked in (True, False):
        ops = make()
        gen = _built(ops, arch, backend, write_out_picks=asked)
        assert bool(_picks(gen)[0]) is not asked
        _right(ops, gen)


@every_list
def test_the_explicit_vector_takes_rows_that_lie_side_by_side(name):
    """The lanes are one register, which one read fills from one run of
    memory: a block that is stored by its rows is as many reads as rows."""
    make, _ = LISTS[name]
    gen = make().build('pvc', backend='esimd')
    worst = esimd_text.deviations(make().descriptions, gen)
    assert worst and max(worst.values()) < 1e-12, worst

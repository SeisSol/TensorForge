# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which lane is at which cell of a tensor in the memory the lanes share.

An access says it of itself (`Symbol.cell_lanes`, `Access.cells`): for every
dimension the lanes share, the rows each of them has.  Two accesses of one
tensor compare what they say (`pir.core.one_lane`): where they agree, a cell
is one lane's in both, and the order of that lane's own program is the order
of the two.  Where they do not, a barrier has to stand between them
(`pir.barriers`; `test_pir_barriers`, "A cell of global memory two lanes are
at").  Two stores wait where both say it and do not agree
(`pir.core.other_lanes`), in shared memory as well.

A claim is worth what the address makes of it, so it is held against the
address here, lane by lane.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pytest

from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (INDEX, Access, BufferType, CellAxis,
                                          Effect, MemSpace, Op, ScalarType,
                                          one_lane, other_lanes)
from tensorforge.backend.symbol import (DataView, LeadIndex, Symbol,
                                        SymbolType)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import Tensor

ROWS, COLUMNS = 128, 40


def _symbol(lower=(0, 0), stype=SymbolType.Global):
    """A tensor stored over its box, from `lower` on."""
    tensor = Tensor([ROWS, COLUMNS], Addressing.STRIDED,
                    BoundingBox(list(lower), [ROWS, COLUMNS]), alias='t',
                    datatype=Datatype.F32)
    symbol = Symbol('glb', stype, tensor)
    symbol.data_view = DataView(shape=tensor.get_actual_shape(), permute=None,
                                bbox=tensor.get_bbox(), owner=tensor)
    return symbol


def _address(symbol, index, lane):
    text = symbol.access_address(Context('sm_86', 'cuda', Datatype.F32), index)
    return eval(text.replace('threadIdx.x', str(lane)).replace('/', '//'))


def _share(axis, lane):
    """The rows of `axis`'s dimension lane `lane` has, by the claim."""
    span = axis.width * axis.block
    start = axis.first + axis.width * ((lane // axis.stride) % axis.block)
    return {(start + c) % span for c in range(axis.width)}


#: The index, the box's lower corner, how many lanes, and the claim.
INDICES = [
    ([LeadIndex(0, 32, 1), 3], (0, 0), 32, (CellAxis(0, 1, 32),)),
    ([LeadIndex(1, 32, 1), 3], (0, 0), 32, (CellAxis(0, 1, 32),)),
    ([LeadIndex(0, 32, 1, offset=8), 3], (0, 0), 32,
     (CellAxis(0, 1, 32, first=8),)),
    ([LeadIndex(1, 32, 1, offset=40), 3], (0, 0), 32,
     (CellAxis(0, 1, 32, first=8),)),
    ([LeadIndex(1, 32, 1), 3], (20, 0), 32, (CellAxis(0, 1, 32, first=12),)),
    ([LeadIndex(1, 32, 1, offset=20), 5], (20, 2), 32,
     (CellAxis(0, 1, 32),)),
    ([LeadIndex(1, 16, 1, width=2), 3], (0, 0), 16,
     (CellAxis(0, 1, 16, width=2),)),
    ([LeadIndex(1, 16, 1, width=2, offset=40), 3], (0, 0), 16,
     (CellAxis(0, 1, 16, width=2, first=8),)),
    ([7, LeadIndex(0, 32, 1, offset=1)], (4, 0), 32,
     (CellAxis(1, 124, 32, first=1),)),
    ([LeadIndex(1, 16, 1), LeadIndex(3, 2, 16)], (0, 0), 32,
     (CellAxis(0, 1, 16), CellAxis(1, 128, 2, stride=16))),
    ([LeadIndex(5, 1, 1), 3], (0, 0), 32, ()),
    ([5, 3], (0, 0), 32, ()),
]


@pytest.mark.parametrize('index,lower,lanes,claim', INDICES, ids=[
    'rows', 'second-round', 'from-8', 'from-40', 'box-from-20',
    'box-and-slice', 'pairs', 'pairs-from-40', 'columns', 'two-axes',
    'one-lane-a-block', 'one-cell'])
def test_a_claim_is_where_the_address_takes_each_lane(index, lower, lanes,
                                                      claim):
    symbol = _symbol(lower)
    assert symbol.cell_lanes(index) == claim
    extents = [ROWS - lower[0], COLUMNS - lower[1]]
    for lane in range(lanes):
        address = _address(symbol, index, lane)
        for axis in claim:
            row = address // axis.step % extents[axis.dim]
            assert row % (axis.width * axis.block) in _share(axis, lane), (
                f'lane {lane} is at row {row} of dimension {axis.dim}')


def test_an_index_that_does_not_say_claims_nothing():
    """An address handed over as a value, whose rows only the kernel knows, an
    addend of the same kind, and an operand no tensor describes."""
    b = IRBuilder(fptype=Datatype.F32)
    row = b.thread_id('x')
    symbol = _symbol()
    assert symbol.cell_lanes([LeadIndex(0, 32, 1, vaddr=row), 3]) is None
    assert symbol.cell_lanes([LeadIndex(0, 32, 1), 3], shift=row) is None
    bare = Symbol('glb', SymbolType.Global, symbol.obj)
    bare.data_view = None
    assert bare.cell_lanes([LeadIndex(0, 32, 1), 3]) is None


@pytest.mark.parametrize('stype,claim', [
    (SymbolType.Global, (CellAxis(0, 1, 32),)),
    (SymbolType.SharedMem, (CellAxis(0, 1, 32),)),
    (SymbolType.Register, None)], ids=['global', 'shared', 'register'])
def test_the_memory_the_lanes_share_is_asked(stype, claim):
    """A register is its lane's."""
    assert _symbol(stype=stype).cell_lanes([LeadIndex(0, 32, 1), 3]) == claim


# --------------------------------------------------------------------------- #
# Two claims
# --------------------------------------------------------------------------- #

CLAIMS = {
    'rows': (CellAxis(0, 1, 32),),
    'from-8': (CellAxis(0, 1, 32, first=8),),
    'half': (CellAxis(0, 1, 16),),
    'pairs': (CellAxis(0, 1, 16, width=2),),
    'columns': (CellAxis(1, 128, 32),),
    'both': (CellAxis(0, 1, 16), CellAxis(1, 128, 2, stride=16)),
    'one-cell': (),
}


def _cells(claim, lane, grid=(64, 64)):
    """The cells of a 64 by 64 tensor `lane` may be at, by `claim`."""
    rows = [range(n) for n in grid]
    for axis in claim:
        rows[axis.dim] = [r for r in range(grid[axis.dim])
                          if r % (axis.width * axis.block)
                          in _share(axis, lane)]
    return set(product(*rows))


@pytest.mark.parametrize('lanes,apart', [(16, 6), (32, 4)])
def test_one_lane_is_no_two_lanes_at_a_cell(lanes, apart):
    """`one_lane` against the cells themselves, for every pair of claims.  It
    says yes to a claim met with itself, where no cell is one lane's in the
    first access and another's in the second; and to no other pair, though
    with 16 lanes the rows of rounds of 32 and those of rounds of 16 are
    the same lanes'."""
    at = {name: [_cells(claim, lane) for lane in range(lanes)]
          for name, claim in CLAIMS.items()}
    alone = {(a, b) for a in CLAIMS for b in CLAIMS
             if not any(at[a][k] & at[b][n] for k in range(lanes)
                        for n in range(lanes) if k != n)}
    said = {(a, b) for a in CLAIMS for b in CLAIMS
            if one_lane(CLAIMS[a], CLAIMS[b], lanes)}
    assert said == {(a, b) for a, b in alone if a == b}
    assert len(said) == apart


@pytest.mark.parametrize('lanes', [16, 32])
def test_a_store_waits_wherever_another_lane_may_be_late(lanes):
    """`other_lanes` against the cells themselves.  A lane spoils what is
    stored where it stores the cell first and another one stores it behind:
    late with its own, it leaves the older number.  Two claims alike have no
    such lane, also where a cell is several lanes'.  Every pair that has one
    is told apart."""
    claims = {name: claim for name, claim in CLAIMS.items() if claim}
    at = {name: [_cells(claim, lane) for lane in range(lanes)]
          for name, claim in claims.items()}
    for a, b in product(claims, claims):
        behind = set().union(*at[b])
        late = any((at[a][lane] - at[b][lane]) & behind
                   for lane in range(lanes))
        told = other_lanes(claims[a], claims[b])
        assert told or not late, (a, b)
        assert told is (a != b)


def test_a_claim_nobody_made_is_no_lane_s():
    rows = CLAIMS['rows']
    for a, b in ((None, rows), (rows, None), (None, None)):
        assert not one_lane(a, b, 32) and one_lane(a, b, 1)
        assert not other_lanes(a, b)
    assert not other_lanes(CLAIMS['one-cell'], rows)


# --------------------------------------------------------------------------- #
# The claim on its access
# --------------------------------------------------------------------------- #

def test_a_claim_is_no_part_of_what_an_access_is():
    """Two accesses are the same effect on the same buffer whichever lanes
    have them: the passes that compare them ask that."""
    base = object()
    plain = Access(Effect.READ, MemSpace.GLOBAL, base)
    claimed = replace(plain, cells=CLAIMS['rows'])
    assert claimed == plain and hash(claimed) == hash(plain)
    assert replace(claimed, kind=Effect.ATOMIC).cells == CLAIMS['rows']


def test_a_load_and_a_store_carry_their_claim():
    """Also the store of two floats into two booleans, which the builder
    splits into one a boolean: the claim is of both."""
    b = IRBuilder(fptype=Datatype.F32)
    lane = b.thread_id('x')
    floats = b.alloc(Datatype.F32, (64,), MemSpace.GLOBAL, hint='m')
    flags = b.alloc(Datatype.BOOL, (64,), MemSpace.GLOBAL, hint='f')
    rows, pairs = CLAIMS['rows'], CLAIMS['pairs']
    value = b.load(floats, lane, hint='d', cells=rows)
    b.store(floats, value, lane, cells=rows)
    b.store(floats, value, lane)
    b.store(flags, b.pack(ScalarType(Datatype.F32, 2), value, value), lane,
            cells=pairs)
    found = [(s.op, s.accesses[0].cells) for s in b.finish()
             if s.op in (Op.LOAD, Op.STORE)]
    assert found == [(Op.LOAD, rows), (Op.STORE, rows), (Op.STORE, None),
                     (Op.STORE, pairs), (Op.STORE, pairs)]

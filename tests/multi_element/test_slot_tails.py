# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The room behind an element's last number that is the element's own
(`Tensor.padded`).

The trace of a face, ten modes of nine quantities, ends inside a sector of
L2.  A sector that a store takes a part of is filled from memory before it is
written back, and for each element of the batch there is one at its end, or
half of all where an output is written out whole lines at a time.  Where a
description says that what is behind the last number up to the next 32 bytes
is nobody's, the slot form writes zeros there: the lane that holds the last
column, or the warp with its lines.

Checked: what a description may promise and how far an address keeps it; the
outputs that a pass closes; the text; that a store of the warp's may then be
as wide as the room; and the numbers against NumPy, with nothing written
behind the room."""

from __future__ import annotations

import re

import numpy as np
import pytest

import test_slot_conditions as conditions
from harness.subject import Subject
from small_lists import Operations
from tensorforge.backend.instructions.compute.multi_element.slots import (
    _pieces)
from tensorforge.common.basic_types import (Addressing, Datatype,
                                            ElementAddressing)
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import Tensor
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

ROWS, COLUMNS, STATE = 19, 9, 20


# -- what is promised ------------------------------------------------------- #

def _tensor(padded, addressing, rows=ROWS, datatype=Datatype.F32):
    return Tensor([rows, COLUMNS], addressing,
                  BoundingBox([0, 0], [rows, COLUMNS]), alias='C',
                  datatype=datatype, attrs={'padded': padded})


@pytest.mark.parametrize('padded,starts,tail', [
    (16, 128, 1), (32, 128, 5), (64, 128, 5), (128, 128, 21),
    # By its address an element starts on no more than so many bytes.
    (128, 16, 1), (32, 4, 0), (32, 0, 0)])
def test_the_numbers_up_to_the_next_multiple_are_the_element_s(padded, starts,
                                                               tail):
    """Of 171, of four bytes or of eight."""
    of = _tensor(padded, Addressing.PTR_BASED)
    assert of.padded == padded and of.free_tail(starts) == tail
    double = _tensor(padded, Addressing.PTR_BASED, datatype=Datatype.F64)
    assert double.free_tail(starts) == max(
        0, -171 % (min(padded, starts) // 8 or 1))


@pytest.mark.parametrize('addressing,rows,padded', [
    # One element right behind the other: 684 bytes, or 288.
    (Addressing.STRIDED, 19, 4), (Addressing.STRIDED, 8, 32),
    (ElementAddressing(Addressing.STRIDED), 19, 4),
    (ElementAddressing(Addressing.STRIDED, stride=176), 19, 32),
    (Addressing.PTR_BASED, 19, 32)])
def test_elements_side_by_side_keep_no_more_than_they_are_long(
        addressing, rows, padded):
    assert _tensor(32, addressing, rows).padded == padded


def test_a_tensor_that_promises_nothing_has_no_room():
    bare = Tensor([ROWS, COLUMNS], Addressing.PTR_BASED,
                  BoundingBox([0, 0], [ROWS, COLUMNS]), alias='C')
    assert (bare.padded, bare.free_tail(128)) == (0, 0)


@pytest.mark.parametrize('said,taken', [
    ({'padded': 32}, {'padded': 32}), ({'padded': 128}, {'padded': 128}),
    # Values nobody knows are left out: a promise of nothing.
    ({'padded': 48}, {}), ({'padded': 4096}, {}), ({'padded': '32'}, {}),
    (None, {})])
def test_a_description_promises_a_power_of_two(said, taken):
    assert DescriptionReader._tensor_attrs('C', said) == taken


# -- what a pass closes ----------------------------------------------------- #

def _operations(padded, datatype=Datatype.F32, optional='', rows=ROWS):
    operators = {'K': (rows, STATE), 'L': (rows, STATE)}
    return Operations(
        flags='p q', constants='K L', datatype=datatype, optional=optional,
        padded={x: padded for x in 'CDE'} if padded else None,
        numbers=conditions._numbers(**operators), shapes={
            **operators, 'A': (STATE, COLUMNS), 'B': (STATE, COLUMNS),
            **{x: (rows, COLUMNS) for x in 'CDE'}})


def _list(padded, **how):
    """`C` and `D` are assigned, the second for some; `C` and `E` are added
    to, the second to what memory holds."""
    ops = _operations(padded, **how)
    ops.product('C', 'K', 'A')
    ops.product('E', 'K', 'B', add=True)
    ops.product('D', 'L', 'B', when='p')
    ops.product('C', 'L', 'B', add=True, when='q')
    return ops


def _closed(gen, starts=128, areas=()):
    group = gen.built._element_group
    passes = eg.slot_passes(group.section, group.lanes.phases)
    tails = eg.slot_tails(group.section, group.lanes.phases,
                          lambda tensor: starts, areas)
    assert len(tails) == len(passes)
    return [({t.alias for each in (made.assigns, made.adds) for t in (
        step.dest for step in group.section.steps) if id(t) in each},
             [(t.alias, count) for t, count in mine])
            for made, mine in zip(passes, tails)]


def test_what_is_assigned_is_closed_behind_its_last_pass():
    """Not what is added to: whoever assigned it has left zeros there.  Nor
    `C` behind the pass that adds to it for some of the elements."""
    gen = conditions._built(_list(32), 'sm_90a')
    closed = _closed(gen)
    assert sorted(name for _, mine in closed for name in mine) == [
        ('C', 5), ('D', 5)]
    first, last = (n for n, (written, _) in enumerate(closed)
                   if 'C' in written)
    assert ('C', 5) in closed[first][1] and closed[last][1] == []
    ops = _operations(32)
    ops.product('C', 'K', 'A', when='p')
    ops.product('D', 'L', 'B')
    ops.product('C', 'K', 'E', add=True, when='p')
    closed = _closed(conditions._built(ops, 'sm_90a'))
    last = max(n for n, (written, _) in enumerate(closed) if 'C' in written)
    assert ('C', 5) in closed[last][1]
    # A sum over what two passes compute, as a predictor's integral is.
    ops = _operations(32)
    ops.product('D', 'K', 'A')
    ops.scaled('C', 'D')
    ops.product('E', 'L', 'B')
    ops.scaled('C', 'E', add=True)
    closed = _closed(conditions._built(ops, 'sm_90a'))
    first, last = (mine for written, mine in closed if 'C' in written)
    assert ('C', 5) in last and ('C', 5) not in first
    assert not any(mine for _, mine in _closed(gen, starts=4))
    assert not any(mine for _, mine in _closed(conditions._built(
        _list(0), 'sm_90a')))


def test_the_lane_of_the_last_column_writes_them():
    """In accesses that start on multiples of themselves: behind 171 numbers
    one, and then five of four to the next 128 bytes."""
    ops = _list(128)
    text = conditions._built(ops, 'sm_90a', 'by lanes').get_kernel()
    for name in 'CD':
        glb = f'glb_{ops.tensors[name].name}'
        single = re.findall(rf'{glb}\[(\d+)\] = 0\.0f;', text)
        wide = re.findall(
            rf'VectorT<float, 4>\*\)&{glb}\[(\d+)\] = (\w+);', text)
        assert single == ['171'], name
        assert [int(at) for at, _ in wide] == [
            172, 176, 180, 184, 188], name
        assert all(re.search(rf'\b{value} = \{{(0\.0f(, )?){{4}}\}};', text)
                   for _, value in wide)
        # All of them where the lane's column is the ninth.
        branch = text.rindex('if (', 0, text.index(f'{glb}[172]'))
        asked, = re.findall(r'\b\w+_in\b', text[branch:text.index(
            '\n', branch)])
        assert re.search(rf'bool {asked} = \w+ == 8;', text)
        assert branch < text.index(f'{glb}[171] = 0.0f') < text.index(
            '}\n', branch)
    assert not re.search(rf'glb_{ops.tensors["E"].name}\[1[789]\d\]', text)


def test_each_access_starts_on_a_multiple_of_itself():
    assert list(_pieces(171, 5, 4)) == [(171, 1), (172, 4)]
    assert list(_pieces(170, 5, 8)) == [(170, 2), (172, 2), (174, 1)]
    assert list(_pieces(168, 0, 8)) == []


@pytest.mark.parametrize('arch,rows,padded,width,tail', [
    ('sm_90a', ROWS, 0, 1, 0), ('sm_90a', ROWS, 16, 4, 1),
    ('sm_90a', ROWS, 32, 4, 5), ('sm_90a', ROWS, 128, 4, 21),
    ('sm_90a', 14, 16, 4, 2), ('sm_100a', ROWS, 32, 8, 5)])
def test_the_warp_writes_them_with_its_lines(arch, rows, padded, width, tail):
    """171 numbers and five are 22 stores of 32 bytes, where they are 171 of
    one number without.  The 128 of 14 rows are a store of each lane: what
    these read is less than the room the columns take."""
    gen = conditions._built(_list(padded, rows=rows), arch, 'by lines')
    group = gen.built._element_group
    starts = padded or 4
    areas = {area.tensor.alias: area for area in eg.slot_areas(
        group.section, group.lanes, gen.built._context, lambda _: starts)}
    assert {(a.width, a.tail) for a in areas.values()} == {(width, tail)}
    assert 'D' in areas and 'E' not in areas
    area = areas['D']
    assert area.stores(COLUMNS) * width == rows * COLUMNS + tail
    # A column of the next element begins behind the zeros, and that of a
    # lane behind the last element's as well.
    elements = group.lanes.mapping.elements
    assert elements * COLUMNS < 32
    assert area.room >= (elements * COLUMNS + 1) * area.pitch + elements * tail
    # Nothing of them is left for a lane.
    assert not any(name in areas for _, mine in _closed(
        gen, starts, tuple(areas.values())) for name, _ in mine)


# -- the numbers ------------------------------------------------------------ #

@pytest.mark.oracle
@pytest.mark.parametrize('padded', [16, 32, 128])
@pytest.mark.parametrize('rows', [ROWS, 24])
@conditions.each_way
def test_nothing_is_written_behind_the_room(arch, datatype, writes, rows,
                                            padded):
    """24 rows are an even number of accesses: without zeros behind them the
    warp's shared memory would have a gap from column to column."""
    ops = _list(padded, datatype=datatype, rows=rows)
    conditions._right(ops, conditions._built(ops, arch, writes))
    size = datatype.size()
    zeros = [0.0] * (-rows * COLUMNS % (padded // size))
    assert zeros or rows % 2 == 0
    # Of four elements one after the other `p` holds for the first two.
    for element in range(4):
        assert ops.room_behind('C', element) == zeros
        assert ops.room_behind('D', element) == (
            zeros if element < 2 else [None] * len(zeros))
        assert ops.room_behind('E', element) == [None] * len(zeros)


@pytest.mark.oracle
@pytest.mark.parametrize('writes', sorted(conditions.WRITES))
def test_an_element_without_the_output_has_no_room(writes):
    """Neither one whose pointer leads nowhere nor a masked one."""
    ops = _operations(32, optional='C D')
    ops.product('C', 'K', 'A')
    ops.product('D', 'L', 'B')
    ops.product('E', 'K', 'B', add=True, when='p')
    conditions._right(ops, conditions._built(ops, 'sm_90a', writes),
                      masked={0, 3, 7})


@pytest.mark.gpu
@pytest.mark.parametrize('form', sorted(conditions.FORMS))
def test_the_room_on_a_device(form, target, cache_root, tensorforge_include):
    subject = Subject(_list(32).descriptions, Datatype.F32, 67)
    verdict = subject.on_device(
        subject.build(target.arch, target.backend, **conditions.FORMS[form]),
        target, cache_root, tensorforge_include, padding_kept=True)
    assert verdict.right, verdict

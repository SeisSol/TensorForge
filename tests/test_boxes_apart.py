# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A contraction whose boxes do not meet.

The box of an operand marks where it can be non-zero, and a contraction runs
over what the boxes that share an index leave.  Where they leave nothing,
every product has a zero factor: an assignment writes zeros, and adding the
sum on changes nothing.

`Y[1,:] = (A Z)[0,:]` with `A` stored from row 2 on leaves a range that ends
before it begins.  Its store took what lies between that and the slice for
rows the assignment owes zeros, and zeroed row 1 and row 2, which is none of
the slice's.  In another index the accumulator had no slots, or fewer than
none (`double ir2[-1]{}`).  Such a contraction is the pointwise operation that
writes its zeros (`ZeroBuilder`).
"""

from __future__ import annotations

import re

import pytest

from harness.accesses import access
from small_lists import N, Operations
from tensorforge.backend.instructions.ptr_manip import VariantLoop
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor

#: `A` holds nothing in its first two rows, `B` nothing in its first five
#: columns, and `C` nothing in the rows that `D`'s columns go with; `x` and
#: `y` are apart as well.
STORED = {'A': ([2, 0], [N, N]), 'B': ([0, 5], [N, N]),
          'C': ([5, 0], [N, N]), 'D': ([0, 0], [N, 4]),
          'x': ([0], [3]), 'y': ([5], [N])}


# -- which index they are apart in ------------------------------------------- #

def _in_the_rows(ops):
    ops.product('Y', 'A', 'Z', at=(1, 0, 1, N))


def _in_the_rows_touching(ops):
    """The one ends where the other begins."""
    ops.product('Y', 'A', 'Z', at=(1, 0, 2, N))


def _in_the_columns(ops):
    ops.product('Y', 'Z', 'B', at=(0, 1, N, 3))


def _in_the_columns_touching(ops):
    ops.product('Y', 'Z', 'B', at=(0, 1, N, 5))


def _in_the_sum(ops):
    """All of `Y` is zero."""
    ops.product('Y', 'D', 'C')


def _in_the_sum_of_a_slice(ops):
    ops.product('Y', 'D', 'C', at=(2, 1, 5, 3))


def _in_a_number(ops):
    ops.product('s', 'x', 'y')


# -- and what is done with it ------------------------------------------------ #

def _through_a_window(ops):
    """The result is stated over fewer rows than `Y` has, which are owed
    zeros."""
    ops.product('Y', 'D', 'C')
    ops.descriptions[-1].dest = SubTensor(
        ops.tensors['Y'], BoundingBox([1, 0], [4, N]))


def _added_on(ops):
    ops.product('Y', 'D', 'C', add=True)


def _added_on_a_product(ops):
    ops.product('Y', 'E', 'Z')
    ops.product('Y', 'A', 'Z', add=True, at=(1, 0, 1, N))


def _over_a_copy(ops):
    """`Y` lies in shared memory, for the products beside it to read."""
    ops.product('V', 'E', 'Y')
    ops.product('Y', 'A', 'Z', at=(1, 0, 1, N))
    ops.product('W', 'E', 'Y')


def _of_a_temporary(ops):
    ops.product('T', 'D', 'C')
    ops.product('V', 'E', 'T')
    ops.product('W', 'T', 'E')


def _in_a_part_of_a_temporary(ops):
    ops.product('T', 'E', 'Z')
    ops.product('T', 'A', 'Z', at=(1, 0, 1, N))
    ops.product('V', 'E', 'T')


def _in_all_that_a_temporary_gets(ops):
    """Nothing else writes `T`: it is zero, the slice's row and the others."""
    ops.product('T', 'A', 'Z', at=(1, 0, 1, N))
    ops.product('V', 'E', 'T')


def _added_on_a_temporary_nothing_wrote(ops):
    ops.product('T', 'D', 'C', add=True)
    ops.product('T', 'E', 'Z', add=True)
    ops.product('V', 'E', 'T')


def _of_a_temporary_nothing_writes(ops):
    """`T` is no operand anything reads."""
    ops.product('Y', 'A', 'T', at=(1, 0, 1, N))


def _under_a_condition(ops):
    ops.product('Y', 'A', 'Z', at=(1, 0, 1, N), when='c')
    ops.product('V', 'E', 'Y')


APART = [_in_the_rows, _in_the_rows_touching, _in_the_columns,
         _in_the_columns_touching, _in_the_sum, _in_the_sum_of_a_slice,
         _in_a_number, _through_a_window, _added_on, _added_on_a_product,
         _over_a_copy, _of_a_temporary, _in_a_part_of_a_temporary,
         _in_all_that_a_temporary_gets, _added_on_a_temporary_nothing_wrote,
         _of_a_temporary_nothing_writes, _under_a_condition]


def _operations(stated):
    ops = Operations(flags='c', temporaries='T', stored=STORED,
                     shapes={'s': ()})
    stated(ops)
    return ops


@pytest.mark.parametrize('backend,arch', [('cuda', 'sm_90'),
                                          ('cuda', 'sm_120'),
                                          ('hip', 'gfx942')])
@pytest.mark.parametrize('stated', APART, ids=lambda f: f.__name__[1:])
def test_it_is_zeros_where_it_is_written_and_nowhere_else(
        stated, backend, arch):
    races = []
    assert _operations(stated).wrong(arch, backend=backend,
                                     races=races) == {}
    assert races == []


@pytest.mark.parametrize('backend,arch', [
    ('cuda', 'sm_90'), ('hip', 'gfx942'), ('esimd', 'pvc'),
    ('oneapi', 'pvc')])
@pytest.mark.parametrize('stated', APART, ids=lambda f: f.__name__[1:])
def test_no_array_has_less_than_a_slot(stated, backend, arch):
    kernel = _operations(stated).build(arch, backend).get_kernel()
    assert not re.search(r'\[\s*(0|-\d+)\s*\]\s*\{', kernel)


def test_its_operands_are_not_read():
    ops = _operations(_added_on_a_product)
    kernel = ops.build().get_kernel()
    assert not re.search(access(rf'\w*glb_{ops.tensors["A"].name}'), kernel)
    assert re.search(access(rf'\w*glb_{ops.tensors["E"].name}'), kernel)


def test_in_every_trip_of_a_merged_run():
    def stated():
        ops = Operations(stored={'A': STORED['A']})
        for dest, b in ('VX', 'WY', 'UZ'):
            ops.product(dest, 'E', b)
            ops.product(dest, 'A', b, at=(1, 0, 1, N))
        return ops
    section, = stated().build(merge_variants=True).built._sections
    assert [i for i in section.ir if isinstance(i, VariantLoop)]
    assert stated().wrong(merge_variants=True) == {}

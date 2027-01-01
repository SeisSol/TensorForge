# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A tensor of the caller's that an operation reads staged in shared memory,
and a later operation of the section writes: the write reaches the tensor.

NVIDIA reads an operand without the destination's lead index staged in shared
memory, and so does the explicit vector (`placement.legal_operand_placements`),
and from then on the copy stands for the tensor in the scope
(`MultilinearBuilder._make_loader_and_symbol`), so that what reads it again
finds it there.  A later operation found its destination through the scope as
well and wrote the copy, which nothing writes back: the caller's tensor came
back as it went in.  A damping `Q += s P Q` is such a list, and so is a vector
that is a factor first and gets a sum behind.

The result goes to the tensor's storage now, and into the copy as well, so
that a read behind the write in the section finds the new value: whatever
writes it, a product, a pointwise operation or a reduction, and wherever it
lands, in the whole of the tensor or in a slice (`WRITES`).

A merged run writes through a pointer that a table picks for the trip
(`RUNS`).  The table took the copy of a tensor staged ahead of the run for the
tensor, and an operand that a trip staged for itself had its copy bound in the
place of that pointer.  The result stayed in shared memory either way.
"""

from __future__ import annotations

import re

import pytest
from small_lists import N, Operations

from tensorforge.backend.instructions.memory.load import GlbToShrLoader
from tensorforge.backend.instructions.ptr_manip import VariantLoop
from tensorforge.backend.symbol import SymbolType

#: A slice: four rows from the third on, six columns from the second on.
PART = (2, 1, 4, 6)
UPPER, LOWER = (0, 0, N // 2, N), (N // 2, 0, N // 2, N)


# -- products ----------------------------------------------------------------- #

def _read_and_added_to(ops):
    ops.product('T', 'A', 'X')
    ops.product('X', 'B', 'T', add=True)


def _and_read_again(ops):
    _read_and_added_to(ops)
    ops.product('E', 'A', 'X')


def _read_and_replaced(ops):
    ops.product('T', 'A', 'X')
    ops.product('X', 'B', 'T')
    ops.product('E', 'A', 'X')


def _a_sum_of_itself(ops):
    ops.product('X', 'A', 'X', add=True)


def _replaced_and_a_sum_of_itself(ops):
    ops.product('X', 'A', 'X')
    ops.product('X', 'B', 'X', add=True)
    ops.product('E', 'A', 'X')


def _a_vector_of_itself(ops):
    ops.product('x', 'A', 'x', add=True)


def _a_factor_and_then_a_sum(ops):
    ops.product('D', 'M', 'X', add=True)
    ops.product('X', 'B', 'Y', add=True)


def _added_to_twice(ops):
    ops.product('D', 'A', 'X')
    ops.product('X', 'B', 'Y', add=True)
    ops.product('X', 'A', 'Z', add=True)
    ops.product('E', 'A', 'X')


def _read_transposed_as_well(ops):
    ops.product('D', 'A', 'X', permuted='X')
    ops.product('X', 'B', 'Y', add=True)
    ops.product('E', 'A', 'X')
    ops.product('U', 'A', 'X', permuted='X')


def _added_to_in_slices(ops):
    ops.product('T', 'A', 'X')
    ops.product('X', 'F', 'T', add=True, at=UPPER)
    ops.product('X', 'G', 'T', add=True, at=LOWER)
    ops.product('E', 'A', 'X')


def _staged_over_a_slice_and_written_there(ops):
    ops.product('D', 'P', 'X', of=PART)
    ops.product('X', 'F', 'R', at=PART)
    ops.product('E', 'P', 'X', of=PART)


def _staged_over_a_slice_and_written_whole(ops):
    ops.product('D', 'P', 'X', of=PART)
    ops.product('X', 'B', 'Y')
    ops.product('E', 'A', 'X')


def _staged_whole_and_written_over_a_slice(ops):
    ops.product('D', 'A', 'X')
    ops.product('X', 'F', 'R', at=PART)
    ops.product('E', 'A', 'X')


def _written_in_fewer_rows_than_it_has(ops):
    """`H` holds four rows, and the assignment owes `X` zeros in the rest."""
    ops.product('D', 'A', 'X')
    ops.product('X', 'H', 'Y')
    ops.product('E', 'A', 'X')


def _stored_over_a_box_of_its_own(ops):
    ops.product('D', 'A', 'S')
    ops.product('S', 'B', 'Y')
    ops.product('E', 'A', 'S')


# -- other operations --------------------------------------------------------- #

def _by_a_pointwise_operation(ops):
    ops.product('D', 'A', 'X')
    ops.maximum('X', 'X', 'Y')
    ops.product('E', 'A', 'X')


def _by_a_pointwise_operation_last(ops):
    ops.product('D', 'A', 'X')
    ops.maximum('X', 'X', 'Y')


def _by_a_pointwise_operation_in_a_slice(ops):
    ops.product('D', 'A', 'X')
    ops.maximum('X', 'X', 'Y', at=PART)
    ops.product('E', 'A', 'X')


def _by_a_reduction(ops):
    ops.product('y', 'A', 'x')
    ops.total('x', 'B')
    ops.product('z', 'A', 'x')


WRITES = [_read_and_added_to, _and_read_again, _read_and_replaced,
          _a_sum_of_itself, _replaced_and_a_sum_of_itself, _a_vector_of_itself,
          _a_factor_and_then_a_sum, _added_to_twice, _read_transposed_as_well,
          _added_to_in_slices, _staged_over_a_slice_and_written_there,
          _staged_over_a_slice_and_written_whole,
          _staged_whole_and_written_over_a_slice,
          _written_in_fewer_rows_than_it_has, _stored_over_a_box_of_its_own,
          _by_a_pointwise_operation, _by_a_pointwise_operation_last,
          _by_a_pointwise_operation_in_a_slice, _by_a_reduction]


def _operations(stated):
    half = N // 2
    ops = Operations(
        temporaries='T',
        shapes={'F': (half, N), 'G': (half, N), 'P': (N, PART[2]),
                'R': (N, PART[3])},
        stored={'H': ([0, 0], [half, N]), 'S': ([1, 2], [7, 8])})
    stated(ops)
    return ops


def _named(f):
    return f.__name__[1:]


@pytest.mark.parametrize('arch', ['sm_86', 'sm_90', 'sm_120'])
@pytest.mark.parametrize('stated', WRITES, ids=_named)
def test_what_is_written_is_what_the_tensor_and_its_readers_see(stated, arch):
    races = []
    assert _operations(stated).wrong(arch, races=races) == {}
    assert races == []


@pytest.mark.parametrize('arch,backend', [('sm_90', 'cuda'),
                                          ('pvc', 'esimd')])
def test_the_copy_keeps_the_rows_its_transfer_gave_it(arch, backend):
    """A store that defines a buffer lays it out, and pads its rows
    (`Options.stage_row_bytes`), which a transfer under the explicit vector
    does not.  One over a copy goes by the rows the copy has."""
    ops = _operations(_staged_whole_and_written_over_a_slice)
    section, = ops.build(arch, backend, stage_row_bytes=128)._sections
    transfer, = [i for i in section.ir if isinstance(i, GlbToShrLoader)
                 and i._tensor is ops.tensors['X']]
    assert list(transfer._dest.data_view.shape) == list(transfer._dst_shape)


# -- the explicit vector, which the oracle does not run ------------------------ #

def _stores_to(kernel, name):
    """The statements of `kernel` that store into tensor `name`'s buffer
    through a binding of it: an element assigned or added to, or a vector
    copied there (`copy_to`)."""
    bindings = set(re.findall(r'\b(\w+)\s*=\s*[^;=]*&' + re.escape(name)
                              + r'\[', kernel)) | {name}
    either = '|'.join(map(re.escape, sorted(bindings)))
    return [line for line in map(str.strip, kernel.splitlines())
            if not line.startswith('//')
            and re.search(rf'\b(?:{either})\[[^\]]*\]\s*\+?=[^=]|'
                          rf'\.copy_to\(\s*(?:{either})\b', line)]


@pytest.mark.parametrize('stated,written', [
    (_read_and_added_to, 'X'), (_by_a_pointwise_operation, 'X'),
    (_by_a_reduction, 'x')], ids=lambda v: _named(v) if callable(v) else v)
def test_the_explicit_vector_stores_it_too(stated, written):
    ops = _operations(stated)
    kernel = ops.build('pvc', 'esimd').get_kernel()
    assert _stores_to(kernel, ops.tensors[written].name)


# -- and by a merged run ------------------------------------------------------ #

def _a_run_writes_it(ops):
    """The first operation stages `Z`.  The three behind it differ in their
    operands alone: a loop, which writes `Z`, `V` and `D` through the pointer
    that a table picks for the trip."""
    ops.product('U', 'A', 'Z', add=True)
    ops.product('Z', 'B', 'X')
    ops.product('V', 'B', 'U')
    ops.product('D', 'A', 'V')


def _a_run_adds_to_it(ops):
    ops.product('U', 'A', 'Z')
    ops.product('Z', 'B', 'X', add=True)
    ops.product('V', 'B', 'U', add=True)
    ops.product('D', 'A', 'V', add=True)


def _a_run_writes_it_and_it_is_read_again(ops):
    _a_run_writes_it(ops)
    ops.product('E', 'A', 'Z', add=True)


def _a_run_adds_to_one_that_was_read(ops):
    """Not through a table: every trip adds to the same tensor."""
    ops.product('D', 'A', 'X')
    for left, right in ('BY', 'CU', 'KV'):
        ops.product('X', left, right, add=True)
    ops.product('E', 'A', 'X')


def _a_run_of_pointwise_operations_writes_it(ops):
    ops.product('U', 'A', 'Z', add=True)
    ops.maximum('Z', 'X', 'Y')
    ops.maximum('V', 'X', 'U')
    ops.maximum('D', 'U', 'Y')


def _a_trip_adds_to_what_it_has_read(ops):
    """Every trip stages the operand its pointer is at, and adds to it."""
    for dest, own, other in ('UZX', 'EVY', 'RDX'):
        ops.product(dest, 'A', own)
        ops.product(own, 'B', other, add=True)


def _a_trip_replaces_what_it_has_read(ops):
    for dest, own, other in ('UZX', 'EVY', 'RDX'):
        ops.product(dest, 'A', own)
        ops.maximum(own, own, other)


RUNS = [_a_run_writes_it, _a_run_adds_to_it,
        _a_run_writes_it_and_it_is_read_again, _a_run_adds_to_one_that_was_read,
        _a_run_of_pointwise_operations_writes_it,
        _a_trip_adds_to_what_it_has_read, _a_trip_replaces_what_it_has_read]


def _of_a_run(stated):
    ops = Operations()
    stated(ops)
    return ops


def _loop(generator):
    """The merged run of the kernel's section."""
    section, = generator._sections
    loop, = [i for i in section.ir if isinstance(i, VariantLoop)]
    return loop


@pytest.mark.parametrize('arch', ['sm_90', 'sm_120'])
@pytest.mark.parametrize('stated', RUNS, ids=_named)
def test_what_a_merged_run_writes_reaches_the_tensors(stated, arch):
    """And in time for whoever reads them next, a later trip among them."""
    assert _loop(_of_a_run(stated).build(arch, merge_variants=True))
    races = []
    assert _of_a_run(stated).wrong(arch, races=races,
                                   merge_variants=True) == {}
    assert races == []


def test_a_run_reads_the_copy_of_what_it_does_not_write():
    """The first trip finds `Z` where the operation ahead of the run staged
    it."""
    ops = Operations()
    ops.product('U', 'A', 'Z', add=True)
    ops.product('V', 'B', 'Z')
    ops.product('D', 'B', 'X')
    ops.product('E', 'A', 'V')
    loop = _loop(ops.build(merge_variants=True))
    assert [m.stype for table in loop.tables for m in table.uses()
            if m.obj is ops.tensors['Z']] == [SymbolType.SharedMem]

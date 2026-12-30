# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Results that are stored the other way round than the lanes hold them
(`element_group.turned`).

What a cell tells the other side of a face are eight numbers for every mode of
the trace, side by side: `P(n, m) = C(n, q) X(m, q)`, a mode a column.  A lane
of the slot form holds a quantity at all modes.  With the matrices turned it
is a product like any other, `P'(m, n) = X(m, q) C'(q, n)`, and a lane writes
one `n` of all modes.  A description may state it for one mode after another,
and of the modes of several tensors: they are gathered into one product.

Checked: what is gathered and what is not; that the pass of such a product
writes each row where it is computed, in the order in which the rows it reads
come; and the numbers against NumPy."""

from __future__ import annotations

import re

import numpy as np
import pytest

import test_slot_conditions as conditions
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.generators.legalize import legalize
from tensorforge.plan import element_group as eg
from tensorforge.plan.element_group.turned import by_modes

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

STATE, ROWS, COLUMNS, NUMBERS = 20, 10, 9, 8
_right = conditions._right


def _list(flags='', temporaries='T', datatype=Datatype.F32, **shapes):
    """What each face gets as well, `E`, of as many columns as there are
    quantities: so many lanes an element has."""
    operators = {'O': (ROWS, STATE), 'N': (ROWS, STATE)}
    ops = Operations(
        flags=flags, temporaries=temporaries, constants='O N k h',
        numbers={**conditions._numbers(**operators), 'k': np.array(0.5),
                 'h': np.array(-3.0)}, datatype=datatype,
        shapes={**operators, 'k': (), 'h': (), 'Q': (STATE, COLUMNS),
                'R': (STATE, COLUMNS), 'T': (ROWS, COLUMNS),
                'U': (ROWS, COLUMNS), 'C': (NUMBERS, COLUMNS),
                'D': (NUMBERS, COLUMNS), 'P': (NUMBERS, ROWS),
                'S': (NUMBERS, ROWS), 'E': (ROWS, COLUMNS), **shapes})
    ops.product('E', 'N', 'R')
    return ops


def _whole(**how):
    """The numbers of a trace that an operator computes, all modes at once."""
    ops = _list(flags='p', **how)
    ops.product('T', 'O', 'Q', when='p')
    ops.by_modes('P', 'C', 'T', (0, ROWS), (0, ROWS), when='p')
    return ops


def _mode_by_mode(when='p', add=False, **how):
    """A mode of the face is one of the element's: the first six are `Q`'s,
    the others two of `R`'s, each times a number."""
    ops = _list(flags=when, temporaries='', **how)
    places = [('Q', r, 'k') for r in (0, 3, 1, 7, 12, 19)]
    places += [('R', r, 'h') for r in (5, 2, 18, 4)]
    for mode, (source, row, factor) in enumerate(places):
        ops.by_modes('P', 'C', source, (mode, mode + 1), (row, row + 1),
                     factor=factor, add=add, when=when)
    return ops


def _two_of_one_condition():
    """Two faces' numbers, of one tensor each, and each with its copy of what
    all read."""
    ops = _list(flags='p q', temporaries='T U')
    for name, matrix, source, into, when in (
            ('P', 'C', 'O', 'T', 'p'), ('S', 'D', 'N', 'U', 'q')):
        ops.product(into, source, 'Q', when=when)
        ops.by_modes(name, matrix, into, (0, ROWS), (0, ROWS), when=when)
    return ops


LISTS = {'whole': _whole, 'mode by mode': _mode_by_mode,
         'mode by mode added': lambda: _mode_by_mode(add=True),
         'two faces': _two_of_one_condition}


def _unasked():
    """A face's numbers alone, for every element."""
    ops = _list(temporaries='')
    ops.descriptions.clear()
    ops.computed.clear()
    ops.by_modes('P', 'C', 'Q', (0, ROWS), (0, ROWS))
    return ops


def _built(ops, arch='sm_90a', **options):
    return conditions._built(ops, arch, **options)


def _steps(ops):
    section, why = eg.classify(legalize(ops.descriptions))
    assert section is not None, why
    return section.steps


@pytest.mark.parametrize('listed', sorted(LISTS))
def test_one_product_mixes_what_a_face_is_told(listed):
    """And writes it by rows: a mode's numbers lie one behind the other."""
    steps = _steps(LISTS[listed]())
    mixing = [s for s in steps if s.kind is eg.Kind.MIXING]
    assert [s.dest.alias for s in mixing] == (
        ['P', 'S'] if listed == 'two faces' else ['P'])
    for step in mixing:
        assert step.dest.row_blocks == (1, NUMBERS)
        assert eg.stored_as(step.dest) is not step.dest
        assert step.rows == (0, ROWS) and step.cols == (0, NUMBERS)


def test_the_modes_of_a_tensor_are_taken_by_one_operator():
    """Of `Q` six times a half and of `R` four times minus three."""
    operators = [s for s in _steps(_mode_by_mode())
                 if s.kind is eg.Kind.OPERATOR and s.dest.is_tmp]
    taken = [p.first.tensor for s in operators for p in s.products]
    assert len(taken) == 2
    first, second = (t.get_values() for t in taken)
    assert {(int(m), int(r)): float(first[m, r])
            for m, r in zip(*np.nonzero(first))} == {
        (0, 0): 0.5, (1, 3): 0.5, (2, 1): 0.5, (3, 7): 0.5, (4, 12): 0.5,
        (5, 19): 0.5}
    assert {(int(m), int(r)): float(second[m, r])
            for m, r in zip(*np.nonzero(second))} == {
        (6, 5): -3.0, (7, 2): -3.0, (8, 18): -3.0, (9, 4): -3.0}


def _gathered(ops):
    """The modes of each product that mixes for a face, as its matrices are
    turned."""
    return [(int(op.dest.storage_box().lower()[0]),
             int(op.dest.storage_box().upper()[0]))
            for op in by_modes(list(legalize(ops.descriptions)))
            if eg.stored_as(op.dest.tensor) is not op.dest.tensor]


def _apart(**kind):
    """Two modes that are not of one result: `kind` says of what else."""
    ops = _list(flags='p q', temporaries='')
    first = dict(dest='P', matrix='C', add=False, when='p')
    for mode, how in enumerate((first, {**first, **kind})):
        ops.by_modes(source='Q', modes=(mode, mode + 1),
                     rows=(mode, mode + 1), **how)
    return ops


@pytest.mark.parametrize('kind', [
    {'dest': 'S'}, {'matrix': 'D'}, {'when': 'q'}, {'add': True},
    {'numbers': (0, 3)}],
    ids=lambda kind: next(iter(kind)))
def test_what_is_of_two_results_is_not_gathered(kind):
    assert _gathered(_apart()) == [(0, 2)]
    assert _gathered(_apart(**kind)) == [(0, 1), (1, 2)]


def test_a_mode_further_on_is_not_gathered():
    ops = _list(temporaries='')
    for mode in (0, 1, 3):
        ops.by_modes('P', 'C', 'Q', (mode, mode + 1), (mode, mode + 1),
                     add=True)
    assert _gathered(ops) == [(0, 2), (3, 4)]


def _read_as_stored():
    """What a face is told, read again a mode a column."""
    ops = _whole(S=(NUMBERS, ROWS), G=(NUMBERS, NUMBERS))
    ops.scaled('S', 'P', add=True)
    return ops


def _matrix_read_as_stored():
    ops = _whole(S=(NUMBERS, COLUMNS))
    ops.scaled('S', 'C', add=True)
    return ops


@pytest.mark.parametrize('listed', [_read_as_stored, _matrix_read_as_stored])
def test_a_matrix_that_another_reads_as_it_is_stored_is_not_turned(listed):
    """Turned, it is another tensor to all that asks who comes first."""
    ops = listed()
    assert _gathered(ops) == []
    _right(ops, ops.build('sm_90a', multi_element='off'))


def test_no_other_form_takes_it():
    """Its operators are the plan's own, which nothing stages."""
    for form, options in (('lanes', {'multi_element_fma': 'lanes'}),
                          ('warp', {'multi_element_fma': 'warp'})):
        gen = _whole().build('sm_90a', multi_element='force',
                             form_dispatch='off', **options)
        assert gen.built._element_group is None, form
        assert gen.built._group_refusal
    section, _ = eg.classify(legalize(_unasked().descriptions))
    assert eg.lanes_only_kind(section) == 'turned'
    assert 'P' in eg.lanes_only(section)


# -- the pass that writes them ---------------------------------------------- #

def test_each_row_is_written_where_it_is_computed():
    """Held until the last is, they are what the registers of a kernel of
    SeisSol's are for: ten modes of the face, 21 at order 6."""
    ops = _mode_by_mode()
    text = _built(ops).get_kernel()
    writes = [(m.start(), m.group(1)) for m in re.finditer(
        r'glb_' + ops.tensors['P'].name + r'\[[^;\n]*\] = (\w+);', text)]
    assert len(writes) == ROWS
    for (before, _), (at, value) in zip(writes, writes[1:]):
        assert before < text.index(f' {value} = ') < at


def test_rows_come_in_the_order_of_what_they_read():
    """The six of `Q` by its rows, then the four of `R`: a column that is
    read two numbers at a time is held for no longer than those two."""
    ops = _mode_by_mode()
    section, why = eg.classify(legalize(ops.descriptions))
    assert section is not None, why
    section = section.phase_section(next(
        phase for phase in section.phases()
        if phase.main and phase.main[-1].dest.alias == 'P'))
    assert eg.at_once(section)
    cones = eg.Cones(section)
    order = eg.rows_in_turn(section, cones, range(*cones.rows))
    assert sorted(order) == list(range(ROWS))
    assert list(order) != list(range(ROWS))
    first = [m for m in order if m < 6]
    assert [(0, 3, 1, 7, 12, 19)[m] for m in first] == [0, 1, 3, 7, 12, 19]
    second = [m for m in order if m >= 6]
    assert [(5, 2, 18, 4)[m - 6] for m in second] == [2, 4, 5, 18]


# -- the numbers ------------------------------------------------------------ #

@pytest.mark.oracle
@pytest.mark.parametrize('listed', sorted(LISTS))
@pytest.mark.parametrize('arch,datatype,writes', conditions.WAYS, ids=[
    f'{arch}-{datatype.name}-{writes}'
    for arch, datatype, writes in conditions.WAYS])
def test_what_a_face_is_told(arch, datatype, writes, listed):
    ops = LISTS[listed]()
    if datatype is not Datatype.F32:
        ops = {'whole': _whole, 'mode by mode': _mode_by_mode}.get(
            listed, _whole)(datatype=datatype)
    _right(ops, _built(ops, arch, writes=writes))

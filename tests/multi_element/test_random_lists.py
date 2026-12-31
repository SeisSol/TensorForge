# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Lists of operations no kernel of SeisSol's has, in the forms over several
elements.

The forms take whatever section of products, sums and scaled copies their
plans do not refuse, and the kernels of SeisSol are few of those: each form
is right on all of them, and was wrong on lists of two and three operations.
Random lists found these, and the first tests have the shortest of each kind:
of what a form computes, and of what it may not take.

The last test draws lists, the same on every run: operator products, products
with an element's small matrix, scaled and plain copies, over all that memory
holds of their tensors or a window of it, into the element's tensors and into
the kernel's own, which any number of operations read.  `TF_RANDOM_LISTS`
asks for others, as the first and the last block of `BLOCK` lists: `4:200`.

Checked on the host oracle, against NumPy.  CPU only."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

import test_multi_element as me
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.plan import element_group as eg
from tensorforge.reference import kernel_eval

FORMS = {'elements': {'multi_element': 'off'},
         **{form: {'multi_element': 'force', 'multi_element_fma': form,
                   'form_dispatch': 'off', 'ceiling_dispatch': 'off',
                   'row_lanes': 'off'}
            for form in ('slots', 'lanes', 'warp')}}
FORMS['rows'] = {**FORMS['slots'], 'row_lanes': 'on'}

#: The numbers the operations scale by.
FACTORS = np.array([[0.5, -1.0], [2.0, 1.0]])


def _operations(rows=6, columns=4, empty=(), **more):
    """`A` and `B` are the element's and `C` to `F` its results, `T` to `Y`
    the kernel's own; `K` and `L` are operators, `L` with nothing in the rows
    `empty`, `M` and `N` an element's small matrices, `P` the factors."""
    numbers = {name: 1.0 + (np.arange(rows * rows).reshape(rows, rows) * step
                            % 5) for name, step in (('K', 2), ('L', 3))}
    numbers['L'][list(empty)] = 0.0
    more = {'numbers': {**numbers, 'P': FACTORS}, 'constants': 'K L P',
            **more}
    return Operations(
        temporaries='T U V W X Y',
        shapes={**{x: (rows, columns) for x in 'ABCDEFTUVWXY'},
                **{x: (rows, rows) for x in 'KLO'}, 'P': (2, 2),
                **{x: (columns, columns) for x in 'MN'}}, **more)


def _built(ops, form, arch='sm_90'):
    """The kernel, and the form it has."""
    gen = ops.build(arch, **FORMS[form])
    return gen, eg.plan_form(gen.built._element_group)


def _wrong(ops, gen, **more):
    """What the kernel gets wrong of the elements of a group and two."""
    group = gen.built._element_group
    return ops.wrong_in(
        gen, batch=3 if group is None else group.elements + 2, **more)


# -- the shortest lists the forms were wrong on ----------------------------- #

def _a_copy_of_a_sum():
    """`C += K A; C += B; E += 2 C`: the last copies both."""
    ops = _operations()
    ops.product('C', 'K', 'A', add=True)
    ops.scaled('C', 'B', add=True)
    ops.scaled('E', 'C', 'P', (1, 0), add=True)
    return ops


def _a_copy_of_other_rows():
    """`C += L B; E = C / 2`: `L` adds nothing to two rows of `C`."""
    ops = _operations(empty=(1, 4))
    ops.product('C', 'L', 'B', add=True)
    ops.scaled('E', 'C', 'P', (0, 0))
    return ops


def _a_copy_and_other_rows():
    """`C += L B; C += A; D = C; E += D`: what a copy brings of the others,
    and a copy of a copy."""
    ops = _operations(empty=(0, 3))
    ops.product('C', 'L', 'B', add=True)
    ops.scaled('C', 'A', add=True)
    ops.scaled('D', 'C')
    ops.scaled('E', 'D', add=True)
    return ops


def _a_copy_of_some_rows():
    """`C += K A; D[1:4] += C[1:4] / 2`: the rest of `D` stays as it was."""
    ops = _operations()
    ops.product('C', 'K', 'A', add=True)
    ops.windowed('D', 'C', rows=(1, 4), factor=('P', (0, 0)), add=True)
    return ops


def _an_operand_mixed_and_not():
    """`T = A M; C += K A; C += L T`: column 0 of `A` for the mixing, and the
    lane's for `K`."""
    ops = _operations()
    ops.product('T', 'A', 'M')
    ops.product('C', 'K', 'A', add=True)
    ops.product('C', 'L', 'T', add=True)
    return ops


def _a_product_into_fewer_columns():
    """`C += K A; C[:, :2] += B M`."""
    ops = _operations()
    ops.product('C', 'K', 'A', add=True)
    ops.windowed('C', 'B', 'M', columns=(0, 2), add=True)
    return ops


def _a_product_onto_fewer_columns():
    """`T = A; T[:, :2] += K B; C += L T`."""
    ops = _operations()
    ops.scaled('T', 'A')
    ops.windowed('T', 'K', 'B', columns=(0, 2), add=True)
    ops.product('C', 'L', 'T', add=True)
    return ops


def _a_sum_over_fewer_columns():
    """`C += A[:, :2] M[:2]`: a lane's own column may be another."""
    ops = _operations()
    ops.windowed('C', 'A', 'M', inner=(0, 2), add=True)
    return ops


def _sums_over_other_columns():
    """`C += A[:, :2] M; C += A N`, `M` of two rows: what the shuffles bring
    a lane for `N`, it has no number of `M` for."""
    ops = _operations(stored={'M': ((0, 0), (2, 4))},
                      cells={'N': [(0, 0), (3, 0), (1, 1), (0, 2), (2, 2),
                                   (3, 3)]})
    ops.windowed('C', 'A', 'M', inner=(0, 2), add=True)
    ops.product('C', 'A', 'N', add=True)
    return ops


def _a_value_nothing_reads():
    """`T = A M; T = B M; C += K T; D = L C`."""
    ops = _operations()
    ops.product('T', 'A', 'M')
    ops.product('T', 'B', 'M')
    ops.product('C', 'K', 'T', add=True)
    ops.product('D', 'L', 'C')
    return ops


def _a_tensor_of_fewer_columns(rows=6):
    """`C += K A; C[:, :2] += L B`, `B` of two columns: what lies behind them
    is the next element's, and behind the last one's nothing."""
    ops = _operations(rows=rows, stored={'B': ((0, 0), (rows, 2))})
    ops.product('C', 'K', 'A', add=True)
    ops.windowed('C', 'L', 'B', add=True)
    return ops


def _that_tensor_by_ranges_of_rows():
    """More rows than the lanes of one warp hold: warps of their own have the
    second half, and nothing of what the others computed."""
    return _a_tensor_of_fewer_columns(84)


def _a_small_matrix_of_fewer_columns():
    """`C += K A; C[:, :2] += A M`, `M` of two columns."""
    ops = _operations(stored={'M': ((0, 0), (4, 2))})
    ops.product('C', 'K', 'A', add=True)
    ops.windowed('C', 'A', 'M', add=True)
    return ops


def _a_small_matrix_of_fewer_rows():
    """`C += K A; C[:, :2] += A[:, :2] M`, `M` of two rows: a lane reads the
    coefficient of what a shuffle brings it, and one that it brings nothing
    that of its own column."""
    ops = _operations(stored={'M': ((0, 0), (2, 4))})
    ops.product('C', 'K', 'A', add=True)
    ops.windowed('C', 'A', 'M', columns=(0, 2), inner=(0, 2), add=True)
    return ops


def _a_result_of_what_it_was():
    """`T = C M; C = K T`: the lanes that hold rows would write a column in one
    pass that the next one reads."""
    ops = _operations()
    ops.product('T', 'C', 'M')
    ops.product('C', 'K', 'T')
    return ops


def _an_order_that_nothing_stores():
    """`T = A N; T += B; T += A [:2]; C += K T; E = 2 T; F += T`."""
    ops = _operations()
    ops.product('T', 'A', 'N')
    ops.scaled('T', 'B', add=True)
    ops.scaled('T', 'A', add=True, rows=2)
    ops.product('C', 'K', 'T', add=True)
    ops.scaled('E', 'T', 'P', (1, 0))
    ops.scaled('F', 'T', add=True)
    return ops


def _an_order_of_a_few_rows():
    """`T = A N; T += L B [:2]; E = T; F = T`: rows of the phase ahead, which
    nothing but the copies takes."""
    ops = _operations()
    ops.product('T', 'A', 'N')
    ops.product('T', 'L', 'B', add=True, rows=2)
    ops.scaled('E', 'T')
    ops.scaled('F', 'T')
    return ops


@pytest.mark.oracle
@pytest.mark.parametrize('listed,form', [
    *((listed, form) for listed in (
        _a_copy_of_a_sum, _a_copy_of_other_rows, _a_copy_and_other_rows,
        _a_copy_of_some_rows, _an_operand_mixed_and_not,
        _a_product_into_fewer_columns, _a_product_onto_fewer_columns,
        _a_sum_over_fewer_columns, _sums_over_other_columns,
        _a_value_nothing_reads)
      for form in ('slots', 'lanes')),
    (_a_result_of_what_it_was, 'slots'),
    (_an_order_that_nothing_stores, 'slots'),
    (_an_order_of_a_few_rows, 'slots'),
    (_that_tensor_by_ranges_of_rows, 'lanes')],
    ids=lambda value: getattr(value, '__name__', value))
def test_a_list_of_a_few_operations(listed, form):
    ops = listed()
    gen, taken = _built(ops, form)
    assert taken == form and not _wrong(ops, gen)


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['slots', 'lanes', 'warp', 'elements'])
@pytest.mark.parametrize('listed,name,numbers', [
    (_a_tensor_of_fewer_columns, 'B', 12),
    (_a_small_matrix_of_fewer_columns, 'M', 8),
    (_a_small_matrix_of_fewer_rows, 'M', 8)],
    ids=['tensor', 'matrix-columns', 'matrix-rows'])
def test_no_lane_reads_past_a_tensor_s_last_column(
        listed, name, numbers, form, monkeypatch):
    """A batch of one group and nothing behind it."""
    ops, past = listed(), []
    gen, _ = _built(ops, form)
    group, held = gen.built._element_group, ops.tensors[name]
    elements = 3 if group is None else group.elements
    read = kernel_eval.Slot.read

    def watched(self, base, at):
        if base == held.name and not 0 <= at < numbers * elements:
            past.append(at)
        return read(self, base, at)
    monkeypatch.setattr(kernel_eval.Slot, 'read', watched)
    assert not ops.wrong_in(gen, batch=elements) and not past


# -- the lists a form does not take ----------------------------------------- #

def _nothing_that_leaves_the_kernel():
    """`T = K A`."""
    ops = _operations()
    ops.product('T', 'K', 'A')
    return ops


def _more_rows_than_assigned():
    """`C = K A [:3]; C += B`: the rows past the third are `B` alone, where
    the assignment leaves what a column is padded with."""
    ops = _operations(alignment=64)
    ops.product('C', 'K', 'A', rows=3)
    ops.scaled('C', 'B', add=True)
    return ops


def _more_rows_than_copied():
    """`C = A [:3]; C += B`."""
    ops = _operations(alignment=64)
    ops.scaled('C', 'A', rows=3)
    ops.scaled('C', 'B', add=True)
    return ops


def _more_rows_of_an_order():
    """`T = A M [:3]; T += B M; C += K T`: the warp form keeps `T` in shared
    memory, where the group before left its own."""
    ops = _operations()
    ops.product('T', 'A', 'M', rows=3)
    ops.product('T', 'B', 'M', add=True)
    ops.product('C', 'K', 'T', add=True)
    return ops


def _a_result_assigned_again():
    """`C += B M; C = K A`."""
    ops = _operations()
    ops.product('C', 'B', 'M', add=True)
    ops.product('C', 'K', 'A')
    return ops


def _an_order_assigned_again():
    """`T = A M; C += K T; T = B M [:3]; D += K T`."""
    ops = _operations()
    ops.product('T', 'A', 'M')
    ops.product('C', 'K', 'T', add=True)
    ops.product('T', 'B', 'M', rows=3)
    ops.product('D', 'K', 'T', add=True)
    return ops


def _a_copy_of_fewer_columns():
    """`C += K A; C[:, :2] += B`."""
    ops = _operations()
    ops.product('C', 'K', 'A', add=True)
    ops.windowed('C', 'B', columns=(0, 2), add=True)
    return ops


def _a_copy_onto_fewer_columns():
    """`T = A; T[:, :2] += B; C += K T`."""
    ops = _operations()
    ops.scaled('T', 'A')
    ops.windowed('T', 'B', columns=(0, 2), add=True)
    ops.product('C', 'K', 'T', add=True)
    return ops


def _copies_ahead_of_fewer_columns():
    """`C += A; D[:, 3] += K C`: a lane of the product's phase for each of
    the elements, four of the copy's."""
    ops = _operations()
    ops.scaled('C', 'A', add=True)
    ops.windowed('D', 'K', 'C', columns=(3, 4), add=True)
    return ops


def _added_to_in_another_phase():
    """`T = A; C += K T; D = K C; T += B; D += L T`."""
    ops = _operations()
    ops.scaled('T', 'A')
    ops.product('C', 'K', 'T', add=True)
    ops.product('D', 'K', 'C')
    ops.scaled('T', 'B', add=True)
    ops.product('D', 'L', 'T', add=True)
    return ops


def _an_old_value_read_late():
    """`T = C M; C += K A; D = L T`: `T` is computed where `L` reads it, in a
    phase behind the add."""
    ops = _operations()
    ops.product('T', 'C', 'M')
    ops.product('C', 'K', 'A', add=True)
    ops.product('D', 'L', 'T')
    return ops


def _a_copy_onto_what_a_product_reads():
    """`D = K C; C += A`: the copy in a phase ahead of the product's."""
    ops = _operations()
    ops.product('D', 'K', 'C')
    ops.scaled('C', 'A', add=True)
    return ops


def _a_copy_onto_what_a_copy_reads():
    """`D = K B; D += C; C += A`: the first copy behind the product, in its
    phase, the second in one ahead of it."""
    ops = _operations()
    ops.product('D', 'K', 'B')
    ops.scaled('D', 'C', add=True)
    ops.scaled('C', 'A', add=True)
    return ops


def _two_kinds(rows=6, first='product'):
    """`T = K A; T += B M; C += L T`: a lane walks the one product a column
    at a time and computes the other's row where `L` reads it."""
    ops = _operations(rows)
    if first == 'mixing':
        ops.product('T', 'B', 'M')
        ops.product('T', 'K', 'A', add=True)
    else:
        if first == 'product':
            ops.product('T', 'K', 'A')
        else:
            ops.scaled('T', 'A', 'P', (1, 0))
        ops.product('T', 'B', 'M', add=True)
    ops.product('C', 'L', 'T', add=True)
    return ops


def _two_kinds_behind_a_copy():
    return _two_kinds(first='copy')


def _refusal(ops, form):
    """Why the form does not take `ops`."""
    section, why = eg.classify(ops.descriptions)
    if section is None:
        return why
    plan, why = {'slots': eg.slots_plan, 'lanes': eg.lanes_plan}[form](
        section, me._context('sm_90', 'd', **FORMS[form]))
    assert plan is None
    return why


BEYOND = 'operation 1 adds into {} where the assignment ahead of it writes ' \
         'nothing'
OF_TWO = 'copies columns (0, 2) of B'
AS_IT_WAS = 'C is read as it was by a step that runs behind one that writes it'


@pytest.mark.oracle
@pytest.mark.parametrize('listed,form,said', [
    *((listed, form, said) for listed, said in (
        (_nothing_that_leaves_the_kernel, 'nothing the section computes'),
        (_more_rows_than_assigned, BEYOND.format('C')),
        (_more_rows_than_copied, BEYOND.format('C')),
        (_more_rows_of_an_order, BEYOND.format('T')),
        (_a_result_assigned_again,
         'operation 1 assigns C, which one ahead of it wrote'),
        (_an_order_assigned_again,
         'operation 3 reads T where nothing wrote it'),
        (_an_old_value_read_late, AS_IT_WAS),
        (_a_copy_onto_what_a_product_reads, AS_IT_WAS),
        (_a_copy_onto_what_a_copy_reads, AS_IT_WAS))
      for form in ('slots', 'lanes', 'warp')),
    *((listed, form, said) for listed, said in (
        (_two_kinds_behind_a_copy, 'a mixing product adds into T, onto what '
         'a lane holds a column of'),
        (_a_copy_of_fewer_columns,
         f'C {OF_TWO} in a phase whose lanes hold (0, 4)'),
        (_a_copy_onto_fewer_columns, f'T {OF_TWO}, not the output\'s (0, 4)'),
        (_added_to_in_another_phase, 'the phase into D: T, an intermediate '
         'it adds into, is computed in another phase'))
      for form in ('slots', 'lanes')),
    (_copies_ahead_of_fewer_columns, 'slots', 'phases of other columns'),
    (_a_result_of_what_it_was, 'lanes', 'the phase into C: C is read as it '
     'was by the steps that write it')],
    ids=lambda value: getattr(value, '__name__', str(value)[:5]))
def test_what_a_form_does_not_take(listed, form, said):
    """The kernel is another form's or has one element a multiplication, and
    is right."""
    assert _refusal(listed(), form).startswith(said)
    ops = listed()
    gen, taken = _built(ops, form)
    assert taken != form and not _wrong(ops, gen)


@pytest.mark.oracle
def test_what_the_columns_do_not_take_the_rows_do():
    """Left to itself the slot form makes the mixing product by rows."""
    ops = _two_kinds_behind_a_copy()
    gen = ops.build('sm_90', **{**FORMS['slots'], 'row_lanes': 'auto'})
    assert gen.built._element_group.section.by_rows
    assert not _wrong(ops, gen)


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['slots', 'lanes', 'warp'])
@pytest.mark.parametrize('rows,taken', [(8, 'group'), (6, 'element')])
def test_a_sum_of_two_kinds_in_shared_memory(rows, taken, form):
    """What the lanes do not take the warp form does, whose lanes meet
    between the read of a sum and its store -- not where the outputs are no
    whole warps of lanes: a condition holds the last ones off."""
    group, why = eg.planned(_two_kinds(rows).descriptions, me._context(
        'sm_90', 'd', **FORMS[form]))
    assert group is not None or why == (
        'a product adds into T what another wrote of it, under the condition '
        'that holds the lanes past its outputs off')
    ops = _two_kinds(rows)
    gen, found = _built(ops, form)
    assert eg.plan_form(group) == found == taken and not _wrong(ops, gen)


@pytest.mark.oracle
def test_no_barrier_in_the_trips_of_a_matrix_step_s_warps():
    """`T = B M; T += K A; C += L T`: a barrier between the read of a sum and
    its store, which each warp of a matrix step would come to as often as it
    has units."""
    ops, races = _two_kinds(8, first='mixing'), []
    gen, taken = _built(ops, 'warp')
    assert taken == 'group' and not _wrong(ops, gen, races=races)
    assert not races


# -- random lists ----------------------------------------------------------- #

#: Lists a test draws.
BLOCK = 25

BLOCKS = range(*map(int, os.environ.get('TF_RANDOM_LISTS',
                                        '0:3').split(':')))


def _operator(draw, rows):
    """Numbers that are zero here and there, in all of a row and of a column
    now and then."""
    share = draw.choice((0.3, 0.6, 1.0))
    out = np.array([[float(draw.randint(-3, 3)) if draw.random() < share
                     else 0.0 for _ in range(rows)] for _ in range(rows)])
    if draw.random() < 0.4:
        out[draw.randrange(rows)] = 0.0
    if draw.random() < 0.3:
        out[:, draw.randrange(rows)] = 0.0
    if not out.any():
        out[0, 0] = 1.0
    return out


def _met(*spans):
    return max(first for first, _ in spans), min(end for _, end in spans)


def _drawn(seed):
    """The list `seed`: what it is and what it says.

    An operation is over the rows, the columns and the steps of its sum that
    its tensors have in common, of an intermediate what was written of it
    (`held`), or over a part of them now and then.  Some results are read
    as they were (`was`), and written behind that."""
    draw = random.Random(seed)
    rows, columns = draw.choice((4, 6, 8, 10)), draw.choice((3, 4, 5))
    places = [(row, column) for column in range(columns)
              for row in range(columns)]
    heights = (rows, rows, rows, draw.randint(1, rows))
    stored = {x: ((0, draw.choice(heights)), (0, columns))
              for x in 'ABCDEFTUVWXY'}
    ops = _operations(
        rows, columns, constants='K L O P',
        numbers={'P': FACTORS, **{x: _operator(draw, rows) for x in 'KLO'}},
        stored={x: tuple(zip(*spans)) for x, spans in stored.items()},
        datatype=draw.choice((Datatype.F32, Datatype.F64)),
        alignment=draw.choice((0, 16, 64)),
        cells={x: [at for at in places if draw.random() < 0.5] or places[:1]
               for x in 'MN' if draw.random() < 0.2})
    said, held, own = [], dict(stored), list('TUVWXY')
    was, begun = [x for x in 'CDEF' if draw.random() < 0.3], set()
    readable = ['A', 'B', *was]

    def some(span, share=0.8):
        if draw.random() < share:
            return span
        first = draw.randrange(*span) if draw.random() < 0.5 else span[0]
        return first, draw.randint(first + 1, span[1])

    def state(dest, add, kinds):
        """One operation into `dest`, or none where the two that are drawn
        have nothing in common."""
        kind, of = draw.choice(kinds), draw.choice(readable)
        if of == dest:
            of = draw.choice('AB')
        if kind == 'copy' and of not in 'AB' and draw.random() < 0.8:
            kind = 'operator'
        (high, wide), (tall, broad) = held[dest] if add else stored[
            dest], held[of]
        by, factor = draw.choice('KLO' if kind == 'operator' else 'MN'), None
        spans = {'operator': (high, _met(wide, broad), tall),
                 'mixing': (_met(high, tall), wide, broad),
                 'copy': (_met(high, tall), _met(wide, broad), (0, 1))}[kind]
        if any(first >= end for first, end in spans):
            return False
        share = 0.8 if add else 1.0 if dest in 'CDEF' else 0.95
        spans = [some(spans[0], share), some(spans[1], share), some(spans[2])]
        # What an assignment leaves of a result is what it was.
        add = add or dest in 'CDEF' and tuple(spans[:2]) != stored[dest]
        if kind == 'copy':
            by = None
            if draw.random() < 0.6:
                factor = 'P', (draw.randrange(2), draw.randrange(2))
        ops.windowed(dest, *((by, of) if kind == 'operator' else (of, by)),
                     *spans[:2], None if by is None else spans[2],
                     factor=factor, add=add)
        if not add:
            held[dest] = tuple(spans[:2])
        said.append(f'{dest}{spans[:2]} {"+=" if add else "="} {kind} of '
                    f'{of} by {by or factor} {spans[2]}')
        return True

    into = ('operator', 'mixing', 'mixing', 'copy', 'copy')
    for _ in range(draw.randint(2, 7)):
        if own and draw.random() < 0.45:
            dest = own.pop(0)
            if not state(dest, False, into):
                continue
            for _ in range(draw.choice((0, 0, 1, 1, 2))):
                state(dest, True, into)
        else:
            dest = draw.choice('CDEF'[:draw.randint(1, 4)])
            for _ in range(draw.choice((1, 1, 2, 3))):
                if state(dest, dest in begun or draw.random() < 0.4, into):
                    begun.add(dest)
            if dest not in begun:
                continue
            if dest in readable and draw.random() < 0.9:
                readable.remove(dest)
                continue
        readable.append(dest)
    while not state('C', 'C' in begun, ('operator',)):
        pass
    return ops, f'{rows} x {columns}: ' + '; '.join(said)


@pytest.mark.oracle
@pytest.mark.parametrize('block', BLOCKS)
@pytest.mark.parametrize('form', ['slots', 'rows', 'lanes', 'elements'])
def test_random_lists(form, block):
    """Each list a form takes, with a barrier wherever a lane reads what
    another wrote; of the others the kernel is another form's."""
    taken = 0
    for seed in range(BLOCK * block, BLOCK * (block + 1)):
        ops, said = _drawn(seed)
        gen, found = _built(ops, form)
        if found != {'elements': 'element', 'rows': 'slots'}.get(form, form):
            continue
        taken += 1
        masked, races = (1,) if seed % 3 == 0 else (), []
        assert not _wrong(ops, gen, masked=masked, races=races), (seed, said)
        assert not races, (seed, said)
    assert taken

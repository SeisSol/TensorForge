# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The slot form where a product mixes an operand of fewer columns than the
output, and where several products read one value.

Of a face's two traces a Godunov flux takes the characteristics that enter
the cell: three for the nine quantities of the elastic equations, one for
the four acoustic ones.  Traces that store those alone are a third of the
memory, and a third of the shuffles of a corrector: a lane past their
columns holds none of them, and the shuffles bring every lane those there
are.  The viscoelastic correctors, as SeisSol hands them over, mix nine
columns for an output of 15 or 27.  A lift in stages -- the face's own
matrix, and each further layer of the cell's rows from the one ahead of it
by a few numbers a row -- has layers that are read twice, by the cell and
by the next stage: a lane computes each once.
"""

from __future__ import annotations

import copy
import functools
import re
import warnings

import pytest

import test_multi_element as me
import test_nodal_corrector as nodal
import test_slot_cover as cover
from harness.subject import Subject
from tensorforge.generators import element_group as eg
from tensorforge.reference import kernel_eval

#: The characteristics that enter a cell through a face.
WAVES = {'elastic': 3, 'acoustic': 1}

#: Four faces.
FACES = range(4)


def _box(tensor, axis, size):
    """`tensor` stored in `size` rows or columns."""
    for key in ('shape', 'sizes'):
        tensor['storage'][key][axis] = size


def _entering(description, faces=FACES):
    """The corrector whose `faces` hold the entering characteristics alone:
    in both traces, in the reflected one and in the jump, and the flux
    matrix a row for each."""
    waves = 3 if _columns(description) == 9 else 1
    few = set()
    for face, (reflect, own, _, flux, _) in enumerate(
            nodal._faces(description)):
        if face not in faces:
            continue
        few |= {reflect['args'][1]['name'], reflect['result']['name'],
                own['args'][0]['name'], own['result']['name']}
        matrix = flux['args'][1]
        matrix['bbox'][1][0] = waves
        _box(nodal._tensor(description, matrix['name']), 0, waves)
    for name in few:
        _box(nodal._tensor(description, name), 1, waves)
    for operation in description['operations']:
        for access in (operation['result'], *operation['args']):
            if access['name'] in few:
                access['bbox'][1][1] = waves
    return description


def _columns(description):
    return description['operations'][-1]['result']['bbox'][1][1]


def _operator(description, name, rows, columns, numbers):
    """A constant of `rows` x `columns`, stored by the entries of
    `numbers`."""
    tensor = copy.deepcopy(nodal._tensor(description, 'traceReflection'))
    entries = sorted(numbers)
    tensor.update(
        name=name, storage={'type': 'spp', 'shape': [rows, columns],
                            'entries': [list(at) for at in entries]},
        values={'kind': 'entries',
                'data': [[list(at), numbers[at]] for at in entries]})
    description['tensors'].append(tensor)


def _layers(rows):
    """The rows of a lift's layers: a face's 10 at o4, then 6, 3 and 1."""
    order = next(n for n in range(12) if n * (n + 1) // 2 == rows)
    return [n * (n + 1) // 2 for n in range(order, 0, -1)]


def _staged(description):
    """The corrector whose lift is taken in stages: the face's own matrix,
    each further layer from the one ahead of it by three numbers a row, and
    every layer added where it lies in the cell.  The last face adds its
    layers behind its last stage."""
    faces, columns = nodal._faces(description), _columns(description)
    rows = faces[0][-1]['result']['bbox'][1][0]
    layers = _layers(faces[0][-1]['args'][0]['bbox'][1][1])
    for stage, (height, ahead) in enumerate(zip(layers, layers[:1] + layers)):
        _operator(description, f'liftStage({stage})', height, ahead, {
            (i, j): 0.25 + (5 * i + 3 * j) % 7 / 8
            for i in range(height) for j in range(ahead)
            if stage == 0 or (j - i) % ahead < 3})

    def product(like, dest, matrix, source, shape, add):
        operation = copy.deepcopy(like)
        operation['result']['name'] = dest
        operation['result']['bbox'][1][0] = shape[0]
        operation['args'][0].update(name=matrix, bbox=[[0, 0], list(shape)])
        operation['args'][1].update(name=source,
                                    bbox=[[0, 0], [shape[1], columns]])
        operation['linear']['add'] = add
        return operation

    operations = []
    for face, (*ahead, lift) in enumerate(faces):
        source = lift['args'][1]['name']
        stages, places, at = [], [], 3 * face
        for stage, height in enumerate(layers):
            layer = f'liftLayer({face},{stage})'
            tensor = copy.deepcopy(nodal._tensor(description,
                                                 lift['args'][1]['name']))
            tensor['name'] = layer
            _box(tensor, 0, height)
            description['tensors'].append(tensor)
            _operator(description, f'liftPlace({face},{stage})', rows, height,
                      {((at + i) % rows, i): 1.0 for i in range(height)})
            stages.append(product(
                lift, layer, f'liftStage({stage})', source,
                (height, layers[max(stage - 1, 0)]), False))
            places.append(product(
                lift, 'Q', f'liftPlace({face},{stage})', layer,
                (rows, height), copy.deepcopy(lift['linear']['add'])))
            source, at = layer, at + height
        operations += ahead + (
            stages + places if face == FACES[-1] else
            [step for pair in zip(stages, places) for step in pair])
    description['operations'] = operations
    return description


#: What the recorded corrector is made to be: every face on the entering
#: characteristics; all but the first, a face whose flux takes more of them;
#: the lift in stages; both; and the first face's jump lifted as it is,
#: into as many of the cell's columns.
CHANGES = {
    None: lambda description: description,
    'entering': _entering,
    'one-whole': functools.partial(_entering, faces=(1, 2, 3)),
    'staged': _staged,
    'both': lambda description: _staged(_entering(description)),
}


def _lifted(description):
    """The faces' jumps lifted without a flux, the first one's of the
    entering characteristics into as many of the cell's columns."""
    description = nodal._jump(_entering(description, faces=(0,)))
    lift = description['operations'][3]
    waves = lift['args'][1]['bbox'][1][1] = WAVES['elastic']
    lift['result']['bbox'][1][1] = waves
    return description


CHANGES['lifted'] = _lifted


def _added_to(description):
    """The lift in stages whose last face adds to its first layer behind the
    stage that reads it: the cell takes three rows of the sum, the stage more
    of what was there before."""
    description, layer = _staged(description), f'liftLayer({FACES[-1]},0)'
    operations = description['operations']
    written = next(operation for operation in operations
                   if operation['result']['name'] == layer)
    at, placed = next(
        (n, operation) for n, operation in enumerate(operations)
        if operation['result']['name'] == 'Q'
        and operation['args'][1]['name'] == layer)
    again = copy.deepcopy(written)
    again['linear'] = copy.deepcopy(placed['linear'])
    operations.insert(at, again)
    place = nodal._tensor(description, placed['args'][0]['name'])
    for cells, column in ((place['storage']['entries'], lambda at: at[1]),
                          (place['values']['data'], lambda at: at[0][1])):
        cells[:] = [cell for cell in cells if column(cell) < 3]
    return description


CHANGES['added-to'] = _added_to


def _description(change, system='elastic', order=4, precision='s'):
    return CHANGES[change](nodal._description(system, order, precision))


@functools.lru_cache(maxsize=None)
def _subject(change, system='elastic', order=4, precision='s'):
    return Subject(_description(change, system, order, precision),
                   cover.TYPES[precision])


@functools.lru_cache(maxsize=None)
def _built(change, system='elastic', order=4, precision='s', **options):
    """In the slot form -- cached: the tests only read it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen = _subject(change, system, order, precision).build(
            'sm_100a', 'cuda', **{**cover.SLOTS, **options})
    assert eg.plan_form(gen.built._element_group) == 'slots'
    return gen


def _shuffles(gen):
    return gen.get_kernel().count('tensorforge::gather<32>(')


def _plan(description, precision='s'):
    section = nodal._section(description)
    return eg.slots_plan(section, me._context('sm_100a', precision,
                                              **nodal.SLOTS))


# -- fewer columns -------------------------------------------------------------- #

@pytest.mark.parametrize('system,order,precision', [
    ('elastic', 4, 's'), ('elastic', 6, 'd'), ('acoustic', 4, 'd'),
    ('acoustic', 6, 's')])
def test_the_shuffles_bring_the_columns_there_are(system, order, precision):
    """A row of a face's jump: a shuffle for every characteristic, not for
    every quantity."""
    plan, why = _plan(_description('entering', system, order, precision),
                      precision)
    assert plan is not None, why
    assert plan.exchange.broadcast
    assert plan.exchange.count == WAVES[system]
    rows = 4 * nodal.FACE_ROWS[order]
    assert _shuffles(_built('entering', system, order,
                            precision)) == rows * WAVES[system]
    assert _shuffles(_built(None, system, order, precision)
                     ) == rows * nodal.QUANTITIES[system]


def test_a_face_that_takes_more_of_them_gets_those():
    """Nine shuffles a row for the face that mixes nine, three for the
    others."""
    plan, why = _plan(_description('one-whole'))
    assert plan is not None, why
    assert plan.exchange.count == 9
    assert _shuffles(_built('one-whole')) == 10 * (9 + 3 * 3)


@pytest.mark.parametrize('system,order,change', [
    ('elastic', 4, 'entering'), ('acoustic', 4, 'entering'),
    ('elastic', 4, 'one-whole'), ('elastic', 4, 'lifted'),
    ('viscoelastic', 6, None)])
@pytest.mark.parametrize('rows', ['off', 1])
def test_no_lane_reads_past_a_trace(system, order, change, rows, monkeypatch):
    """What is read of an element's traces: every number there is, and
    nothing behind them -- where a column is read by accesses that cover it,
    no more than the rest of one."""
    subject = _subject(change, system, order)
    gen = _built(change, system, order, slot_cover=rows)
    read = kernel_eval.Slot.read
    seen = {}

    def reading(self, base, at):
        seen.setdefault(base, set()).add(int(at))
        return read(self, base, at)

    monkeypatch.setattr(kernel_eval.Slot, 'read', reading)
    monkeypatch.setattr(kernel_eval.Interp, '_place',
                        staticmethod(lambda count, at: at.off % count))
    assert subject.judged(gen, padding_kept=True) == 'right'
    held = {tensor.name: tensor for descr in gen.descr_list
            for op in descr.operations()
            for tensor in [access.tensor for access in op.ops]
            if tensor.alias.startswith('faceTraces')}
    assert len(held) == 8
    for name, tensor in held.items():
        size = int(tensor.shape[0]) * int(tensor.shape[1])
        reads = [at for base, at in seen.items()
                 if base.split('@')[0] == name]
        assert reads
        for at in reads:
            assert set(range(size)) <= at
            assert max(at) < (size if rows == 'off' else -(-size // 4) * 4)


def test_a_column_that_covers_is_read_as_one():
    """The accesses that cover a column of a trace (`slot_cover`): the
    traces of fewer columns take them as well."""
    found = cover._covers(_built('entering', slot_cover=10))
    assert len(found) == 8
    assert not any(cover._singles(_built('entering', slot_cover=10), operand)
                   for operand in found)


def _from_the_second(description):
    """The characteristics in the second to the fourth column."""
    for face in nodal._faces(_entering(description)):
        few = {face[0]['result']['name'], face[1]['result']['name'],
               face[0]['args'][1]['name'], face[1]['args'][0]['name']}
        for operation in face:
            for access in (operation['result'], *operation['args']):
                if access['name'] in few:
                    access['bbox'][0][1] += 1
                    access['bbox'][1][1] += 1
        matrix = face[3]['args'][1]
        matrix['bbox'][0][0] += 1
        matrix['bbox'][1][0] += 1
        for name in few:
            _box(nodal._tensor(description, name), 1, 4)
        _box(nodal._tensor(description, matrix['name']), 0, 4)
    return description


def _into_three(description):
    """A flux of nine quantities into three."""
    for _, _, _, flux, lift in nodal._faces(description):
        few = {flux['result']['name'], flux['args'][1]['name']}
        for name in few:
            _box(nodal._tensor(description, name), 1, 3)
        for access in (flux['result'], flux['args'][1], lift['args'][1],
                       lift['result']):
            access['bbox'][1][1] = 3
    return description


def _own_alone(description):
    """The flux of the cell's own trace as it is stored."""
    faces = nodal._faces(description)
    for _, own, _, flux, _ in faces:
        flux['args'][0]['name'] = own['args'][0]['name']
    description['operations'] = [op for face in faces for op in face[3:]]
    return description


@pytest.mark.parametrize('change,columns,output', [
    (_from_the_second, (1, 4), (0, 9)), (_into_three, (0, 9), (0, 3))])
def test_other_columns_than_the_first_are_refused(change, columns, output):
    """A lane holds the column of its own number, of an operand that has no
    more of them than the output: of what it copies, and of what it mixes as
    it is."""
    copied = change(nodal._description())
    assert _plan(copied) == (None, (
        f'traceJumpOnce1 copies columns {columns} of faceTraces(0), not the '
        f"output's {output}"))
    assert _plan(_own_alone(change(nodal._description()))) == (None, (
        f'faceTraces(0) mixes columns {columns}, not the first of the '
        f"output's {output}"))


def test_the_lanes_form_takes_no_copy_of_fewer_columns():
    """Its lanes would read past the operand."""
    section = nodal._section(_description('lifted'))
    context = me._context('sm_100a', 's', **nodal.LANES)
    plan, why = eg.lanes_plan(section, context)
    assert plan is None
    assert why == ("traceJumpOnce1 copies columns (0, 3) of faceTraces(0), "
                   "not the output's (0, 9)")


# -- auto ------------------------------------------------------------------------ #

#: The rounds of the per-element kernel ahead of the slot form for the
#: viscoelastic correctors at o2 to o8 (`LANES_ONLY_CHOICES`), of 15 columns
#: and of 27, by the element type: a digit an order, `-` where `auto` builds
#: the per-element kernel alone.
ROUNDS = {('sm_100a', 's'): ('0000001', '0000000'),
          ('sm_100a', 'd'): ('000000-', '0000000')}


@pytest.mark.parametrize('arch,precision', ROUNDS)
def test_the_rows_of_the_viscoelastic_correctors(arch, precision):
    for columns, rounds in zip((15, 27), ROUNDS[arch, precision]):
        rows = [eg.lanes_only_row('mixed', arch, cover.TYPES[precision], n,
                                  columns)
                for n in nodal.CELL_ROWS.values()]
        assert ''.join('-' if row is None else str(row.rounds)
                       for row in rows) == rounds, columns


@pytest.mark.parametrize('system', ['viscoelastic', 'viscoelastic-fused'])
def test_auto_takes_the_viscoelastic_correctors(system):
    """In the slot form at every batch."""
    context = me._context('sm_100a', 's', multi_element='auto')
    section = nodal._section(_description(None, system, 6))
    group, why = eg.auto_plan(section, context)
    assert eg.plan_form(group) == 'slots', why
    assert eg.dispatch_choice(section, context, 'slots') is None


# -- a value several products read --------------------------------------------- #

@pytest.mark.parametrize('system,order,change,columns', [
    ('elastic', 4, 'staged', 9), ('elastic', 4, 'both', 3),
    ('acoustic', 6, 'both', 1)])
def test_a_layer_is_computed_once(system, order, change, columns):
    """The first is what the flux of a face's jump is lifted into, the
    others follow from it: as many shuffles as the lift in one product
    has."""
    gen = _built(change, system, order)
    assert _shuffles(gen) == 4 * nodal.FACE_ROWS[order] * columns


def test_a_stage_s_numbers_appear_once_a_face():
    """The stages behind the first: three numbers a row, each multiplied
    with once for every face."""
    description = _description('staged')
    stage = nodal._tensor(description, 'liftStage(1)')
    stage['values']['data'][0][1] = 0.7109375
    gen = Subject(description, cover.TYPES['s']).build(
        'sm_100a', 'cuda', **cover.SLOTS)
    assert len(re.findall(r'0\.7109375', gen.get_kernel())) == 4


# -- the numbers ----------------------------------------------------------------- #

@pytest.mark.parametrize('change,system,order,precision,options', [
    ('entering', 'elastic', 6, 's', {}),
    ('entering', 'acoustic', 4, 'd', {}),
    ('one-whole', 'elastic', 4, 'd', {}),
    ('staged', 'elastic', 4, 's', {}),
    ('staged', 'acoustic', 6, 'd', {}),
    ('both', 'elastic', 4, 'd', {'slot_cover': 1}),
    ('both', 'acoustic', 4, 's', {'multi_element_values': 'memory'}),
    ('lifted', 'elastic', 4, 'd', {}),
    ('added-to', 'elastic', 4, 's', {}),
    (None, 'viscoelastic', 6, 's', {}),
    (None, 'viscoelastic-fused', 6, 's', {'slot_cover': 1})])
def test_the_numbers_are_numpys(change, system, order, precision, options):
    assert _subject(change, system, order, precision).judged(
        _built(change, system, order, precision, **options),
        padding_kept=True) == 'right'

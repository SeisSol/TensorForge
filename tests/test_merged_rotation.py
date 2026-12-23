# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a merged run's temporaries hold where they are read.

A run stated once (`rolling.roll`) hands its temporaries from trip to trip
through `distance + 1` shared buffers that they take in turn
(`Generator._rotate_members`).  A read finds its value there if nothing has
taken the buffer in between, if the buffer is addressed as it was written, and
if the temporary's own writes reached the cells.

The second is what SeisSol's viscoelastic time derivative rests on, whose
anelastic derivatives are temporaries in the descriptions of
`tools/bench/data/seissol63`: `dQane_k` has 35 rows at order 5 and is stored
as 40.  The store ahead of the run lays the first buffer out over the 35, and
the run fills both buffers so.  With the other one reserved over the 40, the
time integral behind the run read the last derivative of an odd number of
trips from the wrong addresses in every column but the first.

The lists here are chains of that kind, small, on the host oracle
(`tensorforge.reference.kernel_eval`, through `tools/host/corpus_check.py`)
against NumPy; then what `rolling.roll` leaves written out, what the generator
refuses once it is built (`Generator._check_rotation`), and the rules of
`analysis.rotation` that neither shows.
"""

from __future__ import annotations

import importlib.util
import json
import lzma
import warnings
from pathlib import Path

import pytest

from tensorforge.analysis import rotation
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators import rolling
from tensorforge.generators.descriptions import GemmDescr, GuardLiteral
from tensorforge.generators.generator import Generator, MergeFallbackWarning
from tensorforge.generators.rolling import ForDescr, roll

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / 'tools' / 'bench' / 'data' / 'seissol63'

#: A temporary's rows as computed and as stored, and its columns.
ROWS, STORED, COLUMNS = 6, 8, 3


def _host():
    path = ROOT / 'tools' / 'host' / 'corpus_check.py'
    spec = importlib.util.spec_from_file_location('rotation_corpus_check',
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOST = _host()


# --- the lists, as yateto describes them ------------------------------------


def _tensor(name):
    """`y..` is a temporary, `A` and `B` are operators, and the rest is the
    caller's."""
    shape = [ROWS, ROWS] if name in 'AB' else [STORED, COLUMNS]
    temporary = name.startswith('y')
    return {'name': name, 'addressing': 'n*N+o&' if temporary else 'n&+o&',
            'residence': 'memory', 'datatype': 'f32',
            'storage': {'shape': shape, 'type': 'bbox', 'start': [0, 0],
                        'sizes': shape},
            'values': None, 'alignment': 0,
            'flags': {'temporary': temporary, 'constant': False}}


def _ref(name, indices, rows, columns=COLUMNS, sliced=False):
    return {'name': name, 'indices': indices,
            'bbox': [[0, 0], [rows, columns]],
            'offset': [0, 0], 'offset_from': None, 'sliced': sliced}


def described(products):
    """`dest = operator source` for every `(dest, operator, source)`, as the
    frontend reads it.  A fourth entry says what is different: `add` adds
    onto the destination, `rows` writes that many of its rows, as a slice or
    with the `rest` promised to be zero, `reads` takes that many rows of the
    source, and `declares` names more of them than the operator takes."""
    tensors, ops = {}, []
    for n, (dest, operator, source, *how) in enumerate(products):
        how = dict(*how)
        rows, reads = how.get('rows', ROWS), how.get('reads', ROWS)
        for name in (dest, operator, source):
            tensors[name] = _tensor(name)
        one = f'_one{n}'
        tensors[one] = {'name': one, 'addressing': '', 'residence': 'argument',
                        'datatype': 'f32',
                        'storage': {'shape': [], 'type': 'full'},
                        'alignment': 0,
                        'values': {'kind': 'entries', 'data': [[[], 1.0]]},
                        'flags': {'temporary': False, 'constant': True}}
        ops.append({
            'type': 'multilinear',
            'result': _ref(dest, ['a', 'b'], rows,
                           sliced=rows != ROWS and not how.get('rest')),
            'args': [_ref(operator, ['a', 'k'], rows, reads),
                     _ref(source, ['k', 'b'], how.get('declares', reads))],
            'condition': [], 'permute': [[0, 1], [0, 1]],
            'target': [[0, -1], [-1, 1]],
            'linear': {'alpha': {'name': one, 'indices': [], 'bbox': None,
                                 'offset': None, 'offset_from': None,
                                 'sliced': False},
                       'add': [0, 1] if how.get('add') else False}})
    return {'version': 7, 'tensors': list(tensors.values()),
            'operations': ops}


def _chain(steps, ahead=(), **how):
    """`y0 = A x`, then `y(k) = A y(k-1)`: `steps` trips of a run."""
    return [('y0', 'A', 'x', ahead)] + [(f'y{k}', 'A', f'y{k - 1}', how)
                                        for k in range(1, steps + 1)]


def _two_terms(steps, back):
    """`y(k) = A y(k-1) + B y(k-back)`, the second term added on."""
    out = [(f'y{k}', 'A', f'y{k - 1}' if k else 'x') for k in range(back)]
    for k in range(back, back + steps):
        out += [(f'y{k}', 'A', f'y{k - 1}'),
                (f'y{k}', 'B', f'y{k - back}', {'add': True})]
    return out


#: name -> (products, merged runs).  No run where the buffers could not hold
#: what the list reads.
LISTS = {
    # the last temporary in the second buffer, which nothing ahead writes,
    # and in the first one
    'three_trips': (_chain(3) + [('out', 'A', 'y3')], 1),
    'four_trips': (_chain(4) + [('out', 'A', 'y4')], 1),
    'two_terms_of_one': (_two_terms(3, 1) + [('out', 'A', 'y3')], 1),
    # both buffers still hold what the last two trips left
    'the_last_two_behind': (_chain(4) + [('out', 'A', 'y4'),
                                         ('more', 'B', 'y3')], 1),
    # the last but two: its buffer has been taken again
    'an_earlier_one_behind': (_chain(4) + [('out', 'A', 'y4'),
                                           ('more', 'B', 'y2')], 0),
    # the first term is written over what the second one reads
    'over_two_steps': (_two_terms(4, 2) + [('out', 'A', 'y5')], 0),
    # rows no trip writes are zero, and the buffer holds the ones before
    'written_in_part': (_chain(4, rows=4) + [('out', 'A', 'y4')], 0),
    # unless each trip clears them
    'the_rest_promised': (_chain(3, rows=4, rest=True)
                          + [('out', 'A', 'y3', {'reads': 5})], 1),
    # a first write that adds starts from zero, and the buffer does not
    'begun_by_adding': (_chain(4, add=True) + [('out', 'A', 'y4')], 0),
    # the store ahead lays its buffer out over the rows that are read of it,
    # which are all of them, and fewer than the trips write
    'a_part_ahead': (_chain(3, {'rows': 4}) + [('out', 'A', 'y3')], 1),
    'a_smaller_one_ahead': (_chain(3, {'rows': 4}, reads=5)
                            + [('out', 'A', 'y3')], 0),
    # the trips clear fewer rows than were filled ahead of them, two boxes
    # for one family (`test_a_body_that_writes_less_keeps_the_layout`)
    'a_larger_one_ahead': (_chain(3, rows=4, rest=True, reads=4)
                           + [('out', 'A', 'y3', {'reads': 5})], 0),
    # rows the operator has no column for are read by nobody
    'declared_over_more': (_chain(3) + [('out', 'A', 'y3',
                                         {'declares': STORED})], 1),
    # a run of single products, `y(k) = A y(k-1)` and `yy(k) = B y(k)` by
    # turns: what they read is no shift of what they write, and `y0` has no
    # turn among the buffers
    'a_chain_and_its_products': (
        [('y0', 'A', 'x')]
        + [product for k in range(1, 4)
           for product in ((f'y{k}', 'A', f'y{k - 1}'),
                           (f'yy{k}', 'B', f'y{k}'))]
        + [('out', 'A', 'y3'), ('more', 'B', 'yy3')], 0),
    # each in its buffer from ahead of the run, which adds onto them
    'all_of_them_ahead': ([(f'y{k}', 'AB'[k % 2], 'x') for k in range(4)]
                          + [(f'y{k}', 'A', f'y{k - 1}', {'add': True})
                             for k in range(1, 4)]
                          + [('out', 'A', 'y3'), ('more', 'B', 'y1')], 1),
}


def _kernel(products):
    return HOST.Kernel(described(products), Datatype.F32, 'sm_90')


def _wrong(kernel, options):
    """How many of the outputs' cells a build gets wrong, and its runs."""
    want = kernel.expected()
    got, runs = kernel.run(options)
    assert want and set(got) == set(want)
    assert any(want.values())
    return sum(abs(got[k] - w) > 1e-9 * max(abs(got[k]), abs(w), 1e-30)
               for k, w in want.items()), runs


@pytest.mark.parametrize('merge', [True, False])
@pytest.mark.parametrize('name', sorted(LISTS))
def test_a_list_computes_what_numpy_does(name, merge):
    products, runs = LISTS[name]
    assert _wrong(_kernel(products), {'merge_variants': merge}) == \
        (0, runs if merge else 0)


# --- SeisSol's viscoelastic time derivative ---------------------------------


def _exported(name):
    """The time derivative of an export, on NVIDIA's host oracle."""
    blob = json.loads(lzma.decompress(
        (EXPORTS / 'cuda' / f'{name}.json.xz').read_bytes()))
    dtype = (Datatype.F64 if blob['config']['precision'] == 'd'
             else Datatype.F32)
    return HOST.Kernel(blob['descriptions']['gpu_derivative'], dtype,
                       'sm_100')


def _layouts(gen):
    """How the merged run's shared buffers are laid out: the buffers its
    tables select from, and the pointers its body reaches them by."""
    from tensorforge.backend.instructions.ptr_manip import (GetElementPtr,
                                                            VariantLoop)
    from tensorforge.backend.symbol import SymbolType
    loop, = [i for i in gen._sections[0].ir if isinstance(i, VariantLoop)]
    symbols = {id(m): m for t in loop.tables for m in t.reachable()
               if m.stype == SymbolType.SharedMem}
    buffers = len(symbols)
    symbols.update({id(s): s for i in loop.regions()[0]
                    if isinstance(i, GetElementPtr) for s in i.defs()
                    if s.stype == SymbolType.SharedMem})
    return buffers, {(tuple(s.data_view.get_dim_strides()),
                      tuple(s.data_view.get_bbox().lower()))
                     for s in symbols.values()}


@pytest.mark.parametrize('name', ['viscoelastic-5-d-s1',
                                  'viscoelastic-5-s-s1'])
def test_the_anelastic_derivatives_buffers_are_laid_out_alike(name):
    """Two buffers over the rows the derivatives have, and not one of them
    over the rows they are stored in."""
    kernel = _exported(name)
    gen = Generator(kernel.descrs(), Context(
        arch='sm_100', backend='cuda', fp_type=kernel._dtype,
        options=Options(merge_variants=True)))
    gen.generate()
    buffers, layouts = _layouts(gen)
    assert buffers == 2
    assert layouts == {((1, 35, 35 * 6), (0, 0, 0))}


@pytest.mark.slow
@pytest.mark.parametrize('options, runs', [
    ({}, 1),                              # as SeisSol builds it
    ({'merge_variants': True}, 1),
    ({'merge_variants': False}, 0),
])
def test_the_viscoelastic_derivative_computes_what_numpy_does(options, runs):
    """Order 5 is the lowest with a run of three trips, the last derivative
    in the second buffer."""
    assert _wrong(_exported('viscoelastic-5-s-s1'), options) == (0, runs)


# --- what the generator refuses once it is built ----------------------------


@pytest.fixture
def reserved_as_stored(monkeypatch):
    """The buffer a rotation reserves laid out over what the temporaries are
    stored in, whatever the run writes."""
    from tensorforge.backend.instructions.memory.store import ReserveShrMem
    init = ReserveShrMem.__init__

    def stored(self, context, dest, shr_mem, bbox):
        init(self, context, dest, shr_mem, dest.obj.get_bbox())
    monkeypatch.setattr(ReserveShrMem, '__init__', stored)


def test_buffers_laid_out_two_ways_are_refused(reserved_as_stored):
    products, _ = LISTS['three_trips']
    with pytest.raises(InternalError, match='of y3 hold another value'):
        _kernel(products).run({'merge_variants': True})


@pytest.mark.parametrize('name', sorted(n for n, (_, runs) in LISTS.items()
                                        if not runs
                                        and n != 'a_larger_one_ahead'))
def test_what_should_not_have_been_rolled_is_refused(name, monkeypatch):
    """The check does not lean on `rolling.roll` having left these lists
    written out."""
    monkeypatch.setattr(rolling, '_buffers_suffice', lambda *_: True)
    with pytest.raises(InternalError, match='a merged run turns temporaries'):
        _kernel(LISTS[name][0]).run({'merge_variants': True})


def test_a_body_that_writes_less_keeps_the_layout(monkeypatch):
    """The store ahead laid the buffer out over more rows than a trip clears,
    and the trips' stores go where it has them.  Rolled all the same, the
    list is right and the check has nothing to refuse."""
    monkeypatch.setattr(rolling, '_buffers_suffice', lambda *_: True)
    assert _wrong(_kernel(LISTS['a_larger_one_ahead'][0]),
                  {'merge_variants': True}) == (0, 1)


def test_by_default_what_is_refused_is_built_written_out(reserved_as_stored):
    """The default merges to fit an instruction cache.  It does without the
    merging, says so, and the kernel is right."""
    products, _ = LISTS['three_trips']
    with pytest.warns(MergeFallbackWarning, match='hold another value'):
        assert _wrong(_kernel(products),
                      {'merge_icache_fraction': 1e-6}) == (0, 0)


def test_fewer_buffers_than_the_run_needs_are_refused():
    """`rotate_slots` states the number of buffers, and one is too few for a
    body that reads the trip before's value after its first store.  A body
    that reads it in one operation does with one."""
    one = {'merge_variants': True, 'rotate_slots': 1}
    with pytest.raises(InternalError, match='hold another value'):
        _kernel(LISTS['two_terms_of_one'][0]).run(one)
    assert _wrong(_kernel(LISTS['three_trips'][0]), one) == (0, 1)


# --- the rules --------------------------------------------------------------


def _temporary(alias, rows=ROWS):
    return Tensor([rows, COLUMNS], Addressing.STRIDED,
                  BoundingBox([0, 0], [rows, COLUMNS]), alias=alias,
                  is_tmp=True, datatype=Datatype.F32)


def _view(tensor, rows=None, sliced=False):
    box = None if rows is None else BoundingBox([0, 0], [rows, COLUMNS])
    return SubTensor(tensor, box, sliced=sliced)


def _product(dest, source, add=False):
    rows = dest.bbox.upper()[0]
    operator = Tensor([rows, source.bbox.upper()[0]], Addressing.NONE,
                      alias='A', datatype=Datatype.F32)
    return GemmDescr(trans_a=False, trans_b=False, a=SubTensor(operator),
                     b=source, c=dest, alpha=1.0, beta=1.0 if add else 0.0)


def _given():
    return SubTensor(Tensor([ROWS, COLUMNS], Addressing.STRIDED, alias='x',
                            datatype=Datatype.F32))


def _result():
    return SubTensor(Tensor([ROWS, COLUMNS], Addressing.STRIDED, alias='out',
                            datatype=Datatype.F32))


def _played(*products):
    """The first fault of `(trip, dest, source, add)` operations over buffers
    of the temporaries' own, or as `place` says."""
    return [rotation.step(_product(dest, source, add), trip)
            for trip, dest, source, add in products]


def _own(use, trip):
    return rotation.Place.dense(id(use.tensor), use.tensor.get_bbox())


def _shared(use, trip):
    return rotation.Place.dense('s0', use.tensor.get_bbox())


def test_in_a_buffer_of_its_own_a_temporary_holds_what_is_read():
    y, z = _temporary('y'), _temporary('z')
    played = _played((None, _view(y), _given(), False),
                     (None, _view(z), _view(y), False),
                     (None, _view(y), _view(z), True),
                     (None, _result(), _view(y), False))
    assert rotation.first_fault(played, _own) is None


def test_a_temporary_another_one_was_written_over_does_not():
    """In place one operation reads before it writes; the next finds the
    other's value."""
    y, z = _temporary('y'), _temporary('z')
    played = _played((None, _view(y), _given(), False),
                     (None, _view(z), _view(y), False),
                     (None, _result(), _view(z), False))
    assert rotation.first_fault(played, _shared) is None
    played += _played((None, _result(), _view(y), False))
    fault = rotation.first_fault(played, _shared)
    assert (fault.tensor, fault.why) == (y, rotation.OTHER)
    assert (fault.cells, fault.of) == (ROWS * COLUMNS, ROWS * COLUMNS)
    assert fault.step is played[-1]


def test_a_buffer_read_through_other_strides_holds_the_first_column():
    y = _temporary('y')
    played = _played((None, _view(y), _given(), False),
                     (None, _result(), _view(y), False))

    def place(use, trip):
        rows = STORED if use is played[-1].reads[0] else ROWS
        return rotation.Place('s0', y.get_bbox(), (1, rows), STORED * COLUMNS)
    fault = rotation.first_fault(played, place)
    assert fault.why == rotation.OTHER
    assert (fault.cells, fault.of) == (ROWS * (COLUMNS - 1), ROWS * COLUMNS)


@pytest.mark.parametrize('reads', [False, True])
def test_a_use_past_the_end_of_its_buffer_is_a_fault(reads):
    y = _temporary('y')
    played = _played((None, _view(y), _given(), False),
                     (None, _result(), _view(y), False))

    def place(use, trip):
        short = (use is played[-1].reads[0]) == reads
        full = rotation.Place.dense('s0', y.get_bbox())
        return rotation.Place('s0', full.box, full.strides,
                              full.size - (1 if short else 0))
    fault = rotation.first_fault(played, place)
    assert (fault.why, fault.cells) == (rotation.OUTSIDE, 1)
    assert fault.step is played[1 if reads else 0]


def test_what_a_first_write_leaves_out_is_zero_outside_of_a_run_alone():
    """Ahead of a run the store clears its buffer for the cells a later
    operation reads and none writes.  A trip's store clears what an
    assignment promises: the rest of a tensor it writes a window of, and
    nothing past a slice."""
    def fault(trip, sliced, add=False):
        y = _temporary('y')
        return rotation.first_fault(
            _played((trip, _view(y, 4, sliced), _given(), add),
                    (trip, _result(), _view(y), False)), _own)
    for sliced in (False, True):
        assert fault(None, sliced) is None
        assert fault(None, sliced, add=True) is None
    assert fault(0, sliced=False) is None
    assert fault(0, sliced=True).why == rotation.UNDEFINED
    assert fault(0, sliced=True).cells == (ROWS - 4) * COLUMNS
    assert fault(0, sliced=False, add=True).why == rotation.UNDEFINED


def test_a_window_s_zeros_go_no_further_than_its_buffer():
    """A buffer laid out over the window has no room for the zeros around it,
    and nothing reads them there."""
    y, z = _temporary('y'), _temporary('z')
    played = _played((None, _view(z), _given(), False),
                     (None, _view(y, 4), _given(), False),
                     (None, _result(), _view(z), False))
    window = rotation.Place.dense('s0', BoundingBox([0, 0], [4, COLUMNS]))

    def place(use, trip):
        return window if use.tensor is y else _own(use, trip)
    assert rotation.first_fault(played, place) is None


def test_a_write_under_a_guard_leaves_what_was_there():
    """Where the guard is false the value of before is the one read behind
    it, so it has to be there still."""
    y, z = _temporary('y'), _temporary('z')
    flag = SubTensor(Tensor([], Addressing.STRIDED, alias='q',
                            datatype=Datatype.BOOL))
    guarded = _product(_view(y), _given())
    guarded.condition = [GuardLiteral(flag)]
    played = _played((None, _view(y), _given(), False),
                     (None, _view(z), _given(), False))
    played.append(rotation.step(guarded))
    assert rotation.first_fault(played, _own) is None
    fault = rotation.first_fault(played, _shared)
    assert (fault.tensor, fault.why) == (y, rotation.OTHER)


def test_a_run_s_trips_are_played_on_their_members():
    """Each trip by the temporaries it stands for, named as the stand-ins the
    one body has."""
    descrs = DescriptionReader(None, {}).read(
        described(LISTS['three_trips'][0]))[0]
    rolled = roll(descrs, min_count=3)
    loop, = [d for d in rolled if isinstance(d, ForDescr)]
    trips = [s for s in rotation.steps(rolled) if s.trip is not None]
    assert [s.trip for s in trips] == [0, 1, 2]
    assert [[u.tensor.alias for u in s.uses()] for s in trips] == \
        [['y0', 'y1'], ['y1', 'y2'], ['y2', 'y3']]
    stand_ins = [v.tensor for v in loop.stand_ins()]
    for s in trips:
        assert all(any(u.name is t for t in stand_ins) for u in s.uses())
    assert [[u.name for u in s.uses()] for s in trips[1:]] == \
        [[u.name for u in trips[0].uses()]] * 2


def test_a_temporary_is_looked_for_under_every_name_it_has():
    """On some trip two operands of the body may be one temporary, each
    reached through a pointer of its own."""
    def square(alias, is_tmp=True):
        return SubTensor(Tensor([ROWS, ROWS], Addressing.STRIDED, alias=alias,
                                is_tmp=is_tmp, datatype=Datatype.F32))

    def product(dest, a, b):
        return GemmDescr(trans_a=False, trans_b=False, a=a, b=b, c=dest,
                         alpha=1.0, beta=0.0)
    y, u, v, w = (square(alias) for alias in 'yuvw')
    one = rotation.step(product(y, y, y), 0, product(w, u, v))
    assert [use.tensor for use in one.uses()] == [y.tensor] * 3
    assert [use.name for use in one.uses()] == [u.tensor, v.tensor, w.tensor]


def test_the_kernels_are_built_without_a_warning():
    """No list here needs the fallback the last section is about."""
    for products, _ in LISTS.values():
        with warnings.catch_warnings():
            warnings.simplefilter('error', MergeFallbackWarning)
            Generator(DescriptionReader(None, {}).read(
                described(products))[0], Context(
                    arch='sm_90', backend='cuda', fp_type=Datatype.F32,
                    options=Options(merge_icache_fraction=1e-6))).generate()

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.dense_copies`: an operator the caller stores sparse, read from a
dense copy in the generated file where the lanes run along its rows.

Checked: which operators are copied and which of their readers read the copy,
decided from the descriptions (`operator_copies.dense_copies`); what the file
then holds -- a table named after its numbers, no such parameter, and no lane
that looks for its entry; which kernels keep the operator as it is stored, and
which targets copy one without being asked; and the numbers, on the host oracle
against NumPy, for the kernel and for the one on fewer lanes beside it, no lane
reading outside of a table.  CPU only; `tests/cases/dense_copies_*` run on the
GPU."""

from __future__ import annotations

import contextlib
import importlib
import io
import re

import numpy as np
import pytest

import sycl_oracle
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import FullSPP, MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import Options
from tensorforge.generators import narrow, operator_copies
from tensorforge.plan import tables
from tensorforge.generators.generator import Generator
from tensorforge.generators.operator_copies import dense_copies, read_ahead
from tensorforge.plan.descriptions import MultilinearDescr
from tensorforge.reference import kernel_eval

F32, F64 = Datatype.F32, Datatype.F64
ROWS, COLS, WIDTH = 41, 20, 4


def _mask(rows=ROWS, cols=COLS):
    """As SeisSol's traces of single degrees: up to four runs of rows a
    column, one of them at the first entry of the storage, one at the last,
    and rows with more entries than a lane gathers."""
    mask = np.zeros((rows, cols), dtype=bool, order='F')
    for c in range(cols):
        for start, length in ((c, 3), (c + 5, 9), (2 * c + 16, 6)):
            mask[start:start + length, c] = True
    mask[rows - 2:, cols - 1] = True
    return mask


SMALL = _mask()


def _numbers(mask, seed=5):
    values = np.random.default_rng(seed).uniform(0.5, 1.5, size=mask.shape)
    return np.where(mask, values, 0.0)


def _operator(mask=None, alias='S', datatype=F64, addressing=Addressing.NONE,
              **given):
    """An operator with entries where `mask` says, stored sparse."""
    mask = _mask() if mask is None else mask
    given.setdefault('data', _numbers(mask))
    return Tensor(list(mask.shape), addressing, alias=alias,
                  datatype=datatype, spp=MaskSPP(mask), **given)


def _own(shape, alias, datatype=F64):
    return Tensor(list(shape), Addressing.STRIDED, alias=alias,
                  datatype=datatype)


def _view(tensor, rows, cols):
    return SubTensor(tensor, BoundingBox([rows[0], cols[0]],
                                         [rows[1], cols[1]]))


def _product(operator, dest='C', cols=(0, COLS), datatype=F64, first=0):
    """`dest[i,j] = operator[i,k] B[k,j]` over the columns `cols` and the rows
    from `first` on: the lanes run along the operator's rows."""
    rows, all_cols = map(int, operator.shape)
    return MultilinearDescr(
        _view(_own([rows, WIDTH], dest, datatype), (first, rows), (0, WIDTH)),
        [_view(operator, (first, rows), cols),
         _view(_own([all_cols, WIDTH], f'B{dest}', datatype), cols,
               (0, WIDTH))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])


# -- which operators, and which readers ---------------------------------------- #

def test_the_readers_along_its_rows_share_one_copy():
    """Over the box of all they read, dense, with zeros wherever the operator
    has no entry, whatever its numbers say there; the caller's description is
    what it was."""
    mask, stray = _mask(), _numbers(_mask())
    stray[~mask] = 99.0
    operator = _operator(mask, data=stray)
    descrs = [_product(operator, 'C', (0, 12)), _product(operator, 'D', (3, 17))]
    out, (clone,) = dense_copies(descrs)
    assert [d.ops[0].tensor for d in out] == [clone, clone]
    assert [list(d.ops[0].bbox.lower()) for d in out] == [[0, 0], [0, 3]]
    assert all(new.ops[1] is old.ops[1] for new, old in zip(out, descrs))
    assert clone.residence is Residence.MODULE and clone.dense_copy
    assert clone.is_dense() and isinstance(clone.spp, FullSPP)
    assert (list(clone.bbox.lower()), list(clone.bbox.upper())) == (
        [0, 0], [ROWS, 17])
    np.testing.assert_array_equal(clone.data, np.where(mask, stray, 0.0))
    assert all(d.ops[0].tensor is operator for d in descrs)
    assert operator.residence is Residence.MEMORY and not operator.is_dense()
    assert operator.data[~mask].min() == 99.0


def test_a_copy_is_stored_as_a_tensor_nobody_built_for():
    """What an earlier build of the caller's list derived of the operator's
    numbers says nothing of the copy."""
    operator, fresh = _operator(), _operator()
    # The setters refuse a sparse operator an order of its cells.
    stored = [f'_{field}' if hasattr(type(operator), field) else field
              for field in (*operator_copies._UNSTORED,
                            *tables.DERIVED)]
    for field in stored:
        setattr(operator, field, 'of the operator')
    _, (clone,) = dense_copies([_product(operator)], 3)
    assert clone.alias == 'S@3'
    assert ([getattr(clone, field) for field in stored]
            == [getattr(fresh, field, None) for field in stored])
    assert {getattr(operator, field) for field in stored} == {'of the operator'}


def test_two_operators_are_two_copies():
    first, second = _operator(alias='S'), _operator(alias='T')
    out, copies = dense_copies([_product(first), _product(second, 'D')], 1)
    assert [c.alias for c in copies] == ['S@1', 'T@2']
    assert [d.ops[0].tensor for d in out] == copies


def _second():
    """`C[i,j] = B[i,k] S[k,j]`: every lane multiplies by the same entry."""
    return MultilinearDescr(
        SubTensor(_own([WIDTH, COLS], 'C')),
        [SubTensor(_own([WIDTH, ROWS], 'B')), SubTensor(_operator())],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])


def _transposed():
    """`C[i,j] = S[k,i] B[k,j]`: the lanes run along its columns."""
    return MultilinearDescr(
        SubTensor(_own([COLS, WIDTH], 'C')),
        [SubTensor(_operator()), SubTensor(_own([ROWS, WIDTH], 'B'))],
        [[-1, 0], [-1, 1]], [[0, 1], [0, 1]])


def _permuted():
    """The same said by a permutation of its axes."""
    return MultilinearDescr(
        SubTensor(_own([COLS, WIDTH], 'C')),
        [SubTensor(_operator()), SubTensor(_own([ROWS, WIDTH], 'B'))],
        [[0, -1], [-1, 1]], [[1, 0], [0, 1]])


def _across():
    """`C[i,j] = S[j,k] B[k,i]`: its rows are the result's columns."""
    return MultilinearDescr(
        SubTensor(_own([WIDTH, ROWS], 'C')),
        [SubTensor(_operator()), SubTensor(_own([COLS, WIDTH], 'B'))],
        [[1, -1], [-1, 0]], [[0, 1], [0, 1]])


@pytest.mark.parametrize('reader', [_second, _transposed, _permuted, _across])
def test_any_other_reader_goes_on_with_what_is_stored(reader):
    descr = reader()
    out, copies = dense_copies([descr])
    assert copies == [] and out[0] is descr
    # and beside one that reads the copy
    operator, = (op.tensor for op in descr.ops if op.tensor.alias == 'S')
    out, (clone,) = dense_copies([descr, _product(operator, 'D')])
    assert out[0] is descr and out[1].ops[0].tensor is clone


@pytest.mark.parametrize('operator', [
    dict(data=None), dict(addressing=Addressing.STRIDED),
    dict(residence=Residence.CODE)],
    ids=['no numbers', 'one an element', 'in the code'])
def test_which_operators_are_not_copied(operator):
    descr = _product(_operator(**operator))
    out, copies = dense_copies([descr])
    assert copies == [] and out[0] is descr


def test_an_operator_stored_dense_is_not_copied():
    whole = Tensor([ROWS, COLS], Addressing.NONE, alias='S', datatype=F64,
                   data=_numbers(_mask()))
    assert dense_copies([_product(whole)])[1] == []


def test_a_copy_has_so_many_cells_at_most(monkeypatch):
    """Of the box that is read: a table is numbers in the file."""
    descrs = [_product(_operator(), cols=(0, 12))]
    monkeypatch.setattr(operator_copies, 'DENSE_CELLS', ROWS * 12)
    assert len(dense_copies(descrs)[1]) == 1
    monkeypatch.setattr(operator_copies, 'DENSE_CELLS', ROWS * 12 - 1)
    assert dense_copies(descrs) == (descrs, [])


def _in_runs(columns):
    """An operator whose columns are stored in so many runs of rows each."""
    mask = np.zeros((ROWS, len(columns)), dtype=bool, order='F')
    for c, runs in enumerate(columns):
        for run in range(runs):
            start = c % 10 + 12 * run
            mask[start:start + 7, c] = True
    return mask


@pytest.mark.parametrize('columns,first,copied', [
    ([1] * 6, 0, False), ([1, 1, 2] * 2, 0, False), ([1, 2] * 3, 0, True),
    # a column that holds nothing asks a lane nothing
    ([2, 0, 0, 1], 0, True),
    # a run that began ahead of the window is one of its runs
    ([1, 2] * 3, 3, True), ([1] * 6, 3, False)])
def test_an_operator_of_few_runs_a_column_is_read_as_it_is_stored(
        columns, first, copied):
    descrs = [_product(_operator(_in_runs(columns)), cols=(0, len(columns)),
                       first=first)]
    assert len(dense_copies(descrs, runs=1.5)[1]) == copied
    assert len(dense_copies(descrs)[1]) == 1


@pytest.mark.parametrize('cols,copied', [
    # 6 and 4 + 3 * 3 runs in 6 and 7 columns
    ((0, 7), False),
    # 6 and 3 * 3 in 6 and 3
    ((4, 7), True)], ids=['whole', 'window'])
def test_one_decision_for_all_operators_of_a_kernel(cols, copied):
    """By the runs its products find in the windows they read, all together:
    a kernel with copies of some of its operators was never timed."""
    few = _operator(_in_runs([1] * 6))
    many = _operator(_in_runs([1] * 4 + [3] * 3), 'T')
    descrs = [_product(few, 'C', (0, 6)), _product(many, 'D', cols)]
    out, copies = dense_copies(descrs, runs=1.5)
    assert len(copies) == 2 * copied
    assert [d.ops[0].tensor for d in out] == (copies or [few, many])


def _beside(count, mask=None):
    """A product with an operator stored sparse, and `count` of its size with
    one stored dense."""
    whole = Tensor([ROWS, COLS], Addressing.NONE, alias='W', datatype=F64,
                   data=_numbers(np.ones((ROWS, COLS), dtype=bool)))
    return [_product(_operator(mask))] + [_product(whole, dest)
                                          for dest in 'DE'[:count]]


@pytest.mark.parametrize('count,copied', [(0, True), (1, True), (2, False)])
def test_copies_for_less_than_half_of_a_kernel_are_not_made(count, copied):
    """By the operations of its products, all of them."""
    descrs = _beside(count)
    out, copies = dense_copies(descrs, part=0.5)
    assert len(copies) == copied
    assert [new is not old for old, new in zip(descrs, out)] == (
        [copied] + [False] * count)
    assert len(dense_copies(descrs)[1]) == 1


def _shifted(operator, dest='E', first=11):
    """`dest[i,j] = operator[i + first,k] B[k,j]`."""
    return MultilinearDescr(
        SubTensor(_own([ROWS - first, WIDTH], dest)),
        [SubTensor(operator, BoundingBox([0, 0], [ROWS - first, COLS]),
                   [first, 0]), SubTensor(_own([COLS, WIDTH], f'B{dest}'))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])


@pytest.mark.parametrize('readers,first,ahead', [
    ([_product], 0, False), ([_shifted], 11, False),
    ([lambda s: _product(s, first=11)], 11, True),
    # the copy begins a row earlier, for the second reader
    ([lambda s: _product(s, first=11), lambda s: _shifted(s, first=10)],
     10, True),
    ([lambda s: _product(s, first=11), _product], 0, False)],
    ids=['whole', 'shifted', 'later', 'both', 'later and whole'])
def test_whose_first_number_a_lane_may_read_ahead_of(readers, first, ahead):
    """A lane ahead of a window whose rows are its result's: not where the
    operator is shifted against the result, and none where another reader
    begins as many rows earlier."""
    operator = _operator()
    out, (clone,) = dense_copies([reader(operator) for reader in readers])
    assert list(clone.bbox.lower()) == [first, 0]
    assert any(tensor is clone for tensor in read_ahead(out)) is ahead


# -- what the file holds ------------------------------------------------------- #

def _built(descrs, arch='sm_100a', backend='cuda', datatype=F64, **options):
    options.setdefault('multi_element', 'off')
    options.setdefault('lanes_dispatch', 'off')
    gen = Generator(descrs, Context(arch=arch, backend=backend,
                                    fp_type=datatype,
                                    options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen


def _tables(text):
    return {name: [float(x.rstrip('f')) for x in values.split(',')]
            for name, values in re.findall(
                r'(?:const|constexpr|static __device__) (?:float|double) '
                r'(tf_op_\w+)\[\d+\] = \{([^}]*)\};', text)}


def _pointers(gen):
    """The tensors the caller passes."""
    signature = re.search(r'kernel_\w+\(([^)]*)\)', gen.get_kernel())[1]
    return len(set(re.findall(r'\* (m\d+)\b', signature)))


def _pair(datatype=F64, mask=None, dense=False):
    """Two readers of one operator, over windows of their own; `dense`: which
    the caller stores so."""
    operator = _operator(mask, datatype=datatype)
    if dense:
        operator = Tensor(list(operator.shape), Addressing.NONE, alias='S',
                          datatype=datatype, data=operator.data)
    return [_product(operator, 'C', (0, 12), datatype),
            _product(operator, 'D', (3, 17), datatype)]


def _nameless(text):
    """What a file says but for the names of its kernels, which are made of
    all it says, and its comments, which list the options."""
    return re.sub(r'kernel_[0-9a-f]{8,}\w*', 'NAME', '\n'.join(
        line for line in text.split('\n') if not line.lstrip().startswith('//')))


@pytest.mark.parametrize('arch,backend,given', [
    ('sm_100a', 'cuda', {}), ('pvc', 'oneapi', dict(dense_copies='on')),
    ('sm_90', 'acpp', dict(dense_copies='on'))])
def test_the_file_holds_the_copy_and_no_lane_looks_for_its_entry(
        arch, backend, given):
    """One table with every entry of the box, and nothing asked of the caller;
    the kernel asks no more questions than that of an operator stored
    dense."""
    gen = _built(_pair(), arch, backend, **given)
    stored = _built(_pair(), arch, backend, dense_copies='off')
    whole = _built(_pair(dense=True), arch, backend)
    table, = _tables(gen.get_kernel()).values()
    entries = _numbers(_mask())[:, :17]
    np.testing.assert_allclose(sorted(x for x in table if x),
                               np.sort(entries[entries != 0]))
    assert _tables(stored.get_kernel()) == {}
    assert (_pointers(gen), _pointers(stored)) == (4, 5)
    # A lane that looks for its entry selects its place among the runs.
    asked, dense, searched = ((text.count('?'), text.count('if (')) for text in (
        built.get_kernel() for built in (gen, whole, stored)))
    assert asked == dense and searched[0] > asked[0]


@pytest.mark.parametrize('packed', ['auto', 'off'])
def test_a_copy_is_laid_out_though_the_host_prepares_nothing(packed):
    """The host does not store it (`Options.prepare_operands`)."""
    descrs = _pair(F32, _mask(120, 40))
    free, bound = (_tables(_built(descrs, datatype=F32, pack_operands=packed,
                                  prepare_operands=asked).get_kernel())
                   for asked in (True, False))
    assert free and free == bound
    plain = _entries_by_columns(_mask(120, 40), 17)
    assert list(free.values()) != [plain]


def _entries_by_columns(mask, cols):
    """The table of a copy nobody gave an order."""
    return [float(np.float32(x))
            for x in _numbers(mask)[:, :cols].ravel(order='F')]


def _few(entries):
    """An operator with `entries` a row, in all of its columns."""
    mask = np.zeros((ROWS, COLS), dtype=bool, order='F')
    for r in range(ROWS):
        for i in range(entries):
            mask[r, (7 * r + 3 * i) % COLS] = True
    return mask


@pytest.mark.parametrize('entries,most,copied', [
    (1, 1, False), (1, 0, True), (4, 4, False), (4, 3, True),
    # more than half of the 20 columns' steps
    (11, 11, True)])
def test_a_product_that_gathers_its_entries_reads_no_copy(entries, most,
                                                          copied):
    """It has their numbers in tables of its own
    (`MultilinearInstruction._ell_plan`), as without the option."""
    descrs = [_product(_operator(_few(entries)))]
    assert len(dense_copies(descrs, 0, most)[1]) == copied
    gen, stored = (_built(descrs, dense_copies=asked, ell_gather=most)
                   for asked in ('auto', 'off'))
    assert gen._spread is copied and not stored._spread
    assert ('tf_ell' in gen.get_kernel()) is not copied
    assert ('tf_op_' in gen.get_kernel()) is copied
    assert (_texts(gen) == _texts(stored)) is not copied


def test_the_steps_of_a_gathering_product_are_those_of_each_round_of_lanes():
    """Four entries a row in four columns, and one a row in five others: the
    second round of lanes takes one step for its five, the first all four of
    its own, and five are more than half of nine."""
    mask = np.zeros((40, 9), dtype=bool, order='F')
    mask[:32, :4] = True
    mask[range(32, 40), [4, 5, 6, 7, 8, 4, 5, 6]] = True
    descrs = [_product(_operator(mask), cols=(0, 9))]
    assert len(dense_copies(descrs, 0, 4)[1]) == 1
    gen = _built(descrs, ell_gather=4)
    assert gen._spread and 'tf_ell' not in gen.get_kernel()
    assert 'tf_ell' not in _built(descrs, ell_gather=4,
                                  dense_copies='off').get_kernel()


def test_a_window_without_entries_is_not_copied():
    mask = _mask()
    mask[:, :5] = False
    assert dense_copies([_product(_operator(mask), cols=(0, 5))])[1] == []


def test_the_operator_is_passed_where_another_reads_it_as_stored():
    operator = _operator()
    beside = MultilinearDescr(
        SubTensor(_own([COLS, WIDTH], 'E')),
        [SubTensor(operator), SubTensor(_own([ROWS, WIDTH], 'BE'))],
        [[-1, 0], [-1, 1]], [[0, 1], [0, 1]])
    gen = _built([_product(operator), beside])
    assert len(_tables(gen.get_kernel())) == 1
    assert _pointers(gen) == 5


def _texts(gen):
    return [_nameless(text) for text in (gen.get_kernel(), gen.get_launcher(),
                                         gen.get_header())]


@pytest.mark.parametrize('arch,backend', [
    ('gfx942', 'hip'), ('pvc', 'acpp'), ('sm_100a', 'acpp'),
    ('sm_90', 'oneapi')])
def test_no_copy_unasked(arch, backend):
    descrs = _pair(mask=_in_runs([3] * COLS))
    gen, stored = (_built(descrs, arch, backend, dense_copies=asked)
                   for asked in ('auto', 'off'))
    assert not gen._spread and _texts(gen) == _texts(stored)
    assert _built(descrs, arch, backend, dense_copies='on')._spread


@pytest.mark.parametrize('arch,backend', [('sm_100a', 'cuda'),
                                          ('pvc', 'oneapi')])
def test_a_copy_unasked_is_the_one_that_is_asked_for(arch, backend):
    asked, unasked = (_built(_pair(mask=_in_runs([3] * COLS)), arch, backend,
                             dense_copies=word) for word in ('on', 'auto'))
    assert unasked._spread and _texts(asked) == _texts(unasked)


@pytest.mark.parametrize('columns,others,copied', [
    ([3] * COLS, 0, True), ([3] * 19 + [2], 0, False),
    ([3] * COLS, 1, True), ([3] * COLS, 2, False)],
    ids=['three runs a column', 'fewer', 'half of the kernel', 'a third'])
def test_on_intel_a_copy_unasked_takes_runs_and_a_part_of_the_kernel(
        columns, others, copied):
    """More than one that is asked for, and than one under CUDA."""
    descrs = _beside(others, _in_runs(columns))
    gen, stored, asked = (_built(descrs, 'pvc', 'oneapi', dense_copies=word)
                          for word in ('auto', 'off', 'on'))
    assert gen._spread is copied
    assert (_texts(gen) == _texts(stored)) is not copied
    assert asked._spread and _built(descrs)._spread


def test_the_explicit_vector_reads_no_copy():
    """Every element of its operator is one of its kernel's reads by name."""
    gen, stored = (_built(_pair(F32), 'pvc', 'esimd', F32, dense_copies=asked)
                   for asked in ('on', 'off'))
    assert not gen._spread and _texts(gen) == _texts(stored)


@pytest.mark.parametrize('entries', [1, 3])
def test_an_operator_of_few_entries_has_its_copy_where_no_lane_gathers(
        entries):
    """A work-item reads no register of another's by an index of its own
    (`Lexic.gather`): the product goes through all columns, and does so
    through a copy."""
    descrs = [_product(_operator(_few(entries), datatype=F32), datatype=F32)]
    gen = _built(descrs, 'pvc', 'oneapi', F32, dense_copies='on')
    assert gen._spread and gen._context.get_user_options().ell_gather == 3
    assert len(_tables(gen.get_kernel())) == 1
    assert 'tf_ell' not in gen.get_kernel()
    _judge(gen, _few(entries), dests=('C',))


@pytest.mark.parametrize('columns,copied', [
    ([1] * COLS, False), ([1, 1, 2, 1] * 5, False), ([1, 2] * 10, True)],
    ids=['one run', 'five in four columns', 'three in two'])
@pytest.mark.parametrize('arch,backend,options', [
    ('pvc', 'oneapi', {}), ('pvc', 'acpp', {}),
    ('pvc', 'oneapi', dict(split_predicated_load=False)),
    ('sm_90', 'acpp', {}), ('gfx942', 'hip', {})],
    ids=lambda given: ' '.join(f'{k}={v}' for k, v in given.items())
    if isinstance(given, dict) else given)
def test_where_a_run_takes_no_branch_an_operator_of_one_a_column_has_no_copy(
        arch, backend, options, columns, copied):
    """On Intel (`Options.split_predicated_load`)."""
    mask = _in_runs(columns)
    gen, stored = (_built([_product(_operator(mask))], arch, backend,
                          dense_copies=asked, **options)
                   for asked in ('on', 'off'))
    unbranched = gen._context.get_user_options().split_predicated_load
    assert unbranched is (arch == 'pvc' and not options)
    assert gen._spread is (copied or not unbranched)
    assert (_texts(gen) == _texts(stored)) is not gen._spread
    _judge(gen, mask, stored=not gen._spread, dests=('C',))


def test_a_multi_element_kernel_reads_the_operator_as_it_is_stored():
    """That form multiplies by the entries alone, and would by every zero of a
    copy: a list it takes is left to it, and one it declines is not offered it
    again with the copies, though it takes an operator stored dense."""
    forced = dict(datatype=F32, multi_element='force')
    one, both = [_product(_operator(datatype=F32), datatype=F32)], _pair(F32)
    taken = _built(one, multi_element_fma='slots', **forced)
    assert taken._element_group is not None and not taken._spread
    assert _tables(taken.get_kernel()) == {}
    for descrs, form in ((both, 'slots'), (one, 'warp')):
        alone = _built(descrs, multi_element_fma=form, **forced)
        assert alone._element_group is None and alone._spread
        _judge(alone, SMALL, dests=[d.dest.tensor.alias for d in descrs])


def test_the_option_takes_auto_on_and_off(monkeypatch):
    target = Context(arch='sm_100a', backend='cuda', fp_type=F32).target
    assert Options().resolve(target).dense_copies == 'auto'
    for word in (' OFF', 'On'):
        monkeypatch.setenv('TF_DENSE_COPIES', word)
        assert Options().resolve(target).dense_copies == word.strip().lower()
    monkeypatch.setenv('TF_DENSE_COPIES', '1')
    with pytest.raises(ValueError):
        Options().resolve(target)


# -- the numbers ---------------------------------------------------------------- #

def _judge(gen, mask, stored=False, dests=('C', 'D'), above=0, windows=None):
    """That the kernel `gen` of `_pair`, or of its first product, computes on
    the host oracle what NumPy does, and leaves zeros in the `above` rows ahead
    of a window.  Only one that reads the operator as it is `stored` finds its
    entries in memory; what is there for any other is no number.  `windows`:
    the columns of the products of another list, all where it has none."""
    entries = _numbers(mask)
    entries[:above] = 0.0
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    held = [float(entries[r, c]) for c in range(mask.shape[1])
            for r in range(mask.shape[0]) if mask[r, c]]
    names = {tensor.alias: tensor.name for tensor in gen._matrix_list}
    src = gen.get_kernel()
    if 'sycl::queue' in src:
        src = sycl_oracle.restated(src, lanes)
    # The whole block: a matrix instruction reads the lanes of a warp or a
    # wave, which several multiplications may share.
    memory = kernel_eval.evaluate_wave(
        src, lanes, seed=5, globals_only=True, mults=mults, block=True,
        preset={names['S']: held} if stored else {})
    seed = kernel_eval.Slot(5)
    if windows is None:
        windows = {'C': (0, 12), 'D': (3, 17)} if len(dests) > 1 else {}
    for dest in dests:
        first, last = windows.get(dest, (0, mask.shape[1]))
        shape = (mask.shape[1], WIDTH)
        b = np.array([seed.read(names[f'B{dest}'], i)
                      for i in range(shape[0] * shape[1])]
                     ).reshape(shape, order='F')
        want = entries[:, first:last] @ b[first:last]
        got = np.array([memory.get((names[dest], i), np.nan)
                        for i in range(want.size)]
                       ).reshape(want.shape, order='F')
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


WHOLE = _mask(120, 40)


@pytest.mark.parametrize('datatype', [F32, F64], ids=['F32', 'F64'])
@pytest.mark.parametrize('mask', [SMALL, _mask(30), WHOLE],
                         ids=['41 rows', '30 rows', '120 rows'])
@pytest.mark.parametrize('options', [
    {}, dict(lanes_per_mult=8), dict(lanes_per_mult=16),
    dict(pack_operands='off'), dict(prepare_operands=False),
    dict(pack_operands='off', prepare_operands=False),
    dict(merge_variants=True), dict(dense_copies='off')],
    ids=lambda options: ' '.join(f'{k}={v}' for k, v in options.items())
    or 'auto')
def test_the_kernel_computes_what_numpy_does(options, mask, datatype):
    gen = _built(_pair(datatype, mask), datatype=datatype, **options)
    assert gen._spread is ('dense_copies' not in options)
    assert ('tf_op_' in gen.get_kernel()) is gen._spread
    _judge(gen, mask, stored='dense_copies' in options)


@pytest.mark.parametrize('arch', ['sm_80', 'sm_90', 'sm_120'])
def test_on_every_architecture(arch):
    gen = _built(_pair(F32), arch, datatype=F32)
    assert gen._spread
    _judge(gen, SMALL)


@pytest.mark.parametrize('datatype', [F32, F64], ids=['F32', 'F64'])
@pytest.mark.parametrize('mask', [SMALL, WHOLE], ids=['41 rows', '120 rows'])
@pytest.mark.parametrize('arch,backend,options', [
    ('pvc', 'oneapi', {}), ('pvc', 'oneapi', dict(lanes_per_mult=32)),
    ('pvc', 'oneapi', dict(pack_operands='off', prepare_operands=False)),
    ('pvc', 'acpp', {}), ('sm_90', 'acpp', {}), ('gfx942', 'hip', {}),
    ('gfx90a', 'hip', {}), ('gfx1150', 'hip', {})],
    ids=lambda given: ' '.join(f'{k}={v}' for k, v in given.items())
    if isinstance(given, dict) else given)
def test_on_every_target_that_is_asked_for_copies(arch, backend, options, mask,
                                                  datatype):
    gen = _built(_pair(datatype, mask), arch, backend, datatype,
                 dense_copies='on', **options)
    assert gen._spread and len(_tables(gen.get_kernel())) == 1
    _judge(gen, mask)


def _reads_ahead(gen):
    """Of each table of operators, whether it begins with the zeros for the
    lanes ahead of the first number."""
    text = gen.get_kernel()
    ahead = {name: not any(numbers[:Generator.COPY_HEAD])
             for name, numbers in _tables(text).items()}
    for name, zeros in ahead.items():
        address = f'{name}[{Generator.COPY_HEAD}]'
        assert (f'&{address}' in text) is zeros, name
    return list(ahead.values())


#: Every operator in a copy, however few entries its rows have; and products
#: of enough rows and columns on the matrix path.
COPIES = dict(ell_gather=0)
MATRIX = dict(ell_gather=0, tensor_cores=True)
ASKED = dict(ell_gather=0, dense_copies='on')
#: AMD's products read the rows of other lanes from their registers.
SHARED = dict(ell_gather=0, dense_copies='on', preload_shards=False)


@pytest.mark.parametrize('datatype', [F32, F64], ids=['F32', 'F64'])
@pytest.mark.parametrize('first', [0, 5, 37])
@pytest.mark.parametrize('arch,backend,options', [
    ('sm_100a', 'cuda', COPIES), ('sm_100a', 'cuda', MATRIX),
    ('sm_90', 'cuda', MATRIX), ('sm_80', 'cuda', MATRIX),
    ('pvc', 'oneapi', ASKED), ('gfx942', 'hip', ASKED),
    ('gfx942', 'hip', SHARED), ('gfx90a', 'hip', SHARED),
    ('gfx1100', 'hip', SHARED)],
    ids=['sm_100a', 'sm_100a tiles', 'sm_90 tiles', 'sm_80 tiles', 'pvc',
         'gfx942', 'gfx942 shared', 'gfx90a shared', 'gfx1100 shared'])
def test_a_copy_that_begins_at_a_later_row(arch, backend, options, first,
                                           datatype):
    """The lanes ahead of it use none of its numbers.  A product by matrix
    tiles reads the rows of whole tiles, theirs with the others': in the first
    column those are zeros in front of the copy, and the oracle lets no lane
    read what is in front of a table."""
    gen = _built([_product(_operator(WHOLE, datatype=datatype), 'C', (0, 40),
                           datatype, first)], arch, backend, datatype,
                 **options)
    clone, = gen._module_operands
    assert gen._spread and list(clone.bbox.lower()) == [first, 0]
    assert ('mma.sync' in gen.get_kernel()) is (options is MATRIX)
    assert _reads_ahead(gen) == [first > 0]
    _judge(gen, WHOLE, dests=('C',), above=first)


def test_a_merged_run_of_copies_that_begin_at_a_later_row():
    """One loop over the products, each trip the address of the next one's
    first number."""
    gen = _built([_product(_operator(WHOLE, alias), dest, (0, 40), first=5)
                  for alias, dest in ('SC', 'TD', 'UE')], merge_variants=True,
                 **MATRIX)
    assert len(gen._descr_list) == 1 and len(gen._module_operands) == 3
    # of the same numbers, and so one table
    assert _reads_ahead(gen) == [True]
    _judge(gen, WHOLE, dests='CDE', above=5, windows={})


@pytest.mark.parametrize('first', [0, 5])
def test_the_narrow_kernel_s_own_table_begins_with_zeros_too(monkeypatch,
                                                             first):
    """The table it reads an operator from that the caller stores dense
    (`Generator._settle_own_operands`)."""
    for rule in ('no_use', 'refusal'):
        monkeypatch.setattr(narrow, rule, lambda gen, wide: None)
    whole = Tensor([120, 40], Addressing.NONE,
                   BoundingBox([first, 0], [120, 40]), alias='S',
                   datatype=F32, data=_numbers(WHOLE))
    gen = _built([_product(whole, cols=(0, 40), datatype=F32, first=first)],
                 datatype=F32, lanes_dispatch='auto', **MATRIX)
    slim = gen.built._narrow
    assert len(slim._own_tables) == 1 and not slim._spread
    assert _reads_ahead(slim) == [first > 0]
    _judge(slim, WHOLE, dests=('C',), above=first)


@pytest.mark.parametrize('arch,backend,name', [
    ('sm_100a', 'cuda', 'dense_copies_windows'),
    ('sm_100a', 'cuda', 'dense_copies_narrow_f64'),
    ('pvc', 'oneapi', 'dense_copies_asked'),
    ('sm_90', 'acpp', 'dense_copies_asked')])
def test_the_cases_for_the_gpu_read_copies(arch, backend, name):
    case = importlib.import_module(f'cases.{name}')
    gen = _built(case.descr_list(), arch, backend, case.DTYPE,
                 **getattr(case, 'OPTIONS', {}))
    table, = _tables(gen.get_kernel()).values()
    assert gen._spread and len(table) >= case.MASK.sum()


def test_the_kernel_on_fewer_lanes_has_copies_of_its_own(monkeypatch):
    """In the order its own lanes read them (`Options.lanes_dispatch`)."""
    for rule in ('no_use', 'refusal'):
        monkeypatch.setattr(narrow, rule, lambda gen, wide: None)
    mask = _mask(120, 40)
    gen = _built(_pair(F32, mask), datatype=F32, lanes_dispatch='auto')
    slim = gen.built._narrow
    assert slim is not None and slim._spread and slim._num_threads == 8
    wide, own = gen.built._module_tables, slim._module_tables
    assert len(wide) == len(own) == 1 and set(wide).isdisjoint(own)
    assert set(_tables(gen.get_kernel())) == set(wide) | set(own)
    _judge(gen.built, mask)
    _judge(slim, mask)

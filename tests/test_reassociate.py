# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The operator product ahead of the small product it feeds
(`generators.reassociate`, `Options.reassociate_products`).

Checked on SeisSol's recorded kernels, where the pattern comes from: which
pairs are taken, what the taken ones become, and which are left alone because
the small product would grow.  That the rewritten lists compute the same is
`tools/host/corpus_check.py`'s to say, against NumPy on the original list.
The recorded kernels have no conditions, and no temporary between two such
products that holds less than they run over; both are checked on small
lists.
"""

from __future__ import annotations

import contextlib
import io

import pytest

import seissol_suite as suite
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator
from tensorforge.generators.reassociate import reassociate

SYSTEM = 'elastic-linearck'


def _descrs(config, kernel):
    return DescriptionReader(None, {}).read(
        suite.description(SYSTEM, config, kernel))[0]


def _shapes(d):
    def name(view):
        return f'{view.tensor.alias}{list(view.tensor.shape)}'
    return name(d.dest), [name(o) for o in d.ops]


def test_a_face_product_comes_before_the_flux_matrix():
    """``T0 = I A+; T1 = fMrT T0`` becomes ``U = fMrT I; T1 = U A+``: the
    small product runs over the face's 24 rows instead of the element's
    56, and the four faces' first products all read I."""
    before = _descrs('elastic-linearck-o6-d', 'gpu_localFluxAll')
    after = reassociate(before)
    assert _shapes(after[0]) == ('_tmp0_ax[24, 9]',
                                 ['fMrT(0)[24, 56]', 'I[56, 9]'])
    assert _shapes(after[1]) == ('_tmp1[24, 9]',
                                 ['_tmp0_ax[24, 9]', 'AplusTAll(0)[9, 9]'])
    # The flux matrix's product stays: rDivM has 56 rows, U 24.
    assert after[2] is before[2]
    firsts = [after[i].ops[1].tensor.alias for i in (0, 3, 6, 9)]
    assert firsts == ['I'] * 4


def test_the_volume_is_left_alone_where_the_small_product_would_grow():
    """yateto cuts I to the 35 rows kDivM contracts over, and kDivM has 53
    in its box: the small product would run over more rows."""
    before = _descrs('elastic-linearck-o6-d', 'gpu_volume')
    assert all(a is b for a, b in zip(before, reassociate(before)))


@pytest.mark.parametrize('config,taken', [('elastic-linearck-o4-d', 18),
                                          ('elastic-linearck-o6-d', 30),
                                          ('elastic-linearck-o8-d', 42)])
def test_the_derivative_takes_the_steps_that_shrink(config, taken):
    before = _descrs(config, 'gpu_derivative')
    after = reassociate(before)
    assert sum(1 for a, b in zip(before, after) if a is not b) == taken


def test_without_the_option_nothing_is_rewritten():
    """The rewrite is a gate: off, the generator builds the list as given."""
    import re

    def build(**options):
        ctx = Context(arch='sm_90', backend='cuda', fp_type=Datatype.F64,
                      options=Options(**options))
        gen = Generator(_descrs('elastic-linearck-o4-d',
                                'gpu_neighboringFlux[0]'), ctx)
        with contextlib.redirect_stdout(io.StringIO()):
            gen.generate()
        src = re.sub(r'(?m)^\s*// options:.*$', '', gen.get_kernel())
        return re.sub(r'kernel_kernel_[0-9a-f]+', 'K', src)
    assert build(reassociate_products=False) == build()
    assert build(reassociate_products=True) != build()


def test_a_temporary_written_narrower_than_it_is_read_is_left_alone():
    """`temp_partial_write`: ``tmp[:, 0:6] = B C; D = A tmp`` reads twelve
    columns of a temporary its one writer fills six of -- the rest zero.
    ``(A B) C`` would put products there; on gfx1150 that was 37.7 off."""
    import importlib.util
    import pathlib
    path = (pathlib.Path(__file__).parent / 'cases' / 'slicing'
            / 'temp_partial_write.py')
    spec = importlib.util.spec_from_file_location('temp_partial_write', path)
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    from tensorforge.generators.descriptions import MultilinearDescr

    def flat(descrs):
        return [op for d in descrs for op in d.operations()]

    descrs = flat(case.descr_list())
    out = reassociate(descrs)
    assert all(a is b for a, b in zip(out, descrs)) and len(out) == len(descrs)
    assert all(isinstance(d, MultilinearDescr) for d in out)


# -- products under a condition ------------------------------------------------ #

def _operations():
    """`W = X S` or `Y S`, and `D = F W`: `F` halves the rows."""
    return Operations(flags='c d', temporaries='W', shapes={
        **{name: (16, 4) for name in 'WXY'}, 'S': (4, 4), 'F': (8, 16),
        'D': (8, 4)})


@pytest.mark.parametrize('first,second,taken', [
    ('', '', True), ('', 'c', True), ('c', 'c', True), ('c', 'c d', True),
    ('c', '', False), ('c', '!c', False), ('c d', 'c', False)])
def test_a_pair_keeps_its_conditions(first, second, taken):
    """Each new product runs where the one it stands in for did, and where the
    second may run without the first the two stay as they are: what it reads of
    `W` there is not the first one's."""
    ops = _operations()
    ops.product('W', 'X', 'S', when=first)
    ops.product('D', 'F', 'W', when=second)
    after = reassociate(ops.descriptions)
    assert [a is not b for a, b in zip(after, ops.descriptions)] == [taken] * 2
    assert [d.condition for d in after] == [d.condition
                                            for d in ops.descriptions]


@pytest.mark.parametrize('when', ['', 'd'])
def test_a_temporary_of_two_halves(when):
    """One product where `c` holds and another where it does not.  The second
    was taken for the only writer of what `D` reads, and lost its condition:
    `D` was `F Y S` where `c` holds, too."""
    ops = _operations()
    ops.product('W', 'X', 'S', when=f'c {when}')
    ops.product('W', 'Y', 'S', when=f'!c {when}')
    ops.product('D', 'F', 'W', when=when)
    assert ops.wrong('sm_90', reassociate_products=True) == {}


# -- a temporary that holds less than the products run over ------------------- #

#: The box of `W`, 16 by 4, that it is stored in.
PARTS = {'the first rows': ((0, 0), (10, 4)),
         'the last rows': ((4, 0), (16, 4)),
         'the first columns': ((0, 0), (16, 3)),
         'the last columns': ((0, 1), (16, 4))}


def _chain(**about):
    ops = Operations(temporaries='W', **about, shapes={
        **{name: (16, 4) for name in 'WX'}, 'S': (4, 4), 'F': (8, 16),
        'D': (8, 4)})
    ops.product('W', 'X', 'S')
    ops.product('D', 'F', 'W')
    return ops


@pytest.mark.parametrize('arch', ['gfx942', 'gfx1250', 'sm_90'])
@pytest.mark.parametrize('part', PARTS)
def test_a_temporary_stored_in_part(part, arch):
    """`F W` sums over the rows `W` holds and gives the columns it has, where
    `F X` ran over all rows of `X` and `S` filled every column."""
    ops = _chain(stored={'W': PARTS[part]})
    assert ops.wrong(arch, reassociate_products=True) == {}


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32])
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1201', 'gfx1250'])
def test_a_chain_of_two_operators_with_a_window(arch, datatype):
    """`T = D Z` over the first rows, `Y += (D T) e` over fewer, as a Taylor
    expansion shortens its terms: by default `D D` was summed over all rows
    of `D`."""
    ops = Operations(temporaries='T U', constants='D', datatype=datatype,
                     shapes={**{name: (20, 3) for name in 'TUYZ'},
                             'D': (20, 20), 'E': (3, 3)})
    ops.product('T', 'D', 'Z')
    ops.product('U', 'D', 'T', rows=12)
    ops.product('Y', 'U', 'E', add=True)
    _over(ops, 0, 'T', 16)
    assert ops.wrong(arch) == {}


def _over(ops, at, name, rows):
    """The temporary `name`, written by the operation `at` and read by the
    next one, held to its first `rows` rows."""
    view = SubTensor(ops.tensors[name], BoundingBox(
        [0, 0], [rows, ops.shapes[name][1]]))
    ops.descriptions[at].dest = ops.descriptions[at + 1].ops[1] = view
    compute, literals = ops.computed[at]

    def cut(now):
        compute(now)
        now[name][rows:] = 0
    ops.computed[at] = cut, literals


@pytest.mark.parametrize('stored,taken', [
    ({}, True), *[({'W': box}, False) for box in PARTS.values()],
    # The sum takes no more rows than `W` has, or the result no more columns.
    ({'W': ((0, 0), (10, 4)), 'F': ((0, 0), (8, 10))}, True),
    ({'W': ((0, 0), (10, 4)), 'X': ((0, 0), (10, 4))}, True),
    ({'W': ((0, 0), (16, 3)), 'D': ((0, 0), (8, 3))}, True),
    ({'W': ((0, 0), (16, 3)), 'S': ((0, 0), (4, 3))}, True)])
def test_what_the_two_products_run_over(stored, taken):
    ops = _chain(stored=stored)
    after = reassociate(ops.descriptions)
    assert [a is not b for a, b in zip(after, ops.descriptions)] == [taken] * 2
    assert ops.wrong('gfx942') == {}


@pytest.mark.parametrize('arch', ['gfx942', 'sm_90'])
def test_a_temporary_stored_by_its_cells_is_refused(arch):
    """No result goes into one (`Generator._check_destinations`), and the
    rewrite hid it: `D` had what the cells left out."""
    ops = _chain(cells={'W': [(i, j) for i in range(10) for j in range(4)]})
    with pytest.raises(GenerationError, match='W: a result cannot go into'):
        ops.build(arch, 'hip' if arch.startswith('gfx') else 'cuda',
                  reassociate_products=True)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What this TensorForge tells a caller it does (`interop.FEATURES`,
`interop.supports`).

SeisSol generates its face traces one way where the installed TensorForge
restates a product over blocks of rows (`row_blocks`) and another where it
does not, and its plasticity as one kernel, which reads the stress and
writes it at its end, where such a write reaches the tensor
(`staged_writes`) and as a chain of kernels where it may not; its
predictor stores the derivatives by one launch for all cells where a cell
may leave them out (`optional_outputs`); and its flux comes from the
numbers of a face where the lanes take that by rows (`row_lanes`), from
matrices where they do not, and the neighbor's trace from what that has in
memory where a side of its own can be asked for (`chosen_operands`); and what
a cell hands over its faces it asks of one number of the cell where a bit of
one can say it (`condition_bits`), each in memory padded to whole sectors
where the kernel fills what is behind it (`padded`).  It asks
by name and device backend before it generates.  What is checked here: that
each is answered
yes under the backends its kernels were checked under (`CHECKED`) and no
under every other -- ESIMD refuses `row_blocks` and `repeat` and nobody has
compared the numbers of its staged writes, HIP is not checked for
`row_blocks` yet and AdaptiveCpp for `repeat`, `batch_reduction` and `call`
alone; that a name this TensorForge does not know is answered no; and that
under every backend answered yes the feature is there: SeisSol's statement of
the traces generates with its output in blocks, a tensor read and written
later is NumPy's, an output that some elements leave out is so in the others,
a flux that no lane computes by columns is taken by rows, an element's member
of a family is its own, what a bit says holds for its element, what is behind
an output is zero, a cell runs a loop as often as it takes, a launch has one
number of all its elements, and a cell has what somebody's function gives.
"""

from __future__ import annotations

import copy

import pytest

import tensorforge
import test_multi_element
from small_lists import N, Operations
from sycl_oracle import deviations
from test_repeated import _a_root
from test_row_blocks import (ORDERS, QUANTITIES, _context, _description,
                             _generate, _read)
from test_row_lanes import _flux
from test_staged_operand_written import READ_THEN_ADDED
from tensorforge.common.operation import MinOperator
from tensorforge.plan import element_group

#: The device backends a kernel is generated for, by the names a caller
#: passes, the aliases among them.
BACKENDS = ('cuda', 'hip', 'oneapi', 'acpp', 'esimd', 'hipsycl', 'dpcpp')

#: The features, and the backends each one's kernels were checked under.
CHECKED = {'row_blocks': {'cuda'},
           'staged_writes': {'cuda', 'hip', 'oneapi'},
           'optional_outputs': {'cuda', 'hip', 'oneapi'},
           'row_lanes': {'cuda'},
           'chosen_operands': {'cuda', 'hip', 'oneapi'},
           'condition_bits': {'cuda', 'hip', 'oneapi'},
           'padded': {'cuda', 'hip', 'oneapi'},
           'repeat': {'cuda', 'hip', 'oneapi', 'acpp'},
           'batch_reduction': {'cuda', 'hip', 'oneapi', 'acpp'},
           'call': {'cuda', 'hip', 'oneapi', 'acpp'}}

#: An architecture of each backend a feature is answered yes for.
ARCHS = {'cuda': 'sm_90a', 'hip': 'gfx942', 'oneapi': 'pvc',
         'acpp': 'sm_86'}


def test_every_feature_is_asked_for_here():
    assert sorted(tensorforge.FEATURES) == sorted(CHECKED)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('name', sorted(CHECKED))
def test_a_feature_is_answered_yes_where_it_was_checked(name, backend):
    assert tensorforge.supports(name, backend) is (backend in CHECKED[name])


@pytest.mark.parametrize('name', ['', 'row_block', 'ROW_BLOCKS', 'blocks',
                                  'staged_write'])
def test_a_name_it_does_not_know_is_answered_no(name):
    assert tensorforge.supports(name, 'cuda') is False


@pytest.mark.parametrize('backend', sorted(tensorforge.FEATURES['row_blocks']))
def test_where_row_blocks_is_answered_yes_the_traces_come_out_in_blocks(
        backend):
    """SeisSol's statement, `faceTracesBlock['mqf'] <= rTStack['mfk'] *
    I['kq']`, generated for the backend: its output stored in blocks of a
    face's rows."""
    nf, _ = ORDERS[4]
    descrs, _ = _read(_description(4, 's'))
    gen = _generate(descrs, _context(arch=ARCHS[backend], backend=backend))
    (row,) = [row for row in gen.kernel_info()['operands']
              if row['alias'] == 'faceTracesBlock']
    assert row['row_blocks'] == [nf, QUANTITIES]


@pytest.mark.parametrize('backend',
                         sorted(tensorforge.FEATURES['staged_writes']))
def test_where_staged_writes_is_answered_yes_the_write_reaches_the_tensor(
        backend):
    """`T = A X`, which reads `X` staged under CUDA, then `X += B T`: `X` is
    NumPy's on the host oracle, not as it went in."""
    built, numpys = (_read(copy.deepcopy(READ_THEN_ADDED))[0]
                     for _ in range(2))
    worst = deviations(numpys, _generate(
        built, _context(ARCHS[backend], 'd', backend)))
    assert set(worst) == {'X'} and worst['X'] < 1e-13, worst


@pytest.mark.parametrize('backend',
                         sorted(tensorforge.FEATURES['optional_outputs']))
def test_where_optional_outputs_is_answered_yes_an_element_leaves_one_out(
        backend):
    """`D`, which `C` is made of, stored where its pointer is not null."""
    ops = Operations(optional='D')
    ops.product('D', 'A', 'B')
    ops.product('C', 'D', 'A')
    assert not ops.wrong(ARCHS[backend], backend=backend)


@pytest.mark.parametrize('backend',
                         sorted(tensorforge.FEATURES['chosen_operands']))
def test_where_chosen_operands_is_answered_yes_each_element_reads_its_own(
        backend):
    """`C = F[side] B`, the member that the element's `side` names."""
    ops = Operations(shapes={'F': (N, N, 4)}, constants='F',
                     choices={'side': 4})
    ops.chosen('C', ('F', 'side'), 'B')
    assert not ops.wrong(ARCHS[backend], backend=backend)


@pytest.mark.parametrize('backend',
                         sorted(tensorforge.FEATURES['condition_bits']))
def test_where_condition_bits_is_answered_yes_an_element_s_bits_say_what_runs(
        backend):
    ops = Operations(flags='p q', bits={'p': ('w', 2), 'q': ('w', 9)})
    ops.product('C', 'A', 'B', when='p')
    ops.product('D', 'A', 'B', when='p !q')
    assert not ops.wrong(ARCHS[backend], backend=backend)


@pytest.mark.parametrize('backend', sorted(tensorforge.FEATURES['padded']))
def test_where_padded_is_answered_yes_zeros_fill_the_room_behind(backend):
    """33 numbers of eight bytes, and three to the next 32."""
    ops = Operations(shapes={'C': (3, 11), 'B': (8, 11), 'A': (3, 8)},
                     padded={'C': 32})
    ops.product('C', 'A', 'B')
    assert not ops.wrong(ARCHS[backend], backend=backend)
    assert ops.room_behind('C', 0) == ops.room_behind('C', 1) == [0.0] * 3


@pytest.mark.parametrize('backend', sorted(tensorforge.FEATURES['repeat']))
def test_where_repeat_is_answered_yes_each_point_finds_its_root(backend):
    """`x = sqrt(1 + a a)`, by as many of Newton's steps as that takes."""
    ops = _a_root()
    assert not ops.wrong(ARCHS[backend], backend=backend) and ops.trips > 3


@pytest.mark.parametrize('backend',
                         sorted(tensorforge.FEATURES['batch_reduction']))
def test_where_batch_reduction_is_answered_yes_a_launch_has_one(backend):
    """The smallest number of all elements that the launch does not mask."""
    ops = Operations(shared='e', shapes={'e': ()})
    ops.over_all('e', 'A', MinOperator())
    assert not ops.wrong(ARCHS[backend], batch=5, masked=(2,),
                         backend=backend)


def halved(x):
    return x / 2


@pytest.mark.parametrize('backend', sorted(tensorforge.FEATURES['call']))
def test_where_call_is_answered_yes_a_cell_has_what_it_gives(backend):
    ops = Operations(shapes={'a': (N,), 'c': (N,)})
    ops.called(halved, 'c', ['a'])
    assert not ops.wrong(ARCHS[backend], backend=backend)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_where_row_lanes_is_answered_yes_a_flux_is_taken_by_rows(arch):
    """By a kernel of several elements, as the options are by default."""
    group, why = element_group.planned(
        _flux().descriptions,
        test_multi_element._context(arch, 's', multi_element='auto'))
    assert why == '' and group.section.rows is not None

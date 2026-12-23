# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What this TensorForge tells a caller it does (`interop.FEATURES`,
`interop.supports`).

SeisSol generates its face traces one way where the installed TensorForge
restates a product over blocks of rows (`row_blocks`) and another where it
does not, and its plasticity as one kernel, which reads the stress and
writes it at its end, where such a write reaches the tensor
(`staged_writes`) and as a chain of kernels where it may not.  It asks by
name and device backend before it generates.  What is checked here: that
both are answered yes under CUDA, where their kernels are checked, and no
under every other backend -- ESIMD refuses `row_blocks` and nobody has
compared the numbers of its staged writes, HIP and SYCL are not checked
yet; that a name this TensorForge does not know is answered no; and that
under every backend answered yes the feature is there: SeisSol's statement
of the traces generates with its output in blocks, and a tensor read staged
and written later is NumPy's.
"""

from __future__ import annotations

import pytest

import tensorforge
from test_row_blocks import (ORDERS, QUANTITIES, _context, _description,
                             _generate, _read)
from test_staged_operand_written import F64, READ_THEN_ADDED, _right

#: The device backends a kernel is generated for, by the names a caller
#: passes, the aliases among them.
BACKENDS = ('cuda', 'hip', 'oneapi', 'acpp', 'esimd', 'hipsycl', 'dpcpp')

#: The features, each checked under CUDA alone.
NAMES = ('row_blocks', 'staged_writes')

#: An architecture of each backend a feature is answered yes for.
ARCHS = {'cuda': 'sm_90a'}


def test_every_feature_is_asked_for_here():
    assert sorted(tensorforge.FEATURES) == sorted(NAMES)


@pytest.mark.parametrize('name', NAMES)
def test_a_feature_is_answered_yes_under_cuda(name):
    assert tensorforge.supports(name, 'cuda') is True


@pytest.mark.parametrize('backend', [b for b in BACKENDS if b != 'cuda'])
@pytest.mark.parametrize('name', NAMES)
def test_a_feature_is_answered_no_where_it_is_not_checked(name, backend):
    assert tensorforge.supports(name, backend) is False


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
    """`T = A X`, which reads `X` staged, then `X += B T`: `X` is NumPy's on
    the host oracle, not as it went in."""
    _right(READ_THEN_ADDED, F64, ARCHS[backend])

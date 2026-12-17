# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What this TensorForge tells a caller it does (`interop.FEATURES`,
`interop.supports`).

SeisSol generates its face traces one way where the installed TensorForge
restates a product over blocks of rows (`row_blocks`) and another where it
does not, and asks by name and device backend before it generates.  What is
checked here: that `row_blocks` is answered yes under CUDA, where its
kernels are checked, and no under every other backend -- ESIMD refuses it,
HIP and SYCL are not checked yet; that a name this TensorForge does not know
is answered no; and that under every backend answered yes SeisSol's
statement generates, its output in blocks.
"""

from __future__ import annotations

import pytest

import tensorforge
from test_row_blocks import (ORDERS, QUANTITIES, _context, _description,
                             _generate, _read)

#: The device backends a kernel is generated for, by the names a caller
#: passes, the aliases among them.
BACKENDS = ('cuda', 'hip', 'oneapi', 'acpp', 'esimd', 'hipsycl', 'dpcpp')

#: An architecture of each backend a feature is answered yes for.
ARCHS = {'cuda': 'sm_90a'}


def test_row_blocks_is_answered_yes_under_cuda():
    assert 'row_blocks' in tensorforge.FEATURES
    assert tensorforge.supports('row_blocks', 'cuda') is True


@pytest.mark.parametrize('backend', [b for b in BACKENDS if b != 'cuda'])
def test_row_blocks_is_answered_no_where_it_is_not_checked(backend):
    assert tensorforge.supports('row_blocks', backend) is False


@pytest.mark.parametrize('name', ['', 'row_block', 'ROW_BLOCKS', 'blocks'])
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

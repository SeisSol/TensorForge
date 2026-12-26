# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The nodal branch's predictor (`test_nodal_predictor`) on the host oracle:
the kernel `auto` builds of it, the slot form (`AUTO_READ_THEN_ADDED`),
against the per-element kernel and NumPy, every output -- the time
integral, each order's derivative and `Q`, read as the oracle filled it and
added into -- for a group and seven elements more, both kernels from one
memory.  Within rounding: the slot form sums in an order of its own.

Compared are the cells the description writes.  The rest of an output's box
is no output (`element_group.classify`'s windows of a chained section, whose
rest nothing reads): the slot form leaves it as memory holds it, where the
per-element kernel writes over some of it -- the rest of an order's rows,
the rows the layout pads a column to.  CPU only.
"""

from __future__ import annotations

import pytest

import test_multi_element as me
import test_nodal_predictor as nodal

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

#: Normwise, an element's output against NumPy's, by precision.
TOLERANCE = {'s': 1e-6, 'd': 1e-12}

CASES = [('elastic', 4, 's'), ('elastic', 4, 'd'), ('elastic', 6, 's'),
         ('acoustic', 4, 's'), ('acoustic', 6, 'd')]


def _written(descrs):
    """Each output's cells the description writes, a mask over its box."""
    import numpy as np
    masks = {}
    for d in descrs:
        for op in d.operations():
            t = op.dest.tensor
            if t.is_tmp:
                continue
            (r0, c0), (r1, c1) = t.bbox.lower(), t.bbox.upper()
            mask = masks.setdefault(t.alias, np.zeros(
                (int(r1) - int(r0), int(c1) - int(c0)), dtype=bool))
            (a0, b0), (a1, b1) = op.dest.bbox.lower(), op.dest.bbox.upper()
            mask[int(a0) - int(r0):int(a1) - int(r0),
                 int(b0) - int(c0):int(b1) - int(c0)] = True
    return masks


@pytest.mark.oracle
@pytest.mark.parametrize('system,order,precision', CASES,
                         ids=[f'{s}-o{o}{p}' for s, o, p in CASES])
def test_the_slot_form_against_the_per_element_kernel_on_the_oracle(
        system, order, precision):
    import numpy as np
    # the form alone: the oracle reads one kernel a text, and beside the
    # form stands the kernel of the small batches (`Options.form_dispatch`)
    slots = me._generate(nodal._descrs(system, order, precision),
                         me._context('sm_90', precision, form_dispatch='off',
                                     multi_element='force',
                                     multi_element_fma='slots'))
    group = slots.built._element_group
    assert group is not None and group.lanes.mapping is not None
    element = me._generate(nodal._descrs(system, order, precision),
                           me._context('sm_90', precision))
    assert element.built._element_group is None
    count = group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(slots, count)
    d_tensors, d_inputs, d_scalars, d_after = me._on_the_oracle(element,
                                                                count)
    assert sorted(inputs) == sorted(d_inputs) and scalars == d_scalars
    assert all(np.array_equal(inputs[alias], d_inputs[alias])
               for alias in inputs)
    descrs = nodal._descrs(system, order, precision)
    want = me._reference_all(descrs)(inputs, scalars)
    assert sorted(want) == sorted(['I', 'Q'] + [f'dQ({d})'
                                                for d in range(order)])
    masks = _written(descrs)
    tolerance = TOLERANCE[precision]
    for alias in want:
        mask = masks[alias]
        got, theirs = after(tensors[alias]), d_after(d_tensors[alias])
        for e in range(count):
            ref = want[alias][e][mask]
            scale = np.abs(ref).max() or 1.0
            for name, value in (('slots', got[e][mask]),
                                ('element', theirs[e][mask])):
                error = np.abs(value - ref).max() / scale
                assert error <= tolerance, (alias, e, name, error)
            error = np.abs(got[e][mask] - theirs[e][mask]).max() / scale
            assert error <= tolerance, (alias, e, 'slots-element', error)

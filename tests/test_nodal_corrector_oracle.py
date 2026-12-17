# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The nodal branch's corrector (`test_nodal_corrector`) on the host
oracle: the slot form -- each lane holding its column of a face's jump,
the other columns shuffled to it -- against the per-element kernel and
NumPy, for a group and seven elements more, both kernels from one memory;
and the variants that take the copies into intermediates apart: the jump
alone in the lanes form and the slot form, a jump scaled, an own trace
scaled, an own trace's jump mixed, and mixed into the output itself, the
reflection read from its memory where it is stored by its entries.  Each
variant in the form, and with the options, its own case reaches, so that
a defect of one path fails a case no other defect fails
(`mutation_check`'s group nodalslots).  Within rounding: the slot
form sums in an order of its own.  Compared are the cells the description
writes (`test_nodal_predictor_oracle._written`).  CPU only.
"""

from __future__ import annotations

import pytest

import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
from tensorforge.generators import element_group as eg

#: Normwise, an element's output against NumPy's, by precision.
TOLERANCE = {'s': 1e-6, 'd': 1e-12}

#: The captured corrector, the slot form forced; `auto`, which takes it so.
CASES = [('elastic', 4, 's', 'slots'), ('elastic', 4, 'd', 'slots'),
         ('elastic', 6, 's', 'auto'), ('acoustic', 4, 's', 'slots'),
         ('acoustic', 6, 'd', 'slots')]

#: The variants (`test_nodal_corrector.VARIANTS`), elastic at o4, each in a
#: form and with the options that reach what it is for.
VARIANTS = [('jump', 's', 'slots', {}), ('jump', 'd', 'lanes', {}),
            ('scaled-add', 's', 'slots', {}), ('scaled-own', 's', 'lanes', {}),
            ('scaled-own', 's', 'slots', {}),
            ('own-jump', 'd', 'slots', {}), ('flux-into-q', 's', 'slots', {}),
            ('reflection', 'd', 'slots', {'multi_element_values': 'memory'})]

FORMS = {'slots': corrector.SLOTS, 'lanes': corrector.LANES,
         'auto': {'multi_element': 'auto'}}


def _against_the_per_element_kernel(d, precision, form, **options):
    """`d` built in `form` and per element, both on the oracle from one
    memory, every output the description writes against NumPy and against
    each other, the cells it writes."""
    import numpy as np
    built = me._generate(corrector._read(d), me._context(
        'sm_90', precision, **FORMS[form], **options))
    group = built.built._element_group
    expected = 'slots' if form == 'auto' else form
    assert eg.plan_form(group) == expected
    element = me._generate(corrector._read(d), me._context('sm_90',
                                                           precision))
    assert element.built._element_group is None
    count = group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(built, count)
    d_tensors, d_inputs, d_scalars, d_after = me._on_the_oracle(element,
                                                                count)
    assert sorted(inputs) == sorted(d_inputs) and scalars == d_scalars
    assert all(np.array_equal(inputs[alias], d_inputs[alias])
               for alias in inputs)
    descrs = corrector._read(d)
    want = me._reference_all(descrs)(inputs, scalars)
    assert sorted(want) == ['Q']
    masks = npo._written(descrs)
    tolerance = TOLERANCE[precision]
    for alias in want:
        mask = masks[alias]
        got, theirs = after(tensors[alias]), d_after(d_tensors[alias])
        for e in range(count):
            ref = want[alias][e][mask]
            scale = np.abs(ref).max() or 1.0
            for name, value in ((form, got[e][mask]),
                                ('element', theirs[e][mask])):
                error = np.abs(value - ref).max() / scale
                assert error <= tolerance, (alias, e, name, error)
            error = np.abs(got[e][mask] - theirs[e][mask]).max() / scale
            assert error <= tolerance, (alias, e, f'{form}-element', error)


@pytest.mark.parametrize('system,order,precision,form', CASES,
                         ids=[f'{s}-o{o}{p}-{f}' for s, o, p, f in CASES])
def test_the_corrector_against_the_per_element_kernel_on_the_oracle(
        system, order, precision, form):
    _against_the_per_element_kernel(
        corrector._description(system, order, precision), precision, form)


@pytest.mark.parametrize('variant,precision,form,options', VARIANTS,
                         ids=[f'{v}-{p}-{f}' for v, p, f, _ in VARIANTS])
def test_the_variants_against_the_per_element_kernel_on_the_oracle(
        variant, precision, form, options):
    _against_the_per_element_kernel(
        corrector._variant(variant, 'elastic', 4, precision), precision,
        form, **options)

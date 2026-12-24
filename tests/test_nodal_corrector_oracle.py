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
writes (`test_nodal_predictor_oracle._written`).

The faces summed in an intermediate that the cell takes once are held
apart (`mutation_check`'s group gathered): the cell's value far larger than
the sum, the sum exact, in every form that computes it, to the last bit.
CPU only.
"""

from __future__ import annotations

import pytest

import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
from tensorforge.generators import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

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

#: `auto`'s without the per-element kernel it runs small batches with, which
#: the test builds itself.
FORMS = {'slots': corrector.SLOTS, 'lanes': corrector.LANES,
         'auto': {'multi_element': 'auto', 'form_dispatch': 'off'}}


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


@pytest.mark.oracle
@pytest.mark.parametrize('system,order,precision,form', CASES,
                         ids=[f'{s}-o{o}{p}-{f}' for s, o, p, f in CASES])
def test_the_corrector_against_the_per_element_kernel_on_the_oracle(
        system, order, precision, form):
    _against_the_per_element_kernel(
        corrector._description(system, order, precision), precision, form)


@pytest.mark.oracle
@pytest.mark.parametrize('variant,precision,form,options', VARIANTS,
                         ids=[f'{v}-{p}-{f}' for v, p, f, _ in VARIANTS])
def test_the_variants_against_the_per_element_kernel_on_the_oracle(
        variant, precision, form, options):
    _against_the_per_element_kernel(
        corrector._variant(variant, 'elastic', 4, precision), precision,
        form, **options)


#: The sums the cell takes once (`test_nodal_corrector._summed`), by the form
#: that computes them: the corrector and its jump alone in the slot form, the
#: jump in the lanes form, the reflection lifted alone in the warp form and
#: on the matrix engine, and each per element; and the sum assigned.
SUMS = [('summed', 'slots'), ('summed-jump', 'slots'),
        ('summed-jump', 'lanes'), ('summed-assigned', 'slots'),
        ('summed-jump-assigned', 'lanes'), ('summed-plain', 'warp'),
        ('summed-plain', 'matrix'), ('summed', 'element'),
        ('summed-plain', 'element')]

SUM_FORMS = {'slots': (corrector.SLOTS, 'slots'),
             'lanes': (corrector.LANES, 'lanes'),
             'warp': (dict(corrector.WARP, tensor_cores=False), 'group'),
             'matrix': (dict(corrector.WARP, tensor_cores=True), 'group'),
             'element': ({}, 'element')}

#: What the cell holds before the kernel: a double's neighbors are 8 apart
#: there, and a face's contribution is lost in part where it is added alone.
LARGE = 2.0 ** 55


@pytest.mark.parametrize('variant,form', SUMS,
                         ids=[f'{v}-{f}' for v, f in SUMS])
def test_the_cell_takes_a_sum_whole(variant, form, monkeypatch):
    """The faces' contributions summed before the cell's large value takes
    them, in every form: with small integers in every operand the sum is
    exact, and the cell its value plus that sum, rounded once.  Added face
    after face it would be rounded four times, which moves most cells --
    what the branch sums the faces for.  A cell the sum is assigned to is
    the sum alone."""
    import numpy as np
    from tensorforge.reference import kernel_eval
    d = corrector._variant(variant, 'elastic', 4, 'd')
    for t in d['tensors']:
        if t['residence'] == 'memory' and t['values'] is not None:
            for entry in t['values']['data']:
                entry[1] = float(np.sign(entry[1]) * (1 + round(entry[1]) % 2))
    options, expected = SUM_FORMS[form]
    built = me._generate(corrector._read(d), me._context('sm_90', 'd',
                                                         **options))
    group = built.built._element_group
    assert eg.plan_form(group) == expected
    if group is not None and group.lanes is None:
        assert eg.tiled(group.section) == (form == 'matrix')
    cell, = {op.dest.tensor.name for descr in built.descr_list
             for op in descr.operations()
             if op.dest.tensor.alias == 'Q'}
    fill = kernel_eval.Slot.read

    def read(self, base, idx):
        fresh = (base, int(idx)) not in self.data
        value = fill(self, base, idx)
        if fresh and '@' in base:
            value = LARGE if base.startswith(f'{cell}@') else float(
                round(value / 5))
            self.data[(base, int(idx))] = value
        return value

    monkeypatch.setattr(kernel_eval.Slot, 'read', read)
    count = (1 if group is None else group.elements) + 3
    tensors, inputs, scalars, after = me._on_the_oracle(built, count)
    mask = npo._written(corrector._read(d))['Q']
    assert (inputs['Q'][:, mask] == LARGE).all()
    # The sum itself, exact in a double: the cell from zero.
    total = me._reference_all(corrector._read(d))(
        dict(inputs, Q=np.zeros_like(inputs['Q'])), scalars)['Q'][:, mask]
    assert (total == np.round(total)).all() and np.abs(total).max() < 2 ** 20
    got = after(tensors['Q'])[:, mask]
    held = 0.0 if variant.endswith('assigned') else LARGE
    assert (got == held + total).all()
    assert (total % 8 != 0).mean() > 0.5

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The rows of `element_group.FORM_CHOICES` keyed by the operator work they
measured (`FormChoice.work`, `WORK_SPAN`, `operator_work`).

A row names a kind of section by its signature -- its products and the rows
of its output -- and the signature does not say how large the products are:
SeisSol's DR fluxes, nodalFlux and localFluxNodal, have neighboringFlux's,
their operator a sixth to a half of its, and ran fastest in other forms than
its rows name, both ways (Horizon 133292, Vista 1216364).  What is checked
here: the keyed rows are the kernels the jobs measured, each stating its own
kernel's work, and each such kernel takes its row on the row's targets;
`auto`'s forms of the DR fluxes, the plasticity's conversions and the DR's
addVelocity on the nodal branch -- the seissol63 set's, of the same operators
-- beside neighboringFlux's and localFlux's; a section past a keyed row takes
a later row of its signature; the span's ends are inside it.  CPU only: the
plans.
"""

from __future__ import annotations

import dataclasses

import pytest

import test_form_choices as tfc
import test_multi_element as me
from tensorforge.generators import element_group as eg

AUTO = {'multi_element': 'auto'}
#: The NVIDIA targets a row without architectures holds on.
NVIDIA = ('sm_80', 'sm_90a', 'sm_100a', 'sm_120')
ARCH_OF = {'sm_90': 'sm_90a', 'sm_100': 'sm_100a'}


def _section(descrs):
    section, why = eg.classify(descrs)
    assert section is not None, why
    return section


def _keyed():
    return [row for row in eg.FORM_CHOICES if row.work is not None]


def _precision(tag):
    return 'd' if '-d-' in tag else 's'


#: (signature, work, kernels): each row that states the operator work it
#: measured, and the kernels the jobs measured it on -- `('kernel', name,
#: order)`, `test_form_choices._kernel`'s, or `('s63', capture, name)`, the
#: seissol63 set's, of the nodal branch's operators.
KEYED = [
    ((False, 1, 1, 56, False), 3136,
     [('kernel', 'gpu_neighboringFluxPre[0]', 6)]),
    ((False, 1, 1, 56, False), 1176,
     [('s63', 'elastic-6-s-s1', 'gpu_localFluxNodal[0]'),
      ('s63', 'elastic-6-d-s1', 'gpu_localFluxNodal[0]')]),
    ((False, 1, 1, 56, False), 1848,
     [('s63', 'elastic-6-d-s1', 'gpu_nodalFlux[0]')]),
    ((False, 1, 1, 120, False), 7320,
     [('s63', 'elastic-8-s-s1', 'gpu_nodalFlux[0]')]),
    ((False, 0, 1, 56, False), 4424,
     [('s63', 'elastic-6-d-s1', 'gpu_plConvertToModal')]),
    ((True, 0, 1, 79, False), 4424,
     [('s63', 'elastic-6-s-s1', 'gpu_plConvertToNodal')]),
    ((True, 0, 1, 24, False), 480,
     [('s63', 'elastic-4-s-s1', 'gpu_plConvertToNodal')]),
    ((False, 0, 1, 36, False), 4320,
     [('s63', 'elastic-8-d-s1', 'gpu_addVelocity[0]')])]


def _kernels(entry):
    """`(name, section, precision)` of each kernel a `KEYED` entry names."""
    out = []
    for kind, *key in entry[2]:
        if kind == 'kernel':
            name, order = key
            out.append((f'{name} o{order}s',
                        _section(tfc._kernel(name, order, 's')), 's'))
        else:
            tag, name = key
            out.append((f'{tag} {name}',
                        _section(tfc._seissol63(tag, name)),
                        _precision(tag)))
    return out


@pytest.mark.parametrize('kernel,order,work', [
    ('gpu_neighboringFluxPre[0]', 6, 3136),
    ('gpu_neighboringFluxPre[0]', 8, 14400),
    ('gpu_localFluxAllPre', 6, 12544),
    ('gpu_volume', 6, 5670)])
def test_operator_work_sums_the_operator_boxes(kernel, order, work):
    """The rows an operator product writes times the depth it contracts,
    over the section's operator products: neighboringFlux's 56 x 56 and
    120 x 120, localFluxAll's four faces of 56 x 56, the volume's three
    kDivM windows of 54 x 35 -- and no mixing product."""
    assert eg.operator_work(_section(tfc._kernel(kernel, order, 's'))) == work


def test_the_keyed_rows_are_the_kernels_the_jobs_measured():
    """The rows that state their work are `KEYED`'s, and each states the
    work of the kernels it names, of its signature."""
    assert sorted((r.signature, r.work) for r in _keyed()) == sorted(
        (sig, work) for sig, work, _ in KEYED)
    for entry in KEYED:
        for name, section, _ in _kernels(entry):
            assert eg.slot_signature(section) == entry[0], name
            assert eg.operator_work(section) == entry[1], name


def test_every_kernel_a_keyed_row_measured_takes_it():
    """Each kernel a keyed row names takes the row, at its element type, on
    each architecture of the row -- every NVIDIA target for a row of none."""
    for entry in KEYED:
        row = next(r for r in _keyed()
                   if (r.signature, r.work) == entry[:2])
        archs = ([ARCH_OF[a] for a in row.archs] if row.archs else NVIDIA)
        for name, section, precision in _kernels(entry):
            assert section.dtype in row.dtypes, name
            for arch in archs:
                assert eg.form_choice(section, me._context(
                    arch, precision)) is row, (name, arch)


#: (capture, kernel, precision, arch, form): `auto` on SeisSol's kernels of
#: the seissol63 set -- the nodal branch's DR fluxes, plasticity conversions
#: and addVelocity, of the same operators, as the jobs measured them
#: (Horizon 133292, Vista 1216364) -- and neighboringFlux and the
#: premultiplied localFlux on their rows.
FORMS = [('elastic-6-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_90a', 'slots'),
         ('elastic-6-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_100a', 'slots'),
         ('elastic-6-s-s1', 'gpu_localFluxNodal[0]', 's', 'sm_100a',
          'element'),
         ('elastic-6-s-s1', 'gpu_localFluxNodal[0]', 's', 'sm_90a', 'element'),
         ('elastic-6-s-s1', 'gpu_localFluxNodal[0]', 's', 'sm_120', 'element'),
         ('elastic-6-d-s1', 'gpu_nodalFlux[0]', 'd', 'sm_100a', 'element'),
         ('elastic-6-d-s1', 'gpu_localFluxNodal[0]', 'd', 'sm_90a',
          'element'),
         ('elastic-8-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_100a', 'tile'),
         ('elastic-8-s-s1', 'gpu_localFluxNodal[0]', 's', 'sm_100a', 'tile'),
         ('elastic-8-s-s1', 'gpu_localFluxNodal[1]', 's', 'sm_100a', 'tile'),
         ('elastic-8-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_90a', 'tile'),
         ('elastic-8-s-s1', 'gpu_localFluxNodal[0]', 's', 'sm_90a',
          'element'),
         ('elastic-6-d-s1', 'gpu_plConvertToModal', 'd', 'sm_90a', 'element'),
         ('elastic-6-s-s1', 'gpu_plConvertToModal', 's', 'sm_90a', 'slots'),
         ('elastic-6-s-s1', 'gpu_plConvertToNodal', 's', 'sm_100a', 'element'),
         ('elastic-4-s-s1', 'gpu_plConvertToNodal', 's', 'sm_90a', 'element'),
         ('elastic-4-s-s1', 'gpu_plConvertToNodal', 's', 'sm_100a', 'slots'),
         ('elastic-8-d-s1', 'gpu_addVelocity[0]', 'd', 'sm_100a', 'element'),
         ('elastic-6-d-s1', 'gpu_addVelocity[0]', 'd', 'sm_90a', 'slots'),
         ('elastic-6-s-s1', 'gpu_neighboringFlux[0]', 's', 'sm_100a',
          'element'),
         ('elastic-6-s-s1', 'gpu_localFlux[0]', 's', 'sm_90a', 'element'),
         ('elastic-8-s-s1', 'gpu_neighboringFlux[0]', 's', 'sm_100a', 'tile'),
         ('elastic-8-s-s1', 'gpu_neighboringFlux[0]', 's', 'sm_90a',
          'element'),
         ('elastic-8-s-s1', 'gpu_localFlux[0]', 's', 'sm_100a', 'tile')]


@pytest.mark.parametrize('tag,kernel,precision,arch,form', FORMS,
                         ids=[f'{t}-{k}-{a}' for t, k, _, a, _ in FORMS])
def test_auto_takes_the_nodal_kernels_in_their_forms(tag, kernel, precision,
                                                     arch, form):
    """Under `accuracy=relaxed`, which takes the tile's 3xTF32
    (`test_form_choices.RELAXED`); under the default a tile row's tile
    declines, every other row's form the same."""
    descrs = tfc._seissol63(tag, kernel)
    assert tfc._form(eg.plan(descrs, me._context(
        arch, precision, **AUTO, **tfc.RELAXED))) == form
    default = tfc._form(eg.plan(descrs, me._context(arch, precision,
                                                    **AUTO)))
    assert default != 'tile' if form == 'tile' else default == form


def test_the_span_holds_its_ends_and_past_it_a_later_row(monkeypatch):
    """A keyed row holds from its work over `WORK_SPAN` to its work times
    it, both ends included, and a fifth either side of its work; a section
    past it takes a later row of its signature -- here a copy of the row
    without the key -- and not `auto`'s rule outright."""
    section = _section(tfc._seissol63('elastic-6-s-s1', 'gpu_nodalFlux[0]'))
    work = eg.operator_work(section)
    row = next(r for r in _keyed() if r.signature[3] == 56)
    context = me._context('sm_90a', 's')

    def table(*rows):
        monkeypatch.setattr(eg, 'FORM_CHOICES', tuple(rows))

    for stated in (work * eg.WORK_SPAN, work / eg.WORK_SPAN, work * 1.2,
                   work / 1.2):
        table(dataclasses.replace(row, work=stated))
        assert eg.form_choice(section, context) is not None, stated
    past = dataclasses.replace(row, work=work * eg.WORK_SPAN + 1)
    table(past)
    assert eg.form_choice(section, context) is None
    later = dataclasses.replace(row, work=None, form='slots')
    table(past, later)
    assert eg.form_choice(section, context) is later

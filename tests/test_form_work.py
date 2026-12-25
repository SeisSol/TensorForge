# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The rows of `element_group.FORM_CHOICES` keyed by the operator work they
measured (`FormChoice.work`, `WORK_SPAN`, `operator_work`).

A row names a kind of section by its signature -- its products and the rows
of its output -- and the signature does not say how large the products are:
SeisSol's DR fluxes, nodalFlux and localFluxNodal, have neighboringFlux's,
their operator a sixth to a half of its, and ran fastest in other forms than
its rows name, both ways (Horizon 133292, 155843, Vista 1216364).  What is
checked here: the keyed rows are the kernels the jobs measured, each stating
its own kernel's work, and each such kernel takes its row on the row's targets,
by its columns and its nonzeros where these part the rows of one work; `auto`'s
forms of the DR fluxes, the plasticity's conversions and the DR's addVelocity
on the nodal branch -- the seissol63 set's, of the same operators -- beside
neighboringFlux's and localFlux's; a section past a keyed row takes a later
row of its signature; the span's ends are inside it.  CPU only: the plans.
"""

from __future__ import annotations

import dataclasses
import functools

import pytest

import test_form_choices as tfc
import test_multi_element as me
from tensorforge.generators import element_group as eg

AUTO = {'multi_element': 'auto'}
#: The NVIDIA targets a row without architectures holds on; GB200's and
#: GH200's, which the jobs ran on.
NVIDIA = ('sm_80', 'sm_90a', 'sm_100a', 'sm_120')
GB200, GH200 = ('sm_100a',), ('sm_90a',)


def _section(descrs):
    section, why = eg.classify(descrs)
    assert section is not None, why
    return section


def _keyed():
    return [row for row in eg.FORM_CHOICES if row.work is not None]


def _face(rows):
    """The signature of a premultiplied flux over a face, neighboringFlux's,
    `rows` rows of its output."""
    return False, 1, 1, rows, False


def _fluxes(faces, order, precisions='s', system='elastic'):
    """neighboringFlux[`faces`] of SeisSol's master, premultiplied
    (`test_form_choices._master`)."""
    return [('master', f'gpu_neighboringFlux[{face}]', order, precision,
             system) for precision in precisions for face in faces]


def _nodal(kernel, *tags):
    """`kernel` of the seissol63 set's captures `tags`, of the nodal branch's
    operators."""
    return [('seissol63', tag, kernel) for tag in tags]


#: Each row that states the operator work it measured, in the table's order:
#: its signature and work, the kernels the jobs measured it on, and the
#: architectures these take it on -- a row of every one, those no earlier row
#: takes them on.
KEYED = [
    # GB200, both kinds of flux and every relation measured
    (_face(56), 1848, _nodal('gpu_nodalFlux[0]', 'elastic-6-s-s1'), GB200),
    (_face(84), 3528, _nodal('gpu_nodalFlux[0]', 'elastic-7-d-s1'), GB200),
    (_face(84), 3528, _nodal('gpu_nodalFlux[0]', 'elastic-7-s-s1'), GB200),
    (_face(120), 7320, _nodal('gpu_nodalFlux[0]', 'elastic-8-s-s1'), GB200),
    (_face(56), 3136, _fluxes((0,), 6, 'sd'), GB200),
    (_face(56), 3136, _fluxes((1, 6, 11, 15), 6, 'sd'), GB200),
    (_face(56), 3136, _fluxes((2, 3, 5), 6, 'sd'), GB200),
    (_face(56), 3136, _fluxes((0, 1, 5, 11), 6, 'sd', 'acoustic'), GB200),
    (_face(84), 7056, _fluxes((0,), 7), GB200),
    (_face(84), 7056, _fluxes((1, 5, 11), 7)
     + _fluxes((0, 1, 5, 11), 7, 'd')
     + _fluxes((0, 1, 5), 7, 'sd', 'acoustic'), GB200),
    (_face(120), 14400, _fluxes((0, 1, 11), 8, system='acoustic'), GB200),
    (_face(120), 14400, _fluxes((0, 1), 8), GB200),
    (_face(120), 14400, _fluxes((5, 11), 8)
     + _fluxes((5, 6), 8, system='acoustic'), GB200),
    # GH200, and the rows of both
    (_face(20), 250, _nodal('gpu_nodalFlux[0]', 'elastic-4-d-s1'), GH200),
    (_face(20), 400, _fluxes((0, 1, 5, 11), 4, 'd'), GH200),
    (_face(35), 1225, _fluxes((0,), 5, 'd')
     + _fluxes((0,), 5, 'd', 'acoustic'), GH200),
    (_face(56), 3136, _fluxes((0,), 6, 'sd')
     + _fluxes((0,), 6, 'sd', 'acoustic'), GH200),
    (_face(56), 3136, _fluxes((1, 5, 11), 6, system='acoustic'), GH200),
    (_face(56), 3136, _fluxes((1,), 6), GH200),
    (_face(56), 3136, _fluxes((2, 5, 11), 6), GH200),
    (_face(56), 3136, _fluxes((1,), 6, 'd'), GH200),
    (_face(56), 3136, _fluxes((5, 11), 6, 'd'), GH200),
    (_face(84), 7056, _fluxes((0,), 7, 'sd'), GH200),
    (_face(84), 7056, _fluxes((1,), 7), GH200),
    (_face(84), 7056, _fluxes((5, 11), 7), GH200),
    (_face(84), 7056, _fluxes((0,), 7, 'd', 'acoustic'), GH200),
    (_face(120), 14400, _fluxes((0, 1), 8, 'd')
     + _fluxes((0, 1), 8, 'd', 'acoustic'), GB200 + GH200),
    (_face(120), 14400, _fluxes((0,), 8), GH200),
    (_face(120), 14400, _fluxes((1,), 8)
     + _fluxes((0, 1), 8, system='acoustic'), GH200),
    (_face(120), 14400, _fluxes((11,), 8, system='acoustic'), GH200),
    (_face(56), 3136, _fluxes((0,), 6), ('sm_80', 'sm_120')),
    (_face(56), 1176, _nodal('gpu_localFluxNodal[0]', 'elastic-6-s-s1',
                             'elastic-6-d-s1'), NVIDIA),
    (_face(56), 1848, _nodal('gpu_nodalFlux[0]', 'elastic-6-d-s1'), NVIDIA),
    (_face(56), 1848, _nodal('gpu_nodalFlux[0]', 'elastic-6-s-s1'),
     ('sm_80', 'sm_90a', 'sm_120')),
    (_face(84), 3528, _nodal('gpu_nodalFlux[0]', 'elastic-7-s-s1',
                             'elastic-7-d-s1'), GH200),
    (_face(120), 7320, _nodal('gpu_nodalFlux[0]', 'elastic-8-s-s1'), GH200),
    ((False, 0, 1, 56, False), 4424,
     _nodal('gpu_plConvertToModal', 'elastic-6-d-s1'), NVIDIA),
    ((True, 0, 1, 79, False), 4424,
     _nodal('gpu_plConvertToNodal', 'elastic-6-s-s1'), GB200),
    ((True, 0, 1, 79, False), 4424,
     _nodal('gpu_plConvertToNodal', 'elastic-6-d-s1'), NVIDIA),
    ((True, 0, 1, 46, False), 1610,
     _nodal('gpu_plConvertToNodal', 'elastic-5-d-s1'), GB200),
    ((True, 0, 1, 14, False), 140,
     _nodal('gpu_plConvertToNodal', 'elastic-3-s-s1'), GH200),
    ((True, 0, 1, 24, False), 480,
     _nodal('gpu_plConvertToNodal', 'elastic-4-s-s1'), GH200),
    ((False, 0, 1, 36, False), 4320,
     _nodal('gpu_addVelocity[0]', 'elastic-8-d-s1'), NVIDIA)]


#: The rows whose work is not that of their kernel, and that of the kernel:
#: from nodalFlux's at o4 `WORK_SPAN` reaches as far as neighboringFlux's 400.
ASIDE = {(_face(20), 250): 320}


@functools.lru_cache(maxsize=None)
def _measured(kind, *key):
    """`(section, precision)` of a kernel a `KEYED` entry names."""
    if kind == 'master':
        return _section(tfc._master(*key)), key[2]
    return _section(tfc._seissol63(*key)), 'd' if '-d-' in key[0] else 's'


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
    """The rows that state their work are `KEYED`'s, in its order, and each
    states the work of the kernels it names, of its signature, but for those
    in `ASIDE`."""
    assert [(r.signature, r.work) for r in _keyed()] == [
        (signature, work) for signature, work, _, _ in KEYED]
    for signature, work, kernels, _ in KEYED:
        for kernel in kernels:
            section, _ = _measured(*kernel)
            assert eg.slot_signature(section) == signature, kernel
            assert eg.operator_work(section) == ASIDE.get(
                (signature, work), work), kernel


def test_every_kernel_a_keyed_row_measured_takes_it():
    """Each kernel a keyed row names takes the row, at its element type, on
    the architectures `KEYED` gives it, which are the row's."""
    for row, (_, _, kernels, archs) in zip(_keyed(), KEYED):
        assert row.archs is None or all(
            any(arch.startswith(a) for a in row.archs) for arch in archs)
        for kernel in kernels:
            section, precision = _measured(*kernel)
            for arch in archs:
                assert eg.form_choice(section, me._context(
                    arch, precision)) is row, (kernel, arch)


#: (capture, kernel, precision, arch, form): `auto` on SeisSol's kernels of
#: the seissol63 set -- the nodal branch's DR fluxes, plasticity conversions
#: and addVelocity, of the same operators, as the jobs measured them
#: (Horizon 133292, 155843 and 157282, Vista 1216364 and 1263411) -- and
#: neighboringFlux and the premultiplied localFlux on their rows.
FORMS = [('elastic-6-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_90a', 'element'),
         ('elastic-6-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_100a', 'slots'),
         ('elastic-7-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_100a', 'element'),
         ('elastic-7-d-s1', 'gpu_nodalFlux[0]', 'd', 'sm_100a', 'element'),
         ('elastic-4-d-s1', 'gpu_nodalFlux[0]', 'd', 'sm_90a', 'slots'),
         ('elastic-4-d-s1', 'gpu_neighboringFlux[1]', 'd', 'sm_90a',
          'element'),
         ('elastic-7-s-s1', 'gpu_nodalFlux[0]', 's', 'sm_90a', 'element'),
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
         ('elastic-6-s-s1', 'gpu_plConvertToNodal', 's', 'sm_100a', 'slots'),
         ('elastic-6-s-s1', 'gpu_plConvertToNodal', 's', 'sm_90a', 'element'),
         ('elastic-4-s-s1', 'gpu_plConvertToNodal', 's', 'sm_90a', 'element'),
         ('elastic-4-s-s1', 'gpu_plConvertToNodal', 's', 'sm_100a', 'slots'),
         ('elastic-4-d-s1', 'gpu_plConvertToNodal', 'd', 'sm_100a', 'slots'),
         ('elastic-5-s-s1', 'gpu_plConvertToNodal', 's', 'sm_100a', 'slots'),
         ('elastic-5-d-s1', 'gpu_plConvertToNodal', 'd', 'sm_100a',
          'element'),
         ('elastic-8-d-s1', 'gpu_addVelocity[0]', 'd', 'sm_100a', 'element'),
         ('elastic-6-d-s1', 'gpu_addVelocity[0]', 'd', 'sm_90a', 'slots'),
         ('elastic-6-s-s1', 'gpu_neighboringFlux[0]', 's', 'sm_100a',
          'element'),
         ('elastic-6-s-s1', 'gpu_localFlux[0]', 's', 'sm_90a', 'element'),
         ('elastic-6-s-s1', 'gpu_localFlux[1]', 's', 'sm_90a', 'slots'),
         ('elastic-8-s-s1', 'gpu_neighboringFlux[0]', 's', 'sm_100a', 'tile'),
         ('elastic-8-s-s1', 'gpu_neighboringFlux[0]', 's', 'sm_90a',
          'element'),
         ('elastic-8-s-s1', 'gpu_neighboringFlux[1]', 's', 'sm_90a', 'slots'),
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
    row = next(r for r in _keyed()
               if r.signature == _face(56) and r.archs is None)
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

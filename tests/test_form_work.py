# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The rows of `element_group.FORM_CHOICES` keyed by the operator work they
measured (`FormChoice.work`, `WORK_SPAN`, `operator_work`).

A row names a kind of section by its signature -- its products and the rows
of its output -- and the signature does not say how large the products are:
SeisSol's DR fluxes, nodalFlux and localFluxNodal, have neighboringFlux's,
their operator a third to a half of its.  What is checked here: the work a
keyed row states is its own kernel's; every kernel a keyed row measured
still takes it; the DR fluxes of the seissol63 set fall past rows 23 and 25
to `auto`'s rule -- the slot form at o6, the per-element kernel at o8 on
sm_100a, where the slot form refuses their nonzeros, and not the tile --
while neighboringFlux and localFlux keep their rows; a section past a keyed
row takes a later row of its signature; the span's ends are inside it.
CPU only: the plans.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import lzma
from pathlib import Path

import pytest

import test_form_choices as tfc
import test_multi_element as me
from tensorforge.common.basic_types import Datatype
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators import element_group as eg

SEISSOL63 = (Path(__file__).resolve().parents[1] / 'tools' / 'bench' / 'data'
             / 'seissol63' / 'cuda')
AUTO = {'multi_element': 'auto'}
#: The NVIDIA targets a row without architectures holds on.
NVIDIA = ('sm_80', 'sm_90a', 'sm_100a', 'sm_120')
ARCH_OF = {'sm_90': 'sm_90a', 'sm_100': 'sm_100a'}


def _seissol63(tag, kernel):
    """A kernel of the seissol63 set (`tools/bench/data/seissol63/cuda`) as
    SeisSol's CUDA build hands it over."""
    blob = json.loads(lzma.decompress((SEISSOL63 / f'{tag}.json.xz')
                                      .read_bytes()))
    return DescriptionReader(None, {}).read(blob['descriptions'][kernel])[0]


def _section(descrs):
    section, why = eg.classify(descrs)
    assert section is not None, why
    return section


def _keyed():
    return [row for row in eg.FORM_CHOICES if row.work is not None]


@functools.lru_cache(maxsize=None)
def _measured(row):
    """The sections of the kernels the jobs measured (`tfc.MEASURED`) that
    have the row's signature at one of its element types."""
    out = []
    for kernel, order in sorted(set(tfc.MEASURED)):
        for dtype in row.dtypes:
            precision = 'd' if dtype is Datatype.F64 else 's'
            section = eg.classify(tfc._kernel(kernel, order, precision))[0]
            if (section is not None
                    and eg.slot_signature(section) == row.signature):
                out.append((f'{kernel} o{order}{precision}', section))
    return tuple(out)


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


def test_a_keyed_row_states_its_own_kernels_work():
    """Every row that states the work it measured -- rows 23 and 25 -- states
    the work of the kernel it measured."""
    keyed = _keyed()
    assert len(keyed) == 2
    for row in keyed:
        works = {eg.operator_work(s) for _, s in _measured(row)}
        assert works == {row.work}, (row.why, works)


def test_every_kernel_a_keyed_row_measured_still_takes_it():
    """The key changes nothing a job measured: each measured kernel of a
    keyed row's signature takes the row on each of its architectures."""
    for row in _keyed():
        measured = _measured(row)
        assert measured, row.why
        archs = ([ARCH_OF[a] for a in row.archs] if row.archs else NVIDIA)
        for name, section in measured:
            for arch in archs:
                precision = 'd' if section.dtype is Datatype.F64 else 's'
                assert eg.form_choice(section, me._context(
                    arch, precision)) is row, (name, arch)


#: (capture, kernel, operator work): SeisSol's DR fluxes of the seissol63
#: set, neighboringFlux's signature at a third to a half of its work.
DR = [('elastic-6-s-s1', 'gpu_nodalFlux[0]', 1848),
      ('elastic-6-s-s1', 'gpu_localFluxNodal[0]', 1176),
      ('elastic-8-s-s1', 'gpu_nodalFlux[0]', 7320),
      ('elastic-8-s-s1', 'gpu_localFluxNodal[0]', 4320)]


@pytest.mark.parametrize('tag,kernel,work', DR,
                         ids=[f'{t}-{k}' for t, k, _ in DR])
def test_the_dr_fluxes_fall_past_the_keyed_rows(tag, kernel, work):
    """No keyed row takes a DR flux, on any NVIDIA target: at o6 none takes
    it at all, at o8 row 24 alone -- GH200's per-element kernel, unkeyed."""
    section = _section(_seissol63(tag, kernel))
    assert eg.slot_signature(section)[:3] == (False, 1, 1)
    assert eg.operator_work(section) == work
    for arch in NVIDIA:
        row = eg.form_choice(section, me._context(arch, 's'))
        assert row is None or row.work is None, (arch, row.why)
        assert row is None or (arch == 'sm_90a' and row.form == 'element')


#: (capture, kernel, arch, form): `auto` on the DR fluxes past the keyed
#: rows -- the slot form at o6 (`auto`'s rule), the per-element kernel at o8
#: on GB200 (the slot form refuses their 6916 and 4320 nonzeros, past
#: `inline_constants`) and on GH200 (row 24) -- and neighboringFlux and the
#: premultiplied localFlux on theirs, per element at o6, the tile at o8 on
#: GB200.
FORMS = [('elastic-6-s-s1', 'gpu_nodalFlux[0]', 'sm_90a', 'slots'),
         ('elastic-6-s-s1', 'gpu_nodalFlux[0]', 'sm_100a', 'slots'),
         ('elastic-6-s-s1', 'gpu_localFluxNodal[0]', 'sm_120', 'slots'),
         ('elastic-6-s-s1', 'gpu_localFluxNodal[0]', 'sm_80', 'slots'),
         ('elastic-8-s-s1', 'gpu_nodalFlux[0]', 'sm_100a', 'element'),
         ('elastic-8-s-s1', 'gpu_localFluxNodal[0]', 'sm_100a', 'element'),
         ('elastic-8-s-s1', 'gpu_nodalFlux[0]', 'sm_90a', 'element'),
         ('elastic-6-s-s1', 'gpu_neighboringFlux[0]', 'sm_100a', 'element'),
         ('elastic-6-s-s1', 'gpu_localFlux[0]', 'sm_90a', 'element'),
         ('elastic-8-s-s1', 'gpu_neighboringFlux[0]', 'sm_100a', 'tile'),
         ('elastic-8-s-s1', 'gpu_localFlux[0]', 'sm_100a', 'tile')]


@pytest.mark.parametrize('tag,kernel,arch,form', FORMS,
                         ids=[f'{t}-{k}-{a}' for t, k, a, _ in FORMS])
def test_auto_takes_the_dr_fluxes_past_the_keyed_rows(tag, kernel, arch,
                                                       form):
    descrs = _seissol63(tag, kernel)
    assert tfc._form(eg.plan(descrs, me._context(arch, 's', **AUTO))) == form


def test_the_span_holds_its_ends_and_past_it_a_later_row(monkeypatch):
    """A keyed row holds from its work over `WORK_SPAN` to its work times
    it, both ends included, and a fifth either side of its work; a section
    past it takes a later row of its signature -- here a copy of the row
    without the key -- and not `auto`'s rule outright."""
    section = _section(_seissol63('elastic-6-s-s1', 'gpu_nodalFlux[0]'))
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

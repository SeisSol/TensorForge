# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.fission_cut` `window_rereads` and `operator_rereads`
(`generator.reread_cuts`): the cut the PVC table's fission column builds.

`Options.fission` 2 cut between every two operations that read one
batch-constant operator -- over the same window, or over any window --
wherever the legal points allow, whatever the count; the count's own cuts
where the criterion asks for none.  SeisSol's viscoelastic derivative reads
the same `kDivMT` windows in every step and is cut before every step either
way; the elastic one reads windows that shrink, so only `operator_rereads`
cuts it there, and `window_rereads` leaves it to the count.

What a wrong answer would come from: the window ignored (the elastic
derivative cut by `window_rereads`), the count's cuts taken where the
criterion asks for more, a cut where no fission was asked for, a point that is
not legal, or one criterion's cuts for the other.
"""

from __future__ import annotations

import contextlib
import io
import json
import warnings

import pytest

from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options

ELASTIC = 'elastic-linearck'
VISCO = 'viscoelastic-linearckanelastic'


def _descrs(system, order):
    import seissol_suite as store
    from tensorforge.frontend.yateto import DescriptionReader
    cfg = f'{system}-o{order}-s'
    return DescriptionReader(None, {}).read(store.description(system, cfg, 'gpu_derivative'))[0]


def _sections(system, order, **options):
    """How many runs of the batch the derivative's kernel makes, from its
    metadata (`tensorforge-meta`, `launch.sections`)."""
    from tensorforge.generators.generator import Generator
    gen = Generator(_descrs(system, order),
                    Context(arch='pvc', backend='oneapi', fp_type=Datatype.F32,
                            options=Options(pvc_table=False, **options)))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    [meta] = [line.split('tensorforge-meta: ', 1)[1] for line in gen.get_kernel().splitlines()
              if 'tensorforge-meta: ' in line]
    return len(json.loads(meta)['launch']['sections'])


def _cuts(system, order, window):
    from tensorforge.generators.generator import fission_cuts, reread_cuts
    from tensorforge.generators.legalize import legalize
    descrs = legalize(list(_descrs(system, order)))
    legal = fission_cuts(descrs)
    return legal, reread_cuts(descrs, legal, window=window)


@pytest.mark.parametrize('order', [4, 5])
def test_the_viscoelastic_derivative_is_cut_before_every_step(order):
    """One run a derivative step (order - 1 steps), by either criterion: every
    step reads the same `kDivMT` windows as the one before."""
    for cut in ('window_rereads', 'operator_rereads'):
        assert _sections(VISCO, order, fission=2, fission_cut=cut) == order - 1, cut


@pytest.mark.parametrize('order', [4, 5])
def test_the_elastic_derivative_is_cut_by_the_operator_alone(order):
    """`operator_rereads` cuts before every step; `window_rereads` finds no
    window read twice -- each step reads a smaller one -- and the count of 2
    stands, one cut."""
    assert _sections(ELASTIC, order, fission=2, fission_cut='operator_rereads') == order - 1
    assert _sections(ELASTIC, order, fission=2, fission_cut='window_rereads') == 2
    assert _cuts(ELASTIC, order, window=True)[1] == []


def test_no_cut_without_a_count():
    assert _sections(VISCO, 4, fission_cut='window_rereads', fission=0) == 1


@pytest.mark.parametrize('system, window', [(VISCO, True), (VISCO, False), (ELASTIC, False)])
def test_every_cut_is_a_legal_point(system, window):
    legal, chosen = _cuts(system, 5, window)
    assert chosen and set(chosen) <= set(legal)
    assert chosen == sorted(set(chosen))

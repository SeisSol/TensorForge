# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`merge_variants=auto` deferred to the multi-element plan
(`element_group.merge_refusal`, `Generator._auto_merge`,
`tuning._mergeable`): where merging a list's repeated runs would cost the
plan its form, the list is built written out, without a probe, and the
kernel's comment says why; where the merged list keeps the form, or no
layout is asked for, merging decides as before.  CPU only.
"""

from __future__ import annotations

import pytest

import test_form_choices as fc
import test_multi_element as me
from tensorforge.generators import element_group as eg
from tensorforge.generators import tuning
from tensorforge.generators.generator import Generator
from tensorforge.generators.rolling import ForDescr, roll


def _flat(descrs):
    return [op for d in descrs for op in d.operations()]


def _merged(descrs, context):
    """The list with its runs merged, as `merge_variants=auto` would."""
    options = context.get_user_options()
    return roll(list(descrs), min_count=options.merge_min_count,
                max_arity=options.merge_max_arity)


def _built(descrs, context):
    gen = me._generate(descrs, context)
    return gen, gen.built if getattr(gen, 'built', None) is not None else gen


#: What asks for the tile of the premultiplied localFluxAll: auto's table --
#: under `accuracy=relaxed`, its 3xTF32's class, which the default declines
#: (`test_form_choices.RELAXED`) -- the request, and force with it.
REQUESTS = {'auto': {**fc.AUTO, **fc.RELAXED}, 'request': fc.TILE,
            'force': fc.FORCED}


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('label', list(REQUESTS))
def test_the_premultiplied_faces_stay_written_out_for_the_tile(
        monkeypatch, label, arch):
    """localFluxAll premultiplied at o8: its four faces a run to merge,
    which the tile does not take merged -- the stand-ins carry no numbers
    for its prepared B.  Under auto, the request and force with it, the
    list is built written out, the tile, with no probe of the merged list,
    the comment saying why; and the tuner has no merge to try."""
    real = Generator._sibling

    def sibling(self, *args, **kwargs):
        assert kwargs.get('merge_within') is not Generator.EVERY_RUN, \
            'a merge probe'
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Generator, '_sibling', sibling)
    descrs = fc._kernel('gpu_localFluxAllPre', 8)
    context = me._context(arch, 's', **REQUESTS[label])
    merged = _merged(descrs, context)
    assert any(isinstance(d, ForDescr) for d in merged)
    why = eg.merge_refusal(_flat(descrs), _flat(merged), context)
    assert why.startswith('the runs kept written out: the plan takes the '
                          'list in the high-order tile, merged in the ')
    gen, built = _built(descrs, context)
    assert not any(isinstance(d, ForDescr) for d in built._descr_list)
    assert built._element_group.section.tile is not None
    assert f'// merge_variants=auto: {why}' in gen.get_kernel()
    assert not tuning._mergeable(descrs, context)


def test_where_the_merged_list_keeps_the_form_merging_decides_as_before():
    """The store's localFluxAll at o6 under auto: the slot form written out
    and merged alike, so merging decides as before -- it merges, L9's
    measured kernel -- and nothing is said; the tuner may try it."""
    descrs = fc._kernel('gpu_localFluxAll', 6)
    context = me._context('sm_100a', 's', **fc.AUTO)
    merged = _merged(descrs, context)
    assert eg.plan_form(eg.plan(_flat(descrs), context)) == 'slots'
    assert eg.plan_form(eg.plan(_flat(merged), context)) == 'slots'
    assert eg.merge_refusal(_flat(descrs), _flat(merged), context) is None
    gen, built = _built(descrs, context)
    assert any(isinstance(d, ForDescr) for d in built._descr_list)
    assert '// merge_variants=auto' not in gen.get_kernel()
    assert tuning._mergeable(descrs, context)


def test_without_the_layout_merging_decides_as_before():
    """No layout and no tile asked for: no plan to cost, the premultiplied
    faces merged per element as before."""
    descrs = fc._kernel('gpu_localFluxAllPre', 6)
    context = me._context('sm_100a', 's')
    assert eg.merge_refusal(_flat(descrs), _flat(_merged(descrs, context)),
                            context) is None
    gen, built = _built(descrs, context)
    assert built._element_group is None
    assert any(isinstance(d, ForDescr) for d in built._descr_list)
    assert '// merge_variants=auto' not in gen.get_kernel()
    assert tuning._mergeable(descrs, context)

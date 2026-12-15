# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The accuracy defaults: `Options.accuracy` is `ffma` unless asked for.  On
NVIDIA no split is of FFMA's class (`pir.terms.ACCURACY`), and
`element_group.FFMA_SPLITS` names no tile row, so under the default
SeisSol's kernels take no tile and no F32 split; `better` is 6xbf16/2
drained every block alone, wherever the tile holds the section; `relaxed`
still builds the 3xTF32 tile where it is asked for.  CPU only."""

from __future__ import annotations

import pytest

import hiorder_fixture as hf
import test_form_choices as fc
import test_multi_element as me
from tensorforge.backend.pir import terms
from tensorforge.common.options import registry
from tensorforge.generators import element_group as eg
from tensorforge.generators import tuning


def test_the_default_is_ffma():
    """`ffma` unless asked for, `TF_ACCURACY` as before: a context that asks
    nothing asks for FFMA's class, and asking for it is the default."""
    entry = registry()['accuracy']
    assert entry.default == 'ffma' and entry.env == 'TF_ACCURACY'
    assert eg.accuracy_asked(me._context('sm_100a', 's')) == 'ffma'
    asked = me._context('sm_100a', 's', accuracy='ffma')
    assert asked.get_user_options().describe() == 'default'
    asked = me._context('sm_100a', 's', accuracy='relaxed')
    assert 'accuracy=relaxed' in asked.get_user_options().describe()


def test_ffma_splits_is_empty():
    """No row: on NVIDIA no split is of FFMA's class, so `ffma` takes the
    tile rows' fallbacks everywhere -- the sections its rows named, the
    volume at o8 to o12, too -- and the mechanism stays (`ffma_split`)."""
    assert eg.FFMA_SPLITS == ()
    for order in (8, 10, 12):
        section = eg.classify(fc._kernel('gpu_volume', order))[0]
        for arch in ('sm_90a', 'sm_100a'):
            context = me._context(arch, 's', **fc.AUTO)
            assert eg.ffma_split(section, context) is None
            assert eg.tile_split(context, section) == '3xtf32'


#: NVIDIA's entries of `pir.terms.ACCURACY`: better 6xbf16/2 drained every
#: block alone, every other plan relaxed, none FFMA's.
NVIDIA = {
    ('3xtf32', 'nvidia'): 'relaxed',
    ('2xtf32', 'nvidia'): 'relaxed',
    ('6xbf16', 'nvidia'): 'relaxed',
    ('6xbf16/2', 'nvidia'): 'relaxed',
    ('6xbf16/2', 'nvidia', 1): 'better',
    ('6xbf16/2', 'nvidia', 2): 'relaxed',
    ('6xbf16/2', 'nvidia', 3): 'relaxed',
    ('6xbf16/block', 'nvidia'): 'relaxed',
    ('6xbf16/block', 'nvidia', 1): 'relaxed',
}

#: Intel's and AMD's entries, whose engines add rounding to nearest: as they
#: were.
OTHERS = {
    ('3xtf32/b', 'intel'): 'ffma',
    ('6xbf16', 'amd'): 'ffma',
    ('6xbf16/b', 'intel'): 'ffma',
    ('6xbf16/2/b', 'intel'): 'better',
    ('6xbf16/2/b', 'intel', 1): 'better',
    ('6xbf16/2/b', 'intel', 2): 'better',
}


def test_the_nvidia_entries_of_the_classes():
    """NVIDIA's engines truncate every sum: better is 6xbf16/2 drained every
    block alone; drained every two or three blocks, never, one accumulator a
    block and the rest relaxed; none FFMA's.  Intel's and AMD's as they
    were."""
    nvidia = {k: v for k, v in terms.ACCURACY.items() if k[1] == 'nvidia'}
    assert nvidia == NVIDIA
    assert 'ffma' not in nvidia.values()
    assert {k: v for k, v in terms.ACCURACY.items()
            if k[1] != 'nvidia'} == OTHERS
    assert terms.product_accuracy(eg.bf16x6_2_plan(1), 'nvidia') == 'better'
    for restart in (0, 2, 3, 4):
        assert terms.product_accuracy(eg.bf16x6_2_plan(restart),
                                      'nvidia') == 'relaxed'
    assert terms.product_accuracy(eg.BF16X6_BLOCK_PLAN, 'nvidia') == 'relaxed'
    assert eg.SPLIT_RESTART == 1


#: SeisSol's elastic kernels as `auto` sees them (`test_form_choices`): the
#: volume, its stars dense and stored sparse, and the premultiplied fluxes --
#: these at the fixture's orders (`hiorder_fixture.FLUX_ORDERS`, the even
#: ones).
SEISSOL = ('gpu_volume', 'gpu_volume/sparse', 'gpu_localFluxAllPre',
           'gpu_neighboringFluxPre[0]')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('order', [4, 5, 6, 7, 8])
def test_under_the_default_seissols_kernels_take_no_split(arch, order):
    """The default with `multi_element=auto`, as SeisSol's builds ask: no
    tile -- the rows' fallbacks -- and the tuner's matrix path refused at F32
    (`tuning._relaxed_refused`).  The same kernels under `relaxed` take the
    tile where the table names it -- at o8 the volume on both targets."""
    tiled = 0
    for kernel in SEISSOL:
        if kernel in hf.FLUXES and order not in hf.FLUX_ORDERS:
            continue
        descrs = fc._kernel(kernel, order)
        context = me._context(arch, 's', **fc.AUTO)
        assert fc._form(eg.plan(descrs, context)) != 'tile', kernel
        assert tuning._relaxed_refused(descrs, context), kernel
        relaxed = me._context(arch, 's', **fc.AUTO, accuracy='relaxed')
        tiled += fc._form(eg.plan(descrs, relaxed)) == 'tile'
    if order == 8:
        assert tiled, 'relaxed took no tile here: the check would be empty'


@pytest.mark.parametrize('arch,order,tile', [
    ('sm_100a', 6, True), ('sm_100a', 8, True), ('sm_100a', 10, False),
    ('sm_100a', 12, False), ('sm_90a', 6, True), ('sm_90a', 8, True),
    ('sm_90a', 10, True), ('sm_90a', 12, True)])
def test_under_better_every_tile_is_6xbf16_2_drained_every_block(arch, order,
                                                                 tile):
    """`better`: the tile in 6xbf16/2 drained every block wherever it holds
    the volume -- tcgen05 at o6 and o8 (no longer 6xbf16/block at o8),
    wgmma at every order; on tcgen05 at o10 and o12 6xbf16/2 does not fit
    tensor memory, the tile declines and FFMA's forms take the volume.  The
    premultiplied fluxes at o6 and o8, where they take the tile, in the
    same."""
    section = eg.classify(fc._kernel('gpu_volume', order))[0]
    context = me._context(arch, 's', **fc.AUTO, accuracy='better')
    group, why = eg.auto_plan(section, context)
    if not tile:
        assert fc._form(group) != 'tile'
        assert 'declined' in (why if group is None else group.form_note)
        return
    assert fc._form(group) == 'tile', why
    assert (group.section.tile.split, group.section.tile.restart) == (
        '6xbf16/2', 1)
    assert 'accuracy=better' in group.form_note
    if order in (6, 8):
        for kernel in ('gpu_localFluxAllPre', 'gpu_neighboringFluxPre[0]'):
            group = eg.plan(fc._kernel(kernel, order), context)
            if fc._form(group) == 'tile':
                assert (group.section.tile.split,
                        group.section.tile.restart) == ('6xbf16/2', 1)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_relaxed_asked_for_still_takes_the_3xtf32_tile(arch):
    """`relaxed` asked for: the tile where the table names it, in 3xTF32 --
    the volume at o8 on both targets."""
    section = eg.classify(fc._kernel('gpu_volume', 8))[0]
    group, why = eg.auto_plan(section, me._context(arch, 's', **fc.AUTO,
                                                   accuracy='relaxed'))
    assert fc._form(group) == 'tile', why
    assert group.section.tile.split == '3xtf32'

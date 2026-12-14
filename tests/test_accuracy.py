# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How accurate the arithmetic TensorForge chooses has to be
(`Options.accuracy`: `relaxed`, `ffma`, `better`, `ffma-strict`).

What is checked here: each term plan's class by the vendor whose engine adds
its products up (`pir.terms.ACCURACY`, `product_accuracy`), a kernel's from
its bodies (`body_accuracy`), a form's before it is lowered
(`element_group.form_accuracy`), what each value admits (`admits`);
`multi_element=auto` under `ffma`, which takes the fallbacks of the table's
tile rows and builds nothing of 3xTF32's class on NVIDIA -- but the tile in
a 6xBF16 split where it was measured the fastest of the class
(`FFMA_SPLITS`); the tile's split as the class chooses it where the options
do not (`accuracy_split`); `better`, the tile in bf16x6/2 wherever it holds
the section -- on tcgen05 in bf16x6/block from o8 on -- elsewhere FFMA's
forms and the kernel's comment saying so;
`ffma-strict`, no split arithmetic; the tuner's matrix path at F32 kept to
the class (`tuning._relaxed_refused`); what the options ask for themselves
built as asked, with the kernel's comment saying where it is below the
class asked for; and the default, `relaxed`, changing nothing.  CPU only.
"""

from __future__ import annotations

import pytest

import test_form_choices as fc
import test_multi_element as me
from test_lanes_rule import _local_flux
from test_matrix_twin import _offered
from tensorforge.backend.instructions.compute.primitives import (intel,
                                                                 intel_spmd,
                                                                 nvidia)
from tensorforge.backend.instructions.compute.primitives.amd import stacked
from tensorforge.backend.pir import terms
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.options import registry
from tensorforge.generators import element_group as eg
from tensorforge.generators import tuning

FFMA = {'accuracy': 'ffma'}


def test_the_option_is_relaxed_by_default():
    """`relaxed` by default, from `TF_ACCURACY` in the environment, `ffma`,
    `better` and `ffma-strict` the other values; asked for as the default,
    no option at all."""
    entry = registry()['accuracy']
    assert entry.default == 'relaxed' and entry.env == 'TF_ACCURACY'
    assert entry.parse(' FFMA ') == 'ffma'
    assert entry.parse('Better') == 'better'
    assert entry.parse('ffma-strict') == 'ffma-strict'
    with pytest.raises(ValueError):
        entry.parse('strict')
    context = me._context('sm_90a', 's', accuracy='relaxed')
    assert context.get_user_options().describe() == 'default'
    assert eg.accuracy_asked(me._context('sm_90a', 's')) == 'relaxed'


def test_each_plan_has_its_engines_class():
    """3xTF32 and A's halves by B whole on NVIDIA's engines, which
    accumulate with RZ, 3xTF32's class; Intel's 3xTF32 in two chains
    rounded to nearest and AMD's stacked BF16X6 FFMA's; a product in full
    FFMA's; a plan on a vendor nobody measured it on, 3xTF32's; one an
    accumulator a product as its whole."""
    assert terms.product_accuracy(nvidia.TF32_PLAN, 'nvidia') == 'relaxed'
    assert terms.product_accuracy(eg.TF32_HALVES_BY_WHOLE, 'nvidia') == \
        'relaxed'
    assert terms.product_accuracy(intel.TF32_PLAN, 'intel') == 'ffma'
    assert terms.product_accuracy(intel_spmd.PLAN, 'intel') == 'ffma'
    assert terms.product_accuracy(stacked.BF16X6, 'amd') == 'ffma'
    assert terms.product_accuracy(None, 'nvidia') == 'ffma'
    assert terms.product_accuracy(nvidia.TF32_PLAN, 'amd') == 'relaxed'
    assert nvidia.TF32_PLAN.each().name == '3xtf32/each'
    assert terms.product_accuracy(nvidia.TF32_PLAN.each(), 'nvidia') == \
        'relaxed'
    assert terms.product_accuracy(intel.TF32_PLAN.each(), 'intel') == 'ffma'
    assert terms.admits('relaxed', 'relaxed') and terms.admits('ffma', 'ffma')
    assert terms.admits('ffma', 'better') and not terms.admits('ffma',
                                                               'relaxed')


def test_a_forms_class_before_it_is_lowered():
    """The tile 3xTF32's class on NVIDIA; the FMA forms and the per-element
    kernel FFMA's."""
    section = eg.classify(fc._kernel('gpu_volume', 8))[0]
    for arch in ('sm_90a', 'sm_100a'):
        context = me._context(arch, 's')
        assert eg.form_accuracy('tile', section, context) == 'relaxed'
        for form in ('slots', 'lanes', 'warp', 'element'):
            assert eg.form_accuracy(form, section, context) == 'ffma'


#: (kernel, order, arch, form): under `ffma` the fallback of each tile row
#: the jobs measured -- but where `FFMA_SPLITS` names the section, the
#: volume with its stars dense at o8, o10 and o12 on GB200 and at o10 and
#: o12 on GH200 dense or sparse (`test_under_ffma_auto_takes_the_tile_in_
#: 6xbf16_where_it_was_the_fastest`); GB200's sparse twins, untimed in a
#: 6xBF16 split, the per-element kernel.
FFMA_FORMS = [('gpu_volume', 8, 'sm_90a', 'slots'),
              ('gpu_volume/sparse', 8, 'sm_100a', 'slots'),
              ('gpu_volume/sparse', 10, 'sm_100a', 'element'),
              ('gpu_volume/sparse', 12, 'sm_100a', 'element'),
              ('gpu_localFluxAllPre', 6, 'sm_100a', 'element'),
              ('gpu_neighboringFluxPre[0]', 10, 'sm_100a', 'element')]


@pytest.mark.parametrize('kernel,order,arch,form', FFMA_FORMS,
                         ids=[f'{k.replace("/", "-")}-o{o}-{a}'
                              for k, o, a, _ in FFMA_FORMS])
def test_under_ffma_auto_takes_the_tile_rows_fallbacks(kernel, order, arch,
                                                        form):
    """`auto` with `accuracy=ffma`: no tile where a row names it -- its
    3xTF32 is below the class -- but the row's fallback, and the comment,
    or the plan's reason, says why; the tile under `relaxed`."""
    descrs = fc._kernel(kernel, order)
    context = me._context(arch, 's', **fc.AUTO, **FFMA)
    section = eg.classify(descrs)[0]
    row = eg.form_choice(section, context)
    group, why = eg.auto_plan(section, context)
    assert fc._form(group) == form
    declined = ('the high-order tile declined: its 3xTF32 on the '
                'asynchronous engine is relaxed, below accuracy=ffma')
    if group is not None:
        assert group.form_note == (f'{declined}; the slot form, the row\'s '
                                   f'fallback (FORM_CHOICES: {row.why})')
    else:
        assert why == f'{declined}; the per-element kernel, the row\'s ' \
                      f'fallback'
    assert fc._form(eg.plan(descrs, me._context(arch, 's', **fc.AUTO))) == \
        'tile'


def test_under_ffma_auto_builds_nothing_below_its_class():
    """Built under `auto` and `ffma`, the o8 volume with its stars sparse
    on GB200 is the slot form's FMA kernel: no product of 3xTF32's class,
    and no line on accuracy."""
    descrs = fc._kernel('gpu_volume/sparse', 8)
    gen = me._generate(descrs, me._context('sm_100a', 's', **fc.AUTO,
                                           **FFMA))
    built = gen.built if getattr(gen, 'built', None) is not None else gen
    assert built._element_group.lanes.mapping is not None
    bodies = [s.body for s in built._sections]
    assert terms.body_accuracy(bodies, 'nvidia') == ('ffma', None)
    assert '// accuracy:' not in gen.get_kernel()


def test_the_tuner_keeps_to_the_class():
    """Under `ffma` the lanes rule's matrix twin is offered where every
    product is F64 (DMMA's, FFMA's class) and not at F32 (3xTF32), and the
    tuner's `tensor_cores` knob keeps the path off at F32; under `relaxed`
    both as before."""
    assert _offered('sm_90', Datatype.F32)
    assert _offered('sm_90', Datatype.F32, **FFMA) == []
    assert _offered('sm_100', Datatype.F64, **FFMA)

    def paths(dtype, **opts):
        descrs = _local_flux(datatype=dtype)()
        context = Context(arch='sm_90', backend='cuda', fp_type=dtype,
                          options=Options(**opts))
        origin = tuning.start(descrs, context)
        knob = {k.name: k for k in tuning.space(descrs, context)}
        return tuple(knob['tensor_cores'].values(origin))
    assert paths(Datatype.F32) == (False, True)
    assert paths(Datatype.F32, **FFMA) == (False,)
    assert paths(Datatype.F64, **FFMA) == (False, True)


def _notes(descrs, arch, backend, dtype, **opts):
    """A build's lines on accuracy, and its kernel's class."""
    import contextlib
    import io
    import warnings
    from tensorforge.generators.generator import Generator
    context = Context(arch=arch, backend=backend, fp_type=dtype,
                      options=Options(**opts))
    gen = Generator(descrs, context)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    built = gen.built if getattr(gen, 'built', None) is not None else gen
    level, _ = terms.body_accuracy([s.body for s in built._sections],
                                   context.target.hw.vendor)
    return level, [line.strip() for line in gen.get_kernel().splitlines()
                   if line.strip().startswith('// accuracy:')]


#: What asks for a matrix path of 3xTF32's class itself: the description,
#: the target and the options.
REQUESTS = [
    ('matrix_tile', lambda: fc._kernel('gpu_volume', 6), 'sm_100a',
     {'matrix_tile': 'high'}, 'matrix_tile=high'),
    ('tensor_cores', lambda: _local_flux()(), 'sm_90a',
     {'tensor_cores': True}, 'tensor_cores=1'),
    ('force', lambda: me._descrs('volume', 6, 's'), 'sm_100a',
     {'multi_element': 'force'}, 'multi_element=force')]


@pytest.mark.parametrize('name,descrs,arch,opts,by', REQUESTS,
                         ids=[r[0] for r in REQUESTS])
def test_what_the_options_ask_for_is_built_as_asked_and_said(name, descrs,
                                                             arch, opts, by):
    """The high-order tile, the per-element kernel's mma.sync and the
    layout's tilings, asked for, are built as asked under `ffma` too, of
    3xTF32's class -- and the kernel's comment says so below the options
    line, naming what asked for it; under `relaxed` nothing is said."""
    level, notes = _notes(descrs(), arch, 'cuda', Datatype.F32, **opts, **FFMA)
    assert level == 'relaxed'
    assert notes == [f'// accuracy: 3xTF32 on NVIDIA\'s matrix engines ({by}),'
                     f' relaxed, below accuracy=ffma: they accumulate with RZ, '
                     f'4x to 9x FFMA\'s normwise error on SeisSol\'s volume '
                     f'from o4 to o14, growing with the contraction']
    level, notes = _notes(descrs(), arch, 'cuda', Datatype.F32, **opts)
    assert level == 'relaxed' and notes == []


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_tile_in_6xbf16_is_built_as_asked_and_said(arch):
    """The high-order tile in 6xBF16 asked for (`matrix_split`): of
    3xTF32's class on NVIDIA's engines, which accumulate with RZ
    (`pir.terms.ACCURACY`) -- built as asked under `ffma` too, the kernel's
    comment naming the split and what asked for it; under `relaxed`
    nothing said."""
    asked = {'matrix_tile': 'high', 'matrix_split': 'bf16x6'}
    assert terms.product_accuracy(eg.BF16X6_PLAN, 'nvidia') == 'relaxed'
    level, notes = _notes(fc._kernel('gpu_volume', 8), arch, 'cuda',
                          Datatype.F32, **asked, **FFMA)
    assert level == 'relaxed'
    assert notes == ['// accuracy: 6xBF16 into one accumulator on NVIDIA\'s '
                     'matrix engines (matrix_split=bf16x6, matrix_tile=high), '
                     'relaxed, below accuracy=ffma: they accumulate with RZ, '
                     '4.4x to 7.2x FFMA\'s normwise error on SeisSol\'s volume '
                     'from o6 to o14 by the tz2 model, 0.76x to 0.93x '
                     '3xTF32\'s']
    level, notes = _notes(fc._kernel('gpu_volume', 8), arch, 'cuda',
                          Datatype.F32, **asked)
    assert level == 'relaxed' and notes == []


@pytest.mark.parametrize('arch,backend,dtype,opts', [
    ('sm_90a', 'cuda', Datatype.F64, {'tensor_cores': True}),
    ('pvc', 'oneapi', Datatype.F32, {'sycl_dpas': True}),
    ('gfx942', 'hip', Datatype.F32, {'amd_matrix_k4': True,
                                     'amd_matrix_k4_emulate': True})],
    ids=['dmma', 'dpas', 'bf16x6'])
def test_a_matrix_path_of_ffmas_class_is_not_said(arch, backend, dtype, opts):
    """DMMA at F64, Intel's DPAS and AMD's stacked scheme under `ffma`: of
    FFMA's class, no line on accuracy."""
    level, notes = _notes(_local_flux(datatype=dtype)(), arch, backend, dtype,
                          **opts, **FFMA)
    assert level == 'ffma' and notes == []


#: The classes each value of `Options.accuracy` admits (`pir.terms.admits`).
ADMITTED = {'relaxed': {'better', 'ffma', 'relaxed'},
            'ffma': {'better', 'ffma'}, 'better': {'better', 'ffma'},
            'ffma-strict': {'better', 'ffma'}}


@pytest.mark.parametrize('asked', sorted(ADMITTED))
def test_what_each_value_admits(asked):
    """`relaxed` every class; `ffma` and `better` FFMA's and better --
    `better` takes the better class where the target builds it, FFMA's
    elsewhere; `ffma-strict` those classes too, but no split at all."""
    for level in terms.ACCURACY_CLASSES:
        assert terms.admits(asked, level) == (level in ADMITTED[asked])
        assert terms.admits(asked, level, split=True) == (
            level in ADMITTED[asked] and asked != 'ffma-strict')


def _volume(order, kernel='gpu_volume'):
    """The section of SeisSol's volume at `order` (`test_form_choices`)."""
    return eg.classify(fc._kernel(kernel, order))[0]


@pytest.mark.parametrize('accuracy,arch,order,split', [
    ('relaxed', 'sm_100a', 8, '3xtf32'), ('relaxed', 'sm_90a', 8, '3xtf32'),
    ('ffma', 'sm_100a', 8, 'bf16x6/block'), ('ffma', 'sm_100a', 6, '3xtf32'),
    ('ffma', 'sm_90a', 8, '3xtf32'), ('ffma', 'sm_90a', 10, 'bf16x6/2'),
    ('ffma', 'sm_90a', 12, 'bf16x6/2'),
    ('ffma', 'sm_100a', 10, 'bf16x6/block'),
    ('ffma', 'sm_100a', 12, 'bf16x6/block'),
    ('better', 'sm_100a', 6, 'bf16x6/2'),
    ('better', 'sm_100a', 8, 'bf16x6/block'),
    ('better', 'sm_90a', 8, 'bf16x6/2'),
    ('better', 'sm_100a', 10, 'bf16x6/block'),
    ('better', 'sm_100a', 12, 'bf16x6/block'),
    ('better', 'sm_90a', 10, 'bf16x6/2'),
    ('ffma-strict', 'sm_100a', 8, '3xtf32')])
def test_the_class_chooses_the_tiles_split(accuracy, arch, order, split):
    """Where `matrix_split` is not asked for, the class chooses the tile's
    split (`accuracy_split`): 3xTF32 under `relaxed`; bf16x6/2 under
    `better` -- bf16x6/block on GB200 from o8 on, the faster at o8 and
    where bf16x6/2 does not fit tensor memory at o10 and o12 -- and under
    `ffma` where `FFMA_SPLITS` names the section on the target -- the
    dense volume at o8, o10 and o12 on GB200 in bf16x6/block, at o10 and
    o12 on GH200 in bf16x6/2 -- 3xTF32 elsewhere, which its `auto`
    declines; 3xTF32 under `ffma-strict`, whose `auto` takes no tile.  A
    split asked for wins, the default asked for too; `auto` is the
    class's."""
    section = _volume(order)
    context = me._context(arch, 's', accuracy=accuracy)
    assert not eg.split_chosen(context)
    assert eg.tile_split(context, section) == split
    for asked in ('3xtf32', 'bf16x6'):
        context = me._context(arch, 's', accuracy=accuracy,
                              matrix_split=asked)
        assert eg.split_chosen(context)
        assert eg.tile_split(context, section) == asked
    context = me._context(arch, 's', accuracy=accuracy, matrix_split='auto')
    assert not eg.split_chosen(context)
    assert eg.tile_split(context, section) == split


def _lines(descrs, arch, **opts):
    """A build's comment lines and its kernel's class."""
    context = me._context(arch, 's', **opts)
    gen = me._generate(descrs, context)
    built = gen.built if getattr(gen, 'built', None) is not None else gen
    level, _ = terms.body_accuracy([s.body for s in built._sections],
                                   context.target.hw.vendor)
    return level, [line.strip() for line in gen.get_kernel().splitlines()
                   if line.strip().startswith('//')]


def test_under_ffma_auto_takes_the_tile_in_6xbf16_where_it_was_the_fastest():
    """`auto` with `accuracy=ffma` where `FFMA_SPLITS` names the section: on
    GB200 the dense volume at o8, o10 and o12 in bf16x6/block, D drained
    every block in halves, the better class, the fastest of FFMA's class or
    better there (J-bk1: at o10 and o12 0.11 of the per-element kernel's
    time, which `ffma` took before); the comment says why and how it
    splits, and nothing on accuracy.  On GH200 at o8 the row's fallback,
    the slot form the faster there; at o10 and o12 the tile in bf16x6/2,
    its passes over N the three accumulators' (`tile_passes`), the stars
    dense or sparse."""
    descrs = fc._kernel('gpu_volume', 8)
    section = eg.classify(descrs)[0]
    context = me._context('sm_100a', 's', **fc.AUTO, **FFMA)
    group, _ = eg.auto_plan(section, context)
    assert (group.section.tile.split, group.section.tile.restart) == (
        'bf16x6/block', 1)
    row, entry = eg.form_choice(section, context), eg.ffma_split(section,
                                                                 context)
    assert group.form_note == (
        f'the high-order tile (6xBF16 of one accumulator a block, '
        f'accuracy=ffma; FORM_CHOICES: {row.why}; FFMA_SPLITS: {entry.why})')
    level, lines = _lines(fc._kernel('gpu_volume', 8), 'sm_100a', **fc.AUTO,
                          **FFMA)
    assert level == 'ffma'
    assert not [line for line in lines if line.startswith('// accuracy:')]
    assert [line for line in lines if line.startswith(
        '// matrix engine: matrix_split=bf16x6/block for accuracy=ffma: the '
        'tile\'s products in 6xBF16')]
    assert fc._form(eg.auto_plan(section, me._context(
        'sm_90a', 's', **fc.AUTO, **FFMA))[0]) == 'slots'
    for order in (10, 12):
        section = _volume(order)
        context = me._context('sm_100a', 's', **fc.AUTO, **FFMA)
        group, _ = eg.auto_plan(section, context)
        tile = group.section.tile
        assert (tile.engine, tile.split, tile.restart, tile.drain) == (
            'tcgen05', 'bf16x6/block', 1, 'halves')
        entry = eg.ffma_split(section, context)
        assert entry.archs == ('sm_100',) and 'on GB200' in entry.why
        assert group.form_note.endswith(f'; FFMA_SPLITS: {entry.why})')
    for kernel in ('gpu_volume', 'gpu_volume/sparse'):
        for order, passes in ((10, 3), (12, 5)):
            section = eg.classify(fc._kernel(kernel, order))[0]
            assert eg.slot_signature(section)[4] == kernel.endswith('sparse')
            context = me._context('sm_90a', 's', **fc.AUTO, **FFMA)
            group, _ = eg.auto_plan(section, context)
            tile = group.section.tile
            assert (tile.engine, tile.split, tile.restart, tile.passes) == (
                'wgmma', 'bf16x6/2', 1, passes)
            entry = eg.ffma_split(section, context)
            assert group.form_note.endswith(f'; FFMA_SPLITS: {entry.why})')
            assert ('stored sparse' in entry.why) == kernel.endswith('sparse')


#: The note a kernel carries under `better` where nothing of it is of the
#: better class (`Generator._accuracy_notes`).
NOT_BETTER = ('// accuracy: FFMA\'s class here, not better: no product of '
              'this kernel is of the better class, the high-order tile\'s in '
              'bf16x6/2 drained every block or two of K, which tcgen05 builds '
              'at o4 to o8 and wgmma at every order, or in bf16x6/block, '
              'tcgen05\'s from o8 on (multi_element=auto, '
              'matrix_tile=high)')


@pytest.mark.parametrize('arch,order,split', [
    ('sm_100a', 6, 'bf16x6/2'), ('sm_100a', 8, 'bf16x6/block'),
    ('sm_90a', 6, 'bf16x6/2'), ('sm_90a', 8, 'bf16x6/2'),
    ('sm_90a', 12, 'bf16x6/2')])
def test_under_better_auto_takes_the_tile_in_bf16x6_2(arch, order, split):
    """`auto` with `accuracy=better`: the tile in bf16x6/2 drained every
    block wherever it holds the section -- at o6 ahead of the slot form the
    table names -- but on GB200 from o8 on in bf16x6/block, at o8 the
    faster (`BETTER_BLOCK_ROWS`); the comment says so."""
    section = _volume(order)
    context = me._context(arch, 's', **fc.AUTO, accuracy='better')
    assert eg.bf16x6_2_fits(section) or arch != 'sm_100a'
    group, _ = eg.auto_plan(section, context)
    assert (group.section.tile.split, group.section.tile.restart) == (
        split, 1)
    assert 'accuracy=better' in group.form_note


def test_under_better_the_tile_s_o8_says_nothing_on_accuracy():
    """Built under `auto` and `better` on GB200 at o8: the tile in
    bf16x6/block, of the better class -- no line on accuracy."""
    level, lines = _lines(fc._kernel('gpu_volume', 8), 'sm_100a', **fc.AUTO,
                          accuracy='better')
    assert level == 'ffma'
    assert not [line for line in lines if line.startswith('// accuracy:')]


@pytest.mark.parametrize('order', [10, 12])
def test_under_better_the_tile_takes_one_accumulator_a_block_past_o8(order):
    """`better` where the tile cannot take bf16x6/2 -- tcgen05 at o10 and
    o12, tensor memory (`bf16x6_2_fits`) -- the tile in bf16x6/block, of the
    better class, D drained every block in two halves of N: the plan says
    so, and the kernel's comment says nothing on accuracy.  Without it the
    row's fallback took them, the per-element kernel, about ten times the
    3xTF32 tile's time at o10."""
    section = _volume(order)
    context = me._context('sm_100a', 's', **fc.AUTO, accuracy='better')
    assert not eg.bf16x6_2_fits(section)
    group, why = eg.auto_plan(section, context)
    assert group is not None, why
    tile = group.section.tile
    assert (tile.engine, tile.split, tile.restart, tile.drain) == (
        'tcgen05', 'bf16x6/block', 1, 'halves')
    assert ('6xBF16 of one accumulator a block, accuracy=better'
            in group.form_note), group.form_note
    level, notes = _notes(fc._kernel('gpu_volume', order), 'sm_100a', 'cuda',
                          Datatype.F32, **fc.AUTO, accuracy='better')
    assert level == 'ffma' and notes == []


def test_under_better_ffmas_forms_stand_in_and_say_so():
    """`better` where the tile holds nothing -- a flux on GH200 -- FFMA's
    class stands in for the better one, and the kernel's comment says so;
    not in F64, whose arithmetic no value changes."""
    level, notes = _notes(_local_flux()(), 'sm_90a', 'cuda', Datatype.F32,
                          accuracy='better')
    assert level == 'ffma' and notes == [NOT_BETTER]
    level, notes = _notes(_local_flux(datatype=Datatype.F64)(), 'sm_90a',
                          'cuda', Datatype.F64, accuracy='better')
    assert level == 'ffma' and notes == []


def test_under_ffma_strict_nothing_splits():
    """`ffma-strict`: `auto` takes no tile, whose products split F32, but
    the row's fallback; the tuner keeps mma.sync off at F32 and DMMA on at
    F64; the tile asked for is built as asked, and the comment says its
    split is below the value -- bf16x6/2's, of the better class, too."""
    section = _volume(8)
    context = me._context('sm_100a', 's', **fc.AUTO, accuracy='ffma-strict')
    group, _ = eg.auto_plan(section, context)
    assert fc._form(group) == 'slots'
    assert group.form_note.startswith(
        'the high-order tile declined: its 3xTF32 on the asynchronous engine '
        'splits F32, and accuracy=ffma-strict takes no split arithmetic; the '
        'slot form, the row\'s fallback')

    def paths(dtype):
        descrs = _local_flux(datatype=dtype)()
        context = Context(arch='sm_90', backend='cuda', fp_type=dtype,
                          options=Options(accuracy='ffma-strict'))
        origin = tuning.start(descrs, context)
        knob = {k.name: k for k in tuning.space(descrs, context)}
        return tuple(knob['tensor_cores'].values(origin))
    assert paths(Datatype.F32) == (False,)
    assert paths(Datatype.F64) == (False, True)
    asked = {'matrix_tile': 'high', 'matrix_split': 'bf16x6/2'}
    level, notes = _notes(fc._kernel('gpu_volume', 6), 'sm_100a', 'cuda',
                          Datatype.F32, **asked, accuracy='ffma-strict')
    assert level == 'ffma'
    assert notes == ['// accuracy: 6xBF16 into two accumulators on '
                     'NVIDIA\'s matrix engines (matrix_split=bf16x6/2, '
                     'matrix_tile=high), split arithmetic, below '
                     'accuracy=ffma-strict: its terms\' splits turn an '
                     'infinity into a NaN and are exact from 2^-110 on alone']


#: Split arithmetic the options ask for themselves on Intel and AMD, and
#: what the kernel's comment calls it under `ffma-strict`
#: (`test_term_plan.PATHS`).
SPLITS_ASKED = {
    'dpas': ('pvc', 'oneapi', {'sycl_dpas': True},
             '3xTF32 in two chains rounded to nearest on Intel\'s matrix '
             'engines (sycl_dpas=1)'),
    'bf16x6': ('gfx942', 'hip', {'amd_matrix_k4': True,
                                 'amd_matrix_k4_emulate': True,
                                 'mma_d_layout': True, 'lanes_per_mult': 16},
               '6xBF16 into one accumulator on AMD\'s matrix engines '
               '(amd_matrix_k4=1, amd_matrix_k4_emulate=1)'),
}


@pytest.mark.parametrize('path', sorted(SPLITS_ASKED))
def test_a_split_of_ffmas_class_asked_for_under_each_value(path,
                                                           monkeypatch):
    """Intel's DPAS and AMD's stacked scheme asked for themselves, of
    FFMA's class: nothing said under `ffma`; under `better` that FFMA's
    class stands in; under `ffma-strict` built as asked, and the kernel's
    comment names the split and the options that asked for it.  The
    toolchain an IGC that builds DPAS."""
    from tensorforge import toolchain
    from test_term_plan import _seissol
    monkeypatch.setattr(toolchain, 'intel_dpas_tf32', lambda *a, **k: True)
    monkeypatch.setattr(toolchain, 'intel_neo_revision',
                        lambda *a, **k: '40196.8')
    arch, backend, opts, what = SPLITS_ASKED[path]
    level, notes = _notes(_seissol('gpu_volume')[0], arch, backend,
                          Datatype.F32, **opts, **FFMA)
    assert level == 'ffma' and notes == []
    level, notes = _notes(_seissol('gpu_volume')[0], arch, backend,
                          Datatype.F32, **opts, accuracy='better')
    assert level == 'ffma' and notes == [NOT_BETTER]
    level, notes = _notes(_seissol('gpu_volume')[0], arch, backend,
                          Datatype.F32, **opts, accuracy='ffma-strict')
    assert level == 'ffma'
    assert notes == [f'// accuracy: {what}, split arithmetic, below '
                     f'accuracy=ffma-strict: its terms\' splits turn an '
                     f'infinity into a NaN and are exact from 2^-110 on '
                     f'alone']


@pytest.mark.parametrize('split', ['3xtf32', 'bf16x6'])
def test_under_better_a_split_asked_below_it_takes_no_tile(split):
    """`better` with a split asked for that is not of the better class:
    no tile ahead of the slot form the table names at o6, and the tile the
    table names at o8 declined -- `auto` keeps to the class."""
    context = me._context('sm_100a', 's', **fc.AUTO, accuracy='better',
                          matrix_split=split)
    group, _ = eg.auto_plan(_volume(6), context)
    assert fc._form(group) == 'slots'
    group, _ = eg.auto_plan(_volume(8), context)
    assert fc._form(group) == 'slots'
    assert group.form_note.startswith(
        f'the high-order tile declined: its {eg.SPLIT_NAMES[split]} on the '
        f'asynchronous engine is relaxed, below accuracy=better')

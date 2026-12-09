# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The high-order tile's defaults on tcgen05 after J7 (Horizon 115998): I's
chunks copied by every lane (`Options.matrix_input_issue` `auto`,
`element_group.tile_input_issue`), an odd number of 16 bytes apart
(`Options.matrix_input_stride` `auto`, `tile_input_stride`), and D added by
a column's bulk reductions at every order (`Options.matrix_output` `auto`,
`tile_output`) -- wgmma's output as it was, its issue the elected lane where
I is whole since SeisSol's own fluxes measured it (Vista 1189236).

What is checked here: the options' defaults; what each engine takes at o6
to o12 as the options leave it -- tcgen05 the elected lane where I is whole
(o6), every lane where I streams in chunks, the odd stride wherever it does,
bulk where it keeps the elements and a reduction a cell where it does not
(o12); wgmma the elected lane with I whole and packed at o6 and o8, each
element's lane with I in chunks at the odd stride from o10 on (`auto`'s
there), a reduction a cell;
the rules themselves; the kernel's word -- no note for `auto` declined
where I is whole, the notes of an `odd` asked there as before; and o8's
kernel text.
"""

from __future__ import annotations

import pytest

import test_hiorder_tile as hot
import test_multi_element as me
import test_multi_element_async as tma
from tensorforge.generators import element_group as eg


def test_the_options_default_to_auto():
    from tensorforge.common.options import (parse_matrix_input_stride,
                                            registry)
    for name in ('matrix_input_issue', 'matrix_input_stride',
                 'matrix_output'):
        assert registry()[name].default == 'auto'
    assert [parse_matrix_input_stride(t) for t in ('Auto', 'packed', 'odd')
            ] == ['auto', 'packed', 'odd']


@pytest.mark.parametrize('order,taken', [
    (6, ('elect', 'packed', 'bulk', 0)), (8, ('lanes', 'odd', 'bulk', 32)),
    (10, ('lanes', 'odd', 'bulk', 32)), (12, ('lanes', 'odd', 'red', 32))])
def test_tcgen05_s_tile_as_auto_leaves_it(order, taken):
    """tcgen05 as the options leave it: I whole at o6, its copies the
    elected lane's, packed; from o8 on in chunks, by every lane, at the odd
    stride (J7: o8 4.43 ns an element against the elected lane's 5.25 with
    the odd stride, o10 8.02 against 8.52, o12 25.50 against 26.37); D by a
    column's bulk reductions at o6, o8 (J7: 4.55 against the box's 5.37)
    and o10, a reduction a cell at o12, where bulk keeps five elements of
    fourteen."""
    tile = hot._group(order, 'sm_100a').section.tile
    assert (tile.inputs, tile.stride, tile.output, tile.chunk) == taken


@pytest.mark.parametrize('order,taken', [
    (6, ('elect', 'packed', 'red')), (8, ('elect', 'packed', 'red')),
    (10, ('lane', 'odd', 'red')), (12, ('lane', 'odd', 'red'))])
def test_wgmma_s_tile_with_its_chunks(order, taken):
    """wgmma as the options leave it: a reduction a cell as before; where
    I is whole, at o6 and o8 (J7's I-cache account), the elected lane's
    copies (Vista 1189236) and packed; where I streams in chunks -- from o10
    on, as `auto` takes them there (`tile_plan`: whole's seven elements
    against the chunks' fourteen) -- each element's lane's copies (J7) and
    the stride `auto` odd."""
    tile = hot._group(order, 'sm_90a').section.tile
    assert (tile.inputs, tile.stride, tile.output) == taken


def test_the_rules():
    """The rules as functions of the engine, the chunk and the options:
    `auto` the elected lane where I is whole, where it streams in chunks
    every lane on tcgen05 and each element's lane on wgmma; the stride odd
    where I streams in chunks; bulk on tcgen05 whatever the rows; what the
    options ask, as asked."""
    auto = me._context('sm_100a', 's', multi_element='force', **hot.HIGH)
    assert [eg.tile_input_issue(e, auto, c) for e in ('tcgen05', 'wgmma')
            for c in (0, 32)] == ['elect', 'lanes', 'elect', 'lane']
    assert [eg.tile_input_stride(c, auto) for c in (0, 8, 32)] == [
        'packed', 'odd', 'odd']
    assert [eg.tile_output('tcgen05', rows, auto)
            for rows in (20, 56, 120, 220, 364)] == ['bulk'] * 5
    assert eg.tile_output('wgmma', 120, auto) == 'red'
    for issue in ('elect', 'lane'):
        asked = me._context('sm_100a', 's', multi_element='force',
                            **hot.HIGH, matrix_input_issue=issue)
        assert eg.tile_input_issue('tcgen05', asked, 32) == issue
    packed = me._context('sm_100a', 's', multi_element='force', **hot.HIGH,
                         matrix_input_stride='packed')
    assert eg.tile_input_stride(32, packed) == 'packed'
    for output in ('box', 'red'):
        asked = me._context('sm_100a', 's', multi_element='force',
                            **hot.HIGH, matrix_output=output)
        assert eg.tile_output('tcgen05', 120, asked) == output


@pytest.mark.parametrize('arch', ['sm_100a', 'sm_90a'])
def test_no_word_of_auto_declined(arch):
    """Where I is whole (o6 on both engines), `auto`'s stride and issue
    are no option declined -- the kernel says nothing of them; an `odd`
    asked there is declined with the kernel's word, as before."""
    context = me._context(arch, 's', multi_element='force', **hot.HIGH)
    notes = eg.tile_notes(hot._group(6, arch), context)
    assert not [n for n in notes if n.startswith('matrix_input_')]
    asked = me._context(arch, 's', multi_element='force', **hot.HIGH,
                        matrix_input_stride='odd')
    notes = eg.tile_notes(hot._group(6, arch, matrix_input_stride='odd'),
                          asked)
    assert [n for n in notes if n.startswith('matrix_input_stride')] == [
        'matrix_input_stride=odd declined: I is whole']


def test_o8_s_kernel_on_tcgen05():
    """o8 on tcgen05 as the options leave it: I's chunks by every lane --
    16-byte asynchronous copies, no elected lane's bulk copies of I -- an
    element's chunk 1168 bytes from the next, and D added by a column's bulk
    reductions, not the box's."""
    src = tma._kernel('sm_100a', 'volume', 8, 's', **hot.HIGH).get_kernel()
    assert '__pipeline_memcpy_async' in src
    assert 'an element\'s chunk 1168 bytes from the next' in src
    assert 'by one bulk reduction over the element\'s box' not in src
    box = tma._kernel('sm_100a', 'volume', 8, 's', **hot.HIGH,
                      matrix_output='box').get_kernel()
    assert 'by one bulk reduction over the element\'s box' in box

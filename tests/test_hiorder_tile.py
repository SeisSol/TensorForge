# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The high-order tile of the multi-element layout's asynchronous tiling
(`Options.matrix_tile` `high`, `element_group.TileRows`,
`compute.multi_element._tile`): the group's rows dense on the engine's --
on wgmma (sm_90a) a tile of whole elements a consumer warpgroup, each a
role of its own, sharing the prepared operator ring that a producer's warp
fills while another stages the inputs; on tcgen05 (sm_100a) the three roles
at as many elements as tensor memory's lanes hold.

B streams in kept spans (`Options.matrix_spans`, `element_group.
tile_chunks`): of each product's block of K only its tiles of N from the
first that holds an entry to the last, in the engine's granules, each
multiplied at its own N into D's columns of it.  The blocks are one loop
(`Options.matrix_groups`, `multi_element._wgmma_groups`) -- its body written
once, one dispatch a block on the block's width -- or written out, as each
engine measured faster (`element_group.tile_groups`).

What is checked here: the plan -- the options' defaults, the rows' map, the
group and the block the fill rule takes on each engine, the refusals and
the kernel's note of them; the kept spans against the operators' entries,
and the prepared table as the descriptors read it; the kernel's text -- the
roles, their barriers, the rings' counts, the spans' widths and the group
loop; the PIR -- the rings' hand-offs by role, verified
through every pass; the host oracle over two trips, the second's elements
masked past the batch, against NumPy and without a race, and with dense
spans bit for bit what the kept ones give; the build for sm_90a and
sm_100a read back; and on a GH200 / GB200 the volume against NumPy.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import subprocess
import types
import warnings

import numpy as np
import pytest

import test_multi_element as me
import test_multi_element_async as tma
import test_ring_object as tro
from harness import machine
from harness.element_group import every
from tensorforge.backend.pir.passes import verify
from tensorforge.common.basic_types import Datatype
from tensorforge.plan import element_group as eg

#: The high-order tile asked for.
HIGH = {'matrix_engine': 'auto', 'matrix_tile': 'high'}


def _group(order=8, arch='sm_90a', shape='volume', precision='s',
           **options):
    group = eg.plan(me._descrs(shape, order, precision), me._context(
        arch, precision, multi_element='force', **{**HIGH, **options}))
    assert group is not None
    return group


def _kernel(order=8, arch='sm_90a', **options):
    return tma._kernel(arch, 'volume', order, 's', **{**HIGH, **options})


# -- the plan ------------------------------------------------------------------- #

def test_the_options_default_to_the_tilings_as_before():
    from tensorforge.common.options import registry
    assert registry()['matrix_tile'].default == 'off'
    assert registry()['matrix_consumers'].default == 2


def test_the_options_parse():
    from tensorforge.common.options import (parse_matrix_consumers,
                                            parse_matrix_tile)
    assert [parse_matrix_tile(t) for t in ('off', 'HIGH')] == ['off', 'high']
    assert [parse_matrix_consumers(t) for t in '1234'] == [1, 2, 3, 4]
    for text in ('0', '5'):
        with pytest.raises(ValueError):
            parse_matrix_consumers(text)
    with pytest.raises(ValueError):
        parse_matrix_tile('low')


def test_the_rows_are_whole_elements_a_tile():
    """Seven elements of nine quantities a wgmma tile of 64 rows, the 64th
    padding; fourteen on tcgen05's 128 lanes, two rows of padding."""
    wg = eg.TileRows('wgmma', 9, 7, 2)
    assert (wg.m, wg.used, wg.elements) == (64, 63, 14)
    assert wg.place(0, 0) == (0, 0) and wg.place(6, 8) == (0, 62)
    assert wg.place(7, 0) == (1, 0) and wg.place(13, 8) == (1, 62)
    tc = eg.TileRows('tcgen05', 9, 14, 1)
    assert (tc.m, tc.used, tc.elements) == (128, 126, 14)
    assert tc.place(13, 8) == (0, 125)


@pytest.mark.parametrize('order', [4, 6, 8])
def test_on_wgmma_two_consumer_warpgroups_of_seven_elements(order):
    """sm_90a: fourteen elements, each consumer warpgroup a tile of seven
    on 63 of its 64 rows -- not E/4 warpgroups each issuing 64 rows over
    9E -- and two producer warps behind them; no warp an element's, the
    batch loop's rows all a producer's; the star folded, B streamed
    prepared through its ring, the inputs through the producer's -- I whole,
    which the tile fits on wgmma at o4 to o8 (`tile_plan`, `TileRows.
    chunk`), copied by the lane elect.sync picks (`tile_input_issue`)."""
    group = _group(order)
    section = group.section
    assert section.tile == eg.TileRows('wgmma', 9, 7, 2, groups='unrolled',
                                       inputs='elect')
    assert group.elements == 14 and group.warps == 10
    assert group.rows == 0 and group.producers == 10
    assert eg.rowless(section) and not section.roles
    assert section.star == 'engine' and section.ring >= 1
    (step,) = [s for s in section.steps if s.lowering == 'wgmma']
    assert all(st.prepared and st.streamed
               for st in every._step_stages(section, step))


def test_one_consumer_warpgroup_where_the_options_say_so():
    group = _group(8, matrix_consumers=1)
    assert group.section.tile == eg.TileRows('wgmma', 9, 7, 1,
                                             groups='unrolled', inputs='elect')
    assert group.elements == 7 and group.warps == 6


@pytest.mark.parametrize('order', [4, 6, 8])
def test_on_tcgen05_the_tile_s_own_layout_at_fourteen_elements(order):
    """sm_100a: fourteen elements on 126 of tensor memory's 128 lanes, the
    tile's own layout -- two star bands (`TILE_BANDS`), the epilogue
    warpgroup and the input, operator and mma warps, 15, no warp an
    element's -- D in two slots of tensor memory, added by a column's bulk
    reductions (`tile_output`), the inputs through a ring, whatever the
    table's group or `matrix_roles` -- I in chunks of 32 rows of K at o8, by
    every lane and an odd number of 16 bytes apart, whole at o4 (ten rows)
    and o6 (its last chunk's 3, `tile_plan`), its copies by the elected
    lane (`tile_input_issue`, `tile_input_stride`); the mma warp's issue
    elected and the group loop's tables in constant memory (`tile_issue`,
    `tile_tables`)."""
    group = _group(order, 'sm_100a')
    section = group.section
    chunk = 32 if order > 6 else 0
    assert section.tile == eg.TileRows('tcgen05', 9, 14, 1, groups='loop',
                                       bands=2, dslots=2, aslots=4, chunk=chunk,
                                       cslots=2 if chunk else 0,
                                       stride='odd' if chunk else 'packed',
                                       output='bulk',
                                       issue='elect', tables='constant',
                                       inputs='lanes' if chunk else 'elect')
    assert not section.roles and eg.rowless(section) and section.ring >= 1
    assert group.elements == 14 and group.rows == 0
    assert group.warps == 4 * 2 + 4 + 3 == eg.tile_warps(section.tile)


def test_d_s_slots_where_tensor_memory_holds_them():
    """D in two slots where they fit beside A's ring of four slots in the
    plan's budget of tensor memory (`TMEM_BUDGET`, one number): o8 (N 128)
    448 of 512; o10 (224) and o12 (368) one."""
    assert eg.TMEM_BUDGET == 512
    assert [eg.tile_dslots(n, 3) for n in (32, 64, 128, 224, 368)] == [
        2, 2, 2, 1, 1]
    assert eg.tile_dslots(224, 3, budget=1024) == 2
    from tensorforge.backend.instructions.compute.multi_element import \
        operators
    section = _group(8, 'sm_100a').section
    (step,) = [s for s in section.steps if s.lowering == 'tcgen05']
    columns, at, _ = operators._tcgen05_columns(section, step)
    # A's ring four slots, two a band (`_Fold`, `_fold_bands`); three at
    # three bands, one each.
    assert (columns, at) == (2 * 128 + 4 * 48, (256, 272, 288))
    three = _group(8, 'sm_100a', matrix_bands=3).section
    (step3,) = [s for s in three.steps if s.lowering == 'tcgen05']
    assert operators._tcgen05_columns(three, step3)[0] == 2 * 128 + 3 * 48
    assert operators.tmem_columns(section) == 512
    # Each slot of D a pair of mbarriers in shared memory.
    single = dataclasses.replace(section, tile=dataclasses.replace(
        section.tile, dslots=1))
    assert eg.shared_bytes(section, 14) - eg.shared_bytes(single, 14) == 16


def test_a_trip_s_d_is_its_slot_s():
    """o8 on tcgen05: a trip's D in the slot D's ring gives it, its first
    column the slot times N -- the mma warp's acquire of that slot, the
    products' columns and the epilogue's loads all from it -- so that a
    trip's epilogue reads the slot the next trip's products leave alone
    (which the oracle, running the roles in turn, cannot see)."""
    src = _kernel(8, 'sm_100a').get_kernel()
    (base, slot), = re.findall(r'int32_t (v\d+_db) = (v\d+_rs) \* 128;',
                               src)
    assert re.search(rf'mbarrierWait\(&td_ring\[2 \+ \({slot}\)\]', src)
    assert re.search(rf'tcgen05CommitOn\(&td_ring\[{slot}\]', src)
    uses = [line for line in src.splitlines()
            if re.search(rf'\b{base}\b', line)
            and not line.strip().startswith(f'int32_t {base} =')]
    # The products' first column of D, and the epilogue's loads.
    assert any('tmemWarpAddress' not in line for line in uses), uses
    assert any('tmemWarpAddress' in line for line in uses), uses


@pytest.mark.parametrize('output', ['red', 'bulk', 'box'])
def test_the_epilogue_s_order_in_the_kernel(output):
    """tcgen05's epilogue in the order the oracle, running the roles in
    turn, cannot check: D's slot given back behind every load of it; with
    bulk reductions the box's stores fenced for the async proxy, the role
    met, then the reductions; and the role met again behind the waits for
    their reads, before the next trip writes the box."""
    lines = _kernel(6, 'sm_100a', matrix_output=output).get_kernel(
        ).splitlines()

    def at(text):
        return [k for k, line in enumerate(lines) if text in line]
    (give,) = at('mbarrierArrive(&td_ring[2 + ')
    assert at('tcgen05.ld.sync') and max(at('tcgen05.ld.sync')) < give
    if output == 'red':
        return
    (reduce,) = at('tensorforge::bulkReduceAdd(')
    stores = [k for k in at('_dbox[') if '] = ' in lines[k]]
    fences = [k for k in at('fenceProxyAsync') if max(stores) < k < reduce]
    assert fences
    assert any(fences[0] < k < reduce for k in at('barrier.sync'))
    (wait,) = at('bulkWaitRead')
    assert any(wait < k <= wait + 2 for k in at('barrier.sync'))


def _capped(monkeypatch, cap):
    """The plan's shared memory capped so that no group of more than `cap`
    elements fits: the tile on fewer elements than its star warps, as four
    bands take it, or B's ring of eight slots at o8."""
    shared = eg.shared_bytes
    monkeypatch.setattr(every, 'shared_bytes', lambda section, elements: (
        shared(section, elements) if elements <= cap else 1 << 30))


@pytest.mark.oracle
@pytest.mark.parametrize('cap', [5, 7])
def test_fewer_elements_than_star_warps_on_the_oracle(monkeypatch, cap):
    """tcgen05's tile on five and seven elements, fewer than its three
    bands' twelve star warps: each warp its place among the block's warps,
    not its element -- the modulo put the warps past the elements in the
    first bands' places, a band's A short of their arrivals, and the block
    hung.  Three trips and more, against NumPy without a race, and bit for
    bit what fourteen elements give."""
    _, whole = _on_the_oracle('sm_100a', 4, 31)
    _capped(monkeypatch, cap)
    gen, got = _on_the_oracle('sm_100a', 4, 31)
    assert gen.built._element_group.elements == cap
    assert (got == whole).all()
    src = gen.get_kernel()
    # The bands by the warp, the batch loop's lanes by the element.
    assert re.search(r'_band = threadIdx\.y / 4;', src)
    assert f'threadIdx.y % {cap};' in src


def test_four_bands_on_the_oracle():
    """Four bands, sixteen star warps over fourteen elements: the warps
    past the elements each in its own place (`_Trip.slot`)."""
    gen, _ = _on_the_oracle('sm_100a', 4, 17, matrix_bands=4)
    assert gen.built._element_group.section.tile.bands == 4


def test_two_bands_over_o6_s_blocks_on_the_oracle():
    """Two star bands over o6's five blocks of K, two trips: each band its
    blocks two apart, the second band's three past the first's -- where
    o4's two blocks would take one each whatever the bands' stride."""
    gen, _ = _on_the_oracle('sm_100a', 6, 17, matrix_bands=2)
    assert gen.built._element_group.section.tile.bands == 2


def test_two_bands_are_fewer_warps():
    group = _group(8, 'sm_100a')
    assert group.section.tile.bands == 2 and group.warps == 15
    three = _group(8, 'sm_100a', matrix_bands=3)
    assert three.section.tile.bands == 3 and three.warps == 19


def test_the_tile_s_defaults_on_tcgen05():
    """What a GB200 measured (JD, 262144 elements): two star bands -- o8
    7.20 ns an element against three's 11.39, o6 4.67 against 4.86 -- and
    D added by bulk reductions -- o6 a column's 3.06 against the box's 3.45
    and a reduction a cell's 4.67, o8 the box's 6.61 against 7.00 and 7.20
    -- so `matrix_bands` 2 and `matrix_output` `auto`: a column's bulk
    reductions at every order, as J7 measured them ahead of the box at o8
    too once the star sums no longer branch (4.55 ns an element against
    5.37, Horizon 115998) -- a reduction a cell where the bulk reductions'
    staged D would take the group more than a quarter of its elements
    (o12) and on wgmma -- o10's bulk at twelve elements 13.28 against red's
    17.11 at fourteen.  `auto` is `red` everywhere else: a kernel without
    the tile is the kernel it was."""
    from tensorforge.common.options import parse_matrix_output, registry
    assert registry()['matrix_bands'].default == eg.TILE_BANDS == 2
    assert registry()['matrix_output'].default == 'auto'
    assert parse_matrix_output('Auto') == 'auto'
    context = me._context('sm_100a', 's', multi_element='force', **HIGH)
    assert [eg.tile_output('tcgen05', rows, context)
            for rows in (20, 56, 63, 64, 120, 167, 168, 220, 364)] == [
        'bulk'] * 9
    assert eg.tile_output('wgmma', 120, context) == 'red'
    for asked in ('red', 'bulk', 'box'):
        asked_context = me._context('sm_100a', 's', multi_element='force',
                                    **{**HIGH, 'matrix_output': asked})
        assert eg.tile_output('tcgen05', 120, asked_context) == asked
    assert [_group(o, 'sm_100a').section.tile.output
            for o in (4, 6, 8, 10, 12)] == ['bulk', 'bulk', 'bulk', 'bulk',
                                             'red']
    # Where they keep three quarters of a reduction a cell's elements:
    # o10's twelve of fourteen, which a GB200 measured faster; not o12's
    # five.
    assert eg.TILE_OUTPUT_KEEP == 0.75
    assert _group(10, 'sm_100a').elements == 12
    assert _group(10, 'sm_100a', matrix_output='red').elements == 14
    assert _group(12, 'sm_100a', matrix_output='box').elements == 5
    assert _group(12, 'sm_100a').elements == 14
    # Three bands asked: at o12 two, on A's two slots of tensor memory.
    assert _group(12, 'sm_100a', matrix_bands=3).section.tile.bands == 2
    assert _group(8, 'sm_90a').section.tile.output == 'red'

    def body(gen):
        # The kernel but its name and the options' comment, which lists
        # `red` asked now that it is not the default.
        text = re.sub(r'kernel_kernel_[0-9a-f]+', 'kernel', gen.get_kernel())
        return [line for line in text.splitlines()
                if not line.strip().startswith('// options:')]
    for arch in ('sm_90a', 'sm_100a'):
        auto = tma._kernel(arch, 'volume', 6, 's')
        red = tma._kernel(arch, 'volume', 6, 's', matrix_output='red')
        assert body(auto) == body(red)
        assert 'matrix_output' not in auto.get_kernel()


def test_the_option_off_is_the_kernel_without_it():
    for arch in ('sm_90a', 'sm_100a'):
        off = tma._kernel(arch, 'volume', 6, 's', matrix_tile='off')
        none = tma._kernel(arch, 'volume', 6, 's')
        assert off.get_kernel() == none.get_kernel()
        assert '// tile:' not in off.get_kernel()


@pytest.mark.parametrize('arch,precision,options,why', [
    ('sm_90a', 'd', {}, 'steps on the asynchronous engines'),
    ('sm_80', 's', {}, 'steps on the asynchronous engines'),
])
def test_where_the_tile_does_not_take_the_kernel_says_why(arch, precision,
                                                          options, why):
    group = _group(6, arch, precision=precision, **options)
    assert group.section.tile is None
    assert why in group.tile_note
    context = me._context(arch, precision, multi_element='force',
                          **{**HIGH, **options})
    (note,) = eg.tile_notes(group, context)
    assert note.startswith('matrix_tile=high declined: ') and why in note


def test_the_kernel_says_what_the_tile_took():
    src = _kernel(8).get_kernel()
    (note, _) = [line.strip() for line in src.splitlines()
                 if line.strip().startswith('// tile:')]
    assert '14 elements, 2 tiles of 7 on 63 of 64 rows' in note
    src = _kernel(8, 'sm_100a').get_kernel()
    (note, _) = [line.strip() for line in src.splitlines()
                 if line.strip().startswith('// tile:')]
    assert 'warps 0 to 7 its star bands' in note
    assert '(2 slots of D)' in note and 'warp 14 issues' in note
    assert 'staged in shared memory, a bulk reduction a column' in note


# -- the kernel ------------------------------------------------------------------ #

#: A role's barrier id as the split spells it: the top three of NVIDIA's
#: sixteen, by the warp (`roles.first_id`).
IDENT = r'\(13 \+ \(threadIdx\.y >= 4\) \+ \(threadIdx\.y >= 8\)\)'


def test_the_kernel_splits_the_block_into_its_roles():
    """The two tiles' roles and the producer's, each meeting on its own
    named barrier of its threads -- a warpgroup's 128 -- and no block
    barrier in the trip; both rings' empty sides counting a consumer
    warp's arrival each."""
    src = _kernel(8).get_kernel()
    assert re.search(r'bool v\d+_tile0 = threadIdx\.y < 4;', src)
    assert re.search(r'bool v\d+_tile1 = \(threadIdx\.y >= 4\) && '
                     r'\(threadIdx\.y < 8\);', src)
    counts = set(re.findall(rf'barrier\.sync %0, %1;" :: "r"\({IDENT}\), '
                            rf'"r"\((\d+)\)', src))
    assert counts == {'128'}
    loop = src[src.index('for (size_t'):]
    assert '__syncthreads()' not in loop
    assert re.search(r'mbarrierInit\(&me_ring\[\d+ \+ r\], 8\)', src)
    assert re.search(r'mbarrierInit\(&bk\d+_ring\[\d+ \+ r\], 8\)', src)
    # Each tile's blocks written out at o8, as the options leave them: 99
    # products, nine of each of the eleven blocks -- three of 3xTF32 of
    # each of its three; the group loop's a block's nine once for each of
    # the blocks' six widths.
    assert src.count('wgmma.mma_async') == 2 * 99
    loop = _kernel(8, matrix_groups='loop').get_kernel()
    assert loop.count('wgmma.mma_async') == 2 * 6 * 9


def _bodies(**options):
    return tro._bodies(order=6, arch='sm_90a', **{
        k: v for k, v in {**HIGH, **options}.items()
        if k != 'matrix_engine'})


@pytest.mark.parametrize('chunks', [32, 'auto'])
def test_the_rings_hand_over_between_the_roles(chunks):
    """The rings' acts by role (`pir.rings.handoffs`): the producer fills
    them all -- the inputs', B's, and with I in chunks theirs -- and the
    tiles drain them all.  With I in chunks the input ring is the star
    matrices', a cell a copy of the producer's warp, none a bulk copy
    into the slot; with I whole -- as the options leave it on wgmma -- the
    producer's bulk copies are I's."""
    uses = tro._uses(_bodies(matrix_input_chunks=chunks))
    inputs = uses['me_ring']
    (b,) = [u for name, u in uses.items() if name.startswith('bk')]
    rings = [inputs, b] + ([uses['ik_ring']] if chunks == 32 else [])
    assert ('ik_ring' in uses) == (chunks == 32)
    for use in rings:
        assert (use.spec.producer, use.spec.consumers) == (
            'producer', ('tile0', 'tile1'))
        assert use.roles('acquire') == use.roles('publish') == ('producer',)
        assert use.roles('copy') == (() if use is inputs and chunks == 32
                                     else ('producer',))
        assert use.roles('take') == use.roles('release') == ('tile0',
                                                             'tile1')


@pytest.mark.parametrize('arch,chunks', [('sm_90a', 'auto'),
                                         ('sm_100a', 'auto'),
                                         ('sm_100a', 32)])
def test_the_roles_verify(arch, chunks):
    """Through every pass: no act of a ring out of its roles, no role's
    barrier out of its role, the chain of the split whole -- at o6, I whole
    as `auto` takes it on both engines (`tile_plan`), and on tcgen05 in
    chunks, their ring's acts too."""
    found = []
    for body in tro._bodies(order=6, arch=arch, matrix_tile='high',
                            matrix_input_chunks=chunks):
        found += [d for d in verify(body, strict=False)
                  if "slot's" in d or 'role' in d or 'chain' in d]
    assert not found, found[:3]


def test_tcgen05_s_rings_hand_over_between_its_roles():
    """tcgen05's layout: the input warp fills the inputs' ring and the star
    bands drain it; the operator warp fills B's and the mma warp's products
    commit its slots back; the bands fill A's ring in tensor memory, the
    products give its slots back; the mma warp's products commit D's slot
    full and the epilogue gives it back."""
    uses = tro._uses(tro._bodies(order=6, arch='sm_100a', matrix_tile='high'))
    expect = {'me_ring': ('input', ('star',)),
              'bk_ring': ('operator', ('mma',)),
              'ta_ring': ('star', ('mma',)),
              'td_ring': ('mma', ('epilogue',))}
    for name, (producer, consumers) in expect.items():
        # The rings by their names, the step's number left out (`bk3`).
        (use,) = [u for n, u in uses.items() if re.sub(r'\d+', '', n) == name]
        assert (use.spec.producer, use.spec.consumers) == (producer,
                                                           consumers), name
    (d,) = [u for n, u in uses.items() if n.startswith('td')]
    assert d.roles('publish') == ('mma',)
    assert d.roles('take') == d.roles('release') == ('epilogue',)
    assert d.roles('acquire') == ('mma',)
    assert d.spec.slots == 2


def test_tcgen05_s_kernel_text():
    """o8: the five roles by the warp, D's ring of two slots -- full the
    products' commit, empty the epilogue's four warps -- the products'
    commit onto its full side, the inputs' ring drained by the two bands'
    eight warps."""
    src = _kernel(8, 'sm_100a').get_kernel()
    assert re.search(r'bool v\d+_star = threadIdx\.y < 8;', src)
    assert re.search(r'mbarrierInit\(&td\w*\[\d+ \+ r\], 4\)', src)
    assert re.search(r'mbarrierInit\(&td\w*\[r\], 1\)', src)
    assert re.search(r'tcgen05CommitOn\(&td\w*\[v\w+\], ', src)
    assert re.search(r'mbarrierInit\(&me_ring\[\d+ \+ r\], 8\)', src)


# -- the oracle ------------------------------------------------------------------ #

#: What `_on_the_oracle` has run, by the kernel's text and what that was given.
#: Most of its tests hold a form of the tile to the plain one, bit for bit, and
#: few of the plain ones differ.
_RAN = {}


def _on_the_oracle(arch, order, count, grid=1, launches=(), **options):
    """Every element of `count` against NumPy on the host oracle, the
    group's trips over them -- the last one's elements past the batch
    masked -- and no access a ring, a role's barrier or a wait does not
    order (`kernel_eval.Races`).  `grid` blocks in turn, `launches` what
    each block's claims are granted (`kernel_eval.evaluate_wave`)."""
    import numpy as np
    from tensorforge.common.basic_types import Addressing
    from tensorforge.reference import kernel_eval
    gen = tma._kernel(arch, 'volume', order, 's', **{**HIGH, **options})
    tensors = {}
    for outer in gen.descr_list:
        for d in outer.operations():
            for m in d.matrix_list():
                t = getattr(m, 'tensor', m)
                tensors.setdefault(t.alias, t)

    def box(t):
        return [(int(lo), int(hi)) for lo, hi in zip(t.bbox.lower(),
                                                      t.bbox.upper())]

    def memory(t, read):
        (r0, r1), (c0, c1) = box(t)
        out = np.zeros((count, r1 - r0, c1 - c0))
        for e in range(count):
            for c in range(c1 - c0):
                for r in range(r1 - r0):
                    out[e, r, c] = read(e, r + c * (r1 - r0))
        return out

    preset = {t.name: [float(v) for v in t.storage_values()]
              for t in tensors.values()
              if not t.is_tmp and t.addressing.kind is Addressing.NONE}
    run = hashlib.sha256(repr((
        gen.get_launcher(), gen.get_kernel(), preset, order, count, grid,
        launches)).encode()).digest()
    if run in _RAN:
        return gen, _RAN[run]

    fill = kernel_eval.Slot(me.SEED)
    inputs = {}
    for alias, t in tensors.items():
        if t.is_tmp:
            continue
        if t.addressing.kind is Addressing.NONE:
            (r0, r1), (c0, c1) = box(t)
            inputs[alias] = np.asarray(t.get_values())[None, r0:r1, c0:c1]
        else:
            inputs[alias] = memory(t, lambda e, s, t=t: fill.read(
                f'{t.name}@{e}', s))
    output = next(t for t in tensors.values() if not t.is_tmp
                  and t.addressing.kind is not Addressing.NONE
                  and any(d.writes().tensor is t for outer in gen.descr_list
                          for d in outer.operations()))
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    races = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mem = kernel_eval.evaluate_wave(
            gen.get_kernel(), lanes, seed=me.SEED, globals_only=True,
            mults=mults, block=True, preset=preset, elements=count,
            races=races, grid=grid, launches=launches)
    assert not races, races[:3]
    got = memory(output, lambda e, s: mem.get((f'{output.name}@{e}', s),
                                              fill.read(f'{output.name}@{e}',
                                                        s)))
    want = me._reference(me._descrs('volume', order, 's'))(
        inputs, inputs[output.alias])
    for e in range(count):
        scale = np.abs(want[e]).max() or 1.0
        error = np.abs(got[e] - want[e]).max() / scale
        assert error <= 1e-6, (e, error)
    got.setflags(write=False)
    _RAN[run] = got
    return gen, got


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_two_trips_of_the_tile_on_the_oracle(arch):
    """Seventeen elements: a trip of fourteen and one of three, the eleven
    past the batch masked -- on wgmma the second tile's rows all of masked
    elements, its products run, its writes none."""
    gen, _ = _on_the_oracle(arch, 4, 17)
    assert gen.built._element_group.elements == 14


def test_one_consumer_warpgroup_on_the_oracle():
    gen, _ = _on_the_oracle('sm_90a', 4, 9, matrix_consumers=1)
    assert gen.built._element_group.elements == 7


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_one_slot_of_the_input_ring_on_the_oracle(monkeypatch, groups):
    """The input ring of one slot, the plan's last choice (`tile_plan`):
    the second trip's inputs go into the slot the first trip's mixing
    read, the producer behind every consumer warp's last block of A
    (`_wgmma_tile`'s `done`) -- which the oracle's ring order checks."""
    monkeypatch.setattr(every, 'PRODUCER_SLOTS', ())
    gen, _ = _on_the_oracle('sm_90a', 4, 17, matrix_groups=groups)
    assert gen.built._element_group.section.ring == 1


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_two_slots_of_b_s_ring_on_the_oracle(arch, groups):
    """B's prepared ring at two slots: o4's two trips' four chunks through
    them, each slot taken again behind the wait that retired the products
    that read it and the warps' arrivals that gave it back -- which the
    oracle's ring order checks."""
    gen, _ = _on_the_oracle(arch, 4, 17, matrix_ring_slots=2,
                            matrix_groups=groups)
    assert gen.built._element_group.section.ring_slots == 2


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_group_loop_computes_what_the_unrolled_groups_do(arch):
    """The group loop against the groups written out, both against NumPy
    on the oracle: bit for bit -- the same products in the same order; on
    wgmma the loop's D started at the accumulators' zeros where the
    unrolled groups' first product writes it fresh, on tcgen05 N and D's
    columns values."""
    _, loop = _on_the_oracle(arch, 4, 17, matrix_groups='loop')
    _, unrolled = _on_the_oracle(arch, 4, 17, matrix_groups='unrolled')
    assert (loop == unrolled).all()


# -- the kept spans ------------------------------------------------------------- #

def _chunks(order=8, arch='sm_90a', **options):
    section = _group(order, arch, **options).section
    (step,) = [s for s in section.steps if s.lowering in eg.ASYNC_LOWERINGS]
    return section, step, eg.tile_chunks(section, step)


def test_the_spans_option_defaults_to_kept():
    from tensorforge.common.options import parse_matrix_spans, registry
    assert registry()['matrix_spans'].default == 'kept'
    assert [parse_matrix_spans(t) for t in ('kept', 'Dense')] == ['kept',
                                                                 'dense']
    with pytest.raises(ValueError):
        parse_matrix_spans('sparse')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('order', [4, 6, 8])
def test_every_entry_of_b_is_in_exactly_one_kept_piece(arch, order):
    """The kept spans against the operators' entries: every entry inside a
    product's window in exactly one piece of its product -- the block of K
    it is in, the rows of N of its span; the spans whole granules of the
    engine's N (8 on wgmma, 16 on tcgen05) inside the stage, on wgmma each
    on to the stage's last row (`TileRows.descending`), the first block's
    first piece whole; at o6 and o8 fewer rows of N than the dense pieces'
    (o8: 62 % of them on wgmma, 61 % on tcgen05, its group loop's union of
    a block's spans)."""
    section, step, chunks = _chunks(order, arch)
    granule = section.tile.granule
    assert granule == (16 if arch == 'sm_100a' else 8)
    assert section.tile.descending == (arch == 'sm_90a')
    stages = every._step_stages(section, step)
    first = chunks[0][0]
    assert first[3:] == (0, stages[first[0]].width)
    for chunk in chunks:
        for p, k0, rows, lo, hi in chunk:
            assert 0 <= lo < hi <= stages[p].width
            assert lo % granule == 0 and hi % granule == 0
            assert hi == stages[p].width or not section.tile.descending
    for p, product in enumerate(step.products):
        stage = stages[p]
        (r0, r1), (d0, d1) = stage.window
        pattern = product.first.tensor.nonzero_pattern
        for kk in range(d0, d1):
            for row in range(r0, r1):
                if not pattern.is_nz((row, kk)):
                    continue
                n, k = row - stage.n0, kk - d0
                held = [None for chunk in chunks
                        for q, k0, rows, lo, hi in chunk
                        if q == p and k0 <= k < k0 + rows and lo <= n < hi]
                assert len(held) == 1, (p, row, kk)
    kept = sum(rows * (hi - lo) for chunk in chunks
               for _, _, rows, lo, hi in chunk)
    dense = sum(rows * stages[p].width for chunk in chunks
                for p, _, rows, _, _ in chunk)
    assert kept <= dense
    if order == 8:
        # A block's products one span in the group loop, their union: 61 %
        # on tcgen05 where each product's own would keep 59 %.
        assert round(kept / dense, 2) == (0.61 if arch == 'sm_100a'
                                          else 0.62)


def test_dense_spans_are_whole_widths():
    section, step, chunks = _chunks(8, matrix_spans='dense')
    stages = every._step_stages(section, step)
    assert section.tile.spans == 'dense'
    assert all((lo, hi) == (0, stages[p].width) for chunk in chunks
               for p, _, _, lo, hi in chunk)


def test_the_spans_are_dense_where_known_zeros_are_not_skipped():
    section, _, _ = _chunks(8, skip_known_zeros=False)
    assert section.tile.spans == 'dense'


def test_a_block_of_no_entry_is_refused(monkeypatch):
    """A block of K that no product has an entry in -- an inactive group,
    which the passes bring -- is refused with its reason, not taken."""
    kept = eg.kept_span

    def none_in_the_second_block(section, step, product, k0, rows, granule):
        return None if k0 == 8 else kept(section, step, product, k0, rows,
                                          granule)
    monkeypatch.setattr(every, 'kept_span', none_in_the_second_block)
    group = _group(6)
    assert group.section.tile is None
    assert 'block 1 of K hold' in group.tile_note
    assert 'inactive group' in group.tile_note


@pytest.mark.parametrize('arch,sm', [('sm_90a', 90), ('sm_100a', 100)])
def test_the_table_holds_each_kept_piece_as_its_descriptors_read_it(arch, sm):
    """The prepared table walked as the descriptors read it (`_Piece`): a
    chunk's pieces one after another, each its rows of K by its span's rows
    of N in the canonical K-major layout over them -- core matrices of
    eight rows of N by four of K, on wgmma the span's tiles of N last first
    (`TileRows.descending`) -- the upper TF32 halves, then the lower; each
    entry of the operator's window split (`tf32_halves`), zero outside it;
    a chunk's elements what the ring copies (`chunk_volume`)."""
    import numpy as np
    from tensorforge.common.matrix.prepare import tf32_halves
    section, step, chunks = _chunks(6, arch)
    _, numbers, offsets = eg.prepared_table(section, step, sm)
    numbers = np.asarray(numbers, dtype=np.float32)
    stages = every._step_stages(section, step)
    at = 0
    for chunk in chunks:
        size = 0
        for p, k0, rows, lo, hi in chunk:
            stage = stages[p]
            values = np.asarray(stage.tensor.get_values(), dtype=np.float64)
            (r0, r1), (d0, d1) = stage.window
            width = hi - lo
            assert offsets[(p, k0)] == at
            for k in range(rows):
                for n in range(width):
                    place = ((n // 8) * rows * 8 + (k // 4) * 32
                             + (n % 8) * 4 + k % 4)
                    # The laid row `n`: the span's `n` on tcgen05; on wgmma
                    # its tile `n / 8` counted from the span's last.
                    row = stage.n0 + (hi - 8 * (n // 8 + 1) + n % 8
                                      if section.tile.descending else lo + n)
                    col = d0 + k0 + k
                    value = (values[row, col] if r0 <= row < r1 and col < d1
                             else 0.0)
                    upper, lower = tf32_halves(np.array([value],
                                                        dtype=np.float32))
                    assert numbers[at + place] == upper[0], (p, k0, n, k)
                    assert numbers[at + rows * width + place] == lower[0]
            at += 2 * rows * width
            size += 2 * rows * width
        assert eg.chunk_volume(section, step, chunk) == size
    assert at == len(numbers)


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_kernel_multiplies_each_span_at_its_width(groups):
    """o8 on wgmma: a product a piece, its term and its tile -- three of
    3xTF32 a piece, each tile its own -- at the piece's width: several N;
    written out, their sum the spans' rows of N; in the group loop, a
    block's products once for each width the blocks have.  Every one of
    them into the accumulators from their first register
    (`TileRows.descending`)."""
    section, step, chunks = _chunks(8, matrix_groups=groups)
    src = _kernel(8, matrix_groups=groups).get_kernel()
    widths = [int(n) for n in re.findall(r'wgmma\.mma_async\.sync\.aligned\.'
                                         r'm64n(\d+)k8', src)]
    pieces = [hi - lo for chunk in chunks for *_, lo, hi in chunk]
    if groups == 'loop':
        assert sorted(widths) == sorted(2 * 9 * sorted(set(pieces)))
    else:
        assert len(widths) == 2 * 3 * len(pieces)
        assert sorted(widths) == sorted(2 * 3 * pieces)
    assert len(set(widths)) > 1
    firsts = re.findall(r'wgmma\.mma_async\.sync\.aligned\.m64n\d+k8[^;]*;"'
                        r'\s*:\s*"\+f"\((\w+)\)', src)
    assert len(firsts) == len(widths) and len(set(firsts)) == 2


def test_the_kernel_says_what_the_spans_keep():
    src = _kernel(8).get_kernel()
    notes = [line.strip() for line in src.splitlines()
             if line.strip().startswith('// tile:')]
    assert any('B in kept spans: 62 % of the dense rows of N, 6 widths '
               'from 40 to 120, each to the stage\'s last row' in note
               for note in notes), notes
    src = _kernel(8, matrix_spans='dense').get_kernel()
    assert any('B dense' in line for line in src.splitlines()
               if line.strip().startswith('// tile:'))


def test_the_groups_option_defaults_to_what_each_engine_measured():
    """`auto`: the blocks written out on wgmma, which a GH200 measured
    faster than the loop at o6 to o12 (o8 11.49 ns an element against
    13.47, o12 72.74 against 96.32 at one warpgroup) -- but the loop for
    two warpgroups past o8's rows, which do not hold them -- and the loop
    on tcgen05, which a GB200 measured faster (o8 11.39 against 13.33);
    either as asked."""
    from tensorforge.common.options import parse_matrix_groups, registry
    assert registry()['matrix_groups'].default == 'auto'
    assert [parse_matrix_groups(t) for t in ('auto', 'loop', 'Unrolled')] == [
        'auto', 'loop', 'unrolled']
    with pytest.raises(ValueError):
        parse_matrix_groups('rolled')
    assert _group(8, 'sm_100a').section.tile.groups == 'loop'
    assert _group(8, 'sm_90a').section.tile.groups == 'unrolled'
    for engine in ('wgmma', 'tcgen05'):
        for asked in ('loop', 'unrolled'):
            context = me._context('sm_90a', 's', multi_element='force',
                                  **{**HIGH, 'matrix_groups': asked})
            assert eg.tile_groups(engine, context) == asked
    assert _group(8, 'sm_90a', matrix_groups='loop').section.tile.groups == (
        'loop')
    # Two warpgroups past o8 the loop: the blocks written out do not fit the
    # registers ptxas leaves ten warps; one warpgroup takes them written out.
    assert eg.TILE_UNROLLED_ROWS == 128
    context = me._context('sm_90a', 's', multi_element='force', **HIGH)
    assert [eg.tile_groups('wgmma', context, tiles, rows)
            for tiles, rows in ((2, 120), (2, 128), (2, 220), (1, 364))] == [
        'unrolled', 'unrolled', 'loop', 'unrolled']
    assert [_group(o, 'sm_90a', matrix_input_chunks=32).section.tile.groups
            for o in (10, 12)] == ['loop', 'loop']
    # As the options leave them, I in chunks: two warpgroups, the loop.
    assert [_group(o, 'sm_90a').section.tile.groups for o in (10, 12)] == [
        'loop', 'loop']
    assert _group(10, 'sm_90a', matrix_consumers=1).section.tile.groups == (
        'unrolled')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('order', [4, 6, 8])
def test_the_group_loop_takes_one_width_a_block(arch, order):
    """In the group loop a block's products are one width, its key in the
    dispatch: the union of their kept spans -- every entry still in its
    product's piece of its block -- the first block whole."""
    section, step, chunks = _chunks(order, arch, matrix_groups='loop')
    assert section.tile.groups == 'loop'
    stages = every._step_stages(section, step)
    for chunk in chunks:
        assert len(chunk) == len(step.products)
        assert len({piece[3:] for piece in chunk}) == 1
    assert chunks[0][0][3:] == (0, stages[0].width)
    _, _, apart = _chunks(order, arch, matrix_groups='unrolled')
    for loop, unrolled in zip(chunks, apart):
        lo = min(piece[3] for piece in unrolled)
        assert all(piece[3] == lo for piece in loop)


def test_the_kernel_walks_the_blocks_in_one_loop():
    """o8 in the group loop: each tile's eleven blocks one rolled loop,
    their widths a table of the generated file read once a block, one
    dispatch on them: six widths, a branch each -- the widths 40 to 120 as
    the spans give them; tcgen05's as the options leave it."""
    section, step, chunks = _chunks(8, matrix_groups='loop')
    src = _kernel(8, matrix_groups='loop').get_kernel()
    assert len(re.findall(r'#pragma unroll 1\s*for \(int32_t \w+ = 0; '
                          r'\w+ < 11; \+\+\w+\)', src)) == 2
    (table,) = re.findall(r'const int32_t (tf_tw_\w+)\[11\] = \{([^}]*)\}',
                          src)
    eighths = [int(x) for x in table[1].split(',')]
    assert eighths == [(chunk[0][4] - chunk[0][3]) // 8 for chunk in chunks]
    assert sorted(set(eighths)) == [5, 9, 11, 13, 14, 15]
    assert src.count(f'{table[0]}[') == 2 + 1
    # tcgen05: the star role's band loop -- in a loop of I's chunks
    # (`TileRows.chunk`) -- and the mma role's, one block's nine products,
    # N and D's first column read off two tables, in constant memory as the
    # options leave them (`tile_tables` `auto`).
    section, step, chunks = _chunks(8, 'sm_100a')
    src = _kernel(8, 'sm_100a').get_kernel()
    assert src.count('#pragma unroll 1') == 3
    assert _kernel(8, 'sm_100a', matrix_input_chunks='whole').get_kernel(
        ).count('#pragma unroll 1') == 2
    assert src.count('tcgen05.mma.cta_group') == 9
    spans = [chunk[0][3:] for chunk in chunks]
    for prefix, numbers in (('tl', [lo for lo, _ in spans]),
                            ('tn', [hi - lo for lo, hi in spans])):
        (found,) = re.findall(rf'const int32_t tf_{prefix}c_\w+\[11\] = '
                              rf'\{{([^}}]*)\}}', src)
        assert [int(x) for x in found.split(',')] == numbers


@pytest.mark.parametrize('output', ['bulk', 'box'])
def test_tcgen05_s_epilogue_by_bulk_reductions(output):
    """`matrix_output` asked on tcgen05: the tile's epilogue stages D in
    shared memory and adds it by bulk reductions -- a column, or an
    element's box, a reduction -- no reduction a cell; the box counted in
    the plan's shared memory, at o8 beside two slots of the inputs' ring
    with I in chunks, one with I whole, where two do not fit.  wgmma's tile
    takes `bulk` a row of D a reduction, and declines the box, saying so."""
    whole = _group(8, 'sm_100a', matrix_output=output,
                   matrix_input_chunks='whole')
    assert whole.section.ring == 1
    group = _group(8, 'sm_100a', matrix_output=output)
    (step,) = [s for s in group.section.steps if s.lowering == 'tcgen05']
    assert step.output == output and group.section.ring == 2
    section = group.section
    plain = dataclasses.replace(section, steps=tuple(
        dataclasses.replace(s, output='') for s in section.steps))
    box = eg.output_volume(section, 14)
    _, _, stride = eg.output_geometry(section, step)
    assert box == 14 * 9 * stride > 0
    assert eg.shared_bytes(section, 14) == eg.shared_bytes(plain, 14) + 4 * box
    gen = _kernel(6, 'sm_100a', matrix_output=output)
    src = gen.get_kernel()
    assert src.count('tensorforge::bulkReduceAdd') == 1
    assert 'atomicAdd' not in src
    what = 'a column' if output == 'bulk' else 'an element'
    assert f'a bulk reduction {what}' in ''.join(
        l for l in src.splitlines() if l.strip().startswith('// tile:'))
    wgmma = _group(8, 'sm_90a', matrix_output=output)
    if output == 'bulk':
        # A row of D a reduction on wgmma (`multi_element._wgmma_bulk`).
        assert any(s.output == 'bulk' for s in wgmma.section.steps)
        return
    assert not any(s.output for s in wgmma.section.steps)
    notes = eg.output_notes(wgmma.section, me._context(
        'sm_90a', 's', multi_element='force',
        **{**HIGH, 'matrix_output': output}))
    assert any('the high-order tile on wgmma adds D a cell at a time, or a '
               'row a reduction (`bulk`)' in n for n in notes)


@pytest.mark.oracle
@pytest.mark.parametrize('output', ['bulk', 'box'])
def test_tcgen05_s_bulk_epilogue_on_the_oracle(output):
    """Three trips with D added by bulk reductions: the box written again
    in each trip behind the reductions' reads of the last, the masked
    elements of the last trip added nowhere -- against NumPy, without a
    race, and bit for bit what a reduction a cell gives."""
    _, red = _on_the_oracle('sm_100a', 4, 31, matrix_output='red')
    _, bulk = _on_the_oracle('sm_100a', 4, 31, matrix_output=output)
    assert (bulk == red).all()


@pytest.mark.oracle
@pytest.mark.parametrize('options', [{}, {'matrix_groups': 'unrolled'},
                                     {'matrix_bands': 3},
                                     {'matrix_output': 'red'}])
def test_three_trips_of_tcgen05_s_layout_on_the_oracle(options):
    """Thirty-one elements, three trips: D's slots in turn, the first
    taken again in the third trip behind the epilogue's release of it, the
    inputs' ring of two slots likewise -- which the oracle's ring order
    checks -- with the group loop, the blocks written out, three bands and
    D added a cell at a time."""
    gen, _ = _on_the_oracle('sm_100a', 4, 31, **options)
    assert gen.built._element_group.section.tile.dslots == 2


def test_two_trips_of_kept_spans_on_tcgen05_on_the_oracle():
    """o6 on tcgen05, seventeen elements: two trips, the second's D written
    fresh over the first's in tensor memory -- which, unlike wgmma's
    accumulators declared zero each trip, holds the last trip's D."""
    _on_the_oracle('sm_100a', 6, 17)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_first_block_s_first_piece_is_whole(monkeypatch, arch):
    """The first block's first piece whole whatever its product's own span
    -- its product writes D first, every column fresh, which on tcgen05
    tensor memory holds the last trip's D in otherwise -- here with every
    span of the first block narrowed to a granule: the volume's operators
    have entries on every row of N there, so that only this shows the rule
    (`tile_chunks`)."""
    kept = eg.kept_span

    def narrowed(section, step, product, k0, rows, granule):
        span = kept(section, step, product, k0, rows, granule)
        return (0, granule) if k0 == 0 and span is not None else span
    monkeypatch.setattr(every, 'kept_span', narrowed)
    section, step, chunks = _chunks(6, arch)
    stages = every._step_stages(section, step)
    assert chunks[0][0][3:] == (0, stages[chunks[0][0][0]].width)


@pytest.mark.oracle
@pytest.mark.parametrize('arch,order,count,groups', [
    ('sm_90a', 4, 17, 'loop'), ('sm_100a', 6, 14, 'loop'),
    ('sm_100a', 6, 14, 'unrolled')])
def test_kept_and_dense_spans_compute_alike_on_the_oracle(arch, order,
                                                          count, groups):
    """The kept spans leave out products of zeros alone: on the oracle every
    output bit for bit what dense spans give, both against NumPy -- where
    the spans are narrower than the stage: o4 on wgmma (83 % of the dense
    rows of N), two trips, the second's elements masked past the batch; o6
    on tcgen05 (73 %; at o4 its granule of 16 keeps every row), a trip, its
    blocks in the group loop and written out -- there each product's own
    span, at its own N and D's columns from its first."""
    _, kept = _on_the_oracle(arch, order, count, matrix_groups=groups)
    _, dense = _on_the_oracle(arch, order, count, matrix_spans='dense',
                              matrix_groups=groups)
    assert (kept == dense).all()


# -- the schedule (H3d) ----------------------------------------------------------- #

def test_the_schedule_option_and_where_it_is_taken():
    """`tile_schedule`: static by default; clc and auto where the target has
    cluster launch control (sm_100 on: tcgen05's tile, whose input warp
    claims), declined with a note on sm_90a; its shared memory counted."""
    from tensorforge.common.options import parse_tile_schedule, registry
    assert registry()['tile_schedule'].default == 'static'
    assert [parse_tile_schedule(x) for x in ('static', 'CLC', 'auto')] == [
        'static', 'clc', 'auto']
    with pytest.raises(ValueError):
        parse_tile_schedule('dynamic')
    assert _group(6, 'sm_100a').section.tile.schedule == 'static'
    for asked in ('clc', 'auto'):
        group = _group(6, 'sm_100a', tile_schedule=asked)
        assert group.section.tile.schedule == asked
        plain = dataclasses.replace(group.section, tile=dataclasses.replace(
            group.section.tile, schedule='static'))
        assert (eg.shared_bytes(group.section, 14)
                - eg.shared_bytes(plain, 14)) == eg.SCHEDULE_BYTES
    group = _group(8, 'sm_90a', tile_schedule='clc')
    assert group.section.tile.schedule == 'static'
    notes = eg.tile_notes(group, me._context(
        'sm_90a', 's', multi_element='force',
        **{**HIGH, 'tile_schedule': 'clc'}))
    assert ('tile_schedule=clc declined: no cluster launch control on '
            'sm_90a; the static grid') in notes


@pytest.mark.parametrize('asked', ['clc', 'auto'])
def test_tcgen05_s_tile_keeps_the_static_grid_without_launch_control(
        asked, monkeypatch):
    """The schedule asks the target, not the engine: a tcgen05 target
    without cluster launch control (`Target.launch_control` false) keeps
    the static grid -- the input warp would claim with an instruction the
    part has not."""
    from tensorforge.common.target import Target
    monkeypatch.setattr(Target, 'launch_control', lambda self: False)
    context = me._context('sm_100a', 's', multi_element='force',
                          **{**HIGH, 'tile_schedule': asked})
    assert eg.tile_schedule('tcgen05', context) == 'static'
    assert _group(6, 'sm_100a', tile_schedule=asked).section.tile.schedule \
        == 'static'


def test_the_scheduled_kernel_and_its_launch():
    """o6 on tcgen05 under clc: the blocks' loop by the tiles the ring hands
    every warp -- 15 of them at two bands giving each slot back -- one claim
    and one next tile a trip, by the input warp's lane 0, and the launch a
    block a tile; under auto the launcher's choice from two waves of the
    device on; static as before."""
    src = _kernel(6, 'sm_100a', tile_schedule='clc').get_kernel()
    assert src.count('tensorforge::tileClaim(') == 1
    assert src.count('tensorforge::tileNext(') == 1
    assert re.search(r'mbarrierInit\(&tq_ring\[2 \+ r\], 15\)', src)
    assert re.search(r'mbarrierInit\(&tc_ring\[r\], 1\)', src)
    assert re.search(r'while \(true\)', src)
    launch = _kernel(6, 'sm_100a', tile_schedule='clc').get_launcher()
    assert 'config.grid[0] = ((numElements0 + 13) / 14);' in launch
    launch = _kernel(6, 'sm_100a', tile_schedule='auto').get_launcher()
    assert ('config.grid[0] = (((numElements0 + 13) / 14) >= 2 * gridsize ? '
            '((numElements0 + 13) / 14) : std::min(gridsize, '
            '((numElements0 + 13) / 14)));') in launch
    static = _kernel(6, 'sm_100a')
    assert 'tileClaim' not in static.get_kernel()
    assert ('config.grid[0] = std::min(gridsize, (numElements0 + 14 - 1) / 14);'
            in static.get_launcher())


def test_the_schedule_s_ring_hands_over_and_verifies():
    """The tiles' ring: published by the input warp, taken and given back
    by every warp outside the roles -- a ring of the block's -- and every
    pass's `verify` clean."""
    bodies = tro._bodies(order=6, arch='sm_100a', matrix_tile='high',
                         tile_schedule='clc')
    found = []
    for body in bodies:
        found += [d for d in verify(body, strict=False)
                  if "slot's" in d or 'role' in d or 'chain' in d]
    assert not found, found[:3]
    uses = tro._uses(bodies)
    (ring,) = [u for n, u in uses.items() if n.startswith('tq')]
    assert ring.roles('publish') == ring.roles('acquire') == ('input',)
    assert ring.roles('take') == ring.roles('release') == (None,)


@pytest.mark.oracle
@pytest.mark.parametrize('grid,launches', [
    (3, {0: [1, 2]}), (3, {0: [2]}), (3, {}), (2, {}), (1, {})],
    ids=['one-block-claims-all', 'claims-one', 'claims-none', 'stride-2',
         'stride-1'])
def test_the_scheduled_tiles_on_the_oracle(grid, launches):
    """Thirty-one elements, three tiles, the blocks in turn: a block a tile
    whose claims are granted every other block (the blocks it cancelled
    never run), one of them, none; and fewer blocks than tiles, which take
    the static stride through the same ring -- every element against
    NumPy without a race, and bit for bit what the static grid gives."""
    _, static = _on_the_oracle('sm_100a', 4, 31)
    _, got = _on_the_oracle('sm_100a', 4, 31, grid=grid, launches=launches,
                            tile_schedule='clc')
    assert (got == static).all()


def test_the_oracle_refuses_a_block_granted_twice():
    """A script granting one block's claims a CTA twice is no launch the
    hardware makes: the oracle refuses it rather than run a tile twice."""
    from tensorforge.reference import kernel_eval
    with pytest.raises(kernel_eval.Abort, match='ran or was granted before'):
        _on_the_oracle('sm_100a', 4, 31, grid=3, launches={0: [2, 2]},
                       tile_schedule='clc')


# -- orders 10 and 12 (H4) ------------------------------------------------------- #

@pytest.mark.parametrize('order', [10, 12])
def test_the_fixture_s_volume_at_high_orders(order):
    """SeisSol's volume at o10 and o12 from the fixture (`hiorder_fixture`):
    order 8's description at the order's basis -- the functions padded to
    64 bytes, the derivatives' columns the order below's -- each operator on
    its pattern, no value zero, its rows of Q from its first entry to its
    last."""
    import hiorder_fixture as hf
    n, m = hf.basis(order), hf.basis(order - 1)
    assert (n, m) == {10: (220, 165), 12: (364, 286)}[order]
    desc = hf.description(order)
    tensors = {t['name']: t for t in desc['tensors']}
    assert tensors['I']['storage']['shape'] == [-(-n // 16) * 16, 9]
    for d in range(3):
        name = f'kDivM({d})'
        where = hf.pattern(order, name)
        entries = tensors[name]['values']['data']
        assert len(entries) == int(where.sum()) > 0
        assert all(v != 0 for _, v in entries)
        assert not where[:, m:].any()
        rows = np.nonzero(where.any(axis=1))[0]
        (op,) = [o for o in desc['operations'] if o['result']['name'] == 'Q'
                 and o['args'][0]['name'] == name]
        assert op['result']['bbox'] == [[int(rows[0]), 0],
                                        [int(rows[-1]) + 1, 9]]
    assert me._descrs('volume', order, 's') is not None


def test_tensor_memory_s_slots_at_high_orders():
    """D's and A's slots in tensor memory, the most of D's first: o8 two
    and four, o10 one and four, o12 one and two (368 + 4 x 48 = 560 past
    512), past o12 none (the passes)."""
    assert [eg.tile_tmem(n, 3) for n in (128, 224, 368, 464)] == [
        (2, 4), (1, 4), (1, 2), None]


@pytest.mark.parametrize('order,chunks,elements,slots', [
    (10, 32, 14, (1, 4, 4, 1)), (12, 32, 14, (1, 2, 2, 2)),
    (10, 'whole', 14, (1, 4, 3, 1)), (12, 'whole', 7, (1, 2, 2, 1))])
def test_the_tile_on_tcgen05_at_high_orders(order, chunks, elements, slots):
    """o10 and o12 on tcgen05 (N 224 and 368): D one slot, A four and two
    (tensor memory's, the two bands' own alike), B's ring and the inputs'
    -- the search trying B's slots from the options' down, then the
    inputs' -- and at o12 a step wider than an instruction's N taken, its
    products cut at 256.  With I in chunks (`TileRows.chunk`) fourteen
    elements at both, B's ring four slots at o10; with I whole three, and
    at o12 seven elements -- each with D added a cell at a time, asked
    (where `auto` takes I whole at o10, its last chunk 5 rows)."""
    group = _group(order, 'sm_100a', matrix_input_chunks=chunks,
                   matrix_output='red')
    tile = group.section.tile
    assert group.elements == elements
    assert bool(tile.chunk) == (chunks == 32)
    assert (tile.dslots, tile.aslots, group.section.ring_slots,
            group.section.ring) == slots
    # A band its own slots of A's ring: two bands, at o12 on its two.
    assert tile.bands == 2 and tile.output == 'red'


def test_wgmma_takes_i_whole_where_it_keeps_the_elements(monkeypatch):
    """`auto` on wgmma: I whole where it keeps as many elements a trip as I
    in chunks (`tile_plan`) -- o4 to o8, fourteen on two warpgroups either
    way, as a GH200 measured whole faster at o8 (J7: 10.72 ns an element
    against the chunks' 11.92 at the odd stride, 11.78 packed) -- and in
    chunks where whole keeps fewer:
    o10 and o12, whole's seven on one warpgroup against the chunks'
    fourteen on two, an odd number of 16 bytes apart (J7: the chunks 0.86
    and 0.80 of whole's time at the odd stride, 0.87 and 0.82 packed).  One
    warpgroup asked for, whole keeps the chunks' seven and is taken; where
    whole fits no group of the tile, I in chunks: o12 with 175000 B of the
    block's shared memory, one warpgroup's whole taking 175668 B at the
    least (B's ring of two slots), in chunks two warpgroups 166200.
    (tcgen05's rule is its own:
    `test_tcgen05_takes_i_whole_where_its_last_chunk_is_short`.)"""
    plans = {o: _group(o, 'sm_90a').section.tile for o in (4, 6, 8, 10, 12)}
    assert {o: (t.chunk, t.tiles) for o, t in plans.items()} == {
        4: (0, 2), 6: (0, 2), 8: (0, 2), 10: (32, 2), 12: (32, 2)}
    assert _group(12, 'sm_90a').shared_bytes == 228792
    assert _group(12, 'sm_90a',
                  matrix_input_chunks='whole').shared_bytes == 211012
    for order in (10, 12):
        one = _group(order, 'sm_90a', matrix_consumers=1).section.tile
        assert (one.chunk, one.tiles) == (0, 1)
    hw = me._context('sm_90a', 's').target.hw
    monkeypatch.setattr(every, 'SHARED_RESERVE',
                        hw.max_local_mem_size_per_block - 175000)
    group = _group(12, 'sm_90a')
    assert (group.section.tile.chunk, group.section.tile.tiles) == (32, 2)
    assert group.shared_bytes == 166200


def test_tcgen05_takes_i_whole_where_its_last_chunk_is_short(monkeypatch):
    """`auto` on tcgen05: I whole where its last chunk of I in chunks takes
    less than a block of K (`STAR_ROWS`) and whole keeps the elements and
    the epilogue's form -- o6, 35 rows, its last chunk's 3: fourteen
    elements, bulk reductions either way -- as a GB200 measured o6 29 %
    faster and o8 alike (J4b); in chunks at o7 and o8, their last 24 and
    20 rows, bulk reductions there too, at o10, its last 5 but whole a
    reduction a cell (the staged D no room), and at o12, its last 30; o4's
    I is one chunk; chunks asked for taken as asked.  With reductions a cell
    asked, o10's I whole, as a GB200 measured it faster there (J3b: 16.10
    ns an element against the chunks' 17.04).  With chunks of 40 rows, o8's
    last 4 taken whole, o12's last 6 not: whole takes half the
    elements."""
    def plans(*orders):
        return {o: (g.section.tile.chunk, g.elements, g.section.tile.output)
                for o, g in ((o, _group(o, 'sm_100a')) for o in orders)}
    assert plans(4, 6, 7, 8, 10, 12) == {
        4: (0, 14, 'bulk'), 6: (0, 14, 'bulk'), 7: (32, 14, 'bulk'),
        8: (32, 14, 'bulk'), 10: (32, 12, 'bulk'), 12: (32, 14, 'red')}
    whole = _group(10, 'sm_100a', matrix_input_chunks='whole')
    assert (whole.elements, whole.section.tile.output) == (14, 'red')
    red = _group(10, 'sm_100a', matrix_output='red')
    assert (red.section.tile.chunk, red.elements) == (0, 14)
    assert _group(6, 'sm_100a', matrix_input_chunks=32).section.tile.chunk \
        == 32
    monkeypatch.setattr(every, 'TILE_CHUNK', 40)
    assert plans(8, 12) == {8: (0, 14, 'bulk'), 12: (40, 14, 'red')}


@pytest.mark.parametrize('order,chunks,tiles,slots', [
    (10, 32, 2, 3), (12, 32, 2, 3), (10, 'whole', 1, 3),
    (12, 'whole', 1, 3), (10, 'auto', 2, 3), (12, 'auto', 2, 3)])
def test_wgmma_at_high_orders(order, chunks, tiles, slots):
    """o10 and o12 on wgmma: with I in chunks two consumer warpgroups,
    fourteen elements, B's ring at three slots, which `auto` takes there;
    with I whole one of seven -- two warpgroups' I whole does not fit, and
    whole keeping fewer elements, `auto` takes the chunks (`tile_plan`)."""
    group = _group(order, 'sm_90a', matrix_input_chunks=chunks)
    assert group.section.tile.tiles == tiles
    assert group.elements == 7 * tiles
    assert group.section.ring_slots == slots


@pytest.mark.oracle
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_products_cut_at_an_instruction_s_n_on_the_oracle(monkeypatch,
                                                          groups):
    """tcgen05's products of a span wider than an instruction's N cut in
    two -- the first 256 columns and the rest, each its own of D's columns
    and B's core matrices that far on -- here at 16 (o4's 32 columns in two
    halves): bit for bit what whole products give, both against NumPy."""
    from tensorforge.backend.instructions.compute.multi_element import (
        star, tcgen05)
    _, whole = _on_the_oracle('sm_100a', 4, 17, matrix_groups=groups)
    for part in (star, tcgen05):
        monkeypatch.setattr(part, 'TCGEN05_N_MAX', 16)
    gen, cut = _on_the_oracle('sm_100a', 4, 17, matrix_groups=groups)
    assert gen.get_kernel().count('tcgen05.mma.cta_group') == 2 * (
        9 if groups == 'loop' else 18)
    assert (cut == whole).all()


def test_the_passes_option_and_how_many():
    """`matrix_passes`: auto by default -- on wgmma the fewest whose D a
    consumer thread holds in `TILE_ACCUMULATORS` registers, each at most an
    instruction's 256 rows (o8 and o10 one, o12's 368 rows two) -- forced 1
    to 8; tcgen05 one, D whole in tensor memory."""
    from tensorforge.common.options import parse_matrix_passes, registry
    assert registry()['matrix_passes'].default == 0
    assert [parse_matrix_passes(x) for x in ('auto', '1', '3')] == [0, 1, 3]
    with pytest.raises(ValueError):
        parse_matrix_passes('9')
    assert [_group(o, 'sm_90a').section.tile.passes for o in (8, 10, 12)] == [
        1, 1, 2]
    assert _group(4, 'sm_90a', matrix_passes=3).section.tile.passes == 3
    assert _group(12, 'sm_100a').section.tile.passes == 1


@pytest.mark.parametrize('passes,spans', [(2, 'kept'), (3, 'kept'),
                                          (2, 'dense')])
def test_a_pass_s_pieces_hold_its_rows_of_b(passes, spans):
    """With passes over N each pass's rows `[plo, phi)` in the engine's
    granules, the passes in turn over the stage; a block's piece of a pass
    its span cut to the pass's rows and on wgmma on to `phi`, the pass's
    first block's first piece whole over the pass; every entry of B in
    exactly one piece -- of the pass whose rows hold it -- a block with
    none in a pass no chunk of it; and the chunks' table offsets their
    own, a block's piece of each pass apart."""
    section, step, chunks = _chunks(6, 'sm_90a', matrix_passes=passes,
                                    matrix_spans=spans)
    bounds = eg.tile_pass_bounds(section, step)
    stages = every._step_stages(section, step)
    assert len(bounds) == passes and bounds[0][0] == 0
    assert bounds[-1][1] == stages[0].width
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert all(lo % 8 == 0 for lo, _ in bounds)
    ranges = eg.tile_pass_chunks(section, step)
    assert sum(count for _, count in ranges) == len(chunks)
    for (first, count), (plo, phi) in zip(ranges, bounds):
        mine = chunks[first:first + count]
        assert mine[0][0][3:] == (plo, phi)
        for chunk in mine:
            for p, k0, rows, lo, hi in chunk:
                assert plo <= lo < hi == phi
    for p, product in enumerate(step.products):
        stage = stages[p]
        (r0, r1), (d0, d1) = stage.window
        pattern = product.first.tensor.nonzero_pattern
        for kk in range(d0, d1):
            for row in range(r0, r1):
                if not pattern.is_nz((row, kk)):
                    continue
                n, k = row - stage.n0, kk - d0
                held = [None for c in chunks for q, k0, rows, lo, hi in c
                        if q == p and k0 <= k < k0 + rows and lo <= n < hi]
                assert len(held) == 1, (p, row, kk)
    _, _, offsets = eg.prepared_table(section, step, 90)
    starts = [offsets[tuple(chunk[0])] for chunk in chunks]
    assert len(set(starts)) == len(starts)


@pytest.mark.parametrize('narrow', ['first', 'last'])
@pytest.mark.parametrize('passes', [2, 3])
def test_a_pass_s_first_piece_is_whole_over_the_pass(monkeypatch, passes,
                                                     narrow):
    """A pass's first piece whole over the pass's rows whatever its
    product's own span -- it writes the pass's D first, every row fresh --
    here with the first block's spans narrowed: from their second granule
    on (the first pass's first piece would start past the pass's first
    row), or to their last granule (the last pass's first piece the first
    block's, narrower than the pass).  The volume's operators have entries
    on every row of N in the first block, so that only this shows the rule
    (`tile_chunks`)."""
    kept = eg.kept_span

    def narrowed(section, step, product, k0, rows, granule):
        span = kept(section, step, product, k0, rows, granule)
        if k0 != 0 or span is None or span[1] - span[0] <= granule:
            return span
        return ((span[0] + granule, span[1]) if narrow == 'first'
                else (span[1] - granule, span[1]))
    monkeypatch.setattr(every, 'kept_span', narrowed)
    section, step, chunks = _chunks(6, 'sm_90a', matrix_passes=passes,
                                    matrix_spans='kept')
    granule = section.tile.granule
    shown = 0
    for (first, _), (plo, phi) in zip(eg.tile_pass_chunks(section, step),
                                      eg.tile_pass_bounds(section, step)):
        p, k0, rows = chunks[first][0][:3]
        lo, _ = narrowed(section, step, p, k0, rows, granule)
        shown += lo > plo
        assert chunks[first][0][3:] == (plo, phi)
    assert shown


@pytest.mark.oracle
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
@pytest.mark.parametrize('passes', [2, 3])
def test_passes_compute_what_one_does_on_the_oracle(passes, groups):
    """wgmma's passes over N on the oracle, o4's 24 rows in two and in three
    (one of eight rows): each pass's D from fresh, its blocks' A computed
    again, its D's columns read back from the pass's last row, and a block
    with no entry in a pass skipped -- bit for bit what one pass gives, both
    against NumPy over two trips."""
    _, one = _on_the_oracle('sm_90a', 4, 17, matrix_groups=groups)
    gen, got = _on_the_oracle('sm_90a', 4, 17, matrix_passes=passes,
                              matrix_groups=groups)
    assert gen.built._element_group.section.tile.passes == passes
    assert (got == one).all()


@pytest.mark.parametrize('passes', [2, 3])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_a_pass_reads_its_own_rows_of_d_back(passes, groups):
    """Each pass reads back its own rows of D alone -- o4's 24 rows in a
    pass of 8 and one of 16, or three of 8 -- so that over the passes the
    kernel adds every row of D once: as many reductions as one pass's, no
    register of a narrower pass read past its rows into another's."""
    one = _kernel(4, matrix_groups=groups).get_kernel()
    src = _kernel(4, matrix_groups=groups, matrix_passes=passes).get_kernel()
    assert src.count('red.global.add') == one.count('red.global.add') > 0


@pytest.mark.oracle
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_one_input_slot_through_the_passes_on_the_oracle(monkeypatch,
                                                         groups):
    """The input ring at one slot under two passes over N: the slot given
    back behind the last pass's blocks alone -- every pass reads the trip's
    inputs again -- so that the next trip's inputs land in it only once the
    last pass has read them; over three trips, against NumPy and bit for
    bit what one pass gives, which the oracle's ring order checks."""
    monkeypatch.setattr(every, 'PRODUCER_SLOTS', ())
    _, one = _on_the_oracle('sm_90a', 4, 31, matrix_groups=groups)
    gen, got = _on_the_oracle('sm_90a', 4, 31, matrix_passes=2,
                              matrix_groups=groups)
    section = gen.built._element_group.section
    assert (section.ring, section.tile.passes) == (1, 2)
    assert (got == one).all()



# -- I in chunks ------------------------------------------------------------------ #

def test_the_input_chunks_option_parses():
    from tensorforge.common.options import (INPUT_CHUNKS_WHOLE,
                                            parse_matrix_input_chunks,
                                            registry)
    assert registry()['matrix_input_chunks'].default == 0
    assert [parse_matrix_input_chunks(t) for t in
            ('auto', 'WHOLE', '8', '32', '128', 0, -1)] == [
        0, INPUT_CHUNKS_WHOLE, 8, 32, 128, 0, INPUT_CHUNKS_WHOLE]
    for text in ('4', '12', '136', 'half'):
        with pytest.raises(ValueError):
            parse_matrix_input_chunks(text)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_i_in_chunks_where_it_has_more_rows_than_one(arch):
    """I in chunks of 32 rows of K (`TILE_CHUNK`) through a ring of two
    slots where it has more rows -- o6's 35 in two chunks, o8's 84 in
    three, the last 20 -- whole at o4's ten under `auto`; `whole` as
    before; forced, o4's ten in chunks of eight, the second two rows.  A
    trip's rounds every chunk in turn."""
    # `auto` takes I whole on wgmma where the tile fits it, and on tcgen05
    # where its last chunk is short of a block of K, o6's (`tile_plan`):
    # the chunks asked for here, at o8 on tcgen05 `auto`'s.
    def asked(order):
        return ({} if arch == 'sm_100a' and order == 8
                else {'matrix_input_chunks': 32})

    def tile(order, **options):
        return _group(order, arch, **{**asked(order), **options}).section.tile
    assert (_group(4, arch).section.tile.chunk,
            _group(4, arch).section.tile.cslots) == (0, 0)
    assert (tile(6).chunk, tile(6).cslots) == (32, eg.TILE_CHUNK_SLOTS) \
        == (32, 2)
    assert tile(8, matrix_input_chunks='whole').chunk == 0
    for order, cuts in ((6, ((0, 32), (32, 35))),
                        (8, ((0, 32), (32, 64), (64, 84)))):
        section = _group(order, arch, **asked(order)).section
        (step,) = [s for s in section.steps
                   if s.lowering in eg.ASYNC_LOWERINGS]
        buffer = eg.chunked_input(section)
        assert buffer.tensor.alias == 'I'
        assert eg.input_chunks(buffer, 32) == cuts
        assert eg.tile_input_rounds(section, step) == tuple(range(len(cuts)))
    forced = _group(4, arch, matrix_input_chunks=8).section
    assert forced.tile.chunk == 8
    assert eg.input_chunks(eg.chunked_input(forced), 8) == ((0, 8), (8, 10))


def test_a_pass_reads_its_own_chunks_again():
    """wgmma's passes over N at o12: the first pass's blocks of K those
    with an entry in its rows -- the first six chunks of I -- the second's
    all nine, fifteen rounds a trip; each block's chunk, the round it reads
    and whether it is the pass's first or last to read it, which take the
    round and give it back, each round exactly once."""
    section = _group(12, 'sm_90a', matrix_input_chunks=32).section
    (step,) = [s for s in section.steps if s.lowering == 'wgmma']
    rounds = eg.tile_input_rounds(section, step)
    assert rounds == tuple(range(6)) + tuple(range(9))
    reads = eg.tile_input_reads(section, step)
    assert len(reads) == len(eg.tile_chunks(section, step))
    assert all(rounds[i] == h for h, i, _, _ in reads)
    assert sorted(i for _, i, take, _ in reads if take) == list(range(15))
    assert sorted(i for _, i, _, give in reads if give) == list(range(15))


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_chunks_in_the_plan_s_shared_memory(arch):
    """I's ring of chunks counted in the block's shared memory in place of
    I in every slot of the input ring: two slots of the fourteen elements'
    32 rows of its nine columns, an element's chunk an odd number of 16
    bytes from the next (292 floats, `auto`'s), and a pair of mbarriers a
    slot."""
    section = _group(8, arch, **({'matrix_input_chunks': 32}
                                 if arch == 'sm_90a' else {})).section
    whole = dataclasses.replace(section, tile=dataclasses.replace(
        section.tile, chunk=0, cslots=0))
    assert eg.chunked_input(whole) is None
    i = eg.chunked_input(section)
    assert eg.chunk_floats(section.tile, 9, 4) == 292
    assert eg.shared_bytes(section, 14) - eg.shared_bytes(whole, 14) == (
        4 * 14 * (2 * 292 - section.ring * i.per_element) + 2 * 2 * 8)


@pytest.mark.parametrize('arch,consumers', [('sm_90a', 8), ('sm_100a', 8)])
def test_the_chunk_ring_s_text(arch, consumers):
    """o8: I's ring of two slots, full counting the producer's arrival,
    empty a consumer warp's each -- wgmma's two warpgroups' eight, tcgen05's
    two bands' eight; a chunk's copies a column of 32 rows of every
    element, 16128 bytes announced, the last chunk's 20 rows 10080; the
    input ring no bulk copy, the star matrices its alone, and its slot
    given back before the first chunk is waited for -- the star numbers in
    registers by then.  Each element's lane's copies, asked for on tcgen05,
    where `auto` takes the elected lane's (`test_the_input_issue_text`)."""
    src = _kernel(8, arch, **({'matrix_input_chunks': 32}
                              if arch == 'sm_90a'
                              else {'matrix_input_issue': 'lane'})
                  ).get_kernel()
    assert 'mbarrierInit(&ik_ring[r], 1)' in src
    assert f'mbarrierInit(&ik_ring[2 + r], {consumers})' in src
    copies = re.findall(r'bulkCopyOn\(&ik_ring\[\w+\], [^,]+, [^,]+, '
                        r'(\d+), ', src)
    assert sorted(set(copies)) == ['128', '80'] and len(copies) == 3 * 9
    assert re.findall(r'mbarrierExpect\(&ik_ring\[\w+\], (\d+)u', src) == [
        '16128', '16128', '10080']
    assert 'bulkCopyOn(&me_ring' not in src
    assert src.index('mbarrierArrive(&me_ring[') < \
        src.index('mbarrierWait(&ik_ring[')


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_i_in_chunks_computes_what_i_whole_does_on_the_oracle(arch, groups):
    """o4's ten rows of I in chunks of eight -- two, the second two rows, a
    copy of four -- over two trips: each chunk's slot taken by its first
    block and given back behind its last, by every consumer warp, and the
    input ring's slot back once the star numbers are read; bit for bit
    what I whole gives, both against NumPy, without a race."""
    _, whole = _on_the_oracle(arch, 4, 17, matrix_groups=groups,
                              matrix_input_chunks='whole')
    gen, got = _on_the_oracle(arch, 4, 17, matrix_groups=groups,
                              matrix_input_chunks=8)
    assert gen.built._element_group.section.tile.chunk == 8
    assert (got == whole).all()


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_chunks_of_two_blocks_on_the_oracle(arch, groups):
    """o6's 35 rows of I in chunks of sixteen, two blocks of K a chunk --
    as the default's 32 rows take four: a chunk's slot taken at its first
    block and given back behind its second, the group loop's rounds and
    gives off its tables by the chunk, not the block -- over three trips,
    the chunks' ring of two slots taken again; bit for bit what I whole
    gives, both against NumPy, without a race."""
    _, whole = _on_the_oracle(arch, 6, 31, matrix_groups=groups,
                              matrix_input_chunks='whole')
    gen, got = _on_the_oracle(arch, 6, 31, matrix_groups=groups,
                              matrix_input_chunks=16)
    assert gen.built._element_group.section.tile.chunk == 16
    assert (got == whole).all()


@pytest.mark.oracle
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_each_pass_s_chunks_on_the_oracle(groups):
    """wgmma's passes over N with I in chunks: o4's 24 rows of N in three
    passes, each streaming its blocks' chunks of eight rows again -- a pass
    whose blocks read one chunk one round -- over two trips, bit for bit
    what I whole gives."""
    _, whole = _on_the_oracle('sm_90a', 4, 17, matrix_groups=groups,
                              matrix_passes=3, matrix_input_chunks='whole')
    gen, got = _on_the_oracle('sm_90a', 4, 17, matrix_groups=groups,
                              matrix_passes=3, matrix_input_chunks=8)
    section = gen.built._element_group.section
    (step,) = [s for s in section.steps if s.lowering == 'wgmma']
    assert section.tile.passes == 3
    assert len(eg.tile_input_rounds(section, step)) > 2
    assert (got == whole).all()


@pytest.mark.oracle
@pytest.mark.parametrize('bands', [2, 3])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_every_band_gives_every_chunk_back_on_the_oracle(monkeypatch, bands,
                                                         groups):
    """tcgen05's bands over o6's five blocks with I in chunks of eight, a
    block a chunk -- each chunk one band's to read, every band's to take
    and give back -- over three trips, the input ring at one slot, its
    slot back at once: bit for bit what I whole gives."""
    monkeypatch.setattr(every, 'PRODUCER_SLOTS', ())
    _, whole = _on_the_oracle('sm_100a', 6, 31, matrix_groups=groups,
                              matrix_bands=bands,
                              matrix_input_chunks='whole')
    gen, got = _on_the_oracle('sm_100a', 6, 31, matrix_groups=groups,
                              matrix_bands=bands, matrix_input_chunks=8)
    section = gen.built._element_group.section
    assert (section.tile.chunk, section.tile.bands, section.ring) == (
        8, bands, 1)
    assert (got == whole).all()


@pytest.mark.oracle
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_star_slot_back_at_once_on_the_oracle(monkeypatch, groups):
    """wgmma with the input ring at one slot and I in chunks: the next
    trip's star matrices staged as soon as every consumer warp has read
    this trip's, under its blocks -- over three trips, bit for bit what I
    whole gives."""
    monkeypatch.setattr(every, 'PRODUCER_SLOTS', ())
    _, whole = _on_the_oracle('sm_90a', 4, 31, matrix_groups=groups,
                              matrix_input_chunks='whole')
    gen, got = _on_the_oracle('sm_90a', 4, 31, matrix_groups=groups,
                              matrix_input_chunks=8)
    assert gen.built._element_group.section.ring == 1
    assert (got == whole).all()


# -- A's slots, each band's own ------------------------------------------------- #

def _a_slots(src):
    """The slots of a kernel's ring of A in tensor memory: its mbarriers set
    up, a full side of a band's 128 threads each."""
    (count,) = re.findall(r'for \(int r = 0; r < (\d+); \+\+r\) \{\s*'
                          r'tensorforge::mbarrierInit\(&ta\d+_ring\[r\], 128\)',
                          src)
    return int(count)


@pytest.mark.parametrize('bands,slots', [(3, 3), (2, 4), (1, 4), (4, 4)])
def test_the_star_bands_own_their_slots_of_a(bands, slots):
    """tcgen05's tile at o8: A's ring in tensor memory as many slots as its
    bands own alike -- three of the four at three bands -- so that block
    `j`'s slot `j % slots` is band `j % bands`'s and every round of a slot
    one band's.  Without it a band asks for a slot's round two phases
    ahead of the slot's empty side, which a wait on the parity passes: the
    hardware race of GB200's J2 (three bands, the default then, wrong and
    hung where two bands were right)."""
    src = _kernel(8, 'sm_100a', matrix_bands=bands).get_kernel()
    assert _a_slots(src) == slots


@pytest.mark.parametrize('blocks', [5, 11])
def test_the_ring_model_sees_the_tile_s_race(blocks):
    """The protocol model of A's ring (`ring_model`), each warp its own
    agent under seeded random schedules, the bands never meeting -- the
    tile's star bands run a trip ahead of each other on two input slots:
    three bands on four slots hand the products another block's A, on
    three slots never; nor two bands on four.  At o6's five blocks and
    o8's eleven."""
    import ring_model
    assert ring_model.violations(3, 4, blocks, sync='none') > 0
    assert ring_model.violations(3, 3, blocks, sync='none') == 0
    assert ring_model.violations(2, 4, blocks, sync='none') == 0


# -- the bulk epilogue on wgmma ------------------------------------------------------ #

@pytest.mark.parametrize('order', [8, 12])
def test_wgmma_s_bulk_epilogue_plan(order):
    """`matrix_output` `bulk` on wgmma's tile: a row of D -- an element's
    column of the output -- a bulk reduction, a pass's rows of it out to
    sixteen bytes, staged in the warpgroup's slots of A, free behind the
    pass's last wait: no shared memory past what `red` takes.  o8: rows 0
    to 120, 124 floats apart (an odd number of sixteen bytes), eight rows a
    warp a round; o12's two passes each its own rows."""
    red = _group(order)
    group = _group(order, matrix_output='bulk')
    section = group.section
    (step,) = [s for s in section.steps if s.lowering == 'wgmma']
    assert step.output == 'bulk'
    assert group.shared_bytes == red.shared_bytes
    assert eg.output_volume(section, group.elements) == 0
    geometry = [eg.wgmma_bulk_geometry(section, step, lo, hi)
                for lo, hi in eg.tile_pass_bounds(section, step)]
    assert geometry == ([(0, 120, 124, 8)] if order == 8 else
                        [(0, 188, 188, 8), (184, 364, 180, 8)])


def test_wgmma_s_bulk_epilogue_text():
    """o8: a bulk reduction a round of a warp's rows -- two tiles, the
    rows' two halves of eight, one round each -- no reduction a cell; each
    round fenced for the async proxy behind the rows' stores, and the
    warpgroup meeting behind the last before the next blocks of A."""
    src = _kernel(8, matrix_output='bulk').get_kernel()
    assert src.count('tensorforge::bulkReduceAdd') == 2 * 2
    assert 'red.global.add.f32' not in src
    lines = src.splitlines()

    def at(text):
        return [k for k, line in enumerate(lines) if text in line]
    stores = [k for k in at('_astar') if '] = ' in lines[k]]
    for reduce in at('tensorforge::bulkReduceAdd('):
        # The round's stores, then the fence, then the reduction: the
        # async proxy reads the slots only behind a fence of them.
        store = max(k for k in stores if k < reduce)
        fences = [k for k in at('fenceProxyAsync') if store < k < reduce]
        assert fences, (store, reduce)
    red = _kernel(8).get_kernel()
    assert 'tensorforge::bulkReduceAdd' not in red
    assert 'red.global.add.f32' in red


@pytest.mark.oracle
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
@pytest.mark.parametrize('count,passes', [(17, 1), (31, 1), (17, 3)])
def test_wgmma_s_bulk_epilogue_on_the_oracle(groups, count, passes):
    """D by bulk reductions a row on wgmma's tile against a reduction a cell
    over o4's elements -- two and three trips, the last's elements past the
    batch masked, and in three passes over N -- bit for bit, both against
    NumPy, without a race: the slots of A staged and read again behind the
    reductions' reads."""
    options = dict(matrix_groups=groups)
    if passes > 1:
        options['matrix_passes'] = passes
    _, red = _on_the_oracle('sm_90a', 4, count, **options)
    gen, bulk = _on_the_oracle('sm_90a', 4, count, matrix_output='bulk',
                               **options)
    (step,) = [s for s in gen.built._element_group.section.steps
               if s.lowering == 'wgmma']
    assert step.output == 'bulk'
    assert (bulk == red).all()


@pytest.mark.oracle
@pytest.mark.parametrize('rows', [1, 2, 4])
def test_wgmma_s_bulk_epilogue_in_rounds_on_the_oracle(monkeypatch, rows):
    """A warp's rows of D staged `rows` at a time, as where A's slots hold
    no more -- past the orders the volume reaches, so forced here
    (`wgmma_bulk_geometry`): each round's quads alone staging, at their
    place in the round, the slots handed on by the warp's barrier -- bit for
    bit what a reduction a cell gives over two trips, against NumPy without
    a race, a reduction a round of each half."""
    geometry = eg.wgmma_bulk_geometry

    def fewer(section, step, plo, phi):
        lo, hi, stride, _ = geometry(section, step, plo, phi)
        return lo, hi, stride, rows
    _, red = _on_the_oracle('sm_90a', 4, 17, matrix_groups='loop')
    monkeypatch.setattr(every, 'wgmma_bulk_geometry', fewer)
    gen, bulk = _on_the_oracle('sm_90a', 4, 17, matrix_output='bulk',
                               matrix_groups='loop')
    assert gen.get_kernel().count('tensorforge::bulkReduceAdd(') == (
        2 * 2 * (8 // rows))
    assert (bulk == red).all()


# -- the mma warp's issue (H3e) ------------------------------------------------ #

def test_the_issue_options_parse():
    from tensorforge.common.options import (parse_matrix_issue,
                                            parse_matrix_slots,
                                            parse_tile_tables, registry)
    assert registry()['matrix_issue'].default == 'auto'
    assert registry()['tile_tables'].default == 'auto'
    assert registry()['matrix_slots'].default == 'round'
    assert [parse_matrix_slots(t) for t in ('round', 'TRIP')] == [
        'round', 'trip']
    with pytest.raises(ValueError):
        parse_matrix_slots('block')
    from tensorforge.common.options import (parse_matrix_handoffs,
                                            parse_matrix_wait)
    assert registry()['matrix_handoffs'].default == 'two'
    assert registry()['matrix_wait'].default == 'try'
    assert [parse_matrix_handoffs(t) for t in ('two', 'One')] == [
        'two', 'one']
    assert [parse_matrix_wait(t) for t in ('try', 'Suspend', 'test')] == [
        'try', 'suspend', 'test']
    for parse, text in ((parse_matrix_handoffs, 'three'),
                        (parse_matrix_wait, 'spin')):
        with pytest.raises(ValueError):
            parse(text)
    assert [parse_matrix_issue(t) for t in ('thread', 'ELECT', 'auto')] == [
        'thread', 'elect', 'auto']
    assert [parse_tile_tables(t) for t in ('device', 'Constant', 'auto')] == [
        'device', 'constant', 'auto']
    with pytest.raises(ValueError):
        parse_matrix_issue('warp')
    with pytest.raises(ValueError):
        parse_tile_tables('shared')


@pytest.mark.parametrize('order', [4, 8, 12])
def test_the_issue_the_options_ask_for(order):
    """`elect` on tcgen05's tile, as the options leave it too (`auto`);
    `thread` where they ask for it; on wgmma, whose products are the
    warpgroup's, declined, as its comment says."""
    assert _group(order, 'sm_100a').section.tile.issue == 'elect'
    assert _group(order, 'sm_100a',
                  matrix_issue='thread').section.tile.issue == 'thread'
    assert _group(order, 'sm_100a',
                  matrix_issue='elect').section.tile.issue == 'elect'
    wgmma = _group(order, 'sm_90a', matrix_issue='elect')
    assert wgmma.section.tile.issue == 'thread'
    notes = eg.tile_notes(wgmma, me._context(
        'sm_90a', 's', multi_element='force',
        **{**HIGH, 'matrix_issue': 'elect'}))
    assert ('matrix_issue=elect declined: wgmma\'s products are the '
            'warpgroup\'s') in notes


def test_the_tables_the_options_ask_for():
    """`constant` on tcgen05's group loop, as the options leave it too
    (`auto`); `device` where they ask for it, where the blocks are written
    out, which read no table, and on wgmma -- declined there in its
    comment."""
    assert _group(8, 'sm_100a').section.tile.tables == 'constant'
    assert _group(8, 'sm_100a',
                  tile_tables='device').section.tile.tables == 'device'
    asked = {'tile_tables': 'constant'}
    assert _group(8, 'sm_100a', **asked).section.tile.tables == 'constant'
    assert _group(8, 'sm_100a', matrix_groups='unrolled',
                  **asked).section.tile.tables == 'device'
    wgmma = _group(8, 'sm_90a', matrix_groups='loop', **asked)
    assert wgmma.section.tile.tables == 'device'
    notes = eg.tile_notes(wgmma, me._context(
        'sm_90a', 's', multi_element='force',
        **{**HIGH, 'matrix_groups': 'loop', **asked}))
    assert ('tile_tables=constant declined: tcgen05\'s group loop\'s '
            'alone') in notes


def test_the_loop_s_tables_in_constant_memory():
    """`constant`: the group loop's first columns and widths in constant
    memory under names of their own -- a kernel of the file reading the
    same numbers from global memory names its own tables -- the comment
    saying so; `device`, in global memory."""
    plain = _kernel(8, 'sm_100a', tile_tables='device').get_kernel()
    src = _kernel(8, 'sm_100a', tile_tables='constant').get_kernel()
    assert re.search(r'^__device__ const int32_t tf_tl_\w+\[11\]', plain,
                     re.M)
    assert not re.search(r'__constant__', plain)
    for prefix in ('tlc', 'tnc'):
        assert len(re.findall(rf'^__constant__ const int32_t tf_{prefix}_\w+'
                              rf'\[11\] = ', src, re.M)) == 1
        assert re.search(rf'\(?tf_{prefix}_\w+\[v\d+_g\]', src)
    assert not re.search(r'\btf_t[ln]_', src)
    assert 'one loop, a dispatch on their width, its tables in constant ' \
           'memory' in src


@pytest.mark.parametrize('order,bands,depth', [(4, 2, 4), (8, 2, 4),
                                               (8, 3, 12), (12, 2, 2)])
def test_the_slots_the_options_ask_for(order, bands, depth):
    """`trip` on tcgen05's tile, the group loop written out a slot of both
    rings at a time -- their slots' least common multiple, A's three of
    three bands against B's four twelve, o12's two of each two; on wgmma,
    whose passes walk B's
    chunks again, `round`, declined in its comment; `round` as the options
    leave it."""
    assert _group(order, 'sm_100a').section.tile.slots == 'round'
    group = _group(order, 'sm_100a', matrix_slots='trip', matrix_bands=bands)
    assert group.section.tile.slots == 'trip'
    assert eg.tile_depth(group.section) == depth
    assert eg.tile_depth(_group(order, 'sm_100a').section) == 1
    wgmma = _group(order, 'sm_90a', matrix_slots='trip')
    assert wgmma.section.tile.slots == 'round'
    notes = eg.tile_notes(wgmma, me._context(
        'sm_90a', 's', multi_element='force',
        **{**HIGH, 'matrix_slots': 'trip'}))
    assert ('matrix_slots=trip declined: wgmma\'s passes walk B\'s chunks '
            'again') in notes


def test_the_ring_model_numbers_b_s_ring_by_the_trip():
    """The protocol model of B's ring (`ring_model.operator_violations`),
    the operator warp and the issuing thread each an agent: numbered by the
    trip as by its rounds over the trips, at o4's two blocks, o6's five and
    o8's eleven on four slots, it hands every chunk over -- and where the
    two sides number it differently, never."""
    import ring_model
    for blocks in (2, 5, 11):
        for numbering in ring_model.NUMBERINGS:
            assert ring_model.operator_violations(4, blocks,
                                                  numbering=numbering) == 0
        assert ring_model.operator_violations(
            4, blocks, numbering=('round', 'trip')) > 0


@pytest.mark.parametrize('order,bands', [(4, 2), (8, 2), (8, 3), (12, 2)])
def test_the_handoffs_the_options_ask_for(order, bands):
    """`one` on tcgen05's tile: the rings numbered by the trip and B's of
    A's slots -- three at three bands, two at o12 --, the group loop a slot
    of them a body; `matrix_wait` as asked there; on wgmma, whose
    warpgroups each fill their own A, `two` and `try`, declined in its
    comment; as the options leave them, `two` and `try`."""
    tile = _group(order, 'sm_100a').section.tile
    assert (tile.handoffs, tile.wait) == ('two', 'try')
    group = _group(order, 'sm_100a', matrix_handoffs='one',
                   matrix_wait='suspend', matrix_bands=bands)
    tile = group.section.tile
    assert (tile.handoffs, tile.slots, tile.wait) == ('one', 'trip',
                                                      'suspend')
    assert group.section.ring_slots == tile.aslots
    assert eg.tile_depth(group.section) == tile.aslots
    asked = {'matrix_handoffs': 'one', 'matrix_wait': 'test'}
    wgmma = _group(order, 'sm_90a', **asked)
    assert (wgmma.section.tile.handoffs, wgmma.section.tile.wait) == (
        'two', 'try')
    notes = eg.tile_notes(wgmma, me._context(
        'sm_90a', 's', multi_element='force', **{**HIGH, **asked}))
    assert ('matrix_handoffs=one declined: wgmma\'s warpgroups each fill '
            'their own A') in notes
    assert 'matrix_wait=test declined: tcgen05\'s mma warp\'s alone' in notes


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_one_ring_for_a_and_b_text(groups):
    """`one` at o8: no ring of A's own -- B's ring its slots, its full
    barrier set up for the band's 128 threads and the operator warp's
    arrival, its empty one for the products' one commit; the issuing
    thread's one wait and one commit a block, onto that ring; the star
    bands' waits and arrivals on it; the comment says so."""
    src = _kernel(8, 'sm_100a', matrix_groups=groups,
                  matrix_handoffs='one').get_kernel()
    assert 'ta3_ring' not in src
    assert re.search(r'mbarrierInit\(&bk3_ring\[r\], 129\)', src)
    assert re.search(r'mbarrierInit\(&bk3_ring\[4 \+ r\], 1\)', src)
    waits = re.findall(r'mbarrierWait\(&bk3_ring\[(?!4 \+)', src)
    commits = re.findall(r'tcgen05CommitOn\(&bk3_ring\[', src)
    if groups == 'loop':
        # Four bodies a trip of the loop, a wait and a commit each.
        assert (len(waits), len(commits)) == (4, 4)
    else:
        assert (len(waits), len(commits)) == (11, 11)
    assert re.search(r'mbarrierArrive\(&bk3_ring\[', src)
    assert ('A\'s ring and B\'s one, block j its slot j modulo the slots '
            'every trip, a wait and a commit a block') in src


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_one_ring_hands_over_between_its_roles(groups):
    """`one` at o6: B's ring the one ring -- its description naming the
    star bands and the operator warp its producers, each acquiring and
    publishing its slots, the operator warp's bulk copies into them, the
    mma warp taking them and committing them back -- no ring of A's own,
    and every pass's `verify` clean (`rings.refusal`: no act of the ring
    out of its roles)."""
    bodies = tro._bodies(order=6, arch='sm_100a', matrix_tile='high',
                         matrix_groups=groups, matrix_handoffs='one')
    found = []
    for body in bodies:
        found += [d for d in verify(body, strict=False)
                  if "slot's" in d or 'role' in d or 'chain' in d]
    assert not found, found[:3]
    uses = tro._uses(bodies)
    assert not [name for name in uses if name.startswith('ta')]
    (ring,) = [u for name, u in uses.items() if name.startswith('bk')]
    assert ring.spec.producers == ('star', 'operator')
    assert ring.spec.consumers == ('mma',)
    assert set(ring.roles('acquire')) == set(ring.roles('publish')) == {
        'star', 'operator'}
    assert ring.roles('copy') == ('operator',)
    assert ring.roles('take') == ring.roles('release') == ('mma',)


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_one_ring_s_wait_makes_b_s_slot_visible(monkeypatch, groups):
    """`one` at o8: the issuing thread's one wait a block, on B's ring,
    declares B's slot written behind it (`IRBuilder.ring_take`'s `writes`)
    as B's own wait does with two rings -- so that no read of B moves
    ahead of it."""
    from tensorforge.backend.pir.build import IRBuilder
    take = IRBuilder.ring_take
    taken = {}

    def recorded(self, ring, slot, parity, *, writes=(), **kwargs):
        taken.setdefault(ring.name, set()).add(
            tuple(sorted(x.hint for x in writes)))
        return take(self, ring, slot, parity, writes=writes, **kwargs)
    monkeypatch.setattr(IRBuilder, 'ring_take', recorded)
    seen = {}
    for handoffs in ('two', 'one'):
        taken.clear()
        _kernel(8, 'sm_100a', matrix_groups=groups,
                matrix_handoffs=handoffs).get_kernel()
        seen[handoffs] = dict(taken)
    assert 'ta3' in seen['two'] and 'ta3' not in seen['one']
    (written,) = seen['two']['bk3']
    assert written and seen['one']['bk3'] == {written}


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
@pytest.mark.parametrize('handoffs', ['two', 'one'])
def test_the_wait_forms_text(groups, handoffs):
    """`suspend` and `test` at o8, the mma warp's waits alone: A's slot's
    and B's -- or the one ring's -- a block, the group loop one body a trip
    of it by the rounds, four by the trip, and D's slot back; each other
    wait of the kernel `try_wait` again; the comment says so."""
    options = dict(matrix_groups=groups, matrix_handoffs=handoffs)
    plain = _kernel(8, 'sm_100a', **options).get_kernel().count(
        'mbarrierWait(')
    bodies = {'loop': 1 if handoffs == 'two' else 4, 'unrolled': 11}[groups]
    for form, name in (('suspend', 'mbarrierWaitSuspend'),
                       ('test', 'mbarrierWaitTest')):
        text = _kernel(8, 'sm_100a', matrix_wait=form,
                       **options).get_kernel()
        mma = text.count(f'tensorforge::{name}(')
        assert mma == bodies * (2 if handoffs == 'two' else 1) + 1
        assert text.count('mbarrierWait(') == plain - mma
        assert ('waiting by try_wait with a suspend-time hint'
                if form == 'suspend' else 'waiting by test_wait in a spin') \
            in text


def test_a_ring_s_wait_by_a_form_of_its_own():
    """A ring's wait in a form of `engines.RING_WAIT_FORMS` carries it to
    the lowering (`engines.ring_wait`), none by default; any other form
    refused, as the options' parse refuses it."""
    from tensorforge.backend.pir import engines
    from tensorforge.backend.pir.build import IRBuilder
    from tensorforge.backend.pir.core import IRError
    from tensorforge.common.context import Context
    b = IRBuilder(fptype=Datatype.F32, arena='shrMem', context=Context(
        arch='sm_100a', backend='cuda', fp_type=Datatype.F32))
    ring = b.mbarrier_ring('pc', 2, full=1, empty=1,
                           leader='threadIdx.x == 0')
    assert [b.ring_take(ring, 0, 0, form=form).attr('form')
            for form in (None, 'suspend', 'test')] == [None, 'suspend',
                                                       'test']
    assert b.ring_acquire(ring, 0, 0, form='test').attr('form') == 'test'
    with pytest.raises(IRError):
        b.ring_take(ring, 0, 0, form='spin')


def test_the_ring_model_shares_a_s_ring_and_b_s():
    """The protocol model of A's ring and B's as one (`ring_model.
    shared_violations`) -- a slot's full barrier the band's 128 threads and
    the operator warp's arrival with B's bytes, its empty one the products'
    one commit, which both producers wait for -- hands every block over
    wherever A's ring alone does, the bands owning their slots (two bands
    on two or four, three on three, one on four), and races where it does:
    three bands on four slots, two on three.  At o6's five blocks and o8's
    eleven, the bands never meeting."""
    import ring_model
    for blocks in (5, 11):
        for bands, slots in ((1, 4), (2, 4), (2, 2), (3, 3)):
            assert ring_model.shared_violations(bands, slots, blocks) == 0
        for bands, slots in ((3, 4), (2, 3)):
            assert ring_model.shared_violations(bands, slots, blocks) > 0
            assert ring_model.violations(bands, slots, blocks,
                                         sync='none') > 0


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_slots_by_the_trip_text(groups):
    """`trip` at o8: the issuing thread's every wait and commit of A's and
    B's rings at a slot that is a number -- the group loop four bodies a
    trip of it, the last one's past the eleventh block guarded -- and B's
    producer alike, its waits, copies and bytes; the comment says so.  (A's
    producers, the star bands, take their slots by their band.)"""
    src = _kernel(8, 'sm_100a', matrix_groups=groups,
                  matrix_slots='trip').get_kernel()
    number = r'(?:4 \+ \()?\d+(?:_i32)?\)?'
    taken = (re.findall(r'mbarrierWait\(&ta3_ring\[(?!4 \+)([^]]*)\]', src)
             + re.findall(r'tcgen05CommitOn\(&ta3_ring\[([^]]*)\]', src)
             + re.findall(r'(?:mbarrierWait|tcgen05CommitOn|bulkCopyOn|'
                          r'mbarrierExpect)\(&bk3_ring\[([^]]*)\]', src))
    assert taken and all(re.fullmatch(number, x) for x in taken), taken
    if groups == 'loop':
        assert re.search(r'for \(int32_t (v\d+_g) = 0; \1 < 11; \1 \+= 4\)',
                         src)
        assert len(re.findall(r'if \(v\d+_g < 11\)', src)) == 1
        assert 'its body 4 times, a slot of the rings\' each' in src
    assert ('fills B\'s ring, block j its slot j modulo the slots every '
            'trip, as A\'s') in src


def _region(src: str, head: int) -> str:
    """The text of the braces opened at `src[head]`, string literals
    skipped (the asm templates hold braces of their own)."""
    depth, j = 0, head
    while True:
        c = src[j]
        if c == '"':
            j += 1
            while src[j] != '"':
                j += 2 if src[j] == '\\' else 1
        elif c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return src[head:j + 1]
        j += 1


@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_elect_issue_text(groups):
    """`elect`: the mma warp's lanes elect one at the role's head -- the
    kernel's one elect -- and the trip in one branch on it: D's slot, every
    block's waits, products and commits, B's releases and D's commit, each
    under that lane's predicate; the comment says so.  With the first
    lane's asked for, no elect -- the input warp's copies each element's
    lane's, asked for, where `auto` elects one of its lanes as well
    (`tile_input_issue`)."""
    assert 'electOne' not in _kernel(8, 'sm_100a', matrix_groups=groups,
                                     matrix_issue='thread',
                                     matrix_input_issue='lane').get_kernel()
    src = _kernel(8, 'sm_100a', matrix_groups=groups, matrix_issue='elect',
                  matrix_input_issue='lane').get_kernel()
    assert src.count('tensorforge::electOne()') == 1
    head = re.search(r'bool (v\d+_elect) = tensorforge::electOne\(\);\s*'
                     r'if \(\1\) \{', src)
    assert head is not None
    elect = head.group(1)
    branch = _region(src, head.end() - 1)
    products = src.count('tcgen05.mma.cta_group')
    assert products and branch.count('tcgen05.mma.cta_group') == products
    assert branch.count(f'"r"(static_cast<uint32_t>({elect}))') == products
    commits = re.findall(r'tensorforge::tcgen05CommitOn\(&\w+\[[^]]*\], '
                         r'(\w+)\)', src)
    assert commits and set(commits) == {elect}
    assert len(re.findall(r'tensorforge::tcgen05CommitOn\(', branch)) == len(
        commits)
    assert re.search(rf'if \({elect}\) \{{\s*tensorforge::mbarrierWait\('
                     rf'&td_ring', branch)
    assert ('warp 14 issues -- the lane elect.sync picks, the trip in one '
            'branch of its own') in ''.join(
        l for l in src.splitlines() if l.strip().startswith('// tile:'))


def test_the_oracle_elects_a_converged_warp_s_lowest_lane():
    """`tensorforge::electOne()` on the oracle: true in the lowest lane of
    each warp the run brings to it whole; a warp short of a lane there --
    which the full mask does not allow -- an `Abort`."""
    from tensorforge.reference import kernel_eval as ke
    lanes = []
    for t in range(64):
        lane = ke.Interp(ke.Slot(), {})
        lane.lane = t
        lanes.append(lane)
    run = ke.Lockstep(lanes)
    run.current, run.wave_cache = lanes, {}
    assert [it.lane for it in lanes
            if it.ev('tensorforge::electOne()')] == [0, 32]
    run.current, run.wave_cache = lanes[32:], {}
    assert [it.lane for it in lanes[32:]
            if it.ev('tensorforge::electOne()')] == [32]
    run.current, run.wave_cache = lanes[1:32], {}
    with pytest.raises(ke.Abort, match='elect.sync in 31 lanes of warp 0'):
        lanes[1].ev('tensorforge::electOne()')


@pytest.mark.oracle
@pytest.mark.parametrize('order,groups,tables', [
    (4, 'loop', 'device'), (4, 'unrolled', 'device'), (6, 'loop', 'device'),
    (6, 'unrolled', 'device'), (6, 'loop', 'constant')])
def test_the_elect_issue_on_the_oracle(order, groups, tables):
    """`elect` over three trips, o4's two blocks and o6's five, the loop and
    written out, and the loop's tables in constant memory: against NumPy
    without a race, and bit for bit what the first lane's issue gives --
    the lane elect.sync picks is the warp's lowest, which the oracle checks
    is all there."""
    _, thread = _on_the_oracle('sm_100a', order, 31, matrix_groups=groups)
    _, elect = _on_the_oracle('sm_100a', order, 31, matrix_groups=groups,
                              matrix_issue='elect', tile_tables=tables)
    assert (elect == thread).all()


@pytest.mark.oracle
def test_the_elect_issue_over_o8_s_blocks_on_the_oracle():
    """`elect` at o8, its eleven blocks over two trips of the group loop,
    against NumPy without a race."""
    gen, _ = _on_the_oracle('sm_100a', 8, 17, matrix_issue='elect')
    assert gen.built._element_group.section.tile.issue == 'elect'


@pytest.mark.oracle
@pytest.mark.parametrize('order,groups,options', [
    (4, 'loop', {}), (4, 'unrolled', {}), (6, 'loop', {}),
    (6, 'unrolled', {}), (6, 'loop', {'matrix_bands': 3}),
    (6, 'loop', {'matrix_issue': 'elect', 'tile_tables': 'constant'})])
def test_the_slots_by_the_trip_on_the_oracle(order, groups, options):
    """`trip` over three trips, o4's two blocks and o6's five, the loop --
    four bodies a trip of it, twelve at three bands -- and written out,
    with the elected lane's issue and the tables in constant memory too:
    against NumPy without a race, and bit for bit what B's rounds over the
    trips give."""
    _, rounds = _on_the_oracle('sm_100a', order, 31, matrix_groups=groups,
                               **{k: v for k, v in options.items()
                                  if k == 'matrix_bands'})
    _, trip = _on_the_oracle('sm_100a', order, 31, matrix_groups=groups,
                             matrix_slots='trip', **options)
    assert (trip == rounds).all()


@pytest.mark.oracle
@pytest.mark.parametrize('order,groups,options', [
    (4, 'loop', {}), (4, 'unrolled', {}), (6, 'loop', {}),
    (6, 'unrolled', {'matrix_wait': 'test'}),
    (6, 'loop', {'matrix_bands': 3, 'matrix_wait': 'suspend'}),
    (6, 'loop', {'matrix_issue': 'elect', 'tile_tables': 'constant'})])
def test_one_ring_for_a_and_b_on_the_oracle(order, groups, options):
    """`one` over three trips, o4's two blocks and o6's five, the loop and
    written out, three bands, the wait forms, and the elected lane's issue
    with the tables in constant memory: against NumPy without a race --
    the oracle's barriers count the band's arrivals and the operator
    warp's with its bytes alike -- and bit for bit what two rings give."""
    _, two = _on_the_oracle('sm_100a', order, 31, matrix_groups=groups,
                            **{k: v for k, v in options.items()
                               if k == 'matrix_bands'})
    _, one = _on_the_oracle('sm_100a', order, 31, matrix_groups=groups,
                            matrix_handoffs='one', **options)
    assert (one == two).all()


@pytest.mark.oracle
def test_the_slots_by_the_trip_over_o8_s_blocks_on_the_oracle():
    """`trip` at o8 with the elected lane's issue and the tables in
    constant memory: eleven blocks over two trips, the loop's last body
    past them guarded, against NumPy without a race."""
    gen, _ = _on_the_oracle('sm_100a', 8, 17, matrix_issue='elect',
                            tile_tables='constant', matrix_slots='trip')
    assert gen.built._element_group.section.tile.slots == 'trip'


# -- I's supply: the input warp's copies ----------------------------------------- #

def test_the_input_issue_option_parses():
    from tensorforge.common.options import (parse_matrix_input_ahead,
                                            parse_matrix_input_issue,
                                            registry)
    assert registry()['matrix_input_issue'].default == 'auto'
    assert registry()['matrix_input_ahead'].default == 'off'
    assert [parse_matrix_input_issue(t) for t in ('Auto', 'lane', 'Elect')] \
        == ['auto', 'lane', 'elect']
    assert [parse_matrix_input_ahead(t) for t in ('off', 'L2')] == [
        'off', 'l2']
    for parse, text in ((parse_matrix_input_issue, 'warp'),
                        (parse_matrix_input_ahead, 'l1')):
        with pytest.raises(ValueError):
            parse(text)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_input_issue_the_options_ask_for(arch):
    """`elect` on both engines' tiles -- tcgen05's input warp and wgmma's
    producer copy I alike -- the comment saying so; `lane` as asked; and
    `auto`, as the options leave it, the elected lane where I is whole --
    on tcgen05 at o6, which a GB200 measured faster than each element's
    lane (J5), on wgmma at o6 and o8, which a GH200 measured faster on
    SeisSol's premultiplied fluxes (Vista 1189236) -- and where I streams in
    chunks every lane on tcgen05 (o8; J7), each element's lane on wgmma,
    which a GH200 measured ahead of both with I in chunks (J7)."""
    assert [_group(o, arch).section.tile.inputs for o in (6, 8)] == (
        ['elect', 'lanes'] if arch == 'sm_100a' else ['elect', 'elect'])
    assert _group(8, arch, matrix_input_issue='lane').section.tile.inputs \
        == 'lane'
    group = _group(8, arch, matrix_input_issue='elect')
    assert group.section.tile.inputs == 'elect'
    notes = eg.tile_notes(group, me._context(
        arch, 's', multi_element='force', matrix_input_issue='elect',
        **HIGH))
    assert any('every element\'s bulk copies by the lane elect.sync picks'
               in note for note in notes)


@pytest.mark.parametrize('chunks', [32, 'whole'])
def test_the_input_issue_text(chunks):
    """`elect` at o8 on tcgen05: the input warp elects a lane at the input
    ring's trip and, I in chunks, at its chunks' -- every lane of the warp
    there -- and
    that lane issues every element's bulk copies of I, each under its
    predicate, the elements' pointers loaded by every lane alike, I's
    chunks' again each round: fourteen elements' nine columns a chunk,
    three chunks a trip, where each element's lane issues its own nine
    under its predicate; and the elected lane announces their bytes."""
    lane = _kernel(8, 'sm_100a', matrix_input_chunks=chunks,
                   matrix_input_issue='lane',
                   matrix_issue='thread').get_kernel()
    src = _kernel(8, 'sm_100a', matrix_input_chunks=chunks,
                  matrix_input_issue='elect',
                  matrix_issue='thread').get_kernel()
    picks = re.findall(r'bool (v\d+_ie) = (v\d+_pw) && (v\d+_ie);', src)
    elections = 2 if chunks == 32 else 1
    assert len(picks) == elections
    assert src.count('tensorforge::electOne()') == elections
    issuers = {p[0] for p in picks}
    ring = 'ik_ring' if chunks == 32 else 'me_ring'
    copies = re.findall(r'if \((v\d+_\w+)\) \{\s*tensorforge::bulkCopyOn\(&'
                        + ring + r'\[', src)
    assert copies and set(copies) <= issuers
    assert len(copies) == 14 * 9 * (3 if chunks == 32 else 1)
    per_lane = re.findall(r'if \(v\d+_mine\) \{\s*tensorforge::bulkCopyOn\(&'
                          + ring + r'\[', lane)
    assert len(per_lane) == 9 * (3 if chunks == 32 else 1)
    assert 'electOne' not in lane
    assert re.search(r'mbarrierExpect\(&' + ring + r'\[[^,]*\], \d+u, ('
                     + '|'.join(issuers) + r')\)', src)
    # Every element's pointer through the batch's clamp -- the group's first
    # element where the element is past the batch's end -- none unclamped.
    clamped = re.findall(r'const float \*const eI_\d+ = &m0\[\(batchIdActive'
                         r'0e\d+ \? \w+ : v\d+_batchIdGroup0\)\]', src)
    assert len(clamped) == 14 * (3 if chunks == 32 else 1)
    assert not re.search(r'&m0\[v\d+_e\]', src)
    assert ('every element\'s bulk copies by the lane elect.sync picks'
            in src)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_input_ahead_the_options_ask_for(arch):
    """`l2` on both engines' tiles where the blocks stride over the batch,
    the comment saying so; declined where tcgen05's tiles go by claims, the
    next one no stride on; `off` as the options leave it."""
    assert _group(8, arch).section.tile.ahead == 'off'
    group = _group(8, arch, matrix_input_ahead='l2')
    assert group.section.tile.ahead == 'l2'
    assert any('the next trip\'s I asked of L2 a trip ahead' in note
               for note in eg.tile_notes(group, me._context(
                   arch, 's', multi_element='force',
                   matrix_input_ahead='l2', **HIGH)))
    if arch == 'sm_100a':
        asked = {'matrix_input_ahead': 'l2', 'tile_schedule': 'clc'}
        claimed = _group(8, arch, **asked)
        assert claimed.section.tile.ahead == 'off'
        assert ('matrix_input_ahead=l2 declined: the tiles go by claims, '
                'the next one no stride on') in eg.tile_notes(
                    claimed, me._context(arch, 's', multi_element='force',
                                         **{**HIGH, **asked}))


@pytest.mark.parametrize('chunks', [32, 'whole'])
def test_the_input_ahead_text(chunks):
    """`l2` at o8 on tcgen05: at the trip's head each element's lane loads
    its element of the next trip's group -- the loop's stride on, clamped
    past the batch's end -- its pointer to I, and at the trip's end asks L2
    for its element's nine columns of I a line at a time, three lines of
    84 rows each, under its predicate, behind the trip's last bulk copies
    (the elected lane's, asked); none as the options leave it."""
    off = _kernel(8, 'sm_100a', matrix_input_chunks=chunks,
                  matrix_input_issue='elect').get_kernel()
    src = _kernel(8, 'sm_100a', matrix_input_chunks=chunks,
                  matrix_input_issue='elect',
                  matrix_input_ahead='l2').get_kernel()
    assert 'prefetchL2' not in off
    ahead = re.search(r'size_t (v\d+_gn) = (v\d+_batchIdGroup0) \+ '
                      r'\(gridDim\.x \* 14\);', src)
    assert ahead
    clamp = re.search(r'size_t (v\d+_gn) = \(' + ahead.group(1)
                      + r' < numElements0\) \? ' + ahead.group(1) + r' : '
                      + ahead.group(2) + ';', src)
    assert clamp
    pointer = re.search(r'const float \*const (eI_\d+) = &m0\[\(\w+ \? '
                        r'(v\d+_en) : ' + clamp.group(1) + r'\)\]', src)
    assert pointer
    hints = re.findall(r'if \((v\d+_mine)\) \{\s*tensorforge::prefetchL2'
                       r'\(&' + pointer.group(1) + r'\[(\d+)\]\);', src)
    assert len(hints) == 9 * 3
    assert sorted({int(at) % 128 for _, at in hints}) == [0, 32, 64]
    ring = 'ik_ring' if chunks == 32 else 'me_ring'
    last = max(m.start() for m in re.finditer(
        r'tensorforge::bulkCopyOn\(&' + ring, src))
    assert src.index('tensorforge::prefetchL2') > last
    assert 'the next trip\'s I asked of L2 a trip ahead' in src


@pytest.mark.oracle
@pytest.mark.parametrize('arch,order,options', [
    ('sm_100a', 4, {}), ('sm_100a', 6, {'matrix_input_chunks': 32}),
    ('sm_100a', 6, {'matrix_input_chunks': 'whole'}),
    ('sm_100a', 6, {'matrix_groups': 'unrolled', 'matrix_input_chunks': 32}),
    ('sm_100a', 6, {'matrix_input_ahead': 'l2', 'matrix_input_chunks': 32}),
    ('sm_90a', 4, {}), ('sm_90a', 6, {'matrix_input_chunks': 16}),
    ('sm_90a', 6, {'matrix_input_ahead': 'l2'})])
def test_the_input_issue_on_the_oracle(arch, order, options):
    """The elected lane's copies of I over three trips, both engines, I in
    chunks and whole, the loop and written out, and with the next trip's I
    asked of L2 a trip ahead: against NumPy without a race, and bit for bit
    what each element's lane's copies give, none asked ahead."""
    _, lane = _on_the_oracle(arch, order, 31, matrix_input_issue='lane', **{
        k: v for k, v in options.items() if k != 'matrix_input_ahead'})
    gen, got = _on_the_oracle(arch, order, 31, matrix_input_issue='elect',
                              **options)
    tile = gen.built._element_group.section.tile
    assert (tile.inputs, tile.ahead) == (
        'elect', options.get('matrix_input_ahead', 'off'))
    assert (got == lane).all()


# -- 6xBF16 (`Options.matrix_split`) -------------------------------------------- #

#: The tile in 6xBF16 asked for.
BF16 = {'matrix_split': '6xbf16'}


def test_the_split_option_parses_for_6xbf16():
    """`matrix_split`: `3xtf32` by default -- the tile as before -- `6xbf16`,
    and `auto`, 3xTF32 until measured rows choose (`tile_split`)."""
    from tensorforge.common.options import parse_matrix_split, registry
    assert registry()['matrix_split'].default == '3xtf32'
    assert [parse_matrix_split(t) for t in ('3xTF32', ' 6xbf16', 'AUTO')] == [
        '3xtf32', '6xbf16', 'auto']
    with pytest.raises(ValueError):
        parse_matrix_split('bf16x3')
    assert _group(6).section.tile.split == '3xtf32'
    for arch in ('sm_90a', 'sm_100a'):
        assert _group(6, arch, matrix_split='auto').section.tile.split == \
            '3xtf32'


@pytest.mark.parametrize('old,new', [
    ('bf16x6', '6xbf16'), ('bf16x6/2', '6xbf16/2'),
    ('bf16x6/block', '6xbf16/block'), (' BF16x6/Block', '6xbf16/block')])
def test_the_old_split_spellings_are_refused_naming_the_new(old, new):
    """The 6xBF16 splits' old spellings (`options.MATRIX_SPLIT_RENAMED`),
    whatever their case: refused by the parser and as the options were
    given, the error naming the value that replaced each -- no alias; the
    new spelling taken."""
    from tensorforge.common.options import (MATRIX_SPLIT, MATRIX_SPLIT_RENAMED,
                                            parse_matrix_split)
    assert MATRIX_SPLIT_RENAMED[old.strip().lower()] == new
    assert not set(MATRIX_SPLIT_RENAMED) & set(MATRIX_SPLIT)
    assert set(MATRIX_SPLIT_RENAMED.values()) <= set(MATRIX_SPLIT)
    with pytest.raises(ValueError, match=f'is spelled {new} now'):
        parse_matrix_split(old)
    with pytest.raises(ValueError, match=f'is spelled {new} now'):
        eg.split_asked(me._context('sm_100a', 's', matrix_split=old))
    assert parse_matrix_split(new) == new


def test_a_block_of_6xbf16_is_32_bytes_of_k_a_row():
    """Either split's block of K is 32 bytes a row -- eight TF32 halves,
    sixteen BF16 terms (`SPLIT_ROWS`, `SPLIT_BYTES`) -- `PART_UNITS`
    four-byte words, of shared memory a row of N and of tensor memory's
    columns a row of A; the instruction's K the block's, m64nNk16 and
    m128nNk16 over BF16; mma_sync's whatever the split."""
    assert eg.SPLITS == ('3xtf32', '6xbf16', '6xbf16/2', '6xbf16/block')
    for split in eg.SPLITS:
        assert eg.SPLIT_ROWS[split] * eg.SPLIT_BYTES[split] == 32
    assert 4 * eg.PART_UNITS == 32
    assert eg.SPLIT_PARTS == {'3xtf32': 2, '6xbf16': 3, '6xbf16/2': 3,
                              '6xbf16/block': 3}
    assert eg.SPLIT_ROWS['3xtf32'] == eg.STAR_ROWS
    assert eg.matrix_shape('wgmma', 90, '6xbf16') == (64, 8, 16)
    assert eg.matrix_shape('tcgen05', 100, '6xbf16') == (128, 16, 16)
    assert eg.matrix_shape('wgmma', 90) == (64, 8, 8)
    assert eg.matrix_shape('tcgen05', 100) == (128, 16, 8)
    assert eg.matrix_shape('mma_sync', 90, '6xbf16') == (16, 8, 8)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('order', [4, 6, 8])
def test_the_tile_in_6xbf16(arch, order):
    """`matrix_split=6xbf16`: the tile's split (`TileRows.split`); its
    asynchronous step's B in three parts of BF16 terms (`Stage.form`) --
    two bytes a term, the stage's depth whole blocks of 16 rows of K, its
    core matrices along N 16 bytes a row of K apart, the six products of
    `BF16X6_PLAN`, the largest first -- prepared and streamed a block of
    every product a chunk, I in chunks of whole blocks; no product in TF32
    alone.  On wgmma A's slots every part of every product, 32 bytes of K
    a row of the tile each."""
    group = _group(order, arch, **BF16)
    section = group.section
    tile = section.tile
    assert tile is not None and tile.split == '6xbf16'
    assert eg.split_of(section) == '6xbf16' and eg.block_rows(section) == 16
    (step,) = [s for s in section.steps if s.lowering in eg.ASYNC_LOWERINGS]
    assert step.lowering == ('tcgen05' if arch == 'sm_100a' else 'wgmma')
    for stage in every._step_stages(section, step):
        assert (stage.form, stage.parts, stage.size, stage.k) == (
            '6xbf16', 3, 2, 16)
        assert stage.split and stage.prepared and stage.streamed
        assert stage.depth % 16 == 0 and stage.stride == stage.depth * 16
        assert eg.async_plan(stage) is eg.BF16X6_PLAN
    plan = eg.BF16X6_PLAN
    assert plan.name == '6xbf16' and plan.products[0] == (0, 0)
    assert set(plan.products) == {(0, 0), (0, 1), (1, 0), (0, 2), (1, 1),
                                  (2, 0)}
    chunks = eg.tile_chunks(section, step)
    assert all(rows == 16 for chunk in chunks for _, _, rows, *_ in chunk)
    assert tile.chunk % 16 == 0
    context = me._context(arch, 's', multi_element='force',
                          **{**HIGH, **BF16})
    assert eg.tf32_refusal(section, context) is None
    if arch == 'sm_90a':
        assert eg.star_volume(section, group.elements) == (
            tile.tiles * eg.STAR_SLOTS['wgmma'] * 64 * eg.PART_UNITS * 3
            * len(step.products))


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_i_s_chunks_in_6xbf16_are_whole_blocks(arch):
    """A chunk of I asked for in rows of 8 takes whole blocks of 6xBF16's
    16 rows of K: 8 as 16, 24 as 32, 32 as asked (`tile_plan`)."""
    for asked, taken in ((8, 16), (24, 32), (32, 32)):
        tile = _group(8, arch, matrix_input_chunks=asked, **BF16).section.tile
        assert (tile.split, tile.chunk) == ('6xbf16', taken)


def test_tensor_memory_s_slots_in_6xbf16():
    """A slot of A's ring in 6xBF16 holds every product's three parts, 72
    columns at the volume against 3xTF32's 48 -- two slots of 16 rows of K
    holding what four of 3xTF32's eight do -- so two of D and two of A
    come before one of D and four: D two slots and A four at N 32 and 64,
    two and two at 128 (2 x 128 + 2 x 72 = 400), one and four at 224 (224
    + 4 x 72 = 512), one and two at 368, none past.  o8's tile so, a band
    a slot of A, the products' columns of A three parts of eight a product
    behind D's two slots."""
    assert [eg.tile_dslots(n, 3, parts=3) for n in (32, 64, 128, 224)] == [
        2, 2, 1, 1]
    assert [eg.tile_tmem(n, 3, parts=3)
            for n in (32, 64, 128, 224, 368, 464)] == [
        (2, 4), (2, 4), (2, 2), (1, 4), (1, 2), None]
    from tensorforge.backend.instructions.compute.multi_element import \
        operators
    section = _group(8, 'sm_100a', **BF16).section
    tile = section.tile
    assert (tile.dslots, tile.aslots, tile.bands) == (2, 2, 2)
    (step,) = [s for s in section.steps if s.lowering == 'tcgen05']
    columns, at, _ = operators._tcgen05_columns(section, step)
    assert (columns, at) == (2 * 128 + 2 * 72, (256, 280, 304))
    assert operators.tmem_columns(section) == 512


@pytest.mark.parametrize('order,slots', [(10, (1, 4)), (12, (1, 2))])
def test_the_tile_in_6xbf16_on_tcgen05_at_high_orders(order, slots):
    """o10 and o12 on tcgen05 in 6xBF16: D one slot and A four and two --
    224 + 4 x 72 = 512, 368 + 2 x 72 = 512 (`tile_tmem`) -- and B's ring
    at as many slots as fit, down to one (`operator_slots_tried`)."""
    group = _group(order, 'sm_100a', **BF16)
    tile = group.section.tile
    assert tile is not None and tile.split == '6xbf16'
    assert (tile.dslots, tile.aslots) == slots
    assert group.section.ring_slots >= 1


@pytest.mark.parametrize('arch,sm', [('sm_90a', 90), ('sm_100a', 100)])
def test_the_table_in_6xbf16_holds_each_piece_as_its_descriptors_read_it(
        arch, sm):
    """The prepared table in 6xBF16 (`prepared_table`, `forms.BF16_PACKED`):
    32-bit words (`table_type`, unsigned), a chunk's pieces one after
    another, each its three parts in turn -- the BF16 terms of its rows of
    K by its span's rows of N in the canonical K-major layout of two-byte
    elements over them, core matrices of eight rows of N by eight terms of
    K, on wgmma the span's tiles of N last first, two terms a word, the
    lower K in the low half -- each entry of the operator's window split
    to nearest even, the remainder carried, zero outside it; a chunk's
    words what the ring copies (`chunk_volume`)."""
    from tensorforge.common.matrix import forms
    section, step, chunks = _chunks(6, arch, **BF16)
    assert eg.table_type(section, step) is Datatype.U32
    _, numbers, offsets = eg.prepared_table(section, step, sm)
    assert all(isinstance(v, int) and 0 <= v < 1 << 32 for v in numbers)
    words = np.asarray(numbers, dtype=np.uint64)
    stages = every._step_stages(section, step)
    at = 0
    for chunk in chunks:
        size = 0
        for p, k0, rows, lo, hi in chunk:
            stage = stages[p]
            values = np.asarray(stage.tensor.get_values(), dtype=np.float64)
            (r0, r1), (d0, d1) = stage.window
            width = hi - lo
            part = rows * width // 2
            assert offsets[(p, k0)] == at
            for k in range(rows):
                for n in range(width):
                    place = ((n // 8) * rows * 8 + (k // 8) * 64
                             + (n % 8) * 8 + k % 8)
                    row = stage.n0 + (hi - 8 * (n // 8 + 1) + n % 8
                                      if section.tile.descending else lo + n)
                    col = d0 + k0 + k
                    value = (values[row, col] if r0 <= row < r1 and col < d1
                             else 0.0)
                    terms = forms.BF16_PACKED.encode(np.array([value]))
                    for q in range(3):
                        word = int(words[at + q * part + place // 2])
                        assert (word >> 16 * (place % 2)) & 0xFFFF == int(
                            terms[q][0]), (p, k0, n, k, q)
            at += 3 * part
            size += 3 * part
        assert eg.chunk_volume(section, step, chunk) == size
    assert at == len(numbers)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_kernel_in_6xbf16(arch, groups):
    """o8's text in 6xBF16: A split by `splitFloatBF16x3`, none of it by
    `splitFloatTF32`; the products BF16's -- wgmma m64nNk16 over BF16,
    tcgen05 `kind::f16` -- six a piece where 3xTF32 has three, in the group
    loop once for each width the blocks have, and none over TF32;
    tcgen05's A into tensor memory eight columns a store; B's table of
    unsigned words."""
    section, step, chunks = _chunks(8, arch, matrix_groups=groups, **BF16)
    src = _kernel(8, arch, matrix_groups=groups, **BF16).get_kernel()
    assert 'tensorforge::splitFloatBF16x3(' in src
    assert 'tensorforge::splitFloatTF32(' not in src
    pieces = [hi - lo for chunk in chunks for *_, lo, hi in chunk]
    if arch == 'sm_90a':
        widths = [int(n) for n in re.findall(
            r'wgmma\.mma_async\.sync\.aligned\.m64n(\d+)k16\.f32\.bf16\.bf16',
            src)]
        assert not re.search(r'wgmma\.mma_async\.sync\.aligned\.m64n\d+k8\.',
                             src)
        tiles = section.tile.tiles
        if groups == 'loop':
            assert sorted(widths) == sorted(tiles * 18 * sorted(set(pieces)))
        else:
            assert sorted(widths) == sorted(tiles * 6 * pieces)
    else:
        assert 'tcgen05.mma.cta_group::1.kind::tf32' not in src
        count = src.count('tcgen05.mma.cta_group::1.kind::f16')
        assert count == (3 * 6 if groups == 'loop' else 6 * len(pieces))
        assert 'tcgen05.st.sync.aligned.32x32b.x8' in src
    (name,) = set(re.findall(r'\btf_bk_[0-9a-f]{16}\b', src))
    assert re.search(rf'__device__ __align__\(128\) const uint32_t {name}'
                     rf'\[\d+\] = \{{\d+u, ', src)


def test_the_kernel_says_how_the_tile_splits_in_6xbf16():
    """The kernel's word on the split where the options ask for 6xBF16
    (`split_notes`): the tile's products, in their order, the block, and
    the class `plan.terms.ACCURACY` gives NVIDIA's 6xBF16 -- 3xTF32's,
    `relaxed`; the star step's A in three BF16 terms a block of 16 rows,
    o6's sums on tcgen05 named, a block of 16 rows spilling inline
    (`sums_spill_inline`), on wgmma inline, 13 rows past its 35; and
    without the tile, that the products split in 3xTF32 there, only the
    tile taking another split."""
    src = _kernel(6, 'sm_100a', **BF16).get_kernel()
    lines = [line.strip() for line in src.splitlines()]
    products = ' '.join(f'({i},{j})' for i, j in eg.BF16X6_PLAN.products)
    assert (f'// matrix engine: matrix_split=6xbf16: the tile\'s products in '
            f'6xBF16, A and B in three BF16 terms each, {products} into D, '
            f'a block of 16 rows of K -- the accuracy class relaxed') in lines
    (note,) = [line for line in lines if line.startswith('// star step:')]
    assert 'A\'s three BF16 terms into tensor memory, a block of 16 rows' \
        in note
    assert note.endswith('; its sums named: a block of 16 rows of K, which '
                         'inline spills (`matrix_star_sums` `auto`)')
    (note,) = [line.strip() for line in _kernel(
        6, 'sm_90a', **BF16).get_kernel().splitlines()
        if line.strip().startswith('// star step:')]
    assert note.endswith('; its sums inline: 13 rows of K past the 35 it '
                         'contracts, more than a fifth of them '
                         '(`matrix_star_sums` `auto`)')
    plain = tma._kernel('sm_90a', 'volume', 6, 's', matrix_engine='auto',
                        **BF16).get_kernel()
    assert ('// matrix engine: matrix_split=6xbf16 asked: only the '
            'high-order tile splits so; wgmma here in 3xTF32') in [
        line.strip() for line in plain.splitlines()]


def test_where_the_tile_declines_6xbf16_is_its_word():
    """A section of no F32 has no asynchronous engine: the reason names the
    split the tile would have taken."""
    group = _group(6, 'sm_90a', precision='d')
    for split, word in (('3xtf32', '3xTF32'), ('6xbf16', '6xBF16')):
        context = me._context('sm_90a', 'd', multi_element='force',
                              **{**HIGH, 'matrix_split': split})
        assert eg.tile_refusal(group.section, context) == (
            f'F64 sections have no asynchronous engine (the tile is {word})')


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_tile_in_6xbf16_on_the_oracle(arch):
    """o4 in 6xBF16 over two trips on the oracle, against NumPy and without
    a race: A split into its three BF16 terms by the bands (tcgen05) or the
    consumer warps (wgmma), two to a word into tensor memory or the slots
    of A, B's words read two terms a slot; the group loop bit for bit what
    the blocks written out give -- and neither what 3xTF32 gives, the
    products another split's."""
    gen, loop = _on_the_oracle(arch, 4, 17, matrix_groups='loop', **BF16)
    assert gen.built._element_group.section.tile.split == '6xbf16'
    _, unrolled = _on_the_oracle(arch, 4, 17, matrix_groups='unrolled',
                                 **BF16)
    assert (loop == unrolled).all()
    _, tf32 = _on_the_oracle(arch, 4, 17, matrix_groups='loop')
    assert (loop != tf32).any()


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_i_in_chunks_in_6xbf16_on_the_oracle(arch, groups):
    """o6's 35 rows of I in chunks of 16 -- a block of 6xBF16's K a chunk,
    the third's three rows -- over three trips: each chunk's slot taken by
    its block and given back behind it, the stage's 48 rows of K, 13 past
    the contraction, zero in A and in B; bit for bit what I whole gives,
    both against NumPy, without a race."""
    _, whole = _on_the_oracle(arch, 6, 31, matrix_groups=groups,
                              matrix_input_chunks='whole', **BF16)
    gen, got = _on_the_oracle(arch, 6, 31, matrix_groups=groups,
                              matrix_input_chunks=16, **BF16)
    section = gen.built._element_group.section
    assert (section.tile.split, section.tile.chunk) == ('6xbf16', 16)
    (step,) = [s for s in section.steps if s.lowering in eg.ASYNC_LOWERINGS]
    assert max(st.depth for st in every._step_stages(section, step)) == 48
    assert (got == whole).all()


def test_one_slot_of_b_s_ring_in_6xbf16_on_the_oracle(monkeypatch):
    """B's ring down to one slot on tcgen05 in 6xBF16 -- a chunk of 16 rows
    of K 1.5x 3xTF32's of eight, which tcgen05's products give back as
    they complete -- and wgmma's, which holds a slot for two chunks, and
    3xTF32's to two (`operator_slots_tried`); at one slot each chunk's slot
    taken again behind the commit of the products of the one before, over
    two trips."""
    context = me._context('sm_100a', 's', multi_element='force',
                          **{**HIGH, **BF16})
    assert eg.operator_slots_tried(context, '6xbf16', 'tcgen05') == (
        4, 3, 2, 1)
    assert eg.operator_slots_tried(context, '6xbf16', 'wgmma') == (4, 3, 2)
    assert eg.operator_slots_tried(context) == (4, 3, 2)
    tried = eg.operator_slots_tried
    monkeypatch.setattr(
        every, 'operator_slots_tried',
        lambda context, split='3xtf32', engine='wgmma': tried(
            context, split, engine)[-1:])
    gen, _ = _on_the_oracle('sm_100a', 4, 17, **BF16)
    section = gen.built._element_group.section
    assert (section.tile.split, section.ring_slots) == ('6xbf16', 1)


# -- 6xBF16 into two accumulators (`6xbf16/2`) ---------------------------------- #

#: The tile in 6xBF16 of two accumulators asked for.
BF2 = {'matrix_split': '6xbf16/2'}


def test_the_options_of_6xbf16_of_two_accumulators_parse():
    """`matrix_split=6xbf16/2`, and `matrix_split_restart`: `auto` by
    default -- D big drained every block (`SPLIT_RESTART`) -- or 0 (never)
    to 8 blocks of K."""
    from tensorforge.common.options import (parse_matrix_split,
                                            parse_matrix_split_restart,
                                            registry)
    assert parse_matrix_split('6xBF16/2') == '6xbf16/2'
    assert registry()['matrix_split_restart'].default == 'auto'
    assert [parse_matrix_split_restart(t) for t in ('auto', ' 0', '2', '8')
            ] == ['auto', 0, 2, 8]
    for text in ('9', '-1'):
        with pytest.raises(ValueError):
            parse_matrix_split_restart(text)
    assert eg.SPLIT_RESTART == 1
    context = me._context('sm_90a', 's', matrix_split_restart=3)
    assert eg.tile_restart(context, '6xbf16/2') == 3
    assert eg.tile_restart(context, '6xbf16') == 0


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('order', [4, 6, 8])
def test_the_tile_in_6xbf16_of_two_accumulators(arch, order):
    """`6xbf16/2`: the tile's split and its restart (`TileRows.restart`,
    `auto` one block); its stages' parts and rows 6xBF16's, their plan the
    family's of two accumulators -- the five products below the leading
    one into partial 1, the leading (0,0) last into partial 0, restarted
    every block, the partials summed (`bf16x6_2_plan`) -- of the better
    class on NVIDIA.  tcgen05: D big beside D's slots in tensor memory, A's
    ring behind it, its ring's mbarriers in shared memory; wgmma: three
    register sets a lane, the passes over N counting them."""
    from tensorforge.backend.instructions.compute.multi_element import \
        operators
    from tensorforge.plan import terms
    group = _group(order, arch, **BF2)
    section = group.section
    tile = section.tile
    assert tile is not None and (tile.split, tile.restart) == ('6xbf16/2', 1)
    (step,) = [s for s in section.steps if s.lowering in eg.ASYNC_LOWERINGS]
    plan = eg.bf16x6_2_plan(1)
    for stage in every._step_stages(section, step):
        assert (stage.form, stage.restart, stage.parts, stage.k) == (
            '6xbf16/2', 1, 3, 16)
        assert eg.async_plan(stage) == plan
    assert plan.name == '6xbf16/2' and plan.partials == (1, 1, 1, 1, 1, 0)
    assert plan.products[-1] == (0, 0) and plan.restart == (1, 0)
    assert terms.product_accuracy(plan, 'nvidia') == 'better'
    context = me._context(arch, 's', multi_element='force',
                          **{**HIGH, **BF2})
    assert eg.tf32_refusal(section, context) is None
    if arch == 'sm_100a':
        n = -(-(step.rows[1] - step.rows[0]) // 16) * 16
        assert (tile.dslots, tile.aslots) == eg.tile_tmem(n, 3, parts=3,
                                                          big=True)
        assert tile.output in ('bulk', 'box')
        assert operators._big_column(section, step) == n * tile.dslots
        assert operators._tcgen05_columns(section, step)[0] == (
            (tile.dslots + 1) * n + tile.aslots * 72)
        single = dataclasses.replace(section, tile=dataclasses.replace(
            tile, split='6xbf16', restart=0))
        assert eg.shared_bytes(section, 14) - eg.shared_bytes(single, 14) \
            == 16
        if order == 8:
            assert (n, tile.dslots, tile.aslots) == (128, 1, 2)
    else:
        assert tile.passes == eg.tile_passes(
            'wgmma', step.rows[1] - step.rows[0], context, 3)
        assert operators._big_column(section, step) is None


def test_tensor_memory_and_registers_of_6xbf16_of_two_accumulators():
    """D big beside D: on tcgen05 one slot of N columns -- two of D and
    four of A at N 32 and 64 (384, 480 columns), one and two at 128 (400),
    none at 224 (592 past 512); on wgmma three sets of registers a lane --
    the volume's o6 in one pass, o8 two, o10 three, o12 five, where one set
    takes one, one, one and two."""
    assert [eg.tile_tmem(n, 3, parts=3, big=True)
            for n in (32, 64, 128, 224, 368)] == [
        (2, 4), (2, 4), (1, 2), None, None]
    context = me._context('sm_90a', 's')
    rows = (56, 120, 220, 364)
    assert [eg.tile_passes('wgmma', r, context, 3) for r in rows] == [
        1, 2, 3, 5]
    assert [eg.tile_passes('wgmma', r, context) for r in rows] == [
        1, 1, 1, 2]


def test_wgmma_s_tile_in_6xbf16_past_o8_takes_two_passes():
    """wgmma's tile in `6xbf16` past `BF16X6_TWO_PASS_ROWS` rows of N two
    passes at least -- o10's 220 rows two, as a GH200 measured them faster
    than one warpgroup's one pass (J-bf2d), o12 two already, o8 one -- the
    options' passes asked as asked; 3xTF32's and 6xbf16/2's as before."""
    assert [_group(o, 'sm_90a', **BF16).section.tile.passes
            for o in (8, 10, 12)] == [1, 2, 2]
    assert _group(10, 'sm_90a', matrix_passes=1,
                  **BF16).section.tile.passes == 1
    assert [_group(o, 'sm_90a').section.tile.passes
            for o in (8, 10, 12)] == [1, 1, 2]
    context = me._context('sm_90a', 's')
    assert [eg.tile_passes('wgmma', r, context, 1, 2)
            for r in (56, 120, 220, 364)] == [2, 2, 2, 2]


@pytest.mark.parametrize('arch,split,order,sums', [
    ('sm_90a', '6xbf16', 6, 'inline'), ('sm_90a', '6xbf16', 8, 'named'),
    ('sm_90a', '6xbf16', 10, 'named'), ('sm_90a', '6xbf16/2', 6, 'named'),
    ('sm_90a', '6xbf16/2', 8, 'named'), ('sm_90a', '3xtf32', 6, 'inline'),
    ('sm_90a', '3xtf32', 8, 'named'), ('sm_100a', '6xbf16', 6, 'named')])
def test_the_star_sums_auto_writes_by_split(arch, split, order, sums):
    """`matrix_star_sums` `auto` in the tile (`star_sums`): wgmma's
    6xbf16/2 named at every order, its three register sets spilling the
    sums inline (`sums_spill_inline`: o6 280 bytes of stack against 40,
    1.49x named's time, J-bf2d); wgmma's 6xbf16 named from o8, more than a
    fifth of o6's rows past (`STAR_SUMS_PAST_BF16X6`: o8 named 0.965 of
    inline, o6 1.015); 3xTF32 by a tenth as before; tcgen05's 6xBF16
    named."""
    group = _group(order, arch, matrix_split=split)
    section = group.section
    # The asynchronous step whose products read the star step's A
    # (`multi_element._star_named`).
    (step,) = [s for s in section.steps if s.lowering in eg.ASYNC_LOWERINGS]
    context = me._context(arch, 's', multi_element='force',
                          **{**HIGH, 'matrix_split': split})
    assert section.tile.split == split
    assert eg.star_sums(section, step, context) == sums


@pytest.mark.parametrize('order', [10, 12])
def test_6xbf16_of_two_accumulators_declines_on_tcgen05_past_o8(order):
    """o10 and o12 on tcgen05: D, D big and A's two slots past tensor
    memory -- passes over N are not built there -- so the tile declines,
    and says so (the fill rule's word for the tile, which `plan` gives the
    kernel's comment where another layout takes the section).  None does
    here: past o8 the fill rule finds no other group for the volume, so
    under `force` there is no plan and the kernel is per element -- FFMA's
    accuracy, not a split below the one asked for."""
    descrs = me._descrs('volume', order, 's')
    context = me._context('sm_100a', 's', multi_element='force',
                          **{**HIGH, **BF2})
    section, _ = eg.classify(descrs)
    group, why = eg.fill(section, context, form='tile')
    assert group is None
    assert 'D big\'s (6xbf16/2)' in why
    assert 'passes over N are not built on tcgen05' in why
    assert eg.plan(descrs, context) is None


def test_6xbf16_of_two_accumulators_on_tcgen05_stages_d_for_its_drains():
    """D big drains into the staged D of the bulk epilogue: `auto`'s output
    bulk reductions under `6xbf16/2`, and a reduction a cell asked for
    declined with the reason."""
    group = _group(6, 'sm_100a', matrix_output='red', **BF2)
    assert group.section.tile is None
    assert 'matrix_output=red stages none' in group.tile_note
    assert _group(6, 'sm_100a', **BF2).section.tile.output in ('bulk', 'box')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('groups', ['loop', 'unrolled'])
def test_the_kernel_in_6xbf16_of_two_accumulators(arch, groups):
    """o8's text under `6xbf16/2`: six products a piece, as one
    accumulator's -- the leading one into D big -- and on tcgen05 D big's
    ring of one slot, the mma warp's commits onto its full side, the
    epilogue's waits on it; on wgmma two commits a block."""
    section, step, chunks = _chunks(8, arch, matrix_groups=groups, **BF2)
    src = _kernel(8, arch, matrix_groups=groups, **BF2).get_kernel()
    pieces = [hi - lo for chunk in chunks for *_, lo, hi in chunk]
    if arch == 'sm_90a':
        widths = re.findall(r'wgmma\.mma_async\.sync\.aligned\.m64n(\d+)k16'
                            r'\.f32\.bf16\.bf16', src)
        tiles = section.tile.tiles
        assert len(widths) == (tiles * 18 * len(set(pieces))
                               * section.tile.passes
                               if groups == 'loop' else tiles * 6 * len(pieces))
        # Two commits a block, the loop's body a pass's.
        assert src.count('tensorforge::wgmmaCommit()') >= 2 * tiles * (
            section.tile.passes if groups == 'loop' else len(chunks))
    else:
        count = src.count('tcgen05.mma.cta_group::1.kind::f16')
        assert count == (3 * 6 if groups == 'loop' else 6 * len(pieces))
        assert re.search(r'tcgen05CommitOn\(&tb_ring\[', src)
        assert 'tb_ring' in src


def test_the_kernel_says_how_6xbf16_of_two_accumulators_meets():
    """The kernel's word on `6xbf16/2` (`split_notes`): D's five products,
    the leading one last into D big, drained every block -- every two
    asked, or never, then 3xTF32's class -- and the meeting."""
    plan = eg.bf16x6_2_plan(1)
    small = ' '.join(f'({i},{j})' for i, j in plan.sequence(1))
    for restart, every, cls in ((None, 'drained into its total every block '
                                 'of K', 'better'),
                                (2, 'drained into its total every 2 blocks '
                                 'of K', 'relaxed'),
                                (0, 'never drained', 'relaxed')):
        asked = ({} if restart is None
                 else {'matrix_split_restart': restart})
        src = _kernel(6, 'sm_100a', **BF2, **asked).get_kernel()
        lines = [line.strip() for line in src.splitlines()]
        assert (f'// matrix engine: matrix_split=6xbf16/2: the tile\'s '
                f'products in 6xBF16, A and B in three BF16 terms each, '
                f'{small} into D, (0,0) last into D big, {every}, D the total '
                f'and D big plus D, a block of 16 rows of K -- the accuracy '
                f'class {cls}') in lines, restart


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('restart', [1, 2, 0])
def test_6xbf16_of_two_accumulators_on_the_oracle(arch, restart):
    """o6 under `6xbf16/2` over two trips, its three blocks of K -- D big
    drained after each (restart 1), after the second (2), or never (0) --
    against NumPy and without a race: on tcgen05 the mma warp and the
    epilogue meeting on D big's ring, every drain and zeroing behind the
    products that wrote it and ahead of the next period's, the drains and
    the meeting reading the staged total a group at a time ahead of
    writing it back (`DRAIN_GROUP`, `MEET_GROUP`); on wgmma the drains in a
    lane's registers behind the wait that retired the block before.  The
    group loop bit for bit what the blocks written out give."""
    gen, loop = _on_the_oracle(arch, 6, 17, matrix_groups='loop',
                               matrix_split_restart=restart, **BF2)
    tile = gen.built._element_group.section.tile
    assert (tile.split, tile.restart) == ('6xbf16/2', restart)
    _, unrolled = _on_the_oracle(arch, 6, 17, matrix_groups='unrolled',
                                 matrix_split_restart=restart, **BF2)
    assert (loop == unrolled).all()


@pytest.mark.oracle
def test_bf16x6_2_drains_at_o8_on_the_oracle():
    """o8 under `6xbf16/2` on tcgen05, D big drained after every block of
    K: six periods a trip, the four drains behind the first reading the
    staged total in five groups each and the meeting in eight, against
    NumPy and without a race over two trips.  Named apart from the
    two-accumulator tests, whose mutants (`bf2tile`) its minutes would
    multiply; the o6 oracle's restarts and the barrier count guard those."""
    gen, _ = _on_the_oracle('sm_100a', 8, 17, matrix_split_restart=1, **BF2)
    tile = gen.built._element_group.section.tile
    assert (tile.engine, tile.split, tile.restart) == (
        'tcgen05', '6xbf16/2', 1)


@pytest.mark.parametrize('order,restart,barriers', [
    (8, 1, 58), (8, 2, 28), (8, 0, 2), (6, 1, 16), (6, 2, 10)])
def test_6xbf16_of_two_accumulators_drains_a_group_at_a_time(order, restart,
                                                             barriers):
    """tcgen05's drains of D big and the meeting read the staged total a
    group at a time ahead of writing it back (`DRAIN_GROUP`, `MEET_GROUP`):
    the role's barriers `pir.barriers` places around them two a group,
    where a vector at a time it placed two a vector -- 302 at o8 drained
    every block, 122 every two (J-bf2b, Horizon 133872).  The epilogue's own
    two; at o8 -- D big's 120 columns in chunks of 32, 32, 32, 16 and 8 --
    a drain's five groups and the meeting's eight, at o6 -- 56 columns, 32,
    16 and 8 -- three and four.  A trip's first drain writes its row and
    reads nothing, and never drained the meeting reads no total."""
    src = _kernel(order, 'sm_100a', matrix_split_restart=restart,
                  **BF2).get_kernel()
    body = src[src.find('__global__'):]
    assert len(re.findall(r'\bbar\.sync\b|\bbarrier\.sync\b', body)) == \
        barriers


@pytest.mark.parametrize('groups', ['unrolled', 'loop'])
def test_6xbf16_of_two_accumulators_on_wgmma_drains_and_meets_in_place(
        groups):
    """o8 under `6xbf16/2` on wgmma, two passes over N, D big drained after
    every block: each drain adds D big into its total where the registers
    stand (`_WgmmaBig.drain`) and each pass's meeting its own partials into
    D (`_WgmmaBig.meet`) -- `+=` on the registers, a drain's or a meeting's
    each, none a copy of an earlier sum.  A sum of the registers as values
    is one value for every drain and every pass, the builder sharing a
    result over the same operands: the text then drops every period's D big
    but the first and every pass's partials but the first's, and ptxas the
    products nothing reads (bf8x, CUDA 12.4: 126 and 180 HGMMA of 360)."""
    gen = _kernel(8, 'sm_90a', matrix_groups=groups, **BF2)
    section = gen.built._element_group.section
    tile = section.tile
    assert (tile.split, tile.passes, tile.restart) == ('6xbf16/2', 2, 1)
    (step,) = [s for s in section.steps if s.lowering == 'wgmma']
    src = gen.get_kernel()
    # D big's registers and the total's, every consumer warpgroup's.
    sets = len(re.findall(r'\bfloat v\d+_cb\{\};', src))
    assert sets == len(re.findall(r'\bfloat v\d+_ct\{\};', src)) > 0
    assert sets % tile.tiles == 0
    # A block's drain where it ends a period, a pass's first block apart;
    # the loop's one in its body.
    drains = sum(count - 1 if groups == 'unrolled' else 1
                 for _, count in eg.tile_pass_chunks(section, step))
    assert len(re.findall(r'\bv\d+_ct \+= v\d+_cb;', src)) == sets * (
        drains + tile.passes)
    assert len(re.findall(r'\bv\d+_c \+= v\d+_ct;', src)) == \
        sets * tile.passes
    assert not re.search(r'\bv\d+_c[bt]? = v\d+_\w+;', src)


# -- the build and the hardware ------------------------------------------------- #

def _ptxas(arch, tmp_path, order=8, **options):
    """The kernel built for `arch` with ptxas's report: `(sass, report)`."""
    from tensorforge import toolchain
    nvcc = machine.nvcc(arch)
    gen = _kernel(order, arch, **options)
    context = me._context(arch, 's', multi_element='force',
                          **{**HIGH, **options})
    headers = list(context.target.headers()) + list(gen.get_helper_headers())
    src = tmp_path / 'kernel.cu'
    src.write_text(''.join(f'#include "{h}"\n' for h in headers)
                   + '#include "tensorforge_aux.h"\n' + gen.get_kernel()
                   + '\n' + gen.get_launcher())
    entry = toolchain.COMPILERS['cuda']
    obj = tmp_path / 'kernel.o'
    run = subprocess.run([nvcc, *entry.language_flags(),
                          *entry.target_flags(arch), '-Xptxas', '-v',
                          '-I', str(tma.INCLUDE), '-c', str(src), '-o',
                          str(obj)], capture_output=True, text=True,
                         timeout=1800)
    assert run.returncode == 0, run.stderr[-4000:]
    sass = machine.cuobjdump(obj)
    return sass, run.stderr


def _chains(text, product, end):
    """The chains of `text`: how many products of one width -- the first
    group of `product` -- stand one behind the other without an `end`
    between them."""
    chains, width = [], None
    for m in re.finditer(f'{product}|{end}', text):
        if m.group(1) is not None:
            if m.group(1) == width:
                chains[-1] += 1
            else:
                chains.append(1)
        width = m.group(1)
    return chains


def _in_chains(sass, tmp_path):
    """Whether wgmma's products are in chains as long as in the text
    `_ptxas` built, no arrive and no wait of ptxas's between them.  Behind a
    dispatch CUDA 12.5 to 13.0 puts an arrive of its own at the head of each
    arm that has products, though one stands ahead of the dispatch, and says
    so (C7519); 12.4 puts none.  The arm's products stay one chain, and the
    arrive costs none of them anything.  One ahead of every product, or a
    wait behind each, would."""
    text = _chains((tmp_path / 'kernel.cu').read_text(),
                   r'wgmma\.mma_async\.sync\.aligned\.m64n(\d+)k',
                   'wgmmaFence|wgmmaCommit|wgmmaWait')
    built = _chains(sass, r'\bHGMMA\.64x(\d+)x\d+\.F32', r'\bWARPGROUP\.')
    return min(built) >= min(text)


@pytest.mark.toolchain
@pytest.mark.parametrize('arch,engine,products,options', [
    ('sm_90a', 'HGMMA', 2 * 99, {}),
    ('sm_90a', 'HGMMA', 2 * 6 * 9, {'matrix_groups': 'loop'}),
    ('sm_100a', 'UTCHMMA', 9, {}),
    ('sm_100a', 'UTCHMMA', 9, {'matrix_bands': 3}),
    ('sm_100a', 'UTCHMMA', 9, {'matrix_output': 'bulk'}),
    ('sm_100a', 'UTCHMMA', 9, {'matrix_output': 'red'}),
    ('sm_100a', 'UTCHMMA', 9, {'tile_schedule': 'clc'}),
    ('sm_100a', 'UTCHMMA', 9, {'order': 10}),
    ('sm_100a', 'UTCHMMA', 18, {'order': 12}),
    ('sm_90a', 'HGMMA', 2 * 72, {'order': 10, 'matrix_input_chunks': 32,
                                 'matrix_groups': 'loop'}),
    ('sm_90a', 'HGMMA', 2 * 162, {'order': 12, 'matrix_input_chunks': 32,
                                  'matrix_groups': 'loop'}),
    ('sm_90a', 'HGMMA', 72, {'order': 10, 'matrix_input_chunks': 'whole',
                             'matrix_groups': 'loop'}),
    ('sm_90a', 'HGMMA', 162, {'order': 12, 'matrix_input_chunks': 'whole',
                              'matrix_groups': 'loop'}),
    ('sm_100a', 'UTCHMMA', 18, {'order': 12,
                                'matrix_input_chunks': 'whole'}),
    ('sm_90a', 'HGMMA', 216, {'matrix_passes': 2, 'matrix_groups': 'loop'}),
    ('sm_90a', 'HGMMA', 2 * 6 * 9, {'matrix_output': 'bulk',
                                    'matrix_groups': 'loop'}),
    ('sm_100a', 'UTCHMMA', 99, {'matrix_groups': 'unrolled'})])
def test_the_build_reads_back(arch, engine, products, options, tmp_path):
    """o8 built: every product an instruction of the engine's, as many as
    the text has -- wgmma's blocks written out, the 33 kept pieces' three
    each, or its group loop's six widths' nine each, tcgen05's nine, its N
    a value, or written out 99, every tile's -- and none of them
    serialized by ptxas: no C7510 (a wgmma serialized for a register's
    use), C7511, C7512 (for want of registers), C7514, C7517 or C7518 in
    its report, and wgmma's in the text's chains (`_in_chains`) -- but for
    order 12 before CUDA 13.3.  tcgen05's o8 and o10 as the options
    leave them add D by a column's bulk reductions (`tile_output`), as where
    asked; wgmma's a round of a warp's rows a reduction where asked; no
    reduction a cell."""
    sass, report = _ptxas(arch, tmp_path, **options)
    auto = ({8: 'bulk', 10: 'bulk'}.get(options.get('order', 8), 'red')
            if arch == 'sm_100a' else 'red')
    output = options.get('matrix_output', auto)
    if output in ('bulk', 'box'):
        # D by bulk reductions -- tcgen05's one a thread, wgmma's a round of
        # a warp's rows -- no reduction a cell.
        assert len(re.findall(r'\bUBLKRED\b', sass)) == (
            1 if arch == 'sm_100a' else 2 * 2)
        assert not re.search(r'\bREDG\b', sass)
    if engine == 'HGMMA':
        assert len(re.findall(r'\bHGMMA\.64x\d+x8\b', sass)) == products
    else:
        assert tma._count(sass, engine) == products
    if 'C7512' in report and machine.nvcc_release() < (13, 3):
        pytest.xfail('order 12 in chunks of 32 rows: CUDA 12.4 to 13.2 find '
                     '168 registers too few, spill 6 KB and serialize it')
    for code in ('C7510', 'C7511', 'C7512', 'C7514', 'C7517', 'C7518'):
        assert code not in report, report[-2000:]
    if engine == 'HGMMA':
        assert _in_chains(sass, tmp_path), report[-2000:]


#: What ptxas may report of `6xbf16/2`'s wgmma at o8, which it serializes:
#: accepted for now, by the case's options besides the split, over CUDA
#: 12.4 to 13.5.  Written out, C7511: too few registers for the wgmma
#: pipeline -- D, D big and D big's total, 32 registers each, beside the
#: star quads in a thread's 168, 612 bytes of spill stores and 1388 of loads
#: (never drained, `matrix_split_restart` 0, it is not serialized: 112 and
#: 280).  In one loop, C7515: the drain zeroes D big inside the pipeline
#: stage of the block's products of D (1648 and 1240 bytes of spill).
#: Beside C7511, CUDA 13.3 reports C7517 -- the wgmma.wait_group it injects
#: ahead of a use of the registers a GMMA defines -- with the same shortage
#: of registers (J-bf2, Horizon 133806: 168 registers, 648 bytes of stack,
#: 1892 bytes of spill stores and 2852 of loads), and CUDA 12.5 that and
#: C7518 in place of either.  3xTF32 over two passes at o8 is serialized as
#: well (C7511).  J-bf2's GH200 times decide whether a register-lighter form
#: -- the total in shared memory, more passes, the loop's drain outside the
#: stage -- is worth building.  The star sums of 6xbf16/2 on wgmma are named
#: (`sums_spill_inline`): at o8 ptxas builds them as it built them inline,
#: the same stack and spill (CUDA 12.4, x-wing0: the dry run of J-bf2d).
BF2_SERIALIZED = {
    (): {'C7511', 'C7517', 'C7518'},
    (('matrix_groups', 'loop'),): {'C7515', 'C7517', 'C7518'}}

#: The serializations ptxas reports for a wgmma (`BF2_SERIALIZED`).
SERIALIZATIONS = ('C7510', 'C7511', 'C7512', 'C7514', 'C7515', 'C7517',
                  'C7518')

#: The most bytes of stack and of spill stores ptxas may leave tcgen05's
#: tile in its group loop.  Fifteen warps leave a thread 128 registers --
#: four of them share one of the SM's four register files of 16K -- and one
#: of the roles needs a few more, in which case depends on the CUDA version:
#: `6xbf16/block` at o12 under 12.8 and 13.2 (32 and 40 bytes at most; 13.3
#: 16 and 20, J-bk1, Horizon 135161: 38.3 ns an element, 1.51x the 3xTF32
#: tile, its GPU cases right), `6xbf16/2` at o8 under 12.9 (16 and 24),
#: `6xbf16` at o12 under 13.4 (16 and 12); every other pair none.
STACK_ALLOWED = (32, 40)


@pytest.mark.toolchain
@pytest.mark.parametrize('arch,engine,options', [
    ('sm_90a', 'HGMMA', {}), ('sm_90a', 'HGMMA', {'matrix_groups': 'loop'}),
    ('sm_100a', 'UTCHMMA', {}),
    ('sm_100a', 'UTCHMMA', {'matrix_groups': 'unrolled'}),
    ('sm_100a', 'UTCHMMA', {'order': 12}),
    ('sm_90a', 'HGMMA', {'matrix_split': '6xbf16/2'}),
    ('sm_90a', 'HGMMA', {'matrix_split': '6xbf16/2', 'matrix_groups': 'loop'}),
    ('sm_100a', 'UTCHMMA', {'matrix_split': '6xbf16/2'}),
    ('sm_100a', 'UTCHMMA', {'matrix_split': '6xbf16/2',
                            'matrix_groups': 'unrolled'}),
    ('sm_100a', 'UTCHMMA', {'matrix_split': '6xbf16/block'}),
    ('sm_100a', 'UTCHMMA', {'matrix_split': '6xbf16/block',
                            'matrix_drain': 'whole'}),
    ('sm_100a', 'UTCHMMA', {'matrix_split': '6xbf16/block', 'order': 12}),
    ('sm_90a', 'HGMMA', {'order': 10})])
def test_the_tile_in_6xbf16_builds(arch, engine, options, tmp_path):
    """The tile in 6xBF16 built: every product an instruction of the
    engine's over BF16 -- wgmma's HGMMA.64xNx16 into F32, tcgen05's
    UTCHMMA -- as many as the text has, none over TF32, none serialized by
    ptxas but `6xbf16/2`'s on wgmma, as `BF2_SERIALIZED` says (o8, and
    tcgen05's o12, its products cut at 256 columns; wgmma's o10 in its two
    passes, `BF16X6_TWO_PASS_ROWS`, none serialized under CUDA 13.3 in
    J-bf2d, Vista 1219569), and wgmma's in the text's chains
    (`_in_chains`).  Behind the group
    loop's dispatch on the block's width ptxas commits the group with an
    HGMMA of its own into RZ -- HGMMA.64x8x16.F16 from zero descriptors,
    scale-d off, one a commit behind a dispatch (`6xbf16/2`'s loop body has
    two), in 3xTF32's loop alike (CUDA 12.4, x-wing0) -- which is no
    product: every HGMMA not into F32 is that one.  tcgen05's tile in its
    group loop next to no stack (`STACK_ALLOWED`): its star sums named
    (`sums_spill_inline`), where inline spilled 424 to 432 bytes at o6 and
    o8 (J-bf2, Horizon 133806)."""
    asked = {**BF16, **options}
    order = asked.pop('order', 8)
    sass, report = _ptxas(arch, tmp_path, order, **asked)
    src = _kernel(order, arch, **asked).get_kernel()
    if engine == 'HGMMA':
        hgmma = re.findall(r'\bHGMMA\.(64x\d+x\d+)\.(\S+) (\w+),', sass)
        products = [h for h in hgmma if h[1] == 'F32.BF16']
        assert len(products) == src.count('wgmma.mma_async') > 0
        others = [h for h in hgmma if h[1] != 'F32.BF16']
        assert all(dst == 'RZ' for _, _, dst in others), others
        assert not re.search(r'\bHGMMA\.64x\d+x8\b', sass)
    else:
        assert tma._count(sass, engine) == \
            src.count('tcgen05.mma.cta_group::1.kind::f16') > 0
        if options.get('matrix_groups') != 'unrolled':
            stacks = [int(s) for s in re.findall(r'(\d+) bytes stack frame',
                                                 report)]
            spills = [int(s) for s in re.findall(r'(\d+) bytes spill stores',
                                                 report)]
            stack, spill = STACK_ALLOWED
            assert stacks and max(stacks) <= stack and max(
                spills, default=0) <= spill, report[-2000:]
    if engine == 'HGMMA' and asked['matrix_split'] == '6xbf16/2':
        allowed = BF2_SERIALIZED[tuple(sorted(
            (k, v) for k, v in options.items() if k != 'matrix_split'))]
        found = {c for c in SERIALIZATIONS if c in report}
        assert found <= allowed, report[-2000:]
        return
    for code in ('C7510', 'C7511', 'C7512', 'C7514', 'C7517', 'C7518'):
        assert code not in report, report[-2000:]
    if engine == 'HGMMA':
        assert _in_chains(sass, tmp_path), report[-2000:]


@pytest.mark.toolchain
@pytest.mark.parametrize('groups,products,tables', [
    ('loop', 9, 'device'), ('unrolled', 99, 'device'),
    ('loop', 9, 'constant')])
def test_the_elect_issue_builds(groups, products, tables, tmp_path):
    """o8 built for sm_100a with `elect`: the products the first lane's
    issue builds, none of them in a loop over the lanes that might issue
    it -- no ELECT or BRA.U.ANY from the first to the last -- and nothing
    spilled or reloaded between them; in the group loop at most three
    operands moved into a uniform register there (R2UR) -- one by most CUDA
    versions, two by 13.0 and 13.1, three by 12.9 -- where the first lane's
    issue moves 48, and none with its tables in constant memory, which it
    reads by uniform loads (LDCU).  The star sums inline, as measured (with
    them named the group loop's span moves three operands with its tables
    in global memory, none in constant memory)."""
    sass, report = _ptxas('sm_100a', tmp_path, matrix_groups=groups,
                          matrix_issue='elect', tile_tables=tables,
                          matrix_star_sums='inline')
    ops = [m.group(1).strip() for m in re.finditer(
        r'/\*[0-9a-f]{4,}\*/\s+([^;]*);', sass)]
    mmas = [i for i, op in enumerate(ops) if 'UTCHMMA' in op]
    assert len(mmas) == products
    span = ops[mmas[0]:mmas[-1] + 1]
    assert not any('ELECT' in op or 'BRA.U.ANY' in op for op in span)
    assert not any(re.match(r'(?:@!?U?P\w+\s+)?(?:LDL|STL)\b', op)
                   for op in span)
    moved = sum(bool(re.search(r'\bR2UR\b', op)) for op in span)
    if groups == 'loop':
        assert moved <= (3 if tables == 'device' else 0)
    if tables == 'constant':
        assert sum(op.startswith('LDCU') for op in ops) >= 2
    for code in ('C7510', 'C7511', 'C7514', 'C7517', 'C7519'):
        assert code not in report, report[-2000:]


@pytest.mark.toolchain
def test_the_slots_by_the_trip_build(tmp_path):
    """o8 built for sm_100a with both rings numbered by the trip, the
    elected lane's issue and the tables in constant memory: the group loop
    four bodies a trip of it, 36 UTCHMMA, none of them in a loop over the
    lanes and nothing spilled or reloaded from the first to the last."""
    sass, report = _ptxas('sm_100a', tmp_path, matrix_issue='elect',
                          tile_tables='constant', matrix_slots='trip')
    ops = [m.group(1).strip() for m in re.finditer(
        r'/\*[0-9a-f]{4,}\*/\s+([^;]*);', sass)]
    mmas = [i for i, op in enumerate(ops) if 'UTCHMMA' in op]
    assert len(mmas) == 4 * 9
    span = ops[mmas[0]:mmas[-1] + 1]
    assert not any('ELECT' in op or 'BRA.U.ANY' in op for op in span)
    assert not any(re.match(r'(?:@!?U?P\w+\s+)?(?:LDL|STL)\b', op)
                   for op in span)
    for code in ('C7510', 'C7511', 'C7514', 'C7517', 'C7519'):
        assert code not in report, report[-2000:]


@pytest.mark.toolchain
@pytest.mark.parametrize('chunks', [32, 'whole'])
def test_the_input_issue_builds(chunks, tmp_path):
    """o8 built for sm_100a, the mma warp's issue by the elected lane and
    its tables in constant memory, I in chunks and whole: by each element's
    lane the input warp's bulk copies are a loop ptxas wraps over the lanes
    (ELECT, R2UR.BROADCAST, BRA.U.ANY a copy); by the elected lane they are
    every element's written out -- fourteen elements' nine columns a round
    -- with none of that loop's ELECT or R2UR.BROADCAST, and no more than a
    few bytes more spilled; as the options leave it (`auto`), the elected
    lane's where I is whole, every lane's 16-byte copies where it streams
    in chunks (`test_tile_defaults_j7.py`)."""
    def build(**more):
        sass, report = _ptxas('sm_100a', tmp_path, matrix_issue='elect',
                              tile_tables='constant',
                              matrix_input_chunks=chunks, **more)
        assert not set(re.findall(r'\bC75\d\d\b', report)), report[-2000:]
        ops = [m.group(1).strip() for m in re.finditer(
            r'/\*[0-9a-f]{4,}\*/\s+([^;]*);', sass)]
        spill = sum(int(n) for n in re.findall(r'(\d+) bytes spill stores',
                                               report))
        return (sum(bool(re.search(r'\bELECT\b', op)) for op in ops),
                sum('R2UR.BROADCAST' in op for op in ops),
                sum('UBLKCP' in op for op in ops), spill)
    lane, elect = (build(matrix_input_issue='lane'),
                   build(matrix_input_issue='elect'))
    rounds = 3 if chunks == 32 else 1
    assert elect[2] >= 14 * 9 * rounds > lane[2]
    assert elect[0] < lane[0] and elect[1] < lane[1]
    assert elect[3] <= lane[3] + 16
    # `auto` on tcgen05: the elected lane's where I is whole; every lane's
    # where it streams in chunks, no bulk copy of I left to elect.
    auto = build()
    assert auto == elect if chunks == 'whole' else auto[2] < lane[2]


#: The one ring's builds besides it (`test_one_ring_build`): the elected
#: lane's issue, the tables in constant memory, the rings numbered by the
#: trip.
ONE_RING_BUILD = dict(matrix_issue='elect', tile_tables='constant',
                      matrix_slots='trip')


def _tile_ops(tmp_path, **options):
    """o8 built for sm_100a as `options` ask, ptxas's report free of its
    warnings: the SASS's instructions, and the group loop's iteration's --
    from the first product's block to the back edge behind the last --
    four bodies a trip of it, 36 UTCHMMA, none in a loop over the lanes."""
    sass, report = _ptxas('sm_100a', tmp_path, **options)
    for code in ('C7510', 'C7511', 'C7514', 'C7517', 'C7519'):
        assert code not in report, report[-2000:]
    ops = [m.group(1).strip() for m in re.finditer(
        r'/\*[0-9a-f]{4,}\*/\s+([^;]*);', sass)]
    mmas = [i for i, op in enumerate(ops) if 'UTCHMMA' in op]
    assert len(mmas) == 4 * 9
    span = ops[mmas[0]:mmas[-1] + 1]
    assert not any('ELECT' in op or 'BRA.U.ANY' in op for op in span)
    return ops, span


@pytest.mark.toolchain
def test_one_ring_build(tmp_path):
    """o8 built for sm_100a with A's ring and B's as one (`ONE_RING_BUILD`):
    a block one wait for its slot and one commit (SYNCS, UTCBAR), where two
    rings take two of each; no thread parked in an mbarrier's wait
    (NANOSLEEP.SYNCS), waiting by `try` (`test_the_wait_forms_build`)."""
    counts = {}
    for handoffs in ('two', 'one'):
        ops, span = _tile_ops(tmp_path, **ONE_RING_BUILD,
                              matrix_handoffs=handoffs)
        counts[handoffs] = (sum('SYNCS.PHASECHK' in op for op in span),
                            sum(op.startswith('UTCBAR') for op in span))
        assert not any('NANOSLEEP.SYNCS' in op for op in ops)
    # Between the first product and the last, three blocks' hand-offs.
    assert counts == {'two': (6, 6), 'one': (3, 3)}


@pytest.mark.toolchain
@pytest.mark.parametrize('form', ['suspend', 'test'])
def test_the_wait_forms_build(form, tmp_path):
    """The one ring's o8 build (`test_one_ring_build`) with the mma warp
    waiting as `matrix_wait` asks: `test` its three hand-offs between the
    first product and the last a test of the phase (SYNCS.PHASECHK without
    TRYWAIT) in a spin, no thread parked in an mbarrier's wait; `suspend` a
    try_wait, behind which ptxas parks the thread (NANOSLEEP.SYNCS) for the
    hint's 10 ms (0x989680 ns) where the phase is not complete.  (The
    tensor memory's allocation retries behind a NANOSLEEP of its own.)"""
    ops, span = _tile_ops(tmp_path, **ONE_RING_BUILD, matrix_handoffs='one',
                          matrix_wait=form)
    checks = [op for op in span if 'SYNCS.PHASECHK' in op]
    sleeps = [op for op in ops if 'NANOSLEEP.SYNCS' in op]
    assert len(checks) == 3
    if form == 'test':
        assert not any('TRYWAIT' in op for op in checks) and not sleeps
    else:
        assert all('TRYWAIT' in op for op in checks)
        assert sleeps and all('NANOSLEEP.SYNCS 0x989680' in op
                              for op in sleeps)


#: The tile's variants on the GPU: as the options leave it, its blocks
#: written out and in one loop, I whole in the input ring and in chunks
#: (wgmma's as the options leave it is I whole where it fits, tcgen05's in
#: chunks), and
#: tcgen05's own levers -- three star bands, D added a cell at a time, by
#: bulk reductions a column and an element's box, the mma warp's issue by
#: the lane elect.sync picks, and with it the group loop's tables in
#: constant memory, and the rings numbered by the trip, alone and with
#: both; A's ring and B's as one, alone and with both, and so with the mma
#: warp waiting by try_wait with a suspend-time hint and by test_wait; and
#: I's bulk copies by the lane elect.sync picks, in chunks and whole, and
#: the next trip's I asked of L2 a trip ahead, alone and with it; and the
#: tile in 6xBF16 (`Options.matrix_split`) as the options leave it, its
#: blocks written out and in one loop, I whole and in chunks; and into two
#: accumulators (`6xbf16/2`) so, and with D big drained every two blocks or
#: never; and of one accumulator a block (`6xbf16/block`, tcgen05's alone),
#: D in halves and whole, I whole and in chunks.
GPU_VARIANTS = {'': {}, 'unrolled': {'matrix_groups': 'unrolled'},
                'loop': {'matrix_groups': 'loop'},
                'whole': {'matrix_input_chunks': 'whole'},
                'chunks': {'matrix_input_chunks': 32},
                'b3': {'matrix_bands': 3}, 'red': {'matrix_output': 'red'},
                'bulk': {'matrix_output': 'bulk'},
                'box': {'matrix_output': 'box'},
                'elect': {'matrix_issue': 'elect'},
                'constant': {'matrix_issue': 'elect',
                             'tile_tables': 'constant'},
                'trip': {'matrix_slots': 'trip'},
                'trip-ec': {'matrix_slots': 'trip', 'matrix_issue': 'elect',
                            'tile_tables': 'constant'},
                'one': {'matrix_handoffs': 'one'},
                **{name: {'matrix_handoffs': 'one', 'matrix_issue': 'elect',
                          'tile_tables': 'constant', **wait}
                   for name, wait in (('one-ec', {}),
                                      ('one-ec-s', {'matrix_wait': 'suspend'}),
                                      ('one-ec-t', {'matrix_wait': 'test'}))},
                'ie': {'matrix_input_issue': 'elect'},
                'il': {'matrix_input_issue': 'lane'},
                'ie-whole': {'matrix_input_issue': 'elect',
                             'matrix_input_chunks': 'whole'},
                'ahead': {'matrix_input_ahead': 'l2'},
                'ie-ahead': {'matrix_input_issue': 'elect',
                             'matrix_input_ahead': 'l2'},
                **{name: {'matrix_split': '6xbf16', **more}
                   for name, more in (
                       ('bf', {}),
                       ('bf-unrolled', {'matrix_groups': 'unrolled'}),
                       ('bf-loop', {'matrix_groups': 'loop'}),
                       ('bf-whole', {'matrix_input_chunks': 'whole'}),
                       ('bf-chunks', {'matrix_input_chunks': 32}))},
                **{name: {'matrix_split': '6xbf16/2', **more}
                   for name, more in (
                       ('bf2', {}),
                       ('bf2-unrolled', {'matrix_groups': 'unrolled'}),
                       ('bf2-loop', {'matrix_groups': 'loop'}),
                       ('bf2-whole', {'matrix_input_chunks': 'whole'}),
                       ('bf2-r2', {'matrix_split_restart': 2}),
                       ('bf2-r0', {'matrix_split_restart': 0}))},
                **{name: {'matrix_split': '6xbf16/block', **more}
                   for name, more in (
                       ('bk', {}),
                       ('bk-whole', {'matrix_drain': 'whole'}),
                       ('bk-iwhole', {'matrix_input_chunks': 'whole'}),
                       ('bk-chunks', {'matrix_input_chunks': 32}))}}
#: The variants of tcgen05's levers alone (`test_the_tile_computes_on_the_
#: gpu`): wgmma's tile has no bands, adds D a cell or a row a reduction,
#: and its products are the warpgroup's, whose warps fill their own A.
TCGEN05_VARIANTS = ('b3', 'red', 'box', 'elect', 'constant', 'trip',
                    'trip-ec', 'one', 'one-ec', 'one-ec-s', 'one-ec-t')


@pytest.mark.parametrize('variant', sorted(GPU_VARIANTS))
@pytest.mark.parametrize('order', [6, 8, 10, 12])
def test_the_tile_computes_on_the_gpu(order, variant, target, cache_root,
                                      tensorforge_include):
    """On a GH200 (wgmma) or GB200 (tcgen05): the volume in the high-order
    tile against NumPy over a batch ending in a partial group, several
    trips a block, the operators their description's numbers
    (`test_multi_element._described`)."""
    if target.backend != 'cuda' or target.arch not in ('sm_90', 'sm_100'):
        pytest.skip('no GPU with wgmma or tcgen05')
    if target.arch == 'sm_90' and variant in TCGEN05_VARIANTS:
        pytest.skip('tcgen05\'s levers: wgmma\'s tile has no bands, adds D '
                    'a cell or a row a reduction, and its products are the '
                    'warpgroup\'s')
    if order > 8 and variant in ('b3', 'red', 'bulk', 'box'):
        pytest.skip('o10 and o12: the tile as the options leave it, its '
                    'blocks written out and in one loop, I whole and in '
                    'chunks, and the mma warp\'s issue by elect.sync\'s '
                    'lane, its loop\'s tables in constant memory too, the '
                    'rings numbered by the trip, and A\'s ring and B\'s as '
                    'one')
    from harness.runner import run_case
    options = {**HIGH, **GPU_VARIANTS[variant]}
    special = dataclasses.replace(target, arch=target.arch + 'a')
    machine.nvcc(special.arch)
    context = me._context(special.arch, 's', multi_element='force',
                          **options)
    group = eg.plan(me._descrs('volume', order, 's'), context)
    if (options.get('matrix_split', '3xtf32') != '3xtf32'
            and (group is None or group.section.tile is None)):
        # 6xBF16's chunks of B are 1.5x 3xTF32's, and `6xbf16/2`'s D big
        # takes tcgen05's columns past o8: where no group of the tile fits,
        # the reason is the tile's (`fill`) -- past o8 no other layout takes
        # the volume, and there is no plan at all.
        _, why = eg.fill(eg.classify(me._descrs('volume', order, 's'))[0],
                         context, form='tile')
        pytest.skip(f'6xBF16 declined: {why}')
    assert group is not None and group.section.tile is not None
    case = types.SimpleNamespace(
        NAME=f'hiorder_tile_volume_o{order}s' + (f'_{variant}' if variant
                                                  else ''),
        DTYPE=Datatype.F32, BATCH=4099, TOL=me._normwise(),
        OPTIONS={'multi_element': 'force', **options},
        INPUT_TRANSFORM=me._described(me._descrs('volume', order, 's')),
        descr_list=lambda: me._descrs('volume', order, 's'),
        reference=me._reference(me._descrs('volume', order, 's')))
    result = run_case(case, special, cache_root, tensorforge_include)
    assert result.passed, (result.max_abs_err, result.max_rel_err,
                           result.detail)


@pytest.mark.parametrize('variant', ['', 'unrolled', 'red', 'bulk', 'box',
                                     'elect', 'constant', 'trip', 'trip-ec',
                                     'one', 'one-ec', 'one-ec-s', 'one-ec-t',
                                     'ie', 'ie-whole', 'ahead', 'ie-ahead',
                                     'il'])
@pytest.mark.parametrize('order', [6, 8])
def test_many_trips_of_the_tile_on_the_gpu(order, variant, target, cache_root,
                                           tensorforge_include):
    """On a GB200, where J2 found three bands on two input slots wrong and
    hung (A's ring's slots in turn among the bands): the tile over 65537
    elements on a twentieth of the grid the device holds -- some 650 trips a
    block (`Options.resident_grid`) -- three bands (the default J2 ran),
    bit for bit what two bands (the default now) give over the same
    elements (the same products in the same order), each output form
    against its own."""
    if target.backend != 'cuda' or target.arch != 'sm_100':
        pytest.skip('no GPU with tcgen05')
    import numpy as np
    from harness import driver_emit
    from harness.runner import execute
    special = dataclasses.replace(target, arch='sm_100a')
    machine.nvcc(special.arch)
    options = {**HIGH, **GPU_VARIANTS[variant]}
    builds = [me._generate(me._descrs('volume', order, 's'), me._context(
        special.arch, 's', multi_element='force', **options, matrix_bands=b,
        resident_grid=0.05)) for b in (3, 2)]
    tiles = [gen.built._element_group.section.tile for gen in builds]
    assert [t.bands for t in tiles] == [3, 2]
    batch = 65537
    rng = np.random.default_rng(19)
    inputs = {}
    for op in driver_emit.collect_operands(builds[0]):
        if op.is_scalar or not op.is_source:
            continue
        key = op.alias or op.kernel_name
        if op.values is not None:
            inputs[key] = np.asarray(op.values, dtype=np.float32).reshape(
                op.shape, order='F')[None]
            continue
        rows = 1 if op.addressing == 'none' else batch
        inputs[key] = rng.standard_normal((rows, *op.shape)).astype(
            np.float32)
    got, want = (execute(gen, special, cache_root, tensorforge_include,
                         batch, inputs, runtime_timeout=300.0)
                 for gen in builds)
    assert set(got) == set(want)
    for name in want:
        assert np.array_equal(got[name], want[name]), name


# -- 6xBF16 of one accumulator a block (`6xbf16/block`) -------------------------- #

#: The tile in 6xBF16 of one accumulator a block asked for.
BLOCK = {'matrix_split': '6xbf16/block'}


def test_the_split_of_one_accumulator_a_block_parses_and_plans():
    """`matrix_split=6xbf16/block`: the plan of one partial, the five
    products below the leading one first in 6xbf16/2's order and (0,0)
    last, restarted every block, issued term by term over the members
    (`terms.bf16x6_block`); its restart the split's -- 1 whatever
    `matrix_split_restart` asks (`tile_restart`)."""
    from tensorforge.common.options import parse_matrix_split
    assert parse_matrix_split('6xBF16/Block') == '6xbf16/block'
    plan = eg.BF16X6_BLOCK_PLAN
    assert (plan.name, plan.count, plan.restart, plan.across) == (
        '6xbf16/block', 1, (1,), 'term')
    assert plan.products == eg.bf16x6_2_plan(1).products
    context = me._context('sm_100a', 's', matrix_split_restart=3, **BLOCK)
    assert eg.tile_restart(context, '6xbf16/block') == 1
    assert eg.split_plan('6xbf16/block', 3) is plan


@pytest.mark.parametrize('order,expected', [(8, (1, 4)), (10, (1, 4)),
                                            (12, (1, 2))])
def test_tensor_memory_of_one_accumulator_a_block(order, expected):
    """One slot of D -- drained every block -- and four slots of A, else
    two: o8 128 + 288 = 416 columns, o10 224 + 288 = 512, o12 368 + 144 =
    512, where 6xbf16/2's D, D big and two slots of A take 592 and 880."""
    tile_n = {8: 128, 10: 224, 12: 368}[order]
    assert eg.tile_tmem(tile_n, 3, parts=3, block=True) == expected
    assert (eg.tile_tmem(tile_n, 3, parts=3, big=True) is None) == (
        order > 8)


@pytest.mark.parametrize('order,elements', [(8, 14), (10, 14), (12, 7)])
def test_the_tile_in_one_accumulator_a_block(order, elements):
    """`6xbf16/block` on tcgen05: one slot of D, the bulk epilogue's staged
    D its total, restart 1, D handed to the drains in two halves of N
    (`Options.matrix_drain` `auto`) -- at o12 seven elements, the staged
    total of fourteen past the shared memory beside B's slot.  D whole
    takes the same elements and one mbarrier pair fewer; the option is
    `6xbf16/block`'s alone."""
    group = _group(order, 'sm_100a', **BLOCK)
    tile = group.section.tile
    assert (tile.engine, tile.split, tile.restart, tile.dslots,
            tile.output, tile.drain) == ('tcgen05', '6xbf16/block', 1, 1,
                                         'bulk', 'halves')
    assert group.elements == elements
    whole = _group(order, 'sm_100a', matrix_drain='whole', **BLOCK)
    assert (whole.section.tile.drain, whole.elements) == ('whole', elements)
    assert 0 < group.shared_bytes - whole.shared_bytes <= 128
    if order == 8:
        two = _group(8, 'sm_100a', matrix_drain='halves', **BF2)
        assert (two.section.tile.split, two.section.tile.drain) == (
            '6xbf16/2', '')


@pytest.mark.parametrize('tile_n,drain,parts', [
    (128, 'halves', ((0, 64, 0), (64, 128, 1))),
    (224, 'halves', ((0, 112, 0), (112, 224, 1))),
    (368, 'halves', ((0, 192, 0), (192, 368, 1))),
    (224, 'whole', ((0, 224, 0),)),
    (368, 'whole', ((0, 256, 0), (256, 368, 0)))])
def test_the_parts_of_d_of_one_accumulator_a_block(tile_n, drain, parts):
    """D's parts under `6xbf16/block` (`drain_halves`): two halves of N, the
    first rounded up to 16 columns, a slot of the drains' ring each -- at
    o12 both within an instruction's N; D whole one slot, in pieces of at
    most 256 columns."""
    assert eg.drain_halves(tile_n, drain) == parts


@pytest.mark.parametrize('arch,options,why', [
    ('sm_90a', {}, 'tcgen05\'s alone'),
    ('sm_100a', {'matrix_output': 'red'}, 'stages none of'),
    ('sm_100a', {'matrix_groups': 'unrolled'}, 'group loop alone')])
def test_one_accumulator_a_block_declines_what_it_does_not_build(arch, options,
                                                                why):
    """wgmma's (step 11b), a reduction a cell -- no staged D for the
    total -- and the blocks written out: the tile declines, saying why."""
    context = me._context(arch, 's', multi_element='force',
                          **{**HIGH, **BLOCK, **options})
    group = eg.plan(me._descrs('volume', 8, 's'), context)
    assert group is None or group.section.tile is None
    if group is not None:
        assert why in group.tile_note


def _block_terms(gen):
    """The products of plan 6xbf16/block, `(term, enable_input_d)` each, in
    each statement list's order."""
    from tensorforge.backend.pir import term_checks
    from tensorforge.backend.pir.core import Op
    out = []
    for section in gen.built._sections:
        for stmts in term_checks._lists(section.body):
            run = [(s.attr('term'), s.args[3]) for s in stmts
                   if s.op == Op.MATRIX_MAC
                   and getattr(s.attr('plan'), 'name', '') == '6xbf16/block']
            if run:
                out.append(run)
    return out


@pytest.mark.parametrize('order,drain', [(8, 'halves'), (12, 'halves'),
                                         (12, 'whole')])
def test_one_accumulator_a_block_issues_term_by_term(order, drain):
    """Every member's small products before any member's (0,0): each term
    of the plan over the volume's three products before the next, a part
    of D at a time -- two halves of N, or at o12 D whole's first 256
    columns, then the rest -- the first product of a part writing it from
    nothing (`enable_input_d` 0), the others adding; the plans' own check
    holds (`term_checks.check_plans`)."""
    from tensorforge.backend.pir import term_checks
    gen = _kernel(order, 'sm_100a', matrix_drain=drain, **BLOCK)
    want = [t for t in eg.BF16X6_BLOCK_PLAN.products for _ in range(3)]
    flags = [0] + [1] * (len(want) - 1)
    runs = _block_terms(gen)
    # A list holds a block's parts, or a part a block's span may miss.
    assert runs and all(
        len(run) % len(want) == 0
        and [t for t, _ in run] == want * (len(run) // len(want))
        and [f for _, f in run] == flags * (len(run) // len(want))
        for run in runs), runs
    # Every part a run in the loop's body, written once a slot of its depth.
    parts = eg.drain_halves({8: 128, 12: 368}[order], drain)
    assert sum(len(run) for run in runs) % (len(want) * len(parts)) == 0
    assert [f for section in gen.built._sections
            for f in term_checks.check_plans(section.body)] == []


def _tmem_loads(spans, parts, end):
    """The loads of tensor memory the drains and the meeting of
    `6xbf16/block` issue: each block's span within each part of D, below
    `end`, in loads of 32 columns or fewer at a multiple of their count."""
    loads = 0
    for lo, hi in spans:
        for first, last, _ in parts:
            c, top = max(lo, first), min(hi, last, end)
            while c < top:
                count = 1 << (min(32, top - c).bit_length() - 1)
                while c % count:
                    count //= 2
                c += count
                loads += 1
    return loads


@pytest.mark.parametrize('order,drain', [(8, 'halves'), (10, 'halves'),
                                         (10, 'whole'), (12, 'halves')])
def test_one_accumulator_a_block_drains_its_spans_alone(order, drain):
    """D's drains read the columns each block's products wrote -- its span
    of N (`tile_chunks`) within each part of D -- and nothing else: no zeros
    written back, the first product of the next block writing from nothing
    (`_tcgen05_group_block`); the meeting reads the last block's.  The
    volume's early blocks reach a few of D's columns alone (its kept spans,
    `kept_span`).  The kernel's loads of tensor memory are those."""
    from tensorforge.backend.pir import term_checks
    from tensorforge.backend.pir.core import Op
    gen = _kernel(order, 'sm_100a', matrix_drain=drain, **BLOCK)
    section = gen.built._element_group.section
    (step,) = [s for s in section.steps if s.lowering == 'tcgen05']
    spans = [chunk[0][3:] for chunk in eg.tile_chunks(section, step)]
    height = step.rows[1] - step.rows[0]
    parts = eg.drain_halves(-(-height // 16) * 16, drain)
    loads = sum(s.op == Op.TMEM_LD for built in gen.built._sections
                for stmts in term_checks._lists(built.body) for s in stmts)
    assert loads == _tmem_loads(spans, parts, -(-height // 8) * 8)
    assert any(hi - lo < height - 8 for lo, hi in spans)


def _block_ring_events(gen):
    """The drains' ring's statements and the loads of tensor memory in the
    kernel's order (`multi_element._tile_tcgen05`'s ring `th`): `('take',
    slot)` and `('release', slot)` the epilogue's -- the full side waited
    for, the empty side arrived at -- `('acquire', slot)` and `('commit',
    slot)` the mma warp's, `('load', None)` a warp's load of tensor
    memory."""
    from tensorforge.backend.pir.core import Op, walk_stmts
    events = []
    for section in gen.built._sections:
        for s in walk_stmts(section.body):
            if s.op == Op.TMEM_LD:
                events.append(('load', None))
                continue
            if s.op not in (Op.WAIT_PHASE, Op.ARRIVE, Op.COMMIT_GROUP) or \
                    getattr(s.attr('object'), 'hint', '') != 'th_ring':
                continue
            side = s.attr('side')
            if s.op == Op.WAIT_PHASE:
                events.append(('take' if side == 'full' else 'acquire',
                               s.args[0]))
            elif s.op == Op.ARRIVE and side == 'empty':
                events.append(('release', s.args[0]))
            elif s.op == Op.COMMIT_GROUP and side == 'full':
                events.append(('commit', s.args[0]))
    return events


@pytest.mark.parametrize('order,drain', [(8, 'halves'), (10, 'halves'),
                                         (8, 'whole'), (12, 'whole')])
def test_one_accumulator_a_block_holds_each_slot_over_its_loads(order, drain):
    """The epilogue loads D only while it holds a slot of the drains' ring:
    a drain takes its slot (the full side), loads the columns of its parts,
    and only then gives the slot back (the empty side), no load between a
    slot given back and the next take; the meeting holds every slot over
    its loads.  A slot given back ahead of the loads would hand those
    columns to the next block's products while the drain still reads them
    -- a race the oracle does not see: it runs a role until a ring wait
    blocks it (`kernel_eval.Lockstep._arms`), so the epilogue's loads are
    done before the mma warp runs again."""
    events = _block_ring_events(_kernel(order, 'sm_100a', matrix_drain=drain,
                                        **BLOCK))
    held, loads = set(), 0
    for kind, slot in events:
        if kind == 'take':
            held.add(slot)
        elif kind == 'release':
            held.discard(slot)
        elif kind == 'load':
            assert held, ('a load of tensor memory with no slot of the '
                          'drains\' ring held', events)
            loads += 1
    assert loads and not held


@pytest.mark.parametrize('order,drain', [(8, 'halves'), (12, 'halves'),
                                         (12, 'whole')])
def test_one_accumulator_a_block_commits_each_part_on_its_slot(order, drain):
    """The mma warp takes a slot of the drains' ring back (its empty side)
    before the products of the slot's parts and commits them onto the same
    slot's full side: each commit behind an acquire of its own slot, every
    slot a block's -- two for D's halves, one for D whole.  Products behind
    another slot's acquire would write columns the epilogue may still be
    draining, which the oracle's order of the roles does not show (the
    test above)."""
    events = [(kind, slot) for kind, slot in _block_ring_events(_kernel(
        order, 'sm_100a', matrix_drain=drain, **BLOCK))
        if kind in ('acquire', 'commit')]
    assert sorted({slot for _, slot in events}) == list(
        range(2 if drain == 'halves' else 1))
    last = None
    for kind, slot in events:
        if kind == 'acquire':
            assert last is None, events
            last = slot
        else:
            assert slot == last, events
            last = None
    assert events and last is None


@pytest.mark.oracle
@pytest.mark.parametrize('order,drain', [(8, 'halves'), (10, 'halves'),
                                         (12, 'halves'), (8, 'whole'),
                                         (12, 'whole')])
def test_one_accumulator_a_block_on_the_oracle(order, drain):
    """o8 to o12 under `6xbf16/block` on tcgen05 over two trips -- three at
    o12's seven elements -- D drained after every block of K into the
    staged total, a half at a time or whole, the last block met into it:
    against NumPy and without a race (`kernel_eval.Races`: the drains'
    ring orders every product into a part behind the epilogue's loads of
    it)."""
    gen, _ = _on_the_oracle('sm_100a', order, 17, matrix_drain=drain,
                            **BLOCK)
    tile = gen.built._element_group.section.tile
    assert (tile.engine, tile.split, tile.restart, tile.drain) == (
        'tcgen05', '6xbf16/block', 1, drain)

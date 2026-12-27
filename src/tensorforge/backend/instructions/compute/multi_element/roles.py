# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a warp of the block does where the plan gives its warps roles:
element warps and a producer (`_roles`), the operators' producer and the
engine's warpgroup beside them (`_three_roles`), the consumers of the
high-order tile (`_tile_roles`); and which lanes issue the copies of an
element's operands (`_input_issue`, `_input_issuers`)."""

from __future__ import annotations

from tensorforge.backend.instructions.compute.multi_element.access import (
    _element_pointer)
from tensorforge.backend.pir.core import BOOL, INDEX, Uniformity
from tensorforge.common.exceptions import InternalError


def _roles(context, group):
    """The block's two roles where a producer fills the inputs
    (`pir.roles.RoleSplit`): the producer's warps behind the element warps,
    and theirs, each meeting on a named barrier of its own -- the last two
    of the sixteen (`roles.first_id`), one id a role, which every thread
    computes as its role's."""
    from tensorforge.backend.pir.roles import Role, RoleSplit, first_id
    elements = group.elements
    return RoleSplit((Role('producer', group.threads * group.producers,
                           warps=(elements, group.producers)),
                      Role('elements', group.threads * elements,
                           warps=(0, elements))),
                     warp=context.target.lexic.thread_idx_y, first=first_id(2))


def _three_roles(context, group):
    """The block's three roles (`Options.matrix_roles`): the element warps
    (`star`), the operator producer's warp behind them (`operator`), and
    the warpgroup behind that (`mma`), each meeting on a named barrier of
    its own -- NVIDIA's top three (`roles.first_id`)."""
    from tensorforge.backend.pir.roles import Role, RoleSplit, first_id
    from tensorforge.generators.element_group import (MMA_WARPS,
                                                      OPERATOR_WARPS)
    elements, lanes = group.elements, group.threads
    return RoleSplit((Role('star', lanes * elements, warps=(0, elements)),
                      Role('operator', lanes * OPERATOR_WARPS,
                           warps=(elements, OPERATOR_WARPS)),
                      Role('mma', lanes * MMA_WARPS,
                           warps=(elements + OPERATOR_WARPS, MMA_WARPS))),
                     warp=context.target.lexic.thread_idx_y, first=first_id(3))


def _rowless(section) -> bool:
    """Whether the block runs the high-order tile's own layout on wgmma
    (`element_group.rowless`): consumer warpgroups over dense rows and the
    producer's warps, no warp an element's."""
    from tensorforge.generators.element_group import rowless
    return rowless(section)


def _tile_consumers(section) -> tuple:
    """`(arrivals, roles)` of a ring the high-order tile's consumer
    warpgroups drain (`_tile_roles`): one arrival a warp of theirs, each
    behind the warp's barrier, and their roles."""
    from tensorforge.generators.element_group import WARPGROUP_WARPS
    if section.tile.engine == 'tcgen05':
        # The input ring's: tcgen05's star bands, a warp's arrival each.
        return WARPGROUP_WARPS * section.tile.bands, ('star',)
    tiles = section.tile.tiles
    return (WARPGROUP_WARPS * tiles,
            tuple(f'tile{t}' for t in range(tiles)))


def _tile_roles(context, group):
    """The roles of the high-order tile's own layout on wgmma
    (`element_group.rowless`): a consumer warpgroup a tile (`tile0`,
    `tile1`, ...), each meeting on a named barrier of its own, and the
    producer's warps behind them (`producer`) -- NVIDIA's top ids
    (`roles.first_id`)."""
    from tensorforge.backend.pir.roles import Role, RoleSplit, first_id
    from tensorforge.generators.element_group import (TILE_PRODUCER_WARPS,
                                                      WARPGROUP_WARPS)
    tile = group.section.tile
    lanes = group.threads
    if tile.engine == 'tcgen05':
        # The star bands and the epilogue warpgroup on warpgroups'
        # boundaries -- each warp its quarter of tensor memory's lanes --
        # then a warp each (`element_group.TILE_TCGEN05`).
        from tensorforge.generators.element_group import TILE_TCGEN05
        counts = {'star': WARPGROUP_WARPS * tile.bands,
                  'epilogue': WARPGROUP_WARPS}
        roles, first = (), 0
        for name in TILE_TCGEN05:
            count = counts.get(name, 1)
            roles += (Role(name, lanes * count, warps=(first, count)),)
            first += count
        return RoleSplit(roles, warp=context.target.lexic.thread_idx_y,
                         first=first_id(len(roles)))
    tiles = tile.tiles
    roles = tuple(Role(f'tile{t}', lanes * WARPGROUP_WARPS,
                       warps=(WARPGROUP_WARPS * t, WARPGROUP_WARPS))
                  for t in range(tiles))
    roles += (Role('producer', lanes * TILE_PRODUCER_WARPS,
                   warps=(WARPGROUP_WARPS * tiles, TILE_PRODUCER_WARPS)),)
    return RoleSplit(roles, warp=context.target.lexic.thread_idx_y,
                     first=first_id(len(roles)))


def _group_pointer(trip, context, tensor, element):
    """Element `element` of the group's pointer to the output `tensor`, and
    whether it has one -- the element masked, it has none: computed from
    the group's index, as a producer computes an input's
    (`_element_pointer`), where no warp of the role reading it publishes
    one (`_Trip.pointer`, the three roles)."""
    from tensorforge.backend.instructions.batch_loop import (BatchLoop,
                                                             GROUP_KEY,
                                                             MASK_KEY)
    from tensorforge.backend.pir.core import SIZE
    b = trip.builder
    bound = BatchLoop.indices_in(b)
    if not bound or GROUP_KEY not in bound:
        raise InternalError('a group\'s pointer outside the element group\'s '
                            'loop')
    group = bound[GROUP_KEY]
    e = b.op('add', SIZE, group, element, hint='e')
    held = bound[MASK_KEY](b, e)
    source = b.op('select', SIZE, held, e, group, hint='e')
    pointer = _element_pointer(b, context, trip.symbols[id(tensor)], source,
                               trip.section.dtype, writes=True)
    return pointer, held


def _input_issue(builder, section, first_warp):
    """The lane that issues the tile's bulk copies of I where the options
    ask for the elected one (`TileRows.inputs` `elect`): the lane
    `elect.sync` picks in the producer's first warp -- every lane of the
    warp here -- or None, each element's lane its own copies."""
    tile = section.tile
    if tile is None or tile.inputs != 'elect':
        return None
    picked = builder.rawexpr('tensorforge::electOne()', type_=BOOL,
                             hint='ie', uniform=Uniformity.LANE,
                             crosslane=True)
    return builder.op('and', BOOL, first_warp, picked, hint='ie')


def _input_issuers(builder, context, symbol, section, group, active_of,
                   source, lane, per_element, mine, issue, elements):
    """Who issues an input's bulk copies, and from where: `(pointer,
    base, predicate)`, a lane an element under `mine` -- its own element's
    pointer, its slot at `lane` elements -- or, `issue` the elected lane
    (`_input_issue`), the group's `elements` by it, each element's pointer
    loaded by each lane alike and its slot a number."""
    from tensorforge.backend.pir.core import SIZE
    if issue is None:
        pointer = _element_pointer(builder, context, symbol, source,
                                   section.dtype)
        return [(pointer, builder.op('mul', INDEX, lane, per_element,
                                     hint='b'), mine)]
    out = []
    for e in range(elements):
        element = builder.op('add', SIZE, group, e, hint='e')
        chosen = builder.op('select', SIZE, active_of(builder, element),
                            element, group, hint='e')
        out.append((_element_pointer(builder, context, symbol, chosen,
                                     section.dtype), e * per_element, issue))
    return out

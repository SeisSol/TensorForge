# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How the lowerings of a section address and read what they are handed:
indices that stay numbers where they are (`_index`), the storage index of a
cell (`_address`), an element's pointer (`_element_pointer`), the cells of a
box a lane takes (`_stored_cells`), an operator's nonzeros (`_sparse_read`)
and the factor of a scaled product (`_scalar`)."""

from __future__ import annotations

import re

from tensorforge.backend.pir.core import (BOOL, INDEX, BufferType, Effect,
                                          MemSpace, ScalarType, Uniformity)
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError


#: The longest contraction a lowering writes out rather than loops over.
UNROLL = 16

#: A global address as a pointer table holds it (`_Trip.publish`).
WORD = ScalarType(Datatype.I64)


def _hint(prefix: str, tensor) -> str:
    """A name for a buffer of `tensor` in the generated code."""
    return prefix + re.sub(r'\W', '', tensor.alias)


_FOLD = {'add': lambda x, y: x + y, 'sub': lambda x, y: x - y,
         'mul': lambda x, y: x * y, 'div': lambda x, y: x // y}


def _index(builder, op: str, x, y, hint: str):
    """`x op y` over indices: a number where both are, else a value --
    and nothing where the operation is the identity."""
    if isinstance(x, int) and isinstance(y, int):
        return _FOLD[op](x, y)
    if isinstance(y, int) and (y == 0 and op in ('add', 'sub')
                               or y == 1 and op == 'mul'):
        return x
    return builder.op(op, INDEX, x, y, hint=hint)


def _box_index(builder, row, col, lower, height):
    """The index of `(row, col)` in a box stored column by column from
    `lower`, `height` rows to a column."""
    r = _index(builder, 'sub', row, lower[0], 'r')
    c = _index(builder, 'sub', col, lower[1], 'c')
    return _index(builder, 'add', r, _index(builder, 'mul', c, height, 'c'),
                  'a')


def _address(builder, tensor, row, col):
    """The storage index of `(row, col)` of a dense tensor stored column by
    column over its bounding box -- what `Tensor.linear_index` reads --
    `row` and `col` values or numbers; or in its blocks of rows, where it
    is stored so (`Tensor.row_blocks`): `r mod rows + rows c + rows columns
    (r div rows)`, as `Symbol.build_address` addresses them."""
    lower = tuple(int(x) for x in tensor.bbox.lower())
    blocks = getattr(tensor, 'row_blocks', None)
    if blocks is None:
        return _box_index(builder, row, col, lower,
                          int(tensor.bbox.sizes()[0]))
    rows, columns = blocks
    r = _index(builder, 'sub', row, lower[0], 'r')
    c = _index(builder, 'sub', col, lower[1], 'c')
    block = _index(builder, 'div', r, rows, 'r')
    inside = _index(builder, 'add', _index(
        builder, 'sub', r, _index(builder, 'mul', block, rows, 'r'), 'r'),
        _index(builder, 'mul', c, rows, 'c'), 'a')
    return _index(builder, 'add', inside, _index(
        builder, 'mul', block, rows * columns, 'r'), 'a')


def _entry(tensor, index) -> int:
    """The place in an element's share of `tensor` that its entry `index` is
    stored at, axis by axis over the bounding box -- the pattern of a dense
    tensor counts over its shape, which may be larger --, or, of a sparse
    one, as its pattern numbers the entries."""
    if not tensor.is_dense():
        return int(tensor.linear_index(tuple(index)))
    at, stride = 0, 1
    for i, low, size in zip(index, tensor.bbox.lower(), tensor.bbox.sizes()):
        at += (int(i) - int(low)) * stride
        stride *= int(size)
    return at


def _split_address(builder, tensor, base, offset: int, bound: int, col):
    """`_address` of row `base + offset`, `base` a value below `bound` and
    `offset` a number.

    In blocks of more than `bound` rows (`Tensor.row_blocks`), the row is
    the offset's block and place in it, moved on by `base` -- into the next
    block where `base` reaches past the offset's: `base`, a number, and a
    select of `base` against a number, which the compiler keeps beside
    `base` where the quotient and the remainder of every row would each be
    a value of their own.  wgmma's D is the case (`_wgmma`): a lane's rows
    are `2 (lane % 4)` and a register's number, and the quotients and
    remainders, held across the batch loop, spilled.  Otherwise `_address`
    of the sum."""
    blocks = getattr(tensor, 'row_blocks', None)
    lower = tuple(int(x) for x in tensor.bbox.lower())
    first = offset - lower[0]
    if blocks is None or bound > blocks[0] or first < 0:
        return _address(builder, tensor, _index(builder, 'add', base, offset,
                                                'i'), col)
    rows, columns = blocks
    block, inside = divmod(first, rows)
    at = _index(builder, 'add', base, inside + rows * columns * block, 'r')
    edge = rows - inside
    if edge < bound:
        # `base` at `edge` or past it: the next block's first rows.
        at = _index(builder, 'add', at, builder.op(
            'select', INDEX, builder.op('ge', BOOL, base, edge, hint='r'),
            rows * columns - rows, 0, hint='r'), 'r')
    c = _index(builder, 'sub', col, lower[1], 'c')
    return _index(builder, 'add', at, _index(builder, 'mul', c, rows, 'c'),
                  'a')


def _as_float(builder, half):
    """A TF32 half's bits as the float shared memory stores them, without
    arithmetic."""
    from tensorforge.common.basic_types import Datatype
    return builder.rawexpr('__uint_as_float({0})', half,
                           type_=ScalarType(Datatype.F32), hint='h',
                           pure=True, movable=True)


def _element_pointer(builder, context, symbol, element, dtype,
                     writes=False, hinted=False):
    """Element `element`'s pointer to the operand of `symbol`, as the batch
    traversal binds a warp's own (`GetElementPtr._element_address`): what
    a producer's lane copies its element from -- or, `writes`, what the
    three roles' mma role adds an output's cells through (`_group_pointer`),
    the output's own pointer to the passes.  `hinted`, the compiler
    told that it is one into global memory (`Lexic.global_hint`)."""
    import types
    from tensorforge.backend.instructions.ptr_manip import GetElementPtr
    from tensorforge.common.helper import get_extra_offset_name
    bound = _bound(builder, symbol)
    if not isinstance(getattr(bound, 'type', None), BufferType):
        raise InternalError(f'{symbol.name}: no pointer bound in the body to '
                            f'read another element\'s like')
    # The kernel's parameter, whose name is the operand's: the symbol in
    # scope here is the warp's binding of it.
    param = types.SimpleNamespace(name=symbol.obj.name, obj=symbol.obj)
    address = GetElementPtr(context, param, None)._element_address(
        '{0}', f' + {get_extra_offset_name(param)}',
        symbol.obj.storage_volume())
    ctype = dtype.ctype()
    name = f'{_hint("e", symbol.obj)}_{builder.next_index()}'
    if writes:
        return builder.decl_expr(f'{ctype} *const {name}', address,
                                 bound.type, symbol, args=(element,),
                                 kind=Effect.READ, space=MemSpace.GLOBAL,
                                 hint=name, extern=name,
                                 alias_root=builder.alias_root(symbol))
    return builder.decl_expr(f'const {ctype} *const {name}', address,
                             bound.type, symbol, args=(element,),
                             kind=Effect.READ, space=MemSpace.GLOBAL,
                             hint=name, extern=name,
                             attrs=(('hinted', True),) if hinted else ())


def _table_pointer(builder, symbol, table, element, dtype):
    """Element `element`'s pointer to the input of `symbol` from the trip's
    table of the group's (`_InputChunks.table`, `TileRows.pointers`
    `trip`): its word read back as the pointer it is, which
    `_element_pointer` computes."""
    bound = _bound(builder, symbol)
    if not isinstance(getattr(bound, 'type', None), BufferType):
        raise InternalError(f'{symbol.name}: no pointer bound in the body to '
                            f'read another element\'s like')
    word = builder.load(table, element, type_=WORD, hint='p')
    ctype = dtype.ctype()
    name = f'{_hint("e", symbol.obj)}_{builder.next_index()}'
    return builder.decl_expr(f'const {ctype} *const {name}',
                             f'reinterpret_cast<const {ctype}*>({{0}})',
                             bound.type, symbol, args=(word,),
                             kind=Effect.READ, space=MemSpace.GLOBAL,
                             hint=name, extern=name)


def _bound(builder, symbol):
    """The global binding of a symbol in this body, or the symbol, which the
    builder resolves to it."""
    bound = symbol.pir_buffer(builder)
    return bound if bound is not None else symbol


def _as_word(trip, tensor, live=None):
    """The lane's pointer to the output `tensor` as a number (`WORD`), null
    where its element is masked -- or, handed that, where `live` is false."""
    b = trip.builder
    word = b.rawexpr('reinterpret_cast<int64_t>({0})',
                     _bound(b, trip.symbols[id(tensor)]), type_=WORD,
                     hint='p', pure=True, movable=True)
    live = trip.mask if live is None else live
    if live is not None:
        word = b.op('select', WORD, live, word, 0, hint='p')
    return word


def _of_word(trip, tensor, word, hinted=False):
    """A number (`_as_word`) as the binding it was, a pointer to the output
    `tensor` (`IRBuilder.decl_expr`); `hinted`, the compiler told that it is
    one into global memory (`Lexic.global_hint`)."""
    b = trip.builder
    symbol = trip.symbols[id(tensor)]
    bound = _bound(b, symbol)
    if not isinstance(getattr(bound, 'type', None), BufferType):
        raise InternalError(f'{tensor.alias}: no pointer bound in the body '
                            f'to read another element\'s like')
    ctype = trip.section.dtype.ctype()
    name = f'{_hint("e", tensor)}_{b.next_index()}'
    return b.decl_expr(f'{ctype} *const {name}',
                       f'reinterpret_cast<{ctype}*>({{0}})',
                       bound.type, symbol, args=(word,),
                       kind=Effect.READ, hint=name, extern=name,
                       alias_root=b.alias_root(symbol),
                       attrs=(('hinted', True),) if hinted else ())


def _positions(tensor) -> tuple:
    """Where each cell of a tensor stored sparse sits among its stored
    entries (`Tensor.linear_index`), column by column over its box -- the
    order `_address` counts in -- and -1 where the cell is not stored."""
    lower = [int(x) for x in tensor.bbox.lower()]
    sizes = [int(x) for x in tensor.bbox.sizes()]
    out = []
    for c in range(sizes[1]):
        for r in range(sizes[0]):
            cell = (lower[0] + r, lower[1] + c)
            out.append(int(tensor.linear_index(cell))
                       if tensor.spp.is_nz(cell) else -1)
    return tuple(out)


def _stored_cells(buffer) -> list:
    """The cells of an input stored sparse that its storage keeps, over the
    group's buffer's box: `(at, place)`, where the box holds the cell in an
    element's share of the buffer -- column by column over its pitch -- and
    its place among the stored entries (`_positions`).  What the producer
    copies of the input (`MultiElementSection._produce_copies`), and what
    `_sparse_read` reads of it without the ring."""
    tensor = buffer.tensor
    lower = [int(x) for x in tensor.bbox.lower()]
    height = int(tensor.bbox.sizes()[0])
    places = _positions(tensor)
    out = []
    for col in range(*buffer.cols):
        for row in range(*buffer.rows):
            place = places[(row - lower[0]) + (col - lower[1]) * height]
            if place >= 0:
                out.append(((row - buffer.rows[0])
                            + (col - buffer.cols[0]) * buffer.pitch, place))
    return out


def _sparse_read(builder, context, tables, source, tensor, index, fp,
                 uniform=None, hint='s'):
    """`tensor`'s cell at `index` -- its place in the box, column by column
    (`_address`) -- read from its compressed memory: where the table of the
    cells' places (`_positions`, a table of the generated file, which
    `tables` takes by name) puts it, and zero where the cell is not stored.
    An element's small operand stored sparse: SeisSol's `star` under its GPU
    memory layout keeps 24 of its 81 cells."""
    from tensorforge.plan.tables import module_table_name
    b = builder
    numbers = _positions(tensor)
    kwargs = {} if uniform is None else {'uniform': uniform}
    if isinstance(index, int):
        at = numbers[index]
        if at < 0:
            return b.const(0.0, fp)
        return b.load(source, at, type_=fp, hint=hint, **kwargs)
    name = module_table_name('mep', Datatype.I32, numbers)
    tables[name] = (Datatype.I32, numbers)
    context.module_tables[name] = numbers
    at = b.rawexpr(f'{name}[{{0}}]', index, type_=INDEX, pure=True,
                   movable=True, hint='p')
    stored = b.op('ge', BOOL, at, 0, hint='in')
    value = b.load(source, b.op('select', INDEX, stored, at, 0, hint='p'),
                   type_=fp, hint=hint, **kwargs)
    return b.op('select', fp, stored, value, b.const(0.0, fp), hint=hint)


def _scalar(trip, view):
    """A scaled copy's factor, or a scaled product's: its number where the
    description has it, one of the element's own (`element_group.
    own_number`), read once a trip, or the value the kernel is handed
    (`element_group.Role.SCALAR`)."""
    from tensorforge.plan.element_group import known_number, own_number
    b, tensor = trip.builder, view.tensor
    if own_number(view):
        at = tuple(int(x) for x in view.offset)
        key = ('number', id(tensor), at)
        if key not in trip.small:
            trip.small[key] = b.load(
                _bound(b, trip.symbols[id(tensor)]),
                _entry(tensor, at), type_=trip.fp,
                uniform=Uniformity.LANE, hint='c')
        return trip.small[key]
    if tensor.has_values():
        return b.const(known_number(view), trip.fp)
    # As `ScalarContractionInstruction` reads one: the number its binding
    # published in this body, else the parameter by its name.
    symbol = trip.symbols[id(tensor)]
    bound = symbol.pir_scalar(b)
    if bound is not None:
        return bound
    return b.rawexpr(symbol.name, type_=trip.fp, hint='s', pure=True,
                     movable=True)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
import enum
from typing import List, Tuple
from contextlib import contextmanager

from .abstract_instruction import AbstractInstruction
from tensorforge.common.context import Context
from tensorforge.common.helper import (get_extra_offset_name, get_slot_name,
                                       get_stride_name, Addressing)
from tensorforge.common.basic_types import (GeneralLexicon, DataFlowDirection,
                                            RUNTIME, Residence,
                                            element_addressing)
from tensorforge.common.exceptions import (GenerationError,
                                           InternalError)
from tensorforge.backend.pir.core import Access, Effect, Qual
from tensorforge.backend.pir.core import MemSpace
from tensorforge.backend.symbol import SymbolType, passed_by_value
from tensorforge.plan import stacking

class GetElementPtr(AbstractInstruction):
  def __init__(self,
               context: Context,
               src,
               dest,
               include_extra_offset=True,
               table=None,
               variant=None,
               hinted=False):
    super(GetElementPtr, self).__init__(context)
    self._src = src
    # Whether the compiler is told that a pointer read from the batch is one
    # into global memory (`Lexic.global_hint`).
    self._hinted = hinted
    # Where the base pointer is read from, when it is not the argument itself.
    # A run whose operand changes between iterations reaches it through a table
    # the kernel builds from arguments it already has, so only the *name* on
    # the right-hand side changes; the offsetting below is the same arithmetic
    # either way, and keeping it one expression is what makes a table-fed
    # operand indistinguishable downstream from an argument-fed one.
    self._table = table
    self._variant = variant
    self._dest = dest
    self._include_extra_offset = include_extra_offset
    # Whether the address is formed where something first asks for it, once a
    # region, and not here (`IRBuilder.bind_late`): of what only operations
    # under a condition touch, whose pointer most elements then do not read.
    self.late = False
    self._is_ready = True

  @property
  def dest(self):
    """The symbol it binds."""
    return self._dest

  #: Stands in for the element index while an address is being assembled.
  #:
  #: The index has to end up as an operand and the address around it is text,
  #: so the two are spliced somewhere.  Splicing on the *name* -- searching the
  #: finished address for `batchId0` -- would not do: a search cannot tell the
  #: index this binding was given from a longer name that happens to start
  #: alike, and it finds nothing at all for the offsets whose name the
  #: enclosing body does not bind.  A token no address can otherwise contain is
  #: the same splice without the search.
  _INDEX_HOLE = '\x00batchIndex\x00'

  #: Stands in for a merged run's counter while a table access is assembled.
  #:
  #: Same reason as the index's hole, and a sharper one: with the counter only
  #: in the text, a table access has no operand that varies with the loop, so
  #: `licm` would hoist it out of the loop that binds the counter -- to a place
  #: where the name is not in scope at all.
  _VARIANT_HOLE = '\x00variantIndex\x00'

  #: Stands in for a select chain the body made a value (`DeclareOperandTable`
  #: `.value`): the binding reads it as an operand, so it is ordered after the
  #: chain by the def-use edge, and a copy of the two for another iteration
  #: reads the copy of the chain.
  _TABLE_HOLE = '\x00operandTable\x00'

  #: Stands in for the element's entry of the index list where the loop reads
  #: it once as a value (`entry_value`).  The binding takes the value as its
  #: operand in place of the element: a pass that computes the binding again
  #: for another element computes the entry again with it, and one that
  #: carries the entry across the back edge hands the binding the carried one
  #: (`pir.wrap`).
  _ENTRY_HOLE = '\x00elementEntry\x00'

  def _member_accesses(self, writer):
    """The buffers this pass may touch beyond its source: any the table
    holds.

    The accesses the body makes go through the pointer bound here and name
    no member, so a shared member looks untouched between the write before
    the loop and the read after it -- and the allocator puts another buffer
    on its bytes (`pir.allocate`, `pir.layout_check`).  Which member a pass
    picks is the counter's business and not knowable here, so each of them
    is claimed, read and written.

    Declared on the binding itself (`decl_expr(also=...)`) and not on a
    statement of its own: an empty statement that says what it touches is
    either movable, and then it may drift away from what it is speaking
    for, or immovable, and then it is a wall the scheduler gives up at --
    74 % of what `tools/ir_opacity.py` calls blocking is exactly that.

    Named bases and not an access with no base: the second is what
    `allocate` reads as "touches everything" and would pin every buffer of
    the section.  This pins the table's own, which after rotation are
    `distance + 1` slots and not one per member -- four members of
    SeisSol's anelastic chain are two buffers, and both are genuinely
    occupied for the whole loop.

    Only rotation slots.  A table over kernel arguments names buffers the
    shared allocator does not place, so claiming them would say nothing;
    a table over *staged* members names shared buffers the loop already
    fences around, and claiming those moves the fence.
    """
    members = getattr(self._table, '_members', None) if self._table else None
    if not members or not hasattr(writer, 'decl_expr'):
      return ()
    out, seen = [], set()
    for member in members:
      if not getattr(member, 'rotation_slot', False):
        continue
      buffer = member.pir_buffer(writer)
      if buffer is None or id(buffer) in seen:
        continue
      seen.add(id(buffer))
      # With the effect *this* binding has, which the table's writability
      # states: a pass reads the slot the previous one wrote through one
      # hole and writes the slot the next will read through another, and
      # the two are separate bindings.  Claiming both of both would read
      # as a read before the write at the same position -- the layout
      # check sorts a statement's own reads ahead of its writes -- and
      # every rotation would report its first read as clobbered by
      # whatever shares the slot's bytes.
      #
      # The write is the half the layout check needs: without it the slot
      # looks clobbered and never rewritten before the epilogue reads it.
      # Sayable only because this is the rotation slots alone; said of a
      # staged member it moved the fence the loop depends on.
      #
      # A binding that is read *and* written -- the hole of an in-place
      # recurrence, `x += term` onto what the previous trip left, then
      # `y = x` into the other slot -- claims both.  With the write alone the
      # slot the next trip reads is never read as far as the allocator can
      # see: its value is written at the binding and dead there, and every
      # such slot of the run lands on the same bytes (LSW's slip1, slip2 and
      # its twelve imposed-state sums turned through one window and read
      # each other's values).
      if self._readonly():
        out.append((Effect.READ, buffer))
      else:
        if getattr(self._table, 'read', False):
          out.append((Effect.READ, buffer))
        out.append((Effect.WRITE, buffer))
    return tuple(out)

  def uses(self):
    """The source, and -- where the base comes from a table -- every member
    the table may hand over.

    Which member a pass picks is the counter's business and not knowable
    here, so all of them are touched as far as anything downstream is
    concerned.  That is what keeps a member alive across the loop: the
    accesses themselves go through the bound pointer and name no member,
    so without this the allocator sees a buffer written before the loop,
    read after it, and nothing in between -- and puts another buffer on
    its bytes (`pir.layout_check`).

    It is not as coarse as it sounds.  A table over temporaries holds
    `distance + 1` *slots*, not one entry per member
    (`Generator._rotate_members`): four members of SeisSol's anelastic
    chain resolve to two buffers, and both of those really are occupied for
    the whole loop -- one holds what a pass reads, the other what it
    writes, and they swap. A table over kernel arguments pins nothing at
    all, since those are not the shared allocator's to place.
    """
    out = list(super().uses())
    members = getattr(self._table, '_members', None) if self._table else None
    for member in members or ():
      if member not in out:
        out.append(member)
    return tuple(out)

  def batch_index(self) -> str:
    """The name this binding's element index goes by: the loop's own.

    A key rather than a spelling: the loop's bindings carry no `extern`, so
    what the emitted code calls the index is the IR's business, and the name
    is what a pass and a loop agree to call the same element.  A binding for
    another element is a pass's copy of this one (`pir.ahead.Clone`), given
    that element's index as an operand.
    """
    return f'{GeneralLexicon.BATCH_ID_NAME}0'

  def batch_value(self, writer):
    """The element index, as something this body can name as an operand.

    Two answers, and which one applies is decided by whether the loop is in
    this body -- not by which element is wanted.

    Where it is, the loop's own binding: the value carries a def-use edge back
    to the statement computing the index, which is what stops `licm` hoisting
    an address out of the loop that defines what it reads, and what gives
    `substitute` something to rewrite when a pass moves this binding to
    another element.  An index the loop does *not* bind is an error here
    rather than a name resolved against whatever is in scope -- `batchId1`
    outside a loop that binds no lookahead is the prologue's binding, a
    different element, and reading it would address the wrong one and
    compile.

    Where the loop is elsewhere, the seam: a value standing for a name bound
    outside this body.  No edge -- there is nothing here to have an edge to --
    but the index is an operand rather than text, so the address stops having
    an element spelled into it.  This is what every binding gets when a body
    is one macro instruction wide.

    `None` where the index is not named `batchId<something>`, which nothing
    produces today; the address then keeps the name as text rather than the
    emitter being asked to bind one it knows nothing about.
    """
    from .batch_loop import BatchLoop
    if not hasattr(writer, 'batch_id'):
      return None
    name = self.batch_index()
    bound = BatchLoop.indices_in(writer)
    if bound is not None:
      value = bound.get(name)
      if value is None:
        raise InternalError(
            f'{self._dest.name} addresses element `{name}`, which the loop in '
            f'this body does not bind (it binds '
            f'{", ".join(sorted(bound)) or "nothing"})')
      return value
    prefix = GeneralLexicon.BATCH_ID_NAME
    if not name.startswith(prefix):
      return None
    return writer.batch_id(name[len(prefix):])

  def _splice_index(self, writer, text: str):
    """`(text, args)`, with the hole turned into an operand where there is one.

    The escaping and the placeholder happen in one pass because they cannot be
    ordered: escaping afterwards turns the `{0}` this writes into `{{0}}`, and
    escaping before means the hole has to survive it, which it only does by
    containing no braces -- true of this hole and not something a caller should
    have to know.
    """
    escaped = text.replace('{', '{{').replace('}', '}}')
    args = []
    for hole, value, name in ((self._INDEX_HOLE, self.batch_value(writer)
                               if self._INDEX_HOLE in escaped else None,
                               self.batch_index),
                              (self._VARIANT_HOLE, self.variant_value(writer)
                               if self._VARIANT_HOLE in escaped else None,
                               lambda: str(self._variant)),
                              (self._TABLE_HOLE, self._table.value(writer)
                               if self._TABLE_HOLE in escaped else None,
                               lambda: self._table.name),
                              (self._ENTRY_HOLE, self.entry_value(writer)
                               if self._ENTRY_HOLE in escaped else None,
                               lambda: self.list_entry(self.batch_index()))):
      if hole not in escaped:
        continue
      if value is None:
        escaped = escaped.replace(hole, name())
      else:
        escaped = escaped.replace(hole, f'{{{len(args)}}}')
        args.append(value)
    return escaped, tuple(args)

  def _as_text(self, rhs: str) -> str:
    """The right-hand side with its holes spelled out, for an emitter that
    takes no operands."""
    out = (rhs.replace(self._ENTRY_HOLE, self.list_entry(self.batch_index()))
           .replace(self._INDEX_HOLE, self.batch_index())
           .replace(self._VARIANT_HOLE, str(self._variant)))
    if self._table is not None:
      out = out.replace(self._TABLE_HOLE, self._table.name)
    return out

  def variant_value(self, writer):
    """The counter of the merged run this binding belongs to, as an operand.

    `None` where the run's loop is not the one open here, or where it does not
    publish a value -- an unrolled emission, say. The access then keeps the
    name as text.
    """
    if self._variant is None:
      return None
    return VariantLoop.counter_value(writer, self._variant)

  def dereferences_the_batch(self) -> bool:
    """Does computing this address read memory indexed by the element?

    `Addressing.PTR_BASED` does: the source is an array of pointers and the
    address is `&m[batchId][off]`, which loads `m[batchId]` before offsetting
    it.  So do the indexed kinds, which read the element's entry of the index
    list first, and `INDEXED_POINTER` then the pointer it names.  Strided
    addressing and the batch-invariant modes do not -- the right-hand side is
    arithmetic on a base the caller passed in.

    The distinction decides whether this binding may be emitted outside the
    per-element flag guard.  A masked element is one the caller told us not to
    process, and nothing in the interface promises its pointer is valid to
    dereference; an element whose *index* is merely multiplied by a stride
    carries no such promise to break.  An index list's entry for a masked
    element is held to nothing either, so an indexed address is followed
    under the same guard; and so is a member of a family, which the element
    says by a number of its own.
    """
    addressing = getattr(self._src.obj, 'addressing', None)
    return addressing is not None and addressing.follows_pointer()

  def _reads_pointer(self) -> bool:
    """Whether an element's address is a pointer read from memory -- the
    launch's array of them, or a table of the kernel's own -- and not one
    made from an argument, which the compiler knows to be global."""
    addressing = getattr(self._src.obj, 'addressing', None)
    selection = getattr(self._src.obj, 'selection', None)
    if selection is not None:
      addressing = selection.family.addressing
    return self.dereferences_the_batch() and (
        self._table is not None or addressing.to_pointer() == '**')

  def _indexed(self) -> bool:
    """Whether this binding reads the launch's index list."""
    addressing = getattr(self._src.obj, 'addressing', None)
    return addressing is not None and addressing.indexed()

  def reads_index_list(self) -> bool:
    """Whether the address this binds is reached through the launch's index
    list: an operand of an indexed kind bound from its argument.  A binding
    that selects from a table reads the members' bindings, which have read
    the list already."""
    return self._table is None and self._indexed()

  def entry_value(self, writer, e: int = 0):
    """The element's entry of the index list -- element `e`'s of a stack --
    as the value the loop around this body reads it into
    (`BatchLoop._bind_entries`), or None where the loop reads none: the
    address then reads the list itself, as text.

    One read for every address of the element, where each address reading
    its own would be one each -- and a value, which a pass that carries the
    entry across the back edge can replace by the carried one
    (`pir.wrap`)."""
    if not self.reads_index_list() or not hasattr(writer, 'decl_expr'):
      return None
    from .batch_loop import BatchLoop
    bound = BatchLoop.indices_in(writer)
    if not bound:
      return None
    return bound.get(stacking.entry_key(e))

  @staticmethod
  def list_entry(element: str) -> str:
    """The entry of the launch's index list for `element`, widened before
    anything multiplies it: the list holds 32-bit indices, and a cell index
    times a stride overflows 32 bits long before memory runs out."""
    return (f'static_cast<size_t>('
            f'{GeneralLexicon.ELEMENT_INDICES}[{element}])')

  def _element_address(self, element: str, extra: str, volume,
                       index: str = None) -> str:
    """The address of the data of element `element` (text), for every kind
    that reaches an element of the batch, `extra` behind it: the operand's
    extra offset (`extra_offset`) or empty.

    `volume` is the default stride, one element's storage.  Where the
    parameters are the defaults this is the text each kind always had, down
    to the byte; a stride, an offset or a slot of the operand's own
    (`ElementAddressing`) is spliced in as a number, or as the parameter that
    carries it where it is bound at run time.

    `index` spells the element's entry of the index list where the loop has
    read it into a value (`entry_value`); None reads it from the list here.
    """
    obj = self._src.obj
    params = element_addressing(obj.addressing)
    kind = params.kind
    if kind is Addressing.SELECTED:
      return self._member_address(element, params.offset)
    sub = obj.get_offset_to_first_element()
    offset = f' + {params.offset}' if params.offset else ''
    if index is None and kind.indexed():
      index = self.list_entry(element)
    if kind in (Addressing.STRIDED, Addressing.INDEXED):
      if params.stride is None:
        stride = f'{volume}'
      elif params.stride is RUNTIME:
        stride = self.parameter(get_stride_name)
      else:
        stride = f'{params.stride}'
      at = element if kind is Addressing.STRIDED else index
      return (f'&{self.source_name()}[{at} * {stride} + '
              f'{sub}{offset}{extra}]')
    if kind is Addressing.PTR_BASED:
      entry = element
    elif kind is Addressing.INDEXED_POINTER:
      entry = index
      if params.slots != 1:
        entry = f'{entry} * {params.slots}'
      if params.slot is RUNTIME:
        entry = f'{entry} + {self.parameter(get_slot_name)}'
      elif params.slot:
        entry = f'{entry} + {params.slot}'
    else:
      raise InternalError(f'{self._src.name}: no element address for '
                          f'{obj.addressing}')
    source = self._context.target.lexic.batch_source(self.source_name())
    address = f'&{source}[{entry}][{sub}{offset}{extra}]'
    if getattr(obj, 'optional', False):
      # Null as it stands in the table, whatever would be added to it.
      return self._element_pointer(
          f'({source}[{entry}] != nullptr ? {address} : nullptr)')
    coherent = self._coherent_entry(f'{source}[{entry}]')
    if coherent is not None:
      return self._element_pointer(f'({coherent} + ({sub}{offset}{extra}))')
    return self._element_pointer(address)

  def _member_address(self, element: str, offset: int) -> str:
    """The address of the member that element `element` chooses
    (`selection.Selection`): that of the family, the element's own where each
    has one, and from there as many members on as the element's number says.

    All of it one expression of the element's index, as an address read from
    the batch's pointers is: a pass that computes the binding again for
    another element computes the number again with it.  Two members chosen by
    one number read it twice, and the compiler once: nothing the kernel
    writes is between the two."""
    selection = self._src.obj.selection
    steps = [f'{number_of(self._context, choice.number, element)} * '
             f'{choice.apart}' for choice in selection.by]
    steps += [str(offset)] if offset else []
    family = _beside(self._context, selection.family)
    if selection.family.addressing.per_element():
      return family._element_address(
          element, family.extra_offset() + ' + '.join(['', *steps]),
          selection.family.storage_volume())
    at = selection.family.get_offset_to_first_element()
    return f'&{family.source_name()}[{" + ".join([*steps, at])}]'

  def _number(self, view, element: str) -> str:
    """The number that `view`, one entry of this operand, has for element
    `element`, widened before anything multiplies it (`list_entry`)."""
    from tensorforge.common.matrix.selection import cell
    tensor = view.tensor
    box, at, apart = tensor.get_bbox(), 0, 1
    for entry, lower, size in zip(cell(view), box.lower(), box.sizes()):
      at += (entry - int(lower)) * apart
      apart *= int(size)
    if tensor.has_values() and (tensor.residence is Residence.CODE
                                or tensor.addressing == Addressing.SCALAR):
      # In the code itself: nothing is passed to read it from.
      value = str(int(tensor.get_values()[cell(view)]))
    elif tensor.addressing == Addressing.SCALAR:
      value = self.source_name()
    elif tensor.addressing == Addressing.NONE:
      value = f'{self.source_name()}[{at}]'
    else:
      address = self._element_address(
          element, self.extra_offset() + (f' + {at}' if at else ''),
          tensor.storage_volume())
      # what `&m[...]` is the address of, or behind any other expression
      value = (address[1:] if address.startswith('&') else f'*{address}')
    return f'static_cast<size_t>({value})'

  def _coherent_entry(self, entry: str):
    """`entry`, the element's pointer in its table, read through the
    coherent path, or None to read it as the table is declared
    (`Options.coherent_pointers`): for an operand the kernel writes, outside
    a merged run's tables, where the target spells such a read
    (`Lexic.coherent_entry`).  ptxas may move a read-only load down to the
    pointer's first use, which for an output is its store.  Under `auto`
    from compute capability 10 on: there ptxas compiles the coherent read to
    the loop the read-only one has, and sm_90a's does not move the
    read-only loads but takes address arithmetic for the coherent ones.  And
    under `auto` for an output the kernel assigns (`Tensor.assigned`): one it
    only accumulates into is read for its accumulation, where ptxas keeps
    its pointer, and `Options.wrap_outputs` may take that read a trip
    ahead, for which the next element's pointer is read through L2 when
    coherent (GB200: the o5 / o6 F64 neighboringFlux[0] 0.775 / 0.827 with
    the read ahead, 0.826 / 0.882 with its pointer coherent too)."""
    from tensorforge.common.options import coherent_pointers_mode
    mode = coherent_pointers_mode(getattr(self._context.get_user_options(),
                                          'coherent_pointers', False))
    if mode == 'never':
      return None
    hw = self._context.target.hw
    if mode == 'auto' and not (str(hw.vendor).lower() == 'nvidia'
                               and (hw.sm_level() or 0) >= 100):
      return None
    obj = self._src.obj
    if self._table is not None or obj.direction == DataFlowDirection.SOURCE:
      return None
    if mode == 'auto' and not getattr(obj, 'assigned', False):
      return None
    datatype = self._fp_as_str if obj.datatype is None else obj.datatype
    return self._context.target.lexic.coherent_entry(entry, datatype)

  def _alias_root(self):
    """What the accesses through this binding are recorded against.

    The source, as for any binding -- unless the binding selects from a table
    whose members another table of the run shares and writes through
    (`VariantLoop._join_tables`).  Then the class both tables are given: a
    read through one pointer and a write through the other may meet, on this
    trip or the next, and every pass has to see one buffer in them.
    """
    base = self._table.base if self._table is not None else None
    return self._src if base is None else base

  def _element_pointer(self, address: str) -> str:
    """`&m[batchId][off]`, read as the wave's where the build reads the row
    so (`Generator._wave_uniform_row`).

    The row makes the index the same on every lane of a wave, and the
    address of the slot with it -- but the slot is read from memory, and the
    compiler loads it with a vector load where it cannot prove the array
    unwritten.  The pointer then lands in vector registers, and a load that
    could take it as its base gets a copy into a scalar register in front of
    it, again before every load of the element.  Read once as the wave's, it
    is in a scalar register from the start.
    """
    lexic = self._context.target.lexic
    lanes = getattr(lexic, 'wave_row_lanes', None)
    if not lanes:
      return address
    return lexic.first_lane(address, lanes)

  def parameter(self, name) -> str:
    """What the right-hand side reads a parameter out of that comes with the
    base pointer, `name` its name's spelling (`get_extra_offset_name`)."""
    return name(self._src)

  def extra_offset(self) -> str:
    """What an element's address ends in for the operand's extra offset:
    ` + mN_extraOffset`, or nothing where the launcher has added it to the
    pointer that it hands the kernel (`Addressing.one_pointer`)."""
    if self._src.obj.addressing.one_pointer():
      return ''
    return f' + {self.parameter(get_extra_offset_name)}'

  def source_name(self) -> str:
    """What the right-hand side reads the base pointer out of."""
    if self._table is None:
      return self._src.name
    if self._table.form is TableForm.SELECT:
      return self._TABLE_HOLE
    return self._table.access(self._VARIANT_HOLE)

  def _pointer_type(self, datatype, const_mod: str,
                    restrict: bool = True) -> str:
    """The type of this binding, as the backend spells a pointer into global.

    One place for all four addressing modes, and the reason is not tidiness:
    on AMD the address space sits in the pointer's type, so four spellings
    could declare a generic pointer in three modes where the fourth casts to a
    space-qualified one -- the same binding, two types, decided by nothing but
    which mode the operand happens to use.  Asking the lexic makes them agree,
    and makes the space something a pass can reproduce when it declares a copy
    of the value instead of losing it to `auto`.

    A batch-constant operand the kernel only reads is spelled in the constant
    space (`KernelParam.of_symbol` says why).  Only the spelling: where a
    backend names no spaces it is the same text, and the IR keeps calling it
    global, which is what the loads and their ordering care about.

    One passed by value is spelled in no space at all.  Its elements are
    where the argument is, and that is not always the argument segment: a
    read at an index the compiler cannot resolve takes the struct's address,
    and clang then copies it into private memory first.  Cast into the
    constant space, that private address faults on gfx1150; generic, the
    compiler infers whichever space it is.
    """
    readonly = self._readonly()
    if passed_by_value(self._src):
      space = None
    elif self._space() is MemSpace.SHARED:
      space = MemSpace.SHARED
    elif readonly and self._src.obj.addressing == Addressing.NONE:
      space = MemSpace.CONSTANT
    else:
      space = MemSpace.GLOBAL
    return self._context.target.lexic.pointer_type(
        f'{datatype}', space, readonly=readonly,
        restrict=restrict, const=bool(const_mod))

  def _readonly(self) -> bool:
    """Whether nothing is written through this binding."""
    if self._table is not None:
      # Whatever the stand-in's direction says, the table is what it is read
      # out of: a writable binding over a `const` table does not compile.
      return not self._table.writable
    return self._src.obj.direction == DataFlowDirection.SOURCE

  def _space(self) -> MemSpace:
    """The space this binding addresses.

    A binding names an element's data and that is in global memory -- except
    where a merged run selects it from a table of *slots*, which are shared
    buffers the run's carried family turns through
    (`Generator._rotate_members`).  Then the pointer is into shared memory,
    and saying global would have the access model check it against a base
    that is not, and the emitter read it in the wrong space.
    """
    return (MemSpace.SHARED
            if self._dest.stype is SymbolType.SharedMem else MemSpace.GLOBAL)

  def _declarator(self, datatype, const_mod: str) -> str:
    # Not `restrict` on a rotation slot's binding.  The holes of one family
    # select out of one set of slots, and the promise would be false as soon
    # as two of them land on the same buffer -- which is every trip once the
    # family turns through a single slot, and the whole point of carrying
    # the value is that another name for it is live.  Nor on a binding whose
    # table shares members with another one written through
    # (`_alias_root`): the pointer for the next trip reaches what this trip
    # writes, and both are live at once.
    restrict = (self._space() is not MemSpace.SHARED
                and self._alias_root() is self._src)
    return (f'{self._pointer_type(datatype, const_mod, restrict=restrict)} '
            f'{self._dest.name}')

  def _coerce(self, datatype, const_mod: str, rhs: str) -> str:
    """Bring an address into the space the declaration claims for it.

    The right-hand side is arithmetic on a kernel argument, which is generic;
    a space-qualified pointer is reached from one only through a cast, and the
    conversion the other way is the implicit one.  So the cast follows the
    declared type rather than a branch on the vendor: where the backend spells
    no space this is the identity.

    Note for AMD that this applies to every addressing mode, not to
    `PTR_BASED` alone.  That is the consistent answer -- all of these point
    into global memory -- but claiming the space tells the compiler something,
    beyond how the pointer is spelled, and it wants a measurement before it is
    taken as settled.
    """
    cast = self._pointer_type(datatype, '')
    if '<' not in cast:
      return rhs
    return f'({cast}){rhs}'

  def gen_ir(self, writer):
    if self.late:
      writer.bind_late(self._dest.name, self._bind)
    else:
      self._bind(writer)

  def _bind(self, writer):
    if self._table is not None and stacking.factor(self._src.obj) > 1:
      self._gen_stacked_table(writer)
      return
    if self._table is not None:
      # The table's members are the bindings the prologue already made, so
      # they carry the element offset.  Offsetting again would apply it twice;
      # what varies between iterations is which of them to take, and that is
      # the whole of it.
      datatype = self._fp_as_str if self._src.obj.datatype is None else self._src.obj.datatype
      if self._src.obj.addressing == Addressing.SCALAR:
        # A table over scalars selects a value, and the binding is that value.
        self._emit_binding(writer, f'{datatype} {self._dest.name}',
                           self.source_name(), scalar=True)
        return
      lhs = self._declarator(datatype, 'const')
      # The table is declared generic -- its members may come from either
      # space and a select over them decays -- so the binding casts back into
      # the space it claims, as every other addressing mode does (`_coerce`).
      self._emit_binding(writer, lhs,
                         self._coerce(datatype, 'const', self.source_name()),
                         also=self._member_accesses(writer))
      return

    batch_obj = self._src.obj
    batch_addressing = batch_obj.addressing

    if stacking.factor(batch_obj) > 1:
      self._gen_stacked(writer)
      return

    extra_offset = self.extra_offset() if self._include_extra_offset else ''

    datatype = self._fp_as_str if self._src.obj.datatype is None else self._src.obj.datatype

    const_mod = 'const'

    if batch_addressing.per_element():
      # The default stride is the *stored* volume, i.e. prod(upper - lower),
      # not prod(shape).
      entry = (self._ENTRY_HOLE if self.entry_value(writer) is not None
               else None)
      rhs = self._coerce(datatype, const_mod, self._element_address(
          self._INDEX_HOLE, extra_offset, batch_obj.storage_volume(), entry))
      lhs = self._declarator(datatype, const_mod)
    elif batch_addressing == Addressing.NONE:
      address = f'{batch_obj.get_offset_to_first_element()}'
      rhs = self._coerce(datatype, const_mod, f'&{self.source_name()}[{address}]')
      lhs = self._declarator(datatype, const_mod)
    elif batch_addressing == Addressing.SCALAR:
      rhs = f'{self.source_name()}'
      lhs = f'{datatype} {self._dest.name}'
    else:
      raise GenerationError(f'unknown addressing of {self._src.name}, given '
                            f'{batch_addressing}')

    self._emit_binding(writer, lhs, rhs,
                       scalar=batch_addressing == Addressing.SCALAR)

  def _gen_stacked_table(self, writer) -> None:
    """The stand-in of a merged run over stacked members: a pointer per
    element of the stack, each the table's chain for that element
    (`DeclareOperandTable._declare_chains`)."""
    chains = self._table.value(writer)
    if not isinstance(chains, tuple):
      raise InternalError(f'{self._dest.name}: a stacked stand-in over a '
                          f'table that holds no chain per element')
    from tensorforge.backend.pir.core import BufferType
    obj = self._src.obj
    datatype = self._fp_as_str if obj.datatype is None else obj.datatype
    readonly = not self._table.writable
    root = self._alias_root()
    # `restrict` as `_declarator` grants it: not where the members are also
    # reached through a table written through.
    restrict = readonly and root is self._src
    values = []
    for e, chain in enumerate(chains):
      name = f'{self._dest.name}_s{e}'
      values.append(writer.decl_expr(
          f'{self._pointer_type(datatype, "const", restrict)} {name}',
          self._coerce(datatype, 'const', '{0}'),
          BufferType(self._dest.get_fptype(), chain.type.shape, MemSpace.GLOBAL,
                     readonly=readonly),
          self._src, args=(chain,), kind=Effect.READ, hint=name, extern=name,
          alias_root=root))
    self._dest.set_pir_stack(writer, values,
                             self._pointer_type(datatype, 'const', restrict),
                             [f'{self._dest.name}_s{e}'
                              for e in range(len(values))])

  def _gen_stacked(self, writer) -> None:
    """A pointer per element of the stack (`Options.stack_elements`).

    An element owns its memory, and under `Addressing.PTR_BASED` two
    elements' memory is two allocations: there is no stride from one to the
    other, so the stack's last axis picks a pointer rather than adding to an
    address (`Symbol.stacked_binding`).  Each pointer is the element's own
    where the element is one to write (`BatchLoop._stack_actives`), and
    otherwise the first such element's of the stack -- an element past the
    end of the batch has no pointer to read, and one its flag masks a
    pointer nothing promises is valid -- or the stack's first element's where
    there is none, which is in the batch.  Strided addressing reads the same
    elements, for uniformity: the stride would reach an element past the end.

    The stack's index and the masks are operands, so a pass that moves a
    transfer to another stack (`pir.ahead.Clone`) computes these again for
    it as it does a single element's pointer.  Through the index list, the
    operand is the element's entry where the loop reads it into a value
    (`entry_value`): the element it is the entry of is picked there, the
    same way.
    """
    from .batch_loop import BatchLoop
    obj = self._src.obj
    k = stacking.factor(obj)
    if not hasattr(writer, 'decl_expr'):
      raise InternalError(f'{self._dest.name}: a stack of elements is bound in '
                          f'a body built as IR')
    stack = self.batch_value(writer)
    bound = BatchLoop.indices_in(writer) or {}
    actives = [bound.get(stacking.mask_key(e)) for e in range(k)]
    if stack is None or any(a is None for a in actives):
      raise InternalError(f'{self._dest.name}: a stack of elements is bound '
                          f'where its loop binds no masks for it')
    datatype = self._fp_as_str if obj.datatype is None else obj.datatype
    extra = self.extra_offset() if self._include_extra_offset else ''
    volume = obj.storage_volume() // k
    from tensorforge.backend.pir.core import BufferType
    values = []
    if not obj.addressing.per_element():
      raise InternalError(f'{self._src.name}: stacked, and the batch shares '
                          f'it ({obj.addressing})')
    for e in range(k):
      entry = self.entry_value(writer, e)
      if entry is None:
        # `{0}` the stack's index, `{1 + e}` element `e`'s mask.
        rhs = self._element_address(stacking.element(k, e), extra, volume)
        args = (stack, *actives)
      else:
        rhs = self._element_address('', extra, volume, '{0}')
        args = (entry,)
      name = f'{self._dest.name}_s{e}'
      readonly = obj.direction == DataFlowDirection.SOURCE
      lhs = f'{self._pointer_type(datatype, "const", readonly)} {name}'
      rhs = self._coerce(datatype, 'const', rhs)
      values.append(writer.decl_expr(
          lhs, rhs, BufferType(self._dest.get_fptype(),
                               (self._extent() // k,), MemSpace.GLOBAL,
                               readonly=readonly),
          self._src, args=args, kind=Effect.READ, hint=name,
          extern=name, alias_root=self._src,
          attrs=((('element_pointer', True),)
                 if self.dereferences_the_batch() else ())
          + ((('indexed', True),) if self._indexed() else ()),
          quals=(Qual.RESTRICT,) if readonly else ()))
    # Not `restrict` where the operand is written: the pointers of an element
    # the stack lacks are its first element's, so two of them reach the same
    # memory, and one writes through it (as `_emit_binding` says of a clone).
    self._dest.set_pir_stack(
        writer, values,
        self._pointer_type(datatype, 'const',
                           obj.direction == DataFlowDirection.SOURCE),
        [f'{self._dest.name}_s{e}' for e in range(k)])

  def _emit_binding(self, writer, lhs: str, rhs: str,
                    scalar: bool = False, also=()) -> None:
    """The binding, as a definition rather than a statement.

    A bare statement is `Effect.UNKNOWN`, so it conflicts with every access
    in the body and pins everything on both sides of it.  That matters here
    rather than in the abstract: a pass moving a transfer moves it past the
    statements between it and its consumer, and a binding that conflicts
    with everything is a wall in the middle of exactly that stretch.

    Declaring only its accesses would make it reorderable but leave it
    nameless, so it would have to stay pinned anyway: a consumer reading
    `glb_m1` would do so through text the IR cannot see, and letting the
    binding sink below one would compile to a use before its definition.
    Producing a *value* is what removes that reason -- the def-use edge
    exists, so the scheduler knows the distance it may not close.

    The declarator stays text.  `const float *const __restrict__ p` and the
    AMD `auto p` with its type inside a cast are not renderable from a type,
    and teaching the emitter a declarator grammar for one caller would buy
    nothing the value does not already buy.

    What it touches is the batch handle it reads.  Strided addressing does not
    even do that -- the right-hand side is address arithmetic and reaches no
    memory -- but `Addressing.PTR_BASED` reads `m1[batchId]` out of the
    pointer array, so declaring the read covers both.  The accesses are
    recorded against `self._src`, not against the value: `may_alias` treats
    distinct bases as never aliasing, and a window that claimed its own
    identity would let a write through the underlying buffer reorder past a
    read through the window.

    `scalar` says the binding *is* the number rather than addressing one --
    `Addressing.SCALAR`, whose pointer type is the empty string.  Then the
    value is typed as a scalar and published on the symbol's scalar field, so
    a reader takes a number where a number is what the text holds.  Only that
    addressing: a scalar that varies per element is a buffer of one number,
    read through an address like any other operand, and typing it here as a
    value would say it is the same for every element.

    An element's own pointer is read through the row, and where each
    multiplication of a group reads its row as the wave's
    (`BatchLoop._rows_per_mult`), it says so: `pir.rows` gives each
    multiplication a copy of it.
    """
    if hasattr(writer, 'decl_expr'):
      from tensorforge.backend.pir.core import BufferType, ScalarType
      # Name the element index as an operand.  The address is
      # `&m2[batchId0 * 324 + ...]`, and with the element only in the text a
      # pass that moves this binding to another one would have nothing to
      # substitute -- `wrap_loads` could not advance a transfer that reads
      # through it.
      text, args = self._splice_index(writer, rhs)
      owns = self.dereferences_the_batch()
      per_mult = (owns and getattr(self._context.target.lexic,
                                   'rows_per_mult', False))
      # A window onto a permuted buffer is permuted.  The swizzle lives on
      # the storage's type, and a second name for it built without one would
      # write where the first name's readers do not look -- which for a
      # rotation slot is every read the loop makes.
      swizzle = (writer.swizzle_of(self._src)
                 if self._space() is MemSpace.SHARED
                 and hasattr(writer, 'swizzle_of') else None)
      type_ = (ScalarType(self._dest.get_fptype()) if scalar else
               BufferType(self._dest.get_fptype(), (self._extent(),),
                          self._space(), swizzle,
                          readonly=self._readonly()))
      root = self._alias_root()
      value = writer.decl_expr(
          lhs, text, type_, self._src,
          also=also, args=args, kind=Effect.READ, hint=self._dest.name,
          extern=self._dest.name, alias_root=root,
          # What the declared read cannot say: strided addressing reads
          # nothing and declares the read all the same, so only this tells a
          # pass that the address is a pointer of the element's own, valid to
          # follow for an element the caller did not mask.
          attrs=((('element_pointer', True),) if owns else ())
          + ((('hinted', True),) if self._hinted and self._reads_pointer()
             else ())
          + ((('per_mult', True),) if per_mult else ())
          # What `element_pointer` does not say: the address reads the
          # index list and not an array of pointers, so a hint for the
          # successor's entry of the array (`pir.prefetch`) has none to ask
          # for.
          + ((('indexed', True),) if self._indexed() else ())
          # Where the next element's hint for it is by 2D block prefetches
          # (`Options.sycl_element_prefetch`).
          + self._prefetch2d_attr(),
          # Only where nothing is written through it.  `restrict` promises
          # that what this pointer reaches is reached through no other in
          # scope, and a pass may clone this computation for the next element
          # while the original is still live -- two pointers into one buffer,
          # which is a promise kept as long as both only read and broken the
          # moment one writes.  A pointer whose table shares members with a
          # table written through breaks it the same way: the clone for the
          # next trip reaches what this trip writes.
          quals=(() if scalar else
                 (Qual.RESTRICT,)
                 if self._src.obj.direction == DataFlowDirection.SOURCE
                 and root is self._src
                 else ()))
      if scalar:
        self._dest.set_pir_scalar(writer, value)
      else:
        self._dest.set_pir_buffer(writer, value)
    else:
      writer(f'{lhs} = {self._as_text(rhs)};')

  def _prefetch2d_attr(self) -> tuple:
    """`(('prefetch2d', True),)` where the next element's hint for what the
    binding reaches is by 2D block prefetches over its storage
    (`Options.sycl_element_prefetch`, `pir.prefetch`): an operand the
    element blocks take, one with an element surface; else nothing."""
    from .memory import element_blocks
    opts = self._context.get_user_options()
    if (not getattr(opts, 'sycl_element_prefetch', False)
        or not element_blocks.asked(self._context)
        or element_blocks.target_refusal(self._context) is not None):
      return ()
    if element_blocks.surface(self._dest) is None:
      return ()
    return (('prefetch2d', True),)

  def _extent(self) -> int:
    """How many elements the reads through this binding reach: one batch
    element of the operand, as it is stored.

    The reads name the binding as their buffer (`IRBuilder.load`), so its
    type is what a lowering asks how far a run of them may go -- the explicit
    vector merges consecutive reads into one message only inside the buffer
    -- and how far a hint for the element reaches (`pir.prefetch`).  The
    extent is the one the operand would have answered: its storage where it
    is stored in an order of its own, compressed where it is sparse, its view
    otherwise.

    A merged run's stand-in is stored nowhere.  It is bound to the member a
    trip has, and reaches as far as the longest of them is stored: an order
    of their own is stated on the members alone, the stand-in has the
    addressing of it and the box (`_offer_simt_order`).  At the length of the
    box, a copy of the member in shared memory (`pir.shards`) and a resource
    over it (`pir.buffers`) ended ahead of what the loads read.
    """
    obj = self._dest.obj
    stored = [int(tensor.storage_volume())
              for tensor in (obj, *getattr(obj, 'variant_members', ()))
              if getattr(tensor, 'storage_order', None) is not None
              or not getattr(tensor, 'is_dense', lambda: True)()]
    if stored:
      return max(stored)
    view = self._dest.data_view
    shape = getattr(view, 'shape', None) if view is not None else None
    extent = 1
    for dim in shape or ():
      extent *= int(dim)
    return extent

  def defs(self):
    return (self._dest,)

  def uses(self):
    return (self._src,)

  def __str__(self) -> str:
    return (f'{self._dest.name} = getelementptr_b2g {self._src.name} '
            f'[{self.batch_index()}];')


class TableForm(enum.Enum):
  """How a run reaches the member its counter names.

  `SELECT` is a chain of conditionals collapsing to one pointer.  The counter
  is uniform, so each step is a scalar select on both vendors and nothing is
  stored anywhere; the chain is `n - 1` selects long, which is why it is the
  choice for a handful of members and not for many.

  `ARRAY` is an initialized array indexed by the counter.  Constant in the
  length of the run, and it pays for that by being *memory*: an array with a
  dynamic index cannot be promoted out of its allocation, so it lands in the
  per-thread space -- `.local` on NVIDIA, scratch on AMD -- where every thread
  in the block builds and holds its own copy of one set of pointers, and where
  on AMD the allocation alone can cost occupancy.

  `PARAM` is neither: the table is a kernel parameter the caller fills, so the
  members never appear as separate arguments and the read comes from the space
  kernel arguments already live in -- broadcast, uniform and cached.  The best
  of the three wherever it applies, and the one that costs an interface, since
  the launcher has to assemble the array.  It is also the only one whose cost
  does not grow with the length of the run, so it is what a run of sixteen
  wants where a run of four is better off with a chain.

  So `SELECT` is the default and `ARRAY` earns its place only once the chain
  is longer than the memory is worth.  A third form is better than both where
  it applies and is not available here: members that are one contiguous blob
  need neither, since the address is the base plus the counter times a stride.
  """

  SELECT = 'select'
  ARRAY = 'array'
  PARAM = 'param'


class DeclareOperandTable(AbstractInstruction):
  """How the kernel's own arguments are reached by a counter.

  A run whose operand changes between iterations needs that operand reachable
  by index.  Where its members are already parameters -- which is the case a
  frontend that wrote the repetition out always produces, since it named every
  one of them -- nothing has to reach the interface; it is assembled inside the
  kernel from what is already there.

  Assembled in one of two shapes, and `TableForm` says why the default is the
  one that touches no memory.

  The element type follows the members' addressing rather than being chosen
  here.  A pointer-based argument is already an array per element, so a table
  over such members is one indirection deeper than a table over batch-invariant
  ones, and getting that wrong is a type error at compile time rather than a
  wrong address at run time.
  """

  #: Beyond this many members the chain is longer than the memory is worth.
  #: A guide for whoever constructs one; nothing here enforces it.
  SELECT_LIMIT = 8

  def __init__(self, context: Context, name: str, members, addressing,
               datatype=None, form: 'TableForm' = None, variant: str = None,
               writable: bool = False, read: bool = None, stand_in=None):
    super(DeclareOperandTable, self).__init__(context)
    #: Whether the loop writes through the members: the table then holds
    #: pointers to mutable data.  Not `const` regardless: a written stand-in's
    #: binding (`float *const glb_v0`) cannot be initialized from a
    #: `const float *` -- SeisSol's merged `gpu_derivative` has one.
    self._writable = writable
    #: Whether the loop reads through the members.  None: where it does not
    #: write, which is all a table could say before it could say both.  Both
    #: is the hole of an in-place recurrence -- `x += term` onto the slot the
    #: previous trip wrote, then `y = x` into the other -- which reads what
    #: the previous trip left (`_accesses`, `GetElementPtr._member_accesses`).
    self._read = (not writable) if read is None else bool(read)
    if not members:
      raise GenerationError('an operand table has at least one member')
    passed = [m.name for m in members if passed_by_value(m)]
    if passed:
      # A table holds addresses, and these are values: the struct a member is
      # passed as is not a pointer to select or to store.
      raise GenerationError(
          f'operand table {name}: {", ".join(passed)} are passed by value, '
          f'and a table reaches its members through their addresses')
    # Numbers the kernel carries in its code: a scalar is a literal, which a
    # table can hold (`_member`); an array has no address to select.
    inlined = [m.name for m in members if m.stype == SymbolType.Data
               and m.obj.addressing != Addressing.SCALAR]
    if inlined:
      raise GenerationError(
          f'operand table {name}: {", ".join(inlined)} are in the code as '
          f'literals, and a table of addresses has nothing to point at')
    self._name = name
    self._members = list(members)
    self._addressing = addressing
    self._datatype = datatype
    self._form = form or TableForm.SELECT
    self._variant = variant
    if self._form is TableForm.SELECT and variant is None:
      raise GenerationError('a select chain has to name the counter it reads')
    #: `(builder uid, value)`: the chain, where the body being built made it
    #: a value (`gen_ir`).
    self._value = None
    #: The operand the loop names for the member a trip has: what the
    #: pointer out of this table is bound for (`GetElementPtr._src`).
    self.stand_in = stand_in
    #: The base the accesses through this table's pointer are recorded
    #: against where another table of the run reaches the same members and
    #: one of the two writes through them (`VariantLoop._join_tables`);
    #: None, and the stand-in is the base, otherwise (`base`).
    self.alias_class = None
    self._is_ready = True

  def reachable(self) -> list:
    """The members the loop may select."""
    return list(self._members)

  @property
  def base(self):
    """What the accesses through this table's pointer are recorded against:
    the stand-in, or the class the table shares with others."""
    return self.stand_in if self.alias_class is None else self.alias_class

  @property
  def form(self) -> 'TableForm':
    return self._form

  def value(self, writer):
    """The pointer the chain selects, as a value of the body `writer` builds,
    or None where it is text -- an array, a parameter, or a chain built where
    the counter is no value."""
    if self._value is None:
      return None
    owner, value = self._value
    uid = getattr(writer, 'uid', None)
    return value if uid is not None and owner == uid else None

  def loop_invariant(self) -> bool:
    """Whether this may be emitted once, ahead of the loop.

    An array does not depend on the counter and is built before the header; a
    select chain is the counter's value and belongs at the top of the body.  A
    parameter is built by the caller and is emitted nowhere at all.
    """
    return self._form is not TableForm.SELECT

  def access(self, variant: str) -> str:
    """The expression that yields the member `variant` names."""
    if self._form is TableForm.PARAM:
      return f'{self._name}.p[{variant}]'
    if self._form is TableForm.ARRAY:
      return f'{self._name}[{variant}]'
    return self._name

  @property
  def name(self) -> str:
    return self._name

  def __len__(self) -> int:
    return len(self._members)

  def _require_param(self) -> None:
    if self._form is not TableForm.PARAM:
      raise GenerationError(f'{self._form.value} is not a parameter')

  def struct_name(self) -> str:
    return f'{self._name}_t'

  def struct_definition(self) -> str:
    """The by-value type the table is passed as.

    A struct and not an array, because an array parameter decays to a pointer:
    `const float* const t[4]` in a signature *is* `const float* const* t`, so
    the caller would have to put the four pointers somewhere the device can
    read them and pass the address of that.  Which is a global load through an
    extra indirection -- the opposite of the point, and the thing the
    annotation cannot fix, since there is no by-value parameter left to
    annotate.  Wrapping the array in a struct is what keeps it a value.
    """
    self._require_param()
    datatype = self._datatype or self._fp_as_str
    stars = Addressing.addr2ptr_type(self._addressing)
    return (f'struct {self.struct_name()} {{ {self._qual()}{datatype} '
            f'{self._inner(stars)}p[{len(self._members)}]; }};')

  @property
  def writable(self) -> bool:
    return self._writable

  @property
  def read(self) -> bool:
    """Whether the loop reads through the members (`__init__`)."""
    return self._read

  def _qual(self) -> str:
    return '' if self._writable else 'const '

  def _inner(self, stars: str) -> str:
    """The pointer's own qualifier; a table of values has no pointer, and a
    second `const` on the value is a duplicate nvcc rejects."""
    return f'{stars}const ' if stars else ''

  def parameter(self) -> str:
    """How this table is declared in the kernel's signature, for `PARAM`.

    The annotation is the lexic's, not this site's: what keeps a by-value
    parameter out of per-thread memory is a property of the backend, and on
    most of them the answer is that nothing is needed.

    Asked as a question about *residency* rather than about a keyword.  The
    table lives in param space -- one copy for the whole grid, read-only,
    broadcast -- and `__grid_constant__` is CUDA's way of being told so, not a
    separate fact about the declaration.
    """
    self._require_param()
    annotation = self._context.target.lexic.storage_class(MemSpace.PARAM)
    annotation = f'{annotation} ' if annotation else ''
    return f'{annotation}const {self.struct_name()} {self._name}'

  def argument(self) -> str:
    """How the caller builds it, one launch before the kernel reads it."""
    self._require_param()
    entries = ', '.join(m.name for m in self._members)
    return f'const {self.struct_name()} {self._name} = {{{{{entries}}}}};'

  def _member(self, member, datatype, stars, name=None) -> str:
    """A member as the table holds it: generic.  Spelled `name` where the
    caller has a spelling of its own for it -- an operand's placeholder.

    Where the backend spells the address space in the pointer's type (AMD),
    a member is a space-qualified binding and the table is a plain pointer,
    and the conversion between the two is explicit there.  Elsewhere the
    cast would be the identity, so it is left out.

    A constant scalar has no name at all: the kernel reads it as a literal,
    and its binding is never declared.  So the table holds its number --
    SeisSol's damage step selects between such constants in its merged
    loops, and a table naming them would not compile.
    """
    if member.stype == SymbolType.Data:
      spelling = member.obj.datatype or datatype
      values = member.obj.get_values()
      # A scalar's numbers are a zero-dimensional array: the value itself.
      value = values.item() if getattr(values, 'ndim', 1) == 0 else values[0]
      return spelling.literal(value)
    name = member.name if name is None else name
    spaced = '<' in self._context.target.lexic.pointer_type(
        f'{datatype}', MemSpace.GLOBAL, readonly=True, restrict=True, const=True)
    return (f'({self._qual()}{datatype} {stars}){name}'
            if spaced and stars else name)

  def _accesses(self, writer):
    """What the loop touches through the table, said once a trip (`claim`).

    Its members: every one is read through the binding the table feeds, and
    written where the loop writes them -- by accesses that name the binding,
    so an analysis keyed by buffer would not see the member in them.  Here it
    does, once an iteration, which is all a buffer occupied throughout the
    loop needs: the allocator keeps a member staged in shared memory clear of
    what the loop allocates, and the barrier placement orders it after what
    wrote it.  A member that is a number touches no memory.

    A *shared* member is claimed as the loop uses it through this table:
    read where it reads through it (`read`), written where it writes.  A
    table written and not read is not claimed read as well: the union would
    be true of the loop and false of this position, where the whole claim
    sits at the head of the body -- what the loop reads it reads through
    the other hole of the family, whose own table says so
    (`Generator._rotate_members`).  The hole of an in-place recurrence is
    that other hole itself: `x += term` reads, through the table it writes
    through, the slot the previous trip wrote -- or the prologue, which
    nothing after the loop may read.  Claimed written alone, that slot was
    read nowhere as far as the passes could see: the allocator put the
    second slots of a run's recurrences on one offset (LSW's slip1, slip2
    and its twelve imposed-state sums), and the prologue's store into the
    first slot went as unread (`pir.forward`).  A read here at the head of
    the run is one the layout check takes against the run's head
    (`layout_check._rolled_spans`).  Only for the shared ones: a writable
    table over kernel arguments is an accumulator's, read and written
    through the one binding, and saying less of it would let a write move
    past a read.
    """
    from tensorforge.backend.pir.build import access_of
    from tensorforge.backend.pir.core import Access
    kind = Effect.READ | (Effect.WRITE if self._writable else Effect.NONE)
    shared = ((Effect.WRITE | (Effect.READ if self._read else Effect.NONE))
              if self._writable else Effect.READ)
    root = getattr(writer, 'alias_root', None)
    out = []
    for member in self._members:
      if member.stype == SymbolType.Data:
        continue
      window = (member.pir_buffer(writer)
                if member.stype == SymbolType.SharedMem else None)
      if window is not None:
        out.append(Access(shared, MemSpace.SHARED, window))
        continue
      access = access_of(member, kind)
      if root is not None:
        # Against what a load or a store of the member names outside the
        # loop: the buffer the member's binding reaches (`alias_root`), not
        # the binding.  Recorded against the binding, the claim met nothing
        # -- a read of the last level behind the run (seissol60's time
        # integral, `glb_m23`) was moved ahead of the loop that writes it
        # through the table (`pir.move`), and read it unwritten.
        access = Access(access.kind, access.space, root(member))
      out.append(access)
    return tuple(out)

  def gen_ir(self, writer):
    if self._form is TableForm.PARAM:
      # Nothing to emit: the caller filled it and the signature names it.
      return
    datatype = self._datatype or self._fp_as_str
    stars = Addressing.addr2ptr_type(self._addressing)
    if self._form is not TableForm.SELECT and any(m.stack() > 1
                                                  for m in self._members):
      raise GenerationError(
          f'operand table {self._name}: a stack of elements is reached through '
          f'a select chain per element, not an array')
    if self._form is TableForm.ARRAY:
      entries = ', '.join(self._member(m, datatype, stars) for m in self._members)
      self._declare(writer, f'{self._qual()}{datatype} '
                            f'{self._inner(stars)}{self._name}'
                            f'[{len(self._members)}] = {{{entries}}};',
                    ahead=True)
      return
    decl = f'{self._qual()}{datatype} {self._inner(stars)}{self._name}'
    counter = (VariantLoop.counter_value(writer, self._variant)
               if hasattr(writer, 'decl_expr') else None)
    if counter is None:
      self._declare(writer, f'{decl} = ' + self._chain(
          lambda m: self._member(m, datatype, stars), self._variant) + ';')
      return
    self._value = (writer.uid, self._declare_chain(writer, decl, counter,
                                                   datatype, stars))

  def _chain(self, spell, counter: str) -> str:
    """The conditionals that collapse to the member the counter names, with
    the counter spelled `counter` and each member as `spell` has it."""
    chain = spell(self._members[-1])
    for index in range(len(self._members) - 2, -1, -1):
      chain = f'({counter} == {index}) ? {spell(self._members[index])} : {chain}'
    return chain

  def _declare_chain(self, writer, decl: str, counter, datatype, stars):
    """The chain as a definition: a pointer -- a number, over scalars --
    computed from the counter, which the bindings reading it take as an
    operand; and, beside it, what the run touches through the members.

    Text alone would be a statement that defines a name nothing else in the
    IR can see, and so a wall (`Effect.UNKNOWN`): the bindings reading the
    name could not be ordered after it otherwise.  As a value the order is
    the def-use edge, and the chain is arithmetic: it selects an address
    and reads nothing, so a pass may compute it again -- for the next trip,
    with the counter it substitutes, which is why the counter is an operand
    and not text.  So are the members, where the body has them as values:
    computed again for the next element, the chain selects among that
    element's bindings, and a member read through text alone would be the
    one of the element it was built for.

    What it does not say is what the reads and writes through the pointer
    reach, since they name the stand-in: that is a statement of its own
    (`IRBuilder.touches`, `_accesses`), which stays in the loop.  On the
    chain, it would be lost to the analyses that ask -- they take a
    declaration of a pointer for the address it is (`allocate._binds`) --
    and it would make the chain something a pass cannot compute twice.
    """
    from tensorforge.backend.pir.core import BufferType, ScalarType
    self.claim(writer)
    stack = max((m.stack() for m in self._members), default=1)
    if stack > 1:
      return self._declare_chains(writer, decl, counter, datatype, stars, stack)
    dtype = self._datatype or self._context.fp_type
    if self._addressing == Addressing.SCALAR:
      type_ = ScalarType(dtype)
    else:
      type_ = BufferType(dtype, (self._extent(),), MemSpace.GLOBAL,
                         readonly=not self._writable)
    args = [counter] if len(self._members) > 1 else []

    def spell(member):
      value = self._value_of(writer, member)
      if value is None:
        text = self._member(member, datatype, stars)
        return text.replace('{', '{{').replace('}', '}}')
      args.append(value)
      return self._member(member, datatype, stars, f'{{{len(args) - 1}}}')
    text = self._chain(spell, '{0}')
    return writer.decl_expr(decl, text, type_, None, args=tuple(args),
                            hint=self._name, extern=self._name)

  def _declare_chains(self, writer, decl: str, counter, datatype, stars,
                      stack: int):
    """A chain per element of a stack (`Options.stack_elements`): over the
    members' pointers for that element, `_declare_chain` each.  The tuple of
    them is the table's value, and the stand-in's binding takes one each
    (`GetElementPtr._gen_stacked_table`)."""
    from tensorforge.backend.pir.core import BufferType
    if any(m.stack() != stack for m in self._members):
      raise GenerationError(
          f'operand table {self._name}: members stacked differently, or not '
          f'at all, beside stacked ones')
    dtype = self._datatype or self._context.fp_type
    values = []
    for e in range(stack):
      args = [counter] if len(self._members) > 1 else []

      def spell(member, _e=e):
        pointers = member.pir_stack(writer)
        if pointers is None:
          raise InternalError(
              f'operand table {self._name}: {member.name} has no pointers for '
              f'its stack in this body')
        args.append(pointers[_e])
        return self._member(member, datatype, stars, f'{{{len(args) - 1}}}')
      text = self._chain(spell, '{0}')
      name = f'{self._name}_s{e}'
      type_ = BufferType(dtype, (self._extent() // stack,), MemSpace.GLOBAL,
                         readonly=not self._writable)
      values.append(writer.decl_expr(decl[:-len(self._name)] + name, text,
                                     type_, None, args=tuple(args), hint=name,
                                     extern=name))
    return tuple(values)

  @staticmethod
  def _value_of(writer, member):
    """`member` as a value of the body `writer` builds -- its binding, its
    window, its number -- or None where it is text there."""
    if member.stype == SymbolType.Data:
      return None
    if getattr(member.obj, 'addressing', None) == Addressing.SCALAR:
      return member.pir_scalar(writer)
    return member.pir_buffer(writer)

  def _extent(self) -> int:
    """How many elements a read through the selected pointer reaches: the
    largest member's, as `GetElementPtr` types a binding."""
    out = 1
    for member in self._members:
      obj = member.obj
      if obj is None or member.stype == SymbolType.Data:
        continue
      if (getattr(obj, 'storage_order', None) is not None
          or not getattr(obj, 'is_dense', lambda: True)()):
        extent = int(obj.storage_volume())
      else:
        view = member.data_view
        extent = 1
        for dim in getattr(view, 'shape', None) or ():
          extent *= int(dim)
      out = max(out, extent)
    return out

  def claim(self, writer) -> None:
    """Say what the loop touches through the table (`_accesses`), at the head
    of a trip.

    For every form of the table, wherever the table itself stands: an array
    is built ahead of the header, and said there it would be said of that
    place.  A member staged in shared memory would be free behind it, for
    whatever the loop allocates, and the read of a chain's last level behind
    the run would meet no write of it.

    By the base the accesses go by, too: where one is made again outside the
    loop -- the first trip's transfer, peeled out ahead of it (`pir.wrap`)
    -- this is what says which tensors it may reach.
    """
    touched = self._accesses(writer)
    if touched:
      writer.touches(touched, through=self.base)

  def _declare(self, writer, line: str, ahead: bool = False) -> None:
    """The table as text.  One built `ahead` of its loop holds addresses, and
    reads nothing through them where it stands: what the trips do is said in
    the loop (`claim`).  A member in shared memory is declared all the same,
    since the text names its buffer."""
    if not hasattr(writer, 'decl_expr'):
      writer(line)
      return
    accesses = self._accesses(writer)
    writer(line, accesses=tuple(a for a in accesses
                                if a.space is MemSpace.SHARED)
           if ahead else accesses)

  def get_operands(self):
    return list(self._members)

  def __str__(self):
    return f'{self._name} = table[{len(self._members)}]'


class VariantLoop(AbstractInstruction):
  """A run stated once, with a counter its varying operands are read by.

  The body is a region like `BatchLoop`'s, so the passes that walk regions
  reach it without knowing what kind of loop this is.  What differs is the
  trip count: it is a constant known at generation, not a bound the caller
  supplies, so the header is a plain counted loop and the counter is uniform
  across the block by construction.

  The tables are declared ahead of the header rather than inside it.  They are
  arrays of the kernel's own arguments and do not change between iterations,
  and a declaration inside the body would rebuild them on every one -- which a
  compiler would very likely hoist, and which there is no reason to write down
  and hope for.

  Like `BatchLoop`, this drives child instructions that route themselves
  through the pseudo-IR, so it overrides `gen_code` rather than `gen_ir`.
  """

  def __init__(self, context: Context, counter: str, count: int,
               region, tables=(), unroll: bool = False):
    super(VariantLoop, self).__init__(context)
    if count < 1:
      raise GenerationError(f'a loop runs at least once, given {count}')
    self._counter = counter
    self._count = count
    self._region = list(region)
    self._tables = list(tables)
    self._unroll = unroll
    self._join_tables()
    self._is_ready = True

  def _join_tables(self) -> None:
    """Give the tables whose members meet one alias class, where one of them
    is written through (`pir.AliasClass`).

    A chain's holes are the case: the hole read on trip `k` selects level
    `k`, the hole written selects level `k + 1`, and their members are one
    family shifted by a trip.  Each pointer is a base of its own to the
    passes otherwise, so a write through one and a read through the other
    conflict with nothing, and the read of the next trip's member is moved
    ahead of the write that produces it (`pir.wrap`).

    Only members in global memory: a shared member is a window the
    allocator and the barrier placement key on (`_member_accesses`), and
    tables of reads alone may meet without consequence.  Joined transitively,
    since a member two tables share makes one buffer of all three where a
    third shares another with either.
    """
    from tensorforge.backend.pir.core import AliasClass

    def in_memory(member) -> bool:
      # A number the code carries is no memory, whatever space its symbol
      # type maps to.
      stype = getattr(member, 'stype', None)
      return (stype != SymbolType.Data
              and MemSpace.from_symbol_type(stype) is MemSpace.GLOBAL)

    tables = [t for t in self._tables
              if any(in_memory(m) for m in t.reachable())]
    parent = list(range(len(tables)))

    def find(i):
      while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
      return i

    owner = {}
    for i, table in enumerate(tables):
      for member in table.reachable():
        if not in_memory(member):
          continue
        j = owner.setdefault(id(member), i)
        if j != i:
          parent[find(i)] = find(j)
    groups = {}
    for i, table in enumerate(tables):
      groups.setdefault(find(i), []).append(table)
    for group in groups.values():
      if len(group) < 2 or not any(t.writable for t in group):
        continue
      members = []
      for table in group:
        for member in table.reachable():
          if not any(member is m for m in members):
            members.append(member)
      shared = AliasClass('|'.join(t.name for t in group), tuple(members))
      for table in group:
        table.alias_class = shared

  # -- structure ----------------------------------------------------------- #

  @property
  def counter(self) -> str:
    return self._counter

  @property
  def count(self) -> int:
    return self._count

  @property
  def region(self):
    return self._region

  @property
  def tables(self):
    return self._tables

  def regions(self):
    return (tuple(self._region),)

  def barrier_scope(self):
    """A loop containing a barrier synchronizes, seen from outside -- as
    `BatchLoop` says of its own body, which asks this of its instructions.
    Silent, it would leave the barriers of its body invisible to the block
    sizing that has to allow them."""
    inner = [i.barrier_scope() for i in self._region]
    return max((s for s in inner if s is not None), default=None)

  def replace_region(self, index: int, instrs) -> None:
    if index != 0:
      raise GenerationError(f'a VariantLoop has one region, not {index + 1}')
    self._region = list(instrs)

  def get_operands(self):
    out = []
    for table in self._tables:
      out.extend(table.get_operands())
    return out

  def uses(self) -> Tuple:
    """The members its tables select from, and what its body reads before
    it writes it -- as `BatchLoop` says of its own body."""
    out, seen, defined = [], set(), set()
    for sym in self.get_operands():
      if id(sym) not in seen:
        seen.add(id(sym))
        out.append(sym)
    for instr in self._region:
      for sym in instr.uses():
        if id(sym) not in defined and id(sym) not in seen:
          seen.add(id(sym))
          out.append(sym)
      for sym in instr.defs():
        defined.add(id(sym))
    return tuple(out)

  def defs(self) -> Tuple:
    """What its body defines, and is defined behind the loop as well.

    Which is everything but the bindings its counter selects, which are
    declared in the body and scoped to it.  The loop runs at least once
    (`__init__`) and shared windows are declared ahead of it
    (`_declare_windows_early`), so what the first iteration writes into one
    is there for whatever reads it after the loop.
    """
    scoped = {id(sym) for instr in self._region
              if isinstance(instr, GetElementPtr) for sym in instr.defs()}
    out, seen = [], set(scoped)
    for instr in self._region:
      for sym in instr.defs():
        if id(sym) not in seen:
          seen.add(id(sym))
          out.append(sym)
    return tuple(out)

  def accesses(self) -> Tuple:
    """What its body touches, and the members it reaches through its tables:
    the body's accesses name the stand-ins."""
    out = []
    for table in self._tables:
      for sym in table.get_operands():
        space = MemSpace.from_symbol_type(getattr(sym, 'stype', None))
        if space is not MemSpace.NONE:
          kind = Effect.READ | (Effect.WRITE if table.writable
                                else Effect.NONE)
          out.append(Access(kind, space, sym))
    for instr in self._region:
      out.extend(instr.accesses())
    return tuple(out)

  # -- the counter, as a value ---------------------------------------------- #

  #: `(builder, {name: value})`, innermost last: what the runs open here bind.
  _counters: List[Tuple] = []

  @classmethod
  @contextmanager
  def counter_bound(cls, builder, name, value):
    """Publish this run's counter while its body is open.

    Kept apart from the element indices `BatchLoop` publishes, although a
    reader reaches both the same way. A frame there is the answer to *every*
    name a body asks for, so a second one would leave `batchId0` unbound;
    and a counter is not an element index, which is the distinction that
    registry is careful about.
    """
    frame = (builder, {name: value})
    cls._counters.append(frame)
    try:
      yield
    finally:
      cls._counters.pop()

  @classmethod
  def counter_value(cls, builder, name):
    """The value of `name` where `builder`'s body is inside the run that
    binds it, else `None`."""
    for owner, bound in reversed(cls._counters):
      if owner is builder and name in bound:
        return bound[name]
    return None

  # -- emission ------------------------------------------------------------ #

  def header(self) -> str:
    # `int32_t` and not `int`: the same type, and the spelling the IR renders
    # from `INDEX`, so the two ways this loop can be emitted agree.
    return (f'int32_t {self._counter} = 0; '
            f'{self._counter} < {self._count}; ++{self._counter}')

  def _emit_region(self, writer, per_iteration) -> None:
    for table in per_iteration:
      table.gen_code(writer)
    for instruction in self._region:
      instruction.gen_code(writer)

  def _declare_windows_early(self, writer, instrs, cleared) -> None:
    """Declare the shared windows the body fills ahead of the header.

    The same hoist `BatchLoop` and `Conditional` do out of their own
    regions, for the same reason: a window is declared by the first
    instruction that fills it, and one inside the body would scope the name
    to the body, where everything after the loop that reads the buffer -- a
    temporary the loop assigns is read behind it -- names something never
    declared where it stands.  The offset is the allocator's and the same on
    every trip, so the declaration does not depend on the counter.  Nested
    regions too: a guard in the body would declare its windows ahead of the
    guard, which is still inside the loop.
    """
    for instr in instrs:
      declare = getattr(instr, 'gen_code_declare', None)
      if declare is not None and getattr(instr, '_declare', False):
        declare(writer)
        instr._declare = False
        cleared.append(instr)
      for region in instr.regions():
        self._declare_windows_early(writer, region, cleared)

  def gen_code(self, writer) -> None:
    # Restored afterwards: clearing the flag is a statement about this build,
    # and a body built twice would otherwise declare nothing at all.
    cleared = []
    try:
      self._gen_code(writer, cleared)
    finally:
      for instr in cleared:
        instr._declare = True

  def _gen_code(self, writer, cleared) -> None:
    invariant = [t for t in self._tables if t.loop_invariant()]
    per_iteration = [t for t in self._tables if not t.loop_invariant()]
    for table in invariant:
      table.gen_code(writer)
    self._declare_windows_early(writer, self._region, cleared)

    if hasattr(writer, 'for_'):
      self._gen_loop(writer, per_iteration)
      return

    with writer.For(self.header(), unroll=self._unroll):
      self._emit_region(writer, per_iteration)

  def _gen_loop(self, writer, per_iteration) -> None:
    """The loop as PIR."""
    # `extern` because the counter's name is the macro layer's: a table
    # built where the counter is no value (`For`, below) spells it as text.
    with writer.for_(0, self._count, 1, extern=self._counter,
                     unroll=self._unroll, rolled=True) as loop:
      # The counter as a value, which the select chains and the array
      # accesses read as an operand: an edge back to the loop, so nothing
      # takes them ahead of the header, and something to substitute for a
      # pass that builds a trip's statements for another one.  Named in the
      # text alone it would read as invariant, and `licm` would move the
      # access ahead of the header.
      with self.counter_bound(writer, self._counter, loop.induction):
        for table in self._tables:
          if table.loop_invariant():
            table.claim(writer)
        self._emit_region(writer, per_iteration)

  def __str__(self):
    return (f'for {self._counter} in [0,{self._count}): '
            f'{len(self._region)} instruction(s)')


class GetChosenPtr(GetElementPtr):
  """The pointer to an element's data of one of several operands that are
  laid out alike, bound where something first asks for it: of what a cell
  hands to its faces, that for the face a lane is at.

  `members` are the operands' own bindings, which nothing emits;
  `spelled(texts)` gives the expression for the one of `texts` that belongs
  to the one at hand, and the values it takes.  What is chosen is the
  parameters, so that a pointer read from the batch's array is one read and
  not one an operand."""

  #: Stands in for a parameter of the chosen operand: the spelling of its
  #: name goes between two of them.
  _HOLE = '\x00'

  def __init__(self, context, members, dest, spelled):
    first = members[0]
    super().__init__(context, first._src, dest,
                     include_extra_offset=first._include_extra_offset,
                     hinted=first._hinted)
    if any(m._table is not None or m._include_extra_offset
           != first._include_extra_offset or passed_by_value(m._src)
           or stacking.factor(m._src.obj) > 1 for m in members):
      raise InternalError(f'{first._src.name}: no choice of operands that the '
                          f'kernel does not reach through a parameter each')
    self._sources = [m._src for m in members]
    self._spelled = spelled
    self._names = {'source': lambda symbol: symbol.name}
    self.late = True

  def parameter(self, name) -> str:
    self._names[name.__name__] = name
    return f'{self._HOLE}{name.__name__}{self._HOLE}'

  def source_name(self) -> str:
    return f'{self._HOLE}source{self._HOLE}'

  def _splice_index(self, writer, text: str):
    text, args = super()._splice_index(writer, text)
    for kind, name in self._names.items():
      hole = f'{self._HOLE}{kind}{self._HOLE}'
      if hole in text:
        text = text.replace(hole, f'{{{len(args)}}}')
        args += (self._chosen(writer, kind, name),)
    return text, args

  def _chosen(self, writer, kind: str, name):
    """The parameter of the operand at hand, declared: an address is formed
    of a name."""
    from tensorforge.backend.pir.core import SIZE, BufferType
    text, args = self._spelled([name(symbol) for symbol in self._sources])
    pointer = kind == 'source'
    variable = f'{self._dest.name}_{"of" if pointer else kind.split("_")[1]}'
    return writer.decl_expr(
        f'{"auto" if pointer else "const size_t"} {variable}', text,
        BufferType(self._dest.get_fptype(), (self._extent(),),
                   MemSpace.GLOBAL, readonly=self._readonly())
        if pointer else SIZE, None, args=args, hint=variable, extern=variable)


def _beside(context, tensor) -> GetElementPtr:
  """The binding of `tensor`, a parameter that something is computed from,
  for its address alone."""
  from types import SimpleNamespace
  return GetElementPtr(context, SimpleNamespace(name=tensor.name, obj=tensor),
                       None)


def has_place(builder, symbol):
  """Whether the element has a place for the output that `symbol` is the
  binding of (`Tensor.optional`), as a value: the pointer is not null."""
  bound = symbol.pir_buffer(builder)
  return is_place(builder, symbol.name if bound is None else bound)


def is_place(builder, pointer):
  """Whether `pointer`, a binding or the name of one, is not null, as a
  value."""
  from tensorforge.backend.pir.core import BOOL
  text, args = ((pointer, ()) if isinstance(pointer, str)
                else ('{0}', (pointer,)))
  return builder.rawexpr(f'{text} != nullptr', *args, type_=BOOL, pure=True,
                         hint='place')


def number_of(context, view, element: str) -> str:
  """The number that `view`, one entry of a parameter, has for the element
  whose index in the batch is the text `element`."""
  return _beside(context, view.tensor)._number(view, element)


def member_of(builder, context, selection, element):
  """Which of the members that `selection.values` lists is that of `element`,
  a value, the element's index in the batch: by the numbers it is chosen by,
  read where they are used, as the operand's address reads them."""
  from tensorforge.backend.pir.core import INDEX
  place = None
  for number, apart in selection.places():
    term = builder.rawexpr(number_of(context, number, '{0}'), element,
                           type_=INDEX, pure=True, movable=False,
                           hint='which')
    if apart != 1:
      term = builder.op('mul', INDEX, term, apart, hint='which')
    place = (term if place is None
             else builder.op('add', INDEX, place, term, hint='which'))
  return place

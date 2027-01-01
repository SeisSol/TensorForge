# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from tensorforge.common.context import Context
from tensorforge.backend.scopes import Scopes, Symbol
from tensorforge.backend.symbol import SymbolType, DataView
from tensorforge.backend.instructions.ptr_manip import GetElementPtr
from tensorforge.common.basic_types import GeneralLexicon
from .abstract_builder import AbstractBuilder


class GetElementPtrBuilder(AbstractBuilder):
  def __init__(self, context: Context, scopes: Scopes):
    super(GetElementPtrBuilder, self).__init__(context, scopes)

  def build(self, src: Symbol, include_extra_offset: bool = True,
            table=None, variant=None, name=None):
    self._reset()

    dstype = src.stype

    if dstype not in (SymbolType.Scalar, SymbolType.Data):
      dstype = SymbolType.Global

    dest = Symbol(name=f'{GeneralLexicon.GLOBAL_MEM_PREFIX}{name or src.name}',
                    stype=dstype,
                    obj=src.obj)

    if src.stype not in (SymbolType.Scalar, SymbolType.Data):
      # TODO: remove this code path
      dest.data_view = DataView(shape=src.obj.get_actual_shape(), permute=None,
                                bbox=src.obj.get_bbox(),
                                elem_parts=src.obj.storage_parts,
                                owner=src.obj)
    else:
      dest.data_view = DataView(shape=src.obj.shape, permute=None)
    # The pointer a merged run picks from its table is opened in the body, and
    # is one to a caller's tensor like those opened ahead of it.  So it is
    # bound where they are, one scope out: a copy a trip stages of what it
    # reaches is bound over it, not in its place, and the store of a result
    # finds it behind the copy (`OperationBuilder._home_symbol`).
    self._scopes.add_symbol(dest, out=int(table is not None
                                          and dstype == SymbolType.Global))

    if src.stype != SymbolType.Data:
      self._instructions.append(GetElementPtr(self._context, src, dest,
                                             include_extra_offset,
                                             table=table, variant=variant))

    src.add_user(self)

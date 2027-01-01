# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from typing import List
from tensorforge.common.exceptions import InternalError
from tensorforge.backend.symbol import Symbol


class InverseSymbolTable:
  def __init__(self):
    self._symbols = {}

  def pop(self, obj):
    if obj in self._symbols:
      self._symbols.pop(obj)

  def items(self):
    return self._symbols.items()

  def values(self):
    return self._symbols.values()

  def keys(self):
    return self._symbols.keys()

  def __setitem__(self, obj, symbol: Symbol):
    self._symbols[obj] = symbol

  def __getitem__(self, obj):
    return self._symbols[obj]

  def __contains__(self, item):
    return item in self._symbols


class Scopes:
  GLOBAL_SCOPE = 0

  def __init__(self):
    self._global_scope = InverseSymbolTable()
    self._inv_tables: List[InverseSymbolTable] = [self._global_scope]

  def add_to_global(self, symbol: Symbol):
    try:
      self._does_name_exist([self._inv_tables[Scopes.GLOBAL_SCOPE]], symbol.name)
      self._inv_tables[Scopes.GLOBAL_SCOPE][symbol.obj] = symbol
    except InternalError:
      # NOTE: probably the same batch was used in different gemm descriptions
      # In other words, the same matrix is need in different places.
      # It is ok to not react on the exceotion
      pass

  def add_symbol(self, symbol: Symbol, out: int = 0):
    """Bind `symbol` in the innermost scope, or in one `out` further out."""
    self._does_name_exist(self._inv_tables, symbol.name)
    self._inv_tables[-1 - out][symbol.obj] = symbol

  def forget_copies(self, objs) -> None:
    """Take back what the innermost scope binds `objs` to over a binding
    further out.

    A copy of a caller's tensor is bound over the binding of its storage in
    memory and stands for the tensor from there on, until the tensor is
    written by another name than its own.  So a merged run forgets those of
    the tensors it writes: the run and what follows it find them in memory.
    A temporary has its buffer and no other binding; it stays."""
    inner, outer = self._inv_tables[-1], self._inv_tables[:-1]
    for obj in objs:
      if any(obj in table for table in outer):
        inner.pop(obj)

  def get_symbol(self, obj):
    for table in reversed(self._inv_tables):
      if obj in table:
        return table[obj]

  def get_global_scope(self):
    return self._inv_tables[Scopes.GLOBAL_SCOPE]

  def add_scope(self):
    self._inv_tables.append(InverseSymbolTable())

  def remove_scope(self):
    if len(self._inv_tables) > 1:
      self._inv_tables.pop()
    else:
      raise InternalError("attempt to delete global scope")

  def get_num_scopes(self):
    return len(self._inv_tables)

  def __contains__(self, obj):
    result = False
    for scope in reversed(self._inv_tables):
      if obj in scope.keys():
        result = True
        break

    return result

  def all(self):
    d = []
    for level, scope in enumerate(self._inv_tables):
      d.append(scope._symbols)
    return d

  def __str__(self):
    data = []
    for counter, table in enumerate(self._inv_tables):
      table_name = f'scope level {counter - 1}'
      if counter == 0:
        table_name = 'global scope'

      data.append(table_name)
      for key, value in table.items():
        data.append(f'  name: {value}; obj-id: {hex(id(key))}')

    return '\n'.join(data)

  def _does_name_exist(self, scope_list: List[InverseSymbolTable], name: str):
    for scope_level, scope in enumerate(scope_list):
      for item in scope.values():
        if item.name == name:
          raise InternalError(f'name has already been occupied: {item.name} - {name}')

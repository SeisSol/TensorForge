# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The generator's options: one place that declares them, one that resolves them.

An option is an *entry* and not a class attribute.  `declare` refuses a name it
already holds, so a second declaration of `move_distance` is an error at import
naming the option, rather than an assignment in a class body where the last one
silently wins.

Five layers answer for a value, nearest first:

1. what the caller passed to `Options`,
2. the option's own environment variable, where the declaration names one,
3. `TF_OPTIONS`, a comma-separated ``name=value`` list covering every option,
4. what the kernel's description states for that kernel alone (`of_a_kernel`),
5. the rule the declaration carries -- the target's preference
   (`Target.prefs`) -- or its plain default.

Layer 3 is what a caller that cannot reach the constructor uses -- the yateto
frontend builds its own context -- and layer 2 is for the few switches whose
spelling is already written down in tools and scripts.  Both speak of a whole
run, and go before what a kernel states of itself: whoever sets a variable
wants to see every kernel built that way.

`resolve` runs the layers against one target and returns a frozen
`ResolvedOptions`: one value per declared name, hashable, and carrying the
*delta* to what the same target would have produced had nothing been asked at
all.  That delta is what identifies a configuration.  `label` spells it for a
report and `digest` for a symbol name, and it is empty for a caller that asked
for nothing, which is what keeps generated names stable for the default build.
"""
import hashlib
import os
from typing import Any, Callable, Dict, Mapping, Optional


class _Unset:
  """Absence of a value, distinct from `None`.

  `None` is a value some options take -- `merge_max_arity=None` is "no cap" --
  so it cannot also mean "nothing was said".
  """
  _instance = None

  def __new__(cls):
    if cls._instance is None:
      cls._instance = super().__new__(cls)
    return cls._instance

  def __repr__(self):
    return 'UNSET'


UNSET = _Unset()

#: A comma-separated ``name=value`` list setting any declared option, e.g.
#: ``TF_OPTIONS=enable_wrap_loads=1,move_distance=2``.  A bare ``name`` means
#: ``name=1``.
OPTIONS_ENV = 'TF_OPTIONS'


# -- value parsers ----------------------------------------------------------- #

def parse_bool(text: str) -> bool:
  low = text.strip().lower()
  if low in ('', '0', 'false', 'no', 'off'):
    return False
  if low in ('1', 'true', 'yes', 'on'):
    return True
  raise ValueError(f'expected a boolean, got {text!r}')


def parse_int(text: str) -> int:
  return int(text.strip())


def parse_int_or_auto(text: str):
  """`auto`, or a number."""
  return 'auto' if text.strip().lower() == 'auto' else parse_int(text)


def parse_optional_int(text: str) -> Optional[int]:
  low = text.strip().lower()
  if low in ('', 'none'):
    return None
  return int(low)


def parse_str(text: str) -> str:
  return text


def parse_optional_bool(text: str) -> Optional[bool]:
  if text.strip().lower() in ('', 'none'):
    return None
  return parse_bool(text)


def parse_bool_or_auto(text: str):
  """`auto`, or a boolean."""
  if text.strip().lower() == 'auto':
    return 'auto'
  return parse_bool(text)


def parse_float(text: str) -> float:
  return float(text.strip())


#: The routes `Options.amd_matrix_k4` names besides on and off.
MATRIX_K4_ROUTES = ('shard', 'transpose')


def parse_matrix_k4(text: str):
  """A route of `Options.amd_matrix_k4` (`MATRIX_K4_ROUTES`), or a boolean."""
  low = text.strip().lower()
  if low in MATRIX_K4_ROUTES:
    return low
  return parse_bool(text)


#: The tiles `Options.amd_matrix_k4_emulate_tile` names, by their shape:
#: gfx90a's and gfx942's `16x16x16bf16_1k` and `32x32x8bf16_1k`, gfx950's
#: `16x16x32_bf16` and `32x32x16_bf16`, and the WMMAs of the 16-wide shapes,
#: RDNA's `16x16x16` and gfx125x's `16x16x32` (`stacked.EMULATED_TILES`).
EMULATE_TILES = ('16x16x16', '32x32x8', '16x16x32', '32x32x16')


def parse_emulate_tile(text: str):
  """A tile of `Options.amd_matrix_k4_emulate_tile` (`EMULATE_TILES`),
  `auto`, or nothing."""
  low = text.strip().lower()
  if low in ('', 'none'):
    return None
  if low == 'auto' or low in EMULATE_TILES:
    return low
  raise ValueError(f'expected auto or one of {EMULATE_TILES}, got {text!r}')


def parse_ir_verify(text: str) -> str:
  """`off`, `ends` or `passes` (`Options.ir_verify`)."""
  value = text.strip().lower()
  if value not in ('off', 'ends', 'passes'):
    raise ValueError(f'expected off, ends or passes, got {text!r}')
  return value


def parse_ell_tables(text: str) -> str:
  """`auto`, `registers` or `memory` (`Options.ell_tables`)."""
  value = text.strip().lower()
  if value not in ('auto', 'registers', 'memory'):
    raise ValueError(f'expected auto, registers or memory, got {text!r}')
  return value


def parse_register_spill(text: str) -> str:
  """`off`, `remat` or `shared` (`Options.register_spill`)."""
  value = text.strip().lower()
  if value not in REGISTER_SPILL:
    raise ValueError(f'expected one of {REGISTER_SPILL}, got {text!r}')
  return value


#: What `Options.register_spill` takes.
REGISTER_SPILL = ('off', 'remat', 'shared')


def parse_crosslane_pins(text: str) -> str:
  """`auto`, `use`, `definition` or `none` (`Options.crosslane_pins`)."""
  value = text.strip().lower()
  if value not in CROSSLANE_PINS:
    raise ValueError(f'expected one of {CROSSLANE_PINS}, got {text!r}')
  return value


#: What `Options.crosslane_pins` takes.
CROSSLANE_PINS = ('auto', 'use', 'definition', 'none')


def parse_dpp_waits(text: str) -> str:
  """`needed` or `always` (`Options.amd_dpp_waits`)."""
  value = text.strip().lower()
  if value not in DPP_WAITS:
    raise ValueError(f'expected one of {DPP_WAITS}, got {text!r}')
  return value


#: What `Options.amd_dpp_waits` takes.
DPP_WAITS = ('needed', 'always')


#: What `Options.multi_element` takes.
MULTI_ELEMENT = ('off', 'auto', 'force')


def parse_multi_element(text: str) -> str:
  """`off`, `auto` or `force` (`Options.multi_element`)."""
  value = str(text).strip().lower()
  if value not in MULTI_ELEMENT:
    raise ValueError(f'expected one of {MULTI_ELEMENT}, got {text!r}')
  return value


#: What `Options.multi_element_fma` takes.
MULTI_ELEMENT_FMA = ('auto', 'warp', 'lanes', 'slots')


def parse_multi_element_fma(text: str) -> str:
  """`auto`, `warp`, `lanes` or `slots` (`Options.multi_element_fma`)."""
  value = str(text).strip().lower()
  if value not in MULTI_ELEMENT_FMA:
    raise ValueError(f'expected one of {MULTI_ELEMENT_FMA}, got {text!r}')
  return value


#: What `Options.form_dispatch` and `Options.lanes_dispatch` take.
AUTO_OR_OFF = ('auto', 'off')


def parse_auto_or_off(text: str) -> str:
  """`auto` or `off` (`Options.form_dispatch`, `Options.lanes_dispatch`)."""
  value = str(text).strip().lower()
  if value not in AUTO_OR_OFF:
    raise ValueError(f'expected one of {AUTO_OR_OFF}, got {text!r}')
  return value


#: What `Options.dense_copies` takes.
DENSE_COPIES = ('auto', 'on', 'off')


def parse_dense_copies(text: str) -> str:
  """`auto`, `on` or `off` (`Options.dense_copies`)."""
  value = str(text).strip().lower()
  if value not in DENSE_COPIES:
    raise ValueError(f'expected one of {DENSE_COPIES}, got {text!r}')
  return value


def parse_ceiling_dispatch(text: str):
  """`auto`, `off`, or how many blocks an SM is to hold of the second
  function (`Options.ceiling_dispatch`)."""
  value = str(text).strip().lower()
  if value in ('auto', 'off'):
    return value
  blocks = int(value)
  if blocks < 2:
    raise ValueError(f'expected auto, off or a number of blocks >= 2, got '
                     f'{text!r}')
  return blocks


#: What `Options.slot_access` takes.
SLOT_ACCESSES = ('auto', '16', '32')


def parse_slot_access(text: str) -> str:
  """`auto`, `16` or `32` (`Options.slot_access`)."""
  text = str(text).strip().lower()
  if text not in SLOT_ACCESSES:
    raise ValueError(f'slot_access takes one of {", ".join(SLOT_ACCESSES)}, '
                     f'not {text!r}')
  return text


def parse_slot_carry(text: str):
  """`auto`, `off`, or how many registers (`Options.slot_carry`)."""
  value = str(text).strip().lower()
  if value in ('auto', 'off'):
    return value
  if not value.isdigit() or not int(value):
    raise ValueError(f'slot_carry is auto, off or a number of registers, got '
                     f'{text!r}')
  return int(value)


#: What `Options.slot_series` takes.
SLOT_SERIES = ('auto', 'off', 'on')


def parse_slot_series(text: str) -> str:
  """`auto`, `off` or `on` (`Options.slot_series`)."""
  value = str(text).strip().lower()
  if value not in SLOT_SERIES:
    raise ValueError(f'slot_series is one of {SLOT_SERIES}, got {text!r}')
  return value


def parse_slot_part(text: str):
  """`auto`, `off`, or how many rows (`Options.slot_part`)."""
  value = str(text).strip().lower()
  if value in ('auto', 'off'):
    return value
  if not value.isdigit() or not int(value):
    raise ValueError(f'slot_part is auto, off or a number of rows, got '
                     f'{text!r}')
  return int(value)


def parse_slot_cover(text: str):
  """`auto`, `off`, or from how many rows on (`Options.slot_cover`)."""
  value = str(text).strip().lower()
  if value in ('auto', 'off'):
    return value
  if not value.isdigit() or not int(value):
    raise ValueError(f'slot_cover is auto, off or a number of rows, got '
                     f'{text!r}')
  return int(value)


#: What `Options.row_lanes` takes.
ROW_LANES = ('auto', 'off', 'on')


def parse_row_lanes(text: str) -> str:
  """`auto`, `off` or `on` (`Options.row_lanes`)."""
  value = str(text).strip().lower()
  if value not in ROW_LANES:
    raise ValueError(f'row_lanes is one of {ROW_LANES}, got {text!r}')
  return value


#: What `Options.slot_lines` takes.
SLOT_LINES = ('auto', 'off', 'on')


def parse_slot_lines(text: str) -> str:
  """`auto`, `off` or `on` (`Options.slot_lines`)."""
  value = str(text).strip().lower()
  if value not in SLOT_LINES:
    raise ValueError(f'slot_lines is one of {SLOT_LINES}, got {text!r}')
  return value


#: What `Options.slot_output_read` takes.
SLOT_OUTPUT_READ = ('auto', 'ahead', 'masked')


def parse_slot_output_read(text: str) -> str:
  """`auto`, `ahead` or `masked` (`Options.slot_output_read`)."""
  value = str(text).strip().lower()
  if value not in SLOT_OUTPUT_READ:
    raise ValueError(f'expected one of {SLOT_OUTPUT_READ}, got {text!r}')
  return value


#: What `Options.multi_element_values` takes.
MULTI_ELEMENT_VALUES = ('auto', 'literal', 'memory', 'table')


def parse_slot_rows(text: str):
  """`auto`, or the most output rows the slot form takes, 0 for no bound
  (`Options.slot_rows`)."""
  value = str(text).strip().lower()
  if value == 'auto':
    return 'auto'
  rows = int(value)
  if rows < 0:
    raise ValueError(f'expected auto or a number of rows >= 0, got {text!r}')
  return rows


def parse_multi_element_values(text: str) -> str:
  """`auto`, `literal`, `memory` or `table`
  (`Options.multi_element_values`)."""
  value = str(text).strip().lower()
  if value not in MULTI_ELEMENT_VALUES:
    raise ValueError(f'expected one of {MULTI_ELEMENT_VALUES}, got {text!r}')
  return value


#: What `Options.matrix_engine` takes.
MATRIX_ENGINE = ('auto', 'mma_sync')


#: What `Options.wgmma_pending` takes: the groups of products a step of K
#: may leave in flight, each holding its A in registers of its own.
WGMMA_PENDING = (0, 1, 2)


def parse_wgmma_pending(text: str) -> int:
  """0, 1 or 2 (`Options.wgmma_pending`)."""
  value = int(text.strip())
  if value not in WGMMA_PENDING:
    raise ValueError(f'wgmma_pending is one of {WGMMA_PENDING}, not {value}')
  return value


def parse_matrix_engine(text: str) -> str:
  """`auto` or `mma_sync` (`Options.matrix_engine`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_ENGINE:
    raise ValueError(f'expected one of {MATRIX_ENGINE}, got {text!r}')
  return value


#: What `Options.matrix_ring` takes.
MATRIX_RING = ('convert', 'prepared')


def parse_matrix_ring(text: str) -> str:
  """`convert` or `prepared` (`Options.matrix_ring`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_RING:
    raise ValueError(f'expected one of {MATRIX_RING}, got {text!r}')
  return value


#: The slots `Options.matrix_ring_slots` takes.
MATRIX_RING_SLOTS = tuple(range(2, 9))


def parse_matrix_ring_slots(text: str) -> int:
  """2 to 8 (`Options.matrix_ring_slots`)."""
  value = int(str(text).strip())
  if value not in MATRIX_RING_SLOTS:
    raise ValueError(f'matrix_ring_slots is one of {MATRIX_RING_SLOTS}, '
                     f'not {value}')
  return value


#: The holds `Options.matrix_ring_hold` takes, besides None.
MATRIX_RING_HOLD = tuple(range(1, 9))


def parse_matrix_ring_hold(text: str) -> Optional[int]:
  """None (`none`, `auto` or nothing) or 1 to 8
  (`Options.matrix_ring_hold`)."""
  low = str(text).strip().lower()
  if low in ('', 'none', 'auto'):
    return None
  value = int(low)
  if value not in MATRIX_RING_HOLD:
    raise ValueError(f'matrix_ring_hold is one of {MATRIX_RING_HOLD} or '
                     f'auto, not {value}')
  return value


#: What `Options.matrix_star` takes.
MATRIX_STAR = ('buffer', 'halves', 'engine')


def parse_matrix_star(text: str) -> str:
  """`buffer`, `halves` or `engine` (`Options.matrix_star`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_STAR:
    raise ValueError(f'expected one of {MATRIX_STAR}, got {text!r}')
  return value


#: What `Options.matrix_star_sums` takes.
MATRIX_STAR_SUMS = ('auto', 'inline', 'named')


def parse_matrix_star_sums(text: str) -> str:
  """`auto`, `inline` or `named` (`Options.matrix_star_sums`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_STAR_SUMS:
    raise ValueError(f'expected one of {MATRIX_STAR_SUMS}, got {text!r}')
  return value


#: What `Options.matrix_output` takes.
MATRIX_OUTPUT = ('auto', 'red', 'bulk', 'box')


def parse_matrix_output(text: str) -> str:
  """`auto`, `red`, `bulk` or `box` (`Options.matrix_output`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_OUTPUT:
    raise ValueError(f'expected one of {MATRIX_OUTPUT}, got {text!r}')
  return value


#: What `Options.matrix_roles` takes.
MATRIX_ROLES = ('off', 'three')


def parse_matrix_roles(text: str) -> str:
  """`off` or `three` (`Options.matrix_roles`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_ROLES:
    raise ValueError(f'expected one of {MATRIX_ROLES}, got {text!r}')
  return value


#: What `Options.matrix_tile` takes.
MATRIX_TILE = ('off', 'high')

#: What `Options.accuracy` takes: the classes TensorForge may choose from,
#: the least accurate one each admits -- `relaxed` admits 3xTF32's on
#: NVIDIA, `ffma` FFMA's and better, `better` FFMA's and better too but
#: takes the better class where the target builds it, `ffma-strict` FFMA's
#: and better without split arithmetic (`plan.terms.ACCURACY_CLASSES`,
#: `plan.terms.admits`).
ACCURACY = ('relaxed', 'ffma', 'better', 'ffma-strict')


def parse_accuracy(text: str) -> str:
  """`relaxed`, `ffma`, `better` or `ffma-strict` (`Options.accuracy`)."""
  value = str(text).strip().lower()
  if value not in ACCURACY:
    raise ValueError(f'expected one of {ACCURACY}, got {text!r}')
  return value


def parse_matrix_tile(text: str) -> str:
  """`off` or `high` (`Options.matrix_tile`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_TILE:
    raise ValueError(f'expected one of {MATRIX_TILE}, got {text!r}')
  return value


#: What `Options.matrix_split` takes: the split of an F32 product on the
#: high-order tile's asynchronous engine (`element_group.TileRows.split`).
MATRIX_SPLIT = ('auto', '3xtf32', '6xbf16', '6xbf16/2', '6xbf16/block')

#: The 6xBF16 splits' old spellings, each with the value that replaced it:
#: the count of products first, as in 3xTF32.  No alias -- the parser and
#: the tile's split (`element_group.split_asked`) refuse an old spelling,
#: naming the new one (`refuse_renamed_split`).
MATRIX_SPLIT_RENAMED = {'bf16x6': '6xbf16', 'bf16x6/2': '6xbf16/2',
                        'bf16x6/block': '6xbf16/block'}


def refuse_renamed_split(value) -> None:
  """Raise where `value` is an old spelling of a split
  (`MATRIX_SPLIT_RENAMED`), naming the value that replaced it."""
  key = str(value).strip().lower()
  if key in MATRIX_SPLIT_RENAMED:
    raise ValueError(f'matrix_split={key} is spelled '
                     f'{MATRIX_SPLIT_RENAMED[key]} now')


def parse_matrix_split(text: str) -> str:
  """`auto`, `3xtf32`, `6xbf16`, `6xbf16/2` or `6xbf16/block`
  (`Options.matrix_split`); an old spelling refused, naming its new one
  (`refuse_renamed_split`)."""
  refuse_renamed_split(text)
  value = str(text).strip().lower()
  if value not in MATRIX_SPLIT:
    raise ValueError(f'expected one of {MATRIX_SPLIT}, got {text!r}')
  return value


#: The longest restart `Options.matrix_split_restart` takes, in blocks of K.
MATRIX_SPLIT_RESTART_MAX = 8


def parse_matrix_split_restart(text: str):
  """`auto`, or 0 to `MATRIX_SPLIT_RESTART_MAX` blocks of K
  (`Options.matrix_split_restart`)."""
  value = str(text).strip().lower()
  if value == 'auto':
    return 'auto'
  blocks = int(value)
  if not 0 <= blocks <= MATRIX_SPLIT_RESTART_MAX:
    raise ValueError(f'matrix_split_restart is auto or 0 to '
                     f'{MATRIX_SPLIT_RESTART_MAX}, not {blocks}')
  return blocks


#: What `Options.matrix_drain` takes.
MATRIX_DRAIN = ('auto', 'halves', 'whole')


def parse_matrix_drain(text: str) -> str:
  """`auto`, `halves` or `whole` (`Options.matrix_drain`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_DRAIN:
    raise ValueError(f'expected one of {MATRIX_DRAIN}, got {text!r}')
  return value


def parse_matrix_passes(text: str) -> int:
  """0 (`auto`) or 1 to 8 (`Options.matrix_passes`)."""
  value = str(text).strip().lower()
  if value == 'auto':
    return 0
  count = int(value)
  if not 0 <= count <= 8:
    raise ValueError(f'matrix_passes is auto or 1 to 8, not {count}')
  return count


#: `Options.matrix_input_chunks`'s value for I staged whole, a trip a slot of
#: the input ring (`auto` is 0).
INPUT_CHUNKS_WHOLE = -1


def parse_matrix_input_chunks(text: str) -> int:
  """0 (`auto`), `INPUT_CHUNKS_WHOLE` (`whole`), or rows of K, a multiple of
  8 from 8 to 128 (`Options.matrix_input_chunks`)."""
  value = str(text).strip().lower()
  if value == 'auto':
    return 0
  if value == 'whole':
    return INPUT_CHUNKS_WHOLE
  rows = int(value)
  if rows in (0, INPUT_CHUNKS_WHOLE):
    return rows
  if not 8 <= rows <= 128 or rows % 8:
    raise ValueError(f'matrix_input_chunks is auto, whole or a multiple of 8 '
                     f'from 8 to 128, not {rows}')
  return rows


#: What `Options.tile_schedule` takes.
TILE_SCHEDULES = ('static', 'clc', 'auto')


def parse_tile_schedule(text: str) -> str:
  """`static`, `clc` or `auto` (`Options.tile_schedule`)."""
  value = str(text).strip().lower()
  if value not in TILE_SCHEDULES:
    raise ValueError(f'expected one of {TILE_SCHEDULES}, got {text!r}')
  return value


def parse_matrix_bands(text: str) -> int:
  """1 to 4 (`Options.matrix_bands`)."""
  value = int(str(text).strip())
  if not 1 <= value <= 4:
    raise ValueError(f'matrix_bands is 1 to 4, not {value}')
  return value


#: What `Options.matrix_groups` takes.
MATRIX_GROUPS = ('auto', 'loop', 'unrolled')


def parse_matrix_groups(text: str) -> str:
  """`auto`, `loop` or `unrolled` (`Options.matrix_groups`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_GROUPS:
    raise ValueError(f'expected one of {MATRIX_GROUPS}, got {text!r}')
  return value


#: What `Options.matrix_issue` takes.
MATRIX_ISSUE = ('auto', 'thread', 'elect')


def parse_matrix_issue(text: str) -> str:
  """`auto`, `thread` or `elect` (`Options.matrix_issue`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_ISSUE:
    raise ValueError(f'expected one of {MATRIX_ISSUE}, got {text!r}')
  return value


#: What `Options.matrix_slots` takes.
MATRIX_SLOTS = ('round', 'trip')


def parse_matrix_slots(text: str) -> str:
  """`round` or `trip` (`Options.matrix_slots`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_SLOTS:
    raise ValueError(f'expected one of {MATRIX_SLOTS}, got {text!r}')
  return value


#: What `Options.matrix_input_issue` takes.
MATRIX_INPUT_ISSUES = ('auto', 'lane', 'elect', 'lanes')


def parse_matrix_input_issue(text: str) -> str:
  """`auto`, `lane`, `elect` or `lanes` (`Options.matrix_input_issue`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_INPUT_ISSUES:
    raise ValueError(f'expected one of {MATRIX_INPUT_ISSUES}, got {text!r}')
  return value


#: What `Options.matrix_input_stride` takes.
MATRIX_INPUT_STRIDES = ('auto', 'packed', 'odd')


def parse_matrix_input_stride(text: str) -> str:
  """`auto`, `packed` or `odd` (`Options.matrix_input_stride`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_INPUT_STRIDES:
    raise ValueError(f'expected one of {MATRIX_INPUT_STRIDES}, got {text!r}')
  return value


#: What `Options.matrix_input_pointers` takes.
MATRIX_INPUT_POINTERS = ('round', 'trip')


def parse_matrix_input_pointers(text: str) -> str:
  """`round` or `trip` (`Options.matrix_input_pointers`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_INPUT_POINTERS:
    raise ValueError(f'expected one of {MATRIX_INPUT_POINTERS}, got '
                     f'{text!r}')
  return value


#: What `Options.matrix_input_ahead` takes.
MATRIX_INPUT_AHEADS = ('off', 'l2')


def parse_matrix_input_ahead(text: str) -> str:
  """`off` or `l2` (`Options.matrix_input_ahead`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_INPUT_AHEADS:
    raise ValueError(f'expected one of {MATRIX_INPUT_AHEADS}, got {text!r}')
  return value


#: What `Options.matrix_handoffs` takes.
MATRIX_HANDOFFS = ('two', 'one')


def parse_matrix_handoffs(text: str) -> str:
  """`two` or `one` (`Options.matrix_handoffs`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_HANDOFFS:
    raise ValueError(f'expected one of {MATRIX_HANDOFFS}, got {text!r}')
  return value


#: What `Options.matrix_wait` takes.
MATRIX_WAITS = ('try', 'suspend', 'test')


def parse_matrix_wait(text: str) -> str:
  """`try`, `suspend` or `test` (`Options.matrix_wait`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_WAITS:
    raise ValueError(f'expected one of {MATRIX_WAITS}, got {text!r}')
  return value


#: What `Options.tile_tables` takes.
TILE_TABLES = ('auto', 'device', 'constant')


def parse_tile_tables(text: str) -> str:
  """`auto`, `device` or `constant` (`Options.tile_tables`)."""
  value = str(text).strip().lower()
  if value not in TILE_TABLES:
    raise ValueError(f'expected one of {TILE_TABLES}, got {text!r}')
  return value


#: What `Options.matrix_spans` takes.
MATRIX_SPANS = ('kept', 'dense')


def parse_matrix_spans(text: str) -> str:
  """`kept` or `dense` (`Options.matrix_spans`)."""
  value = str(text).strip().lower()
  if value not in MATRIX_SPANS:
    raise ValueError(f'expected one of {MATRIX_SPANS}, got {text!r}')
  return value


def parse_matrix_consumers(text: str) -> int:
  """1 to 4 (`Options.matrix_consumers`)."""
  value = int(str(text).strip())
  if not 1 <= value <= 4:
    raise ValueError(f'matrix_consumers is 1 to 4, not {value}')
  return value


def parse_matrix_ring_rows(text: str) -> int:
  """A positive multiple of 8 (`Options.matrix_ring_rows`)."""
  value = int(str(text).strip())
  if value <= 0 or value % 8:
    raise ValueError(f'matrix_ring_rows is a positive multiple of 8, not '
                     f'{value}')
  return value


#: What `Options.carry_element_index` takes.
CARRY_ENTRY = ('auto', 'always', 'never')


def carry_mode(value) -> str:
  """`Options.carry_element_index` as one of `CARRY_ENTRY`: a boolean, as the
  switch was before it had a rule, reads as `always` or `never`."""
  if value is True:
    return 'always'
  if value is False:
    return 'never'
  mode = str(value).strip().lower()
  if mode not in CARRY_ENTRY:
    raise ValueError(f'expected one of {CARRY_ENTRY} or a boolean, '
                     f'got {value!r}')
  return mode


def parse_carry(text: str) -> str:
  """`auto`, `always` or `never`, or a boolean for the last two
  (`Options.carry_element_index`)."""
  low = text.strip().lower()
  if low in CARRY_ENTRY:
    return low
  return carry_mode(parse_bool(text))


_DEFAULT_PARSERS = {bool: parse_bool, int: parse_int, str: parse_str}


class Opt:
  """One declared option: its name, where its value comes from, and why."""
  __slots__ = ('name', 'doc', 'default', 'env', 'parse', 'rule', 'codegen')

  def __init__(self,
               name: str,
               doc: str,
               default: Any = UNSET,
               env: Optional[str] = None,
               parse: Optional[Callable[[str], Any]] = None,
               rule: Optional[Callable[[Any], Any]] = None,
               codegen: bool = True):
    if rule is None and default is UNSET:
      raise ValueError(f'option {name!r} needs either a default or a rule')
    if parse is None:
      parse = _DEFAULT_PARSERS.get(type(default))
    if env is not None and parse is None:
      raise ValueError(f'option {name!r} is settable from {env} but has no parser')
    self.name = name
    self.doc = doc
    self.default = default
    self.env = env
    self.parse = parse
    self.rule = rule
    #: Whether this option can change the generated text.  A diagnostic that
    #: only prints stays out of the identity, or switching it on would rename
    #: every kernel in the build.
    self.codegen = codegen

  def base(self, target) -> Any:
    """The value for `target` (`common.target.Target`) when nobody asked for
    one.

    The target and not the hardware, because a default is not always a fact
    about the hardware: the same Intel device runs both lowerings, and an
    operand staged once per block is worth 1.71x under the explicit vector and
    0.86x under SPMD.  A rule that sees only the vendor has to answer both
    with one number.
    """
    if self.rule is None:
      return self.default
    return self.rule(target)

  def is_switch(self) -> bool:
    """Whether the option reads `1` as on, whatever else it can be."""
    try:
      return self.parse is not None and isinstance(self.parse('1'), bool)
    except ValueError:
      return False

  def take(self, value: Any) -> Any:
    """`value` as the option holds it, passed by a caller.

    A text is read as the same text in `TF_OPTIONS`: `slot_alike='off'` left
    as it came was a text that is not empty, and so the switch was on.  A
    switch passed as a number is the switch.  Left a number it would equal
    it, and so name the same configuration, and not be it where the value is
    asked for by identity: `merge_variants=1` was neither `'auto'` nor
    `True`, merged nothing and said nothing.
    """
    if value is UNSET:
      raise ValueError(f'option {self.name!r}: pass a value or omit the option')
    if value is None and self.default is not None:
      raise ValueError(
          f'option {self.name!r} has no value None; omit it to take the default')
    if isinstance(value, str) and self.parse is not None:
      return self.read(value, self.name)
    if type(value) is int and self.is_switch():
      return self.read(str(value), self.name)
    return value

  def read(self, text: str, source: str) -> Any:
    if self.parse is None:
      raise ValueError(f'{source}: option {self.name!r} cannot be set as text')
    try:
      return self.parse(text)
    except ValueError as exc:
      raise ValueError(f'{source}={text!r}: {exc}') from None


_REGISTRY: Dict[str, Opt] = {}
_BY_ENV: Dict[str, Opt] = {}


def declare(name: str, doc: str, **kwargs) -> Opt:
  """Register an option, refusing a name or a variable that is already taken."""
  if name in _REGISTRY:
    raise ValueError(f'option {name!r} is declared twice; a name is registered once '
                     f'so that a duplicate is an error and not an overwrite')
  opt = Opt(name, doc, **kwargs)
  if opt.env is not None:
    taken = _BY_ENV.get(opt.env)
    if taken is not None:
      raise ValueError(f'{opt.env} already sets option {taken.name!r}, '
                       f'so it cannot also set {name!r}')
    _BY_ENV[opt.env] = opt
  _REGISTRY[name] = opt
  return opt


def registry() -> Mapping[str, Opt]:
  """Every declared option, by name."""
  return dict(_REGISTRY)


def _spell(value: Any) -> str:
  if isinstance(value, bool):
    return '1' if value else '0'
  if value is None:
    return 'none'
  return str(value)


def _from_environment(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
  """Layers 2 and 3, flattened; the specific variable wins over the general one."""
  env = os.environ if env is None else env
  out: Dict[str, Any] = {}
  for item in env.get(OPTIONS_ENV, '').split(','):
    if not item.strip():
      continue
    name, sep, text = item.partition('=')
    name = name.strip()
    opt = _REGISTRY.get(name)
    if opt is None:
      raise ValueError(f'{OPTIONS_ENV} names an unknown option {name!r}; '
                       f'declared are {sorted(_REGISTRY)}')
    out[name] = opt.read(text if sep else '1', f'{OPTIONS_ENV}:{name}')
  for var, opt in _BY_ENV.items():
    text = env.get(var)
    if text is not None:
      out[opt.name] = opt.read(text, var)
  return out


class Options:
  """What a caller asked for, before any hardware is known.

  Holds only the options actually passed, so that "asked for nothing" is
  distinguishable from "asked for the default" -- the two are the same value
  and a different statement, and only the first follows a changing default.
  """
  __slots__ = ('_asked',)

  def __init__(self, **asked):
    unknown = sorted(set(asked) - set(_REGISTRY))
    if unknown:
      raise ValueError(f'unknown option(s) {unknown}; declared are {sorted(_REGISTRY)}')
    self._asked = tuple(sorted(
        (name, _REGISTRY[name].take(value)) for name, value in asked.items()))

  def asked(self) -> Dict[str, Any]:
    return dict(self._asked)

  def resolve(self, target) -> 'ResolvedOptions':
    """Settle every declared option against `target` (`Opt.base`)."""
    from_env = _from_environment()
    asked = self.asked()
    values: Dict[str, Any] = {}
    delta: Dict[str, Any] = {}
    for name, opt in _REGISTRY.items():
      base = opt.base(target)
      if name in asked:
        value = asked[name]
      elif name in from_env:
        value = from_env[name]
      else:
        value = base
      values[name] = value
      if opt.codegen and value != base:
        delta[name] = value
    return ResolvedOptions(values, delta)

  def __eq__(self, other):
    return isinstance(other, Options) and self._asked == other._asked

  def __hash__(self):
    return hash(self._asked)

  def __repr__(self):
    inner = ', '.join(f'{n}={v!r}' for n, v in self._asked)
    return f'Options({inner})'


def of_a_kernel(stated: Mapping[str, Any]) -> Options:
  """The options a kernel's description states for its build, as `Options`.

  Each value is read as `TF_OPTIONS` reads it, a switch or a number stated as
  one as well.  What the environment sets for the run is left out, since that
  goes before (`Options.resolve`).
  """
  if not isinstance(stated, Mapping) or not all(
      isinstance(name, str) for name in stated):
    raise ValueError(f'a kernel states its options as a mapping of names to '
                     f'values, not as {stated!r}')
  unknown = sorted(set(stated) - set(_REGISTRY))
  if unknown:
    raise ValueError(f'a kernel states unknown option(s) {unknown}; declared '
                     f'are {sorted(_REGISTRY)}')
  values = {
      name: _REGISTRY[name].read(_spell(value), f'a kernel\'s own {name}')
      for name, value in stated.items()}
  run = _from_environment()
  return Options(**{name: value for name, value in values.items()
                    if name not in run})


class ResolvedOptions:
  """One value per declared option, fixed, plus the delta that identifies it.

  Fixed because generation reads it from a dozen places and a pass that could
  answer a question differently the second time it is asked is not a
  configuration but a mood.
  """
  __slots__ = ('_values', '_delta')

  def __init__(self, values: Mapping[str, Any], delta: Mapping[str, Any]):
    object.__setattr__(self, '_values', dict(values))
    object.__setattr__(self, '_delta', dict(delta))

  def __setattr__(self, name, value):
    raise AttributeError(f'options are fixed once resolved; {name!r} cannot be set')

  def __getattr__(self, name):
    try:
      return self._values[name]
    except KeyError:
      raise AttributeError(f'no option {name!r}; declared are {sorted(self._values)}') from None

  def __contains__(self, name):
    return name in self._values

  def delta(self) -> Dict[str, Any]:
    """What this configuration says that the bare default for the same hardware
    does not.  Empty for the default build."""
    return dict(self._delta)

  def label(self) -> str:
    """The delta as text, canonical: same configuration, same spelling."""
    return ','.join(f'{n}={_spell(v)}' for n, v in sorted(self._delta.items()))

  def digest(self, length: int = 8) -> str:
    """A short hash of the delta, empty where there is none.

    Empty on purpose: a build that asked for nothing then contributes nothing
    to whatever names it, and its symbols do not move because this exists.
    """
    if not self._delta:
      return ''
    sha = hashlib.new('md5', usedforsecurity=False)
    sha.update(self.label().encode())
    return sha.hexdigest()[:length]

  def describe(self) -> str:
    """The delta for a generated file to carry, or a word saying there is none."""
    return self.label() or 'default'

  def __eq__(self, other):
    return isinstance(other, ResolvedOptions) and self._values == other._values

  def __hash__(self):
    return hash(tuple(sorted(self._values.items(), key=lambda kv: kv[0])))

  def __repr__(self):
    return f'ResolvedOptions({self.label() or "default"})'


# -- the options ------------------------------------------------------------- #

declare('align_shr_mem',
        default=True,
        doc='Round every shared-memory allocation up to the access alignment.')

declare('enable_sync_block_opt',
        default=True,
        doc='Drop barriers a data-flow argument shows to be redundant.')

declare('share_block_buffers',
        default=False,
        doc='Let the buffers of the block\'s shared arena share bytes where '
            'no statement occupies two of them, as the buffers of a '
            'multiplication\'s arena do (`pir.allocate`), instead of laying '
            'them out back to back.  For a block that runs phases one after '
            'another -- the multi-element layout\'s chained sections, an '
            'order\'s buffer dead once the next order has read it.  Taken '
            'only with `enable_sync_block_opt`: the barrier placement behind '
            'the allocator fences a write over the bytes another buffer was '
            'read from, which the builders\' own barriers, keyed on buffers, '
            'do not.  Off: every kernel as before.')

declare('enable_multibuffer',
        default=False,
        doc='Give a shared transfer `enable_wrap_loads` moves a second stage, '
            'and issue it at the head of the body instead of at its tail: a '
            'whole iteration ahead of its first read, into the stage the '
            'iteration does not read.\n'
            'For copies the hardware carries out asynchronously only -- a '
            'transfer written as loads and stores stalls on its loads where '
            'it is issued, at the head as at the tail.  The second stage '
            'doubles the buffer, and a launch pays for it in occupancy: over '
            'the corpus on sm_86, 17% more shared memory at `move_distance` '
            '1 and 84% at 2 (`tools/wrap_census.py`).  So it is asked for '
            'rather than given, off pending hardware numbers.  See '
            'backend/pir/wrap.py.')

declare('enable_move_loads',
        rule=lambda target: target.prefs.move_loads,
        parse=parse_bool,
        doc='Issue a transfer early and wait where the value is needed.\n'
            'The transfer moves up its statement list to hide its latency, '
            'and the wait stays at the first read; it stops where something '
            'between the two would write what it reads, and after '
            '`move_distance` transfers.  See backend/pir/move.py.\n'
            'On by default -- this switch exists so the default can be '
            '*priced*, not because it is in doubt. A pass with '
            'no way to be turned off is a pass whose contribution nobody has '
            'measured, and the same argument that put `preload_globals` behind '
            'a question applies to it.  Off under DPC++\'s SPMD lowering for '
            'Intel (`oneapi`), where what it moves spills '
            '(`Preferences.move_loads`); AdaptiveCpp\'s lowering of the same '
            'device is not measured and keeps it (`target.ONEAPI_ONLY`).')

declare('enable_wrap_loads',
        rule=lambda target: target.prefs.wrap_loads,
        parse=parse_bool,
        doc='Prefetch across the back edge: issue each transfer for the next '
            'element at the tail of the current iteration, after the last '
            'instruction that touches its buffer -- where '
            '`enable_move_loads` would put it in the loop unrolled once.  One '
            'buffer copy, register and shared destinations alike.  The same '
            'in any loop over constant bounds -- a merged run, a rolled '
            'reduction -- for its next trip; see backend/pir/wrap.py.  Off '
            'under DPC++\'s SPMD lowering for Intel (`oneapi`), where what it '
            'moves spills and a grid that covers the batch in one round has '
            'no next element (`Preferences.wrap_loads`); AdaptiveCpp\'s '
            'lowering of the same device is not measured and keeps it '
            '(`target.ONEAPI_ONLY`).')

declare('move_distance',
        default=1,
        doc='How many transfers a transfer is moved ahead by.  '
            '`enable_move_loads` lets one travel past this many earlier '
            'transfers of its pipeline before it stops (1: the one before '
            'it; `transfer_pipelines`); `enable_wrap_loads` wraps the '
            'transfers whose move runs across the back edge, which are the '
            'first this many of each pipeline in the body.  A dependence '
            'stops a transfer whatever the distance.')

declare('transfer_pipelines',
        default='path',
        parse=parse_str,
        doc='Which transfers form one pipeline for `move_distance`.  `path`, '
            'the default, gives every memory path its own: transfers into '
            'shared memory and transfers into registers move past each other '
            'without using up each other\'s distance, and '
            '`enable_wrap_loads` wraps the first `move_distance` of each.  '
            '`one` puts every transfer into one pipeline, as one counter would '
            'see them.  See backend/pir/transfers.py.')

declare('wrap_early',
        default=True,
        parse=parse_bool,
        doc='Issue a transfer `enable_wrap_loads` moves into the next '
            'iteration right behind the last access to its buffer in this one, '
            'rather than at the tail -- where its buffer is not shared with '
            'what the rest of the iteration holds, the allocator keeps it '
            'apart, so a buffer of its own buys the stretch behind that access '
            'as cover.  In a counted loop and in a batch loop without an '
            'element guard every moved transfer; in a guarded batch loop a '
            'transfer into registers, behind the last access inside the guard '
            'and, for a masked element, in the guard\'s other arm.  A copy into '
            'shared memory there keeps the tail, since a copy issued in one arm '
            'only would leave the count of groups in flight differing between '
            'the paths; `enable_multibuffer` moves it to the head instead.  No '
            'earlier than `issue_cover` ahead of its first read.')

#: What `Options.wrap_outputs` takes (`wrap_outputs_mode`).
WRAP_OUTPUTS = ('never', 'auto', 'always')


def wrap_outputs_mode(value) -> str:
  """`Options.wrap_outputs` as one of `WRAP_OUTPUTS`; a boolean reads as
  `always` or `never`."""
  if value is True:
    return 'always'
  if value is False:
    return 'never'
  mode = str(value).strip().lower()
  if mode not in WRAP_OUTPUTS:
    raise ValueError(f'wrap_outputs: expected one of {WRAP_OUTPUTS} or a '
                     f'boolean, got {value!r}')
  return mode


def parse_wrap_outputs(text: str) -> str:
  """`never`, `auto` or `always`, or a boolean for the first and the last
  (`Options.wrap_outputs`)."""
  low = text.strip().lower()
  if low in WRAP_OUTPUTS:
    return low
  return wrap_outputs_mode(parse_bool(text))


declare('wrap_outputs',
        default='never',
        env='TF_WRAP_OUTPUTS',
        parse=parse_wrap_outputs,
        doc='Read an output the body accumulates into -- `Q` in `Q += ...`, '
            'loaded into registers behind the product that adds onto it -- '
            'one element ahead, with the inputs `enable_wrap_loads` moves, '
            'whatever `move_distance`.  Read in its element, the load stands '
            'a few statements ahead of the add, and with few warps an SM '
            'nothing hides its round trip: SeisSol\'s order-8 F32 '
            '`neighboringFlux[0]` with 16-byte columns ran 2.0x on GH200 and '
            '1.15x on GB200 against 64-byte ones, and 0.91 and 0.82 with the '
            'read a trip ahead (`move_distance=2`, which takes it and a second '
            'transfer of every pipeline besides).  `never`, the default, reads '
            'it in its element.  `always` takes every such read the wrap pass '
            'can move.  `auto`, on NVIDIA, one that is exposed -- the '
            'element\'s last transfer, nothing of the element behind it to '
            'overlap -- in a body whose registers, as the model estimates them '
            '(`PTXAS_NEED`), are at the lowest occupancy step already, so that '
            'its image held across the back edge cannot cost a block, and '
            'stay within the register file with it.  The pass refuses an '
            'image the accumulation writes in place and a read behind the '
            'element\'s own write of the output.  Where a compiler for the '
            'target is found -- `TF_NVCC`, else `NVCC`, else `nvcc` on `PATH`, '
            'which has to be the one the kernel is built with -- a kernel '
            'that took such a read is compiled beside its twin without it, '
            'and the read stays only where the build taking it stores at most '
            '`OUTPUT_SPILL_SLACK` bytes more spill and keeps the blocks an SM '
            'where it would hold fewer than `OUTPUT_WARPS_FLOOR` warps an SM '
            '(`Generator._check_outputs`); where none is found, or a '
            'compilation fails, the estimate alone decides.  Unchecked, every '
            'loss J-wrap16 timed on GH200 was a read ptxas spilled: SeisSol\'s '
            'order-5 F64 `neighboringFlux[3]` and `[4]` 1.23x to 1.31x, its '
            'order-8 F32 `nodalFlux` 1.4x to 1.9x, where order-6 F64 '
            '`neighboringFlux` ran 0.31x to 0.37x.  Checked, it still loses: '
            'on every other kernel `auto` takes in SeisSol\'s CUDA builds '
            '(J-wrap16b, Vista 1207080, GH200) the check kept 87 takes, and 37 '
            'of them ran 1.01x to 1.15x -- `fsgFlux` (elastic at orders 5 and '
            '8 and two of its four at 6, viscoelastic at 7), the viscoelastic '
            '`dirichletFlux`, `local` and `fluxLocalAll` at orders 3 and 4 in '
            'F64 and its `fluxLocalAll` at order 5 in F32 -- with no spill and '
            'no block lost to tell them by; on GB200 (Horizon 133129) 17 of '
            'its 106 ran 1.02x to 1.08x.  Its refusals were right where they '
            'lost: all for spill (1.61x to 2.34x on GH200, 1.36x to 1.37x on '
            'GB200) and those for a block that left fewer than 16 warps an SM '
            '(1.03x to 1.15x, and 1.04x); the 8 that left 16 (`dirichletFlux` '
            'at order 8 in F32, 5 -> 4 blocks) ran 0.990x to 0.998x on GH200 '
            'and 0.925x to 0.933x on GB200, and the floor keeps them now.  So '
            'the default stays `never`.  See backend/pir/wrap.py.')

declare('pointer_stage',
        default=True,
        parse=parse_bool,
        doc='Read the pointer an element owns -- its entry in a pointer '
            'array, `Addressing.PTR_BASED` -- a whole iteration before the '
            'transfer that follows it, where `enable_multibuffer` issues that '
            'transfer at the head of the body.  There the copy for the next '
            'element follows its pointer right away, and the read of the '
            'pointer array is what the copy waits for; carried in from the '
            'iteration before, the pointer is there.  It costs a register per '
            'pointer, and the head reads the entries of the element after '
            'next.  Elsewhere the read at the head has the body ahead of the '
            'transfer as cover, and nothing changes.  See backend/pir/wrap.py.')

#: What `Options.coherent_pointers` takes (`coherent_pointers_mode`).
COHERENT_POINTERS = ('never', 'auto', 'always')


def coherent_pointers_mode(value) -> str:
  """`Options.coherent_pointers` as one of `COHERENT_POINTERS`; a boolean
  reads as `always` or `never`."""
  if value is True:
    return 'always'
  if value is False:
    return 'never'
  mode = str(value).strip().lower()
  if mode not in COHERENT_POINTERS:
    raise ValueError(f'coherent_pointers: expected one of {COHERENT_POINTERS} '
                     f'or a boolean, got {value!r}')
  return mode


def parse_coherent_pointers(text: str) -> str:
  """`never`, `auto` or `always`, or a boolean for the first and the last
  (`Options.coherent_pointers`)."""
  low = text.strip().lower()
  if low in COHERENT_POINTERS:
    return low
  return coherent_pointers_mode(parse_bool(text))


declare('coherent_pointers',
        default='never',
        env='TF_COHERENT_POINTERS',
        parse=parse_coherent_pointers,
        doc='On CUDA, read the element\'s pointer of an operand the kernel '
            'writes -- its entry in a pointer table, `Addressing.PTR_BASED` '
            'and `INDEXED_POINTER` -- with `ld.global.cg` (`__ldcg`) instead of '
            'the read-only path a `const` table is read through.  ptxas may '
            'move a read-only load anywhere, and sm_100a\'s moves the pointers '
            'of the outputs a body writes last down to their stores, ten '
            'instructions ahead of them: SeisSol\'s order-4 `derivative` '
            'with 16-byte columns waited there for I and dQ(2) in single '
            'precision and for three in double, 1.07x and 1.13x on GB200, '
            'where its 64-byte columns had every pointer read at the top of '
            'the trip.  Read so they stay at the top, at the same registers.  '
            'Pointers of operands only read are read as before.  `never`, '
            'the default, and `always` (a boolean reads as the two); `auto` '
            'from compute capability 10 on (sm_100a, sm_120), whose ptxas '
            'compiles the coherent read to the same loop -- the same '
            'instructions and registers, the loads at the top -- and not on '
            'sm_90a, where ptxas keeps the read-only loads at the top anyway '
            'and the coherent ones cost address arithmetic: SeisSol\'s o5 F32 '
            '`volume` 2.3 % more instructions in its loop, 1.06x on GH200.  '
            'And under `auto` the outputs the kernel assigns alone: one it '
            'only accumulates into (`Q += ...`) is read for the accumulation, '
            'where ptxas keeps its pointer, and `wrap_outputs` may read it a '
            'trip ahead, which a coherent pointer makes wait on L2.  The '
            'default stays `never` until the caller lays its data out by the '
            'device layout rule -- 16-byte columns on a 64-byte element base '
            '-- and asks for `auto` with it: under the rule sm_100a\'s ptxas '
            'sinks the derivative\'s output pointers and `auto` gains up to '
            '12 % there on GB200; with 64-byte columns it gains 1 % at most '
            'and cost the order-6 F32 derivative 6 %.  The rule is the '
            'caller\'s and is not told from the tensors\' padding: with '
            '64-byte columns SeisSol\'s derivative already leaves its outputs '
            'dQ(1) on unpadded, 80 bytes a column at order 4 as under the '
            'rule, and where a column\'s bytes are a multiple of 64 (F64 at '
            'orders 6 and 8) the two layouts coincide.')

declare('carry_element_index',
        default='auto',
        parse=parse_carry,
        doc='Where an element\'s entry of the launch\'s index list is read -- '
            'the operands of `Addressing.INDEXED` and `INDEXED_POINTER` reach '
            'their data through it.  It is read once, as one value every '
            'address through it takes, rather than once in each address; and '
            'where `enable_wrap_loads` reads the next element\'s entry for a '
            'transfer it issues ahead, the loop can carry that entry into the '
            'next iteration as the element\'s own, as the flag words ride the '
            'loop, with the first element\'s read in the peel.  Read at the '
            'top of the element, the entry is a load the addresses wait for '
            'before their own: through a pointer per cell, index, pointer and '
            'data are three dependent loads where a pointer table has two.  '
            'Carried, it is there -- and it holds a register from the top of '
            'the body to its first reader.  `auto` carries it where that '
            'stretch stays clear of the body\'s pressure peak -- through a '
            'pointer per cell, that takes SeisSol\'s volume and neighbor flux '
            'back under GB200\'s occupancy cliff -- and otherwise reads it at '
            'the top of the element, where the addresses through the list '
            'always stood (`pir.entries`); `always` carries it wherever the '
            'body still reads it; `never` reads it in each address.  Nothing '
            'changes for a kernel without such an operand.  See '
            'backend/pir/entries.py and backend/pir/wrap.py.')

declare('trip_reads',
        default=False,
        parse=parse_bool,
        doc='In a loop whose trips are counted -- a reduction `k_roll` rolls, '
            'typically -- read what a trip reads from global memory in place '
            'into a register array at the head of the trip instead, a slot '
            'per load, which `enable_wrap_loads` then fills a trip ahead.  '
            'Read in place, the operator\'s element is a load the products of '
            'the trip take at once; filled a trip ahead, it is there.  It '
            'costs a register per load of a trip.  See backend/pir/trips.py.')

declare('trip_shards',
        default=False,
        parse=parse_bool,
        doc='In a loop whose trips are counted -- a reduction `k_roll` rolls, '
            'typically -- copy what a trip reads from global memory in place '
            'into shared memory of the multiplication\'s own, the run of the '
            'operand the trip\'s lanes read, with the asynchronous copy, and '
            'read it there; `enable_wrap_loads` issues the copy a trip ahead, '
            'and with `enable_multibuffer` into a second stage at the head of '
            'the trip before.  No block barrier: the window is the '
            'multiplication\'s, and so is the barrier between the copy and the '
            'reads.  Where the target has the copy (`Target.async_staging`); '
            'ahead of `trip_reads`, which takes what is left.  See '
            'backend/pir/trips.py.')

declare('stack_elements',
        default=1,
        parse=parse_int,
        doc='How many consecutive elements of the batch one multiplication '
            'computes together.  Every operand an element owns gains a last '
            'axis of that extent and the ones the batch shares stay as they '
            'are, so a product against a shared operator comes out that many '
            'times wider: 56x9 by 9x9 becomes 56x9x2 by 9x9, a shape that '
            'fills a matrix instruction one element leaves half empty.  The '
            'batch loop visits a stack of elements per trip, each element '
            'reached through its own pointer; where the batch ends inside a '
            'stack, or a flag masks an element, nothing is written for it.  '
            'It costs registers and shared memory in proportion.  1 or 2; '
            'contractions, pointwise operations and reductions, without '
            'guards, and not under `launch_control`.  See '
            'plan/stacking.py.')

declare('issue_cover',
        default=512,
        parse=parse_int,
        doc='The most cover a transfer is issued with, in the units the '
            'emitter counts code in, a counted loop\'s body once per trip: one '
            '`move` takes further ahead of its first read goes back down '
            'behind `flatten`, and one issued early (`wrap_early`) goes no '
            'further ahead.  '
            'Cover beyond what hides a load\'s latency only holds its buffer: '
            'at some 600 to 800 cycles for a load from global memory and four '
            'warps on a scheduler, a warp issues 150 to 200 instructions in '
            'that time, and 512 leaves room.  0 is no limit.')

declare('bulk_copies',
        default=False,
        parse=parse_bool,
        doc='Copy a window into shared memory as one bulk copy by the tensor '
            'memory accelerator (`cp.async.bulk`, sm_90 and newer) instead of '
            'the sixteen bytes a thread of `cp.async`: issued by one thread of '
            'the multiplication, completing on an mbarrier every thread waits '
            'on, and counted in no group.  Only a window that is one run, of a '
            'multiple of sixteen bytes, on addresses the operand proves '
            'sixteen-byte aligned, without padded rows or a permutation, in a '
            'section\'s body; any other copy keeps `cp.async`.  One copy is '
            'in flight on a barrier, so a bulk copy keeps one stage under '
            '`enable_multibuffer`.  Off until measured against `cp.async`.')

declare('amd_async_copies',
        default=False,
        parse=parse_bool,
        doc='Stage into the LDS on AMD as NVIDIA stages into shared memory with '
            '`cp.async`: through the LDS-DMA (`global_load_lds`, gfx90a, gfx94x '
            'and gfx950), which moves a lane\'s four bytes from global memory '
            'into the LDS without a register.  Each wait for one is written '
            'out, `s_waitcnt vmcnt(N)` with N the copies issued behind it: the '
            'compiler places none in front of a read of what a copy wrote, '
            'and a read behind no block barrier reads the LDS before the copy '
            'lands.  Only where a multiplication is a whole number of waves '
            'and each lane moves one element of four bytes to its own place '
            'past a base the wave shares, which is the one destination the '
            'instruction writes; any other copy keeps the body to loads and '
            'stores.  On gfx1250 and gfx1251 through their copy into the LDS '
            '(`global_load_async_to_lds`) instead: each lane to an address of '
            'its own, 1, 4, 8 or 16 bytes, at any width of a multiplication, '
            'and each wait written on `asynccnt` -- which neither the compiler '
            'nor a block barrier waits for.  Off until measured: on gfx942 a '
            'copy a trip ahead did not beat an unrolled synchronous one, and '
            'no gfx1250 has run one.')

declare('amd_tensor_copies',
        default=False,
        parse=parse_bool,
        doc='On gfx1250 and gfx1251, with `amd_async_copies`, stage an '
            'operator the block preloads into the LDS as one tile of the '
            'tensor data mover (`tensor_load_to_lds`) rather than as a copy a '
            'lane: the block\'s first wave issues the whole run through a '
            'descriptor and waits for it on `tensorcnt`, and the barrier '
            'behind the wait shows it to the other waves.  Only where the '
            'block\'s lanes are a whole number of waves and the window is one '
            'run in order -- no rows of its own, no padded rows, no '
            'permutation; any other window, and a multiplication\'s own, keeps '
            'its copies a lane.  The descriptor\'s '
            'layout is the one LLVM\'s AMDGPU lowering, Triton and '
            'composable_kernel agree on (`hip.h`, `tensorDescriptorWords`).  '
            'Compiled only: no gfx1250 has run one.')

declare('enable_prefetch',
        default=False,
        parse=parse_bool,
        doc='Issue a cache hint for the next batch element at the top of the '
            'loop body, where the target has a data prefetch.\n'
            'Distinct from `enable_wrap_loads`, which moves the transfer '
            'itself: nothing is loaded here and nothing waits, so it costs no '
            'register and no buffer, and it is dropped outright on a target '
            'that cannot spell it. What it buys is the head of element k+1 '
            'being on its way while k is computed -- and under '
            '`Addressing.PTR_BASED` the pointer, which is the load every '
            'other address of that element depends on.\n'
            'Off pending numbers from hardware. A hint that arrives too early '
            'is evicted before its use and one that arrives too late is a '
            'wasted request, and which of the two a body does is a '
            'measurement.')

declare('prefetch_level',
        default='l2',
        parse=parse_str,
        doc='Which cache `enable_prefetch` asks for: `l1` or `l2`.\n'
            'A request rather than an instruction. NVIDIA spells both and is '
            'so far the only target that spells either; AMD takes a scope '
            'where this would be a level, and SYCL 2020 has no level at all, '
            'so the answer there is the same instruction both ways.\n'
            'L2 by default, because the distance this issues at is a whole '
            'loop body: L1 is small enough that the line is likely gone again '
            'before the iteration that wants it.')

declare('cache_hints',
        default='cg',
        parse=parse_str,
        doc='Which cache policy a global transfer that may take a hint gets: '
            '`cg` (L2 only: `__ldcg`/`__stcg`), `cs` '
            '(streaming, evict first at every level: `__ldcs`/`__stcs`) or '
            '`none`.\n'
            'Which transfers may take one is `hint_outputs`\'s question.  A '
            'hint is a cache policy and never a value, so the choice is a '
            'measurement: data a kernel reads once gains nothing from staying '
            'in a cache, and displaces the operators every element reuses.  '
            'NVIDIA spells both kinds, AMD one '
            '(`__builtin_nontemporal_*`), SYCL none.')

declare('hint_outputs',
        default=False,
        parse=parse_bool,
        doc='Let the outputs take the cache hint too.\n'
            'A load takes one where it is the only user of its source, and a '
            'store where its register source has no other user -- which an '
            'accumulated image never has.  So no output store of a SeisSol '
            'kernel takes one, and neither does the one read of a `+=` '
            'destination.  With this, a load takes the hint where it is the '
            'only reader of its source, and a store where nothing reads the '
            'destination but transfers (a `+=` destination\'s own preload).')

declare('atomic_accumulation',
        rule=lambda target: target.prefs.placement.atomic_accumulation,
        parse=parse_bool,
        doc='Let an accumulating result reach global memory as an atomic add '
            'rather than as a read, an add and a store.\n'
            'The vendor table decides by default -- AMD yes, NVIDIA no -- and '
            'the option exists so the two can be compared in one run.  What a '
            'comparison has to watch on NVIDIA: the atomic removes the '
            "destination *read*, which can free the load-moving pass to wrap "
            'an operand it left alone before, so the configurations differ in '
            'two things and not one.  `atomicAdd` with the result dropped is '
            'the non-returning `REDG`, and a lane mask costs nothing (it is '
            'predication); in a cache-resident microbenchmark the reduction '
            'beat the read-modify-write by 37 %, and at the bandwidth limit '
            'the two are equal because the write allocates the line either '
            'way.\n'
            'Only ever a preference: the body adds atomically only where '
            'nothing reads the sum -- not the element behind the store, not '
            'a register the sum passes through -- and the target has the '
            'instruction (`pir.atomics`).  Anything else goes out as the '
            'read, the add and the store.')

declare('preload_globals',
        rule=lambda target: target.prefs.preload_globals,
        parse=parse_bool,
        doc='Stage every `Addressing.NONE` operand into shared memory once per '
            'block, in the section prologue, instead of reading it from global '
            'inside the batch loop.\n'
            'A question and not a constant because the answer is a measurement '
            'nobody has taken on NVIDIA: the default is "AMD only", so the whole '
            'NVIDIA path -- including the tensor-core one, where a batch-constant '
            'operand would also carry a batch-constant *conversion* -- has never '
            'been compared against its own alternative.  A benchmark cannot ask '
            'a question the generator cannot be asked.\n'
            'On Intel it depends on the lowering rather than the vendor, which '
            'is why the default is the target\'s (`Target.prefs`).  Under the '
            'explicit vector every work-item holds its own copy of an '
            'operator, so staging it once per block is 1.71x over the twenty '
            'elastic kernels -- fifteen of them faster, up to 6.4x, and the '
            'five that lose give up 1 to 9 %.  '
            'Under SPMD the operators are read in place and the same switch is '
            '0.86x, ranging from 0.35x to 1.41x.  Both stay in the tuner\'s '
            'space, so the five are recoverable and the default is only where '
            'the walk starts.')

declare('split_predicated_load',
        rule=lambda target: target.prefs.split_predicated_load,
        parse=parse_bool,
        doc='Read a predicated load unconditionally at a clamped address and '
            'select the value afterwards, instead of predicating the load '
            'itself.\n'
            'For a miscompilation and not for the program; the two forms '
            'compute the same thing.  `p ? base[i] : 0` predicates the *load*, '
            'and the Intel device compiler carries that predicate backwards '
            'through the dependency chain: where a multiplication has fewer '
            'active rows than lanes, it concludes that the lanes above the '
            'active count produce nothing, drops their share of the register '
            'images staged for the same multiplication, and the broadcasts '
            'that read exactly those lanes read whatever the register held.  '
            'The loss is silent and exact -- the contraction steps whose '
            'source lane lies between the active count and the vector width; '
            '`tests/cases/tw_split_load` is the case, and `-cl-opt-disable` '
            'computes it.  Hoisting the load out of the conditional expression '
            'is what stops it: the load is then unconditional, nothing is '
            'predicated backwards, and the select on the value keeps the zero '
            'the false branch stands for.  Clamping the address is what makes '
            'the unconditional read legal.\n'
            'Both halves are needed.  Clamping alone, with the load still '
            'inside the ternary, still loses the steps; the barrier that looks '
            'like the obvious remedy makes it worse, from one wrong column to '
            'five.\n'
            'The same goes for a load that only some lanes may make and that '
            'has another value for the rest: a run of rows of an operand '
            'stored by its nonzeros (`Symbol.encode_values`), and the last '
            'round of a reduction along the lanes (`ReductionInstruction`).  '
            'Written as a branch with a value in both arms, IGC 1.x computes '
            'it wrong in two ways.  It reads one entry at the address of '
            'another plus a constant, and where a lane does not read that '
            'other one its index is negative and is widened to 64 bits with '
            'zeros (`GEPLowering::simplifyGEP`, repaired in 2.34).  And it '
            'moves a product into both arms and gives one arm\'s result the '
            'register from which the other still reads its factor.  '
            'SeisSol\'s kernels on the traces of a face came out wrong by that '
            'on the Max 1550 from order 4 on, 88 of 236.\n'
            'Intel only, and there only under SPMD: elsewhere a predicated '
            'load is one instruction and this would add a select to every one '
            'of them, and under the explicit-vector lowering the predicate is '
            'a mask over one work-item\'s own lanes -- it selects elements of '
            'a value, there is no other lane to read from, and an address '
            'clamped by a mask is not an address.')

declare('unguard_window_loads',
        default='auto',
        env='TF_UNGUARD_WINDOW_LOADS',
        parse=parse_bool_or_auto,
        doc='Write a window loaded into a register image of its own on every '
            'lane, the load held to the window by a select, instead of under '
            'the lane guard (`GlbToRegLoader._fresh_window`; F32, where lane '
            'guards are lowered to selects).  For a miscompilation: IGC 2.41.5 '
            '(compute-runtime 26.35) computes SeisSol\'s order-3 and order-5 '
            'F32 `volume` wrong around the guarded writes on the Max 1550, and '
            '2.40.13 and 2.42.6 compute them right (2.40.13 shares a register '
            'across a lane branch\'s arms in another kernel, SNG2 569217: '
            '`intel_spmd.GATE_REVISION`).  Not free: the unguarded '
            'form costs IGC registers, F32 `volume` 22 to 29 % and '
            '`neighboringFlux` 10 to 15 % on PVC.  `auto` writes it where the '
            '`ocloc` on PATH has an IGC that miscompiles the guarded form: '
            'the 26.35 runtime\'s 2.41.5, and 2.40.13 (NEO 39395), which '
            'computed the elastic order-5 `fsgKernel`\'s guarded windows '
            'wrong in its DPAS build (SNG2 569382; `load.UNGUARD_REVISIONS`, '
            '`toolchain.intel_neo_revision`).  Where the kernels are generated '
            'on one machine and built on another, the environment variable '
            '`TF_INTEL_NEO_REVISION` answers for the `ocloc` there, to every '
            'option that asks the one on PATH: it takes the compute-runtime\'s '
            'build, `40196.8`, or its release, `26.40.40196.8`.')

declare('zero_rounds_first',
        default='auto',
        env='TF_ZERO_ROUNDS_FIRST',
        parse=parse_bool_or_auto,
        doc='Under DPC++\'s SPMD lowering, a global store zeroes the rounds of '
            'the lanes its data starts or ends inside, on every lane and ahead '
            'of the data (`StoreRegToGlb._rounds_first`).  Otherwise the '
            'promised zeros come after the data under the negation of its '
            'guard: two stores split one round between `lead < c` and '
            '`lead >= c`, a shape whose arms IGC 2.40.13 and 2.41.5 give one '
            'register in other kernels (SNG2 569217).  A precaution: '
            'SeisSol\'s viscoelastic volumeExt computed right with the pair '
            'under 2.40.13, 2.41.5 and 2.42.6 (569626).  Not free: the first '
            'store then keeps a round of its image live, and under 2.42.6 the '
            'order-5 volumeExt ran 2.5 % slower, the order-6 one 1.5 % with '
            'DPAS.  `auto` zeroes first where the `ocloc` on PATH has 2.41.5 '
            'or 2.40.13 (`load.UNGUARD_REVISIONS`, the window loads\' set); '
            '2.42 and later, IGC 1.x and no `ocloc` keep the store as it was.')

declare('convert_lane_guards',
        rule=lambda target: target.prefs.convert_lane_guards,
        parse=parse_bool,
        doc='Lower a guard over a lane-varying condition the way the '
            'explicit-vector lowering always does (the PIR pass `if_convert`): '
            'arithmetic runs on every lane, reads become selects, and only a '
            'statement with a side effect keeps a branch of its own.\n'
            'For a miscompilation and not for the program, like '
            '`split_predicated_load`, and the same one met another way.  '
            'SeisSol\'s time derivative computes its last derivative on one '
            'lane, which reads by broadcast what the lanes above it computed, '
            'and assigns and stores the result under `if (lane < 1)`.  With '
            'its optimizer on, the Intel device compiler loses part of what '
            'those lanes contribute: on the Max 1550, 8 to 16 values an '
            'element of the last derivative and of the integral that adds it '
            'up, at orders 4 and 6 in both precisions, ahead of time and '
            'through the JIT alike, with every predicated load already split.  '
            '`-cl-opt-disable` computes it, and so does this, both ways; '
            'spelling the broadcast `select_from_group`, or turning off IGC\'s '
            'code sinking, does not.\n'
            'What it costs, over the twenty elastic kernels at orders 4 and 6 '
            'in both precisions: 0.3 % more time in geometric mean, from 13 % '
            'less (the order-4 derivative in double, which was wrong before) '
            'to 28 % more (`volume` at order 4 in double).\n'
            'Intel only.  Elsewhere a guard around a block of arithmetic is '
            'one branch, and this makes it one per statement that writes.')

declare('inline_pir_values',
        rule=lambda target: target.prefs.inline_pir_values,
        parse=parse_bool_or_auto,
        doc='Write a pure single-use value straight into its consumer instead '
            'of naming it.\n'
            'Off, every structured operation leaves a named temporary and the '
            'source grows -- which is the reason it is on.\n'
            'Inlined, a chain of sums is one expression at its last use, with '
            'every load it reads ahead of it.  nvcc keeps a text\'s order of '
            'loads and arithmetic, so those loads are all held at once, '
            'whatever order the body has them in.  `\'auto\'`, the default on '
            'NVIDIA, names every value where the body needs close to the '
            'whole register file, counted in its own order '
            '(`abstract_instruction._names_values`): there the body\'s order '
            'is what keeps it from spilling.  A body with room to spare is '
            'better off with its loads up front, which hides their latency.  '
            'And one for a group of elements (`multi_element`) has its order '
            'held by fences (`pin_loads`).\n'
            'It is a question '
            'and not a constant because the Intel device compiler reads our '
            'nesting: hoisting one predicated load out of a conditional '
            'expression moved `o6d:volume` by 2.2x and the suite by 1.13x '
            '(`split_predicated_load`), so how deeply the rest nests is worth '
            'asking about rather than assuming.  The answer on pvc is no: '
            'naming everything grows `elastic-linearck` order 4 and 6 from '
            '1116 to 1736 lines and the twenty kernels to 0.987x of the '
            'default, so what the compiler minds is a *predicated* load and '
            'not how deeply an expression nests.')

declare('write_out_picks',
        rule=lambda target: target.prefs.write_out_picks,
        parse=parse_bool,
        doc='Write out a loop whose index picks what a trip does, each trip '
            'with the arm it takes (the PIR pass `picks`): what a read of an '
            'operand stored by its nonzeros comes to where no address '
            'reaches all that the loop goes through (`Symbol.encode_values`).\n'
            'For a miscompilation and not for the program, which a compiler '
            'that unrolls the loop finds by itself.  Intel\'s does not where '
            'the loop comes out long.  With fewer rows than lanes the lanes '
            'past the last row then count the loop to its end and go on, into '
            'the broadcasts behind it, while those that fill the image have '
            'yet to load: SeisSol\'s tractions of a fault face at order 4, '
            'whose rotation is stored as two blocks, were wrong on the Max '
            '1550 in every column the rotation reaches, with the driver\'s '
            'compiler and with IGC 2.42.6.  And the image is an array in '
            'memory, since no offset into it is known.\n'
            'Under DPC++ and AdaptiveCpp on Intel; under the explicit vector '
            'the lanes are one, and elsewhere the compilers unroll the loop.')

declare('register_blocks',
        default=False,
        env='TF_REGISTER_BLOCKS',
        parse=parse_bool,
        doc='Declare a register image as blocks -- one buffer per run of its '
            'widest access, a column of the image -- where every access has a '
            'known offset inside one block, the short loops it is addressed '
            'through written out first so that the offsets are known '
            '(`pir.blocks`).  A whole image is one variable to the compiler: '
            'under the explicit vector one `simd` of its volume, which VC '
            'spills and fills in pieces around every `mad` once it is past '
            'the register file, and each column read is a copy out of it.  '
            'As blocks, the allocator can keep the live columns and spill the '
            'cold.  Under SPMD an access is one element of a lane\'s array, '
            'and the blocks are one-element arrays.\n'
            'Measured on PVC with the emitter-level prototype, under the '
            'explicit vector: `volume` spilled 60 to 95 % fewer scratch '
            'messages, and `localFluxAll` got worse.')

declare('register_values',
        default=False,
        env='TF_REGISTER_VALUES',
        parse=parse_bool,
        doc='Take the blocks of `register_blocks` to values -- which it '
            'implies: a store is what the block holds from there on, a load '
            'what it holds where the load stands, a narrower access a part '
            'inserted or sliced, a predicated one a select, and what a branch '
            'or a loop that stays stores a result of it or an argument of the '
            'loop (`pir.values`).  No block is memory then, and which column '
            'is live where is what the body says.  An option of its own, so '
            'that the arrays and the values can be measured apart, and the '
            'values switched off where they cost.')

declare('register_spill',
        default='off',
        env='TF_REGISTER_SPILL',
        parse=parse_register_spill,
        doc='What the body does with a value it cannot keep in registers where '
            'more is live than the budget (`register_budget`): `off`, nothing '
            '-- the compiler spills as it does; `remat`, a value that is a '
            'load of memory the kernel does not write, or a constant, is had '
            'again before its next read instead of kept across the gap, the '
            'one read again furthest ahead first (`pir.budget`); `shared`, '
            'that and then a value computed in the body is stored once into a '
            'slot of shared memory of its own lane and loaded from there '
            'before a read the gap holds it from (`pir.budget.spill_shared`, '
            '`register_shared`).  Implies '
            '`register_values`: '
            'the values a column holds are what is decided over.  Named for '
            'what the body does in place of the compiler\'s spill, and a '
            'choice of how, because the ways differ in what they cost: '
            'loading again costs a load and no memory.')

declare('register_budget',
        default=0,
        env='TF_REGISTER_BUDGET',
        parse=parse_int,
        doc='Bytes the register model (`pir.pressure`) may count live in a '
            'lane -- a work-item under the explicit vector -- before '
            '`register_spill` acts, or 0 for the target\'s own '
            '(`abstract_instruction.register_budget`).  In the model\'s own '
            'bytes, not the compiler\'s registers, so that a calibration '
            'moves it without a change of code.')

declare('register_shared',
        default=0,
        env='TF_REGISTER_SHARED',
        parse=parse_int,
        doc='Bytes of shared memory a multiplication may take for the values '
            '`register_spill=shared` spills there, or 0 for the target\'s own: '
            'what the multiplications the target keeps resident leave each '
            'without lowering their number (`abstract_instruction.'
            'shared_spill_bytes`).  More than that trades resident '
            'multiplications for registers.'),

declare('register_shared_volatile',
        default=True,
        env='TF_REGISTER_SHARED_VOLATILE',
        parse=parse_bool,
        doc='Access the slots `register_spill=shared` spills to as `volatile`: '
            'where the body stores and loads them, as often as it does.  Off, '
            'a compiler may take a load back from the store or from the load '
            'before -- IGC 2.41.5 kept 1665 of the order-8 dense `volume`\'s '
            '5245 loads back and 1284 of its 1928 stores -- and keep the '
            'register after all; on, it spilled 22720 B besides, against '
            '15232 off (8 KB of slots, listing).'),

declare('shared_operands_in_place',
        default=False,
        env='TF_SHARED_OPERANDS_IN_PLACE',
        parse=parse_bool,
        doc='Read a temporary that a shared buffer holds, where its '
            'multiplication reads it by broadcast -- it carries none of the '
            'destination\'s lead index -- from the buffer: one load hands '
            'every lane the element, and no register image of it is held to '
            'broadcast from (`MultilinearBuilder._make_load_op`).  SeisSol\'s '
            '`volume` holds `I x star(d)` there for the product with '
            '`kDivM(d)`.  Trades a load per element read for the registers of '
            'the image: on the Max 1550 a read of shared memory took 2.89 to '
            '2.99 ms against 2.60 for the split register broadcast at eight '
            'FMAs a broadcast (microbenchmark).'),

declare('register_left_over',
        default=-1.0,
        env='TF_REGISTER_LEFT_OVER',
        parse=parse_float,
        doc='The share of the excess over the register budget of a body as '
            'written -- under SPMD on Intel, of its values -- that may be left '
            'once its blocks are values and every load that pays is put back, '
            'for `register_spill` to put any back (`pir.budget.CLOSED_MIN`, '
            '`VALUES_CLOSED_MIN`); negative for the default, 1 or more to put '
            'back wherever a load pays.  For calibrating the stop against '
            'timings.')

declare('register_selects',
        default='auto',
        env='TF_REGISTER_SELECTS',
        parse=parse_bool_or_auto,
        doc='With `register_values`, whether a register block a store under a '
            'predicate writes becomes a value all the same, the store a select '
            'between what it stores and what the block held.  `auto`: '
            'everywhere but DPC++\'s SPMD lowering on Intel, where the block '
            'stays memory -- IGC 2.40.13 to 2.42.6 computed what feeds a '
            'broadcast only in the lanes such a select keeps -- although what '
            'feeds it is pinned there (`crosslane_pins`), select or branch '
            'alike.')

declare('register_unguard',
        default=False,
        env='TF_REGISTER_UNGUARD',
        parse=parse_bool,
        doc='With `register_values` under DPC++\'s SPMD lowering on Intel, let '
            'a store into a register block whose lane guard keeps nothing any '
            'read takes write every lane (`pir.values.unguard_register_'
            'stores`): fewer selects, and fewer values entering a guard to '
            'pin (`crosslane_pins`).  Off by default: on the Max 1550 (IGC '
            '2.41.5, 262144 elements, job 561193) it cost every load that pays '
            'put back with selects 3.6 % in geometric mean over SeisSol\'s '
            'elastic orders 6 and 8 and viscoelastic order 6 -- the order-8 '
            'dense `volume` +63 % against +2 % -- and the stop rule\'s order-6 '
            'dense `volume` +9 % against -13 %, though it took the order-6 '
            'sparse `derivative` as values from +23 to +12 %.'),

declare('crosslane_pins',
        default='auto',
        env='TF_CROSSLANE_PINS',
        parse=parse_crosslane_pins,
        doc='Where, under DPC++\'s SPMD lowering on Intel, a value that comes '
            'of a cross-lane read and enters a lane guard, a select as well '
            'as a branch, is handed through a volatile asm '
            '(`tensorforge::pin`), so that every lane computes '
            'it: right ahead of the first statement that '
            'takes it into the guard (`use`), right behind its definition '
            '(`definition`), or nowhere (`none`).  Without it the compiler '
            'computes the value in the lanes of the guard alone, and reads '
            'the other lanes from registers they may have overwritten: IGC '
            '2.40.13 to 2.42.14 do so in some kernels (`pir.values.'
            'pin_crosslane_sources`).  `auto` is `use`, unless the `ocloc` on '
            'PATH has an IGC that does without (`abstract_instruction.'
            'UNPINNED_REVISIONS`, none so far).  `none` is for measuring what '
            'the pins cost.')

declare('preload_partial',
        default=False,
        parse=parse_bool,
        doc='With `preload_globals`, stage the `Addressing.NONE` operands that '
            'fit into shared memory rather than all of them or none.\n'
            'Taken first-fit in the order the kernel declares them, under the '
            'block\'s limit; the rest are read from global memory.  Where the '
            'staged ones leave no room for one multiplication, the last one '
            'taken is dropped and the section built again, one at a time, '
            'instead of dropping them all.  `local_flux` at b = 80 has four '
            '25.6 KB operators against 64 KB on gfx942, and stages none of '
            'them without this.')

declare('inline_constants',
        rule=lambda target: target.prefs.inline_constants,
        parse=parse_int,
        doc='Most non-zero entries of a batch-constant broadcast operand -- `B` '
            'in `C = A B` -- whose numbers the description carries, for the '
            'kernel to take them as literals; 0 takes none.\n'
            'An FMA then reads the number as an immediate, and a zero drops its '
            'product.  Only where every reduction reading the operand unrolls '
            'whole (no `k_roll`, no extent over `k_unroll_max`): a literal has '
            'no address a loop could index.  The interface keeps the pointer '
            'and does not read it, as with `argument_constants`, which takes '
            'what this leaves.\n'
            'Large on NVIDIA, where a 32-bit immediate fits the instruction: in '
            'a chain of four 9x9 operators on sm_120 the kernel had 768 '
            'instructions instead of 888 by value, and ran as fast as by value '
            '-- both about 1.5 % ahead of memory; the chain is memory-bound.  '
            'Small elsewhere: on AMD a literal is another dword per instruction '
            'or a scalar register, of which there are about a hundred -- the '
            'same chain with its 81-entry operators as literals was 6 % slower '
            'on gfx1150 than read from the constant space; Intel is unmeasured.')

declare('argument_constants',
        rule=lambda target: target.prefs.argument_constants,
        parse=parse_bool,
        doc='Pass a batch-constant operand every product reads as a scalar -- '
            '`B` in `C = A B` -- by value, with the numbers the description '
            'carries for it, instead of reading the buffer the caller passes.\n'
            'The numbers then live where kernel arguments do: the constant '
            'bank on NVIDIA, which an FFMA takes an operand from (sm_120: '
            'LDCU into a uniform register, and no LDG).  The interface does '
            'not change -- the launcher still takes the pointer and does not '
            'read it -- so this is only right where the description\'s numbers '
            'are the buffer\'s, as they are for a constant matrix.  What does '
            'not fit `max_argument_size` stays in memory, first fit in '
            'declaration order.\n'
            'NVIDIA only by default: on AMD the same read out of device memory '
            'through the constant space is a scalar load already and measured '
            'as fast or faster; Intel is unmeasured.')

declare('preload_roles',
        default='all',
        parse=parse_str,
        doc='Which `Addressing.NONE` operands `preload_globals` stages: `all`; '
            '`broadcast` -- only those no operation reads along the lead '
            'index, `B` in `C = A B`; or `lead`, the others.\n'
            '`lead` is the one for AMD\'s constant space: a broadcast operand '
            'left in memory is read at one address by every lane, which is a '
            'scalar load into the register a `v_fma` takes as it is.\n'
            'Those are a scalar to every product, and staged each element is '
            'one broadcast read from shared memory.  The operands read along '
            'the lead are the ones whose staging can cost the block its '
            'occupancy: on sm_120 staging all of them made `local_flux` 12 % '
            'faster and the damage kernel, with three 14 kB `kDivM`, 23 % '
            'slower.  The rest are read from global memory, as '
            '`preload_partial` leaves them.')

declare('preload_shards',
        rule=lambda target: target.prefs.preload_shards,
        parse=parse_bool,
        doc='Keep what fits of the batch-constant operands read from global '
            'memory inside the batch loop in the block\'s shared memory, a '
            'shard at a time, instead of all of an operand or none of it '
            '(`preload_globals`, `preload_partial`).\n'
            'A shard is what one load reads across the lanes of a '
            'multiplication -- a lane block of a column -- and the block '
            'copies the shards that fit in ahead of the loop, those whose '
            'loads stand nearest their readers first (`pir.shards`).  What '
            'fits: as much as a block can take more and an SM still hold as '
            'many blocks, by shared memory and threads '
            '(`Generator._shard_budget`), or `preload_shard_budget`.\n'
            'On by default on AMD (`Target.prefs`): at order 8 in double '
            'precision no operator fits a block whole, and on the MI300A the '
            'shards took SeisSol\'s `volume` from 42.5 to 33.1 ns an element and '
            'its `derivative` from 166 to 150, with nothing at order 6 slower.  '
            'Elsewhere unmeasured.')

declare('preload_shard_budget',
        default=0,
        parse=parse_int,
        doc='Bytes of shared memory a block\'s shards (`preload_shards`) may '
            'take, up to what the block can take at all, in place of what '
            'keeps the blocks an SM holds -- which counts no registers, so '
            'where they bind first, as on AMD at order 8, a block can take '
            'more than that at no cost.  0 is that default.')

declare('sycl_grf',
        default='default',
        parse=lambda text: text.strip(),
        doc='The register file a SYCL kernel on Intel asks IGC for, as a kernel '
            'property (`grf_size`, DPC++ only): `128` or `256` general registers '
            'a thread, or `auto` for IGC to choose per kernel '
            '(`grf_size_automatic`).  `default` is 256 under the explicit '
            'vector, which is sized for it.  Under SPMD on the Data Center GPU '
            'Max it is decided by what a thread holds of the kernel '
            '(`generators.scratch`): no property up to three quarters of the '
            'small file; past that 256, but `auto` where the `ocloc` on PATH '
            'has IGC 2.42.6 or later, which chooses well, and the kernel is '
            'not addressed from the lanes\' places (`lane_bases`).  256 halves '
            'the threads in flight and spills less: in SeisSol on PVC (oneAPI '
            '2025, elastic order 6) projectToDR went from 1477 to 397 us a call '
            'and the derivative from 294 to 191, but the volume from 187 to '
            '202.')

declare('esimd_unroll_fence',
        default=0,
        env='TF_ESIMD_UNROLL_FENCE',
        parse=parse_int,
        doc='The mask of an `esimd::fence` written between the trips of a loop '
            '`register_blocks` writes out, under the explicit vector only; 0 '
            'for none.  128 is vISA\'s software fence, a barrier to the '
            'scheduler that emits nothing.')

declare('sycl_split_broadcast',
        default=2,
        env='TF_SYCL_SPLIT_BROADCAST',
        parse=parse_int,
        doc='Under SPMD SYCL with a stated sub-group (oneAPI on Intel), how many '
            'multiplications a sub-group may hold for their broadcasts to be '
            'split: one `group_broadcast` per multiplication, each from a lane '
            'the whole sub-group agrees on, and a select by the work-item\'s '
            'own (`tensorforge::split_broadcast`, '
            '`tensorforge_device/sycl_spmd.h`).  Beyond it, and at 0, a '
            'broadcast reads at an index per work-item (`select_from_group`), '
            'which IGC writes as an indirect register access.  On the Max 1550 '
            '(IGC 2.41) two a sub-group -- eight lanes a multiplication -- '
            'split ran the order-4 kernels of eight fused simulations up to '
            '62 % faster than the default lanes, where the indirect read had '
            'gained only in `localFluxAll` in double precision; four a '
            'sub-group split lost to the default almost everywhere, at four '
            'broadcasts and three selects a read.')

declare('spmd_block_runs',
        rule=lambda target: target.prefs.spmd_block_runs,
        env='TF_SPMD_BLOCK_RUNS',
        parse=parse_bool,
        doc='Under SPMD SYCL with a stated sub-group (oneAPI on Intel), read a '
            'run of a multiplication\'s reads -- of one global buffer, at '
            'offsets one sub-group apart, a lane each -- as one sub-group '
            'block read (`sub_group::load`, `tensorforge::subGroupRun`, '
            '`pir.block_reads`): work-item `l` gets element `l` of each read '
            'in order, where every read was a message of its own.  Only where '
            'the multiplication is the sub-group, for up to eight reads and '
            'a power of two of them, inside the buffer\'s own extent.  The '
            'explicit vector reads its runs as one block message already.  '
            'On under DPC++\'s SPMD lowering for Intel (`oneapi`), where it '
            'was measured: 0.95x the time over 41 SeisSol kernels on the Max '
            '1550, every result bit-identical (`Preferences.spmd_block_runs`).')

declare('lane_bases',
        default='auto',
        env='TF_LANE_BASES',
        parse=parse_bool_or_auto,
        doc='Under DPC++\'s SPMD lowering for Intel GPUs (`oneapi`), address '
            'global memory from each lane\'s own place in it '
            '(`pir.lane_bases`): what the lane adds to an index goes to the '
            'pointer once an element, `glb_m0_lane = glb_m0 + lead`, and an '
            'access adds a number to that which all lanes agree on.  With the '
            'lane in the index IGC adds the two up ahead of the loop over the '
            'batch, for every access, and holds the sums through it, 128 '
            'bytes each for sixteen lanes.  `auto` does it on the Data Center '
            'GPU Max, for the kernels whose registers have no room for them '
            '(`abstract_instruction.LANE_BASES_FROM`), and with IGC 2.42.6 or '
            'later, by the `ocloc` on PATH, where that is for the addresses '
            'alone (`LANE_BASES_LATER`, `LANE_BASES_FIT`), and in every loop '
            'of a kernel or in none: what does not fit without them that one '
            'compiles again by itself.  Where the kernels are generated on one '
            'machine and built on another, `TF_INTEL_NEO_REVISION` says which '
            'IGC it is (`unguard_window_loads`).  A kernel with a row of the '
            'PVC table gets what its row says (`pvc_table`).')

declare('sycl_lane_anchor',
        default=False,
        env='TF_SYCL_LANE_ANCHOR',
        parse=parse_bool,
        doc='Under DPC++\'s SPMD lowering (`oneapi`), spell the lane inside '
            'the per-element batch loop as `item.get_local_id(2) + '
            '(size_t)(batchId >> 63)`: the same value for every element, but '
            'no longer invariant in the loop -- what '
            '`intel_spmd._Product._anchor` does for the DPAS tiles, for the '
            'lane itself.  IGC\'s first '
            'attempt otherwise computes everything the lane decides -- '
            'guards, index sums, selects, the 64-bit addresses of the '
            'batch-constant operators\' reads -- ahead of the batch loop and '
            'holds it through it, and keeps that attempt where its spill '
            'stays under about 16 KB; past that its retry computes the same '
            'in the loop.  The viscoelastic order-6 `neighborFluxExt[0]` '
            'spills 15424 B so and is kept (IGC 2.41.5, 14.06 ns an element '
            'on the Max 1550; anchored 0 B and 11.28 ns): the sub-group runs '
            '(`spmd_block_runs`) took its first attempt from 16768 B, which '
            'IGC retried to nothing, to just under the threshold.  Whether '
            'the anchor pays depends on the kernel and on how IGC schedules '
            'it: 0.61-0.97x the time on most of 30 SeisSol kernels in single '
            'precision, but up to 1.58x where IGC chains the FMA '
            'accumulations of the anchored loop.  Applied at the emission, '
            'to the text the batch loop\'s body is written in, so that the '
            'passes reading the lane see it as before; those that take a '
            'value out of a loop, or have it read one from ahead of it, '
            'leave to this loop what the lane decides.  Not for the explicit '
            'vector, AdaptiveCpp, or under `sycl_dpas`; off by default.')

declare('sycl_dpas',
        default=False,
        env='TF_SYCL_DPAS',
        parse=parse_bool_or_auto,
        doc='Compute single-precision products of a batch-constant operator '
            'with DPAS under DPC++\'s SPMD lowering on the Max 1550 (pvc), '
            'sixteen lanes a multiplication (`primitives/intel_spmd.py`): the '
            'operator as the instruction\'s B, its rows over the lanes, the '
            'element\'s operand as A, eight output columns an instruction, '
            'each product three TF32 ones (3xTF32, about F32\'s accuracy).  '
            'The accumulator is the lowering\'s own register image -- lane '
            'a row, the columns in registers -- so a product handed on to '
            'the next is not laid out again; the element\'s operand is, by '
            'one exchange of the sub-group per pair of columns and lane slot.  '
            'Needs IGC 2.42 or later: the call is the OpenCL builtin '
            '`intel_sub_group_tf32_tf32_matrix_mad_k8`, which IGC 1.0.15468 '
            'builds without a word and leaves undefined, so that the kernel '
            'stops at its first launch, and IGC 2.40.13 and 2.41.5 give one '
            'register to a value one arm of a lane-divergent branch writes '
            'and to the sub-group broadcasts the other arm reads, computing '
            'DPAS kernels wrong (`intel_spmd.GATE_REVISION`); the generator '
            'asks the `ocloc` on PATH and stops with the reason instead '
            '(`intel_spmd.igc_refusal`), and where there is no `ocloc` to '
            'ask builds as asked.  Where nobody asks, the PVC table may take '
            'the path for a kernel it has a row for (`pvc_table`), with IGC '
            '2.42 or later alone.  A probe on SNG2 (icpx 2025.2.1, IGC '
            '2.41.5) put a chain of four dense 56 x 56 products on '
            'register-resident data 30 to 38 % ahead of the FMA path, and a '
            'single product, which is bound by memory, even.  On SeisSol\'s '
            'kernels in single precision (Max 1550, batch 262144, ns an '
            'element, the FMA path against DPAS, with operator copies, the '
            'default under it): elastic order 6 derivative 27.2 / 19.9, '
            '`localFluxAll` 25.5 / 17.6, `neighboringFlux[0]` 11.2 / 7.3, '
            '`volume` 16.5 / 12.8; order 8 150.0 / 125.6, 81.3 / 72.0, 20.3 '
            '/ 15.4, 62.1 / 32.9; viscoelastic order 6 derivative 310.0 / '
            '221.3 (560.4 with every reader of a table at one anchor, '
            '`sycl_dpas_distinct_reads`), `fluxLocalAll` 90.2 / 59.1, '
            '`neighborFluxExt[0]` 11.0 / 12.3, `volumeExt` 23.2 / 13.2; order '
            '8 1979 / 1016 (3955), 335.8 / 174.0, 38.4 / 31.0, 87.9 / 79.2 '
            '(the derivatives SNG2 566765, the rest November).  Off by '
            'default.  `auto` lets '
            '`autotune=lanes` decide per kernel, with the fence '
            '(`tuning._dpas_candidates`); without that rule it builds the '
            'FMA path.')

def serves_pvc_table(target) -> bool:
  """Whether the table can speak for `target`: DPC++'s SPMD lowering of the
  Data Center GPU Max (`oneapi` on `pvc`).  `Options.pvc_table`'s rule."""
  return (getattr(target, 'backend', None) == 'oneapi'
          and not getattr(target, 'explicit_simd', False)
          and str(getattr(target.hw, 'model', '')) == 'pvc')


declare('pvc_table',
        rule=serves_pvc_table,
        env='TF_PVC_TABLE',
        parse=parse_bool,
        codegen=False,
        doc='Build a kernel the PVC table has a row for (`generators.'
            'pvc_table`) the way the row says, where the caller left the '
            'choice to TensorForge: DPAS (`sycl_dpas`), the lanes form '
            '(`multi_element` `auto`), or the FMA path with the lane anchor '
            '(`sycl_lane_anchor`) and the sub-group runs (`spmd_block_runs`) '
            'as measured, and with its packed operands `held` where that was '
            'the faster (`pack_reads`).  A row names a kind of kernel by its '
            'operations, how every operand is stored and laid out (not its '
            'values) and its precision, and was measured offline '
            'on the Max 1550 (SNG2): nothing is compiled at generation to '
            'choose, and a kernel without a row keeps today\'s text.  A '
            'caller who asks for any of the first four options, or for '
            '`autotune`, gets no row; one who asks for `pack_reads` gets the '
            'row but for that.  DPAS only with IGC 2.42 or later on '
            'PATH (`intel_spmd.dpas_available`): below, or with no `ocloc` '
            'to ask and none stated (`TF_INTEL_NEO_REVISION`), a DPAS row '
            'builds the FMA path with its other columns.  '
            'A row whose arithmetic is below `accuracy` gives way to the FMA '
            'path.  The kernel\'s comment names the row and what it took.  On '
            'DPC++\'s SPMD lowering of the Max 1550 (`oneapi` on `pvc`), '
            'off elsewhere.  Off, every kernel keeps today\'s text; the '
            'option itself names nothing, since what a row chose shows as the '
            'options it set.')

declare('sycl_dpas_min_depth',
        default=16,
        env='TF_SYCL_DPAS_MIN_DEPTH',
        parse=parse_int,
        doc='Contraction steps below which a product stays off the SPMD DPAS '
            'path (`sycl_dpas`).  The instruction contracts eight steps, and '
            'the element\'s operand is laid out for it whatever the '
            'operator holds, so a short contraction pays the layout for '
            'little arithmetic: SeisSol\'s 9 x 9 star products would be '
            'seven sixteenths padding.')

declare('sycl_dpas_fence',
        default=False,
        env='TF_SYCL_DPAS_FENCE',
        parse=parse_bool,
        doc='Under `sycl_dpas`, read each operator tile one ahead of its '
            'products and put a fence of the sub-group between one tile\'s '
            'products and the next (`Lexic.pin_fence`, which IGC moves no load '
            'across).  IGC otherwise reads a product\'s tiles as early as it '
            'can, which costs registers -- and while the fragments were '
            '`sycl::vec`, spills: the fence took SeisSol\'s order-6 kernels in '
            'single precision from 1 746 - 8 554 spill references to 750 - '
            '5 531.  In OpenCL\'s vectors it is a question per kernel (Max '
            '1550, IGC 2.41.5, batch 262144, ns an element without and with '
            'it): elastic order 6 derivative 19.9 / 28.9, `localFluxAll` '
            '17.6 / 16.5, `neighboringFlux[0]` 7.3 / 7.4, `volume` 12.8 / '
            '13.5; order 8 125.6 / 118.6, 72.0 / 77.2, 15.4 / 16.9, 32.9 / '
            '44.1; viscoelastic order 6 `fluxLocalAll` 59.1 / 54.1, '
            '`volumeExt` 13.2 / 13.4; order 8 174.0 / 246.6, 79.2 / 76.5 -- '
            'off, which `sycl_dpas=auto` under `autotune=lanes` answers per '
            'kernel.')

declare('sycl_dpas_distinct_reads',
        default=True,
        env='TF_SYCL_DPAS_DISTINCT_READS',
        parse=parse_bool,
        doc='Under `sycl_dpas`, read an operator copy\'s table at an anchor of '
            'its own where an earlier reader reads the same table: the copies '
            'of one operator over one window are one table, and with the one '
            'anchor every reader reads the same addresses of it -- constant '
            'memory, so the compiler merges a later reader\'s reads into the '
            'first\'s and holds the tiles in between (`intel_spmd._Product.'
            '_anchor`, `operator_copies`).  SeisSol\'s viscoelastic '
            'derivative multiplies the same `kDivMT` windows in every step: '
            'IGC 2.41.5 kept 180 of its 450 tile reads at order 6 and 681 of '
            '2380 at order 8, and spilled what it held.  Max 1550, batch '
            '262144, ns an element, the FMA path / DPAS with one anchor / with '
            'the readers told apart: order 6 310.0 / 560.4 / 221.3, order 8 '
            '1979 / 3955 / 1016.  A kernel whose tables have one reader each '
            'is the same text either way: of SeisSol\'s, every kernel of a '
            'time step but the viscoelastic derivative.  The dynamic '
            'rupture\'s `projectToDR` and `fsgKernel` read one table several '
            'times and take anchors of their own too, unmeasured.  On by '
            'default; off is the one anchor.')

declare('sycl_dpas_block2d',
        default=False,
        env='TF_SYCL_DPAS_BLOCK2D',
        parse=parse_bool_or_auto,
        doc='Under `sycl_dpas`, lay each operator copy the file defines '
            '(`mma_operator_copies`) out as a 2D surface sixteen floats '
            'wide, a tile\'s two TF32 halves sixteen rows of it, and read a '
            'tile with one 2D block message of the sub-group '
            '(`tensorforge::subGroupBlock2d`, '
            '`cl_intel_subgroup_2d_block_io`) where it is two vector reads '
            'a work-item: one kilobyte a message, as the hand-written PVC '
            'volume reads its operator (hvp).  Only a copy the file defines, '
            'whose table is aligned to 256 bytes: an operator the caller '
            'prepares keeps the tiles.  `auto`: where a product\'s tiles span '
            'at most four lane slots (`intel_spmd.AUTO_SLOTS`), SeisSol\'s '
            'order 6 and below.  Measured on the Max 1550 (IGC 2.41.5, batch '
            '262144, ns an element, the tiles against the blocks), SeisSol\'s '
            'volume in single precision at order 6 12.78 / 11.30, at order 8 '
            '32.91 / 51.97: there IGC\'s scheduler ahead of register '
            'allocation took the blocks to 7.7 kB of spill against the '
            'tiles\' 2.8.  Off by default.')

declare('sycl_element_blocks',
        default=False,
        env='TF_SYCL_ELEMENT_BLOCKS',
        parse=parse_bool_or_auto,
        doc='Under SPMD SYCL for Intel (oneAPI) with a sub-group of 16 that is '
            'the multiplication, read and write an element\'s operands in '
            'global memory -- I, Q, the derivatives -- by 2D block messages '
            'of the sub-group over the element\'s own storage: its columns '
            'the rows of a surface, a lane slot of 16 rows and eight columns '
            'one message, the ninth another (`tensorforge::elementBlock2d`, '
            '`elementBlock2dStore`, `cl_intel_subgroup_2d_block_io`), where '
            'each (slot, column) is a message of its own.  The surface is the '
            'element\'s, so no stride between elements is assumed and a '
            'shuffled or repeating pointer table is read as it is.  Only F32 '
            'operands stored dense in their box, a column at least 64 bytes '
            'and a whole number of 16, a slot inside its column -- the last '
            'slot of a column of no whole number of slots (56 rows, 120) is '
            'read as the 16 rows that end with the column and rotated into '
            'place across the sub-group (`sycl::shift_group_left`); a write '
            'only of slots every lane of which it writes today (whole slots, '
            'full-lane tails) and of such a last slot, merged with the upper '
            'lanes of the slot before, an accumulation\'s other ragged slots '
            'keep their lanes\' writes.  The messages want a 64-byte base: '
            'the element '
            'needs only the alignment its pitch and 64 share -- 32 bytes for '
            'SeisSol\'s padding to 32 on PVC -- and the surface starts the '
            'pitches before it that are on the boundary.  That is checked on '
            'the device, once an element (`tensorforge::elementBlocks`), and '
            'the element body is built twice, the blocks behind the check and '
            'today\'s reads and writes behind its failure: a branch around '
            'each transfer kept a fifth of the instructions the blocks save '
            '(SeisSol\'s order-6 volume) and two copies of the body cost the '
            'static code twice and IGC\'s time 1.3 to 2 times (order-8 '
            '`localFluxAll` 60 to 113 s, IGC 2.41.5) -- a cost of SeisSol\'s '
            'build should the option ever be a default; the two bodies '
            'exclude each other, and the flow of values and the code size '
            'that splits a kernel (`fission`) take them so.  Without a check '
            'where `element_base_align` promises the alignment.  pvcport J6b '
            '(Max 1550, SeisSol\'s elastic kernels, each kernel its best form '
            'against the best without blocks): the step -8.5 % at order 6 and '
            '-7.9 % at order 8 on 64-byte columns, -1.2 % and 0 on SeisSol\'s '
            'PVC layout before its last slots were blocks; the derivative '
            'lost everywhere.  pvcport J7 (orders 5 to 8, those two layouts '
            'and the layouts step-2 rule, the blocks under `sycl_dpas` '
            'against `sycl_dpas` alone): the volume x0.86-1.00 and '
            'localFluxAll x0.70-0.96 at orders 5 to 7; at order 8 the volume '
            'behind (x1.11-1.22), localFluxAll on two of the three layouts; '
            'the neighbor flux behind on SeisSol\'s PVC layout and the step-2 '
            'rule, x1.10-1.35 at orders 6 to 8; the derivative behind at '
            'every order.  `auto`: the blocks where those timings say they '
            'pay (`element_blocks.auto_refusal`) -- under `sycl_dpas`, not '
            'for a body that reads an operand it wrote back for another\'s '
            'product (the derivative), at most six lane slots a column (not '
            'at order 8), and only where the body writes an operand more than '
            'once (the volume\'s and localFluxAll\'s accumulations; the '
            'neighbor flux writes its Q once) -- a calibration on three '
            'kernels: J7\'s step 2-9 % faster at orders 5 to 7.  Under '
            '`sycl_dpas_block2d` not where the body writes an operand more '
            'than three times: localFluxAll\'s four writes lost the blocks '
            'under the operators\' 2D blocks at every order pvcport J9 '
            'timed, the volume\'s three paid.  Off by default.')

declare('sycl_element_streaming',
        default=False,
        env='TF_SYCL_ELEMENT_STREAMING',
        parse=parse_bool,
        doc='Under `sycl_element_blocks`, the element blocks L1-uncached: reads '
            'L3-cached, writes written back at L3 (LSC cache options 2), so '
            'that the operator tiles the element\'s products read keep L1 -- '
            'through IGC\'s cache-opts forms of the 2D block messages '
            '(`__builtin_IB_subgroup_block_{read,write}_flat_cacheopts_u32_*`), '
            'which the extension\'s builtins have no cache option for and an '
            'annotated pointer does not reach.  IGC-internal names that IGC '
            '2.41.5 and 2.42.6 resolve: refused, naming the reason, where the '
            '`ocloc` on PATH does not (`toolchain.intel_block2d_cacheopts`), '
            'never a quiet return to the plain messages.  The per-lane '
            'transfers are as they are.  pvcport J6b (Max 1550, against the '
            'blocks without it): it pays for order-8 `localFluxAll` (-13 % on '
            '64-byte columns, -18 % on SeisSol\'s PVC layout), where keeping '
            'L1 for the operator tiles was the point; elsewhere it is noise '
            'or costs, up to 14 %, but for the order-8 derivative on 64-byte '
            'columns, -36 %: IGC allocating that build with 1.2 kB of spill '
            'instead of 62.  Off by default.')

declare('sycl_element_prefetch',
        default=False,
        env='TF_SYCL_ELEMENT_PREFETCH',
        parse=parse_bool,
        doc='Under `sycl_element_blocks` on (not `auto`) and `prefetch_data`, '
            'the next '
            'element\'s operands that have an element surface hinted by 2D '
            'block prefetches over their storage, where `prefetch_data` asks '
            'for a line a lane: rows of 256 bytes from the 64-byte line the '
            'element starts in, up to 32 rows a message, and what is left of '
            'the last row by pieces of 64 and 32 bytes -- the widths a 2D '
            'block prefetch takes -- L1 uncached and L3 cached (`tensorforge::'
            'elementPrefetch2d`).  Every element is hinted, aligned or not.  '
            'SeisSol\'s I with columns of 64 and 128 floats: two messages '
            'against nine and fifteen; of 56 and 120 (its PVC layout): one or '
            'seven against six, two or five against fifteen, by where the '
            'element starts.  Through IGC\'s prefetch forms, refused as '
            '`sycl_element_streaming` is where the `ocloc` on PATH does not '
            'resolve them.  pvcport J6b (Max 1550, the volume): up to 8 % '
            'ahead of the hint a lane on 64-byte columns at order 6, nothing '
            'on SeisSol\'s PVC layout, and at order 8 every hint costs, this '
            'one '
            'the less.  Off by default.')

declare('element_base_align',
        default=0,
        env='TF_ELEMENT_BASE_ALIGN',
        parse=parse_int,
        doc='What the caller promises of every element\'s operand pointers, '
            'the extra offset included, in bytes: aligned to this many, 0 for '
            'no promise.  Read by `sycl_element_blocks`: an operand whose '
            'surface needs no more alignment than the promise is read and '
            'written by blocks without the check, and where that holds of '
            'every such operand of a body the body is built once.  32 is what '
            'SeisSol\'s layout states on PVC: its buckets start on 32 bytes or '
            'more, and an element\'s tensors are padded to 32 '
            '(`Vectorsize`).  Nothing checks a promise on the device.')

declare('lead_split',
        rule=lambda target: (2 if (target.hw.vendor == 'intel'
                                   and target.backend == 'oneapi'
                                   and not target.explicit_simd) else 1),
        env='TF_LEAD_SPLIT',
        parse=parse_int,
        doc='Blocks of a second destination axis a multiplication spreads over '
            'the lanes its lead leaves idle (a two-level lead): lane `t` holds '
            'lead row `t % R` and the rows `b, b + B, ...` of axis 1, `b = t // '
            'R`, where `R` is the lead extent and `B` this number.  Where a '
            'section runs more lanes than an operation\'s lead fills -- the '
            'eight simulations of a fused build in the sixteen lanes '
            '`localFluxAll` runs -- every lane works, and a lane holds `1/B` '
            'of what it held before.  The lanes are the section\'s: a section '
            'whose lead fills its lanes is left alone, since two '
            'multiplications a sub-group fill it already '
            '(`Options.sycl_split_broadcast`).  A product that contracts over '
            'the split axis reads the other blocks by exchange '
            '(`Lexic.exchange_xor`: SPMD SYCL).  1 is off; 2 is what is built '
            '(`MultilinearBuilder._split_axes`), and the default under DPC++\'s '
            'SPMD lowering: on the Max 1550 (IGC 2.41.5) the s8 kernels of '
            'SeisSol\'s elastic system at orders 3 and 4 ran 0.79 times their '
            'time without it in geometric mean at a batch of 262144, '
            '`localFluxAll` 0.27-0.38 and `neighboringFlux` 0.52-0.81 '
            '(e3-d +9 %), the rest unchanged (sng2 560412).  Not in a '
            'multiplication narrower than the vector unit, whose sub-group '
            'another one fills: the ten single-simulation kernels that led '
            'with four rows in eight lanes ran up to 21 % slower split '
            '(sng2 560417).')

declare('stream_shards',
        rule=lambda target: target.prefs.stream_shards,
        parse=parse_float,
        doc='The share of the shards\' budget (`preload_shards`) that is a room '
            'for what of the batch-constant operands does not fit for the '
            'whole batch loop: copied in there by the block for every element, '
            'a product at a time, each ahead of the product that reads it '
            '(`pir.shards._rest`); the block is then one group on the same '
            'elements.  0 holds what fits and leaves the rest in global memory.  '
            'Only where the operators are more than the block\'s shared memory '
            '(or `preload_shard_budget`); 0.25 by default on AMD '
            '(`Target.prefs`).')

declare('stage_members',
        rule=lambda target: target.prefs.stage_members,
        parse=parse_bool,
        doc='In a merged run (`merge_variants`), copy each iteration\'s '
            'batch-constant operand into a block-shared buffer and read it '
            'there, rather than every multiplication reading it from global '
            'memory.\n'
            'The operators a merged run walks are exactly the ones `preload_globals` '
            'cannot stage -- its members are selected per iteration and are read '
            'from global memory -- so the block copies the current one '
            'cooperatively, behind a block barrier and in front of one, and its '
            'multiplications share it.  Needs every multiplication of the block '
            'on the same trips through the batch loop: the block is one group '
            'of `stage_group` multiplications.\n'
            'On by default on AMD (`Target.prefs`): on the MI300A SeisSol\'s '
            'merged `localFluxAll` took 13.2 ns an element instead of 19.6 at '
            'order 6 in double precision, 7.0 instead of 8.0 in single, and '
            '54.9 instead of 75.2 at order 8.  Elsewhere unmeasured.')

declare('split_member_copies',
        rule=lambda target: target.prefs.split_member_copies,
        parse=parse_bool,
        doc='Under `stage_members`, split the copy of a trip\'s members: its '
            'stores -- and the two block barriers around them -- just ahead '
            'of the first statement of the trip that reads the copy, and its '
            'loads up to `split_member_lead` ahead of that (`pir.shards`).  '
            'What the trip computes in between goes on while the loads are in '
            'flight: SeisSol\'s `localFluxAll` multiplies `I` by the face\'s '
            '`AplusT` first, which is no member.  Where a trip has little '
            'ahead of its first read (`shards.SPLIT_COVER`), the copy stays '
            'whole.\n'
            'On by default on AMD (`Target.prefs`): on the MI300A '
            '`localFluxAll` took 6.77 ns an element instead of 6.96 at order 6 '
            'in single precision, 13.04 instead of 13.12 in double, 24.81 '
            'instead of 25.06 at order 8 in single and 48.16 instead of 47.88 '
            'in double; at order 4 the same.  Elsewhere unmeasured.')

declare('split_member_lead',
        default=192,
        parse=parse_int,
        doc='How far ahead of the first read of the copy a split member copy '
            '(`split_member_copies`) issues its loads at most, in the units '
            'the emitter counts code in (`issue_cover`); 0 is the head of the '
            'trip.  Further ahead than a load\'s latency needs, the loads only '
            'hold their registers: SeisSol\'s `localFluxAll` at order 8 in '
            'single precision on the MI300A, with 478 of them between the '
            'head and the first read, took 25.46 ns an element with its loads '
            'at the head and 24.81 at most 96 or 192 ahead, where the copy '
            'whole took 25.06.')

declare('rotate_slots',
        default=0,
        parse=parse_int,
        doc='Buffers a merged run\'s carried temporaries turn through, or 0 '
            'for one more than the distance the run carries over.\n'
            'A run that selects a temporary per iteration reaches it through '
            'a table of addresses, and a buffer per member would put all of '
            'them live at once -- 35 temporaries worth 89 kB a '
            'multiplication on SeisSol\'s anelastic derivative, which the '
            'allocator aliases down to 8 when the run is written out.  The '
            'members take the buffers in turn instead, which needs as many '
            'as the carry is deep: nothing reads a member later than '
            '`distance` passes after the one that wrote it '
            '(`rolling._rotatable`), so `distance + 1` suffice and the fifth '
            'derivative is written where the third was.\n'
            'Fewer than that is a trade, not an error, and 1 is the far end '
            'of it: a pass then reads and writes one buffer, which is '
            'correct wherever the read of a trip completes before its write '
            '-- a multiplication accumulates in registers, so it does -- and '
            'costs the barrier between them.  On the order 6 anelastic '
            'derivative it took the block from 80 kB of shared memory to '
            '53 kB for two lines of code.  More than `distance + 1` buys '
            'nothing and is allowed only because refusing it would be a '
            'rule with no case behind it.')

declare('carry_trips',
        default=True,
        parse=parse_bool,
        doc='Keep in registers what the trips of a merged run hand each other '
            'through memory: an accumulator loaded at the head of a trip and '
            'stored at its tail is loaded once ahead of the loop and stored '
            'once behind it.  Only where every lane is shown to read back what '
            'it stored, and nothing else in the loop touches the buffer '
            '(`pir.carry`).  Every merged run hands its accumulators over '
            'that way (`Generator._emit_closed_loop`).')

declare('forward_across',
        rule=lambda target: target.prefs.placement.read_across,
        parse=parse_bool,
        doc='Read a load of what one other lane stored from that lane\'s '
            'register, handed across the lanes, where the lane holds the '
            'register still and every lane of the multiplication runs the '
            'load -- within one exchange of the lanes (`pir.forward`).  A '
            'broadcast instead of a store, a barrier and a load, and nothing '
            'of the arena.\n'
            'The vendor table decides by default -- AMD yes, NVIDIA no: an '
            'operand NVIDIA stages through shared memory, one element of each '
            'lane read by every lane, would become a shuffle per element.')

declare('keep_own',
        rule=lambda target: target.prefs.placement.keep_own,
        parse=parse_bool,
        doc='Keep a buffer of the multiplication\'s own shared memory in '
            'registers where every lane reads of it only what it wrote '
            'itself: one register of a lane\'s own per element it reaches, '
            'over the statements that touch the buffer, and the arena '
            'without it (`pir.carry.keep_own`).  Shared memory is for what '
            'lanes hand each other; a buffer no lane hands on costs a store, '
            'a load and its bytes of the arena, and registers instead.\n'
            'The vendor table decides by default -- AMD and NVIDIA yes, '
            'Intel no.')

declare('branch_arms',
        default=True,
        parse=parse_bool,
        doc='Compute what one arm of a selection alone needs under the '
            'selection\'s condition, where that is dear: an exponential, two '
            'roots (`pir.arms`).  A wave none of whose lanes takes the arm '
            'passes it over, as in most trips of an iteration that few '
            'points have to bound; one whose lanes take both computes what '
            'it did, and a branch.')

declare('short_literals',
        rule=lambda target: target.prefs.short_literals,
        parse=parse_bool,
        doc='Form a sum whose numbers an instruction does not hold with '
            'integers it does, and apply the one factor between them where '
            'the sum is added (`pir.immediates`): `s (z1 x1 + ... + zn xn) + '
            'y` for `s z1 x1 + ... + s zn xn + y`.  In F64 a DFMA holds the '
            'upper half of a double, 21 significant bits, and any other '
            'number takes 1.3 moves a use; the rows of an operator in '
            'SeisSol\'s modal basis are a square root times integers.  No '
            'number moves by more than 2^-50 of itself, and the factor is one '
            'more rounding of the sum; what no factor serves -- an operator '
            'between nodes -- stays as it is, and so does all of F32, whose '
            'numbers an instruction holds.\n'
            'The vendor table decides by default -- NVIDIA yes; AMD, whose '
            '`v_fmac_f64` holds the same numbers, no, for want of a '
            'measurement; Intel, whose `mad` takes no 32-bit immediate, no.')

declare('forward_memory',
        default=True,
        parse=parse_bool,
        doc='Take a load from where its own lane\'s store took the value: a '
            'result stored to memory and loaded back reads the registers it '
            'was stored from, where they hold it still, and a register image '
            'copied into another is read where the copy read it.  A store '
            'nothing reads then goes.  Asked lane by lane and trip by trip '
            '(`pir.forward`); an element\'s mask is taken to hold where the '
            'body keeps its contract (`elementmask`).')

declare('amd_setprio',
        default='',
        env='TF_AMD_SETPRIO',
        doc='On AMD, wave priorities (`s_setprio`) in the kernel body '
            '(`pir.priority`): `loads` raises a wave while it issues a '
            'transfer, `compute` while it does not, `alternate` every other '
            'wave for the whole kernel; empty for none.')

declare('buffer_transfers',
        default=False,
        parse=parse_bool,
        doc='On AMD, read and write global memory through buffer instructions '
            'where the base is the same on every lane of the wave -- a '
            'batch-constant operator, an element\'s binding where a '
            'multiplication is a whole number of waves -- and the access 4, '
            '8 or 16 bytes of 32- or 64-bit numbers (`pir.buffers`).  A '
            'buffer access past its resource reads zero and writes nothing, '
            'so a guard is an offset past it: no select, no clamped address '
            'and no branch around a store.  It keeps its cache hint, and an '
            'accumulation that adds atomically (`atomic_accumulation`) does '
            'so through the resource too, F64 on CDNA and gfx125x.  With '
            '`amd_async_copies` on gfx90a, gfx94x and gfx950, the LDS-DMA '
            'staging copies of such a base read through its resource as well '
            '(`buffer_load_dword ... lds`), their guards still branches: a '
            'lane held off by its offset would write zero into the LDS.  Off '
            'until measured: the guarded loads of 48 kernels patched to this '
            'form ran 1.6 % faster on MI300A at 64 lanes in the geometric '
            'mean, from 12.6 % faster to 23.3 % slower (2026-11-06).')

declare('pin_loads',
        rule=lambda target: target.prefs.pin_loads,
        parse=lambda text: 'auto' if text.strip() == 'auto' else int(text),
        doc='On NVIDIA, hold ptxas to the body\'s order: no chain inlined '
            'into one expression, and a `__syncwarp()` -- a NOP in converged '
            'code, and a point no memory access is moved across -- in front of '
            'every this many loads.  ptxas otherwise schedules a body as it '
            'likes, whatever order the text has, and its demand follows the '
            'count of `pir.pressure` only loosely (66 + 0.83 x, 29 registers '
            'off on average, on sm_90).  0 is off, and the default off NVIDIA, '
            'where it does nothing.  `\'auto\'`, the default on NVIDIA '
            '(`Preferences.pin_loads`), fences every 32 where ptxas would '
            'spill a body by that estimate and the body serves a group of '
            'elements (`multi_element`): one that serves a single element is '
            'written in its own order without a fence there '
            '(`inline_pir_values`).  Under `autotune=lanes` it fences where '
            'ptxas does spill a body the estimate had not named, 512 B of '
            'spill traffic a lane or more, and pinned spills at most half of '
            'that (`tuning.PIN_SPILL`).  Whole-warp multiplications only.')

declare('reassociate_products',
        rule=lambda target: target.prefs.reassociate_products,
        parse=parse_bool,
        doc='Write ``T = X S; Q (+)= A T`` as ``U = A X; Q (+)= U S`` where '
            'both are plain matrix products, T is a temporary nothing else '
            'reads and the operator A has no more rows in its box than X: '
            'yateto puts the per-element product first, and in the other '
            'order it runs over the operator\'s rows -- 24 behind a face '
            'matrix instead of 56 -- and the operator products of a step all '
            'read the same X (`generators.reassociate`).  On by default on '
            'AMD (`Preferences.reassociate_products`).')

declare('amd_fused_transpose',
        rule=lambda target: target.prefs.amd_fused_transpose,
        parse=parse_bool,
        doc='On gfx9, transpose the 4x4 quads of the lane-batched MFMA path '
            'with `transpose4x4b32Fused`: eight `v_cndmask_b32_dpp` with the '
            'lane mask in VCC -- the assembly `hip.h` kept in a comment, now '
            'one block behind one wait for the DPP hazard -- instead of eight '
            'DPP moves and eight selects.  MI300A, SeisSol F32: derivative '
            '-3 to -16 %, localFluxAll -4 to -15 % over 16 to 64 lanes.  On '
            'gfx1250 and gfx1251 the same for the exchange in front of a WMMA '
            '(`stacked._traded`), there as `v_bitop3_b32` that the compiler '
            'writes: sixteen of them for eight registers instead of sixteen '
            'moves and sixteen selections, the other exchanges of the eight '
            'as they are.  On RDNA 3 and 4 the assembly again, for all but the '
            'exchange between the rows of a wave: 32 instructions for eight '
            'registers.  Counted in the machine code and not run.  On by '
            'default on AMD (`Preferences.amd_fused_transpose`); no other path '
            'reads it.')

declare('amd_matrix_k4',
        default=False,
        parse=parse_matrix_k4,
        doc='On CDNA -- where the instruction is: from gfx908 on '
            '(`mai-insts`) in single precision, from gfx90a on '
            '(`gfx90a-insts`) in double and for the emulation --, compute a '
            'product of a batch-constant operator '
            'and a per-element operand at 16 lanes a multiplication through a '
            '16x16x4 instruction -- `v_mfma_f64_16x16x4f64` in double '
            'precision, `v_mfma_f32_16x16x4f32` in single in place of the '
            'lane-batched `4x4x1` tile -- the four multiplications of a wave '
            'stacked along the instruction\'s M (`primitives.amd.stacked`): '
            'its D lands in the lanes and slots the register image already '
            'has, and the columns past the last four go through the DPP '
            'chain.  `transpose` builds the per-element fragment out of the '
            'image\'s registers with lane gathers, `shard` reads it out of the '
            'shared memory the operand already sits in, and `true` takes the '
            'shard where the operand is there and the gathers where it is '
            'not.  Bit-equal on MI300A to the DPP chain in double precision '
            'and to the lane-batched tile in single.  There, at sixteen lanes '
            'in double precision against the chain: order 6 `volume` -8 % '
            'with the gathers and the ninth column padded, -20 % with the '
            'products chained besides (`mma_d_layout`) and the operators left '
            'in global memory, which leaves room for two blocks a CU -- '
            'preloaded, they and the shard copies leave room for four '
            'multiplications a block, +61 % -- `localFluxAll` -7 to -10 % '
            'with `true`, the time derivative -24 % padded; order 4 '
            '`localFluxAll` -11 %; order 8 behind the chain at 32 lanes '
            'throughout.  In single precision against the lane-batched tile, '
            'chained: `volume` -13 to -16 % at order 4, -4 % at order 6 and '
            '-5 % at order 8 against 32 lanes, `localFluxAll` -10 % at order '
            '6 with the gathers; unchained within 5 % of it either way.\n'
            'At 32 and 64 lanes a multiplication spans two or four of the '
            'instruction\'s quarters, each taking four more columns of an '
            'issue, and the rows of an issue\'s tile go back to their lanes by '
            'lane gathers (`stacked._relayout`) -- or stay in D, where the '
            'products are chained.  There, chained, on the shard and against '
            'the chain at the same lanes: order 8 `volume` -10 % at 32 lanes '
            'in single precision, +15 % at 32 and -12 % at 64 in double, where '
            '32 lanes of the chain stay the fastest build; order 6 `volume` in '
            'double -22 % at 32 lanes, still behind 16.\n'
            'On gfx1250 and gfx1251 the instruction is their own '
            '`v_wmma_f32_16x16x4_f32`, and on gfx1251 '
            '`v_wmma_f64_16x16x4_f64` in double precision: a wave holds two '
            'multiplications of sixteen lanes, an issue takes eight columns, '
            'and a lane two of its four steps.  `transpose` is one exchange '
            'of the image\'s registers there for eight columns and sixteen '
            'steps (`stacked._traded`), and in single precision the DPP '
            'chain is written so that the compiler can place it in all of a '
            'wave\'s 1,024 registers (`select.fused_callee`).  LLVM\'s '
            'scheduling model gives the instruction '
            'the rate of packed FMAs, twice that of a fused DPP product, and '
            'lets nothing issue beside it.  Checked against NumPy on the host '
            'oracle and compiled; not run on hardware, and where the elements '
            'of the F64 one lie is known from AMD\'s emulator only.  Off by '
            'default.')

declare('amd_matrix_k4_pad',
        default=False,
        parse=parse_bool,
        doc='Under `amd_matrix_k4`, take the columns past the last whole tile '
            'of four -- on gfx1250 and gfx1251 of eight -- into one more tile '
            'of the instruction, padded with zeros, '
            'instead of through the DPP chain: SeisSol\'s ninth column then '
            'costs half again the issues and no chain beside them, which reads '
            'the operator a second time, a row and a step at a time.  MI300A, '
            'order 6 in double precision: the time derivative 15.2 -> 11.1 ns '
            'an element (no spill left), `volume` -7 %; at order 4 '
            '`localFluxAll` and the derivative give back what the unpadded '
            'tiles gained.  Off.')

declare('amd_matrix_k4_emulate',
        default=False,
        parse=parse_bool,
        doc='Under `amd_matrix_k4`, emulate a single-precision product in BF16 '
            'terms: both operands split into three, six term products on '
            '`v_mfma_f32_16x16x16bf16_1k` -- the F32 tile\'s M, N and D, sixteen '
            'steps an issue -- into the F32 accumulator (`primitives.amd.'
            'stacked._emit_vectors`).  Sixteen lanes a multiplication.  With '
            '`prepare_operands` the operator is split on the host, k-quads of '
            'its three terms (`amd.prepared_order`), and every reader that '
            'multiplies its floats adds them back.  As accurate as the F32 '
            'paths in SeisSol (1e-7 in norm) and slower than both on MI300A: '
            'the `volume` +13 % at order 4, +45 % at order 6 and +74 % at '
            'order 8 against the fastest F32 build -- the BF16 instruction '
            'does six times the F32 one\'s work an issue, and six products '
            'and the splits take that back.\n'
            'On gfx1250, gfx1251, RDNA 4 and RDNA 3 the instruction is their '
            'BF16 WMMA, `v_wmma_f32_16x16x32_bf16` or `v_wmma_f32_16x16x16_'
            'bf16`: two multiplications a wave and eight columns an issue, a '
            'lane holding sixteen steps of it, on RDNA 4 eight.  Six products '
            'come to 2.7 times the rate of packed FMAs on gfx1250 and 1.3 '
            'times on gfx1251 by LLVM\'s scheduling model.  On RDNA they are '
            'slower than dual-issued FMAs, by AMD\'s matrix instruction '
            'calculator at two thirds of their rate on RDNA 4 and one third '
            'on RDNA 3: the path is there for completeness.  Not to be asked '
            'for in double precision, which it does not split: on gfx1251 it '
            'still takes the chain out of assembly, for the instructions that '
            'run beside a BF16 WMMA (`select.fused_callee`), and that costs '
            'doubles registers.  How RDNA\'s '
            'units round a sum is not measured, and RDNA 3\'s is not IEEE\'s, '
            'so a kernel there says in its comment that it is below '
            '`accuracy=ffma`.  Checked against NumPy on the host oracle and '
            'compiled; not run on hardware.')

declare('amd_matrix_k4_emulate_tile',
        default=None,
        parse=parse_emulate_tile,
        doc='Under `amd_matrix_k4_emulate`, the BF16 instruction the emulated '
            'tile issues (`stacked.EMULATED_TILES`): unset, '
            '`v_mfma_f32_16x16x16bf16_1k` at sixteen lanes a multiplication, '
            'or the target\'s WMMA; `16x16x16` and `32x32x8` gfx90a\'s and '
            'gfx942\'s (`_1k`), the first RDNA\'s WMMA too; `16x16x32` and '
            '`32x32x16` gfx950\'s (`v8bf16` operands, eight steps a lane), '
            'the first gfx1250\'s and gfx1251\'s WMMA too; `auto` the widest '
            'K the target has at the lanes a multiplication takes.  A 16-wide '
            'tile serves sixteen lanes, four multiplications a wave and four '
            'columns an issue -- in a wave of 32 two and eight --; a 32-wide '
            'one thirty-two lanes, two multiplications and sixteen '
            'columns an issue -- columns past the last whole tile go into one '
            'padded with zeros where `amd_matrix_k4_pad` asks, through the DPP '
            'chain otherwise.  Every tile is the F32 tile\'s M order of D for '
            'its N, six BF16 term products a step (`stacked.BF16X6`).  Checked '
            'in a host simulation of the instructions\' layouts and built for '
            'gfx942 and gfx950; not run on hardware.  Off.')

declare('amd_matrix_k4_pipeline',
        default=0,
        env='TF_AMD_MATRIX_K4_PIPELINE',
        doc='Under `amd_matrix_k4`, read the fragments of the next step of the '
            'contraction before the issues of this one (1), and interleave '
            'those reads with the issues by scheduling groups (2, '
            '`__builtin_amdgcn_sched_group_barrier`, as CK does); 0 reads a '
            'step\'s fragments in front of its own issues.  The order-6 '
            '`volume` in double precision on MI300A waited on dependencies '
            '49 % of its cycles and on issue 30 %, its matrix core busy 23 %; '
            'at 1 the dependency waits fall from 8.7e9 to 3.7e9 cycles and '
            'the issue waits from 5.3e9 to 3.1e9, but the second set of '
            'fragments halves the waves in flight.  Order 6 at sixteen '
            'lanes: `volume` -7 % on the shard at 1 and +5 % with the '
            'gathers, `neighboringFlux` -2 to -7 % at 2, the time derivative '
            '+1 % at 1 and +28 % at 2.  Read where a lane holds one step of '
            'an issue, as with CDNA\'s F32 and F64 instructions.')

declare('amd_dpp_waits',
        default='needed',
        env='TF_AMD_DPP_WAITS',
        parse=parse_dpp_waits,
        doc='Where the fused DPP FMAs of CDNA 2 and 3 -- inline assembly, a '
            'block of up to 32 products the compiler\'s hazard recognizer does '
            'not look into (`primitives.amd.dpp_block`) -- wait for the '
            'hazards around them.  `needed`: two wait states in front of '
            'every block, where the compiler may put anything; behind a block '
            'only in a kernel that issues a matrix instruction, the one reader '
            'of a block\'s result hipcc does not wait for by itself; and a run '
            'kept whole where it broadcasts an accumulator it wrote, with a '
            'wait inside only where that write is fewer than two wait states '
            'back.  `always`: two wait states in front of and behind every '
            'block, and a run cut in front of such a broadcast, as before.  '
            'Over SeisSol\'s elastic kernels at orders 4 to 8 and viscoelastic '
            'ones at 4 and 6, the double-precision kernels lose half their '
            'waits (13444 to 6722 on gfx90a, gfx942 and gfx950) and the '
            'single-precision ones, which issue MFMAs, none; registers and '
            'occupancy stay, every result on MI300A is the same bit for bit, '
            'and the double-precision kernels there take 0.8 % less time at 16 '
            'lanes and 0.7 % at 32 (geometric means; the order-8 `volume` '
            '-2.1 and -2.8 %, `localFluxAll` -0.7 and -2.7 %, the viscoelastic '
            'order-6 `volumeExt` -2.8 % at 16; none more than 1.6 % slower, '
            'less than the single-precision kernels, unchanged, move between '
            'two builds of different names).')

declare('amd_dpp_block_operands',
        default=0,
        env='TF_AMD_DPP_BLOCK_OPERANDS',
        parse=parse_int,
        doc='Under `amd_dpp_waits=needed`, let a run of fused DPP products go '
            'on past 32 as one block while it reads and writes no more '
            'distinct operands than this, one wait in front of the run instead '
            'of one every 32 products; 0 cuts every run at 32.  A block holds '
            'all its '
            'operands in registers at once.  At 44, as many as the largest '
            'blocks of 32 in SeisSol\'s kernels take, another 616 of their 16770 '
            'waits go, but the registers move in 22 of the 80 kernels on '
            'gfx942, and the occupancy drops in two (`neighboringFlux` at 16 '
            'lanes, order 4 in double precision 4 to 3 waves, order 8 in '
            'single 2 to 1); on MI300A the double-precision kernels gain 0.4 % '
            'at 16 lanes and 0.2 % at 32 over `needed`, within what the '
            'unchanged kernels move between builds.  Off.')

declare('reread_over_budget',
        default=True,
        parse=parse_bool,
        doc='Where a body does not fit the register file, build it once more '
            'with every operand loaded from memory taken over only within the '
            'operation that loaded it, and keep that build where it needs '
            'fewer registers.  `pir.load_cse` otherwise hands a value read '
            'once to every later read of the same location, which is free '
            'where the registers are there and a spill where they are not: '
            'SeisSol\'s elastic time derivative read its three star matrices '
            'once and held them through every step, 2 KB a lane, and from '
            'order 4 in double precision spilled 1.8 to 2.3 KB on sm_90 '
            'where it had not before the barriers moved behind the passes '
            '(668337a8).  The register file is the target\'s '
            '(`max_reg_per_thread`), against all live values where wave-'
            'uniform ones share it (NVIDIA, Intel), and against the lane-'
            'varying ones and the scalar file apart where they do not '
            '(AMD, `max_scalar_reg_per_wave`).')

declare('stage_group',
        default=8,
        doc='Multiplications a block holds under `stage_members`, and so how '
            'many share one staged copy.  Rounded up to whole waves.')

declare('prepare_operands',
        default=True,
        parse=parse_bool,
        doc='Let the backend re-encode a batch-constant operand for the '
            'instruction that reads it -- store it in fragment order, split it '
            'into parts, or both.\n'
            'What preparing *means* is the primitive\'s business; this only '
            'says whether it may.  On `local_flux` at batch 8192 the fragment '
            'order alone was worth 16%, and 27% with the TF32 split on top.  '
            'Only `Addressing.NONE` operands are eligible at all, and only '
            'where a path asks: over SeisSol\'s 119 kernels it arranges eight '
            'operands on CDNA, for 3.7% more stored, and none at all on '
            'sm_120 or on RDNA, where neither the matrix path nor the SIMT '
            'interleave takes.  So on most targets this costs nothing and '
            'changes nothing.\n'
            'On by default, and what that turns over is worth stating.  '
            'Preparing moves work onto whoever fills the buffer: the kernel '
            'reads the order `layout_offerings()` describes, and a caller '
            'that never collects it writes the tensor\'s own order into a '
            'buffer the kernel reads as another -- the right size, the right '
            'numbers, the wrong places.  yateto keeps that collection out of '
            'its interface version on purpose, so a caller that does not '
            'collect is not detectable before the fact.  What makes the '
            'default honest is that it is detectable *after* one kernel, and '
            '`YatetoFrontend` stops there rather than going on '
            '(`_claim_check`).\n'
            'On the FMA path it stores such an operand in the SIMT interleave '
            '(`Tensor.simt_interleave`): each lane\'s rows side by side in '
            '16-byte groups, read with one aligned vector load.  Offered where '
            'the rows fill the lanes -- `local_flux` at 8 lanes, where it cut '
            'the global loads of the rolled merged kernel and made it 4 % faster.')

declare('pack_operands',
        default='fit',
        env='TF_PACK_OPERANDS',
        doc='Store a batch-constant operand without the bounding-box cells '
            'its own numbers never fill, and hold a read of them off the '
            'lanes concerned (`matrix.packing`).\n'
            'The box is the smallest *rectangle* around the non-zeros, and '
            "for SeisSol's operators that is a third larger than the "
            'non-zeros themselves: 20627 cells hold 11545 numbers.  Three '
            'forms, in increasing order of what addressing them costs: '
            '`rows` drops the rows no column fills at all (13963 cells, one '
            'pair of numbers for the whole operand and no table); `runs` '
            'stores each column between its own first and last non-zero '
            '(12341, a start and an offset per column, still the row plus a '
            'constant); `bits` stores the non-zeros alone (11545, a bitset '
            'per column and a masked population count on every read).  '
            '`auto` takes the smallest form the reads can address, and '
            '`fit` the loosest one that still lets the block stage what it '
            'wanted to -- `rows` first, and a tighter form only where the '
            'images would otherwise not fit shared memory, which is what '
            'the saving is for.\n'
            "`fit` by default, which is the unpadded form everywhere there "
            'is room and a tighter one only where the block would otherwise '
            'not stage what it wanted to.  It moves work onto whoever fills '
            'the buffer -- the host writes the slots the kernel reads, '
            'through the layout offering -- but that is the contract '
            '`prepare_operands` already imposes, so this adds no promise '
            'the caller was not making.\n'
            'What it costs in time is the predicate that holds a read off '
            'the lanes past a column\'s rows.  Over sixteen kernels it came '
            'out free, against a control that builds the same kernel twice: '
            'on sm_120 `rows` -0.62 % where the control was -0.63 %, on '
            'gfx1150 +0.01 % against +0.09 %, there with 1025 VGPRs instead '
            'of 1154.  Over 152 kernels it is not free on NVIDIA: a tenth '
            'slower than the box at orders 5 and 6 on GB200, and twice as '
            'slow at the worst.  Rounding a column\'s rows out to whole '
            'blocks of the lanes drops the predicate, and most of the '
            'saving in storage with it, since 25 rows come back as 32; what '
            'it gains is time (`pack_reads`).  `bits` costs more: +3.7 % '
            'against the control on sm_120, +15 % registers and 88 bytes of '
            'spill, which is why `fit` reaches it last and `auto` is not '
            'the default.\n'
            'The per-column numbers are usually not data.  A packed slot '
            "is the column's start and offset applied to the row, and the "
            'column of an unrolled reduction is known when the read is '
            'built -- so they are immediates, and nothing is fetched.  '
            'Where the column is a loop variable they have to be read from '
            'somewhere, and `pack_tables` is where: a kernel parameter, '
            'which is the one place a uniform index is already a broadcast. '
            'Without it such a reader holds every reader of the operand to '
            'a form that needs no numbers, which in practice is `rows` -- '
            "worth 20 points of SeisSol's order-8 operand storage (-17.1 % "
            'against the box, -37.3 % with the table) and 11 at order 7.  '
            'Below order 7 nothing reaches it: the reductions are short of '
            '`k_unroll_max` and roll only when asked.\n'
            'Offered where `A` is read by coordinate: the generic nest and '
            "AMD's DPP chain.  The matrix paths are out, because they read "
            'fragments of an order they prepared for themselves and a '
            'packed operand has no fragments.\n'
            'A lane that holds several adjacent rows (`lead_vectorize`, '
            "AMD's width-2 DPP) is served too: `rows` and `runs` round "
            'their runs out to whole groups of that width, which over the '
            'SeisSol operators gives up 40.3 % at one row a lane, 38.7 % at '
            'two and 34.1 % at four.  `bits` has no such form -- its slot '
            'is a population count, so two adjacent rows are two adjacent '
            'slots only where both are stored.\n'
            'Against the orders that *grow* the buffer -- the SIMT '
            'interleave and the vendor fragment order, which buy a wide '
            "load with padding (a k-quad order of SeisSol's operators is "
            '33 % larger than the box at 32 lanes) -- a named form here '
            'takes the operand and `auto`/`fit` leave the measured win in '
            'place, packing only what it declines.')

declare('pack_reads',
        rule=lambda target: target.prefs.pack_reads,
        parse=parse_str,
        env='TF_PACK_READS',
        doc='How the rows a packed operand (`pack_operands`) stores of a '
            'column are read, where it lies in global memory.\n'
            '`held`: they end where the numbers do, and the load is held off '
            'the lanes past them.  `block`: they are rounded out to whole '
            'blocks of the reader\'s lanes and loaded on every lane, with '
            'nothing asked; the slots past the numbers hold zeros.  '
            '`vector`: whole blocks as well, and those of a column side by '
            'side, so that a lane reads its rows of two or four of them as '
            'one vector of at most 16 bytes, as it does from the interleave '
            'of an operand stored whole.  `auto`: `block`, but `held` where '
            'the kernel computes with DPAS (`sycl_dpas`).  With `block` and '
            '`vector` a dense operand is loaded on every lane as well where '
            'its box has a row for each and its numbers are zero past the '
            'window the lanes would have been held to.\n'
            'ptxas makes a compare, the load and a copy of its result of a '
            'load under a predicate, and lets such loads wait for one '
            'another.  Over SeisSol\'s kernels, elastic and acoustic, the '
            'time over the same kernel with every operand dense, as the '
            'geometric mean over the kernels and over batches of 64 to '
            '262144 elements: 152 kernels of orders 4 to 8 on GB200 `held` '
            '1.06, `block` 0.98, `vector` 0.975 (Horizon 152234, 152537), on '
            'GH200 1.02, 0.98, 0.98 (Vista 1263833, 1264257), and 39 of '
            'orders 4 to 6 in single precision on an RTX 3080 1.00, 1.00, '
            '0.98.  The loads no longer held back want more registers, and '
            'fewer warps fit an SM where that crosses a step '
            '(`min_blocks_per_sm`): at order 4 on GH200, 1.07 from 65536 '
            'elements on.\n'
            '`auto` is the default of DPC++\'s SPMD lowering on Intel '
            '(`oneapi`).  Measured on the Max 1550 over the 100 kernels '
            'SeisSol calls for an element in a time step, elastic and '
            'viscoelastic, orders 4 to 8, both precisions, at batches of up '
            'to 262144 elements, every result right.  The kernels of a step '
            'took, over those with `held`, 0.96 of the time under IGC 2.42.6 '
            '(SNG2 581727; geometric mean of 20 configurations) and 0.80 '
            'under IGC 1.0.15468, the driver\'s own (581728, 18 '
            'configurations); with the lane anchor the PVC table takes for '
            'reads in blocks (`pvc_table`) 0.95 and 0.77.  Eight kernels lose '
            'more than 5 % under 2.42.6, most the order-6 elastic `volume` '
            '(1.46) and the order-7 viscoelastic `fluxLocalAll` (1.34), both '
            'in double precision: with `held` that volume spills so much that '
            'IGC compiles it again without moving anything out of the loop '
            'over the elements, in blocks just too little for that.  Where '
            '`held` is the faster by the ratios of the two compilers '
            'multiplied, the table says so, for 13 of the 100: with it 0.94 '
            'and 0.75.  Of the 20 kernels DPAS computes 5 change with the '
            'reads left to the FMA path, and took 1.05 of the time in '
            'blocks.  Under the explicit '
            'vector (`esimd`), AdaptiveCpp and on AMD the forms are not '
            'measured, and the reads are `held`.')

declare('pack_rolled',
        default=False,
        parse=parse_bool,
        doc='Pack an operand (`pack_operands`) that a rolled reduction reads '
            '-- `k_roll`, or one `k_unroll_max` rolls.  Off by default: what a '
            'read of a packed operand asks is constant where its column is, '
            'and paid every trip in a real loop -- the column\'s numbers from '
            'a table (`pack_tables`), the lane range compared, the read held '
            'off the lanes outside it, and the operand kept out of the SIMT '
            'interleave, which reads a lane\'s rows as one vector.  SeisSol '
            'elastic at order 8, single precision, sm_120: dense against '
            'packed, localFluxAll and derivative -12 to -13 %; GH200 at orders '
            '7 and 8 likewise.  What packing saves is storage, which is what to '
            'turn this on for where an operand no longer fits.')

declare('pack_tables',
        default='auto',
        parse=parse_str,
        env='TF_PACK_TABLES',
        doc='Let a packed operand be read at a column the kernel computes, '
            'by putting the per-column numbers in a kernel parameter.\n'
            'A rolled reduction hands its column over as a loop variable, '
            "so a packing's start, offset and length cannot be immediates "
            'in the address.  A uniform packing needs none of them -- its '
            'slot is affine in the column -- and anything else needs them '
            'read at run time or not at all; without this the offer falls '
            'back to the next looser form, which for a rolled reader has '
            'always meant `rows`.\n'
            'Param space, not a constant bank: one copy for the whole '
            'grid, read-only, broadcast to the lanes, and already '
            "allocated.  `__grid_constant__` on CUDA, the kernarg segment "
            'on AMD, where a column every lane agrees on makes it a scalar '
            'load.  Not `__constant__`, which is a second allocation the '
            'launcher would have to fill, and not a function-local array, '
            'whose dynamic index lands in per-thread memory '
            '(`TableForm`).\n'
            'The interface does not learn about it: the launcher declares '
            'the array as a local and passes it, so a caller written '
            'against the kernel before the table existed calls it '
            'unchanged.\n'
            'That space is small where it is smallest -- 4 kB on sm_86 and '
            'gfx942, 2 kB on PVC -- and three tables of a 96-column '
            'operator come to 3.4 kB, so `auto` puts a table that no '
            'longer fits at namespace scope in the generated file instead '
            '(`module`), which costs no argument space, no shared memory '
            'and no interface.  On sm_86 that is exactly the order-8 '
            "derivative's third operator: without the fallback it drops "
            'back to `rows` and the config comes out at -35.0 % against '
            'the box instead of -37.3 %.  `param` and `module` name one '
            'home for every table; `off` goes back to the looser form.\n'
            "SeisSol's order-8 derivative is what reaches this -- five "
            'readers of one operand, of which the later ones roll, so one '
            'rolled reader held seven operands at `rows` for all of them.')

declare('launch_control',
        default=False,
        parse=parse_bool,
        doc='Traverse the batch through Blackwell\'s cluster launch control '
            'instead of a grid-stride loop.\n'
            '`clusterlaunchcontrol.try_cancel` asks the launcher not to launch '
            'a CTA that has not started, and hands the caller its id, so a '
            'resident block drains the grid without an occupancy query and the '
            'tail is the hardware\'s problem.  Needs `sm_100` or above; the '
            'CCCL wrappers gate on `__CUDA_ARCH__ >= 1000` and a lower target '
            'fails at link time with a named symbol.\n'
            'Off by default, and the reason is measured rather than cautious. '
            'On an sm_120 part the queue costs 11-28% against the grid-stride '
            'loop at every batch size from 600 to 262144, and the split says '
            'why.  Timing the same traversal with one block barrier per '
            'element added accounts for 7-15% of that on its own; the queue '
            'adds about two points on top.  The grid-stride loop needs no '
            'block barrier because the rows of a block hold independent '
            'elements, and the hand-off needs one because every thread has to '
            'read the response before the slot is reused.  So the switch '
            'becomes interesting for a configuration that already '
            'synchronizes block-wide, and for work whose cost varies per '
            'element -- not for the row-independent, uniform-cost kernels '
            'this generator emits today.\n'
            'With `enable_wrap_loads` a transfer is moved ahead for the element '
            'the queue hands out next, read off it at the top of the '
            'iteration, which needs `launch_control_depth` 2 or more.  A copy '
            'into shared memory stays where it is: the queried loop carries '
            'no completion across its back edge.')

declare('launch_control_depth',
        default=1,
        parse=parse_int,
        doc='Cancel requests kept in flight per block.\n'
            'One hides the queue\'s own latency behind the body.  Two is the '
            'first depth at which the *next* element\'s index is known at the '
            'top of the iteration, which is what a data prefetch needs -- at '
            'depth one it arrives at the bottom, with no body left to overlap '
            'a transfer with.  Beyond two a block reserves elements it has not '
            'started, which costs at the tail: depth 4 measured worse than '
            'depth 2 in every configuration.')

declare('resident_grid',
        default=0.0,
        parse=parse_float,
        doc='Size the grid-stride traversal\'s grid to this many times what '
            'the device holds at once, so that a work-group loops over its '
            'share of the batch; 0 leaves it to the target '
            '(`Target.bounds_grid`): what the occupancy query answers on CUDA '
            'and HIP, and on SYCL a grid that covers the batch in one round.\n'
            'SYCL has no occupancy query, and what the device holds there is '
            'counted in `max_compute_units` -- one work-group per vector engine, '
            '1024 on a Data Center GPU Max 1550.  A grid that loops is what '
            'lets `enable_wrap_loads` and `prefetch_data` cover the next '
            'element with the current one.  See `batch_parts` for the order '
            'the elements are visited in, which on a two-stack GPU decides '
            'whether looping costs anything at all.')

declare('one_round_grid',
        default='auto',
        parse=parse_bool_or_auto,
        env='TF_ONE_ROUND_GRID',
        doc='Size the grid-stride traversal\'s grid to cover the batch in '
            'one round -- a block for each group of elements a block takes, '
            'each running its loop once -- where the target would size it by '
            'occupancy (`Target.bounds_grid`; SYCL does so already).  `auto`: '
            'where the kernel takes the multi-element layout\'s slot form '
            '(`element_group.slot_one_round`) or has a lane for each point '
            '(`lanes.in_small_blocks`), and not where a resident grid or a '
            'grid by the Xe-cores (`sycl_core_threads`) is asked for.  '
            'Asked for, not together with `resident_grid`; '
            'never for a cooperative launch, whose grid has to be resident.  '
            'The slot form\'s volume at o4 in F32 on GH200 (Vista 1161114): '
            '1.14 ns an element under the occupancy grid, 1.09 in one round.')

declare('sycl_core_threads',
        default=0,
        env='TF_SYCL_CORE_THREADS',
        parse=parse_int,
        doc='Size the grid-stride traversal\'s grid for this many hardware '
            'threads an Xe-core, under DPC++ on Intel (`oneapi`, `esimd`), so '
            'that a work-group loops over its share of the batch: the '
            'Xe-cores -- `max_compute_units` over the vector engines one '
            'holds (`gpu_eu_count_per_subslice`, 8 on the Max 1550) -- times '
            'this, over the hardware threads a work-group holds: its '
            'sub-groups under SPMD, its work-items under the explicit vector '
            '(`tensorforge::coreGrid`, `base.h`).  0, the default, leaves the '
            'grid as it was (`resident_grid`, `one_round_grid`, '
            '`Target.bounds_grid`: under SYCL one round, the device\'s full '
            'occupancy).  Not together with `resident_grid` or '
            '`one_round_grid` asked for, whose `auto` yields to it, and not '
            'for a cooperative launch.  The '
            'hand-written PVC volume (hvp, SNG2 C2c / C2d, Max 1550, one '
            'stack) ran SeisSol\'s order-6 volume in single precision at 4.54 '
            'ns an element with 16 threads an Xe-core at 128 registers, 4.77 '
            'with 32 and 8.19 with 64, the full occupancy; order 8 at 15.9 '
            'with 32 at 256.  A traversal whose items come in dependent blocks '
            'needs the rows a part strides by coprime to the block '
            '(`coreGrid`): hvp\'s blocks of nine items, eight elements and '
            'their ninth quantity, put every ninth-quantity tile on a third '
            'of the threads at 24 and 48 an Xe-core and ran 1.9x slower; no '
            'traversal here has such blocks yet, and the rule leaves the grid '
            'as it is for a block of one.')

declare('programmatic_launch',
        default=False,
        parse=parse_bool,
        env='TF_PROGRAMMATIC_LAUNCH',
        doc='Launch the kernel as the programmatic dependent of the work ahead '
            'of it on the stream (Programmatic Dependent Launch, CUDA, sm_90 '
            'and newer): `cudaLaunchKernelEx` with '
            '`cudaLaunchAttributeProgrammaticStreamSerialization`, and in the '
            'kernel `griddepcontrol.wait` ahead of the first access of '
            'anything an earlier kernel may write (`pir.griddep`).  Its blocks '
            'start as the blocks of the grid before exit, and what they do '
            'ahead of the wait -- the launch, the address arithmetic, the '
            'operators staged into shared memory -- overlaps that grid\'s '
            'tail.  Ahead of the wait a kernel reads only what no kernel of '
            'the run writes: the batch-constant operators and the operands '
            'the caller states unchanged over the run (yateto\'s `temporal: '
            'invariant`); without such a statement the wait comes at the '
            'kernel\'s entry, after the arithmetic that touches no memory.  No '
            'explicit trigger: a grid\'s dependents are launched as its blocks '
            'exit, which kept every measured chain at least as fast as plain '
            'launches, where a trigger at entry did not.\n'
            'Measured on SeisSol\'s chain of 17 launches (volume, four local '
            'fluxes, four neighbor fluxes in three slices each): 5 to 16 % '
            'faster at 2048 to 10000 elements a launch, 1 to 3 % at 30000, '
            'below 1 % from 100000; on GH200 a plain launch leaves 1.0 to 1.8 '
            'us between two kernels, on GB200 0.3 us.  It composes with CUDA '
            'graphs, which keep the dependency as a programmatic edge.  Off '
            'by default: SeisSol has to launch with it, and a target below '
            'sm_90, a backend other than CUDA, and a kernel launched '
            'cooperatively (a grid barrier) are built as without it.')

declare('cooperative_grid',
        default=False,
        parse=parse_bool,
        env='TF_COOPERATIVE_GRID',
        doc='Keep a grid barrier (`GridBarrierDescr`) inside one kernel: the '
            'sections on either side run in one cooperative launch over a '
            'grid that is resident at once, separated by a barrier of the '
            'whole grid (`cooperative_groups::this_grid().sync()`).  Off, the '
            'default, the kernel is cut there into launches, which its '
            'launcher issues one after the other on the stream: the end of a '
            'launch orders its writes before the next launch reads, no grid '
            'has to be resident for that, and each launch takes the grid its '
            'own element count asks for.  With `programmatic_launch` a launch '
            'waits for the one before ahead of its first access to anything '
            'that one may have written (`pir.griddep`); a captured graph '
            'keeps them as its edges.  CUDA and HIP; SYCL has neither a '
            'stream order the launcher could rely on nor a grid barrier.')

declare('batch_parts',
        rule=lambda target: 2 if target.sycl else 1,
        parse=parse_int,
        doc='Cut the batch into this many contiguous parts, and give each '
            'part a contiguous share of the grid that strides over it alone; '
            '0 makes every work-group its own part, a contiguous run of '
            'elements.  1, the grid stride over the whole batch; 2 under '
            'SYCL by default, 1 elsewhere.  A grid that covers the batch in '
            'one round makes every row one trip whatever the parts, and is '
            'left as it is.\n'
            'For a GPU of several stacks driven as one device.  Under implicit '
            'scaling the driver hands the first half of the work-groups to one '
            'stack and the second half to the other, and places the first '
            'half of an allocation in the first stack\'s memory: a grid that '
            'covers the batch in one round reads its own stack\'s memory '
            'only.  A grid that strides over the whole batch reads the other '
            'stack\'s every second round, and on a Max 1550 that is 3.4 to '
            '3.9x slower than one round (2.7-3.0 ns against 0.80 per element '
            'of a 2 kB streaming kernel); in two parts it is 3 % slower, and '
            'one part per work-group 8-25 %.  SeisSol\'s elastic kernels at '
            'orders 4 and 6 on a grid of what the device holds '
            '(`resident_grid=1`): 1.69x the one round\'s time in geometric '
            'mean striding over the batch, 1.02x in two parts.  On one stack '
            'two parts cost nothing measurable, one part per work-group up to '
            '25 %.  Only the grid-stride traversal, and not where sections '
            'share it rotated or a loop drives groups of rows.')

declare('merge_variants',
        default='auto',
        parse=parse_bool_or_auto,
        doc='Macro-op merging: state a repeated run of the descriptor list once '
            'and bind its varying operands to a counter.  One switch covers both '
            'the rewrite and the emission, so that a rolled list cannot be '
            'expanded again on the way out.\n'
            '`auto`, the default, merges where the kernel written out takes more '
            'than `merge_icache_fraction` of the instruction cache, as many runs '
            'as it takes to fit (`Generator._auto_merge`), and on the Data Center '
            'GPU Max under DPC++ every run where a thread holds much less of the '
            'kernel then (`Generator._merge_to_hold_less`); `1` merges every run, '
            '`0` none.  On sm_120 `local_flux` (its four faces merged) computes '
            'the same checksum as the expanded list and runs 5 % faster at 32 '
            'lanes, 12 % at 16 and 24 % at 8, from a quarter to a half of the '
            'code; on GB200 22 to 35 % (package 4).  With `k_roll` as well '
            'it gained less, the merged rolled body taking more registers.')

declare('merge_icache_fraction',
        default=0.25,
        parse=parse_float,
        rule=lambda target: 0.5 if str(target.hw.model) == 'gfx90a' else 0.25,
        doc='How much of the instruction cache a kernel written out may take '
            'before `merge_variants=auto` merges its repeated runs.  Generous on '
            'purpose: merging measured faster wherever it was tried, and the '
            'code size is an estimate that runs up to +89 % over what the '
            'compiler emits at the 90th percentile (`analysis.icache`).  Half '
            'on gfx90a, the 16 kB it merged at while its cache was stated as '
            'twice the 32 KB it is: merged from 8 kB, the elastic '
            '`localFluxAll` at orders 3 and 4, 12 to 15 kB, ran 13 to 18 % '
            'slower on MI210.  Where the target states no instruction cache '
            '(Intel), the size of the code merges nothing.')

declare('merge_min_count',
        default=3,
        doc='Shortest run worth merging.  Three rather than two because two '
            'contributions are cheaper written out than a counter and a select '
            'per operand, and because a pair of same-shaped operations is the '
            'commonest accidental run.')

declare('merge_max_arity',
        default=None,
        parse=parse_optional_int,
        doc='Largest operand count a merged run may carry, or None for no cap.')

declare('k_roll',
        default=0,
        env='TF_K_ROLL',
        rule=lambda target: 1 if target.hw.vendor == 'generic' else 0,
        doc='Roll the reduction of a multilinear product into a real loop over '
            'groups of `k_width` steps, with `#pragma unroll <k_roll>` on it.  '
            '0 unrolls it completely in the generator.  Only where '
            'every operand the reduction indexes lives in memory (global, '
            'batch or shared) -- a register image indexed at runtime would go '
            'to local memory -- the reduction is dense, and its extent divides '
            'into whole groups.  For kernels whose fully unrolled body no '
            'longer fits the instruction cache.  1 on the target `generic`, '
            'whose one lane per multiplication would otherwise unroll every '
            'product of a kernel whole (a hundred times the code of a GPU '
            'target for SeisSol).')

declare('pin_shared',
        default=True,
        parse=parse_bool,
        env='TF_PIN_SHARED',
        doc='Whether loads from shared memory count toward the fences of '
            '`pin_loads`, or only loads from global memory do.  A fence is '
            'there to keep the compiler from issuing a global load so far '
            'ahead that its register is held for long; fenced, a shared load '
            'can no longer be reused or moved across the fence either.  '
            'SeisSol\'s order-8 elastic derivative in double precision on '
            'sm_90: fenced on all loads 239 fences, 42408 SASS instructions, '
            '12070 shared loads, 680 B spilled; on global loads only 52, '
            '29648, 8029 and 308 B; unpinned 27984 instructions and 1020 B.')

declare('k_unroll_max',
        default=64,
        env='TF_K_UNROLL_MAX',
        doc='Most reduction steps the generator unrolls whole when `k_roll` '
            'is not set.  A longer reduction is rolled as `k_roll` would roll '
            'it, by the largest divisor of its step count up to this one, '
            'where it can be (see `k_roll`); 0 unrolls every reduction whole.  '
            'Above the 56 of `local_flux`: at 120, eight lanes of it were '
            '121k lines of CUDA that cicc had not finished after twelve '
            'minutes, and rolled at 56 the same kernel was the fastest FFMA '
            'variant on GB200.')

declare('stage_operands',
        default='off',
        env='TF_STAGE_OPERANDS',
        parse=parse_str,
        doc='On NVIDIA, stage a multiplication\'s sources in shared memory '
            'instead of loading them into registers: `all` for every '
            'multiplication, `narrow` for one narrower than the warp, `stream` '
            'for an operation that sums over no axis, `off`.  '
            'The copy moves sixteen bytes a lane, asynchronously, where a '
            'register load moves one number a lane; the destination keeps its '
            'registers.  Staged is only a source no operation of the section '
            'stores and no other reads -- the copy would read what other lanes '
            'stored, or be what the next reader finds for the tensor.  An '
            'experiment.')

declare('k_unroll_max_tail',
        default=0,
        env='TF_K_UNROLL_MAX_TAIL',
        parse=parse_int,
        doc='Steps a reduction that `k_unroll_max` rolls may leave over.  The '
            'count is then the largest up to `k_unroll_max` whose trips leave '
            'at most this many steps: the loop runs whole trips, and the steps '
            'left over are written out behind it.  0 takes a count that '
            'divides the steps, or, where none does, leaves the rest to the '
            'compiler\'s remainder loop.  SeisSol\'s order-5 reduction of 35 '
            'steps is rolled by 7 at a cap of 16; at a tail of 2 by 11, with '
            'its last two steps written out.')

declare('fission',
        rule=lambda target: ('auto' if ((target.hw.vendor == 'intel'
                                         and target.backend == 'oneapi'
                                         and not target.explicit_simd)
                                        or (target.hw.vendor == 'nvidia'
                                            and target.backend == 'cuda'))
                             else 0),
        env='TF_FISSION',
        parse=lambda text: 'auto' if text.strip() == 'auto' else int(text),
        doc='Run the batch this many times in one kernel, a piece of the '
            'operation list each time, cut where nothing but the kernel\'s own '
            'operands is live (`generator.fission_cuts`) -- SeisSol\'s '
            'derivative between two of its derivatives, say -- so that each '
            'piece\'s code is what the instruction cache has to hold.  Every '
            'block takes the same elements in each piece, so a block barrier '
            'orders them (`BlockBarrierDescr`), and the pieces share one '
            'element count.  What crosses a cut goes through memory: the '
            'piece after reads what the one before stored.  0 or 1 cuts '
            'nothing; a list with too few such points stays whole.  `auto` '
            'on NVIDIA builds the kernel whole and keeps it so unless its '
            'code is past the instruction cache; then it measures where the '
            'code lies (a build cut at every legal point) and cuts into the '
            'pieces whose loops fetch the least past the cache, counting what '
            'the cut adds (`generator.plan_fission`), where that saves at '
            'least `generator.FISSION_MIN_GAIN` -- SeisSol\'s order-8 '
            'derivative and volume, not its orders 4 and 6.  Elsewhere `auto` '
            'cuts where the whole kernel\'s code is past one and a half '
            'times the instruction cache, into as few pieces as keep the '
            'largest under the share of the cache the part was measured at '
            '(`generator.FISSION_PIECE`); on a vendor whose parts state no '
            'cache, in two past the code measured there '
            '(`generator.FISSION_CODE`), and nowhere else.  `auto` by default '
            'under CUDA and on Intel under DPC++\'s SPMD lowering: SeisSol\'s '
            'order-7 and order-8 kernels it cuts 14 % faster (Max 1550); on '
            'GH200 the order-8 time derivative ran 35 % faster in double '
            '(four pieces) and 49 % in single (five), the order-8 volume 29 % '
            'in double (three) and 31 % in single (two) (Vista 1158567).  0 '
            'everywhere else.')

declare('fission_cut',
        default='flops',
        parse=lambda text: text.strip(),
        doc='Where `Options.fission` cuts among the legal points '
            '(`generator.fission_cuts`).  `flops`: as near to equal shares of '
            'the arithmetic as the points allow.  `operators`: so that the '
            'largest set of batch-constant operands one piece reads, by the '
            'bytes they are stored over, is as small as it can be -- the '
            'pieces then read operator sets of their own where the list has '
            'such boundaries, SeisSol\'s local step between its time '
            'derivative, volume and local flux -- and among the cuts that '
            'reach that, the most equal shares of the arithmetic.  An '
            'experiment (fused local step, 2026-11-20).  `window_rereads`: '
            'between every two operations that read one batch-constant '
            'operator over the same window, and `operator_rereads`: over any '
            'window, at every point they ask for whatever the count, the '
            'count\'s own cuts where they ask for none '
            '(`generator.reread_cuts`) -- SeisSol\'s viscoelastic and elastic '
            'derivative cut before every step, the PVC table\'s fission '
            'column (`generators.pvc_table`).')

declare('preload_by_section',
        default=True,
        parse=parse_bool,
        doc='Where a kernel is built in several sections (`Options.fission`, '
            'a block barrier of its own), stage in each section\'s prologue '
            'the batch-constant operands that section reads, and decide '
            'whether its block streams the operators that do not fit '
            '(`Options.stream_shards`) from those alone -- rather than from '
            'every operand of the kernel, which stages in every piece the '
            'same first operators, read there or not.  On by default: a '
            'section that stages an operand it does not read stages it as '
            'it is stored when that section is built, and a later section '
            'that reads it may still pack it, which is how the host then '
            'lays it out.  SeisSol\'s elastic order-6 local step in single '
            'precision, cut in three on gfx1150, staged its volume\'s '
            '`kDivM` in the two derivative pieces at the 2240 cells of the '
            'box, from buffers the volume\'s runs packing had left at 838 '
            'to 994: a memory access fault past the end.  0 is the old '
            'staging, for comparison.')

declare('min_blocks_per_sm',
        default='auto',
        env='TF_MIN_BLOCKS_PER_SM',
        parse=parse_int_or_auto,
        doc='NVIDIA only: the second argument of `__launch_bounds__`, the '
            'blocks an SM must be able to hold at once; 0 leaves it out.  '
            '`auto`: one, and where each point has a lane (`lane_a_point`) as '
            'many as have sixteen warps together (`lanes.APART_HELD`).  One '
            'rather than none: with only the thread count, ptxas -O3 gave '
            'SeisSol\'s viscoelastic time derivative (order 6, single '
            'precision) 40 registers and 58 KB of spill stores, and it ran at '
            '7.3 us an element on sm_120; told one block, it took 255 and ran '
            'at 1.3 us.  HIP reads the second argument as warps per execution '
            'unit, so it is not passed there.  A number of its own here is '
            'the one function\'s; a second one for large batches '
            '(`ceiling_dispatch`) is written beside one alone.')

declare('staged_block_threads',
        default=256,
        env='TF_STAGED_BLOCK_THREADS',
        parse=parse_int,
        doc='Threads in a block that holds a copy of operator data in shared '
            'memory -- preloaded operators or shards (`RegmaxBlockPolicy`); '
            'its multiplications share that one copy, and the shards may take '
            'what the blocks a compute unit keeps leave each '
            '(`Generator._shard_budget`).  On AMD the count also bounds the '
            'registers hipcc gives a lane: 512 threads are two waves a SIMD '
            'at the least, so 256 VGPRs and AGPRs on CDNA2 and 3, and 1024 are '
            'four, so 128.')

declare('amd_waves_per_eu',
        default=0,
        env='TF_AMD_WAVES_PER_EU',
        parse=parse_int,
        doc='AMD only: the second argument of HIP\'s `__launch_bounds__`, the '
            'waves a SIMD must be able to hold at once (`amdgpu_waves_per_eu`), '
            'which hipcc sizes the registers for -- on CDNA2 and 3 the file of '
            '512 VGPRs and AGPRs a lane, split in two at two waves and in four '
            'at four.  0 leaves it out: with the 256-thread blocks this '
            'generator launches, hipcc may then take the whole file at one '
            'wave a SIMD, where a dependent FMA issues at 64 to 73 % of its '
            'rate on MI300A.')

declare('identity_reduction',
        default=True,
        parse=parse_bool,
        env='TF_IDENTITY_REDUCTION',
        doc='Collapse a product whose batch-constant first operand is the '
            'identity pattern -- the description gives its numbers, and every '
            'row the lanes run along has its nonzeros at the reduction step '
            'equal to the row -- to the one product a lane needs, `A[i,i] '
            'B[i,j]`, its weight a literal the lane selects.  Computed the '
            'usual way it is the dense product, since a step is issued by '
            'every lane and only one holds a nonzero there.  SeisSol\'s face '
            'orientation `fP(1)` is this at every order: `neighboringFlux[16]` '
            'on sm_120 loses 19 % (o4), 15.5 % (o6) and 8 % (o8) of its executed '
            'flops, and nothing crosses a lane on AMD where the broadcast path '
            'issued one step per row.  Ones are the second operand as it is, '
            'ones and zeros a select of it.  Needs `skip_known_zeros`.')

declare('ell_gather',
        rule=lambda target: target.prefs.ell_gather,
        parse=parse_int,
        env='TF_ELL_GATHER',
        doc='Most nonzeros a row of a batch-constant first operand may have '
            'for its product to be gathered rather than broadcast; 0 turns '
            'it off.  The lanes run along the rows of `A` in `C = A B`, so '
            'the usual nest issues every step of the reduction on every lane '
            'and only the lanes with a nonzero there need it.  Gathered, a '
            'lane takes its own nonzeros, in sliced ELL: each slot of lanes '
            'as many steps as its fullest row, and a step reads `B` at a '
            'row of its own in each lane -- from memory at a per-lane '
            'address, or from a register image across the lanes '
            '(`__shfl_sync`, `ds_bpermute`).  Columns and weights the lanes '
            'do not share come from a table in the generated file.  Taken '
            'only where it halves the steps the reduction takes with its '
            'known zeros left out -- all of them where it rolls.\n'
            '64 on NVIDIA, as many as `k_unroll_max` unrolls, where a gather '
            'is the instruction a broadcast is (a shared-memory read, '
            '`SHFL.IDX`): at order 8 on sm_120 `neighboringFlux` and '
            '`localFlux` ran in less than half the time once `rT` and `fMrT`, '
            '20 and 36 nonzeros a row against a rolled reduction of 120, were '
            'gathered.  3 elsewhere: on AMD a gather from a register image is a '
            '`ds_bpermute` against a broadcast fused into the FMA, and gathered '
            'at 8 or 32 the same kernels were 3 to 5 % faster at order 4 and 6 '
            'to 10 % slower at order 8 on gfx1150; Intel is unmeasured.  '
            'Needs `skip_known_zeros`.')

declare('ell_tables',
        default='auto',
        parse=parse_ell_tables,
        env='TF_ELL_TABLES',
        doc='Where a gathered product (`ell_gather`) reads the columns and '
            'weights its lanes do not share: `registers`, once ahead of the '
            'batch loop, each entry a register held across it; `memory`, in '
            'the loop where each step uses it, from the table in the '
            'generated file -- global memory, through the read-only path '
            '(`LDG.E.CONSTANT` on NVIDIA); `auto`, held where the entries a '
            'lane reads fit the registers it has for them '
            '(`multilinear._table_registers`: on NVIDIA 189, what ptxas leaves '
            'a thread over the 66 it needs whatever the body) and the kernel '
            'holds them by the estimate of ptxas\'s need, read where used '
            'otherwise -- every table of a kernel the estimate puts past the '
            'register file by more than its mean error, 29 registers, with '
            'them held (`abstract_instruction.ell_tables_spill`) -- and held '
            'where nothing was measured, which is everywhere else.\n'
            'Held is what the gather always did, and it is free where the table '
            'is small.  It is not where a lane holds hundreds: SeisSol\'s '
            'premultiplied neighbor flux at order 8, `neighboringFlux[4]` '
            '(`minusFluxMatrices(0,1)`, 120 x 120 and 17 % nonzero), reads 137 '
            'weights and 122 columns a lane, more than the 255 registers a '
            'thread has, and spilled 1344 B a thread on sm_90a -- 342 stores '
            'and 498 loads of the spill area in its loop, which at 256 threads '
            'an SM is more than L1 holds: it took 26.1 ns an element on GH200 '
            'and 14.6 on GB200 (1032 B on sm_100a), 2.9 and 1.9 times as long '
            'as its siblings.  Read where used it spills 16 B and none, and '
            'takes 9.2 and 7.8 ns, as they do.  The hoisting is TensorForge\'s '
            'own, its loop-invariant motion taking a movable read ahead of the '
            'loop (`pir.passes.licm`); a read where used is pinned to its step, '
            'and its index is a value of the loop (`multilinear._ell_anchor`), '
            'since ptxas took the pinned reads of SeisSol\'s viscoelastic flux '
            'out of the loop again, where they spilled more than held.  '
            'Constant memory was measured and is worse: the lanes read '
            'different entries, which the constant cache serializes, and nvcc '
            'hoists those reads (504 B of stack).\n'
            'At order 8 `auto` reads four of SeisSol\'s products where used for '
            'their entries, the viscoelastic kernels\' alike: that one, the '
            'volume\'s (265 entries a lane; 856 B of stack held on sm_90a and '
            'sm_100a, 32 and 24 read where used; 32.4 ns an element against '
            '21.7 on GH200, 26.5 against 18.9 on GB200), `localFlux[1]`\'s (282; '
            '1584 and 1296 B against 8 and none; 28.2 ns against 10.4, 15.9 '
            'against 9.05) and one of the derivative\'s two (198; 384 and 288 B '
            'against 40 and none).  The rest of those kernels\' tables it reads '
            'where used for the body: `neighboringFlux[0]`\'s 160 entries take '
            'it to 1262 B by the estimate (408 and 200 B of stack held, none '
            'read where used; 9.20 ns against 5.89, 5.42 against 4.89), the '
            'derivative\'s other 107 to 1089 B (40 B held on sm_90a, none on '
            'sm_100a, none read where used) -- with both of its tables held it '
            'took 55.3 ns on GH200 and 44.6 on GB200, with the one read where '
            'used 52.7 and 45.4, with both 48.7 and 42.4.  Below order 8 no '
            'product of SeisSol\'s is that wide -- order 7\'s widest, '
            '`localFlux[1]`\'s, reads 163 entries a lane -- and only the body '
            'decides.  Of the seissol63 captures\' NVIDIA kernels it reads 30 '
            'where used that held a table on dev3, elastic and viscoelastic '
            'fluxes and derivatives at orders 5 to 8, those two among them, and '
            'each spilled less so on sm_90a (40 to 2088 B of stack held, none '
            'to 392 read where used); it leaves three held that spill 32 to '
            '56 B, within the estimate\'s error, and the viscoelastic '
            'derivative at order 7, whose peak its table is not part of.  The '
            'neighbor flux not premultiplied at order 8 (17 to 69 entries a '
            'lane, at most 899 B), which ptxas holds without a spill, stays '
            'held: read where used it was 3 to 18 % slower on GH200, and on '
            'GB200 between 21 % faster and 8 % slower, 6 % faster in all -- '
            'what the estimate, which counts spills, does not see.')

declare('k_segments',
        default=4,
        parse=parse_int,
        doc='At most how many loops a rolled reduction is cut into where the '
            'lane slots of its batch-constant operand start and stop having '
            'numbers.  Unrolled, a reduction leaves out every slot and step the '
            'operand is zero at (`skip_known_zeros`); rolled, every slot runs '
            'every step -- in the rolled products of SeisSol\'s order-8 '
            'derivative a third of the slot-steps at 32 lanes and over two '
            'fifths at 8 lie outside the steps where their slot has a number.  '
            'Cut, each segment leaves out the slots that are zero on all of '
            'it.  1 keeps one loop.')

declare('skip_known_zeros',
        default=True,
        parse=parse_bool,
        env='TF_SKIP_KNOWN_ZEROS',
        doc='Leave out a product whose batch-constant factor the description '
            'gives numbers for and which is zero at every cell the step reads '
            '-- in the per-lane loop, every row of the lane slot at that '
            'reduction index.  No load and no multiply-add.  SeisSol\'s '
            'volume kernel (order 6) reads kDivM dense, 16% of its cells '
            'nonzero, and its first 32-row slot needs 20 of 35 columns.  '
            'Exact for finite operands; a product of zero with an infinity '
            'or a NaN in the other factor is not formed.  It takes the '
            'description at its word: the buffer the caller passes has to hold '
            'the numbers the description gives -- as SeisSol\'s global '
            'matrices do, and as yateto\'s own sparse kernels assume -- and a '
            'caller that fills it with anything else gets the products of '
            'those numbers, not of its own.  Under the multi-element layout '
            '(`multi_element`), an operator step on the FMA units walks its '
            'operators\' nonzeros alone (`element_group.Terms`).')

declare('autotune',
        default='off',
        env='TF_AUTOTUNE',
        codegen=False,
        doc='Choose the lane geometry and the safe options per kernel by '
            'building candidates and ranking them (`generators.tuning`): '
            '`off`; `prefer`, measured preferences only and the default where '
            'none matches (`generators.preferences`); `static` (the build\'s '
            'own figures) or `compiled` (the target compiler\'s registers and '
            'spills; falls back to `static` where none is found), both of which '
            'take a matching preference first; or `lanes`, the lane count from '
            'eight up to the extent\'s power of two and merging, ranked on '
            'NVIDIA by the instructions an element executes with the '
            'compiler\'s spilling and its code past the instruction cache '
            'priced in (NVIDIA, and Intel under DPC++), and on AMD by the pipe '
            'bound with the spilling in it, stretched by the waves the part '
            'needs (`tuning.lanes_rule`; measured on MI300A and MI210, the '
            'default on other parts and where no compiler is found), which '
            'needs no GPU and asks the compiler about three to eight builds.  '
            'Only what is safe to ship unasked is '
            'turned: the lane count, a lead width of two where the target has '
            'a packed FP32 FMA, merging, rolling, and under `compiled` on AMD a '
            'stack of two elements and the width of the matrix instruction, '
            'whose register cost the static model does not see -- not preparing '
            'operands, which the host has to pack for, and not the matrix path.  '
            'A stack or a width the caller asks for stays as asked.  Not part '
            'of the kernel\'s identity: what it picks is, through the options '
            'and the geometry it builds with.')

declare('device',
        default='',
        env='TF_DEVICE',
        codegen=False,
        doc='Which device of the target architecture, where the architecture '
            'does not say: `mi300a` or `mi300x` for gfx942, say.  Read only by '
            'the measured preferences (`generators.preferences`), which name a '
            'device as `arch:variant` before `arch`.  What a preference then '
            'picks is part of the kernel; this name is not.')

declare('preferences',
        default='',
        env='TF_PREFERENCES_FILE',
        codegen=False,
        doc='Files of measured preferences to consult before the shipped one, '
            'separated by the path separator (`generators.preferences`).  '
            '`TF_PREFERENCES` names more, after these.')

declare('autotune_budget',
        default=24,
        env='TF_AUTOTUNE_BUDGET',
        codegen=False,
        doc='Most builds `autotune` spends on one kernel, the default one '
            'included.  A coordinate walk over the simple space of '
            '`local_flux` takes 10 to 20.')

declare('lanes_band',
        default=False,
        env='TF_LANES_BAND',
        parse=parse_bool,
        codegen=False,
        doc='Under `autotune=lanes` on NVIDIA, ask the compiler only about the '
            'candidates whose spilling the estimate cannot settle '
            '(`tuning.ASK_BAND`) and take the estimate\'s word for the rest.  '
            'Off: on GH200 the estimate dropped the fastest candidate of '
            'viscoelastic order-6 `volumeExt` (16 lanes, +33 % with the band\'s '
            '32), and asked in threads (`autotune_jobs`) the compiler costs '
            'little time.')

declare('lanes_occupancy_keep',
        default=0.0,
        env='TF_LANES_OCCUPANCY_KEEP',
        parse=parse_float,
        codegen=False,
        doc='Under `autotune=lanes` on NVIDIA, leave out a candidate whose '
            'resident warps a multiprocessor -- the blocks the compiler\'s '
            'registers admit, times the warps a block holds -- fall below this '
            'share of the default\'s; 0 leaves every one in.  Fewer '
            'instructions bought with half the warps lose where the kernel '
            'waits on memory: single-precision viscoelastic `neighbor` at eight '
            'lanes holds 224 and 255 registers (orders 5 and 6) against 117 at '
            '32, and ran 115 and 24 % slower on GH200.  '
            'Over the GH200 viscoelastic grid (17 kernels, 8 to 64 lanes) 0.75 '
            'took the rule\'s mean loss against the fastest candidate from 23.3 '
            'to 14.5 %, with `lanes_spill_floor` 512 to 8.9 % (worst 115 to '
            '44 %); over the elastic grid of four GPUs it moves nothing.')

declare('lanes_spill_floor',
        default=0,
        env='TF_LANES_SPILL_FLOOR',
        parse=parse_int,
        codegen=False,
        doc='Bytes a thread may spill that the lanes rule on NVIDIA still counts '
            'as none: the guard admits builds spilling up to this much, and the '
            'wider lane counts stay out unless the default spills more '
            '(`tuning.WIDE_SPILL`); 0 counts every byte.  A few hundred bytes '
            'stay in the L1: viscoelastic `volumeExt` in double precision spills '
            '260 and 488 bytes at 32 lanes (orders 5 and 6), and the 64 lanes '
            'the rule took to avoid that ran 42 and 36 % slower than 32 on '
            'GH200.')

declare('lanes_split_floor',
        default=True,
        env='TF_LANES_SPLIT_FLOOR',
        parse=parse_bool,
        codegen=False,
        doc='Let the lanes rule weigh lane counts below the vector unit where a '
            'sub-group can hold several multiplications with their broadcasts '
            'split (`Options.sycl_split_broadcast`; PVC under SPMD, where the '
            'floor is otherwise the 16-wide vector unit, '
            '`Preferences.lanes_down_to_wave`): eight lanes at the default '
            'split of two.  `tuning.lane_floor`.  On by default since the '
            'guard on spill references (`tuning.SPLIT_REF_GROWTH`): over 60 '
            'elastic kernels on the Max 1550 (orders 3-6, s1 and s8, IGC '
            '2.41.5, a batch of 262144) the rule with it runs 1.008 times the '
            'best of the default, the rule without it and the rule with it, '
            'in geometric mean, against 1.050 without it and 1.065 for the '
            'default; worst 1.32, where the rule without it is the same.')

declare('batch_dispatch',
        default=0.0,
        env='TF_BATCH_DISPATCH',
        parse=parse_float,
        doc='Under `autotune=lanes`, a second kernel for small batches, and a '
            'launcher that runs it below this many times the elements it holds '
            'at the waves a SIMD overlaps (`tuning.dispatch_overlap`, the '
            'multiprocessors asked of the runtime at the first launch); 0 '
            'builds one kernel.  At a batch the device '
            'holds at once a launch lasts as long as one wave\'s chain, and the '
            'candidate with the shortest one -- the pipe bound of a wave, '
            '`tuning.chain_cycles` -- is a different one from the throughput '
            'pick in most of SeisSol\'s kernels: over the paper-1106 sweeps (16 '
            'to 262144 elements, the default and the lanes pick of 88 kernels) '
            'the shorter chain was the faster launch at up to 64 elements in '
            '72 to 84 of 88 kernels on NVIDIA, 77 on MI300A and 70 on MI210; '
            'switching between the two left 1.2 to 2.4 % against the faster '
            'one over all batches (5.0 on MI210), where the lanes pick alone '
            'left 6.7 to 8.5 %.  On MI300A, with the small kernels the walk '
            'takes (16 to 32 and 64 lanes, elastic orders 4 and 6, '
            'viscoelastic order 4), 1.1 % against 9.7 %.  Built only where '
            'both kernels store the operands alike and the second asks for '
            'no argument the first is not given, on CUDA and HIP, and where '
            'the short chain is `tuning.DISPATCH_MARGIN` shorter.')

declare('ceiling_dispatch',
        default='auto',
        env='TF_CEILING_DISPATCH',
        parse=parse_ceiling_dispatch,
        codegen=False,
        doc='CUDA only: write the kernel\'s body a second time, under launch '
            'bounds that leave a thread fewer registers so that an SM holds '
            'more of its blocks, and let the launcher take that function for '
            'large batches (`auto`, the default, on sm_90 and sm_100); a '
            'number asks for as many blocks an SM on any architecture, `off` '
            'writes the one function.\n'
            'Told that one block has to fit (`min_blocks_per_sm`), ptxas '
            'gives a thread what the body can use, and of blocks of 128 '
            'threads two fit an SM: two warps a scheduler, which both wait '
            'on memory at times.  With 168, 128 or 96 registers a thread, '
            'three, four or five warps share it, each a little slower, and '
            'the launcher takes that function where the device needs fewer '
            'rounds of it for the batch, as many elements as it holds at '
            'once a round.  In time over the one function, as the geometric '
            'mean over 163 of SeisSol\'s per-element kernels, elastic and '
            'acoustic, both precisions: 0.94 at 16384 elements, 0.88 at '
            '65536 and 0.87 at 262144 on GB200, 1.18 the worst from 4096 on '
            '(Horizon 155725, 155740); on GH200, over 152 of them, 0.95 at '
            '16384 and 0.93 at 65536 (Vista 1264257).  On an RTX 3080, whose '
            'SMs have less than half the memory bandwidth, 39 kernels ran at '
            '1.02 of the time, the worst at 1.6: `auto` leaves other '
            'architectures their one function (`ceiling.ARCHS`).\n'
            'How many blocks follows from what the body is estimated to need '
            '(`abstract_instruction.registers_needed`, `ceiling.WARPS`).  '
            'Whether the compiler spilled for them is asked of the runtime '
            'at the first launch: a second function that takes more than '
            '`ceiling.SPILL` bytes of local memory on top of the first '
            'one\'s, or of which an SM holds no more blocks, is not '
            'launched.  In one launch over one element count, with no loop '
            'inside of the element\'s body (a rolled reduction, a merged '
            'run), and not in a kernel the tuner picked (`autotune`) or one '
            'built for small batches.  nvcc took 1.1 times as long over 39 '
            'of such kernels, 1.5 at most.\n'
            'Of the multi-element forms (`multi_element`) the slot form '
            'alone has one, by the same rule, and none that spills more '
            '(`ceiling.SLOT_SPILL`) but for chained sections longer than the '
            'instruction cache (`ceiling.LONG_CHAIN`): 128 kernels take '
            '0.985 of the time at 16384 elements and 0.97 at 262144 on '
            'GB200, 1.10 the worst.  On '
            'GH200 it has one in single precision alone, for large bodies '
            '(`ceiling.SLOT_LEAST_SM90`).\n'
            'Not part of the options a kernel\'s comment lists; its own line '
            'there says what the second function is.')

declare('form_dispatch',
        default='auto',
        env='TF_FORM_DISPATCH',
        parse=parse_auto_or_off,
        codegen=False,
        doc='Where `multi_element` `auto` takes a section in a multi-element '
            'form and a row of `element_group.DISPATCH_CHOICES` or '
            '`LANES_ONLY_CHOICES` gives the rounds of the per-element kernel '
            'up to which it was measured '
            'faster, build that kernel too and let the launcher pick by the '
            'launch\'s element count: the per-element kernel for as many times '
            'the elements the device holds of it at once, the runtime asked at '
            'the first launch, and the form past them (`auto`, the default); '
            '`off` builds the form alone.  '
            'At a small batch a launch lasts its fixed cost and one element\'s '
            'chain, and the slot form\'s took longer: SeisSol\'s Bernstein '
            'corrector at o6 in F32 on GB200 ran 1.17-1.38x the per-element '
            'kernel\'s time a launch up to 1024 elements and 0.65x from 16384 '
            'on, its nodalFlux 1.26x at 64 faces and 0.89x at 262144 (Horizon '
            '141667); a fault rank\'s step -- the predictor, six nodalFlux '
            'launches and the corrector over 2 to 128 cells -- took 0.59-0.71x '
            'the form\'s time with the dispatch (Horizon 141985).  Over the '
            'kernels of its master at o4 to o8 and of the nodal branch at o6 '
            'that take the slot form, F32 and F64, on GB200 and GH200, the rows '
            'leave 2.2 % against the faster of the two kernels at each batch '
            'from 64 to 65536 elements, one round for every kernel 5.2 %, the '
            'form alone 27 % (Horizon 151954, Vista 1263411); on GB200 with '
            '32 bytes an access and a second function in each form (`slot_'
            'access`, `ceiling_dispatch`), over 381 of these kernels at o2 to '
            'o8 from 256 to 262144 elements, 1.5 %, one round 6.6 %, the form '
            'alone 16 % and the per-element kernel alone 36 % (Horizon '
            '155843, 155882).  The '
            'per-element kernel is the one `multi_element` off builds.  It '
            'reads the operators from tables the generated file defines, in '
            'the order it chooses, so that the host stores them for the form '
            'alone, which takes their nonzeros as literals and offers no '
            'order (`layout_offerings`).  Where the numbers of one are not '
            'known, it is built with `pack_operands` and `prepare_operands` '
            'off and reads every operand as the form stores it.  '
            'Kept only where both kernels are one launch, not cooperative, '
            'store the operands alike and take the same arguments; why not '
            'goes into the kernel\'s comment.  Not part of the kernel\'s '
            'options line (`codegen`): a kernel no row names is the same text '
            'either way, so `off` renames only the kernels that dispatch.')

declare('lanes_dispatch',
        default='auto',
        env='TF_LANES_DISPATCH',
        parse=parse_auto_or_off,
        codegen=False,
        doc='CUDA only: build a per-element kernel a second time on eight '
            'lanes an element, four elements a warp, where that is expected '
            'to gain at large batches (`auto`, the default, on sm_90 and '
            'sm_100), and let the launcher take that kernel past the elements '
            'the device holds of the first one at once, the runtime asked at '
            'the first launch; `off` builds the one kernel.\n'
            'On fewer lanes an instruction the warp issues once for all of '
            'them -- the read of a number every row is multiplied by, a '
            'barrier -- serves four elements, and fewer lanes are idle; an '
            'element\'s chain is longer, which a batch of many rounds does '
            'not see.  Of 338 per-element kernels of SeisSol\'s nodal branch '
            'at orders 2 to 8, elastic and acoustic, in both precisions, 81 '
            'get the second kernel; with it they take 0.83 of the time at '
            '4096 elements on GB200, 0.70 at 14336, 0.61 at 65536 and 0.54 '
            'at 262144 (geometric means, Horizon 156794).\n'
            'Where the memory binds the first kernel, the second one gets '
            'the launches that move more than half of what the L2 cache '
            'holds, 63 MB on GB200 and 25 MB on GH200: it has up to four '
            'times the elements waiting for their data side by side.  On '
            'GB200 75 more kernels, which take 0.84 of the time there with '
            'the data of every launch in memory, and 0.87 with those of the '
            'launch before in the cache as far as they fit (Horizon 156956, '
            '156957).  On GH200 76 of 313 kernels get the second one, 21 of '
            'them for its instructions, and take 0.79 of the time at 65536 '
            'elements and more (Vista 1270817).\n'
            'Expected from what the two builds issue, read and write '
            '(`narrow.cost`), of its registers and of the blocks an SM holds.  '
            'The second kernel reads the operators from tables the generated '
            'file defines, so that the host stores them for the first one '
            'alone.  In one launch over one element count, not where the '
            'lanes are asked for or tuned (`lanes_per_mult`, `autotune`), '
            'nor beside a multi-element form.  Where the compiler spilled '
            'more for the second kernel than for the first, by more than '
            '`narrow.SPILL` bytes a thread, the first one runs every batch: '
            'the runtime is asked at the first launch.  One of the two has a '
            'function for large batches (`ceiling_dispatch`), on sm_100 the '
            'second kernel and on sm_90 the first (`narrow.SECOND`).\n'
            'Not part of the options a kernel\'s comment lists; its own line '
            'there names the second kernel.')

declare('autotune_jobs',
        default=1,
        env='TF_AUTOTUNE_JOBS',
        codegen=False,
        doc='Processes `autotune=lanes` generates its candidates in, and threads '
            'it asks the compiler in, at once.  The candidates are independent '
            'builds of one kernel, and generating them is most of what the walk '
            'costs (83 % on sm_90 over SeisSol\'s order-6 kernels, nvcc 12 %); 1 '
            'builds them one after the other, as before.  Forked, so Linux and '
            'macOS only; each process holds a build of its own.')

declare('autotune_cache',
        default='',
        env='TF_AUTOTUNE_CACHE',
        codegen=False,
        doc='A JSON file `autotune` keeps its picks in, keyed by the default '
            'build\'s source and the target, so that a kernel generated again '
            'costs one build.  Empty keeps them for the process only.')

declare('tensor_cores',
        default=None,
        env='TF_TENSOR_CORES',
        parse=parse_optional_bool,
        doc='Use the matrix instructions where the shape allows: NVIDIA\'s '
            '`mma.sync` (`primitives.nvidia`) and, under the explicit vector, '
            'Intel\'s DPAS (`primitives.intel`).  The SPMD lowering\'s DPAS '
            'has an option of its own (`sycl_dpas`), as AMD\'s stacked scheme '
            'has (`amd_matrix_k4`), and AMD\'s lane-batched MFMA none: it is '
            'taken wherever a tile fits.  Under the explicit vector DPAS is '
            'not taken while `enable_move_loads` is on, its default there '
            '(`intel.moves_refused`): with the moves, SeisSol\'s order-6 '
            'volume came out wrong on the CPU emulator.  None takes each '
            'path\'s `ENABLED`, the deployment switch, off for both; an '
            'option so '
            'that one build can ask for the path and the next one not, as a '
            'search over configurations has to -- flipping the module '
            'constant changes it for every build in the process.')

#: The architectures, by prefix, on which `multi_element` is `auto` where
#: nobody asks for anything: those the forms were measured on.
MULTI_ELEMENT_ARCHS = ('sm_90', 'sm_100')


def _multi_element_rule(target) -> str:
  """`multi_element` where nobody asks: `auto` under CUDA on the
  architectures the forms were measured on, `off` elsewhere."""
  measured = str(target.hw.model).startswith(MULTI_ELEMENT_ARCHS)
  return 'auto' if target.backend == 'cuda' and measured else 'off'


declare('multi_element',
        rule=_multi_element_rule,
        env='TF_MULTI_ELEMENT',
        parse=parse_multi_element,
        doc='Lay a kernel out over groups of elements rather than one element '
            'a multiplication where its operations allow it (the multi-element '
            'layout, `plan.element_group`): a block of E warps, one a '
            'multiplication, takes E consecutive elements together, stages '
            'their operands side by side in shared memory and the '
            'batch-constant operator once for the block.  `off` never -- but '
            'the high-order tile where it is asked for '
            '(`matrix_tile`); `force` wherever the fill rule finds a plan; '
            '`auto` in the form measured to pay (`element_group.auto_plan`), '
            'and per element where the launch has to be handed a mask of the '
            'elements to compute, since a group computes all of its own and '
            'holds back the stores alone.'
            ' On NVIDIA the form a row of `element_group.FORM_CHOICES` names '
            'for the kind of section, at its order, element type and '
            'architecture -- the high-order tile, measured on GH200 and '
            'GB200 at F32: the volume from o8, SeisSol\'s premultiplied '
            'localFluxAll from o6 and neighboringFlux on GB200 from o8; '
            'the per-element kernel where the slot form lost; the tile not '
            'under `accuracy` `ffma`, its 3xTF32 below FFMA\'s class, but the '
            'row\'s fallback -- and the slot '
            'form (`multi_element_fma` `slots`) where no row names the '
            'section and its plan takes it (`AUTO_SLOTS`), at any order, '
            'unmeasured ones included: the volume at o8 on sm_80 and sm_120, '
            'say.  On Intel under SPMD at F32 the lanes form, where its plan '
            'holds the output in one row range (`element_group.AUTO_LANES`); '
            'nothing elsewhere.\n'
            '`auto` is the default under CUDA on GH200 and GB200 '
            '(`MULTI_ELEMENT_ARCHS`).  152 of SeisSol\'s kernels, elastic and '
            'acoustic, orders 4 to 8, single and double precision, took under '
            'it 0.80 of the per-element kernels\' time at 4096 elements and '
            '0.61 at 262144 on GB200, in geometric mean, and 0.84 and 0.75 on '
            'GH200; up to 1024 elements, where the launcher takes the '
            'per-element kernel (`form_dispatch`), 0.99 to 1.02 (Horizon '
            '154133, Vista 1266441).  `off` elsewhere, so that a form no job '
            'has measured reaches only a build that asks for it.  In F32 an '
            'RTX A5000 (sm_86) ran 194 of SeisSol\'s kernels under `auto` in '
            '0.83 of the time of the per-element ones, over 4096 to 65536 '
            'elements; F64 was not measured there, nor sm_80 and sm_89.')

declare('multi_element_fma',
        default='auto',
        env='TF_MULTI_ELEMENT_FMA',
        parse=parse_multi_element_fma,
        doc='The FMA form the multi-element layout (`multi_element`) runs a '
            'section in.  `warp`: a warp an element and a lane an output, the '
            'element\'s operands staged in shared memory (`fma`, `rows`), '
            'where the matrix tiling does not take a step.  `lanes`: a lane '
            'an element, every lane reading its own element through its own '
            'pointers and the operators\' nonzeros alone '
            '(`multi_element_values`), the outputs '
            'split over the warps the group\'s elements share (`lane`) -- '
            'ahead of the matrix tiling, wherever the section fits it, and '
            '`warp` where it does not.  `slots`: the lanes form with a lane a '
            'column of its element (`element_group.SlotMapping`) -- on CUDA '
            'and HIP as many lanes an element as the output has columns, '
            'three elements a warp of 32 for SeisSol\'s nine (L9), seven a '
            'wave of 64 on CDNA, each warp its own -- '
            'and the mixing\'s other columns brought by shuffles planned at '
            'generation (`element_group.plan_exchange`), each lane reading '
            'its coefficients from its element\'s small operand where it is '
            'stored; on GH200 the lanes prototype of it ran the volume 43-59 '
            '% faster than the default at o4 and o6.  `auto`: the target\'s '
            'rule, which is `warp` everywhere until the measurements say '
            'otherwise.  Under '
            '`multi_element` `auto` the form is that rule\'s, the lanes '
            'form, and `warp` declines it.')

declare('slot_output_read',
        default='auto',
        env='TF_SLOT_OUTPUT_READ',
        parse=parse_slot_output_read,
        doc='Where the slot form (`multi_element_fma` `slots`) reads the '
            'output it adds into.  `ahead`: before the walk, its tiles held '
            'through it, where ptxas places the reads.  `masked`: behind the '
            'walk, the reads, the adds and the stores one block under the '
            'lane\'s mask -- the registers of a read behind the walk without '
            'the read ptxas split around the stores\' branch where it was '
            'neither ahead nor masked: the volume at o4 in F32 on GH200 then '
            'ran at 3.40 ns an element, ahead at 1.14 and masked at 1.13 '
            '(Vista 1161114).  `auto`: by what the tiles held across the walk '
            'cost the section (`element_group.slot_read`).  A chained '
            'section\'s phase whose scaled copies read the column as written '
            'reads ahead.')

declare('slot_carry',
        default='auto',
        env='TF_SLOT_CARRY',
        parse=parse_slot_carry,
        doc='What a lane of the slot form (`multi_element_fma` `slots`) keeps '
            'in registers from one phase of a chained section to the next -- '
            'the column of an order\'s derivative the next one is made of, '
            'the time integral every order adds to: as much as leaves no '
            'phase with more registers than this number, its own among them, '
            'by the plan\'s estimate (`element_group.slot_carry`).  Of an '
            'order that nothing stores, the warp\'s shared memory holds what '
            'the registers do not (`element_group.slot_orders`).  `off`: '
            'each phase reads the element\'s memory; `auto`: '
            '`element_group.SLOT_CARRY` of the architecture and the element '
            'type, so far on GB200 and GH200.  30 of SeisSol\'s predictors, '
            'of orders 3 to 8, took 0.79 of the time without at 4096 '
            'elements on GB200 and 0.77 from 16384 on, 1.08 the worst '
            '(Horizon 156409); on GH200 0.79 in F32 and 0.89 in F64 at 65536 '
            'elements, 1.17 the worst (Vista 1269748).')

declare('slot_series',
        default='auto',
        env='TF_SLOT_SERIES',
        parse=parse_slot_series,
        doc='Whether the slot form (`multi_element_fma` `slots`) has phases '
            'of a chained section once, in a loop, where each computes from '
            'the one ahead what that does from its own operand, over fewer '
            'rows (`element_group.Series`): the orders of SeisSol\'s '
            'predictor, whose code is otherwise written out for each.  A '
            'trip leaves the loop\'s sums where its operand ends, and what it '
            'stores and adds to other tensors is its own.  `auto`: where the '
            'code is longer without than `element_group.SLOT_SERIES` of the '
            'architecture.')

declare('slot_part',
        default='auto',
        env='TF_SLOT_PART',
        parse=parse_slot_part,
        doc='How many rows at a time a lane of the slot form '
            '(`multi_element_fma` `slots`) computes of the intermediates its '
            'products mix, where nothing else adds into the output: the '
            'predictor\'s derivatives along the physical axes, which the '
            'lane forms of its own column ahead of the shuffles.  The rows '
            'are computed, shuffled, added into the output and dropped, and '
            'the column they are formed from is held instead of the '
            'intermediates\' (`element_group.slot_part`).  `off`: every row '
            'at once; `auto`: a row in the phases of a chain, else every row.')

declare('slot_access',
        default='auto',
        env='TF_SLOT_ACCESS',
        parse=parse_slot_access,
        doc='The bytes of a column a lane of the slot form '
            '(`multi_element_fma` `slots`) reads and writes in one access, '
            'where its rows and their alignment allow it: `16`, `32`, or '
            '`auto`, the widest access the target has (`Target.widest_access`)'
            ', 32 bytes on sm_100 and later and 16 elsewhere, and 16 where '
            '32 were measured to lose (`element_group.SLOT_NARROW`).  '
            'SeisSol\'s kernels whose columns allow it took 0.84 to 0.86 of '
            'the time with 32 bytes on GB200, the geometric mean over 190 of '
            'them from 256 to 262144 elements.')

declare('slot_cover',
        default='auto',
        env='TF_SLOT_COVER',
        parse=parse_slot_cover,
        doc='How a lane of the slot form (`multi_element_fma` `slots`) reads '
            'a column that need not start on an access of 16 bytes -- the '
            'traces of the faces, whose columns the nodal formulation stores '
            'one behind another, 21 numbers each at o6: by the accesses that '
            'cover it, what they hold moved by where it starts in the first '
            '(`element_group.slot_cover`).  A number: columns of at least as '
            'many rows; `off`: none, a number an access; `auto`: '
            '`element_group.SLOT_COVER` of the architecture and the element '
            'type, on GB200 and GH200.  Under CUDA alone.  SeisSol\'s nodal '
            'corrector took 0.86 of the time at o6 in F32, 0.93 to 0.96 at '
            'o5 in F32 and 0.95 to 0.98 at o6 in F64, 65536 elements on '
            'GB200 (Horizon 157147).')

declare('slot_lines',
        default='auto',
        env='TF_SLOT_LINES',
        parse=parse_slot_lines,
        doc='Whether the lanes of the slot form (`multi_element_fma` '
            '`slots`) write what a section assigns by way of shared memory. '
            'A lane holds a column, and what it stores in one access lies in '
            'a line of its own, which L2 fills from memory before it gives '
            'it back; out of shared memory a warp writes its elements\' '
            'columns one behind the other, whole lines at a time, zeros in '
            'their padding (`element_group.slot_areas`).  `on`, there in '
            'blocks of one warp whatever the architecture\'s are, `off`, or '
            '`auto`: on the architectures of `element_group.SLOT_LINES`, '
            'and there what the lanes\' own stores would leave many sectors '
            'of to be filled.  '
            'Under CUDA alone.')

declare('slot_alike',
        default=True,
        env='TF_SLOT_ALIKE',
        parse=parse_bool,
        doc='Write the phases of a section that differ in the member of a '
            'family alone, each under a condition of its own -- what a cell '
            'hands to each of its four faces --, once in the slot form '
            '(`multi_element_fma` `slots`): in a loop over the members that '
            'an element takes part in, where the registers hold what they '
            'read of the tensors they share (`element_group.written_once`).  '
            'Off, each member\'s are there, one behind the other.')

declare('row_lanes',
        default='auto',
        env='TF_ROW_LANES',
        parse=parse_row_lanes,
        doc='Whether the lanes of the slot form (`multi_element_fma` '
            '`slots`) take what they can of a section by rows: ahead of '
            'their columns the operations each of whose rows needs one row '
            'of the element\'s tensors, and whose result an operator '
            'multiplies (`element_group.split_rows`) -- the numerical flux '
            'of a face, from both sides\' traces --, and behind them what '
            'mixes the quantities of a result and leaves the kernel '
            '(`split_results`), the waves that go out through a face.  A '
            'lane works on a row of its own, which it leaves in the warp\'s '
            'shared memory for the lanes of the columns, or finds there.  '
            '`auto`: where the lanes do not take the section by columns '
            'alone, a flux from the normal and the impedances of a face; '
            'one from matrices is faster by columns.  Under CUDA alone.')

declare('slot_rows',
        default='auto',
        env='TF_SLOT_ROWS',
        parse=parse_slot_rows,
        doc='The most output rows the slot form (`multi_element_fma` `slots`) '
            'takes; a section of more falls back as any other the form '
            'refuses.  `auto`: the vendor\'s bound '
            '(`element_group.SLOT_ROWS`) -- on AMD o6\'s 56 rows, whose '
            'volume\'s code in F32 is 24.3 kB, where o8\'s walk has 4.7 times '
            'the operators\' nonzeros and would run past the instruction '
            'cache of every AMD part, unmeasured; none elsewhere.  A number: '
            'that bound, 0 for none.')

declare('element_producer',
        default=False,
        env='TF_ELEMENT_PRODUCER',
        doc='A producer warp fills the multi-element layout\'s inputs '
            '(`multi_element`, `plan.element_group`): through a ring '
            'of slots, its trips ahead of the element warps\', a bulk copy a '
            'column where the copy takes the box and a cell a copy '
            'otherwise, the slots handed over on mbarriers -- in place of '
            'each warp staging its own element.  CUDA from sm_90 on, F32; '
            'where the plan cannot take it (`element_group.'
            'producer_refusal`), the warps stage as before.')

declare('element_registers',
        default=0,
        env='TF_ELEMENT_REGISTERS',
        doc='The registers a thread of the multi-element layout\'s producer '
            'keeps (`element_producer`), its warpgroup giving the rest to '
            'the element warps (`setmaxnreg`, `element_group.'
            'register_budgets`): a multiple of eight from 24, the kernel\'s '
            'entry fixed (`__maxnreg__`) and the producer a warpgroup.  0 '
            'moves nothing.  On sm_90a and sm_100a; a search parameter, as '
            'registers moved were a loss on the kernels measured so far.')

declare('multi_element_values',
        default='auto',
        env='TF_MULTI_ELEMENT_VALUES',
        parse=parse_multi_element_values,
        doc='Where the multi-element layout\'s lanes form (`multi_element_fma` '
            '`lanes`) takes its operators\' nonzeros from.  `literal`: the '
            'description\'s numbers, written into the code -- at most '
            '`inline_constants` an operator.  `memory`: the operator\'s own '
            'memory, the numbers the kernel is handed, read at addresses every '
            'lane shares.  `table`: the description\'s numbers in the order the '
            'kernel multiplies by them, a table of the generated file read a '
            'warp\'s width at a time -- an element a lane -- and each handed to '
            'every lane from the lane that holds it.  `auto`: literals on '
            'NVIDIA, where an FFMA holds every number and a DFMA those '
            '`short_literals` makes of a sum\'s; memory on AMD, scalar '
            'loads into SGPRs, where gfx9\'s `v_fma_f64` takes no literal; the '
            'table on Intel, where a three-source `mad` takes no 32-bit '
            'immediate and a uniform read is a message a number, but a '
            'broadcast from a lane is a register region of the `mad` (the PVC '
            'prototype\'s operands).')

declare('matrix_engine',
        default='mma_sync',
        env='TF_MATRIX_ENGINE',
        parse=parse_matrix_engine,
        doc='The matrix engine the multi-element layout\'s tiling of an F32 '
            'operator step runs on (`multi_element`, `generators.'
            'element_group`).  `mma_sync`, the default: mma_sync everywhere, '
            'as before the asynchronous engines.  `auto`: the target\'s '
            'asynchronous one where it has one and the step and the group fit '
            'it -- wgmma on sm_90a, a warpgroup\'s, D in registers; tcgen05 '
            'on sm_100a, one thread\'s, D in tensor memory -- and mma_sync '
            'elsewhere.  The default stays mma_sync until a measurement puts '
            'them ahead: on a GH200 the o6 volume took 10.52 ns an element on '
            'wgmma against 10.75 on mma_sync, on a GB200 11.06 on tcgen05 '
            'against 9.68 -- and 62.79 against 38.53 at o8.  F64 is DMMA\'s '
            'either way: neither engine has it.')

declare('wgmma_pending',
        default=0,
        env='TF_WGMMA_PENDING',
        parse=parse_wgmma_pending,
        doc='The groups of wgmma products the multi-element tiling leaves in '
            'flight behind a step of K (`multi_element._wgmma`, '
            '`wgmma.wait_group`): 0 waits for each step before the next one '
            'loads its A; 1 or 2 load the next steps\' A into registers of '
            'their own while the last ones\' products run, and wait for the '
            'step that many behind -- where B streams through the ring, the '
            'chunk that many behind, whose slot the next copy may not write '
            'before.  A search parameter: on a GH200 the wait of each step is '
            'about 5 % of the o6 volume\'s time, and each group in flight '
            'holds its A, eight registers a thread.')

declare('matrix_ring',
        default='convert',
        env='TF_MATRIX_RING',
        parse=parse_matrix_ring,
        doc='Where the asynchronous engines\' operator B comes from in the '
            'multi-element layout (`matrix_engine` `auto`, `generators.'
            'element_group`).  `convert`, the default: the element warps '
            'read the operator, split it into its TF32 halves and store them '
            'in the canonical layout the descriptors read -- once a block '
            'where B fits, a chunk at a time through a ring of two slots on '
            'every trip where it does not.  `prepared`: the halves are '
            'prepared at generation from the description\'s numbers, in the '
            'order and layout the engine reads them, as a table of the '
            'generated file (as `mma_operator_copies` makes its copies, the '
            'operator\'s pointer not read for it), and copied by bulk copies '
            '-- once a block, or into a ring of `matrix_ring_slots` slots of '
            '`matrix_ring_rows` rows of K that the block\'s first thread fills '
            'ahead of the products, the slots handed over on mbarriers.  An '
            'operator without numbers keeps `convert`, and the kernel\'s '
            'comment says why.')

declare('matrix_ring_slots',
        default=4,
        env='TF_MATRIX_RING_SLOTS',
        parse=parse_matrix_ring_slots,
        doc='The slots of the prepared operator ring (`matrix_ring` '
            '`prepared`): the chunks of B in flight ahead of the products.  '
            'Four of `matrix_ring_rows`\' sixteen rows take the room of the '
            'converting ring\'s two of thirty-two, so that the group keeps '
            'its size.')

declare('matrix_ring_hold',
        default=None,
        env='TF_MATRIX_RING_HOLD',
        parse=parse_matrix_ring_hold,
        doc='How many chunks of the prepared operator ring (`matrix_ring` '
            '`prepared`) the products hold a slot for '
            '(`engines.RingSpec.hold`): its chunk\'s and the ones after it, '
            'the slot given back behind the work of that many.  None, the '
            'default, takes each engine\'s own: wgmma 2, the wait behind a '
            'chunk retiring the one before, whose slot the warps give back; '
            'tcgen05 1, the commit of a chunk\'s products onto its slot\'s '
            'empty side.  1 on wgmma waits for each chunk\'s products '
            'before the next chunk loads its A, and the block\'s first '
            'thread fills a slot a chunk earlier (the slot just given '
            'back, `multi_element._OperatorRing.lead`).  Measured on a '
            'GH200 at the o8 F32 volume (ns an element, 2 against 1): the '
            'ring at its default four slots 12.99 against 12.19, at two '
            '14.89 against 12.35, at eight of 8 rows 12.35 against 12.82; '
            'the folded star 16.34 against 16.98 (a prototype of the o12 '
            'volume, two slots: 52.7 against 36.5).  At most the slots, '
            'and 2 on '
            'the folded star of wgmma, whose A has two slots; tcgen05 takes '
            '1 alone, but in the three roles (`matrix_roles`), whose mma '
            'role commits a chunk\'s slot behind the products of the chunks '
            'it holds it for.  Where a ring cannot hold its slots so, every '
            'ring keeps its engine\'s own and the kernel\'s comment says why '
            '(`element_group.hold_refusal`).')

declare('accuracy',
        default='ffma',
        env='TF_ACCURACY',
        parse=parse_accuracy,
        doc='The least accurate arithmetic TensorForge may choose where the '
            'choice is its own -- `multi_element` `auto`\'s table '
            '(`element_group.FORM_CHOICES`) and the tuner\'s matrix path '
            '(`tuning._matrix_candidates`, its `tensor_cores` knob) -- by how '
            'a product\'s terms add up on the target\'s engine '
            '(`plan.terms.ACCURACY`), against the F64 reference.  '
            '`ffma`, the default: FFMA\'s class -- the FMA forms and the '
            'per-element kernel; Intel\'s DPAS (3xTF32 in two chains, each '
            'step rounded to nearest) and AMD\'s stacked 6xBF16, whose '
            'models round to nearest; on NVIDIA no split on the tensor '
            'cores at all, the table\'s fallbacks for the tile '
            '(`element_group.FFMA_SPLITS` is empty).  NVIDIA\'s engines '
            'truncate every sum toward zero, so a split\'s error there has a '
            'sign and adds up over a run\'s time steps: SeisSol\'s '
            'verification on GB200 failed with 3xTF32 on the tensor cores -- '
            'tpv16 and ttpv1 0 of 2 at o6, at o8 the receivers 30x to 170x '
            'ffma\'s distance from F64 -- and one 3xTF32 tile kernel was '
            'enough (Horizon 136015).  '
            '`better`: the tile in `6xbf16/2` drained every block wherever '
            'the tile holds the section on the target -- tcgen05 at o4 to '
            'o8, wgmma at every order -- and FFMA\'s forms elsewhere, the '
            'kernel\'s comment saying so: on GB200 at o10 and o12 6xbf16/2 '
            'does not fit tensor memory, and the per-element kernel takes '
            'them, about ten times the 3xTF32 tile\'s time (88 against 8.0 '
            'ns an element at o10, 329 against 25.6 at o12, Horizon '
            '133806).  A kernel\'s error is 0.4 to 0.8 of FFMA\'s normwise, '
            'but it has a sign -- the tz2 model\'s beta, the error along the '
            'result, -2.6e-8 at o8, the least of the tile\'s plans -- and it '
            'adds up over a run: at o8 whole runs land near ffma\'s (tpv16 '
            'Vr twice ffma\'s distance from F64), at o6 they are clearly '
            'worse in the fault\'s quantities (tpv16 Vr 40 times, Horizon '
            '135230 against the F64 run of 135913).  '
            '`relaxed`: 3xTF32\'s class on NVIDIA, the tile where the table '
            'names it -- 4.1x (o4) to 9.4x (o14) FFMA\'s normwise error, '
            'with a sign as better\'s and far larger -- for a caller that '
            'asks for it, knowing what it costs above.  '
            '`ffma-strict`: FFMA\'s class without split arithmetic -- no '
            'tile, no mma.sync in F32, no DPAS 3xTF32, no stacked 6xBF16 -- '
            'the products in the data\'s own precision: the splits turn an '
            'infinity into a NaN, and cuda.h\'s `splitFloatTF32` and '
            '`splitFloatBF16x3` are exact from 2^-110 on alone.  F64 is the '
            'same under every value, DMMA multiplying whole.  `6xbf16/2` '
            'drained every block counts as better; drained less often or '
            'never, `6xbf16/block` and `6xbf16` as relaxed.  Where '
            '`matrix_split` is not asked for, the class chooses the tile\'s '
            'split (`element_group.accuracy_split`).  What the options ask '
            'for themselves (`matrix_tile`, `tensor_cores`, `multi_element` '
            '`force`, `matrix_tf32_operands`, `matrix_split`, '
            '`matrix_split_restart`, `sycl_dpas`, `amd_matrix_k4_emulate`) '
            'is built as asked, and where it is below the class asked for, '
            'or splits under `ffma-strict`, the kernel\'s comment says so.')

declare('matrix_tf32_operands',
        default=False,
        env='TF_MATRIX_TF32_OPERANDS',
        parse=parse_bool,
        doc='Lets a multi-element plan of an F32 section have an asynchronous '
            'engine (wgmma, tcgen05) read an operator whole, in TF32 alone: '
            'B staged as floats and multiplied as A\'s two halves by B\'s '
            'one, two of 3xTF32\'s three products -- B rounded to TF32\'s '
            'ten bits of mantissa, about 2^-11 relative a product against '
            '3xTF32\'s 2^-22 -- where B\'s halves would cost the group its '
            'size.  Off, the default: an F32 plan reads every operand in '
            'both halves (`element_group.tf32_refusal`, which refuses any '
            'other); where B\'s halves do not fit the engine\'s group, the '
            'fill rule takes a smaller group, or mma_sync, which splits B at '
            'the read, or the FMA forms, and the kernel\'s comment says '
            'which and why.  For experiments; never a silent trade.')

declare('matrix_star',
        default='buffer',
        env='TF_MATRIX_STAR',
        parse=parse_matrix_star,
        doc='Where the star step of the multi-element layout puts A for the '
            'asynchronous engines (`matrix_engine` `auto`): the intermediates '
            'a run of `mix` steps writes and an operator step reads as A.  '
            '`buffer`, the default: the values in shared memory, which wgmma '
            'loads by ldmatrix and tcgen05 a row a thread, both splitting '
            'them into their TF32 halves at every read.  `halves`: both '
            'halves, split once by the star step (`element_group.Buffer.'
            'halves`), read without a split -- where the group has the room, '
            'buffer by buffer.  `engine`: the star step folded into the '
            'operator step, K block by K block of every product, the halves '
            'written straight where the engine reads A -- tcgen05\'s tensor '
            'memory, wgmma\'s shared memory in the canonical layout its '
            'descriptors read -- through a ring of slots, so that A is never '
            'in shared memory as values (`element_group.fuse_refusal` says '
            'where a section cannot, and it takes `halves` there).')

declare('matrix_star_sums',
        default='auto',
        env='TF_MATRIX_STAR_SUMS',
        parse=parse_matrix_star_sums,
        doc='How the folded star step (`matrix_star` `engine`, the '
            'high-order tile\'s star bands) writes the sums of a thread\'s '
            'row of A, each kept by a select -- zero past the products\' '
            'contraction and on a row past the group.  `auto`, the default: '
            'in the high-order tile `named`, unless the rows of K past the '
            'contraction -- to the end of its last block, eight rows '
            '(`element_group.STAR_ROWS`) in 3xTF32 and 16 in 6xBF16 '
            '(`element_group.block_rows`) -- are more than a tenth of it '
            '(`element_group.STAR_SUMS_PAST`; a fifth in `6xbf16` on wgmma, '
            '`STAR_SUMS_PAST_BF16X6`: named 0.965 of inline\'s time at o8, '
            'J-bf2d, Vista 1219569), `inline` there; but on tcgen05\'s tile '
            'in 6xBF16 and wgmma\'s in `6xbf16/2` `named` whatever the rows '
            'past, a thread\'s block of 16 rows of every product spilling '
            'inline (`element_group.sums_spill_inline`: J-bf2, Horizon '
            '133806, a stack of 432 bytes and 3.2 and 5.9 times 3xTF32\'s '
            'time at o6 and o8 on tcgen05; on wgmma at o6 280 bytes and '
            '1.49x named\'s time, J-bf2d), where the rows past say '
            'inline); outside the '
            'tile `inline`, not measured.  Inline, a whole warp\'s sums of '
            'a row past the contraction are branched around, a branch the '
            'warp takes alike; named computes them and selects zero.  The '
            'volume at o6 contracts 35 rows, five past them in its five '
            'blocks, and named lost there -- a GB200 1.02 to 1.04 of '
            'inline\'s time, a GH200 1.10 -- where it won from o8 on, 4 of '
            '88 rows past, 3 of 168, 2 of 288: on a GB200 0.87 to 0.93 of '
            'inline at o8 to o12 (0.78 to 0.92 with `matrix_issue` `elect` '
            'and `tile_tables` `constant`), the fluxes\' 0.79 to 0.93; on a '
            'GH200 0.93 at o8, 0.80 at o10, 1.00 at o12, the fluxes\' 0.89 '
            'to 1.00 (J6b, Horizon 115402, Vista 1186668).  `inline`: the '
            'sum written into the select, which nvcc compiles '
            'as a branch around it, every sum a region of its own and its '
            'FMAs one dependent chain.  `named`: the sum in a variable of its '
            'own ahead of the select, which nvcc compiles as an FSEL, the '
            'sums\' FMAs interleaved -- o8 for sm_100a with `matrix_issue` '
            '`elect` and `tile_tables` `constant`: the star bands\' block '
            'loop 357 instructions, 127 registers and no stack against 469, '
            '128 and 24 bytes.  The same numbers either way.')

declare('matrix_output',
        default='auto',
        env='TF_MATRIX_OUTPUT',
        parse=parse_matrix_output,
        doc='How a matrix step of the multi-element layout adds its D into '
            'the element\'s output (`plan.element_group`).  `auto`, the '
            'default: `red`, but on the high-order tile on tcgen05 '
            '(`matrix_tile` `high`) `bulk` where it keeps three quarters of '
            'the elements a reduction a cell takes (`element_group.'
            'tile_output`, `tile_plan`) -- as a GB200 measured the tile: at o6 '
            'bulk 3.06 ns an element, box 3.45 and red 4.67 (JD); at o8 bulk '
            'ahead of the box since the star sums no longer branch, 4.55 '
            'against 5.37 with the elected lane\'s copies of I and 3.83 against '
            '4.43 with every lane\'s and their odd stride (J7, Horizon 115998: '
            'the box\'s stores meet in the same banks, 7.9 times the ideal '
            'wavefronts, bulk\'s none), where the box had been ahead with the '
            'sums branching (6.61 against 7.00); at o10 bulk 13.28 and box '
            '13.33 at twelve elements against red 17.11 at fourteen; o12, five '
            'elements against fourteen, red.  '
            '`red`: a '
            'reduction a cell (`red.global.add`) through the pointer of the '
            'row\'s element, from the accumulators -- or, on tcgen05, from a '
            'stage of D in shared memory.  `bulk`: D staged in '
            'shared memory a column of the element\'s output at a time, the '
            'rows the step writes rounded out to sixteen bytes, and each '
            'column added into the output by a bulk reduction '
            '(`cp.reduce.async.bulk .add`, F32 and F64) that the element\'s '
            'warp issues, a lane a column, through its own pointer -- the '
            'output never read by the SM, one reduction a column instead of '
            'one a cell.  `box`: the same over the output\'s whole box, one '
            'reduction an element.  Either adds exactly +0.0 to what the '
            'step\'s windows leave out within its span -- a -0.0 there '
            'becomes +0.0 -- and is refused, with its reason, where two steps '
            'add into one output (their reductions would land in an order of '
            'their own), where the step assigns, and where the output\'s '
            'columns are not on sixteen bytes (`element_group.'
            'output_refusal`).')

declare('matrix_roles',
        default='off',
        env='TF_MATRIX_ROLES',
        parse=parse_matrix_roles,
        doc='The block of the multi-element layout\'s asynchronous tiling in '
            'roles of its warps (`pir.roles`), meeting on the rings alone.  '
            '`off`, the default: the element warps do everything, the '
            'block\'s first thread filling the operator ring and issuing.  '
            '`three`: the element warps stage their elements and compute A '
            'into the folded star\'s ring (`star`); a warp behind them fills '
            'the prepared operator ring by bulk copies (`operator`); a '
            'warpgroup behind that issues the products and writes D '
            '(`mma`), giving B\'s slots back as `matrix_ring_hold` says -- by '
            'default behind each block\'s products.  Where the section folds '
            'its star step into one asynchronous step that streams B '
            'prepared (`matrix_star` `engine`, `matrix_ring` `prepared`) on '
            'tcgen05 (sm_100a); elsewhere the plan says why not, and the '
            'kernel\'s comment (`element_group.roles_refusal`, '
            '`roles_notes`).  A demonstrator of the roles, not measured yet.')

declare('matrix_tile',
        default='off',
        env='TF_MATRIX_TILE',
        parse=parse_matrix_tile,
        doc='The high-order tile of the multi-element layout\'s asynchronous '
            'tiling (`element_group.TileRows`, `tile_refusal`).  `off`, the '
            'default: the tilings as before.  `high`: the section\'s one '
            'asynchronous step with its star step folded in and B streamed '
            'prepared (`matrix_star` `engine`, `matrix_ring` `prepared`, '
            'which it implies for that step), the group\'s rows dense on the '
            'engine\'s rows -- on wgmma (sm_90a) a tile of whole elements a '
            'consumer warpgroup, `matrix_consumers` of them sharing the '
            'operator ring, and producer warps staging the inputs and '
            'filling the ring; on tcgen05 (sm_100a) the three roles '
            '(`matrix_roles` `three`) at as many elements as tensor memory\'s '
            'lanes hold -- on the target\'s asynchronous engine whatever '
            '`matrix_engine` says.  Asked for, the tile wherever the section '
            'takes it, under `multi_element` `off`, `auto` and `force` alike; '
            'where it cannot, the plan says why, in the kernel\'s comment '
            '(`element_group.tile_notes`) where the layout takes the section '
            'otherwise: `off` builds per element, `auto` follows its table '
            '(`element_group.FORM_CHOICES`), `force` the fill rule.  `auto` '
            'takes the tile where its table names it, with the option off.  '
            'Measured on GH200 and GB200 at o6 to o12 against the '
            'per-element kernel: the volume 0.79 and 0.42 of its time at o6, '
            '0.48 and 0.29 at o8, 0.29 and 0.14 at o10, 0.12 and 0.10 at '
            'o12 (Vista 1169572 and 1173095, Horizon 107520 and 108215).')

declare('matrix_split',
        default='3xtf32',
        env='TF_MATRIX_SPLIT',
        parse=parse_matrix_split,
        doc='How the high-order tile (`matrix_tile` `high`, or a row of '
            '`element_group.FORM_CHOICES`) splits an F32 product for its '
            'asynchronous engine (`element_group.TileRows.split`).  '
            '`3xtf32`, the default: both operands in two TF32 halves, three '
            'products into one accumulator (`nvidia.TF32_PLAN`), a block of '
            'eight rows of K -- tcgen05 `kind::tf32`, wgmma m64nNk8.  '
            '`6xbf16`: both operands in three BF16 terms, each rounded to '
            'nearest even and the remainder carried, the six products above '
            'F32\'s rounding into one accumulator, largest first '
            '(`element_group.BF16X6_PLAN`), a block of sixteen rows of K -- '
            'tcgen05 `kind::f16`, wgmma m64nNk16 -- the terms held two to a '
            '32-bit word: 3xTF32\'s accuracy class (0.76 to 0.93 of its '
            'error from o6 by the tz2 model), not FFMA\'s (`plan.terms.'
            'ACCURACY`).  `6xbf16/2`: the same six products into two '
            'accumulators -- the five below the leading one over all of K, '
            'the leading (0,0) issued last into the other, which is drained '
            'into a total of its own (F32 rounded to nearest) every '
            '`matrix_split_restart` blocks of K and starts again: the '
            'better class restarted every block (the tz2 model: 0.49 and '
            '0.37 of FFMA\'s error at o6 and o8, and the least sign of the '
            'tile\'s plans), 3xTF32\'s restarted less often or never -- '
            'every two the faster at o8 on GB200 (`matrix_split_restart`).  '
            'On tcgen05 the '
            'leading accumulator beside D in tensor memory, drained by the '
            'epilogue warpgroup into the output\'s staging: o4 to o8 (past '
            'them D and it do not fit beside A, and the tile declines); on '
            'wgmma three sets of accumulators, the passes over N counting '
            'them.  `6xbf16/block`: the same six products into one '
            'accumulator that starts from nothing every block of K and is '
            'drained into its total every block, each product over every '
            'member of the chain before the next -- the five below the '
            'leading one first -- so that a block\'s small products add up '
            'at their own magnitude: 1.03x to 1.12x the error of `6xbf16/2` '
            'drained every block by the tz2 model, o6 to o12, but with more '
            'of a sign (`plan.terms.ACCURACY`), 3xTF32\'s class -- in '
            '6xBF16\'s one accumulator\'s tensor memory, so that tcgen05 '
            'takes it at o10 and o12 too; its restart is its own, 1 -- '
            '`matrix_split_restart` does not apply.  On tcgen05 a block\'s '
            'first product into a part of D writes it from nothing, and the '
            'epilogue warpgroup drains the columns the block wrote into the '
            'output\'s staging, D in two halves of N (`matrix_drain`).  '
            'tcgen05 alone, in its group loop: on wgmma the tile declines '
            'it.  `auto`: `3xtf32` until measured rows choose.  The '
            'other matrix paths -- the tilings without the tile, mma_sync -- '
            'keep 3xTF32, and the kernel\'s comment says so where this asks '
            'otherwise.  The old spellings `bf16x6`, `bf16x6/2` and '
            '`bf16x6/block` are refused, the error naming the new one '
            '(`MATRIX_SPLIT_RENAMED`).')

declare('matrix_split_restart',
        default='auto',
        env='TF_MATRIX_SPLIT_RESTART',
        parse=parse_matrix_split_restart,
        doc='The blocks of K `matrix_split=6xbf16/2`\'s leading accumulator '
            'lives before it is drained and starts again '
            '(`plan.terms.TermPlan.restart`): `auto` -- 1 -- or 0 (never, '
            'one accumulator over all of K, 3xTF32\'s class on NVIDIA) to 8.  '
            'The class of each the `plan.terms.ACCURACY` table states: '
            'better at 1, 3xTF32\'s elsewhere.  `auto` keeps 1, the more '
            'accurate and the least sign; 2 is the faster at o8 on GB200: '
            'the tile drained every block ran at 1.31x the 3xTF32 tile\'s '
            'time and every two blocks at 1.02x (J-bf2c, Horizon 133918), '
            'at 0.38 and 0.61 of the FFMA bar at physical magnitudes '
            '(J-bf2, Horizon 133806), its error\'s sign by the tz2 model at '
            'o8 -6.4e-8 against -2.6e-8 -- relaxed\'s.  `6xbf16/2` alone: '
            '`matrix_split=6xbf16/block` drains every block whatever this '
            'asks.')

declare('matrix_drain',
        default='auto',
        env='TF_MATRIX_DRAIN',
        parse=parse_matrix_drain,
        doc='How `matrix_split=6xbf16/block` on tcgen05 hands D to the '
            'epilogue warpgroup that drains it every block of K '
            '(`element_group.tile_drain`): `halves`, D\'s columns in two '
            'halves of N, each with an mbarrier pair of its own -- the '
            'epilogue drains a block\'s first half while the mma warp\'s '
            'products fill its second, and the next block\'s products fill '
            'the first half again while the epilogue drains the second; '
            '`whole`, one pair, D drained behind the block\'s last product.  '
            'Either takes the same columns.  `auto`: `halves`, until a GB200 '
            'measures them against each other.  No other split drains D.')

declare('matrix_spans',
        default='kept',
        env='TF_MATRIX_SPANS',
        parse=parse_matrix_spans,
        doc='What of B the high-order tile streams and multiplies a block of '
            'K (`matrix_tile` `high`, `element_group.tile_chunks`): `kept`, '
            'the default, each product\'s kept span -- its tiles of N from '
            'its first nonzero one to its last, in the engine\'s granules -- '
            'the block\'s first product whole, so that D starts fresh; '
            '`dense`, every product\'s whole width, as the tilings before '
            'the tile.')

declare('matrix_passes',
        default=0,
        env='TF_MATRIX_PASSES',
        parse=parse_matrix_passes,
        doc='The high-order tile\'s passes over N on wgmma (`matrix_tile` '
            '`high`, `element_group.TileRows.passes`): D a pass\'s rows of N '
            'at a time in the accumulators, every block of K\'s A computed '
            'again a pass and its products of the pass\'s rows -- the order '
            'D outer, where D whole does not fit the registers.  `auto`, the '
            'default: the fewest whose D a consumer thread holds in '
            '`TILE_ACCUMULATORS` registers (o12: two), and in `6xbf16` two at '
            'least past `BF16X6_TWO_PASS_ROWS` rows (o10: 29.50 ns an '
            'element against one pass\'s 36.21, J-bf2d, Vista 1219569); 1 to '
            '8 forced, for tests and sweeps.  tcgen05 keeps D whole in '
            'tensor memory, its products cut at an instruction\'s 256 '
            'columns.')

declare('tile_schedule',
        default='static',
        env='TF_TILE_SCHEDULE',
        parse=parse_tile_schedule,
        doc='How the high-order tile\'s blocks take their tiles '
            '(`matrix_tile` `high`, `element_group.TileRows.schedule`): '
            '`static`, the default, a grid of what the device holds, each '
            'block its tiles a grid apart; `clc`, cluster launch control -- a '
            'block a tile, and a block done with one cancels a block not yet '
            'started (`clusterlaunchcontrol.try_cancel`) and takes its tile, '
            'its input warp claiming the next while it stages the current one '
            'and handing the ids to every warp through a ring; `auto`, the '
            'same kernel, its launcher giving it a block a tile from two waves '
            'of the device on and the static grid below.  The hand-written '
            'kernels measured +7-8 % at o8 and +6-7.5 % at o12 on a GB200 '
            'from it, and losses below two waves.  Where the target has none '
            '(`Target.launch_control`: sm_100 on), static.')

declare('matrix_input_chunks',
        default=0,
        env='TF_MATRIX_INPUT_CHUNKS',
        parse=parse_matrix_input_chunks,
        doc='How the high-order tile stages I, the group operand its star '
            'step reads (`matrix_tile` `high`, `element_group.TileRows.'
            'chunk`).  `auto`, the default: on tcgen05 in chunks of '
            '`TILE_CHUNK` (32) rows of K where I has more, each chunk of every '
            'element a slot of a ring of its own (`TILE_CHUNK_SLOTS`), streamed '
            'in the order the blocks of K read them -- the input ring a trip\'s '
            'star matrices alone -- but whole where the last chunk would take '
            'less than a block of K and whole keeps the elements and the '
            'epilogue\'s form of I in chunks: o6 (35 rows, the last chunk\'s '
            '3), which a GB200 measured faster whole, 3.05 ns an element against '
            '4.30, where o8 (its last 20) is alike, 6.60 against 6.52 (J4b, '
            'Horizon 107380), and o10 asked for a reduction a cell (its last '
            '5), 16.10 against 17.04 (J3b) -- not o10\'s bulk reductions, '
            'whose I whole leaves no room for the staged D; on wgmma I whole '
            'where it keeps as many elements a trip as the chunks, in chunks '
            'where it keeps fewer (`element_group.tile_plan`): a GH200 '
            'measured I whole faster where it keeps them -- at o8, fourteen '
            'elements either way, 10.72 ns an element against the chunks\' '
            '11.92 at their odd stride (`matrix_input_stride` `auto`), 11.78 '
            'packed and 10.97 packed in the group loop (J7, J7c: Vista '
            '1187910, 1188323); o6 4.91 against 6.23 (Vista 1169572) -- and '
            'the chunks '
            'faster at o10 and o12, where I whole fits seven elements on one '
            'consumer warpgroup and the chunks fourteen on two: a second '
            'warpgroup issuing while the first waits on its products and B\'s '
            'bytes an element halved, for 168 registers a thread and a stack '
            'of 32 to 136 B -- at their odd stride the volume 23.49 and 58.28 '
            'against whole\'s 27.27 and 72.53, localFluxAll 43.63 and 129.06 '
            'against 50.31 and 165.12, packed 23.81, 59.58, 44.13 and 128.94 '
            '(J7, J7g: Vista 1187910, 1188205), and packed 0.90 to 0.98 of '
            'whole\'s time in the group loop (J7c).  Vista 1169572 had '
            'measured whole faster at o10 and o12 too, 34.77 against 44.40 '
            'and 73.01 against 76.57, on H5\'s tree, whose chunked plans '
            'spilled 396 and 204 bytes of stores a thread (ptxas); `whole`: '
            'I in the '
            'input ring\'s slot with them, a trip at a time; 8 to 128 rows (a '
            'multiple of 8, a block of K\'s) forced, for tests and sweeps.  '
            'The hand-written kernels stream I in chunks of 32 rows through '
            'two slots at every order.')

declare('matrix_bands',
        default=2,
        env='TF_MATRIX_BANDS',
        parse=parse_matrix_bands,
        doc='The star role\'s bands of the high-order tile on tcgen05 '
            '(`matrix_tile` `high`, `element_group.TileRows.bands`): four '
            'warps a band, each band covering tensor memory\'s 128 lanes and '
            'taking the blocks of A in turn, at most A\'s slots of tensor '
            'memory.  2, the default: fewer bands are fewer warps of more '
            'registers each -- at o8 128 registers a thread and 28 B spilled '
            'against three bands\' 96 and 288 B -- and a GB200 measured two '
            'bands faster than three at o6 and o8 (o8: 7.20 ns an element '
            'against 11.39; o6: 4.67 against 4.86).  1 to 4; a search '
            'parameter.')

declare('matrix_groups',
        default='auto',
        env='TF_MATRIX_GROUPS',
        parse=parse_matrix_groups,
        doc='How the high-order tile walks its groups -- its blocks of K, a '
            'chunk of B each (`matrix_tile` `high`, `multi_element.'
            '_wgmma_groups`): `auto`, the default, each group written out on '
            'wgmma and one loop on tcgen05 (`element_group.tile_groups`), as '
            'a GH200 and a GB200 measured them (262144 elements, ns an '
            'element: wgmma written out at o8 11.49 against the loop\'s 13.47, '
            'at o12 72.74 against 96.32 -- the loop\'s dispatch and its '
            'descriptors\' arithmetic a third to a half more instructions; '
            'tcgen05\'s loop at o8 11.39 against 13.33, at o6 4.86 against '
            '5.27).  `loop`: one loop over them, its body written once -- a '
            'block\'s A, its chunk, one fence and one dispatch on the block\'s '
            'width to the products at that immediate N, read off a table of '
            'the generated file -- so that the code does not grow with the '
            'groups (the hand-written kernels\' group engine); `unrolled`: '
            'each group written out.')

declare('matrix_issue',
        default='auto',
        env='TF_MATRIX_ISSUE',
        parse=parse_matrix_issue,
        doc='Which thread of the high-order tile\'s mma warp on tcgen05 '
            'issues the trip\'s products (`matrix_tile` `high`, '
            '`element_group.TileRows.issue`): `auto`, the default, `elect` '
            '-- a GB200 measured it with `tile_tables` `constant` 0.96, 0.98, '
            '1.02 and 0.95 of `thread`\'s time at o6 to o12 (J6b, Horizon '
            '115402, as J-bf0 had), and with the star sums named (`matrix_'
            'star_sums`) 0.98, 1.00, 0.91 and 0.85; `thread`, the '
            'warp\'s first lane, each wait, product and commit under its own '
            'predicate -- which ptxas cannot tell holds in one lane, so that '
            'it wraps every product in a loop over the lanes that might issue '
            'it (ELECT, R2UR.BROADCAST of its operands, BRA.U.ANY); `elect`: '
            'the lane `elect.sync` picks, the warp converged at the trip\'s '
            'head, and the trip\'s waits, products and commits in one branch '
            'that lane alone takes, as the hand-written kernels issue -- the '
            'products back to back from uniform registers.  o8 for sm_100a in '
            'the group loop: a block 248 instructions, 56 of them R2UR and 11 '
            'ELECT, under the first lane; 104 and 12 R2UR elected, its nine '
            'products ten instructions from the first to the last.  On wgmma, '
            'whose products are the warpgroup\'s, declined.')

declare('matrix_slots',
        default='round',
        env='TF_MATRIX_SLOTS',
        parse=parse_matrix_slots,
        doc='How the high-order tile on tcgen05 numbers the slots of B\'s '
            'ring (`matrix_tile` `high`, `element_group.TileRows.slots`): '
            '`round`, the default, B\'s chunks counted over the trips -- '
            'chunk `i` of trip `t` the ring\'s round `t C + i`, its slot that '
            'modulo the slots -- and the group loop\'s body once, each block\'s '
            'slots and parities from its index; `trip`, B\'s ring numbered by '
            'the trip as A\'s is -- block `j` takes slot `j % slots` of each '
            'every trip, a slot\'s parity from the trip and its rounds a trip '
            '-- and the group loop\'s body written out once a slot of the '
            'rings\' depth, the slots numbers in it, the bodies past the last '
            'block guarded.  On wgmma declined.')

declare('matrix_input_issue',
        default='auto',
        env='TF_MATRIX_INPUT_ISSUE',
        parse=parse_matrix_input_issue,
        doc='Which lane of the high-order tile\'s input warp issues the bulk '
            'copies of I (`matrix_tile` `high`, `element_group.TileRows.'
            'inputs`): `auto`, the default, on tcgen05 `lanes` where I streams '
            'in chunks -- which a GB200 measured ahead of the elected lane '
            'with the chunks at their odd stride (`matrix_input_stride`), '
            '4.43 ns an element against 5.25 at o8, 8.02 against 8.52 at o10, '
            '25.50 against 26.37 at o12 (J7, Horizon 115998; the elected '
            'lane with its pointers once a trip, `matrix_input_pointers` '
            '`trip`, 24.96 at o12, within what identical kernels moved there) '
            '-- and the elected lane where I is whole, which it measured '
            'faster than each element\'s lane (J5, Horizon 107520: I whole at '
            'o6 2.37 against 3.05; in chunks o6 3.14 against 4.29, o8 5.97 '
            'against 6.53, o10 12.15 against 13.49, o12 32.62 against 32.95); '
            'on wgmma the elected lane where I is whole, which a GH200 '
            'measured ahead of each element\'s lane on SeisSol\'s '
            'premultiplied fluxes, localFluxAll 4.8 % at o6 and 2.1 % at o8, '
            'neighboringFlux 9.3, 20.7 and 2.7 % at o4, o6 and o8, behind '
            'on localFluxAll at o4 alone, 2.5 %, where `auto` takes the '
            'slot form (Vista 1189236), and each element\'s lane where I '
            'streams in chunks, which it measured ahead with I in chunks of '
            '32 -- the elected lane\'s copies 1.088, 1.198 and 1.809 times '
            'its time at o8, o10 and o12, every lane\'s 1.002, 1.005 and '
            '1.038 (J7, Vista 1187910; `element_group.tile_input_issue`); '
            '`lane`, each element\'s lane '
            'its own, '
            'under its predicate -- the copy\'s addresses that lane\'s, which '
            'UBLKCP takes from uniform registers, so that ptxas wraps every '
            'copy in a loop over the lanes that might issue it (ELECT, '
            'R2UR.BROADCAST, BRA.U.ANY: 378 copies a trip at o8 with I in '
            'chunks, the input warp busy for nearly all of its samples and '
            'the star bands waiting a third of theirs for I\'s chunks, J4a\'s '
            'ncu); `elect`, the lane `elect.sync` picks, every element\'s '
            'copies under its predicate, the elements\' pointers loaded by '
            'each lane alike; `lanes`, I\'s chunks by every lane of the warp, '
            '16 bytes an asynchronous copy (cp.async, LDGSTS.E.BYPASS.128): '
            'an element\'s lanes each a share of its columns\' rows, its '
            'pointer loaded once a trip, each lane waiting for its own copies '
            'before the warp meets and its first lane hands the chunk over -- '
            'where I is whole, the engine\'s own issue, as `auto`\'s: the '
            'elected lane on both (on tcgen05 each element\'s lane\'s copies '
            'ran 1.34x its time at o6, J7, Horizon 115998).  On both '
            'engines: wgmma\'s producer copies I the same way.')

declare('matrix_input_stride',
        default='auto',
        env='TF_MATRIX_INPUT_STRIDE',
        parse=parse_matrix_input_stride,
        doc='How far apart the elements\' chunks of I lie in a slot of the '
            'high-order tile\'s ring of them (`matrix_input_chunks`, '
            '`element_group.TileRows.stride`): `auto`, the default, `odd` on '
            'both engines -- which a GB200 measured ahead of `packed` at every '
            'order, 0.978, 0.906 and 0.985 of its time at o8, o10 and o12 with '
            'the elected lane\'s copies, 0.926 at o8 with every lane\'s (J7, '
            'Horizon 115998), the star bands\' reads of the chunks at 1.02 '
            'times the ideal wavefronts against 1.78, and a GH200 0.987 and '
            '0.978 at o10 and o12 with I in chunks and 1.012 at o8, its '
            'consumers\' bank conflicts gone there too (1.23 to 1.01 times '
            'the ideal wavefronts), where wgmma\'s `auto` keeps I whole '
            '(Vista 1187910); `packed`, '
            'an element\'s rows of K times I\'s columns from the next -- 1152 '
            'bytes at o8, 32 rows of nine floats, a multiple of 128, so that '
            'the star bands\' 16-byte reads of a warp\'s four or five elements '
            'meet in the same banks (6.6 to 6.9 wavefronts a read on a GB200 '
            'against one or two, nvgap\'s ncu of Horizon 115107); `odd`, '
            'rounded up to an odd number of sixteen bytes, as the bulk '
            'outputs\' stride is -- 1168 bytes at o8, the elements\' reads on '
            'distinct banks.  Declined where I is whole.')

declare('matrix_input_pointers',
        default='round',
        env='TF_MATRIX_INPUT_POINTERS',
        parse=parse_matrix_input_pointers,
        doc='Where the elected lane\'s bulk copies of I\'s chunks take the '
            'elements\' pointers from (`matrix_input_issue` `elect`, '
            '`element_group.TileRows.pointers`): `round`, the default, each '
            'round of chunks loading every element\'s again, every lane '
            'alike -- its flag, the select of the group\'s first element for '
            'a masked one, its pointer: two dependent global loads an element '
            'a round; `trip`, each element\'s lane loading its own once a '
            'trip, at the trip\'s head, into a table of the group\'s in shared '
            'memory (8 bytes an element), which every round reads.  Declined '
            'where each element\'s lane issues its own copies (`lane`), whose '
            'pointer it holds, and where I is not in chunks.')

declare('matrix_input_ahead',
        default='off',
        env='TF_MATRIX_INPUT_AHEAD',
        parse=parse_matrix_input_ahead,
        doc='Whether the high-order tile\'s input warp (tcgen05) or producer '
            '(wgmma) reaches for the next trip\'s I a trip ahead (`matrix_tile` '
            '`high`, `element_group.TileRows.ahead`): `off`, the default, each '
            'trip\'s element pointers loaded and its I copied in that trip; '
            '`l2`, besides, each element\'s lane loading the next trip\'s '
            'element\'s pointer at the trip\'s head and asking L2 for its '
            'columns of I at the trip\'s end (`prefetch.global.L2`), so that '
            'the next trip\'s pointer loads and bulk copies find their lines '
            'nearer.  Declined where the tiles go by claims (`tile_schedule`), '
            'whose next tile no stride says.')

declare('matrix_handoffs',
        default='two',
        env='TF_MATRIX_HANDOFFS',
        parse=parse_matrix_handoffs,
        doc='How the high-order tile on tcgen05 hands a block\'s operands to '
            'its products (`matrix_tile` `high`, `element_group.TileRows.'
            'handoffs`): `two`, the default, A\'s ring and B\'s, a pair of '
            'mbarriers a slot each -- the issuing thread waits on both full '
            'sides and commits onto both empty ones a block; `one`, one ring '
            'for both, numbered by the trip (`matrix_slots` `trip`) and B\'s '
            'of A\'s slots: a slot\'s full barrier the star band\'s 128 threads '
            'and the operator warp\'s arrival with B\'s bytes, its empty one '
            'the products\' one commit, which both producers wait for -- a '
            'wait and a commit a block.  A hand-off cost the mmaser probe some '
            '400 cycles a slot on a GB200.  On wgmma declined.')

declare('matrix_wait',
        default='try',
        env='TF_MATRIX_WAIT',
        parse=parse_matrix_wait,
        doc='How the high-order tile\'s mma warp on tcgen05 waits for a slot '
            '(`matrix_tile` `high`, `element_group.TileRows.wait`): `try`, the '
            'default, `mbarrier.try_wait` again until the phase completes, as '
            'every wait of TensorForge\'s; `suspend`, `try_wait` with a '
            'suspend-time hint, as CUTLASS waits (0x989680 ns), the thread '
            'suspended until the phase completes or the hint\'s time passes '
            '(ptxas: NANOSLEEP.SYNCS); `test`, `mbarrier.test_wait` in a '
            'spin, never suspended.  On wgmma declined.')

declare('tile_tables',
        default='auto',
        env='TF_TILE_TABLES',
        parse=parse_tile_tables,
        doc='Where the high-order tile\'s group loop on tcgen05 reads its '
            'blocks\' first column of D and N from (`matrix_tile` `high`, '
            '`matrix_groups` `loop`, `element_group.TileRows.tables`): '
            '`auto`, the default, `constant` -- measured with `matrix_issue` '
            '`elect`, as that option says; `device`, tables of the generated '
            'file in global memory as every other, a load into a lane\'s registers each; '
            '`constant`, the tables in constant memory, a uniform load each '
            'that the products\' operands take from uniform registers: o8 '
            'for sm_100a, `matrix_issue` `elect`, a block 93 instructions and '
            '6 R2UR against 104 and 12.  On wgmma declined.')

declare('matrix_consumers',
        default=2,
        env='TF_MATRIX_CONSUMERS',
        parse=parse_matrix_consumers,
        doc='The consumer warpgroups of the high-order tile on wgmma '
            '(`matrix_tile` `high`), each its own tile of 64 rows of whole '
            'elements, the group their elements: 2, the default, as the '
            'hand-written kernels run them (one warpgroup alone reached 70 '
            'to 90 % of the TF32 rate on a GH200); 1 to 4.  The fill rule '
            'takes fewer where the group does not fit.')

declare('matrix_ring_rows',
        default=16,
        env='TF_MATRIX_RING_ROWS',
        parse=parse_matrix_ring_rows,
        doc='The rows of K a piece of the prepared operator ring holds of a '
            'product (`matrix_ring` `prepared`), both halves: a slot is a '
            'piece, `rows` x N x 2 floats.')

declare('mma_prefetch',
        default=None,
        env='TF_MMA_PREFETCH',
        parse=parse_optional_int,
        doc='Steps ahead the matrix path loads a pre-ordered operand\'s '
            'fragments (0: at the step that uses them).  None takes '
            '`primitives.nvidia.PREFETCH`.  A search parameter: the second step '
            'hides more of the load latency and costs about forty registers '
            '(`local_flux` b56: 149 against 190 on sm_100a), which is a block '
            'per SM -- only a measurement says which of the two wins.')

declare('mma_prefetch_across',
        default=True,
        env='TF_MMA_PREFETCH_ACROSS',
        doc='Whether the matrix path loads the next block of rows\' first '
            'fragments during the last steps of this one (`mma_prefetch` '
            'steps ahead over the whole contraction), or starts every block '
            'cold.  Across made `mmaos` 10 % faster on GB200 and the merged '
            '`mmaosm` 7 % slower -- same instructions, L1 hits 95.2 % against '
            '93.1 % -- so it is a question per kernel, not a constant.')

declare('mma_d_layout',
        default=False,
        env='TF_MMA_D_LAYOUT',
        parse=parse_bool,
        doc='Keep the matrix path\'s accumulator in the instruction\'s D '
            'layout across the products that add into one output in global '
            'memory: the output is read into that layout once, before the '
            'first of them, and written once, after the last, each lane at '
            'the rows and columns its fragment holds -- with no epilogue tile '
            '(`ctile`) and no rows in between (`compute.dchain`).  NVIDIA, '
            'one multiplication per warp; on AMD the stacked tiles of '
            '`amd_matrix_k4`, whose D layout is the register image, every '
            'column in them (`amd_matrix_k4_pad` is implied); on Intel under '
            '`sycl_dpas` the DPAS accumulator, the register image too '
            '(`intel_spmd`), but not where the kernel reads the output '
            'again.  A product it does not reach keeps its epilogue, and on '
            'AMD and Intel so does a product on its own '
            '(`MatrixPaths.D_CHAIN_SINGLES`).  On MI300A at sixteen lanes, '
            'against the stacked tiles padded and unchained: order 6 '
            '`volume` -10 % in double precision and in single, '
            '`localFluxAll` -18 % in single; `neighboringFlux`, one product '
            'into `Q`, was 9 to 30 % slower as a chain of one.  On PVC the '
            'chains were slower but in the order-6 volume (Max 1550, '
            'single precision, batch 262144, ns an element without and with '
            'the chains): order 6 volume 12.8 / 12.4, `localFluxAll` 17.6 / '
            '23.8; order 8 volume 32.9 / 68.2, `localFluxAll` 72.0 / 106.1.  '
            'IGC spills the chained builds more (order-8 `localFluxAll` '
            '31 424 bytes against 8 576), and their products add into one '
            'accumulator one after another where on their own they do not '
            'wait for each other.')

declare('mma_chunked_order',
        default=False,
        env='TF_MMA_CHUNKED_ORDER',
        parse=parse_bool,
        doc='Lay a prepared A operand out lane by lane per sixteen bytes '
            'rather than per tile: a lane\'s fragments of a tile in 16-byte '
            'chunks, the 32 lanes adjacent within each chunk.  A lane then '
            'reads a tile as several 16-byte accesses instead of one wide one, '
            'and every such access of a warp reads 512 adjacent bytes -- from '
            'shared memory without a bank conflict, from global memory in '
            'whole sectors.  Changes only the double-precision orders, whose '
            'eight fragments are 64 bytes a lane; a single-precision lane\'s '
            'fragments are one 16-byte chunk already.')

declare('mma_fragment_ld',
        default=False,
        env='TF_MMA_FRAGMENT_LD',
        parse=parse_bool,
        doc='With `tensor_cores`, give every temporary stored to shared memory '
            'the smallest leading dimension at or above its rows under which a '
            'B fragment of the matrix path is read without a bank conflict '
            '(`store.fragment_ld`): 60 for 56 rows, in either precision, '
            'where 56 is a two-way conflict on every read.  Not with '
            '`stage_row_bytes`, which pads the same dimension for wide '
            'accesses.')

declare('dense_copies',
        default='auto',
        env='TF_DENSE_COPIES',
        parse=parse_dense_copies,
        doc='Read a batch-constant operator the caller stores sparse, and '
            'whose numbers the description carries, from a dense copy in the '
            'generated file (`Residence.MODULE`) in the products that spread '
            'its rows over the lanes: under CUDA, and under oneAPI on Intel '
            '(`auto`, the default), on every target but the explicit vector '
            '(`on`), or nowhere, the operator read as it is stored '
            '(`off`).\n'
            'Stored sparse, a lane compares its row with every run of a '
            'column to find its entry, and reads it behind a branch near the '
            'ends of the storage (`Symbol.encode_values`).  The copy is laid '
            'out for its readers as an operator stored dense is '
            '(`pack_operands`, `prepare_operands`).  Not where a product '
            'gathers the few entries of a row from tables of its own '
            '(`ell_gather`), nor beside a multi-element form, which walks '
            'the operator\'s entries.  Nor, on Intel, in a kernel whose '
            'products find fewer than three runs in two columns of their '
            'operators (`Generator.COPY_RUNS`): a run is read without a branch '
            'there (`split_predicated_load`), and one a column costs what a '
            'column of the copy does.  Unasked it takes three runs a column '
            'there, and products that are half of the kernel\'s operations '
            '(`Generator.COPY_UNASKED`).\n'
            'The 37 kernels of SeisSol\'s nodal branch with a copy, '
            'faceDerivatives at orders 3 to 8 and the changes of basis, take '
            '0.82 of the time at 1024 elements on GB200, 0.76 at 4096 and '
            '0.72 from 32768 on, the most 1.05 (geometric means, Horizon '
            '156977).  On the Max 1550 it is 18 kernels unasked, toCanonical, '
            'and they take 0.44, 0.59, 0.65 and 0.66 of it at 1024, 8192, '
            '65536 and 262144 elements with IGC 2.42.6, the most 1.02, and '
            '0.49, 0.66, 0.70 and 0.71 with the driver\'s own compiler, the '
            'most 1.00 (SNG2 582501).  With `on` it is faceDerivatives from '
            'order 5 on as well, and it depends on the compiler: 0.74, 0.87, '
            '0.89 and 0.90 in the mean with 2.42.6 and 0.88, 0.97, 0.98 and '
            '0.98 with the driver\'s, but up to 1.46 and 2.22 (582718).  And '
            'the modal fluxes with eight simulations, 4 to 9 % of whose '
            'operations read a sparse operator so, take 0.73 to 1.70 '
            '(582615).')

declare('mma_operator_copies',
        default=None,
        env='TF_MMA_OPERATOR_COPIES',
        parse=parse_optional_bool,
        doc='Give each multiplication the matrix path may take that reads a '
            'batch-constant operator other operations read too a copy of it, '
            'laid out in its own fragment order and defined in the generated '
            'file (`Residence.MODULE`), where the description carries the '
            'numbers.  An order is the reader\'s window and fragment layout, '
            'so an operator with several readers is offered none and the '
            'matrix path stages it element by element (`_offer_order`): '
            'SeisSol\'s derivative reads each `kDivMT` five times.  The other '
            'readers keep the operator as it is passed.  On Intel the same for '
            'the SPMD lowering\'s DPAS (`sycl_dpas`), whose reader of an '
            'unordered operator splits every tile it reads and holds what it '
            'read for the next reader: None, the default, makes the copies '
            'there and nowhere else -- SeisSol\'s order-6 derivative in single '
            'precision ran 49.2 ns an element without them on the Max 1550 '
            'and 34.7 with them (IGC 2.41.5).')

declare('mma_presplit',
        default=False,
        env='TF_MMA_PRESPLIT',
        parse=parse_bool,
        doc='Store a batch-constant operand NVIDIA\'s TF32 path reads in '
            'fragment order as its two TF32 halves, so that no fragment is '
            'split after it is loaded.  Kept only where every reader of the '
            'operand is a matrix product.')

declare('mma_min_depth',
        default=None,
        env='TF_MMA_MIN_DEPTH',
        parse=parse_optional_int,
        doc='Contraction steps below which a product stays off NVIDIA\'s matrix '
            'path.  None takes `primitives.nvidia.MIN_DEPTH`, 16.  A search '
            'parameter and not a constant: the depth-9 star products of '
            'SeisSol\'s derivative are 44 % padding at k = 16, and yet o6 in '
            'double took 79.3 ns per element with them on the nest and 40.9 '
            'with them on DMMA (GH200) -- the nest spilled 2.8 kB, the matrix '
            'path 0.4 kB -- while the volume in either precision was 15 to 17 % '
            'slower with them on the matrix path.')

declare('row_packing',
        default='auto',
        env='TF_ROW_PACKING',
        parse=parse_str,
        doc='What a matrix product does with the rows an element brings that '
            'do not fill the instruction\'s tile: SeisSol\'s nine quantities '
            'on DPAS\'s eight rows or a per-element `mma.sync`\'s eight '
            'columns (`compute.rowpack`).  `fma`: the remainder on the vector '
            'units\' FMAs, over the operator values the tiles hold; `gather`: '
            'the remainders of several elements stacked into whole tiles '
            '(`row_packing_elements`, `row_packing_exchange`); `dense`: '
            'several elements\' rows on whole tiles; `pad`: a tile of its own, '
            'mostly zero; `transposed`: the elements on the instruction\'s '
            'wide side.  `auto`, the default: each target\'s own rule, which '
            'is what it did before this option -- the SPMD lowering\'s DPAS '
            '`fma` for up to two columns and `pad` above, the explicit '
            'vector\'s DPAS `pad`.  A packing the target does not lower '
            '(`MatrixPaths.row_caps`) stops generation and says which it '
            'has; today `fma` and `pad` under `sycl_dpas`, `pad` under the '
            'explicit vector, and on other targets only `auto`.')

declare('row_packing_elements',
        default=0,
        env='TF_ROW_PACKING_ELEMENTS',
        parse=parse_int,
        doc='Elements whose rows share tiles under `row_packing` `gather` or '
            '`dense`; 0, the default, the packing\'s own: for `gather` the '
            'tile height over its greatest common divisor with the remainder, '
            'eight elements\' ninth rows on DPAS (`rowpack.gather_elements`).')

declare('row_packing_exchange',
        default='auto',
        env='TF_ROW_PACKING_EXCHANGE',
        parse=parse_str,
        doc='How `row_packing` `gather` brings the elements\' remainders '
            'together: `shared`, through the block\'s shared memory among the '
            'multiplications of the elements a block holds; `item`, a work '
            'item of its own right after them, which needs the items in that '
            'order and a thread count coprime to the block (`coreGrid`); '
            '`auto`, the first the target has (`MatrixPaths.row_caps`).')

declare('matrix_columns',
        default=0,
        parse=parse_int,
        doc='Output columns one issue of the matrix instruction covers, where '
            'the target has entries of several widths for a product: CDNA\'s '
            'lane-batched F32 tiles, 4 and 16.  0 leaves it to the count of '
            'passes (`compute.ranking`), which takes the narrowest unless the '
            'columns fill the wider one as well; a width takes the entry of '
            'that width for every product it serves, and the count for the '
            'rest.  The count does not see what a narrow tile reads again: '
            'the lead operand once per block of columns, four times as often '
            'at 4 as at 16.  The static model on gfx942 puts the wide tile '
            '49 to 63 % ahead at order 8 of SeisSol\'s elastic kernels, where '
            'loads bind, and 55 to 98 % behind at order 4, where the '
            'arithmetic does -- a question per kernel (`generators.tuning`).')

declare('full_lane_tails',
        default=True,
        env='TF_FULL_LANE_TAILS',
        parse=parse_bool,
        doc='Whether the ragged end of a lead dimension computes on every '
            'lane, with only its memory accesses kept to the lanes that hold '
            'data.  Under ESIMD the guard `lead < 24` otherwise becomes a '
            '24-wide vector, and a 24-wide operation is issued as 16 + 8: '
            'local_flux on pvc, 11552 instructions against 6517 with the tail '
            'at 32, the ESIMD corpus 60568 against 50013.  Under SPMD it takes '
            'the branch around the tail block away: local_flux on sm_100 149 '
            'registers against 116, gfx942 and gfx1250 unchanged.  Only where '
            'the extra lanes are padding -- no lead origin shift, and the '
            'accumulator\'s register image exactly the loop\'s window, so that '
            'a slice of a larger image (theta) never has its neighboring rows '
            'overwritten.')

declare('closing_zeros',
        rule=lambda target: target.hw.vendor == 'nvidia',
        env='TF_CLOSING_ZEROS',
        parse=parse_bool,
        doc='Whether the last of the terms added onto an assignment stores '
            'the zeros the assignment owes past its box: of a column of 56 '
            'rows kept as 64 the last eight.  The terms hand their sum on in '
            'registers, and the first store then has nothing left that is '
            'read -- without, it writes the whole last round of the lanes, '
            'which the last store writes again.  Where it was measured, on '
            'NVIDIA.')

#: What `Options.register_tails` takes (`register_tails_mode`).
REGISTER_TAILS = ('select', 'auto', 'branch')


def register_tails_mode(value) -> str:
  """`Options.register_tails` as one of `REGISTER_TAILS`."""
  mode = str(value).strip().lower()
  if mode not in REGISTER_TAILS:
    raise ValueError(f'register_tails: expected one of {REGISTER_TAILS}, '
                     f'got {value!r}')
  return mode


def parse_register_tails(text: str) -> str:
  """`select`, `auto` or `branch` (`Options.register_tails`)."""
  return register_tails_mode(text)


declare('register_tails',
        default='auto',
        env='TF_REGISTER_TAILS',
        parse=parse_register_tails,
        doc='How a transfer into registers that reads its tensor\'s whole box '
            'along the lead keeps the lanes past the box\'s rows off memory, '
            'where those lanes are no rows of the tensor at all -- an '
            'unpadded column, 20 rows on 32 lanes.  `select` folds the lane '
            'guard into every load (`lane < 20 ? p[i] : 0`, '
            '`full_lane_tails`).  `branch` puts the loads under one branch on '
            'the lane, as a window of a padded column is read: the lanes past '
            'the rows keep the zeros the image is declared with.  `auto`, the '
            'default, on NVIDIA under SPMD, the branch where the box fits one '
            'slot of the lanes and the select elsewhere: SeisSol\'s order-4 '
            '`neighboringFlux[0]` with 16-byte columns took 17 to 30 more '
            'registers in the select form and a block an SM -- 1.18x on GB200, '
            '1.32x in double, 1.075x on GH200 -- where its 64-byte columns '
            'read the same rows as a window, in the branch; with it, 0.83 and '
            '0.75 of the select\'s time on GB200, 0.84 and 1.02 on GH200.  '
            'The explicit vector keeps the select, a branch being a narrower '
            'vector there.')

declare('lead_straddle',
        default=False,
        env='TF_LEAD_STRADDLE',
        parse=parse_bool,
        doc='With a lead dimension blocked wider than one element (a lead '
            'width of 2 or 4), the lane whose vector reaches past the end of a '
            'multiplication\'s rows computes the whole vector, as a full-lane '
            'tail does, instead of having its valid components peeled into '
            'scalar operations -- each a broadcast from the owning lane and a '
            'store guarded to it, at every step of every column.  Only where the '
            'accumulator is a register image of exactly the window, and every '
            'operand read along that dimension has storage for the rounded-up '
            'end, so that the extra component reads inside its own column and '
            'is never stored.  An experiment.')

declare('prefetch_data',
        default=False,
        env='TF_PREFETCH_DATA',
        parse=parse_bool,
        doc='Hint the next element\'s data where `enable_wrap_loads` would issue its '
            'transfer -- the tail of the loop body -- and leave the transfer '
            'where it is.\n'
            'The transfer itself moved costs a register image or a buffer '
            'that survives the back edge; a hint costs a pointer and a few '
            'messages, and changes no result.  One hint per cache span of '
            'each per-element source (`Target.prefetch_line_bytes`), for '
            '`PTR_BASED` and `STRIDED` operands; a batch-invariant one is '
            'already cached.  At `prefetch_level`.\n'
            'Off everywhere.  Under ESIMD, where one work-item per element '
            'leaves nothing else to cover the latency of the next one, it '
            'costs 6.6 % more instructions over the corpus, and measured on '
            'pvc it does not pay for them: the SeisSol elastic kernels (F32, '
            'batch 65536, the grid covering the batch in one round) ran 1.12x '
            '(order 4) and 1.03x (order 6) faster in geometric mean without '
            'the hints, single kernels up to 1.35x; nearly every fastest '
            'ESIMD configuration had it off.  The pointer hint at L1 '
            '(`enable_prefetch`, `prefetch_level=l1`) in its place was '
            'neutral, 0.99-1.03x.  Elsewhere never measured faster.')

declare('preload_register_share',
        default=0.0,
        env='TF_PRELOAD_REGISTER_SHARE',
        parse=float,
        doc='Under SPMD, the share of a lane\'s register file '
            '(`max_reg_per_thread`) that operand images staged in registers '
            'may take together; an operand that would push the images already '
            'resident past it is read in place instead.  0: no limit.  Under '
            'the explicit-SIMD lowering one work-item holds each image whole '
            'and the limit is the whole file per image, whatever this says.  '
            'chain_five_multiplies stages two 56 x 56 operators at 448 B a '
            'lane each: 256 VGPR and 428 B of scratch on gfx1150, 256 VGPR '
            'and 111 AGPR on gfx942.')

declare('lanes_per_mult',
        rule=lambda target: target.prefs.lanes_per_mult,
        env='TF_LANES',
        parse=parse_int,
        doc='Lanes one multiplication is spread over, instead of the deduced '
            'count.  0 keeps the deduction.  Only narrower counts are taken, '
            'and only powers of two, so that a warp still holds whole '
            'multiplications; the rows a lane covers grow to match, with the '
            'last ones padded.  A search parameter and not a default: on sm_120 '
            'eight lanes made `local_flux` 10 % faster and `chain_three` four '
            'times slower, because it spilled -- see `lanes.narrower`.  '
            'Except under Intel\'s SPMD lowering, where 16 is the default: a '
            'sub-group of 16 gives a lane twice the registers one of 32 does, '
            'and the SeisSol kernels spilled half as much and ran 0.76x '
            '(`Preferences.lanes_per_mult`).')

declare('lane_a_point',
        default=True,
        parse=parse_bool,
        doc='Give each row of a kernel of pointwise operations a lane of its '
            'own, and a wave the lanes of whatever elements come next '
            '(`lanes.a_lane_a_point`; CUDA and HIP).  At the vector unit\'s '
            'width the lanes past the last row of an element are idle, and '
            'where some hold a row more than others these wait.  Where one '
            'of them is a loop or a function of a dozen instructions, a '
            'division or an exponential; not where a lane reads what another '
            'one computes, nor where `lanes_per_mult` is given.')

declare('wave_uniform_rows',
        default=True,
        parse=parse_bool,
        doc='Read the row of the block once, as the wave\'s, where every '
            'multiplication is a whole number of waves, and the element '
            'pointers addressed from it as well (AMD; `Lexic.first_lane`).  '
            'The compiler cannot tell that `threadIdx.y` is the same on every '
            'lane of a wave, since it does not know the block; told, it keeps '
            'the element index, the flags read and the base of every load of '
            'an element on the scalar unit.  Static ISA over the 117 kernels of '
            'SeisSol elastic o4/o6/o8, viscoelastic o6 and poroelastic o4 in '
            'single precision: 11 % fewer instructions in the median on '
            'gfx1150, where 32 lanes are a wave, and 5 % with '
            '`lanes_per_mult=64` on gfx942.  Where several multiplications '
            'share a wave nothing changes.  A switch to compare against, '
            'pending hardware numbers.')

declare('restrict_batch_arrays',
        default=True,
        parse=parse_bool,
        doc='Promise in the kernel\'s prototype that nothing writes the arrays '
            'of pointers and the flags while the kernel runs, and that nothing '
            'else reaches them: `const` all the way down and `__restrict__` '
            '(CUDA and HIP; `KernelParam.promise`).  The interface means that '
            'already, and the launcher keeps its types.  On AMD a pointer or a '
            'flag word the whole wave reads is then a scalar load through the '
            'scalar cache, and a wait for it no longer queues behind the '
            'vector loads in flight.  Static ISA over the SeisSol kernels of '
            '`wave_uniform_rows`: 3 to 4 % fewer vector loads on gfx1150 and '
            'with `lanes_per_mult=64` on gfx942, and the instruction count '
            'within half a percent.  Off is the prototype the interface '
            'spells.')

declare('wave_group_traversal',
        default=False,
        parse=parse_bool,
        doc='Drive the multiplications that share a wave through the batch '
            'loop together, a wave of rows at a time, wherever several share '
            'one (`BatchLoop._gen_grouped_ir`).  Without it that happens only '
            'where the body needs it: where the whole wave issues an '
            'instruction at once, a matrix fragment product, or where the '
            'target cannot synchronize part of a wave.  A row whose element is '
            'past the end or held back by its flag then runs the body on its '
            'group\'s element and writes nothing, instead of leaving the loop '
            'or skipping the body, so a group whose rows are all held back '
            'still computes.  What it buys is one body: the loop per row '
            'issues the transfers for the next element in both arms of its '
            'flag test.  Static ISA from clang 18 over the SeisSol kernels of '
            '`wave_uniform_rows`: on gfx942, where most multiplications take '
            '32 or 16 of the wave\'s 64 lanes, the 46 kernels it groups have '
            '7 % fewer instructions in the median and 29 % fewer in sum -- '
            '`accumulateIntegrals` and `stateToTransport` 40 to 59 % fewer, '
            'their bodies being little more than the transfers -- and 10 of '
            'them up to 2.5 % more; on gfx1150 the 8 kernels of 16 lanes, 6 % and '
            '13 %.  One kernel takes every register: the VTK volume projection '
            'at order 8, 511 VGPRs and 255 AGPRs against 313 and 57, since '
            'with no flag test around its reads LLVM takes the 480 of its '
            'constant operator out of the loop.  What the option is worth at '
            'run time is not measured.  A section that follows another '
            'without a barrier starts rotated and stays per row.')

declare('wave_uniform_group_rows',
        default=False,
        parse=parse_bool,
        doc='Where the multiplications of one wave take their trips through '
            'the batch loop as a group, read the row of each as the wave\'s, '
            'and with it its flag word and its element pointers: one copy per '
            'multiplication, each a scalar the whole wave holds, and every '
            'lane picks its own (AMD; `pir.rows`, `tensorforge::pick`).  The '
            'loop counts on the scalar unit, a pointer and a flag word are '
            'scalar loads through the scalar cache, and a wait for them does '
            'not queue behind the vector loads in flight -- for G '
            'multiplications to a wave, G of each, picked with a '
            '`v_cndmask` per 32-bit word.  Only where the group is the wave '
            'and one element a trip: not for a block-wide group '
            '(`stage_members`) and not under `stack_elements`.  Static ISA '
            'from clang 18 for gfx942 over the SeisSol kernels of '
            '`wave_uniform_rows`, all of them grouped '
            '(`wave_group_traversal`): 10 % fewer vector loads, 951 of 9100, '
            'and 7 VGPRs fewer in the median, for 13 % more instructions in '
            'the median and 9 % more in sum, every kernel longer -- 7 % for '
            'the 71 whose matrix products group the wave anyway, 12 % at two '
            'multiplications to a wave and 95 % at four.  What the scalar '
            'loads are worth at run time is not measured.')

declare('lead_vectorize',
        default=False,
        env='TF_LEAD_VEC',
        doc='Vectorize the lead dimension.  Off by default, and not out of doubt '
            'about the mechanism: it changes the thread count of every kernel, and '
            'the only instrument that can say whether that was a good idea is a '
            'register and occupancy measurement on real hardware.  The host oracle '
            'checks that the numbers still come out right; it cannot check that '
            'they come out faster.  An operand whose first stored row lies '
            'inside a lane\'s vector is read from the start of that vector, so '
            'up to a width less one elements ahead of the operand -- in global '
            'memory ahead of the tensor the caller handed over.')

declare('lead_blocking',
        default=1,
        env='TF_LEAD_BLOCK',
        doc='Vectors per lane in the lead dimension.  1 keeps the arrangement the '
            'width alone produces; 2 is where the packed FMA starts paying for its '
            'own splat.  Separate from `lead_vectorize` because it is a *register* '
            'decision and the width is an instruction one -- they want separate '
            'measurements.')

declare('k_width',
        default=1,
        env='TF_K_WIDTH',
        doc='Reduction steps one body covers.  Independent of the lead width: it '
            'removes loads of the broadcast operand rather than instructions on '
            'the vectorized one, and it works with or without a lead width at all.')

declare('fma_interleave',
        rule=lambda target: target.prefs.fma_interleave,
        env='TF_FMA_INTERLEAVE',
        parse=parse_bool,
        doc='Write each step of the nest\'s accumulation as a statement of its '
            'own, where the nest puts it: the reduction outermost, every '
            'output a lane holds -- slot and column -- inside it, so that two '
            'FMAs in a row write different accumulators.  Off, the emitter '
            'folds an accumulator\'s single-use chain into one expression at '
            'its last use (`inline_pir_values`), and the text, and the IR the '
            'device compiler is handed, run the reduction innermost: one '
            'accumulator\'s FMAs back to back, each waiting for the one before '
            'it.  IGC keeps that order: on PVC 82 % of the accumulating `mad`s '
            'of `localFluxAll` at order 6 in double wait on the one right '
            'before them, and 0.3 % with this.  The same additions in the same '
            'order per accumulator, so the numbers do not change, and no '
            'register is added.  The products stay inlined into their '
            'accumulation, so a compiler that contracts only within one '
            'expression still forms the FMA.  Nothing changes where nothing '
            'is inlined (`inline_pir_values` off, or `pin_loads` pinning), '
            'nor for the matrix and DPP paths, which write their own order.  '
            'On by default under DPC++ on Intel (`Preferences.fma_interleave`).')

declare('fma_interleave_group',
        rule=lambda target: target.prefs.fma_interleave_group,
        env='TF_FMA_INTERLEAVE_GROUP',
        parse=parse_int,
        doc='Under `fma_interleave`, at most this many outputs a lane holds in '
            'flight: the reduction runs over a group of them to its end before '
            'the next group starts, so a group\'s partial sums are final '
            'before the next group\'s first step.  0 interleaves every output.  '
            'Where the groups are cut is `fma_interleave_cut`; a group is never '
            'smaller than one column, or one slot.  On PVC, in flight at once, '
            '`localFluxAll` at order 4 in double kept IGC\'s first attempt and '
            '17 KB of spill (2.5x the default\'s time); in groups, IGC '
            'compiles it again, as it does the default, without spill.  Eight '
            'by default under DPC++ on Intel '
            '(`Preferences.fma_interleave_group`).')

declare('fma_interleave_cut',
        default='auto',
        env='TF_FMA_INTERLEAVE_CUT',
        parse=parse_str,
        doc='Where `fma_interleave_group` cuts the outputs a lane holds: '
            '`columns`, a group every slot of some columns; `slots`, a group '
            'every column of some whole slots (at lead width 1); or `auto`, '
            'for each product: no cut where a lane holds at least '
            '`multilinear.AUTO_SLOT_CUT_FROM` slots of it, between columns '
            'below.  Between slots the first operand\'s values die with the '
            'group that reads them; between columns they are read once a '
            'group, or held across the groups where the compiler merges the '
            'reads, as IGC does.  The broadcast of the second operand\'s step, '
            'which a cut between slots repeats once a group, is under SPMD a '
            'register region IGC reads in place, not an instruction.  On the '
            'Max 1550 every output in flight was the fastest from four slots '
            '(order 6 and up), and groups of eight columns-wise below.')

declare('fma_partial_sums',
        default=1,
        env='TF_FMA_PARTIAL_SUMS',
        doc='Accumulate each output of the nest in this many partial sums, '
            'the steps of the reduction dealt to them in turn, and add them '
            'up behind the reduction.  For a lane that holds too few outputs '
            'for `fma_interleave` to hide an FMA\'s latency behind the '
            'others\'.  Each partial sum beyond the first is a register image '
            'as large as the accumulator, and the sum is reassociated: the '
            'result differs from the plain order by rounding.  Only a '
            'reduction written out whole (not one `k_roll` or `k_unroll_max` '
            'rolls, whose step is a run-time value), at `k_width` 1, and a '
            'sum; it implies `fma_interleave`, without which the compiler '
            'would get the partial chains one after the other again.  1 is '
            'off.')

declare('swizzle',
        default='decide',
        parse=parse_str,
        env='TF_SWIZZLE',
        doc='How a staged shared-memory window is permuted against bank '
            'conflicts.  `decide`, the default, builds the body with every '
            'window plain, reads the accesses it makes lane by lane, and '
            'builds it again with a permutation where one lowers the bank '
            'cycles by more than its own arithmetic costs (`pir.banks.propose`) '
            '-- which a window read the same in every lane, as the second '
            'operand of a product is, never does.  `volume` permutes every '
            'window whose volume admits it, as before the decision existed; '
            '`off` never permutes.  Tiles of the matrix paths keep the '
            'permutations they choose themselves.')

declare('stage_row_bytes',
        default=0,
        env='TF_STAGE_ROW_BYTES',
        doc='Pad the leading dimension of a staged shared-memory image up to a '
            'multiple of this many bytes.  0 copies the storage box as it is.\n'
            'The image is our own layout -- the tensor keeps its own in global '
            "memory -- so this costs shared memory, and the width of a copy "
            'into it from global memory: every access of that copy keeps a row '
            'whole, so rows of 9 floats are copied an element at a time.  What '
            'it buys is a row whose length a wide access divides: `k_width` 2 '
            "packs SeisSol's damage step only out of the buffers whose row is "
            'even, and every one of its 4216 refusals is a row of 125.  The pad '
            'is never read: a group that does not fit whole stays scalar.\n'
            'Under the explicit-vector lowering (ESIMD) only an image written '
            'out of registers is padded: a copy from global memory is a vector '
            'over the lanes from one address, which a longer row would split.')

declare('ir_debug',
        default='',
        env='TF_IR_DEBUG',
        codegen=False,
        doc='Diagnostics from the pseudo-IR.  Any non-empty value reports verifier '
            'findings and declined prefetches; a value containing `dump` also dumps '
            'each pass in the pipeline.')

declare('ir_verify',
        default='off',
        env='TF_IR_VERIFY',
        parse=parse_ir_verify,
        codegen=False,
        doc='Where a finding of the verifier (`pir.verify`) ends the '
            'generation: a barrier that some of its threads never reach, a '
            'copy that nobody waits for, a value outside of the braces that '
            'declare it, a claim about a value or an address that does not '
            'hold.  `ends` looks at every body as it is built and as it is '
            'emitted.  `passes` looks behind every pass as well, which names '
            'the one that broke the rule.  A build that is only tried is no '
            'exception (`pir.BrokenRule`).  The test suite runs under `ends`.')

declare('ir_stats',
        default=False,
        env='TF_IR_STATS',
        codegen=False,
        doc='Print node count and register pressure for every emitted body.')

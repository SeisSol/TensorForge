# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How a block's registers are split among its threads.

NVIDIA hands registers out a block at a time, and a warpgroup may give some
of its own back for another's to take (`setmaxnreg`).  Who keeps how many is
arithmetic: the plan of several elements asks it before a kernel is lowered
(`element_group.register_budgets`), and the roles of a block write the moves
it finds (`backend.pir.roles.emit_budgets`).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

#: Registers of the SM a block holds where one block is resident, which its
#: warpgroups share and `setmaxnreg` moves between them.
SM_REGISTERS = 65536

#: The most registers a thread holds at a kernel's entry (`__maxnreg__`),
#: and the most `setmaxnreg` raises a warpgroup's to.
ENTRY_REGISTERS = 255
MOST_REGISTERS = 256


def register_budgets(threads: Sequence[Tuple[str, int]],
                     keep: Mapping[str, int], *,
                     registers: int = SM_REGISTERS
                     ) -> Optional[Tuple[int, Dict[str, int]]]:
    """`(entry, budgets)`: the registers a thread holds at the kernel's
    entry -- every thread of the block alike, of the SM's `registers` --
    and from the moves on, by role: the roles in `keep` keep that many, and
    the others -- `threads` gives every role's threads -- share alike what
    those give up, a multiple of eight to `MOST_REGISTERS`.  None where
    nothing moves: no role keeps fewer than the entry, or the others would
    gain nothing.

    What the moves draw on is the block's own allocation, `entry` a thread
    of it, not the SM's: the pool is the block's and zero-sum, a role's
    `inc` waits until the others' `dec` gave the registers back, and
    forever past the pool."""
    if not keep:
        return None
    total = sum(t for _, t in threads)
    takers = [(name, t) for name, t in threads if name not in keep]
    if not total or not takers:
        return None
    entry = min(ENTRY_REGISTERS, registers // total // 8 * 8)
    given = sum(t * int(keep[name]) for name, t in threads if name in keep)
    gained = (entry * total - given) // sum(t for _, t in takers) // 8 * 8
    share = min(MOST_REGISTERS, gained)
    if (any(int(k) >= entry for k in keep.values()) or share <= entry
            or entry < 24):
        return None
    budgets = {name: int(keep[name]) for name, _ in threads if name in keep}
    budgets.update({name: share for name, _ in takers})
    return entry, budgets


__all__ = ['ENTRY_REGISTERS', 'MOST_REGISTERS', 'SM_REGISTERS',
           'register_budgets']

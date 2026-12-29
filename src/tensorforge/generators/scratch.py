# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a thread of the Max GPU holds of a kernel, and what follows from it:
the register file the kernel asks for (`Options.sycl_grf`), and whether its
repeated runs are merged (`Generator._merge_to_hold_less`).

Under DPC++'s SPMD lowering a thread runs a sub-group, sixteen lanes, in 128
general registers of 64 bytes, or in 256 where the kernel asks for them.  What
does not fit goes to the thread's scratch space, and IGC says how much only
when the kernel is compiled.  What decides it is known here: the bytes the
body holds live at its peak, over the lanes of a thread (`held`).
"""

from __future__ import annotations

from typing import Optional

from tensorforge.backend.pir.core import walk_stmts
from tensorforge.common.options import serves_pvc_table

#: The part of the small register file a thread may hold of a kernel that is
#: built for it.  The addresses of what the kernel reads and what IGC forms
#: between two numbers take the rest.  Of 123 SeisSol kernels of orders 3 to 6
#: that IGC would put into either file, the ones that hold more than this take
#: 0.87 of the time in the large one, and the others 1.03 (geometric means of
#: IGC 1.0.15468 and 2.42.6, SNG2 583458).  Between half of the small file and
#: this the two come out alike: 0.99 in the large one over 83 kernels, 0.76 to
#: 1.22 for one (IGC 2.42.6, SNG2 583776).
SMALL = 0.75

#: The bytes a thread holds of a kernel from which on it is built once more
#: with its repeated runs merged, to see what it would hold then.
LEAST = 12 * 1024

#: The share of them a thread holds at most of the merged kernel, for that one
#: to be the faster one, and the bytes.  Written out, SeisSol's `projectToDR`
#: and its viscoelastic `derivative` read everything ahead, once for every
#: trip.  Merged they take 0.44 of the time in the mean and 0.82 at worst with
#: IGC 2.42.6 (31 kernels, SNG2 583725 and 583726).  Above the share a merged
#: kernel takes up to 2.4 times as long, and with 62 KiB the order-5
#: `projectToDR` of eight simulations 1.09 times: that compiler makes the one
#: written out anew where it takes much scratch space (SNG2 583582, 583615).
MERGED = 0.6
MERGED_MOST = 56 * 1024

#: The scratch space a thread can have at all.  IGC refuses a kernel that
#: takes more, and one that may is merged with more than `MERGED_MOST` as well:
#: so the viscoelastic order-5 `projectToDR` in double precision with eight
#: simulations is built at all (SNG2 583828).  The `derivative` beside it holds
#: 396 KiB in either form and is not.
SCRATCH = 256 * 1024


def serves(target) -> bool:
    """Whether a thread of `target` is what this module counts: DPC++'s SPMD
    lowering of the Data Center GPU Max."""
    return serves_pvc_table(target)


def held(gen) -> int:
    """The bytes a thread holds at the peak of the bodies `gen` built."""
    from tensorforge.backend.instructions.abstract_instruction import (
        thread_bytes)
    return max((thread_bytes(gen._context, section.body, gen._num_threads)
                for section in gen._sections), default=0)


def merging_pays(first: int, merged: int) -> bool:
    """Whether a kernel of which a thread holds `first` bytes is to have its
    repeated runs merged, of which it holds `merged` then."""
    return (merged <= MERGED * first
            and (merged <= MERGED_MOST or first > SCRATCH))


def register_file(gen) -> Optional[str]:
    """The register file the kernel `gen` built asks for by itself
    (`Options.sycl_grf` `default`), or None for one the small file holds.

    With the large file half as many threads run at a time, and a kernel that
    does not fit the small one spills there.  Up to version 1.0.15468 IGC
    takes the small one by itself wherever the large one would not do either:
    `256` for that compiler, and where none is at hand to be asked
    (`intel_spmd.has_later_igc`).

    IGC 2.42 chooses well, and makes other code of a few kernels that are told
    the file than of the same ones where it chose that file itself, 1.17 times
    as slow at worst: `auto`, the leave to choose, which DPC++ gives of its own
    accord from 2025 on.  Not for a kernel that is addressed from the lanes'
    places (`pir.lane_bases`).  Of those it takes several for ones that fit
    the small file, and they are up to 1.16 times as slow there as without the
    pointers, in the large one 1.04 (SNG2 583507 and 583565)."""
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    if held(gen) <= SMALL * gen._context.target.hw.max_reg_per_thread:
        return None
    if intel_spmd.has_later_igc() and not _at_the_lanes_places(gen):
        return 'auto'
    return '256'


def _at_the_lanes_places(gen) -> bool:
    """Whether the bodies `gen` built hold pointers to the lanes' places."""
    return any(s.attr('lane_base') for section in gen._sections
               for s in walk_stmts(section.body))

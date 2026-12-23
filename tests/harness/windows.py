# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Windows of shared memory that a kernel reads and nothing in it writes.

A staged operand is a copy into its window and the loads from it.  A pass that
drops the copy leaves a kernel that compiles, keeps its shape and computes
with whatever the memory held.  The host oracle notices, as it runs the
kernel, but it runs CUDA source alone; for the other lowerings this answers
from the text, which all of them share the form of: a window is a pointer into
the block's allotment, and what writes it is an assignment or a call that is a
statement of its own.

Only that a write is there: not that it comes first, nor that it covers what
is read.  Those two are the oracle's and the device's to say.
"""

from __future__ import annotations

import re
from typing import List

#: `float *s0 = &localShrMem0[64];`, and ESIMD's `SlmPtr<float> s0 =
#: localShrMem0 + (64);`.
_WINDOW = re.compile(r"\b(\w+)\s*=\s*&?\s*(?:totalShrMem|localShrMem\d+)\b")

#: The allotment of a section is itself cut from the block's.
_ALLOTMENT = re.compile(r"localShrMem\d+")

#: Where a statement begins.
_START = r"(?:^|[;{)])\s*"


def _written(window: str) -> re.Pattern:
    """The window as what a statement writes: `s0[i] = v`, the same through a
    cast to a wider type, or the first argument of a call whose value nobody
    takes (`__pipeline_memcpy_async(&s0[i], ...)`, `slmStore(s0 + i, v)`)."""
    return re.compile(
        rf"{_START}(?:\*\s*\([^;]*?\*\s*\)\s*&\s*)?{window}\[[^;]*?\]"
        rf"\s*[+^|]?="
        rf"|{_START}[\w:]+(?:<[^;()]*>)?\(\s*(?:\([^;()]*\)\s*)?&?\s*{window}\b")


def unwritten(kernel: str) -> List[str]:
    """The windows `kernel` reads without a write to them anywhere in it."""
    code = [line for line in kernel.splitlines()
            if not line.lstrip().startswith("//")]
    names = {name for line in code for name in _WINDOW.findall(line)
             if not _ALLOTMENT.fullmatch(name)}
    found = []
    for name in sorted(names):
        mention = re.compile(rf"\b{name}\b")
        used = [line for line in code if mention.search(line)
                and name not in _WINDOW.findall(line)]
        written = _written(name)
        if used and not any(written.search(line) for line in used):
            found.append(name)
    return found

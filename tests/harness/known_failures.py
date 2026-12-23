# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The list of the failures that are known (`tests/known_failures.txt`).

A run is red for a new failure and for nothing else: `conftest.py` marks what
the list names as an expected failure, so that it is run, counted and does not
fail the run, and names at the end what of it passed.
"""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path
from typing import Dict

LIST = Path(__file__).resolve().parent.parent / "known_failures.txt"

#: The number in a device's id (`toolchain.Target`).  Which of a machine's
#: devices a kernel fails on says nothing of the kernel, and another machine
#: counts them in another way.
_NUMBER = re.compile(r"-dev\d+(?=[-\]])")


def read(path: Path = LIST) -> Dict[str, str]:
    """The listed ids, each with the reason it stands under.

    A reason begins in the first column and goes on over as many lines as it
    needs; the ids follow it, indented, one to a line, and a device in one
    stands for every one of its architecture.  Lines that begin with `#` are
    remarks.
    """
    known: Dict[str, str] = {}
    reason, open_ = "", False
    for number, line in enumerate(path.read_text().splitlines(), 1):
        text = line.strip()
        if not text or line.startswith("#"):
            continue
        if not line[0].isspace():
            reason, open_ = f"{reason} {text}" if open_ else text, True
            continue
        if not reason:
            raise ValueError(f"{path.name}:{number}: {text} has no reason")
        text = _NUMBER.sub("", text)
        if text in known:
            raise ValueError(f"{path.name}:{number}: {text} is listed twice")
        known[text], open_ = reason, False
    if open_:
        raise ValueError(f"{path.name}: no test stands under {reason!r}")
    return known


@functools.lru_cache(maxsize=None)
def _file(root: Path, name: str) -> str:
    return os.path.relpath((root / name).resolve(), LIST.parent)


def listed_id(nodeid: str, root: Path) -> str:
    """The id of a test as the list spells it: its file named from `tests/`,
    a device without its number.

    pytest names it from `root`, the directory of its settings: `tests/`
    itself, or the one above where a run is started there without an argument.
    """
    name, *rest = nodeid.split("::")
    return "::".join([_file(root, name), *(_NUMBER.sub("", r) for r in rest)])

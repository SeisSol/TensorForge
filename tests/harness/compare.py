# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How far the numbers a kernel leaves are from the ones it is to leave.

A comparison with a NaN is false whatever it asks: `abs(got - want) >
tolerance` takes one for a right number, and `max` keeps one that comes first
and passes over any other.  A test reads NaN where the kernel wrote nothing
(`memory.get(cell, nan)`), so that the kernel which writes nothing at all is
right then.  Here what is not a number is infinitely far from everything: a
distance can be compared, sorted and given to `max`.
"""
from __future__ import annotations

from math import inf
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np


def apart(got, want):
    """`|got - want|` of two numbers, or of two arrays cell by cell."""
    with np.errstate(invalid='ignore'):
        off = np.abs(np.subtract(got, want, dtype=float))
    off = np.where(np.isnan(off), inf, off)
    return off if off.ndim else float(off)


def relative(got: float, want: float) -> float:
    """`apart` over the larger of the two magnitudes."""
    off = apart(got, want)
    return off if off == inf else off / max(abs(got), abs(want), 1e-30)


def furthest(found: Iterable[Tuple[float, float]]) -> float:
    """The largest distance in `found`, pairs of what was computed and what is
    wanted, over the largest number wanted."""
    got, want = np.array(list(found), dtype=float).T
    off = float(apart(got, want).max())
    return off if off == inf else off / float(np.abs(want).max() or 1.0)


def normwise(got: Mapping[Tuple[str, int], float],
             want: Mapping[Tuple[str, int], float]) -> Dict[str, float]:
    """`furthest` of each output.  Both sides name a cell by the output's
    alias and a slot; every cell of `want` counts."""
    found: Dict[str, list] = {}
    for key, value in want.items():
        found.setdefault(key[0], []).append((got[key], value))
    return {alias: furthest(pairs) for alias, pairs in found.items()}

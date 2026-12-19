# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The slots a merged run turns its carried values through are occupied for
the whole loop -- every one of them, and on bytes of its own.

SeisSol's LSW friction kernel (one yateto kernel over the six time points of
a step, `fixtures/seissol/lswfriction.json.xz`) carries mu, the slip rates,
the slips and twelve sums of the imposed state from one time point to the
next, and `merge_variants` (its default, auto) rolled time points 1..4 into
a loop (`Generator._rotate_members`: two slots a value, swapped every trip).
Fourteen of those values are in-place recurrences, `x += term` onto the slot
the previous trip left and `y = x` into the other: the hole that reads the
previous trip's value is written too, so its table claimed its slots as
written only (`DeclareOperandTable._accesses`,
`GetElementPtr._member_accesses`), and the allocator counted no access a
binding states beyond its own window (`pir.allocate`).  The slot a trip
writes for the next then read as dead, and all fourteen second slots went
onto one offset: slip1 read slip2's value, and the imposed states each
other's -- slip1 and slip2 off by 1e4, every imposed state wrong, on the
host oracle, on a threaded host build and on a GB200 alike.

The same kernel computes its forced rupture by a ternary on the rise time,
`where(riseTime == 0, step, ramp)`, which `legalize` makes two guarded
operations a time point; merged, the loop ran both, and the ramp won
(`test_merged_guards.py`).  A run with a guarded operation is now written
out, the LSW kernel with it; the time points roll where the ternary is
resolved to the step -- riseTime 0, as the case's main datasets hold it --
and there the slots are checked.
"""

from __future__ import annotations

import contextlib
import io
import json
import lzma
import pathlib
import re
import warnings

import pytest

from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator
from tensorforge.generators.rolling import roll, unroll

# No hyphen: seissol_suite takes every `*-*.json.xz` there for a system's.
FIXTURE = (pathlib.Path(__file__).parent / 'fixtures' / 'seissol'
           / 'lswfriction.json.xz')

_WINDOW = re.compile(r'\b(s\d+)\s*=\s*(?:reinterpret_cast<\w+\*>\()?'
                     r'&localShrMem0\[(\d+)\]')
_TABLE = re.compile(r'\b(v\d+)Table\s*=\s*(\([^;]*);')


def _descrs():
    blob = json.loads(lzma.open(FIXTURE, 'rt').read())
    return DescriptionReader(None, {}).read(
        blob['descriptions']['lswFriction'])[0]


def _at_the_step(descrs):
    """The list with each hoisted ternary resolved to its first half, the
    step: the half under the condition kept unguarded, the other dropped."""
    out = []
    for d in descrs:
        if d.guarded():
            literal, = d.condition
            if literal.negated:
                continue
            d.condition = None
        out.append(d)
    return out


def _guards(descrs):
    return [tuple(g.key() for g in (d.condition or ())) for d in descrs]


@pytest.fixture(scope='module')
def kernel():
    descrs = _at_the_step(_descrs())
    assert not any(d.guarded() for d in descrs)
    generator = Generator(descrs, Context(
        arch='sm_100a', backend='cuda', fp_type=Datatype.F32,
        options=Options(multi_element='auto')))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        generator.generate()
    return generator.get_kernel()


def rotation_slots(source):
    """The shared windows the run's tables select among, by offset."""
    windows = {name: int(at) for name, at in _WINDOW.findall(source)}
    slots = set()
    for _, chain in _TABLE.findall(source):
        slots.update(s for s in re.findall(r'\b(s\d+)\b', chain)
                     if s in windows)
    return {s: windows[s] for s in slots}


def test_the_guards_are_the_forced_ruptures_ternary():
    """Six time points, each the two halves of one hoisted ternary."""
    guarded = [d for d in _descrs() if d.guarded()]
    assert len(guarded) == 12
    assert sorted(lit.negated for d in guarded for lit in d.condition) == \
        [False] * 6 + [True] * 6


def test_over_its_guarded_ternary_every_guard_stays_where_it_was():
    """Rolled with nothing weighed, then unrolled: the list's guards, each on
    its operation."""
    descrs = _descrs()
    assert _guards(unroll(roll(descrs))) == _guards(descrs)


@pytest.mark.slow
def test_resolved_to_the_step_the_time_points_are_rolled(kernel):
    assert rotation_slots(kernel)


@pytest.mark.slow
def test_no_two_rotation_slots_share_an_offset(kernel):
    slots = rotation_slots(kernel)
    by_offset = {}
    for name, at in slots.items():
        by_offset.setdefault(at, []).append(name)
    shared = {at: sorted(names) for at, names in by_offset.items()
              if len(names) > 1}
    assert not shared, shared

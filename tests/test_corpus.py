# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Every case generates on every backend, and the same code every time.

A case that a backend refuses is skipped by whatever reads its code, so the
refusals are listed here: a case that stops generating -- or one that starts
-- is as interesting as one whose code is wrong, and dropping it silently is
how a suite ends up green while it covers less than it did.
"""

from __future__ import annotations

import re

import pytest

from harness import corpus

#: What a backend refuses, `(case, backend)`, and what it says.
REFUSED = {
    ("barrier_two_gemms_16x16", "acpp"): "a grid barrier was requested, and "
                                         "this target has none",
    ("barrier_two_gemms_16x16", "oneapi"): "a grid barrier was requested, "
                                           "and this target has none",
    ("barrier_two_gemms_16x16", "esimd"): "a grid barrier was requested, and "
                                          "this target has none",
    ("elementwise_expm1_16x16", "esimd"): "EXPM1 has no ESIMD intrinsic",
    ("elementwise_log1p_16x16", "esimd"): "LOG1P has no ESIMD intrinsic",
    ("mma_wide_f32", "hip"): "128 lanes spans 2 waves of 64",
}


@pytest.mark.parametrize("backend", [b for b, _ in corpus.BACKENDS])
def test_a_case_generates_or_is_refused_as_listed(any_case, backend, sources):
    said = REFUSED.get((any_case.NAME, backend))
    source = sources(any_case, backend)
    if said is None:
        assert not source.refused
    else:
        assert re.search(said, source.refused), source.refused or 'generates'


def test_every_refusal_is_of_a_case():
    from conftest import _discover_cases          # same directory as this file
    names = {case.NAME for case in _discover_cases()}
    assert {case for case, _ in REFUSED} <= names


def test_generation_is_deterministic(any_case, sources):
    """Two generations agree, byte for byte.

    Not free: an iteration over a ``set`` of IR nodes can silently reorder the
    placement of barriers.  The first is of whichever process of the run asked
    for the case first, so that the salt of its hashes is often another.
    """
    backend, arch = corpus.BACKENDS[0]
    first = sources(any_case, backend)
    second = corpus.source(any_case, backend, arch)
    assert first == second, (
        f"{any_case.NAME}: two generations differ -- the generator is not "
        f"deterministic, and nothing said about its code holds for the next")

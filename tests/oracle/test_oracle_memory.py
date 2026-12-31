# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the host oracle still holds once a run is over.

A worker of the suite hands it thousands of kernels, one after the other, and
ends when the last of them is through: what a run leaves behind stays until
then.  A few thousand lanes with their values are hundreds of megabytes, and
so is what was read of a hundred thousand statements.
"""

from __future__ import annotations

import gc

import pytest

from tensorforge.reference import kernel_eval as ke


def _kernel(value: str) -> str:
    """Lanes that ask each other for `value`, an expression in the `v` of the
    lane that is asked: lane 3 of the row for its own, and by a masked merge
    the other half of the quad."""
    return '\n'.join([
        '__global__ void kernel(const float * m0, float * m1) {',
        'float v = m0[threadIdx.x];',
        f'm1[threadIdx.x] = tensorforge::movdpp16<3>({value});',
        'm1[64 + threadIdx.x] = '
        f'tensorforge::dppUpdate<78, 15, 15, false>({value}, v);',
        '}'])


def _run(value: str) -> list:
    mem = ke.evaluate_wave(_kernel(value), 64, globals_only=True,
                           preset={'m0': [float(l) for l in range(64)]})
    return [mem['m1', slot] for slot in range(128)]


#: Expressions, and what they come to.
VALUES = {'v + 1.0f': lambda v: v + 1.0, '2.0f * v': lambda v: 2.0 * v,
          'v - 3.0f': lambda v: v - 3.0}


@pytest.mark.parametrize('kept', [0, 1 << 40])
def test_what_was_read_of_the_texts_is_dropped_whole_or_not_at_all(
        monkeypatch, kept):
    """A statement once translated names the texts other lanes evaluate by
    numbers, and those are given out anew behind a drop: what outlived it
    would name another kernel's text."""
    monkeypatch.setattr(ke, 'KEPT', kept)
    for _ in range(2):
        for value, of in VALUES.items():
            assert _run(value) == (
                [of(l // 16 * 16 + 3.0) for l in range(64)]
                + [of(float(l ^ 2)) for l in range(64)]), value
    held = [ke._PLAIN, ke._WAVE_TEXTS, ke._WAVE_KEYS]
    assert all(held) if kept else not any(held)
    assert bool(ke._compiled.cache_info().currsize) is bool(kept)


def test_a_declaration_without_a_value_is_read_once_and_zero_in_every_trip():
    """The oracle gives a variable nobody set a zero, whichever lane or trip
    comes to it, and takes its declaration apart for the first of them."""
    given = [1.0 + lane for lane in range(32)]
    mem = ke.evaluate_wave('\n'.join([
        '__global__ void kernel(const float * m0, float * m1) {',
        'for (int32_t trip = 0; trip < 3; ++trip) {',
        'float unset;',
        'unset += m0[threadIdx.x];',
        'm1[trip * 32 + threadIdx.x] = unset;',
        '}',
        '}']), 32, globals_only=True, preset={'m0': given})
    assert [mem['m1', slot] for slot in range(96)] == given * 3
    assert ke._PLAIN['float unset'] == ('unset', None, None, False)


def test_an_array_begins_with_the_numbers_of_its_list():
    """What the list leaves out is a zero, and an empty one is all zeros."""
    mem = ke.evaluate_wave('\n'.join([
        '__global__ void kernel(const float * m0, float * m1) {',
        'float r0[4] = {-INFINITY, 2.0f, (1.0f - 3.0f)};',
        'float r1[2]{};',
        'for (int32_t k = 0; k < 4; ++k) {',
        'm1[4 * threadIdx.x + k] = r0[k];',
        '}',
        'm1[8 + threadIdx.x] = r1[threadIdx.x];',
        '}']), 2, globals_only=True)
    assert [mem['m1', slot] for slot in range(10)] == [
        float('-inf'), 2.0, -2.0, 0.0] * 2 + [0.0] * 2


def test_a_run_leaves_no_lane_behind():
    """What a lane names holds the lane, and the lane its names.  Nobody asks
    for them any more behind the run, but only the collector would find that
    out, which looks at old objects seldom."""
    def lanes():
        return sum(isinstance(x, ke.Interp) for x in gc.get_objects())

    gc.collect()
    gc.disable()
    try:
        before = lanes()
        _run('v + 1.0f')
        ke.evaluate(_kernel('v').replace('tensorforge::movdpp16<3>(v)', 'v')
                    .replace('tensorforge::dppUpdate<78, 15, 15, false>(v, v)',
                             'v'))
        assert lanes() == before
    finally:
        gc.enable()

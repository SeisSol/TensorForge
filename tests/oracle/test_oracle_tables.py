# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The host oracle on a table of the generated file: a lane reads inside of
it, or the run ends.

A table is numbers the file defines ahead of the kernel; what lies in front of
its first and behind its last is not the kernel's.  A lane that reads there
and uses nothing of it leaves the right numbers behind, so that no comparison
sees it, and Python would count an index below 0 from the end of the table.
"""

from __future__ import annotations

import pytest

from tensorforge.reference import kernel_eval as ke

TABLE = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def _run(value: str, first: int = 0, space: str = '__device__') -> list:
    """What `value`, an expression in `at`, the address of number `first` of
    the table, is for each of four lanes."""
    numbers = ', '.join(f'{x}f' for x in TABLE)
    memory = ke.evaluate_wave('\n'.join([
        f'{space} const float tf_op_x[8] = {{{numbers}}};',
        '__global__ void kernel(float * m0) {',
        f'const float * const at = &tf_op_x[{first}];',
        f'm0[threadIdx.x] = {value};',
        '}']), 4, globals_only=True)
    return [memory['m0', lane] for lane in range(4)]


@pytest.mark.parametrize('space', ['__device__', '__constant__'])
def test_a_lane_reads_from_an_address_on_and_ahead_of_it(space):
    assert _run('at[threadIdx.x + 4]', space=space) == [5.0, 6.0, 7.0, 8.0]
    assert _run('at[threadIdx.x + 1]', 3, space) == [5.0, 6.0, 7.0, 8.0]
    assert _run('at[threadIdx.x - 3]', 3, space) == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize('value,first,number', [
    ('at[threadIdx.x - 1]', 0, -1), ('at[threadIdx.x + 5]', 0, 8),
    ('at[threadIdx.x - 4]', 3, -4), ('at[threadIdx.x + 2]', 3, 5),
    # of lanes that use nothing of it
    ('0.0f * at[threadIdx.x - 2]', 0, -2)])
def test_no_lane_reads_outside_of_a_table(value, first, number):
    with pytest.raises(ke.Abort, match=f'reads number {number} of a table'):
        _run(value, first)


def test_a_lane_that_is_held_off_reads_nothing():
    assert _run('threadIdx.x > 0 ? at[threadIdx.x - 1] : 0.0f') == [
        0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize('declared,right', [
    ('', False), ('const float * const m1 = tf_op_x;', True),
    ('// const float * const m1 = tf_op_x;', False),
    ('if (m1 == nullptr) {}', False)])
def test_no_numbers_of_an_operand_that_is_not_declared(declared, right):
    """No compiler takes such a text, whatever the operand would hold."""
    text = '\n'.join([
        '__device__ const float tf_op_x[2] = {1.0f, 2.0f};',
        '__global__ void kernel(float * m0) {', declared,
        'm0[threadIdx.x] = m1[threadIdx.x];', '}'])
    if right:
        memory = ke.evaluate_wave(text, 2, globals_only=True)
        assert [memory['m0', lane] for lane in range(2)] == [1.0, 2.0]
        return
    with pytest.raises(ke.Abort, match='m1: the kernel neither takes nor'):
        ke.evaluate_wave(text, 2, globals_only=True)


_USED = 'm0[threadIdx.x] = v1_a;'
_DECLARED = 'float v1_a = 2.0f;'


@pytest.mark.parametrize('lines,right', [
    ([_DECLARED, '{', _USED, '}'], True),
    (['{', _DECLARED, _USED, '}'], True),
    (['{', _DECLARED, '}', _USED], False),
    (['{', _DECLARED, '}', '{', _USED, '}'], False),
    (['if (threadIdx.x < 2) {', _DECLARED, _USED, '}', 'else {', _USED, '}'],
     False),
    (['for (int v1_a = 2; v1_a < 3; ++v1_a) {', _USED, '}'], True),
    (['for (int v1_a = 2; v1_a < 3; ++v1_a) {', '}', _USED], False)])
def test_a_value_is_used_inside_the_braces_that_declare_it(lines, right):
    """A lane keeps every name that it has met, so that the numbers do not
    show it: no compiler takes such a text."""
    text = '\n'.join(['__global__ void kernel(float * m0) {', *lines, '}'])
    if right:
        memory = ke.evaluate_wave(text, 2, globals_only=True)
        assert [memory['m0', lane] for lane in range(2)] == [2.0, 2.0]
        return
    with pytest.raises(ke.Abort, match='v1_a: used outside of the braces'):
        ke.evaluate_wave(text, 2, globals_only=True)


def test_a_body_without_a_head_names_its_operands_itself():
    """As the tests of a pass write one."""
    memory = ke.evaluate_wave('void k() {\n  m0[threadIdx.x] = m1[3];\n}', 2,
                              seed=5, globals_only=True)
    assert ([memory['m0', lane] for lane in range(2)]
            == [ke.Slot(5).read('m1', 3)] * 2)


def test_an_address_is_one_of_the_table_s_or_the_one_behind_it():
    assert _run('at[threadIdx.x - 4]', 8) == [5.0, 6.0, 7.0, 8.0]
    with pytest.raises(ke.Abort, match='address 9 of a table'):
        _run('at[-1]', 9)

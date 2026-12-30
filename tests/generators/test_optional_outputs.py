# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Outputs that an element may leave out, by a null pointer to them
(`generators.optional_outputs`).

Checked: what stands under the condition that an element has a place for it,
and what every element computes; what is refused, by name; and on the host
oracle the numbers against NumPy, over elements that leave out all, some or
none, whose null pointers nothing goes through.  CPU only."""

from __future__ import annotations

import pytest

from harness.subject import Subject
from small_lists import N, Operations
from tensorforge.common.basic_types import (Addressing, Datatype,
                                            indexed_pointer)
from tensorforge.common.exceptions import GenerationError
from tensorforge.generators import optional_outputs
from tensorforge.generators.legalize import legalize
from tensorforge.plan.descriptions import PlaceLiteral
from tensorforge.reference import kernel_eval

#: A target of every kind, by the options that build for it.
TARGETS = {'cuda': dict(arch='sm_90'),
           'hip': dict(arch='gfx942'),
           'sycl': dict(arch='pvc', backend='oneapi')}


@pytest.fixture(params=sorted(TARGETS))
def build(request):
    return dict(TARGETS[request.param], multi_element='off')


def _places(descrs):
    return [[literal.tensor.tensor.alias for literal in d.condition or ()
             if isinstance(literal, PlaceLiteral)] for d in descrs]


def test_what_nothing_reads_is_computed_where_there_is_a_place_for_it(build):
    ops = Operations(optional='D')
    ops.product('C', 'A', 'B')
    ops.product('D', 'B', 'A')
    assert _places(legalize(ops.descriptions)) == [[], ['D']]
    assert not ops.wrong(**build)


def test_an_output_that_is_read_is_computed_by_every_element(build):
    ops = Operations(optional='D')
    ops.product('D', 'A', 'B')
    ops.product('C', 'D', 'A')
    descrs = legalize(ops.descriptions)
    assert _places(descrs) == [[], ['D'], []]
    assert descrs[0].writes().tensor is descrs[2].reads()[0].tensor
    assert descrs[0].writes().tensor.is_tmp
    assert not ops.wrong(**build)


def test_a_sum_onto_one_adds_where_there_is_a_place_for_it(build):
    ops = Operations(optional='D')
    ops.product('D', 'A', 'B', add=True)
    ops.product('D', 'B', 'A', add=True)
    assert _places(legalize(ops.descriptions)) == [['D'], ['D']]
    assert not ops.wrong(**build)


def test_each_output_by_a_pointer_of_its_own(build):
    ops = Operations(optional='D E F')
    ops.product('D', 'A', 'B')
    ops.product('E', 'D', 'B')
    ops.product('F', 'E', 'B')
    ops.product('C', 'F', 'B', add=True)
    assert not ops.wrong(**build)


def test_beside_a_condition(build):
    ops = Operations(flags='c', optional='D')
    ops.product('D', 'A', 'B', when='c')
    ops.product('C', 'B', 'A', when='!c')
    assert not ops.wrong(**build)


def test_what_is_added_behind_the_last_read_is_stored_too(build):
    """The copy to the output stands behind the last write, which is for the
    output alone."""
    ops = Operations(optional='D')
    ops.product('D', 'A', 'B')
    ops.product('C', 'D', 'A')
    ops.product('D', 'B', 'A', add=True)
    assert _places(legalize(ops.descriptions)) == [[], [], ['D'], ['D']]
    assert not ops.wrong(**build)


def test_a_slice_of_one_that_nothing_reads(build):
    ops = Operations(optional='D', shapes={'D': (N + 3, N)})
    ops.product('D', 'A', 'B', at=(2, 0, N, N), add=True)
    assert _places(legalize(ops.descriptions)) == [['D']]
    assert not ops.wrong(**build)


def test_what_is_computed_for_one_alone_is_left_out_with_it(build):
    """A temporary, and what that is computed from.  The value that `U` had
    before is another one, which every element has a use for."""
    ops = Operations(optional='D', temporaries='U V')
    ops.product('U', 'A', 'B')
    ops.product('C', 'A', 'U')
    ops.product('U', 'B', 'A')
    ops.product('U', 'A', 'A', add=True)
    ops.product('V', 'U', 'B')
    ops.product('D', 'A', 'V')
    assert _places(legalize(ops.descriptions)) == [[], [], *[['D']] * 4]
    assert not ops.wrong(**build)


def test_what_two_are_made_of_every_element_computes(build):
    ops = Operations(optional='D E', temporaries='U V')
    ops.product('U', 'A', 'B')
    ops.product('V', 'B', 'A')
    ops.product('D', 'U', 'A')
    ops.product('E', 'U', 'V')
    assert _places(legalize(ops.descriptions)) == [[], ['E'], ['D'], ['E']]
    assert not ops.wrong(**build)


def test_one_value_of_a_temporary_after_the_other(build):
    """Each is computed for its own readers."""
    ops = Operations(optional='D E', temporaries='U')
    ops.product('U', 'A', 'B')
    ops.product('D', 'U', 'A')
    ops.product('U', 'B', 'A')
    ops.product('E', 'U', 'B')
    assert _places(legalize(ops.descriptions)) == [['D'], ['D'], ['E'], ['E']]
    assert not ops.wrong(**build)


@pytest.mark.parametrize('second', [dict(at=(0, 0, N - 2, N)),
                                    dict(when='c')],
                         ids=['a slice', 'a condition'])
def test_a_value_that_two_operations_make(build, second):
    """What the second leaves of the first `D` is made of as well."""
    ops = Operations(flags='c', optional='D', temporaries='U')
    ops.product('U', 'A', 'B')
    ops.product('U', 'B', 'A', **second)
    ops.product('D', 'A', 'U')
    assert _places(legalize(ops.descriptions)) == [['D']] * 3
    assert not ops.wrong(**build)


def test_a_condition_that_the_kernel_computes(build):
    """It is asked for beside the place, by every element."""
    ops = Operations(flags='c', optional='D', temporaries='c',
                     shapes={'x': (), 'y': ()})
    ops.decide('c', 'x', 'y')
    ops.product('D', 'A', 'B', when='c')
    ops.product('C', 'B', 'A')
    assert _places(legalize(ops.descriptions)) == [[], ['D'], []]
    assert not ops.wrong(**build)


def test_an_input_of_one_alone_is_not_read(build, monkeypatch):
    """Whoever leaves the output out may have no such input: its pointer
    leads nowhere, and what reads it for every element is told so."""
    ops = Operations(optional='D', temporaries='U')
    ops.product('C', 'A', 'B')
    ops.product('U', 'Q', 'B')
    ops.product('D', 'U', 'A')
    for name in 'BQ':
        ops.tensors[name].addressing = Addressing.PTR_BASED
    subject = Subject(ops.descriptions, Datatype.F64, batch=7)
    assert [*subject.unneeded] == ['Q']
    assert (subject.unneeded['Q'] == subject.absent['D']).all()
    options = {'backend': 'hip' if build['arch'] == 'gfx942' else 'cuda',
               **build}
    verdict = subject.on_host(subject.build(**options))
    assert verdict.right, verdict
    monkeypatch.setattr(optional_outputs, '_with_their_temporaries',
                        lambda descrs: descrs)
    with pytest.raises(kernel_eval.Abort, match='nothing is to need it'):
        subject.on_host(subject.build(**options))


def test_the_pointers_of_a_cell(build):
    """Which of a cell's pointers is null: the one of the output's slot."""
    ops = Operations(optional='D')
    ops.product('D', 'A', 'B')
    ops.product('C', 'D', 'A')
    ops.tensors['D'].addressing = indexed_pointer(slots=3, slot=1)
    subject = Subject(ops.descriptions, Datatype.F64, batch=7)
    assert subject.absent['D'].sum() == 3
    options = {'backend': 'hip' if build['arch'] == 'gfx942' else 'cuda',
               **build}
    verdict = subject.on_host(subject.build(**options))
    assert verdict.right, verdict


def test_a_kernel_says_what_may_be_left_out(build):
    ops = Operations(optional='D')
    ops.product('C', 'A', 'B')
    ops.product('D', 'B', 'C')
    options = {'backend': 'hip' if build['arch'] == 'gfx942' else 'cuda',
               **build}
    said = ops.build(**options).kernel_info()['operands']
    assert {row['alias'] for row in said if row.get('optional')} == {'D'}
    assert all('optional' not in row for row in said if row['alias'] != 'D')


def test_stated_once(build):
    """The frontend rewrites a list, and the generator does it again."""
    ops = Operations(optional='D E')
    ops.product('D', 'A', 'B')
    ops.product('E', 'D', 'B')
    once = legalize(ops.descriptions)
    twice = legalize(once)
    assert _places(twice) == _places(once) == [[], ['D'], ['E']]


# -- what is refused -------------------------------------------------------- #

def _added(ops):
    ops.product('D', 'A', 'B', add=True)


def _in_part(ops):
    ops.product('D', 'A', 'B', at=(0, 0, N, N - 2), rows=N)


def _under_a_condition(ops):
    ops.product('D', 'A', 'B', when='c')


@pytest.mark.parametrize('first', [
    None, _added, _in_part, _under_a_condition],
    ids=['nothing', 'a sum', 'a slice', 'a condition'])
def test_what_it_held_before_is_not_read(first):
    """There may be nothing."""
    ops = Operations(flags='c', optional='D')
    if first is not None:
        first(ops)
    ops.product('C', 'D', 'A')
    ops.product('D', 'A', 'B')
    number = len(ops.descriptions) - 2
    with pytest.raises(GenerationError, match=(
            f'D: an element may leave it out, and operation {number} reads '
            f'it before the kernel has written all of it')):
        legalize(ops.descriptions)


@pytest.mark.parametrize('what,why', [
    (dict(addressing=Addressing.STRIDED), 'reached by .* addressing'),
    (dict(is_tmp=True), 'a temporary of the kernel')],
    ids=['strided', 'a temporary'])
def test_only_what_a_pointer_reaches_can_be_left_out(what, why):
    ops = Operations(optional='D')
    ops.product('D', 'A', 'B')
    for name, value in what.items():
        setattr(ops.tensors['D'], name, value)
    with pytest.raises(GenerationError, match=(
            f'D: an element leaves an output out by a null pointer to it, '
            f'and this one is {why}')):
        legalize(ops.descriptions)

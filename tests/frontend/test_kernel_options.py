# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a kernel asks for in its build, and no other one does.

The best form of a kernel can be the wrong one for its neighbor, and
`TF_OPTIONS` speaks of all that a run builds.  From interface version 10 on
the description carries the options of its own kernel, by name, and a kernel is
built with them as if they had been set for a run of it alone.  A variable that
is set goes before: it is there to see every kernel built one way.
"""

from __future__ import annotations

import copy
import json

import pytest

from harness import places
from harness.subject import Subject
from tensorforge.common.basic_types import Datatype
from tensorforge.common.options import of_a_kernel
from tensorforge.frontend.yateto import DescriptionReader, YatetoFrontend

RECORDED = places.TESTS / 'fixtures' / 'kernels' / 'contract_then_reduce.json'

#: What a kernel here states: a number and a switch, neither the default.
OWN = {'k_roll': 8, 'enable_wrap_loads': False}


class _Arch:
    name = 'sm_86'
    backend = 'cuda'
    typename = 'double'
    alignment = 64


class _Cache(dict):
    def addRoutine(self, name, writer):
        self[name] = writer


@pytest.fixture(autouse=True)
def _nothing_is_set(monkeypatch):
    for variable in ('TF_OPTIONS', 'TF_K_ROLL'):
        monkeypatch.delenv(variable, raising=False)
    yield
    YatetoFrontend._unclaimed = None


def stating(options=None, version=10):
    """The recorded kernel as a yateto of `version` hands it over."""
    recorded = json.loads(RECORDED.read_text())['descriptions']
    out = copy.deepcopy(next(iter(recorded.values())))
    out['version'] = version
    for tensor in out['tensors']:
        tensor['flags']['optional'] = False
        tensor['binding'] = (dict(stride=None, offset=0, slots=1, slot=0)
                             if tensor['addressing'] else None)
    if options is not None:
        out['options'] = options
    return out


def _built(options):
    """The kernel's name and its text, as yateto has them made."""
    frontend = YatetoFrontend(_Arch(), {})
    frontend.add_kernel(stating(options))
    cache = _Cache()
    frontend.generate(lambda text: None, cache)
    (name, writer), = cache.items()
    return name, writer._generator.get_kernel()


def test_a_kernel_is_built_with_the_options_it_states(monkeypatch):
    """As if they had been set for a run of this kernel alone."""
    stated = _built(OWN)
    assert stated != _built({})
    monkeypatch.setenv('TF_OPTIONS', 'k_roll=8,enable_wrap_loads=0')
    assert _built({}) == stated


@pytest.mark.parametrize('variable, value', [('TF_OPTIONS', 'k_roll=4'),
                                             ('TF_K_ROLL', '4')])
def test_what_is_set_for_the_run_goes_before(monkeypatch, variable, value):
    """An option that is not set there stays the kernel's own."""
    expected = _built({**OWN, 'k_roll': 4})
    assert expected != _built(OWN)
    monkeypatch.setenv(variable, value)
    assert _built(OWN) == expected != _built({})


@pytest.mark.parametrize('value', [False, 0, '0', 'off'])
def test_a_value_is_read_as_the_variable_reads_it(value):
    assert of_a_kernel({'enable_wrap_loads': value}).asked() == {
        'enable_wrap_loads': False}


@pytest.mark.parametrize('options, why', [
    ({'k_rol': 8}, "unknown option.s. ..k_rol.."),
    ({'enable_wrap_loads': 'perhaps'}, "a kernel's own enable_wrap_loads"),
    (['k_roll'], 'as a mapping of names to values')],
    ids=['a name', 'a value', 'a list'])
def test_what_is_no_option_is_refused(options, why):
    with pytest.raises(ValueError, match=why):
        DescriptionReader(None, {}).read(stating(options))


@pytest.mark.parametrize('version, options, why', [
    (9, {}, 'version 9 has no options of a kernel'),
    (10, None, 'version 10 states what a kernel asks for')])
def test_they_come_with_a_version_of_their_own(version, options, why):
    """An older reader that passed over them would build another kernel, and
    a description that forgot them would have it built by default."""
    with pytest.raises(NotImplementedError, match=why):
        DescriptionReader(None, {}).read(stating(options, version))


def test_a_test_builds_a_kernel_with_its_own_options_too():
    """And with the test's before them."""
    subject = Subject(stating(OWN), Datatype.F64, 3)

    def asked(**options):
        return subject.generator(
            'sm_86', 'cuda', **options)._context.get_asked_options().asked()
    assert asked() == OWN
    assert asked(k_roll=4) == {**OWN, 'k_roll': 4}

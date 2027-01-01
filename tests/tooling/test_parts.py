# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A module that became a package: each of its parts builds on those before it
and on none behind, and the package hands on what they define.  A test that
sets a name of `plan.element_group` sets it in every part that has it
(`harness.element_group`)."""

from __future__ import annotations

import ast
import pkgutil
from importlib import import_module
from pathlib import Path

import pytest

from harness.element_group import PARTS, every
from tensorforge.plan import element_group as eg
from tensorforge.plan.element_group import (engines, model, planning,
                                            tile)

#: The packages, each with its parts in the order its docstring has them.
PACKAGES = {
    'tensorforge.plan.element_group': (
        'model', 'engines', 'rowpart', 'turned', 'order', 'sums', 'reading',
        'alike', 'lanes', 'measured', 'series', 'slots', 'tile', 'planning'),
    'tensorforge.backend.instructions.compute.multi_element': (
        'access', 'roles', 'rings', 'operators', 'steps', 'star', 'wgmma',
        'tcgen05', 'lanes', 'rowpart', 'turns', 'slots', 'section'),
}


@pytest.mark.parametrize('name', PACKAGES)
def test_the_parts_are_those_the_package_names(name):
    package, parts = import_module(name), PACKAGES[name]
    assert sorted(parts) == sorted(
        part.name for part in pkgutil.iter_modules(package.__path__))
    listed = package.__doc__.split(
        'The parts, each building on those before it')[1]
    said = [listed.index(f'`{part}`') for part in parts]
    assert said == sorted(said)


@pytest.mark.parametrize('name,part', [
    (name, part) for name, parts in PACKAGES.items() for part in parts])
def test_a_part_reads_none_behind_it(name, part):
    """At the top and inside its functions alike.  What nothing but an
    annotation names (`TYPE_CHECKING`) it does not read."""
    parts = PACKAGES[name]
    source = Path(import_module(f'{name}.{part}').__file__).read_text()
    tree = ast.parse(source)
    named = {id(node) for block in tree.body if isinstance(block, ast.If)
             and ast.unparse(block.test) == 'TYPE_CHECKING'
             for node in block.body}
    read = {node.module for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and id(node) not in named
            and node.module.startswith(name)}
    assert read <= {f'{name}.{ahead}' for ahead in parts[:parts.index(part)]}


@pytest.mark.parametrize('name', PACKAGES)
def test_the_package_hands_on_what_its_parts_define(name):
    package = import_module(name)
    parts = [import_module(f'{name}.{part}') for part in PACKAGES[name]]
    assert len(set(package.__all__)) == len(package.__all__)
    for handed in package.__all__:
        assert not handed.startswith('_')
        assert any(vars(part).get(handed) is getattr(package, handed)
                   for part in parts), handed


def test_a_name_means_one_thing_in_all_parts():
    """`every` sets it in each of them."""
    for name in {name for part in PARTS for name in vars(part)}:
        held = [vars(part)[name] for part in PARTS if name in vars(part)]
        assert name.startswith('__') or all(
            value is held[0] for value in held), name


def test_a_name_is_set_in_every_part_that_has_it():
    held = [part for part in PARTS if hasattr(part, 'TCGEN05_ROWS')]
    assert {eg, engines, tile} <= set(held) and model not in held
    before = engines.TCGEN05_ROWS
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(every, 'TCGEN05_ROWS', 7)
        assert all(part.TCGEN05_ROWS == 7 for part in held)
    assert all(part.TCGEN05_ROWS == before for part in held)
    # What the package keeps to itself is read there as well.
    assert not hasattr(eg, '_states') and every._states is planning._states
    for asked in (lambda: every.NOTHING, lambda: setattr(every, 'NOTHING', 1)):
        with pytest.raises(AttributeError, match='no part of'):
            asked()

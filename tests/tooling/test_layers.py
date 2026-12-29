# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which package reads which.  A module reads its own package and those below
it, at its top and inside its functions alike: what is decided about a kernel
can so be read, and tested, without what writes it, and what two packages both
need has a place below them."""

from __future__ import annotations

import ast
from pathlib import Path

import tensorforge

SOURCE = Path(tensorforge.__file__).parent

#: The packages and modules of `tensorforge`, each above those it may read.
LAYERS = ('version', 'common', 'toolchain', 'plan', 'analysis', 'backend',
          'reference', 'generators', 'functions', 'interface', 'frontend',
          'interop')

#: What is read against that order.  How a statement is written in CUDA, HIP
#: and SYCL, and what a target can do, lie in `common` and use the backend's
#: writer and primitives.
AGAINST = {
    ('common.context', 'backend.instructions.abstract_instruction'),
    ('common.context', 'backend.instructions.compute.primitives.intel_spmd'),
    ('common.context', 'backend.instructions.compute.primitives.nvidia'),
    ('common.helper', 'backend.symbol'),
    ('common.target', 'backend.atomics'),
    ('common.target', 'backend.instructions.compute.primitives.amd.select'),
    ('common.target', 'backend.placement'),
    ('common.vm.lexic.cuda_lexic', 'backend.pir.engines'),
    ('common.vm.lexic.cuda_lexic', 'backend.writer'),
    ('common.vm.lexic.hip_lexic', 'backend.atomics'),
    ('common.vm.lexic.hip_lexic', 'backend.pir.engines'),
    ('common.vm.lexic.sycl_lexic', 'backend.pir.core'),
    ('common.vm.lexic.sycl_lexic', 'backend.writer'),
}


def _modules(source):
    """The modules below `source`, each with its path from there."""
    for path in sorted(source.rglob('*.py')):
        parts = path.relative_to(source).with_suffix('').parts
        if parts != ('__init__',):
            yield parts, ast.parse(path.read_text())


def _named(source, parts, name):
    """Module `name` of the package `parts`, or the package where `name` is
    no module but something it defines."""
    at = source.joinpath(*parts, name)
    return (*parts, name) if (
        at.is_dir() or at.with_suffix('.py').is_file()) else parts


def _reads(source, parts, tree):
    """What the module `parts` imports of the package it is in."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            named = [name.name.split('.') for name in node.names]
            yield from (tuple(rest) for first, *rest in named
                        if first == 'tensorforge' and rest)
        elif isinstance(node, ast.ImportFrom):
            asked = node.module.split('.') if node.module else []
            if node.level:
                base = (*parts[:len(parts) - node.level], *asked)
            elif asked[0] == 'tensorforge':
                base = tuple(asked[1:])
            else:
                continue
            yield from (_named(source, base, name.name)
                        for name in node.names)


def _against(source):
    """The imports of `source` that go up, as `(module, module it reads)`."""
    return {('.'.join(parts), '.'.join(read))
            for parts, tree in _modules(source)
            for read in _reads(source, parts, tree)
            if read and LAYERS.index(read[0]) > LAYERS.index(parts[0])}


def test_every_package_has_its_place():
    assert sorted({parts[0] for parts, _ in _modules(SOURCE)}) \
        == sorted(LAYERS)


def test_a_module_reads_none_of_a_package_above():
    """Neither one more than `AGAINST` has, nor one less: what is mended
    leaves the list."""
    assert _against(SOURCE) == AGAINST


def test_every_way_of_importing_is_read(tmp_path):
    for path, text in {
            'plan/one.py': 'import tensorforge.backend.writer\n',
            'plan/two.py': 'def f():\n    from ..backend import writer\n',
            'plan/part/three.py': 'from ...backend.writer import Writer\n',
            'plan/part/four.py': 'from . import three\n'
                                 'from tensorforge.common import context\n',
            'plan/five.py': 'from tensorforge.backend import (\n'
                            '    ast, writer as w)\n',
            'backend/writer.py': 'from tensorforge.plan import one\n',
            'common/context.py': 'from .. import plan\nimport ast\n'}.items():
        at = tmp_path / path
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_text(text)
    assert _against(tmp_path) == {
        ('plan.one', 'backend.writer'), ('plan.two', 'backend.writer'),
        ('plan.part.three', 'backend.writer'), ('plan.five', 'backend'),
        ('plan.five', 'backend.writer'), ('common.context', 'plan')}

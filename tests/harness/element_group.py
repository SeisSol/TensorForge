# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`generators.element_group` as one namespace.

It is a package: a name that one part defines is imported by those that read
it, so setting it where it is defined changes nothing for them.
`monkeypatch.setattr(every, 'ELEMENTS', ...)` sets a name in every part
that has it, and puts all of them back.  Reading one gives the part's own,
the names that the package does not hand on included."""

from __future__ import annotations

import importlib
import pkgutil

from tensorforge.generators import element_group

#: The package and its parts.
PARTS = (element_group, *(
    importlib.import_module(f'{element_group.__name__}.{part.name}')
    for part in pkgutil.iter_modules(element_group.__path__)))


class _Every:
    #: No dictionary of its own: `monkeypatch` would look there for the value
    #: to put back.
    __slots__ = ()

    def __getattr__(self, name):
        for part in PARTS:
            if name in vars(part):
                return vars(part)[name]
        raise AttributeError(f'no part of `element_group` has a `{name}`')

    def __setattr__(self, name, value):
        held = [part for part in PARTS if name in vars(part)]
        if not held:
            raise AttributeError(f'no part of `element_group` has a `{name}`')
        for part in held:
            setattr(part, name, value)


every = _Every()

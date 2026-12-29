# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The mutations `tools/mutation_check.py` makes: beside every guard the
defects it is there for.

A group of them is what pytest is asked to run and a list of defects, each
with the edit that makes it (`edits`) in one of the sources (`files`).  It
stands in the module named like the folder of its tests, that of the first
where they are in several, or in one whose name begins so: `pir_memory` has
groups of `tests/pir`.  Every module here that has a table `GROUPS` is read;
a name is one group's (`tests/tooling/test_tools.py` asks for both).
"""

import importlib
import pkgutil

#: Name -> (what pytest runs, [(the defect, its edit), ...]).
GROUPS = {}
for _module in pkgutil.iter_modules(__path__, __name__ + '.'):
    GROUPS.update(getattr(importlib.import_module(_module.name), 'GROUPS', {}))

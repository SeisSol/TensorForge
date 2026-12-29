# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where what the tests read lies.  A test module asks here and not from its
own file, which may stand in any folder."""

from pathlib import Path

#: `tests/`, with the cases, the fixtures and the data.
TESTS = Path(__file__).resolve().parents[1]

#: The repository, with the sources and the tools.
ROOT = TESTS.parent

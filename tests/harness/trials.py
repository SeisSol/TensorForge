# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The builds of a search over configurations, made once for its tests.

A test of `tuning.lanes_rule` or `lanes.search` stands in for the compiler,
which says of the candidates what the test is about, and looks at what the
search makes of it.  The candidates are the same from one test to the next, a
kernel at its few widths, and generating them is nearly all the time such a
test takes.
"""

from __future__ import annotations

import pickle

from tensorforge.generators.generator import Generator

#: The one that builds, as a test may put a `Trials` in its place.
_build = Generator.trial


class Trials:
    """`Generator.trial` that hands out again what it built before: the same
    descriptions for the same target and options at the same lanes.  Nobody
    may change a build it gets here, and a test that compares two builds of
    one configuration has to make them itself."""

    def __init__(self):
        self._built = {}

    def __call__(self, descrs, context, lanes=None) -> Generator:
        key = pickle.dumps((descrs, context.target.hw.model,
                            context.target.backend, context.fp_type,
                            context.get_asked_options().asked(),
                            context.get_user_options(), lanes))
        if key not in self._built:
            self._built[key] = _build(descrs, context, lanes)
        return self._built[key]

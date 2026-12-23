# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The judge the SYCL kernels are held to (`sycl_oracle`), judged itself."""
from __future__ import annotations

from math import inf, nan

import pytest

from sycl_oracle import furthest


@pytest.mark.parametrize('found, off', [
    ([(1.0, 1.0), (3.0, 2.0)], 0.5),
    ([(0.25, 0.0)], 0.25),
    ([(nan, 1.0), (2.0, 2.0)], inf),
    ([(1.0, 1.0), (nan, 2.0)], inf),
    ([(1.0, 1.0), (inf, 2.0)], inf)])
def test_what_is_no_number_is_no_right_one(found, off):
    """A lane that reads what nobody wrote gives NaN here, and the first lane
    is the one that is right most often."""
    assert furthest(found) == off

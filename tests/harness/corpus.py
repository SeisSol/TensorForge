# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the generator writes for a case today, for the checks that read it.

Several tests look at the code of every case: the host's compiler reads it,
the names it calls are held to the headers, a commit of copies to its wait.
Generating it is most of their work, so a kernel is written once in a run,
into a directory that the processes of the run share, by whoever asks for it
first.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from . import UNSUPPORTED
from .runner import _generate

#: The targets a check of the code looks at.  These are not devices, so the
#: list need not follow the machine the tests run on.
BACKENDS = (("cuda", "sm_86"), ("hip", "gfx90a"), ("acpp", "pvc"),
            ("oneapi", "pvc"), ("esimd", "pvc"))

#: What a backend refuses, `(case, backend)`, and what it says:
#: `test_corpus.py` holds the list to the generator, `test_kernels.py` runs
#: nothing of it.
REFUSED = {
    ("barrier_two_gemms_16x16", "acpp"): "a grid barrier was requested, and "
                                         "this target has none",
    ("barrier_two_gemms_16x16", "oneapi"): "a grid barrier was requested, "
                                           "and this target has none",
    ("barrier_two_gemms_16x16", "esimd"): "a grid barrier was requested, and "
                                          "this target has none",
    ("elementwise_expm1_16x16", "esimd"): "EXPM1 has no ESIMD intrinsic",
    ("elementwise_log1p_16x16", "esimd"): "LOG1P has no ESIMD intrinsic",
    ("mma_wide_f32", "hip"): "128 lanes spans 2 waves of 64",
}


@dataclasses.dataclass(frozen=True)
class Source:
    """What the generator hands out for a kernel."""
    case: str
    backend: str
    arch: str
    base_name: str = ""
    header: str = ""
    launcher: str = ""
    kernel: str = ""
    #: What it says instead, where it does not take the case for the target.
    refused: str = ""

    @property
    def name(self) -> str:
        return f"{self.case}.{self.backend}"


def source(case, backend: str, arch: str, **options) -> Source:
    """What the generator writes for `case` with the options it asks for and
    with `options`."""
    try:
        gen = _generate(case, arch, backend, **options)
    except UNSUPPORTED as refusal:
        return Source(case.NAME, backend, arch,
                      refused=f"{type(refusal).__name__}: {refusal}")
    return Source(case.NAME, backend, arch, gen.get_base_name(),
                  gen.get_header(), gen.get_launcher(), gen.get_kernel())


class Corpus:
    """The sources of a run, each generated once."""

    def __init__(self, directory: Path):
        self.directory = directory

    def __call__(self, case, backend: str, **options) -> Source:
        asked = (f"{name}={options[name]}" for name in sorted(options))
        path = self.directory / ".".join([case.NAME, backend, *asked, "json"])
        try:
            return Source(**json.loads(path.read_text()))
        except FileNotFoundError:
            pass
        made = source(case, backend, dict(BACKENDS)[backend], **options)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Under its name only when it is whole: another process may be
        # looking for it, or writing the same.
        part = path.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(dataclasses.asdict(made)))
        os.replace(part, path)
        return made

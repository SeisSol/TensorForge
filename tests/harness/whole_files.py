# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Files of a build that two runs may write at once.

A build is kept under a digest of its sources, so that a run finds what an
earlier one has built.  Two runs that need it at the same time, on two nodes
or as two workers of one test session, both find that it is not there, and
both build it, in one directory.  That is harmless as such: they write the
same files, with the same contents.  Not harmless is a source the one
compiles while the other has just begun to write it again, or a program that
is there and still being linked.  So a file of a build is written under a
name of its own and moved to its place once it is whole.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import uuid
from pathlib import Path
from typing import Iterator, Sequence


@contextlib.contextmanager
def into(path: Path, keep: bool = False) -> Iterator[Path]:
    """The name to write under what is to be `path`: beside it, with its
    suffix, and moved there at the end if a file has come to be under it.

    `keep` is for a program: one that is at `path` by then stays.  The run
    that put it there may have started it, and a network file system takes
    the file of a running program away with its name."""
    part = path.with_name(f'{path.stem}.{uuid.uuid4().hex[:12]}{path.suffix}')
    try:
        yield part
        if part.exists() and not (keep and path.exists()):
            os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def put(path: Path, text: str) -> None:
    """`text` as the file `path`."""
    with into(path) as part:
        part.write_text(text)


def make(command: Sequence[str], path: Path,
         keep: bool = False) -> subprocess.CompletedProcess:
    """Run a compiler's `command` for its output `path`, which is not in the
    command.  What one that failed has written is no output."""
    with into(path, keep) as part:
        done = subprocess.run([*command, '-o', str(part)],
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            part.unlink(missing_ok=True)
    return done

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Outcomes kept from one run to the next, for the runs that take hours.

A file of JSON lines that every process of a run appends to and reads: what
one of them found out, the others need not, and a run that was stopped goes on
where it was.  An outcome is filed under what it depends on (`digest`), so
that the file can stay when the code changes: a key that holds the code no
longer matches, and the entry is one nobody asks for.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Optional


def digest(*parts) -> str:
    return hashlib.sha256('\0'.join(map(str, parts)).encode()).hexdigest()


def digest_of_files(roots: Iterable[Path]) -> str:
    """What `roots` hold, files and directories with all that is below them,
    by their path: the same exactly where nothing of them changed."""
    whole = hashlib.sha256()
    for root in roots:
        below = root.rglob('*') if root.is_dir() else [root]
        for path in sorted(p for p in below if p.is_file()
                           and '__pycache__' not in p.parts):
            whole.update(f'{path.relative_to(root.parent)}\0'.encode())
            whole.update(hashlib.sha256(path.read_bytes()).digest())
    return whole.hexdigest()


class Ledger:
    """The entries of a file by their keys; without a file, this process's."""

    def __init__(self, path: Optional[Path] = None):
        self.path = path
        self._entries: Dict[str, dict] = {}
        self._read = 0

    def get(self, key: str) -> Optional[dict]:
        self._catch_up()
        return self._entries.get(key)

    def put(self, keys: Iterable[str], entry: dict) -> None:
        """File `entry` under each of `keys`."""
        entry = {**entry, 'keys': list(keys)}
        self._file(entry)
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One write to the end of the file, which no other process's divides.
        handle = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                         0o644)
        try:
            os.write(handle, (json.dumps(entry) + '\n').encode())
        finally:
            os.close(handle)

    def _file(self, entry: dict) -> None:
        for key in entry['keys']:
            self._entries[key] = entry

    def _catch_up(self) -> None:
        """What was appended since the last look."""
        if self.path is None or not self.path.exists():
            return
        with open(self.path, 'rb') as file:
            file.seek(self._read)
            for line in file:
                if not line.endswith(b'\n'):
                    break
                self._read += len(line)
                try:
                    self._file(json.loads(line))
                except ValueError:
                    # What a killed run left of a line, with the next one
                    # behind it: both are found out again.
                    continue

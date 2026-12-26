# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What NumPy makes of the numbers the measurement driver fills its buffers
with, for the driver to hold a kernel's outputs against
(`driver_bench`, `compare`).

The correctness harness builds a kernel for a handful of elements and brings
every output back.  A measurement has its own binary, built with other flags,
and launches of a quarter of a million elements, some of which another
function of the launcher's takes: that the kernel is right in the first says
little about what is timed in the second.  Here the binary that is timed
computes the batches it is timed at, and compares.

A quarter of a million elements are too many for NumPy, and their outputs too
many to write to a file.  So the driver's numbers repeat after a few elements
(`driver_bench.PERIOD`), and what is computed here is those: a row of each
output for each of them, in the order the output is stored in, which every
later element is held against as well.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype

from . import driver_bench, driver_emit, evaluate, layout
from .subject import Subject


def _cells(tensor):
    """The cell of the tensor's box that each number of its storage is, -1
    where it is none: `Tensor.storage_map`, for a dense tensor too."""
    cells = tensor.storage_map()
    if cells is None:
        return np.arange(int(tensor.storage_volume()))
    return np.asarray([-1 if cell is None else int(cell) for cell in cells])


class Expected(Subject):
    """A description over the elements after which the driver's numbers
    repeat.

    `shift` is the driver's `TFB_ELEMENT_SHIFT`, the scalars ahead of each
    element that a pointer table points at.  Raises `evaluate.Unevaluable`
    where NumPy has no meaning for an operation."""

    def __init__(self, description: dict, datatype: Datatype, shift: int = 0):
        self._shift = shift
        super().__init__(description, datatype, driver_bench.PERIOD,
                         evaluate.FUNCTIONS)

    @staticmethod
    def _scalar(alias, tensor) -> float:
        if tensor.has_values():
            return Subject._scalar(alias, tensor)
        return driver_emit.runtime_scalar(alias)

    def _numbers(self, alias, tensor) -> np.ndarray:
        kind = tensor.addressing.kind
        if kind is Addressing.NONE and tensor.has_values():
            return super()._numbers(alias, tensor)
        rows = 1 if kind is Addressing.NONE else self.batch
        ahead = self._shift if kind is Addressing.PTR_BASED else 0
        slab = int(tensor.storage_volume()) + ahead
        stored = driver_bench.filled(
            rows * slab, layout.np_dtype(tensor.datatype), alias).reshape(
                rows, slab)
        shape = tuple(int(n) for n in tensor.get_actual_shape()) or (1,)
        cells = _cells(tensor)
        there = cells >= 0
        return layout.unpack(stored[:, ahead:][:, there], cells[there], shape,
                             rows).astype(np.float64)

    def rows(self, alias) -> np.ndarray:
        """An output's numbers, `(PERIOD, storage)`: NaN for a cell that no
        operation names, which a kernel may write or leave, and for one of
        the storage that is no cell."""
        want = np.array(self.expected[alias], dtype=np.float64)
        want[:, self.padding[alias]] = np.nan
        flat = np.stack([element.ravel(order='F') for element in want])
        cells = _cells(self.tensors[alias])
        return np.broadcast_to(np.where(cells < 0, np.nan, flat[:, cells]),
                               (driver_bench.PERIOD, len(cells)))

    def write(self, directory: Path) -> Dict[str, str]:
        """The outputs' numbers as files of doubles in `directory`, where
        `$TFB_EXPECTED` finds them, and the outputs' names by what the
        driver calls them (`driver_bench.slug`)."""
        names = {driver_bench.slug(alias): alias
                 for alias in sorted(self.written)}
        if len(names) != len(self.written):
            raise ValueError(f'two of the outputs {sorted(self.written)} '
                             f'have one name in the driver')
        for name, alias in names.items():
            (Path(directory) / f'{name}.bin').write_bytes(
                self.rows(alias).astype('<f8').tobytes())
        return names

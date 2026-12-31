# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which SeisSol configuration a kernel was captured from.

A kernel name is not a kernel.  `gpu_localFluxAll` is a different operation at
every order, in single and in double, with one simulation and with eight, and
for the elastic and the viscoelastic system -- over the sixteen exports in
`data/`, the compulsory intensity under that one name spans 3.6 to 38
flop/byte (dense, per element), and 141 of the 142 names spread by more than a
factor of two.  So anything that keys a figure by the workload name alone keys
it by whichever of those happened to come first.

What tells them apart is the export's own configuration (`config` in a
capture from `tools/seissol_export.py`), and this module is the one spelling
of it.  It imports nothing beyond the standard library, because the readers
(`compare.py` and those built on it) run on a laptop after the data was copied
back, where TensorForge itself need not be importable.

The tag is the name `evaluate.py` gives an export and a run directory,
`elastic-6-s-s1`, so a run that predates rows carrying the fields can still
be placed by its directory.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

#: `<equation>-<order>-<precision>-s<simulations>`, what `evaluate.py` writes.
_TAG = re.compile(r'^(?P<equation>[A-Za-z][A-Za-z0-9]*)-(?P<order>\d+)-'
                  r'(?P<precision>[sd])-s(?P<simulations>\d+)$')

#: SeisSol's spelling of the precision against the bench's `Datatype` name.
DATATYPE = {'s': 'F32', 'd': 'F64'}
PRECISION = {v: k for k, v in DATATYPE.items()}


@dataclass(frozen=True)
class Capture:
    """The configuration an export was generated at.

    `mechanisms` and `solver` are carried because they change the kernels
    (a viscoelastic system with three mechanisms is not the one with five),
    but they are not part of the tag: the export matrix varies neither
    within an equation, and the tag is a name people type.
    """
    equation: str
    order: int
    precision: str
    simulations: int = 1
    mechanisms: int = 0
    solver: str = ''

    @property
    def tag(self) -> str:
        return (f'{self.equation}-{self.order}-{self.precision}-'
                f's{self.simulations}')

    @property
    def datatype(self) -> str:
        """The bench's name for the precision, as rows spell it."""
        return DATATYPE.get(self.precision, self.precision)

    def fields(self) -> Dict:
        """What a row carries, flat, so a reader needs no nesting rule."""
        return {'capture': self.tag, 'equation': self.equation,
                'order': self.order, 'precision': self.precision,
                'simulations': self.simulations,
                'mechanisms': self.mechanisms, 'solver': self.solver}

    @classmethod
    def from_config(cls, config: Optional[Mapping]) -> Optional['Capture']:
        """From an export's `config` block; `None` where it lacks the three
        fields nothing can be placed without."""
        if not config:
            return None
        try:
            return cls(equation=str(config['equation']),
                       order=int(config['order']),
                       precision=str(config['precision']),
                       simulations=int(config.get('multiple_simulations')
                                       or config.get('simulations') or 1),
                       mechanisms=int(config.get('mechanisms') or 0),
                       solver=str(config.get('solver') or ''))
        except (KeyError, TypeError, ValueError):
            return None

    @classmethod
    def from_tag(cls, tag: str) -> Optional['Capture']:
        m = _TAG.match(tag)
        if not m:
            return None
        return cls(equation=m['equation'], order=int(m['order']),
                   precision=m['precision'],
                   simulations=int(m['simulations']))

    @classmethod
    def from_row(cls, row: Mapping) -> Optional['Capture']:
        """From the fields `run.py` writes into a row (`fields`)."""
        if not row.get('equation') or not row.get('order'):
            return None
        precision = row.get('precision') or PRECISION.get(
            str(row.get('datatype') or ''), '')
        if not precision:
            return None
        return cls(equation=str(row['equation']), order=int(row['order']),
                   precision=str(precision),
                   simulations=int(row.get('simulations') or 1),
                   mechanisms=int(row.get('mechanisms') or 0),
                   solver=str(row.get('solver') or ''))


def capture_of(path: Path, rows: Sequence[Mapping]) -> Optional[Capture]:
    """The capture a run is of: what its rows recorded, else its directory.

    The rows win: a directory can be renamed and a row cannot.  The path is
    read part by part from the innermost, so `eval/runs/elastic-6-s-s1` and
    `gb200/runs/elastic-6-s-s1/bench.json` both resolve.  Never guessed from
    the kernels' shapes -- that would be a number nobody recorded.
    """
    for row in rows:
        found = Capture.from_row(row)
        if found is not None:
            return found
    for part in reversed(Path(path).parts):
        found = Capture.from_tag(part)
        if found is not None:
            return found
    return None


# ----------------------------------------------------------------------
# A capture as a file
# ----------------------------------------------------------------------
# An export is up to twenty megabytes of JSON and a fiftieth of that
# compressed, so `data/` keeps `NAME.json.xz`.  A capture goes by the name it
# was written under all the same -- `NAME.json`, in `TF_BENCH_DUMP` as on a
# command line -- and whoever reads one asks here.

def stored(path: Path) -> Path:
    """The file of the capture `path` names: that one, or the compressed one
    beside it where only that is there."""
    path = Path(path)
    packed = path.with_name(path.name + '.xz')
    return packed if packed.exists() and not path.exists() else path


def read_capture(path: Path) -> Dict:
    """What the capture `path` names holds; a `ValueError` where that is no
    JSON, compressed or not."""
    import lzma     # not above: who reads rows alone needs no liblzma
    path = stored(path)
    raw = path.read_bytes()
    if path.suffix == '.xz':
        try:
            raw = lzma.decompress(raw)
        except lzma.LZMAError as e:
            raise ValueError(f'{path}: {e}') from e
    return json.loads(raw)


def operations_of(description: Mapping) -> Iterator[Dict]:
    """The operations of an exported kernel, in order, those that a loop
    repeats in its place and once, and a function that somebody writes as an
    operation for each of its results, of the tensors that it is given."""
    for op in description.get('operations') or ():
        if op.get('type') == 'repeat':
            yield from operations_of({'operations': op['body']})
        elif op.get('type') == 'call':
            for one in op['results']:
                yield {**op, 'result': one['tensor'],
                       'args': [arg for arg in op['args']
                                if isinstance(arg, Mapping)],
                       'optype': '.'.join(filter(
                           None, (op['function'], one['member'])))}
        else:
            yield op


def captures_in(directory: Path) -> List[Path]:
    """The captures of a directory, each once, however it is stored."""
    names = {p.name for p in directory.glob('*.json')}
    names |= {p.stem for p in directory.glob('*.json.xz')}
    return [stored(directory / name) for name in sorted(names)]


def capture_name(path: Path) -> str:
    """What a capture's file is called, `elastic-6-s-s1`, without how it is
    stored."""
    return re.sub(r'\.json(\.xz)?$', '', Path(path).name)


#: A piece of a kernel split into one launch per operation
#: (`suite.split_description`): the kernel, the operation's place in its
#: chain, and how many there are -- `gpu_volume~2-of-5`.  In the name rather
#: than in a field because the name is what every tool already carries.
_PIECE = re.compile(r'^(?P<kernel>.+)~(?P<index>\d+)-of-(?P<count>\d+)$')


@dataclass(frozen=True)
class Piece:
    """Which operation of which kernel a split workload is."""
    kernel: str
    index: int
    count: int

    @property
    def name(self) -> str:
        width = len(str(self.count - 1))
        return f'{self.kernel}~{self.index:0{width}d}-of-{self.count}'

    @classmethod
    def of(cls, workload: str) -> Optional['Piece']:
        m = _PIECE.match(workload)
        if not m:
            return None
        return cls(m['kernel'], int(m['index']), int(m['count']))


#: A kernel as the comparison with the generators before TensorForge
#: measures it (`suites/seissolforge.py`): `gpu_volume~legacy`.
_LEGACY = re.compile(r'^(?P<kernel>.+)~legacy$')


@dataclass(frozen=True)
class Legacy:
    """Which kernel a workload of the legacy comparison is.

    Every configuration of that run times the whole kernel -- whole, cut
    where gemmforge-chainforge cuts it, or one launch per operation, built
    by TensorForge or by those generators -- under the name of the kernel
    with a suffix, so that a reader of the timing runs never sees a second
    measurement of the kernel in another run, which is another clock."""
    kernel: str

    @property
    def name(self) -> str:
        return f'{self.kernel}~legacy'

    @classmethod
    def of(cls, workload: str) -> Optional['Legacy']:
        m = _LEGACY.match(workload)
        return cls(m['kernel']) if m else None

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The SeisSol kernels, as SeisSol's code generator hands them to a GPU
exporter: every equation system, order 2 to 8, single and double.

`fixtures/seissol/` holds what `tools/seissol_export.py` recorded, packed by
`tools/seissol_store.py`: a constant tensor's values are stored once, by hash,
in `values.json.xz` and named by `{"ref": hash}`; each equation system's file
holds its distinct descriptions by hash and, per configuration, which kernel
is which.  This reads it back into the descriptions yateto sent.

A family of more than one parameter is numbered in the order yateto handed
its members over, as the exporter recorded them then, the last parameter
fastest: over a space of shape (n0, n1) the member of parameters p is
`[p0*n1 + p1]` here, where SeisSol calls it `[p0 + n0*p1]`, the first
parameter fastest (`tools/bench/README.md`) -- likewise over three, as the
elastic neighbor fluxes here are.  `[0]` is the same member either way.

The benchmark's recordings of a later SeisSol (`tools/bench/data/seissol63`)
are the second store: elastic and viscoelastic, orders 3 to 8, as a CUDA and
as a oneAPI build of it describes them.  They have another shape -- the
anelastic derivatives are temporaries, a flux has its scaling in the solver
matrix, and the elastic ones at low order also hold eight simulations at once.
`current()` lists them, and `config`, `kernels` and `description` read them
under the system it names, `seissol63/cuda` or `seissol63/oneapi`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import lzma
import re
import zlib
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

STORE = Path(__file__).resolve().parent / 'fixtures' / 'seissol'

#: The directory the systems of the second store are named from.
CAPTURES = STORE.parents[2] / 'tools' / 'bench' / 'data'
CURRENT = ('seissol63/cuda', 'seissol63/oneapi')


_decode = json.JSONDecoder().raw_decode
_gap = re.compile(r'[\s,:]*').match


def _text(path: Path) -> str:
    return lzma.decompress(path.read_bytes()).decode()


def _member(text: str, name: str) -> int:
    """Where the value of `name` begins, a member of the file itself."""
    at = 1
    while True:
        found, at = _decode(text, _gap(text, at).end())
        at = _gap(text, at).end()
        if found == name:
            return at
        at = _decode(text, at)[1]


def _entries(text: str, at: int) -> Dict[str, bytes]:
    """The members of the JSON object that begins at `at`, each as its text,
    packed.

    Every process of a test run reads the stores and keeps what it read, and
    a machine has as many of them as cores.  Parsed, the first store takes
    1.5 GB of each, as text 240 MB and packed 40 MB.  So a value is parsed
    to find its end and let go of, and parsed again where it is asked for
    (`_entry`)."""
    entries = {}
    at = _gap(text, at + 1).end()
    while text[at] != '}':
        name, at = _decode(text, at)
        begin = _gap(text, at).end()
        end = _decode(text, begin)[1]
        entries[name] = zlib.compress(text[begin:end].encode(), 1)
        at = _gap(text, end).end()
    return entries


def _entry(packed: bytes):
    return json.loads(zlib.decompress(packed))


@functools.lru_cache(maxsize=None)
def _values() -> Dict[str, bytes]:
    return _entries(_text(STORE / 'values.json.xz'), 0)


@functools.lru_cache(maxsize=None)
def _configs(system: str) -> Dict[str, dict]:
    """The configurations of a system, without the descriptions: they are
    most of its file, and a run knows its tests without them."""
    text = _text(STORE / f'{system}.json.xz')
    return _decode(text, _member(text, 'configs'))[0]


@functools.lru_cache(maxsize=None)
def _descriptions(system: str) -> Dict[str, bytes]:
    text = _text(STORE / f'{system}.json.xz')
    return _entries(text, _member(text, 'descriptions'))


@functools.lru_cache(maxsize=2)
def _capture(system: str, name: str) -> Tuple[dict, Dict[str, bytes]]:
    """A file of the second store, which holds one configuration with every
    constant in place: what it was generated with, and its descriptions."""
    text = _text(CAPTURES / system / f'{name}.json.xz')
    return (_decode(text, _member(text, 'config'))[0],
            _entries(text, _member(text, 'descriptions')))


def systems() -> List[str]:
    """`equation-solver`, one per file."""
    return sorted(p.name[:-len('.json.xz')] for p in STORE.glob('*-*.json.xz'))


def configs() -> Iterator[Tuple[str, str]]:
    """`(system, configuration)`, e.g. `('elastic-linearck',
    'elastic-linearck-o4-s')`."""
    for system in systems():
        for config in sorted(_configs(system)):
            yield system, config


def current() -> Iterator[Tuple[str, str]]:
    """`(system, configuration)` of the second store, e.g. `('seissol63/cuda',
    'elastic-4-s-s1')`."""
    for system in CURRENT:
        for path in sorted((CAPTURES / system).glob('*.json.xz')):
            yield system, path.name[:-len('.json.xz')]


def config(system: str, name: str) -> dict:
    """What the configuration was generated with."""
    if system in CURRENT:
        return _capture(system, name)[0]
    return _configs(system)[name]['config']


def kernels(system: str, name: str) -> List[str]:
    if system in CURRENT:
        return sorted(_capture(system, name)[1])
    return sorted(_configs(system)[name]['kernels'])


def description(system: str, name: str, kernel: str) -> dict:
    """The description yateto sent for `kernel`, values resolved; a fresh
    copy, which a reader may change."""
    if system in CURRENT:
        return _entry(_capture(system, name)[1][kernel])
    digest = _configs(system)[name]['kernels'][kernel]
    desc = _entry(_descriptions(system)[digest])
    for tensor in desc['tensors']:
        ref = tensor.get('values')
        if isinstance(ref, dict) and set(ref) == {'ref'}:
            tensor['values'] = _entry(_values()[ref['ref']])
    return desc


def padded_to(description: dict, multiple: int) -> dict:
    """`description`, changed: the columns of what the kernel writes as long
    as the rows it writes, padded to a multiple of so many numbers instead of
    the recorded one."""
    rows: Dict[str, int] = {}
    for op in description['operations']:
        view = op['result']
        rows[view['name']] = max(rows.get(view['name'], 0),
                                 view['bbox'][1][0])
    for tensor in description['tensors']:
        storage = tensor['storage']
        if tensor['name'] in rows and storage['type'] == 'bbox':
            storage['sizes'][0] = -(-(rows[tensor['name']] - storage['start'][
                0]) // multiple) * multiple
    return description


def digest(system: str, name: str, kernel: str) -> str:
    """The same for two kernels exactly where their descriptions are the
    same, constants included: of the 19,824 kernels the two stores hold for
    orders 3 to 6, 12,030 are distinct."""
    return hashlib.sha256(json.dumps(
        description(system, name, kernel), sort_keys=True).encode()).hexdigest()

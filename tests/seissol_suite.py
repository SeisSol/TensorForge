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
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

STORE = Path(__file__).resolve().parent / 'fixtures' / 'seissol'

#: The directory the systems of the second store are named from.
CAPTURES = STORE.parents[2] / 'tools' / 'bench' / 'data'
CURRENT = ('seissol63/cuda', 'seissol63/oneapi')


@functools.lru_cache(maxsize=None)
def _values() -> Dict[str, object]:
    return json.loads(lzma.decompress((STORE / 'values.json.xz').read_bytes()))


@functools.lru_cache(maxsize=None)
def _system(name: str) -> dict:
    return json.loads(lzma.decompress((STORE / f'{name}.json.xz').read_bytes()))


@functools.lru_cache(maxsize=2)
def _capture(system: str, name: str) -> dict:
    """A file of the second store, which holds one configuration with every
    constant in place."""
    return json.loads(lzma.decompress(
        (CAPTURES / system / f'{name}.json.xz').read_bytes()))


def systems() -> List[str]:
    """`equation-solver`, one per file."""
    return sorted(p.name[:-len('.json.xz')] for p in STORE.glob('*-*.json.xz'))


def configs() -> Iterator[Tuple[str, str]]:
    """`(system, configuration)`, e.g. `('elastic-linearck',
    'elastic-linearck-o4-s')`."""
    for system in systems():
        for config in sorted(_system(system)['configs']):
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
        return _capture(system, name)['config']
    return _system(system)['configs'][name]['config']


def kernels(system: str, name: str) -> List[str]:
    if system in CURRENT:
        return sorted(_capture(system, name)['descriptions'])
    return sorted(_system(system)['configs'][name]['kernels'])


def description(system: str, name: str, kernel: str) -> dict:
    """The description yateto sent for `kernel`, values resolved; a fresh
    copy, which a reader may change."""
    if system in CURRENT:
        return json.loads(json.dumps(
            _capture(system, name)['descriptions'][kernel]))
    content = _system(system)
    digest = content['configs'][name]['kernels'][kernel]
    desc = json.loads(json.dumps(content['descriptions'][digest]))
    for tensor in desc['tensors']:
        ref = tensor.get('values')
        if isinstance(ref, dict) and set(ref) == {'ref'}:
            tensor['values'] = json.loads(json.dumps(_values()[ref['ref']]))
    return desc


def digest(system: str, name: str, kernel: str) -> str:
    """The same for two kernels exactly where their descriptions are the
    same, constants included: of the 19,824 kernels the two stores hold for
    orders 3 to 6, 12,030 are distinct."""
    return hashlib.sha256(json.dumps(
        description(system, name, kernel), sort_keys=True).encode()).hexdigest()

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A product over blocks of rows, stored in its blocks, on the host oracle
(`test_row_blocks` for the rule, the tensor, the addresses and what refuses
the blocks).

SeisSol's nodal face traces, `faceTracesBlock['mqf'] <= rTStack['mfk'] *
I['kq']`, against the stacked product `faceTracesStack = faceTraceStack x I`
over the same numbers, each kernel run on the host oracle from one memory:
each face's block holds the stacked product's rows of the face to the bit --
the per-element kernel, the matrix tiling (mma_sync in F32, DMMA in F64) and
wgmma (F32 on sm_90a) at orders 4, 6 and 8 -- and NumPy, reading the slots
as `Tensor.storage_map` says, agrees; the lanes forms asked for fall back and
compute; and no kernel of SeisSol's today is restated.  CPU only.
"""

from __future__ import annotations

import importlib.util
import json
import lzma
import math
import warnings
from pathlib import Path

import pytest

import test_row_blocks as rb
from tensorforge.generators import element_group as eg

ROOT = Path(__file__).resolve().parent.parent


def _host():
    path = ROOT / 'tools' / 'host' / 'corpus_check.py'
    spec = importlib.util.spec_from_file_location('row_blocks_corpus_check',
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOST = _host()

#: Normwise, by precision: 3xTF32 keeps about 22 bits, FP64 its own.
TOLERANCE = {'s': 1e-6, 'd': 1e-12}


def _run(order, precision, options, stacked=False, names=None):
    """A kernel of the face traces on the oracle: what it leaves in its
    output, slot by slot, and the kernel.  `names` shared between two
    kernels gives each tensor of one name the same numbers in both."""
    kernel = HOST.Kernel(rb._description(order, precision, stacked=stacked),
                         rb._dtype(precision), rb.ARCH)
    if names is not None:
        kernel._names = names
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got, _ = kernel.run(options)
    return got, kernel


def _runs(order, precision, options):
    """The face traces' kernel and the stacked product's, from one memory:
    each output's slots, and the face traces' kernel."""
    names = {}
    got_stacked, _ = _run(order, precision, options, stacked=True,
                          names=names)
    got, blocked = _run(order, precision, options, names=names)
    return got, got_stacked, blocked


def _normwise(got, want):
    out = {}
    for alias in {alias for alias, _ in want}:
        keys = [key for key in want if key[0] == alias]
        scale = max(abs(want[key]) for key in keys) or 1.0
        if not all(math.isfinite(got[key]) for key in keys):
            out[alias] = math.inf
            continue
        out[alias] = max(abs(got[key] - want[key]) for key in keys) / scale
    return out


CASES = ([(order, precision, form) for form in ('d', 'mma')
          for precision in ('s', 'd') for order in rb.ORDERS]
         + [(order, 's', 'async') for order in rb.ORDERS])


@pytest.mark.oracle
@pytest.mark.parametrize('order,precision,form', CASES,
                         ids=[f'o{o}-{p}-{f}' for o, p, f in CASES])
def test_the_blocks_hold_the_stacked_product_to_the_bit(order, precision,
                                                        form):
    """Each face's block holds the stacked product's rows of the face, to
    the bit: the same kernel, its stores moved -- the per-element kernel's,
    the matrix tiling's from its accumulators, and wgmma's (F32 on sm_90a;
    in F64 the asynchronous form is DMMA's).  And NumPy, reading the slots
    as `storage_map` says, agrees."""
    nf, _ = rb.ORDERS[order]
    got, stacked, kernel = _runs(order, precision, rb.FORMS[form])
    assert len(got) == nf * rb.QUANTITIES * rb.FACES
    height = rb.FACES * nf
    differ = []
    for (alias, slot), value in got.items():
        face, rest = divmod(slot, nf * rb.QUANTITIES)
        q, m = divmod(rest, nf)
        other = stacked[('faceTracesStack', face * nf + m + height * q)]
        if value != other:
            differ.append((slot, value, other))
    assert not differ, differ[:4]
    for alias, error in _normwise(got, kernel.expected()).items():
        assert error <= TOLERANCE[precision], (alias, error)


@pytest.mark.parametrize('fma', ['lanes', 'slots'])
def test_the_lanes_forms_asked_for_fall_back_and_compute(fma):
    """The lanes forms write a tile of a column's rows as one access, which
    a block's end may cut: asked for, the section takes the warp form's
    matrix tiling instead, and computes."""
    options = {'multi_element': 'force', 'multi_element_fma': fma}
    descrs, _ = rb._read(rb._description(4, 's'))
    group = eg.plan(descrs, rb._context(**options))
    assert group is not None and group.lanes is None
    got, kernel = _run(4, 's', options)
    for alias, error in _normwise(got, kernel.expected()).items():
        assert error <= TOLERANCE['s'], (alias, error)


SEISSOL63 = ROOT / 'tools' / 'bench' / 'data' / 'seissol63'


@pytest.mark.parametrize('path', sorted(SEISSOL63.glob('*/*.json.xz')),
                         ids=lambda p: f'{p.parent.name}/{p.name}')
def test_no_kernel_of_seissol_today_is_restated(path):
    """SeisSol's kernels as its builds hand them over: the rule restates
    none, so every one of them builds as before."""
    blob = json.loads(lzma.decompress(path.read_bytes()))
    for name, description in blob['descriptions'].items():
        descrs, cache = rb._read(description)
        assert not any(getattr(t, 'row_blocks', None) is not None
                       or hasattr(t, 'restates')
                       for t in cache.values()), name

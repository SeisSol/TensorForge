# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The probe of `fission='auto'` leaves the operands stored as it found them
(`Generator._decide_fission`).

The probe is a sibling built whole, on the caller's tensors, and a build
states its storage on them: orders, packings, and through a merged run's
stand-in its members'.  Left as the probe stored them, the build that
follows decided nothing of its own: on PVC, where `fission='auto'` is the
default, the lanes rule's picks with the face variants of SeisSol's
`localFluxAll` merged came out NaN at orders 6 to 8 (sng2 560690), and the
same kernel built with `fission=0` or `fission=2` was right.  A kernel that
is cut is built behind the probe and one left whole is what the probe built
(`_take_over_whole`): both have to be what they are without one.
"""
from __future__ import annotations

import re

import pytest

from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.options import Options
from tensorforge.generators import generator as generator_mod
from tensorforge.generators import pvc_table
from tensorforge.generators.generator import Generator


def _descrs(order=4):
    import seissol_suite as fx
    from tensorforge.frontend.yateto import DescriptionReader
    return DescriptionReader(None, {}).read(fx.description(
        'elastic-linearck', f'elastic-linearck-o{order}-d',
        'gpu_localFluxAll'))[0]


def _build(fission, merge=True, order=4):
    descrs = _descrs(order)
    ctx = Context(arch='pvc', backend='oneapi', fp_type=Datatype.F64,
                  options=Options(merge_variants=merge, fission=fission))
    gen = Generator(descrs, ctx)
    gen.generate()
    stored = {t.name: repr(state) for t, state in gen.built._storage.values()}
    # The name hashes the options asked for, `fission` among them, and a
    # comment lists them.
    text = re.sub(r'kernel_kernel_[0-9a-f]+', 'K', gen.get_kernel())
    text = re.sub(r'\n *// options:[^\n]*', '', text)
    return text, stored


@pytest.mark.parametrize('merge', [True, False])
@pytest.mark.parametrize('limit, pieces', [(1 << 40, 0), (1, 2)],
                         ids=['whole', 'cut'])
def test_a_probe_changes_nothing(monkeypatch, merge, limit, pieces):
    # Probed whatever its size, and kept whole or cut whatever its code.
    monkeypatch.setattr(generator_mod, 'FISSION_PROBE_FLOPS', 0)
    monkeypatch.setitem(generator_mod.FISSION_CODE, 'intel', limit)
    probed, probed_storage = _build('auto', merge)
    plain, plain_storage = _build(pieces, merge)
    assert probed_storage == plain_storage
    assert probed == plain


def test_a_kernel_left_whole_says_which_row_chose_it(monkeypatch):
    """The PVC table's line in the kernel's comment, where the kernel is the
    probe's: the probe is built with the row's options, which it finds asked
    for, and takes no row itself (`Generator._sibling`)."""
    row = pvc_table.PvcRow(key=pvc_table.key_for(_descrs()), dtype='F64',
                           form='fma', kernel='o4 gpu_localFluxAll',
                           evidence='made up', lane_anchor=False)
    monkeypatch.setattr(pvc_table, '_INDEX', {(row.key, row.dtype): row})
    monkeypatch.setitem(generator_mod.FISSION_CODE, 'intel', 1 << 40)

    def kernel(probe_from):
        monkeypatch.setattr(generator_mod, 'FISSION_PROBE_FLOPS', probe_from)
        gen = Generator(_descrs(), Context(arch='pvc', backend='oneapi',
                                           fp_type=Datatype.F64,
                                           options=Options()))
        gen.generate()
        assert (gen.built is not gen) == (probe_from == 0)
        return gen.get_kernel()

    probed, at_once = kernel(0), kernel(1 << 40)
    assert '// pvc table: o4 gpu_localFluxAll F64' in probed
    assert probed == at_once

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The order of the text, where registers are scarce (`inline_pir_values`).

A value written into its one reader takes the loads it reads along.  A chain
of sums is one expression at its last use then, behind the loads of all its
products, and nvcc's front end keeps loads and arithmetic in the order of the
text: ptxas has to hold every operand of the chain at once, whatever order the
body has them in.  So a body that needs close to the whole register file in its
own order is written in that order, every value under a name of its own.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from small_lists import Operations
from test_pin_loads import _build
from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.common.basic_types import Datatype

STEPS, COLUMNS = 6, 3


def _context(inlines='auto', vendor='nvidia', budget=1020):
    hw = SimpleNamespace(vendor=vendor, max_reg_per_thread=budget)
    return SimpleNamespace(
        target=SimpleNamespace(hw=hw),
        get_user_options=lambda: SimpleNamespace(inline_pir_values=inlines))


#: The registers from which on a body is written in its own order.
EDGE = 255 - ai.NAMES_MARGIN


@pytest.mark.parametrize('lanes', [16, 32])
@pytest.mark.parametrize('need, named', [(EDGE - 1, False), (EDGE, True)])
def test_a_body_near_the_register_file_is_named(need, named, lanes,
                                                monkeypatch):
    """By what the body needs in its own order, at any number of lanes: the
    order of a text is no rendezvous."""
    a, b = ai.PTXAS_NEED
    asked = []

    def pressure(context, body, simd, num_threads):
        asked.append(num_threads)
        return (need - a) / b * 4 + 1e-9, None
    monkeypatch.setattr(ai, 'body_pressure', pressure)
    assert ai._names_values(_context(), (), lanes) is named
    assert asked == [lanes]
    # what the caller has counted already is not counted again
    assert ai._names_values(_context(), (), lanes, need) is named
    assert asked == [lanes]


def test_the_body_of_a_group_has_its_order_from_its_fences():
    """`Options.pin_loads`, test_pin_loads.py."""
    assert ai._names_values(_context(), (), 32, 1000.0)
    assert not ai._names_values(_context(), (), 32, 1000.0, grouped=True)


@pytest.mark.parametrize('context', [
    _context(True), _context(False), _context(vendor='amd'),
    _context(vendor='intel'), _context(budget=None)],
    ids=['everywhere', 'nowhere', 'amd', 'intel', 'no file'])
def test_the_count_decides_for_ptxas_alone(context):
    """`PTXAS_NEED` is ptxas's, and asked for by name the option decides."""
    assert not ai._names_values(context, (), 32, 1000.0)


def test_the_default_is_the_vendor_s():
    ops = Operations()
    ops.product('C', 'A', 'B')

    def default(arch, backend):
        return ops.build(arch, backend=backend)._context.get_user_options(
            ).inline_pir_values
    assert default('sm_90', 'cuda') == 'auto'
    assert default('gfx942', 'hip') is True
    assert default('pvc', 'oneapi') is True


def _held(text):
    """The most values one product's text has loaded and still has to
    read."""
    lines = text[text.index('// ir1 = '):].splitlines()
    last = {name: at for at, line in enumerate(lines)
            for name in re.findall(r'\bv\d+_data\b', line)}
    loads = {m.group(1): at for at, line in enumerate(lines)
             if (m := re.match(r'\s*float (v\d+_data) = [rs]\d+\[\d+\];$',
                               line))}
    assert len(loads) == STEPS + STEPS * COLUMNS
    return max(sum(first <= at < last[name]
                   for name, first in loads.items())
               for at in range(len(lines)))


@pytest.mark.parametrize('option, edge, held', [
    (True, 0, 'all'), (False, 1000, 'two'),
    ('auto', 1000, 'all'), ('auto', 0, 'two')],
    ids=['everywhere', 'nowhere', 'room to spare', 'near the file'])
def test_what_the_text_holds(option, edge, held, monkeypatch):
    """`C[i, n] += A[i, k] B[k, n]`: named, a step's number of `A` and one of
    `B`; inlined, nearly every one there is."""
    monkeypatch.setattr(ai, 'NAMES_MARGIN', 255 - edge)
    ops = Operations(shapes={'A': (32, STEPS), 'B': (STEPS, COLUMNS),
                             'C': (32, COLUMNS)}, datatype=Datatype.F32)
    ops.product('C', 'A', 'B')
    text = ops.build('sm_90', inline_pir_values=option).get_kernel()
    if held == 'two':
        assert _held(text) == 2
    else:
        assert _held(text) >= (STEPS - 1) * COLUMNS


def test_the_flag_is_the_body_s(monkeypatch):
    """Nothing written behind a body takes its order over."""
    monkeypatch.setattr(ai, 'NAMES_MARGIN', 255)
    ops = Operations()
    ops.product('C', 'A', 'B')
    assert not ops.build('sm_90')._context.names_values


def _chained(text):
    """The sums that are written into another."""
    return len(re.findall(r'\(v\d+_\w+ \* v\d+_\w+\) \+', text))


def test_seissol_s_large_kernels_are_written_in_their_order(per_element):
    """The viscoelastic derivative at order 5, of which ptxas spills 1.3 KB
    inlined; the elastic volume integral at order 3 has room to spare, over
    one element."""
    large = 'viscoelastic-linearckanelastic-o5-s', 'gpu_derivative'
    small = 'elastic-linearck-o3-s', 'gpu_volume'
    assert _chained(_build(*large)) == 0
    assert _chained(_build(*large, inline_pir_values=True)) > 0
    assert _chained(_build(*small)) > 0


@pytest.mark.parametrize('arch', ['sm_90', 'sm_86'])
def test_the_order_changes_no_number(arch, monkeypatch):
    monkeypatch.setattr(ai, 'NAMES_MARGIN', 255)
    ops = Operations(flags='c', temporaries='T')
    ops.product('T', 'A', 'B')
    ops.product('C', 'T', 'D', add=True, when='c')
    ops.product('E', 'T', 'F', add=True, when='!c')
    assert not ops.wrong(arch)

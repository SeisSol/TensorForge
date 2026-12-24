# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How many blocks a launch starts.

The blocks of a launch walk the batch a grid apart, each taking the elements
of its multiplications at a time, and the grid is what the device holds at
once.  For a batch of less than a round it was as many blocks as elements, so
that with four elements a block up to three in four found none.  They compute
nothing and are not free: a time step of SeisSol's elastic kernels at order 4,
in single precision, took 122 us on an RTX 3080 over 1024 cells, and takes 79
us without them.

What is checked here: the grid is the least that gives every element a block,
bounded by what the device holds, in every form a kernel's block has; a launch
of several sections is sized by the one with the most elements; and a small
batch over that grid is computed whole, each element once.  CPU only.
"""

from __future__ import annotations

import re

import pytest

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import Options
from tensorforge.generators.descriptions import GemmDescr, SiblingDescr
from tensorforge.generators.generator import Generator

from test_batch_parts import _generate, _rows, _written
from test_ceiling_dispatch import SLOT_FLUX, SLOTS, _built


def _grid(gen, held, *counts):
    """The blocks `gen`'s launcher starts for `counts` elements a section, on
    a device that holds `held` of them at once."""
    said, = re.findall(r'config\.grid\[0\] = (.*);', gen.get_launcher())
    for cpp, python in (('static_cast<size_t>', 'int'),
                        ('static_cast<std::size_t>', 'int'),
                        ('std::min<std::size_t>', 'min'),
                        ('std::max<std::size_t>', 'max'), ('std::', ''),
                        (' / ', ' // ')):
        said = said.replace(cpp, python)
    return eval(said, {'gridsize': held, 'min': min, 'max': max, 'int': int,
                       **{f'numElements{i}': n for i, n in enumerate(counts)}})


#: (what the kernel is, the elements a block of it takes at a time)
KERNELS = [
    (lambda: _generate(), 4),
    (lambda: _generate(arch='sm_86'), 4),
    (lambda: _generate(arch='gfx942', backend='hip'), None),
    (lambda: _generate(arch='gfx1250', backend='hip'), None),
    (lambda: _generate(arch='pvc', backend='oneapi', sycl_core_threads=32),
     None),
    (lambda: _built(SLOT_FLUX, ceiling_dispatch='off', **SLOTS), 12)]


@pytest.mark.parametrize('build,elements', KERNELS,
                         ids=['sm_120', 'sm_86', 'gfx942', 'gfx1250', 'cores',
                              'slots'])
def test_no_block_is_started_without_an_element(build, elements):
    """The least grid that gives every element of the batch a block, up to
    what the device holds: from there on the blocks go round."""
    gen = build()
    mults = elements or gen.launch_config().mults_per_block
    assert mults > 1
    for held in (1, 7, 304):
        for count in (1, mults - 1, mults, mults + 1, 3 * mults, 3 * mults + 1,
                      held * mults, held * mults + 1, 10**6):
            assert _grid(gen, held, count) == min(
                held, -(-count // mults)), (held, count)


def test_a_part_of_what_the_device_holds():
    """`resident_grid`, which scales the bound and not the batch."""
    gen = _generate(resident_grid=0.5)
    assert _rows(gen) == 4
    assert [_grid(gen, 304, count) for count in (1, 16, 17, 608, 609, 10**6)
            ] == [1, 4, 5, 152, 152, 152]


@pytest.mark.parametrize('elements', [1, 3, 4, 5, 9, 14])
def test_a_small_batch_is_computed_whole(elements):
    """Each element once, by the grid the launcher asks for as by one block
    that walks them all; one of them masked, which keeps its memory."""
    gen = _generate()
    grid = _grid(gen, 304, elements)
    assert grid == -(-elements // _rows(gen))
    masked = (elements // 2,) if elements > 1 else ()
    expected = _written(gen, 1, elements, masked)
    assert expected
    assert _written(gen, grid, elements, masked) == expected


def _siblings():
    """`D = A B` and `E = C F`, two sections of one launch, each over its own
    count of elements."""
    def square(alias):
        return SubTensor(Tensor([16, 16], Addressing.STRIDED,
                                BoundingBox([0, 0], [16, 16]), alias=alias,
                                datatype=Datatype.F32))
    gen = Generator([
        GemmDescr(False, False, a=square('A'), b=square('B'), c=square('D')),
        SiblingDescr(),
        GemmDescr(False, False, a=square('C'), b=square('F'), c=square('E'))],
        Context(arch='sm_120', backend='cuda', fp_type=Datatype.F32,
                options=Options()))
    gen.generate()
    return gen


def test_a_launch_of_two_sections_is_sized_by_the_longer_one():
    """The first one's count alone sent a long second section round and round
    over the few blocks of a short first."""
    gen = _siblings()
    assert len(gen.count_heads()) == 2
    mults = gen.launch_config().mults_per_block
    assert mults > 1
    for counts in ((mults, 100 * mults), (100 * mults, mults)):
        assert _grid(gen, 304, *counts) == 100
        assert _grid(gen, 64, *counts) == 64

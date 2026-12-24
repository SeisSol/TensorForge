# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where a gathered product reads its tables (`Options.ell_tables`).

A gathered product (`ell_gather`, `MultilinearInstruction._ell_plan`) reads
the columns and weights its lanes do not share from tables in the generated
file, one entry a lane for each of its steps.  Held, a lane reads its entries
once, ahead of the batch loop, and keeps them in registers across it: the
read is free to move, and the loop-invariant motion (`pir.passes.licm`)
takes it there.  SeisSol's premultiplied neighbor flux at order 8 has a
product whose lane reads 259 entries, more than a thread has registers --
`neighboringFlux[4]`, which spilled 1344 B a thread on sm_90a and ran 2.9
times as long as its siblings on GH200.  Read where each step uses it,
nothing of it spills.  `auto` holds a table where its entries fit the
registers a lane has for them (`_table_registers`), and reads it where used
otherwise -- and reads every table of a body where used where the body held
spills by the estimate (`abstract_instruction._ell_tables_if_over_budget`).
A read where used indexes its table by a value of the loop
(`multilinear._ell_anchor`), which keeps the compiler from hoisting it too.

The kernels here take no batch flags, as SeisSol's do: a flag mask puts the
product under a guard, which the motion does not take anything out of, so a
flagged kernel reads its tables in the loop either way.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from types import SimpleNamespace

from tensorforge.backend.instructions import abstract_instruction
from tensorforge.backend.instructions.compute import multilinear
from tensorforge.backend.instructions.abstract_instruction import (
    ell_tables_spill)
from tensorforge.backend.instructions.compute.multilinear import (
    _table_registers, ell_tables_held)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import registry
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

N = 9

pytestmark = pytest.mark.usefixtures('one_function', 'per_element')


def premultiplied(per_row, seed=2, k=120, m=36):
    """`R F`, `R` k x m with `per_row` nonzeros a row and `F` m x k with one
    a column: a face matrix multiplied into the one it is applied after, as
    SeisSol's `minusFluxMatrices(j, i)` is `rDivM(i) fPrT(j)` at order 8.
    Six a row of `R` give `neighboringFlux[4]`'s shape -- 17 % nonzero, 28
    to 32 a row at the fullest of each slot of 32 rows -- and four
    `neighboringFlux[0]`'s, 18 to 23."""
    rng = np.random.default_rng(seed)
    r = np.zeros((k, m))
    for i in range(k):
        r[i, rng.choice(m, per_row, replace=False)] = rng.uniform(-1, 1,
                                                                  per_row)
    f = np.zeros((m, k))
    f[rng.integers(0, m, k), np.arange(k)] = rng.uniform(0.25, 1.0, k)
    return r @ f


def product(values, arch='sm_90a', backend='cuda', context=None, **options):
    k = values.shape[0]
    s = Tensor([k, k], Addressing.NONE, BoundingBox([0, 0], [k, k]),
               alias='S', datatype=Datatype.F32, data=values)
    x = Tensor([k, N], Addressing.STRIDED, BoundingBox([0, 0], [k, N]),
               alias='X', datatype=Datatype.F32)
    c = Tensor([k, N], Addressing.STRIDED, BoundingBox([0, 0], [k, N]),
               alias='C', datatype=Datatype.F32)
    generator = Generator(
        [GemmDescr(False, False, SubTensor(s), SubTensor(x), SubTensor(c),
                   alpha=1.0, beta=0.0)],
        context or Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                           options=Options(**options)),
        attrs={})
    generator.generate()
    return generator, (s, x, c)


def table_reads(generator):
    """`(in the batch loop, all)`: how many reads of a table the kernel
    has, and how many of them are in the body of its batch loop."""
    body = generator.get_kernel().split('__global__', 1)[1]
    reads = [m.start() for m in re.finditer(r'\btf_ell[cw]_[0-9a-f]+\[',
                                            body)]
    loop = re.search(r'for \(size_t \w*[bB]atch\w* = [^\n]*\{', body)
    assert loop, 'no batch loop: nothing to hold a table across'
    depth, end = 0, None
    for i in range(loop.end() - 1, len(body)):
        depth += {'{': 1, '}': -1}.get(body[i], 0)
        if depth == 0:
            end = i
            break
    inside = sum(1 for r in reads if loop.end() <= r < end)
    return inside, len(reads)


def entries(generator, lanes=32):
    """The entries a lane reads: the tables' lengths over the lanes, each
    table holding one entry a lane for each of its steps."""
    sizes = [int(n) for n in re.findall(r'\btf_ell[cw]_[0-9a-f]+\[(\d+)\] =',
                                        generator.get_kernel())]
    assert sizes
    return sum(sizes) // lanes


def computed(generator, values, x, c):
    k = values.shape[0]
    lanes, mults = kernel_eval.launch_geometry(generator.get_launcher())
    mem = kernel_eval.evaluate_wave(generator.get_kernel(), lanes, seed=5,
                                    globals_only=True, mults=mults)
    seed = kernel_eval.Slot(5)
    xx = np.array([[seed.read(x.name, i + j * k) for j in range(N)]
                   for i in range(k)])
    got = np.array([[mem.get((c.name, i + j * k), np.nan) for j in range(N)]
                    for i in range(k)])
    return values @ xx, got


@pytest.fixture(scope='module')
def wide():
    """`neighboringFlux[4]`'s shape, under the default.  Built ahead of the
    tests' own fixtures, so it asks for the one function over one element a
    multiplication itself."""
    return product(premultiplied(6), ceiling_dispatch='off',
                   multi_element='off')


def test_a_wide_table_is_read_where_used(wide):
    generator, _ = wide
    assert entries(generator) > _table_registers(generator._context)
    inside, total = table_reads(generator)
    assert total and inside == total


def test_registers_holds_it_ahead_of_the_loop():
    generator, _ = product(premultiplied(6), ell_tables='registers')
    inside, total = table_reads(generator)
    assert total and inside == 0


def test_a_table_that_fits_is_held():
    """`neighboringFlux[0]`'s shape: 160-odd entries a lane, under 189."""
    generator, _ = product(premultiplied(4))
    assert entries(generator) <= _table_registers(generator._context)
    inside, total = table_reads(generator)
    assert total and inside == 0


def test_memory_reads_even_one_that_fits_where_used():
    generator, _ = product(premultiplied(4), ell_tables='memory')
    inside, total = table_reads(generator)
    assert total and inside == total


def anchored_reads(generator):
    """`(anchored, all)`: how many of the table reads in the batch loop index
    their table by a value defined in the loop -- the lane plus the loop's
    zero (`multilinear._ell_anchor`), not the lane alone, which is a value
    of the kernel and leaves the read loop-invariant."""
    body = generator.get_kernel().split('__global__', 1)[1]
    loop = re.search(r'for \(size_t \w*[bB]atch\w* = [^\n]*\{', body)
    inner = body[loop.end():]
    defined = set(re.findall(r'\b(v\d+_\w+) = ', inner))
    reads = re.findall(r'\btf_ell[cw]_[0-9a-f]+\[\(?(v\d+_\w+)', inner)
    return sum(1 for v in reads if v in defined), len(reads)


def test_a_read_where_used_indexes_its_table_by_the_loop():
    """ptxas takes a read whose address is the lane and a constant out of
    the loop again, pinned to its step or not: SeisSol's viscoelastic flux
    at order 7 (`localFluxExt[0]`, single) spilled 80 B so on sm_90a, 32
    held, and none with every read indexed by the lane and `batchId0 >>
    63`."""
    generator, _ = product(premultiplied(4), ell_tables='memory')
    anchored, total = anchored_reads(generator)
    assert total and anchored == total
    assert '>> 63' in generator.get_kernel()


def test_a_held_read_is_not():
    generator, _ = product(premultiplied(4), ell_tables='registers')
    assert '>> 63' not in generator.get_kernel()
    assert anchored_reads(generator) == (0, 0)


def test_without_the_anchor_the_pin_keeps_it_in_the_loop(monkeypatch):
    """A body that names no batch index has no anchor (`_ell_anchor`), and
    then the pin is what keeps a read where used at its step: TensorForge's
    own motion takes a movable one ahead of the loop."""
    monkeypatch.setattr(multilinear, '_ell_anchor', lambda writer: None)
    generator, _ = product(premultiplied(4), ell_tables='memory')
    inside, total = table_reads(generator)
    assert total and inside == total
    assert '>> 63' not in generator.get_kernel()


@pytest.mark.parametrize('held', [True, False])
def test_auto_decides_at_exactly_the_entries_a_lane_reads(monkeypatch, held):
    """A budget of exactly the lane's entries holds them, one less does
    not: what the plan counts is every entry of both tables."""
    first, _ = product(premultiplied(4), ell_tables='registers')
    need = entries(first)
    monkeypatch.setattr(multilinear, '_table_registers',
                        lambda context: need if held else need - 1)
    generator, _ = product(premultiplied(4))
    inside, total = table_reads(generator)
    assert total and inside == (0 if held else total)


def test_the_numbers_do_not_depend_on_where_the_table_is(wide):
    generator, (_, x, c) = wide
    want, got = computed(generator, premultiplied(6), x, c)
    assert np.max(np.abs(got - want)) < 1e-5 * np.max(np.abs(want))
    held, (_, x, c) = product(premultiplied(6), ell_tables='registers')
    want, again = computed(held, premultiplied(6), x, c)
    assert np.array_equal(got, again)


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a', 'sm_120'])
def test_nvidia_gives_a_table_what_ptxas_leaves_over_its_baseline(arch):
    """255 registers a thread, 66 of which ptxas needs whatever the body
    (`PTXAS_NEED`)."""
    context = Context(arch=arch, backend='cuda', fp_type=Datatype.F32,
                      options=Options())
    assert _table_registers(context) == 189


@pytest.mark.parametrize('arch, backend', [('gfx942', 'hip'),
                                           ('gfx1150', 'hip'),
                                           ('pvc', 'oneapi')])
def test_elsewhere_nothing_is_known(arch, backend):
    context = Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                      options=Options())
    assert _table_registers(context) is None


@pytest.mark.parametrize('arch', ['gfx942', 'gfx1150'])
def test_and_a_wide_table_is_held_there_as_it_always_was(arch):
    generator, _ = product(premultiplied(6), arch=arch, backend='hip',
                           ell_gather=64)
    inside, total = table_reads(generator)
    assert total and inside == 0


def test_the_decision():
    assert ell_tables_held('auto', 189, 189)
    assert not ell_tables_held('auto', 190, 189)
    assert ell_tables_held('auto', 10_000, None)
    assert ell_tables_held('registers', 10_000, 1)
    assert not ell_tables_held('memory', 1, 189)
    # Built again because holding took the body over the budget: read where
    # used, whatever the entries -- and only where there is a budget.
    assert not ell_tables_held('auto', 1, 189, where_used=True)
    assert ell_tables_held('auto', 1, None, where_used=True)
    assert ell_tables_held('registers', 1, 189, where_used=True)
    with pytest.raises(ValueError):
        ell_tables_held('shared', 1, 189)


def budget_of(capacity):
    """A register budget of `capacity` bytes a lane, in place of the
    target's (`abstract_instruction.register_budget`)."""
    return lambda context, lanes=None: SimpleNamespace(capacity=capacity)


def test_a_body_spills_past_the_estimates_error():
    """By the estimate, ptxas's need past the file by more than the 29
    registers it is off on average: 140 B of the model's over the 910 B a
    lane has on NVIDIA.  SeisSol's, as measured: `neighboringFlux[0]` of the
    premultiplied flux at order 8 (1262 B) and its derivative with one table
    held (1089 B) spilled; elastic order 6 `localFlux[0]` in double (914 B)
    and the neighbor flux not premultiplied at order 8 (899 B) did not."""
    assert not ell_tables_spill(1049, 910)
    assert ell_tables_spill(1050, 910)
    assert ell_tables_spill(1262, 910) and ell_tables_spill(1089, 910)
    assert not ell_tables_spill(914, 910) and not ell_tables_spill(899, 910)


@pytest.mark.parametrize('capacity, inside', [(64, 'all'), (1 << 20, 'none')])
def test_a_held_table_that_takes_the_body_over_the_budget_is_read_where_used(
        monkeypatch, capacity, inside):
    """`neighboringFlux[0]`'s shape, held under `auto` by its entries:
    built again with its table read where used where the finished body
    spills by the estimate, and left held where it does not."""
    monkeypatch.setattr(abstract_instruction, 'register_budget',
                        budget_of(capacity))
    # Without the build that reads the operands again, which would build it
    # a second time too, flag and all (`_reread_if_over_budget`).
    generator, _ = product(premultiplied(4), reread_over_budget=False)
    reads_inside, total = table_reads(generator)
    assert total and reads_inside == (total if inside == 'all' else 0)


def comparable(text):
    """A kernel without its comments and its name, its values numbered in
    the order they appear: what two builds alike but for their options line
    have alike -- a body built a second time names its values on from where
    the first one stopped."""
    order = {}

    def renumber(m):
        return f'v{order.setdefault(m.group(1), len(order))}_{m.group(2)}'
    text = re.sub(r'kernel_[0-9a-f]{16}', 'KERNEL', text)
    return [re.sub(r'\bv(\d+)_(\w+)', renumber, line)
            for line in text.splitlines()
            if not line.strip().startswith('//')]


def test_the_second_build_is_the_one_memory_makes(monkeypatch):
    monkeypatch.setattr(abstract_instruction, 'register_budget',
                        budget_of(64))
    rebuilt, _ = product(premultiplied(4), reread_over_budget=False)
    asked, _ = product(premultiplied(4), ell_tables='memory',
                       reread_over_budget=False)
    assert comparable(rebuilt.get_kernel()) == comparable(asked.get_kernel())


def test_a_second_build_that_peaks_no_lower_is_dropped(monkeypatch):
    """Where the tables are not live at the body's peak, reading them where
    used takes nothing off it -- SeisSol's viscoelastic derivative at order
    7 peaks alike either way -- and the body keeps them held."""
    monkeypatch.setattr(abstract_instruction, 'body_pressure',
                        lambda context, body, simd, lanes=None: (4096, [4096]))
    generator, _ = product(premultiplied(4), reread_over_budget=False)
    inside, total = table_reads(generator)
    assert total and inside == 0


def test_registers_is_never_built_again(monkeypatch):
    monkeypatch.setattr(abstract_instruction, 'register_budget',
                        budget_of(64))
    generator, _ = product(premultiplied(4), ell_tables='registers')
    inside, total = table_reads(generator)
    assert total and inside == 0


def test_and_off_nvidia_nothing_is_built_again(monkeypatch):
    monkeypatch.setattr(abstract_instruction, 'register_budget',
                        budget_of(64))
    generator, _ = product(premultiplied(6), arch='gfx942', backend='hip',
                           ell_gather=64)
    inside, total = table_reads(generator)
    assert total and inside == 0


def test_the_second_build_does_not_outlast_its_body(monkeypatch):
    """The flag that builds a body again is the body's: a kernel built
    after it on the same context holds what fits."""
    context = Context(arch='sm_90a', backend='cuda', fp_type=Datatype.F32,
                      options=Options())
    monkeypatch.setattr(abstract_instruction, 'register_budget',
                        budget_of(64))
    first, _ = product(premultiplied(4), context=context)
    assert table_reads(first)[0] == table_reads(first)[1]
    monkeypatch.setattr(abstract_instruction, 'register_budget',
                        budget_of(1 << 20))
    second, _ = product(premultiplied(4), context=context)
    assert table_reads(second)[0] == 0


def test_the_option():
    opt = registry()['ell_tables']
    assert opt.default == 'auto'
    assert opt.read(' Memory ', 'TF_ELL_TABLES') == 'memory'
    with pytest.raises(ValueError):
        opt.read('constant', 'TF_ELL_TABLES')

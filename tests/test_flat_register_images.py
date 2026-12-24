# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A register image filled flat from packed storage, read at a row a lane
picks for itself.

An element's operand stored sparse that a product reads across the lanes --
it lacks the destination's lead index -- is held in registers on AMD and
under Intel's SPMD lowering: copied flat, in its storage's order
(`MultilinearBuilder._make_load_op`'s `linearize`), and read a fixed entry at
a time, broadcast from the lane that holds it (`Symbol._linear_image_load`).
No lane holds a row of it.  SeisSol's nodal branch selects rows of two such
operands, `T` and `Tinv`, by a constant (`fsgSelectTinvRows x Tinv` in
`fsgKernel`), and two readers read the second operand at a row of each
lane's own: the gather (`_ell_plan`), which took the selection at 32 lanes
in one step for the nest's four, and the identity's diagonal
(`_identity_reduction`).  Every AMD target refused the kernel.  Both decline
such an image now (`_second_operand_flat`) and the products take the DPP
chain, which walks the entries -- the kernel the tree built with
`ell_gather=0`.  On PVC the two-level lead (`Options.lead_split`) reads such
an image with the destination's second axis on two blocks of lanes: a fixed
entry a block (`Symbol._linear_per_block`), where SeisSol's Bernstein
derivative was refused.

The products: `C = S T`, `T` the pattern SeisSol's nodal branch stores `T`
and `Tinv` in (the stress and the velocity block, 45 of 81) and each
element's own; `S` a constant with its numbers -- rows of `T` selected at 32
lanes, the gather's case, or the identity's first rows, the diagonal's.  The
AMD builds run on the host oracle, whose DPP multiply-adds
(`kernel_eval._dpp`) are checked here against `hip.h`'s definitions, against
NumPy and against the CUDA build; NVIDIA holds no such image (`T` is staged
in shared memory there).

And the chain's own walk (`amd.codegen._scalar_chain`).  A flat image holds
every entry its operand stores, and a product may take a part of them: a
window of the contraction, some of the columns.  The entry a lane holds is
then not the count of the products before it, and where the window starts
inside a block of lanes the pattern is not the block's either.  SeisSol's
viscoelastic derivative in one kernel multiplies the anelastic columns of
`dQ` with `ET[9:27, :]` so, and every AMD target took each entry of `ET` into
a wrong column.  CPU only.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import test_multi_element as me
from harness.compare import furthest
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import ListSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.reference import kernel_eval

#: The AMD targets of the suite: CDNA 2 to 4 (DPP blocks in inline
#: assembly), RDNA 3, 3.5 and 4 and gfx12.5 (`hip.h`'s DPP calls).
AMD = ['gfx90a', 'gfx942', 'gfx950', 'gfx1100', 'gfx1150', 'gfx1201',
       'gfx1250', 'gfx1251']

#: The pattern SeisSol's nodal branch stores `T` and `Tinv` in: the stress
#: block and the velocity block.
ENTRIES = ([(i, j) for j in range(6) for i in range(6)]
           + [(i, j) for j in range(6, 9) for i in range(6, 9)])

#: Elements the oracle runs.
COUNT = 3

#: Normwise, an element's output against NumPy's and the CUDA build's: the
#: oracle sums in double precision whatever the kernel's type, so only the
#: order of a row's one or two products can differ.
TOLERANCE = 1e-12


def _selection(rows):
    """`rows` rows of `T` picked as `fsgKernel` picks them -- rows 0, 6, 7
    and 8 in turn -- weighted, and every fourth row with a second entry: a
    row has one or two, the slot five columns, so the gather would take it."""
    values = np.zeros((rows, 9))
    for q in range(rows):
        values[q, (0, 6, 7, 8)[q % 4]] = 1.0 + 0.25 * (q % 3)
        if q % 4 == 0:
            values[q, 3] = -0.5
    return values


def _identity(rows):
    """The identity's first `rows` rows, weighted."""
    values = np.zeros((rows, 9))
    for q in range(rows):
        values[q, q] = 1.0 + 0.5 * q
    return values


def _rows(kind):
    """`C`'s rows: 32 for the selection, where the gather took one step for
    the nest's five; 8 for the identity, more lanes than a read a block of
    lanes at a time takes (`Symbol._linear_per_block`)."""
    return 32 if kind == 'select' else 8


def _product(kind, precision='s', stored='sparse'):
    """`C = S T`: `kind` `select` or `identity` (`_rows`); `T` stored sparse
    in SeisSol's pattern, or `dense` as a box."""
    dtype = me._dtype(precision)
    numbers = (_selection if kind == 'select' else _identity)(_rows(kind))
    rows = numbers.shape[0]
    s = Tensor([rows, 9], Addressing.NONE, BoundingBox([0, 0], [rows, 9]),
               alias='S', datatype=dtype, data=numbers)
    t = Tensor([9, 9], Addressing.PTR_BASED, BoundingBox([0, 0], [9, 9]),
               alias='T', datatype=dtype,
               spp=ListSPP(ENTRIES, [9, 9]) if stored == 'sparse' else None)
    c = Tensor([rows, 9], Addressing.PTR_BASED, BoundingBox([0, 0], [rows, 9]),
               alias='C', datatype=dtype)
    return [GemmDescr(False, False, SubTensor(s), SubTensor(t), SubTensor(c),
                      alpha=1.0, beta=0.0)]


def _built(kind, arch, precision='s', stored='sparse', backend='hip',
           **options):
    return me._generate(_product(kind, precision, stored),
                        me._context(arch, precision, backend=backend,
                                    **options))


def _tables(gen):
    """The gather's tables the kernel defines (`module_tables`)."""
    return sorted(set(re.findall(r'\btf_ell[cw]_[0-9a-f]+\b',
                                 gen.get_kernel())))


def _dpp_products(gen):
    """The fused DPP multiply-adds the kernel issues: calls and the lines of
    blocks of them."""
    return len(re.findall(r'\bfmacdpp\d+\s*<|v_fmac_f\d+_dpp',
                          gen.get_kernel()))


def _without_name(text):
    """A kernel's source but for its name and the options' comment."""
    text = re.sub(r'\bkernel_\w+', 'K', text)
    return re.sub(r'//\s*options:[^\n]*', '', text)


# -- AMD: the selection (fsgKernel's case) ---------------------------------- #

@pytest.mark.parametrize('arch', AMD)
def test_a_selection_of_an_operand_stored_sparse_generates(arch):
    """The gather declines the flat image, and nothing is gathered."""
    gen = _built('select', arch)
    assert _tables(gen) == []
    assert _dpp_products(gen) > 0


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1251'])
def test_and_in_double_precision(arch):
    """The DPP chain's F64 form: `v_fmac_f64_dpp` blocks on CDNA, `hip.h`'s
    double `fmacdpp16` on gfx1251."""
    gen = _built('select', arch, 'd')
    assert _tables(gen) == []
    assert _dpp_products(gen) > 0


@pytest.mark.parametrize('arch', ['gfx942', 'gfx1150'])
def test_it_is_the_kernel_the_tree_built_without_the_gather(arch):
    """What `ell_gather=0` built before: the DPP chain's walk over the
    stored entries, as every product over a sparse operand in registers
    takes on AMD (`_second_operand_is_sparse`)."""
    gen = _built('select', arch)
    off = _built('select', arch, ell_gather=0)
    assert _without_name(gen.get_kernel()) == _without_name(off.get_kernel())


@pytest.mark.parametrize('arch', ['gfx942', 'gfx1150'])
def test_a_dense_operand_in_registers_is_still_gathered(arch):
    """A box image holds the rows in their lanes: the gather reads it."""
    gen = _built('select', arch, stored='dense')
    assert _tables(gen)


# -- the identity's first rows (the diagonal's case) ------------------------ #

@pytest.mark.parametrize('arch,backend', [(a, 'hip') for a in AMD]
                         + [('pvc', 'oneapi')])
def test_the_identity_over_an_operand_stored_sparse_generates(arch,
                                                               backend):
    """The diagonal declines the flat image: every AMD target refused it,
    and on AMD the DPP chain walks the entries."""
    gen = _built('identity', arch, backend=backend)
    assert backend != 'hip' or _dpp_products(gen) > 0


def test_a_dense_operand_still_takes_the_diagonal():
    """A box image holds a lane's own row: the diagonal reads it there, and
    no product broadcasts anything."""
    gen = _built('identity', 'gfx942', stored='dense')
    assert _dpp_products(gen) == 0


# -- NVIDIA: no flat image -------------------------------------------------- #

@pytest.mark.parametrize('kind', ['select', 'identity'])
@pytest.mark.parametrize('arch', ['sm_80', 'sm_90a', 'sm_100a', 'sm_120'])
def test_nvidia_builds_what_it_built_before(arch, kind, monkeypatch):
    """NVIDIA stages the operand in shared memory, where the sparse
    accessor reads it at any index: the decline never fires there, and
    with it switched off the kernel is the same to the byte."""
    from tensorforge.backend.instructions.compute.multilinear import (
        MultilinearInstruction)
    gen = _built(kind, arch, backend='cuda')
    monkeypatch.setattr(MultilinearInstruction, '_second_operand_flat',
                        lambda self: False)
    assert _built(kind, arch, backend='cuda').get_kernel() == gen.get_kernel()


# -- on the oracle --------------------------------------------------------- #

def _on_the_oracle(kind, arch, precision='s', backend='hip'):
    """The build's output `C` for `COUNT` elements, and NumPy's, from one
    memory (`test_multi_element._on_the_oracle`: the stored entries of `T`
    from the oracle's fill, zero elsewhere)."""
    descrs = _product(kind, precision)
    gen = me._generate(descrs, me._context(arch, precision, backend=backend))
    tensors, inputs, _, after = me._on_the_oracle(gen, COUNT)
    want = me._reference(descrs)(inputs, np.zeros((COUNT, _rows(kind), 9)))
    return after(tensors['C']), want


def _worst(got, want):
    return max(furthest(zip(got[e].flat, want[e].flat))
               for e in range(COUNT))


@pytest.mark.parametrize('arch,precision', [(a, 's') for a in AMD]
                         + [('gfx942', 'd'), ('gfx1251', 'd')])
def test_the_selection_computes_on_the_oracle(arch, precision):
    """Against NumPy and against the CUDA build, which reads `T` out of
    shared memory, from one memory."""
    got, want = _on_the_oracle('select', arch, precision)
    assert _worst(got, want) <= TOLERANCE
    cuda, _ = _on_the_oracle('select', 'sm_90a', precision, 'cuda')
    assert _worst(got, cuda) <= TOLERANCE


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150', 'gfx1251'])
def test_the_identity_computes_on_the_oracle(arch):
    got, want = _on_the_oracle('identity', arch)
    assert _worst(got, want) <= TOLERANCE


# -- AMD: a product over a part of the stored entries ----------------------- #

#: SeisSol's `ET`, as its nodal branch stores it: what the three mechanisms of
#: a viscoelastic material, rows 9 to 26, add to the elastic quantities, and
#: their own decay on the diagonal.
SOURCE = ([(9 + 6 * m + i, j) for j in range(3) for m in range(3)
           for i in range(3)]
          + [(9 + 6 * m + j, j) for j in range(3, 6) for m in range(3)]
          + [(j, j) for j in range(9, 27)])

#: `C = A B` with `B` stored sparse and each element's own: its entries, its
#: shape, the steps of the contraction and the columns the product takes, and
#: the alignment in bytes the operand is promised to have.
PARTS = {
    # `dQ[:, 9:27] ET[9:27, :]`: every entry, from step 9 on
    'source': (SOURCE, (27, 27), (9, 27), (0, 27), 0),
    # the velocity block's rows, whose nine entries are stored last
    'steps': (ENTRIES, (9, 9), (6, 9), (0, 9), 0),
    # its columns
    'columns': (ENTRIES, (9, 9), (0, 9), (6, 9), 0),
    # every entry from the first step on, copied several a lane
    'aligned': (SOURCE + ENTRIES, (27, 27), (0, 27), (0, 27), 16),
}


def _part(name, rows, precision):
    entries, shape, (k0, k1), (c0, c1), alignment = PARTS[name]
    entries = sorted(entries, key=lambda entry: entry[::-1])
    dtype = me._dtype(precision)

    def tensor(alias, shape, **stored):
        return Tensor(list(shape), Addressing.PTR_BASED,
                      BoundingBox([0, 0], list(shape)), alias=alias,
                      datatype=dtype, **stored)

    a = tensor('A', (rows, shape[0]))
    b = tensor('B', shape, spp=ListSPP(entries, list(shape)),
               alignment=alignment)
    c = tensor('C', (rows, shape[1]))
    return [GemmDescr(False, False,
                      SubTensor(a, BoundingBox([0, k0], [rows, k1])),
                      SubTensor(b, BoundingBox([k0, c0], [k1, c1])),
                      SubTensor(c, BoundingBox([0, c0], [rows, c1])),
                      alpha=1.0, beta=0.0)]


@pytest.mark.parametrize('arch,precision',
                         [(a, 's') for a in AMD]
                         + [(a, 'd') for a in ('gfx942', 'gfx1201',
                                               'gfx1251')])
@pytest.mark.parametrize('rows', [56, 16])
@pytest.mark.parametrize('name', sorted(PARTS))
def test_a_part_of_the_stored_entries_computes_on_the_oracle(name, rows, arch,
                                                             precision):
    """Each product takes the entry at its step and column, whichever lane
    of whichever slot holds it: over 56 rows, two registers a lane at 32
    lanes, and over 16 at 16 lanes."""
    _, shape, (k0, k1), (c0, c1), _ = PARTS[name]
    gen = me._generate(_part(name, rows, precision),
                       me._context(arch, precision, backend='hip'))
    tensors, inputs, _, after = me._on_the_oracle(gen, COUNT)
    want = np.zeros((COUNT, rows, shape[1]))
    want[:, :, c0:c1] = np.einsum('eik,ekj->eij', inputs['A'][:, :, k0:k1],
                                  inputs['B'][:, k0:k1, c0:c1])
    assert np.abs(want[:, :, c0:c1]).max() > 0
    assert _worst(after(tensors['C']), want) <= TOLERANCE


def test_an_aligned_operand_is_copied_several_entries_a_lane():
    """What the case `aligned` is about: 99 entries promised on sixteen bytes
    go into 16 lanes four a lane, then two, then one, each run into as many
    slots; without the promise one at a time."""
    def widths(name):
        gen = me._generate(_part(name, 16, 's'),
                           me._context('gfx942', 's', backend='hip'))
        return {int(w) for w in re.findall(r'VectorT<float, (\d)>',
                                           gen.get_kernel())}
    assert widths('aligned') == {2, 4}
    assert widths('source') == set()


# -- the oracle's DPP multiply-adds, against hip.h -------------------------- #

def _run_dpp(body, lanes=32, uniform=False):
    """`body` with `a`, `b`, `c` and `d` each lane's own numbers -- or, where
    `uniform`, lane 0's in every lane -- on the oracle: `c` and `d` of each
    lane after it, and the numbers the lanes started from."""
    at = '0' if uniform else 'threadIdx.x'
    src = ('void k() {\n'
           f'  float a = m1[{at}];\n'
           f'  float b = m2[{at}];\n'
           f'  float c = m3[{at}];\n'
           f'  float d = m4[{at}];\n'
           + body
           + '  m0[threadIdx.x] = c;\n'
           '  m5[threadIdx.x] = d;\n'
           '}\n')
    mem = kernel_eval.evaluate_wave(src, lanes, seed=11, globals_only=True)
    seed = kernel_eval.Slot(11)
    inputs = {name: [seed.read(name, 0 if uniform else t)
                     for t in range(lanes)]
              for name in ('m1', 'm2', 'm3', 'm4')}
    return ([mem[('m0', t)] for t in range(lanes)],
            [mem[('m5', t)] for t in range(lanes)], inputs)


@pytest.mark.parametrize('step,row', [(16, 5), (8, 6), (4, 2)])
def test_a_dpp_call_reads_its_lane_of_the_row(step, row):
    """`fmacdpp{step}<row>(c, a, b)`: `c += a b`, `a` as lane `row` of the
    caller's quad, group of eight or row of sixteen holds it (`hip.h`:
    `quad_perm:[n,n,n,n]`, `dpp8`, `row_newbcast`/`row_share`)."""
    c, _, x = _run_dpp(f'  tensorforge::fmacdpp{step}<{row}>(c, a, b);\n')
    for t in range(32):
        source = (t // step) * step + row
        assert c[t] == pytest.approx(x['m3'][t] + x['m1'][source] * x['m2'][t],
                                     rel=1e-15)


#: A block as `dpp_block.render` writes one: the row broadcast, a wait, the
#: quad's broadcast of the accumulator the first wrote, then a broadcast of
#: an accumulator into itself.
_BLOCK = ('  asm("s_nop 1\\n\\t"\n'
          '  "v_fmac_f32_dpp %0, %2, %3 row_newbcast:3 row_mask:0xf '
          'bank_mask:0xf bound_ctrl:1\\n\\t"\n'
          '  "s_nop 1\\n\\t"\n'
          '  "v_fmac_f32_dpp %1, %0, %3 quad_perm:[1,1,1,1] row_mask:0xf '
          'bank_mask:0xf bound_ctrl:1\\n\\t"\n'
          '  "v_fmac_f32_dpp %1, %1, %2 row_newbcast:12 row_mask:0xf '
          'bank_mask:0xf bound_ctrl:1\\n\\t"\n'
          '  "s_nop 1\\n\\t"\n'
          '  : "+&v"(c), "+&v"(d)\n'
          '  : "v"(a), "v"(b)\n'
          '  );\n')


def test_a_dpp_block_runs_its_lines_in_order_for_every_lane_at_once():
    """Each line reads what every lane held before it: the second line the
    first's sums, the third the second's -- a lane's own accumulator, read
    by the others before any of them writes it."""
    c, d, x = _run_dpp(_BLOCK)
    a, b = x['m1'], x['m2']
    first = [x['m3'][t] + a[(t // 16) * 16 + 3] * b[t] for t in range(32)]
    second = [x['m4'][t] + first[(t // 4) * 4 + 1] * b[t] for t in range(32)]
    third = [second[t] + second[(t // 16) * 16 + 12] * a[t]
             for t in range(32)]
    assert c == pytest.approx(first, rel=1e-15)
    assert d == pytest.approx(third, rel=1e-15)


def test_a_line_reads_its_own_accumulator_before_any_lane_writes_it():
    """Every lane alike: a line that broadcasts the accumulator it writes
    reads lane 12's sum as it was, in lanes 13 to 15 too, where a lane by
    lane update would have handed them lane 12's new one."""
    _, d, x = _run_dpp(_BLOCK, uniform=True)
    a, b, c0, d0 = (x[n][0] for n in ('m1', 'm2', 'm3', 'm4'))
    first = c0 + a * b
    second = d0 + first * b
    assert d == pytest.approx([second + second * a] * 32, rel=1e-15)


def test_a_dpp_read_of_a_lane_that_does_not_run_it_aborts():
    """Lanes 0 to 7 read lane 12, which the branch leaves out: no value."""
    with pytest.raises(kernel_eval.Abort, match='does not run it'):
        _run_dpp('  if (threadIdx.x < 8) {\n'
                 '    tensorforge::fmacdpp16<12>(c, a, b);\n'
                 '  }\n')


# -- PVC: the two-level lead ------------------------------------------------ #

def _split():
    """A 16-row product, which sets 16 lanes, and `C = A T` over 8 rows: on
    PVC the two-level lead puts `C`'s columns on two blocks of 8 lanes, and
    `T`, a flat image, is read at the column of each lane's block."""
    dtype = Datatype.F32
    t = Tensor([9, 9], Addressing.PTR_BASED, BoundingBox([0, 0], [9, 9]),
               alias='T', datatype=dtype, spp=ListSPP(ENTRIES, [9, 9]))

    def element(alias, rows, cols=9):
        return Tensor([rows, cols], Addressing.PTR_BASED,
                      BoundingBox([0, 0], [rows, cols]), alias=alias,
                      datatype=dtype)
    return [GemmDescr(False, False, SubTensor(element('E', 16)),
                      SubTensor(element('F', 9)),
                      SubTensor(element('X', 16)), alpha=1.0, beta=0.0),
            GemmDescr(False, False, SubTensor(element('A', 8)), SubTensor(t),
                      SubTensor(element('C', 8)), alpha=1.0, beta=0.0)]


def _entries_read(kernel):
    """What each per-block read of the flat image takes, decoded from the
    SYCL source: `[(entry for block 1, entry for block 0), ...]`, an entry
    `(row, column)` of `T` -- through the fill (`rI[s] = glb[o + lane]`) and
    the slot read, or from the value itself where no slot stands in between,
    and the lane it is broadcast from -- and the selects' own conditions."""
    fills = {}
    for name, offset in re.findall(
            r'float (v\d+_lin) = glb_m\d+\[(\d+) \+ ', kernel):
        fills[name] = int(offset)
    slots = {}
    for array, slot, name in re.findall(r'(r\d+)\[(\d+)\] = (v\d+_lin);',
                                        kernel):
        slots[(array, int(slot))] = fills[name]
    held = {name: slots[(array, int(slot))] for name, array, slot in
            re.findall(r'float (v\d+_data) = (r\d+)\[(\d+)\];', kernel)
            if (array, int(slot)) in slots}
    held.update(fills)
    casts = {name: held[src] + int(lane) for name, src, lane in re.findall(
        r'float (v\d+_bc) = sycl::group_broadcast\(item\.get_sub_group\(\), '
        r'(v\d+_(?:data|lin)), (\d+)\);', kernel) if src in held}
    owns = dict(re.findall(r'bool (v\d+_own) = (v\d+_lead == \d+);', kernel))
    picks = re.findall(r'\((v\d+_own) \? (v\d+_bc) : (v\d+_bc)\)', kernel)
    return ([(ENTRIES[casts[one]], ENTRIES[casts[zero]]) for _, one, zero
             in picks], {owns.get(own) for own, _, _ in picks})


def test_a_two_level_lead_reads_the_flat_image_a_block_at_a_time():
    """Each read of `T` is one broadcast a block of lanes and a select by
    the lane's block: block 1 takes the column one past block 0's, of the
    same row -- where both are stored.  `T`'s stress block holds nothing in
    the velocity block's rows, and those products are left out."""
    gen = me._generate(_split(), me._context('pvc', 's', backend='oneapi'))
    kernel = gen.get_kernel()
    pairs, owns = _entries_read(kernel)
    assert pairs
    for (row1, col1), (row0, col0) in pairs:
        assert row1 == row0 and col0 % 2 == 0 and col1 == col0 + 1
    # The select is the lane's block, compared with block 1.
    assert len(owns) == 1 and next(iter(owns)).endswith('== 1')
    blocks = re.findall(r'int32_t (v\d+_lead) = \(item\.get_local_id\(2\) / '
                        r'8\) % 2;', kernel)
    assert next(iter(owns)).startswith(tuple(blocks))

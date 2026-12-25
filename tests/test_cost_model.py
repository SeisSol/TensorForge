# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The cost model counts what it says it counts.

Unlike the diagnostics in `test_tools.py`, these are not smoke tests.  A flop
count is a number a roofline divides by, so a model that is quietly off by the
destination's own elements produces a plot that is wrong everywhere and looks
right everywhere -- and nobody re-derives an arithmetic intensity they have no
reason to doubt.  Every convention the model chose is pinned here with the
figure it produces, so changing the convention costs a visible test edit.

Host-only throughout: no GPU, no toolchain, no code generation.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
from pathlib import Path

import numpy as np
import pytest

from tensorforge.analysis.cost import (
    Cost, descr_cost, least_flops, list_cost, list_element_bytes, list_flops)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import (BoundingBoxSPP, FullSPP, ListSPP,
                                           MaskSPP, NonzeroSPP)
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"


def _case(rel: str):
    path = CASES / rel
    spec = importlib.util.spec_from_file_location(f"cost_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def _cost_of(rel: str) -> Cost:
    mod = _case(rel)
    return list_cost(mod.descr_list(), batch=getattr(mod, "BATCH", 8),
                     datatype=mod.DTYPE)


def _tensor(name, shape, addressing=Addressing.STRIDED, dt=Datatype.F32,
            is_tmp=False):
    return Tensor(list(shape), addressing,
                  BoundingBox([0] * len(shape), list(shape)),
                  alias=name, datatype=dt, is_tmp=is_tmp)


# -- arithmetic ------------------------------------------------------------- #

def test_dense_gemm_is_not_two_m_n_k():
    """`2*M*N*K` is the figure everyone quotes, and it is one add too many.

    A GEMM with `beta == 0` writes its first term instead of adding it, so the
    adds are `M*N*(K-1)`, not `M*N*K`.  For 16x16x16 that is 3840 rather than
    4096 -- six percent, which is under the noise of a timing run and exactly
    large enough to make a roofline point sit somewhere it should not.

    Pinned rather than derived from a formula in the test: a test that recomputes
    the model's own arithmetic agrees with it by construction.
    """
    cost = _cost_of("square_notrans.py")          # 16x16x16, BATCH = 4
    assert cost.mults == 16 * 16 * 16 * 4 == 16384
    assert cost.adds == 16 * 16 * 15 * 4 == 15360
    assert cost.flops == 31744
    assert cost.flops < 2 * 16 * 16 * 16 * 4


def test_accumulation_pays_for_the_destination_it_reads_back():
    """`add=True` reads the destination, so every point is an add.

    The complement of the test above, and the reason the model asks the
    descriptor rather than assuming: the same shapes cost different adds
    depending on a flag, and the difference is exactly the output volume.
    """
    a = SubTensor(_tensor("A", [8, 8]))
    b = SubTensor(_tensor("B", [8, 8]))
    c = SubTensor(_tensor("C", [8, 8]))
    target, permute = [[0, -1], [-1, 1]], [[0, 1], [0, 1]]

    assign = descr_cost(MultilinearDescr(c, [a, b], target, permute, add=False))
    accum = descr_cost(MultilinearDescr(
        SubTensor(_tensor("C", [8, 8])),
        [SubTensor(_tensor("A", [8, 8])), SubTensor(_tensor("B", [8, 8]))],
        target, permute, add=True))

    assert accum.adds - assign.adds == 8 * 8
    assert accum.mults == assign.mults


def test_accumulation_reads_the_destination_back_from_memory():
    """`add=True` moves the destination twice: read back, then written.

    The bytes side of the test above.  The descriptor's flag decides it, not
    the tensor's data-flow direction: SeisSol's volume accumulates into `Q`
    in every descriptor that writes it, which leaves `Q` a `SINK`, and its
    reads do not list it -- counted from the reads alone, the order-6 volume
    in single precision moved 4212 bytes an element instead of 6192.
    """
    target, permute = [[0, -1], [-1, 1]], [[0, 1], [0, 1]]

    def c_traffic(add):
        cost = descr_cost(MultilinearDescr(
            SubTensor(_tensor("C", [8, 8])),
            [SubTensor(_tensor("A", [8, 8])), SubTensor(_tensor("B", [8, 8]))],
            target, permute, add=add))
        return next(t for t in cost.tensors if t.name == "C")

    assign, accum = c_traffic(False), c_traffic(True)
    assert (assign.read, assign.write) == (0, 8 * 8 * 4)
    assert (accum.read, accum.write) == (8 * 8 * 4, 8 * 8 * 4)


def test_alpha_is_one_multiply_per_output_element():
    """A scalar operand does not multiply once per contraction point.

    `GemmDescr` injects alpha as an operand with `Addressing.SCALAR`, so a
    model that counted `len(ops) - 1` multiplies per point would charge a 9x9x9
    kernel 1458 multiplies where 810 is the work.  `alpha * sum(...)` and
    `sum(alpha * ...)` are the same value and no implementation worth measuring
    picks the second.
    """
    cost = _cost_of("csa_alpha.py")               # 9x9x9, alpha != 1, BATCH = 4
    assert cost.mults == (9 * 9 * 9 + 9 * 9) * 4 == 3240


def test_transcendentals_are_reported_and_not_summed_into_flops():
    """`sqrt` has no flop count, because its cost is the target's, not the
    operation's.  Reported separately so a caller may weight it having decided
    what the weight is."""
    cost = _cost_of("elementwise/sqrt.py")        # 16x16, BATCH = 4
    assert cost.transcendental == 16 * 16 * 4
    assert cost.flops == 0


def test_a_max_reduction_computes_no_arithmetic():
    """`max` is work and is not arithmetic.

    Bucketing it as an add would give a max-reduction the same arithmetic
    intensity as a sum-reduction over the same data, which is the one thing a
    roofline of the two is asked to distinguish.
    """
    cost = _cost_of("reduction/max_axis.py")
    assert cost.flops == 0
    assert cost.nonarith > 0
    assert _cost_of("reduction/sum_axis.py").adds > 0


# -- traffic ---------------------------------------------------------------- #

def test_batch_constant_operand_is_not_scaled_by_the_batch():
    """`Addressing.NONE` shares one storage block across the batch.

    The kernel-side pointer skips the `batchId * volume` term and the host
    allocates once (`driver_emit.py`), so scaling it by the batch would report
    a SeisSol operator matrix as the dominant traffic of every kernel that
    touches one -- and at production batch sizes that error is four orders of
    magnitude.
    """
    cost = _cost_of("addressing_none.py")         # A is NONE, B/C strided
    by_name = {t.name: t for t in cost.tensors}
    assert by_name["A"].per_batch is False
    assert by_name["B"].per_batch is True
    # 16x16 floats: one copy of A, four each of B and C.
    assert cost.bytes == 1024 + 4 * 1024 + 4 * 1024


def test_temporaries_move_no_bytes():
    """A tensor marked `is_tmp` lives in shared memory or registers for the
    life of the kernel and never reaches global memory.  Counting it would make
    the model incomparable with the DRAM counters it exists to be compared
    against."""
    mod = _case("mixed/ml_then_ew.py")
    names = {t.name for t in list_cost(mod.descr_list(), batch=mod.BATCH,
                                       datatype=mod.DTYPE).tensors}
    assert "TMP" not in names
    assert {"A", "B", "C"} <= names


def test_two_windows_of_one_tensor_unite_rather_than_take_the_larger():
    """The mutation this guards: `max(prev.read, t.read)` instead of a union.

    Two descriptors reading disjoint windows of one operand move their union.
    Taking the larger is right whenever one window contains the other, which is
    every case in the corpus -- so this is built rather than borrowed, and it is
    the one shape where the cheap answer is wrong.
    """
    big = _tensor("BIG", [16, 16])
    left = SubTensor(big, BoundingBox([0, 0], [8, 16]), [0, 0])
    right = SubTensor(big, BoundingBox([0, 0], [8, 16]), [8, 0])
    target, permute = [[0, -1], [-1, 1]], [[0, 1], [0, 1]]

    descrs = [
        MultilinearDescr(SubTensor(_tensor("O1", [8, 16])),
                         [left, SubTensor(_tensor("W", [16, 16]))],
                         target, permute),
        MultilinearDescr(SubTensor(_tensor("O2", [8, 16])),
                         [right, SubTensor(_tensor("W", [16, 16]))],
                         target, permute),
    ]
    big_traffic = {t.name: t for t in list_cost(descrs).tensors}["BIG"]
    assert big_traffic.read == 16 * 16 * 4, (
        "the two 8x16 windows united to something other than the whole 16x16 "
        "tensor")


def test_scalar_operands_move_no_bytes():
    """An alpha is a literal at the call site, not a buffer."""
    cost = _cost_of("csa_alpha.py")
    assert all(t.name in {"A", "B", "C"} for t in cost.tensors)


def test_sliced_operand_is_charged_for_its_window_not_its_storage():
    """A 16x16 window of a 32x32 operand moves 16x16.

    The bounding box is the full storage -- memory spans `upper - lower` and
    address 0 is `lower` -- while the window is a slicing offset, so a model
    reading the tensor's own extent would charge four times the traffic.
    """
    cost = _cost_of("slicing/inner_region.py")
    by_name = {t.name: t for t in cost.tensors}
    assert by_name["A"].stored == 32 * 32
    # A per-tensor entry is per batch element; `Cost.read_bytes` is where the
    # batch enters, because that is where `per_batch` is known to apply.
    assert by_name["A"].read == 16 * 16 * 4
    assert cost.read_bytes == (16 * 16 + 16 * 8) * 4 * 4


def test_sparsity_is_recorded_and_not_applied():
    """Which structurally-zero entries get elided is the backend's decision
    and the block shape's, so the density is on the record and the flop count
    stays dense.  A model that applied it would attribute a code-generation
    choice to the operation."""
    cost = _cost_of("sparsity_band.py")
    banded = {t.name: t for t in cost.tensors}["B"]
    assert banded.density < 1.0
    assert cost.flops == _cost_of("square_notrans.py").flops


def test_a_stored_zero_is_not_a_structural_zero():
    """A tensor has two patterns and they disagree.

    `spp` says which entries are *stored* and where; an operator stored dense
    over its bounding box occupies every cell of it and is still mostly zero.
    Conflating the two would force a choice between addressing the operand
    wrongly and counting it wrongly, so the derived pattern refuses to give
    an address at all.
    """
    data = np.zeros((4, 3))
    data[0, 0] = data[1, 1] = data[3, 2] = 1.0
    t = Tensor([4, 3], Addressing.STRIDED, BoundingBox([0, 0], [4, 3]),
               alias="K", data=data, datatype=Datatype.F32)

    assert t.is_dense() and t.spp.count_nz() == 12     # stored dense
    assert t.nonzero_pattern.count_nz() == 3           # and mostly zero
    assert t.nonzero_density() == 0.25
    assert t.storage_elements() == 12                  # the buffer is unchanged
    with pytest.raises(NotImplementedError):
        t.nonzero_pattern.linear_index((0, 0))


def test_an_operand_without_numbers_keeps_the_storage_pattern():
    """Nothing to derive from, so nothing is claimed.

    An operand whose entries arrive at run time may hold anything the shape
    admits, and a count that assumed otherwise would be an invention rather
    than a bound.
    """
    t = _tensor("A", [4, 3])
    assert t.nonzero_pattern is t.spp
    assert t.nonzero_density() == 1.0


def test_a_constant_operands_zeros_leave_the_nonzero_count():
    """The dense count stands and the non-zero count drops.

    Both are wanted: `flops` is what a dense implementation performs and what
    the generator emits today, `nonzero_flops` what the operation needs.  Here
    `B` is 4x4 with only its diagonal occupied, so the contraction has one
    live `k` per output element instead of four -- 16 multiplications against
    64, and no additions at all, because every output point is reached once.
    """
    diag = np.diag(np.ones(4))
    a = SubTensor(_tensor("A", [4, 4]))
    b = SubTensor(Tensor([4, 4], Addressing.NONE,
                         BoundingBox([0, 0], [4, 4]), alias="B",
                         data=diag, datatype=Datatype.F32))
    c = SubTensor(_tensor("C", [4, 4]))
    cost = descr_cost(MultilinearDescr(c, [a, b], [[0, -1], [-1, 1]],
                                       [[0, 1], [0, 1]]))

    assert cost.mults == 64 and cost.adds == 48 and cost.flops == 112
    assert cost.nonzero_mults == 16 and cost.nonzero_adds == 0
    assert cost.nonzero_flops == 16
    assert cost.nonzero_exact


# -- what no build does without --------------------------------------------- #

def _product(dest, left, right, add=False):
    return MultilinearDescr(SubTensor(dest), [SubTensor(left), SubTensor(right)],
                            [[0, -1], [-1, 1]], [[0, 1], [0, 1]], add=add)


def _numbers(name, data):
    """An operator whose numbers the generator has."""
    data = np.asarray(data, dtype=float)
    return Tensor(list(data.shape), Addressing.NONE,
                  BoundingBox([0] * data.ndim, list(data.shape)), alias=name,
                  data=data, datatype=Datatype.F32)


def _holes(name, mask):
    """An element's own numbers, zeros where `mask` is zero."""
    mask = np.asarray(mask, dtype=bool)
    return Tensor(list(mask.shape), Addressing.STRIDED,
                  BoundingBox([0] * mask.ndim, list(mask.shape)), alias=name,
                  spp=MaskSPP(mask), datatype=Datatype.F32)


def test_a_dense_product_cannot_do_without_any_of_its_arithmetic():
    a, b, c = (_tensor(name, [6, 6]) for name in 'ABC')
    for add in (False, True):
        descr = _product(c, a, b, add)
        assert least_flops([descr]) == list_flops([descr]) == (
            6 * 6 * (12 if add else 11))


def test_the_zeros_of_the_operands_are_left_out():
    """One operand's as they are; of both, each one's as if the other had a
    number there, which leaves out more than there is."""
    a, c = _tensor('A', [4, 4]), _tensor('C', [4, 4])
    upper, lower = _holes('B', np.tri(4).T), _holes('L', np.tri(4))
    assert least_flops([_product(c, a, upper)]) == 40 + 40 - 16 == descr_cost(
        _product(c, a, upper)).nonzero_flops
    both = _product(c, lower, upper, add=True)
    assert least_flops([both]) == 2 * (64 - 24 - 24)
    assert descr_cost(both).nonzero_flops == 2 * 30
    # Never less than nothing.
    single = np.zeros((4, 4))
    single[0, 0] = 1
    assert least_flops([_product(c, _holes('L', single),
                                 _holes('B', single))]) == 0


def test_the_zeros_are_those_of_the_window_that_is_read():
    """Two columns by two rows of a triangle: all numbers above its diagonal,
    and none below it."""
    upper = _holes('B', np.tri(4).T)
    for offset, least in (([0, 2], 4 * 2 * 3), ([2, 0], 0)):
        assert least_flops([MultilinearDescr(
            SubTensor(_tensor('C', [4, 2])),
            [SubTensor(_tensor('A', [4, 2])),
             SubTensor(upper, BoundingBox([0, 0], [2, 2]), offset)],
            [[0, -1], [-1, 1]], [[0, 1], [0, 1]])]) == least


def test_a_product_by_one_is_none():
    """Nor one by minus one, of the numbers the generator has: twelve of these
    sixteen take a product, five of them in the first two rows."""
    a, c = _tensor('A', [4, 4]), _tensor('C', [4, 4])
    numbers = np.arange(1., 17).reshape(4, 4)
    numbers[1, 0], numbers[1, 1], numbers[3, 3] = 1, -1, 0
    operator = _numbers('L', numbers)
    assert least_flops([_product(c, operator, a, add=True)]) == 2 * 4 * 12
    for offset, products in (([0, 0], 5), ([2, 0], 7)):
        assert least_flops([MultilinearDescr(
            SubTensor(_tensor('D', [2, 4])),
            [SubTensor(operator, BoundingBox([0, 0], [2, 4]), offset),
             SubTensor(a)],
            [[0, -1], [-1, 1]], [[0, 1], [0, 1]], add=True)]) == (
                2 * 4 * products)


def test_a_product_by_a_number_all_lanes_read_counts_for_nothing():
    """The code spells it out, and of the products by equal ones it holds
    one."""
    a, c = _tensor('A', [4, 4]), _tensor('C', [4, 4])
    assert least_flops([_product(c, a, _numbers('R', 2 + np.eye(4)))]) == 0


def test_what_two_products_have_in_common_counts_once():
    """A build may compute it once.  Of the same numbers alone, though: not
    of a tensor that was written in between, nor of one summed up from
    others."""
    a, b, c, d, e, t, u = (_tensor(name, [6, 6]) for name in 'ABCDETU')
    one = least_flops([_product(c, a, b)])
    assert least_flops([_product(c, a, b), _product(d, a, b)]) == one
    assert least_flops([_product(c, a, b), _product(d, a, e)]) == 2 * one
    assert least_flops([_product(c, a, b), _product(a, e, e),
                        _product(d, a, b)]) == 3 * one
    # Through temporaries that hold the same.
    assert least_flops([_product(t, a, b), _product(c, t, e),
                        _product(u, a, b), _product(d, u, e)]) == 2 * one
    # Not through a sum, whichever term of it the other one holds.
    for first, second in itertools.permutations(((a, b), (d, e))):
        assert least_flops([_product(t, a, b), _product(u, *first),
                            _product(u, *second, add=True), _product(c, t, e),
                            _product(d, u, e)]) == 4 * one + 6 * 6
    # Two operators of the same numbers are one in the code.
    left, same, other = (_numbers(name, first + np.arange(36).reshape(6, 6))
                         for name, first in (('L', 2), ('M', 2), ('N', 3)))
    assert least_flops([_product(c, left, a), _product(d, same, a)]) == one
    assert least_flops([_product(c, left, a), _product(d, other, a)]) == (
        2 * one)


def test_products_of_more_than_two_and_what_is_no_product_count_nothing():
    """In which order three are multiplied is the build's to choose."""
    from tensorforge.generators.descriptions import GridBarrierDescr
    a, b, c, d = (_tensor(name, [6, 6]) for name in 'ABCD')
    three = MultilinearDescr(
        SubTensor(d), [SubTensor(x) for x in (a, b, c)],
        [[0, -1], [-1, -2], [-2, 1]], [[0, 1]] * 3)
    assert list_flops([three]) > 0
    assert least_flops([three]) == least_flops([GridBarrierDescr()]) == 0


def test_a_diagonal_is_no_box_of_entries():
    """What is read of it is six numbers, and which of a box's 36 are zeros
    says nothing about them."""
    a, b, c = (_tensor(name, [6, 6]) for name in 'ABC')
    assert least_flops([MultilinearDescr(
        SubTensor(c), [SubTensor(a), SubTensor(b)], [[0, 0], [0, 1]],
        [[0, 1], [0, 1]])]) == 0


# -- which entries ---------------------------------------------------------- #

def _patterns():
    mask = np.zeros((5, 4), dtype=bool, order='F')
    mask[[0, 1, 2, 4, 4], [1, 1, 3, 0, 3]] = True
    entries = [(4, 3), (0, 1), (2, 3)]
    return dict(full=FullSPP([5, 4]),
                box=BoundingBoxSPP(BoundingBox([1, 0], [4, 3])),
                mask=MaskSPP(mask), list=ListSPP(entries, (5, 4)),
                nonzero=NonzeroSPP(mask))


@pytest.mark.parametrize('name', _patterns())
def test_the_entries_of_a_box_are_those_asked_for_one_by_one(name):
    """In the order of the box, of a box that ends past the tensor too."""
    pattern = _patterns()[name]
    found = 0
    for lower, upper in (((0, 0), (5, 4)), ((1, 1), (5, 4)), ((1, 0), (3, 2)),
                         ((3, 1), (8, 9)), ((2, 2), (2, 4))):
        want = [index for index in itertools.product(*map(range, lower, upper))
                if pattern.is_nz(index)]
        got = pattern.entries_in(lower, upper)
        assert got == want
        assert all(type(i) is int for index in got for i in index)
        assert pattern.count_in(lower, upper) == len(want)
        found += len(want)
    assert found > 5


# -- corpus ----------------------------------------------------------------- #

def test_the_whole_corpus_costs_without_gaps():
    """Every case that constructs gets a full answer.

    `unmodeled` is how the model reports a descriptor shape it cannot count,
    and an entry appearing there is the signal that a new descriptor kind
    landed without one -- which otherwise shows up as a roofline point silently
    sitting at zero.
    """
    costed, gaps = 0, {}
    for path in sorted(CASES.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = _case(str(path.relative_to(CASES)))
        if not hasattr(mod, "descr_list") or not hasattr(mod, "NAME"):
            continue
        try:
            descrs = mod.descr_list()
        except Exception:
            continue          # a case whose descriptors refuse to construct
        cost = list_cost(descrs, batch=getattr(mod, "BATCH", 8),
                         datatype=mod.DTYPE)
        costed += 1
        for reason in cost.unmodeled:
            gaps.setdefault(reason, []).append(mod.NAME)

    assert costed >= 60, f"only {costed} cases costed; the corpus is larger"
    assert not gaps, f"descriptor shapes with no cost model: {gaps}"


def test_the_arithmetic_asked_for_alone_is_the_cost_s():
    """`list_flops` against `list_cost`, over the corpus, list by list and
    descriptor by descriptor: what the generator weighs its decisions by, and
    what a report of the same kernel says."""
    counted = 0
    for path in sorted(CASES.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = _case(str(path.relative_to(CASES)))
        if not hasattr(mod, "descr_list") or not hasattr(mod, "NAME"):
            continue
        try:
            descrs = mod.descr_list()
        except Exception:
            continue          # a case whose descriptors refuse to construct
        each = [descr_cost(d, datatype=mod.DTYPE).flops for d in descrs]
        assert [list_flops([d]) for d in descrs] == each, mod.NAME
        assert list_flops(descrs) == sum(each), mod.NAME
        assert list_flops(descrs) == list_cost(
            descrs, datatype=mod.DTYPE).flops, mod.NAME
        counted += bool(sum(each))
    assert counted >= 60, f"only {counted} cases with arithmetic"
    # No iteration space to count in, and no arithmetic.
    from tensorforge.generators.descriptions import GridBarrierDescr
    assert list_flops([GridBarrierDescr()]) == list_flops([]) == 0


def test_an_elements_bytes_asked_for_alone_are_the_cost_s():
    """`list_element_bytes` against `list_cost`, over the corpus: what one
    more element of the batch moves, and nothing of an operator shared by the
    batch or of a descriptor that has no model."""
    moved = shared = 0
    for path in sorted(CASES.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = _case(str(path.relative_to(CASES)))
        if not hasattr(mod, "descr_list") or not hasattr(mod, "NAME"):
            continue
        try:
            descrs = mod.descr_list()
        except Exception:
            continue          # a case whose descriptors refuse to construct
        one, two = (list_cost(descrs, batch=n, datatype=mod.DTYPE).bytes
                    for n in (1, 2))
        assert list_element_bytes(descrs, mod.DTYPE) == two - one, mod.NAME
        moved += two > one
        shared += two < 2 * one
    assert moved >= 60 and shared >= 20, (moved, shared)
    from tensorforge.generators.descriptions import GridBarrierDescr
    assert list_element_bytes([GridBarrierDescr()]) == 0
    # Index lists that do not line up with the operands leave no iteration
    # space to count in, and `list_cost` states no traffic for them.
    descr = MultilinearDescr(
        SubTensor(_tensor("C", [8, 8])),
        [SubTensor(_tensor("A", [8, 8])), SubTensor(_tensor("B", [8, 8]))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])
    assert list_element_bytes([descr]) == list_cost([descr]).bytes > 0
    descr.target = [[0, -1]]
    assert list_element_bytes([descr]) == list_cost([descr]).bytes == 0


def test_intensity_is_none_rather_than_zero_when_nothing_moves():
    """A division that cannot be done is not a zero.  A caller plotting a
    roofline needs to leave the point out, not put it on the axis."""
    assert Cost().intensity is None


def test_a_missing_datatype_is_refused_rather_than_guessed():
    """A tensor carrying no datatype takes the context's floating-point type,
    which the model has no access to.  Guessing four bytes would halve every
    F64 kernel's traffic and never say so."""
    a = SubTensor(Tensor([8, 8], Addressing.STRIDED,
                         BoundingBox([0, 0], [8, 8]), alias="A"))
    b = SubTensor(Tensor([8, 8], Addressing.STRIDED,
                         BoundingBox([0, 0], [8, 8]), alias="B"))
    c = SubTensor(Tensor([8, 8], Addressing.STRIDED,
                         BoundingBox([0, 0], [8, 8]), alias="C"))
    descr = MultilinearDescr(c, [a, b], [[0, -1], [-1, 1]], [[0, 1], [0, 1]])
    with pytest.raises(ValueError, match="no datatype"):
        descr_cost(descr)
    assert descr_cost(descr, datatype=Datatype.F64).read_bytes == 2 * 8 * 8 * 8


def test_batch_scales_arithmetic_linearly():
    """Trivial, and a model that scaled the traffic and not the flops would
    move every arithmetic intensity by the batch."""
    one = _cost_of("square_notrans.py")
    mod = _case("square_notrans.py")
    ten = list_cost(mod.descr_list(), batch=40, datatype=mod.DTYPE)
    assert ten.flops == 10 * one.flops
    assert ten.bytes == 10 * one.bytes
    assert ten.intensity == pytest.approx(one.intensity)


def test_a_barrier_costs_nothing_and_is_not_a_gap():
    """A cut between sections (`SiblingDescr`) computes nothing, which is
    different from being a descriptor kind the model does not know.

    Both sides are priced at the same batch on purpose.  A case's ``BATCH`` is
    a device-side knob -- the siblings case runs at 96 so its batch loop takes
    more than one trip -- and reading it off each module would scale one side
    of this comparison by a ratio that says nothing about what a cut costs.
    """
    siblings = _case("barrier/siblings_two_gemms.py")
    one = _case("square_notrans.py")
    batch = getattr(one, "BATCH", 8)
    cost = list_cost(siblings.descr_list(), batch=batch, datatype=siblings.DTYPE)
    assert not cost.unmodeled
    assert cost.flops == 2 * list_cost(one.descr_list(), batch=batch,
                                       datatype=one.DTYPE).flops

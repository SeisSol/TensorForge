# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel that arrives as terms rather than as a description.

One route into this side sends a kernel one operation at a time, as the
objects yateto's own codegen works with: a term states its indices, its
memory layout and its equivalent sparsity pattern, and everything a
description would state outright has to be derived from those.  This is the
interface SeisSol generates against.

What is asserted here is that the derivation happens -- the box comes off the
eqspp, a view becomes an offset and marks the operand a slice, a named factor
becomes a scalar operand -- and that a kernel built this way reaches the
emitter, with nothing announcing it and no description ever existing.

The stand-ins below are named after the yateto classes they stand for, since
two of them are told apart by the name of their type.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from tensorforge.common.basic_types import Addressing
from tensorforge.frontend import yateto
from tensorforge.frontend.yateto import TermReader, YatetoFrontend
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.reference import kernel_eval


class _Arch:
    name = "sm_86"
    backend = "cuda"
    typename = "float"
    alignment = 64

    def alignedLower(self, index):
        return index

    def alignedUpper(self, index):
        return index


ARCH = _Arch()


class DenseMemoryLayout:
    """A layout with nothing to say about sparsity."""

    def __init__(self, shape, aligned=False):
        self._shape = tuple(shape)
        self._aligned = aligned

    def shape(self):
        return self._shape

    def bbox(self):
        return [range(0, extent) for extent in self._shape]

    def alignedStride(self):
        return self._aligned

    def storage(self):
        return self


class MemoryLayoutView:
    """A slice of a layout: its own index space, plus the shift onto the base."""

    def __init__(self, base, index, start, end):
        self.base = base
        self.index = index
        self.start = start
        self.end = end

    def shape(self):
        return tuple(extent if i != self.index else self.end - self.start
                     for i, extent in enumerate(self.base.shape()))

    def relidx(self, index):
        return tuple(value if i != self.index else value + self.start
                     for i, value in enumerate(index))

    def alignedStride(self):
        return self.base.alignedStride()

    def storage(self):
        return self.base.storage()


class _Eqspp:
    """The non-zero bounds of a term, inclusive at the upper end as yateto has them."""

    def __init__(self, lower, upper):
        self._bounds = [(lo, hi - 1) for lo, hi in zip(lower, upper)]

    def nnzbounds(self):
        return list(self._bounds)


class _Term:
    def __init__(self, name, indices, memoryLayout, eqspp=None,
                 is_temporary=False, is_compute_constant=False,
                 values=None, addressing=None):
        self.name = name
        self.indices = indices
        self.memoryLayout = memoryLayout
        self.eqspp = eqspp or _Eqspp([0] * len(memoryLayout.shape()),
                                     memoryLayout.shape())
        self.is_temporary = is_temporary
        self.is_compute_constant = is_compute_constant
        self.values = values
        self.addressing = addressing
        self.datatype = None


class _Scalar:
    def __init__(self, name):
        self._name = name
        self.datatype = None

    def name(self):
        return self._name


def _dense(name, shape, **kwargs):
    return _Term(name, "ij"[:len(shape)], DenseMemoryLayout(shape), **kwargs)


def _matmul(extra_ops=(), extra_target=(), extra_permute=()):
    """``C['ij'] = A['ik'] B['kj']``, indexed the way yateto numbers it.

    Non-negative numbers are axes of the result; contracted axes are negative
    and numbered as they are met.  Returned as arguments rather than fed
    somewhere, because the reader and the frontend spell the call differently.
    """
    dest = _Term("C", "ij", DenseMemoryLayout([16, 16]))
    ops = [_Term("A", "ik", DenseMemoryLayout([16, 16])),
           _Term("B", "kj", DenseMemoryLayout([16, 16]))]
    return (dest,
            ops + list(extra_ops),
            [[0, -1], [-1, 1]] + list(extra_target),
            [[0, 1], [0, 1]] + list(extra_permute),
            False)


def test_a_term_becomes_a_multilinear_over_the_box_its_eqspp_marks():
    reader = TermReader(ARCH)
    dest = _Term("C", "ij", DenseMemoryLayout([16, 16]),
                 eqspp=_Eqspp([0, 0], [16, 16]))
    ops = [_Term("A", "ik", DenseMemoryLayout([16, 16]),
                 eqspp=_Eqspp([0, 0], [8, 16])),
           _Term("B", "kj", DenseMemoryLayout([16, 16]))]
    reader.add_operation(dest, ops, [[0, -1], [-1, 1]], [[0, 1], [0, 1]], False)

    descrs, cache = reader.result()
    assert len(descrs) == 1
    descr = descrs[0]
    assert isinstance(descr, MultilinearDescr)
    assert set(cache) == {"A", "B", "C"}
    # the operand runs over what its pattern says is non-zero, not over what
    # the layout stores
    assert list(descr.ops[0].bbox.upper()) == [8, 16]
    assert list(descr.dest.bbox.upper()) == [16, 16]


def test_an_operation_of_terms_runs_unguarded():
    """There is no guard on this route, and no guard means the operation runs.

    Worth stating, because `None` means the opposite one field earlier: a
    description whose condition is `None` names an operation yateto has
    already decided is dead.
    """
    reader = TermReader(ARCH)
    reader.add_operation(*_matmul())
    descrs, _ = reader.result()
    assert descrs[0].condition is None
    assert not descrs[0].guarded()


def test_a_view_becomes_an_offset_and_marks_the_operand_a_slice():
    reader = TermReader(ARCH)
    dest = _Term("C", "ij", DenseMemoryLayout([16, 16]))
    sliced = _Term("A", "ik",
                   MemoryLayoutView(DenseMemoryLayout([16, 16]), 0, 4, 12))
    ops = [sliced, _Term("B", "kj", DenseMemoryLayout([16, 16]))]
    reader.add_operation(dest, ops, [[0, -1], [-1, 1]], [[0, 1], [0, 1]], False)

    descr, = reader.result()[0]
    assert descr.ops[0].offset == [4, 0]
    assert descr.ops[0].sliced
    assert not descr.ops[1].sliced
    # the box stays in the space the operand names; only the address is shifted
    assert list(descr.ops[0].bbox.lower()) == [0, 0]
    assert list(descr.ops[0].bbox.upper()) == [8, 16]


def test_a_slice_starting_at_zero_is_still_a_slice():
    """Its offset is zero, so nothing about the box gives it away."""
    reader = TermReader(ARCH)
    dest = _Term("C", "ij", DenseMemoryLayout([16, 16]))
    ops = [_Term("A", "ik",
                 MemoryLayoutView(DenseMemoryLayout([16, 16]), 0, 0, 8)),
           _Term("B", "kj", DenseMemoryLayout([16, 16]))]
    reader.add_operation(dest, ops, [[0, -1], [-1, 1]], [[0, 1], [0, 1]], False)

    descr, = reader.result()[0]
    assert descr.ops[0].offset == [0, 0]
    assert descr.ops[0].sliced


def test_a_named_factor_arrives_as_a_scalar_operand_over_no_axis():
    reader = TermReader(ARCH)
    reader.add_operation(*_matmul(extra_ops=[_Scalar("alpha")],
                                  extra_target=[[]], extra_permute=[[]]))

    descr, = reader.result()[0]
    assert len(descr.ops) == 3
    assert descr.ops[2].tensor.addressing is Addressing.SCALAR
    assert descr.target[2] == []


def test_a_literal_factor_carries_its_value():
    reader = TermReader(ARCH)
    reader.add_operation(*_matmul(extra_ops=[2.0], extra_target=[[]],
                                  extra_permute=[[]]))

    descr, = reader.result()[0]
    assert descr.ops[2].tensor.addressing is Addressing.SCALAR
    assert descr.ops[2].tensor.get_values() == 2.0


def test_a_temporary_destination_is_not_a_kernel_parameter():
    reader = TermReader(ARCH)
    dest = _Term("tmp", "ij", DenseMemoryLayout([16, 16]), is_temporary=True)
    ops = [_Term("A", "ik", DenseMemoryLayout([16, 16])),
           _Term("B", "kj", DenseMemoryLayout([16, 16]))]
    reader.add_operation(dest, ops, [[0, -1], [-1, 1]], [[0, 1], [0, 1]], False)

    _, cache = reader.result()
    assert cache["tmp"].is_tmp
    assert cache["tmp"].addressing is Addressing.STRIDED


class _Cpp:
    def __init__(self):
        self.lines = []

    def __call__(self, line):
        self.lines.append(line)


class _RoutineCache:
    def __init__(self):
        self.routines = {}

    def addRoutine(self, name, writer):
        self.routines[name] = writer


def test_a_kernel_of_terms_reaches_the_emitter():
    """No call opens such a kernel, so `generate` is what completes it."""
    frontend = YatetoFrontend(ARCH, attrs={})
    frontend.add_linear_operation(*_matmul())

    cpp, cache = _Cpp(), _RoutineCache()
    frontend.generate(cpp, cache)

    assert len(cache.routines) == 1
    assert cpp.lines and any("(" in line for line in cpp.lines)


def test_operations_keep_arriving_until_generate_asks():
    frontend = YatetoFrontend(ARCH, attrs={})
    frontend.add_linear_operation(*_matmul())
    frontend.add_linear_operation(*_matmul())

    descrs, _ = frontend._terms.result()
    assert len(descrs) == 2


def test_a_frontend_that_was_handed_nothing_refuses_to_generate():
    frontend = YatetoFrontend(ARCH, attrs={})
    with pytest.raises(NotImplementedError, match="nothing to build"):
        frontend.generate(_Cpp(), _RoutineCache())


def test_a_kernel_of_terms_is_captured_without_a_description():
    """The capture hook covers both routes, and states which one it saw."""
    recorded = []
    with YatetoFrontend.capture(recorded.append):
        frontend = YatetoFrontend(ARCH, attrs={})
        frontend.add_linear_operation(*_matmul())
        # the second operation arrives after the sink has already been handed
        # the kernel, and still has to show up in what it was handed
        frontend.add_linear_operation(*_matmul())
        frontend.generate(_Cpp(), _RoutineCache())

    item, = recorded
    assert item.description is None
    assert len(item.descrs) == 2
    assert item.name is not None


# -- how the operands of such a kernel are stored ----------------------------- #

#: Rows of a triangular operator, and columns of what it is applied to.
ROWS, COLS = 20, 3


def _triangle(name, start=0):
    """A lower triangular constant, its numbers as yateto holds them: a map
    from coordinates.  Half of its box is empty, which is what a packing
    leaves out."""
    return _Term(name, "ik", DenseMemoryLayout([ROWS, ROWS]),
                 is_compute_constant=True,
                 values={(i, k): 1.0 + ((start + 3 * i + 5 * k) % 17) / 4.0
                         for i in range(ROWS) for k in range(i + 1)})


class _Target(_Arch):
    def __init__(self, name, backend):
        self.name, self.backend = name, backend


def _apply(target, operators):
    """`C = A0 B; C += A1 B; ...` handed over as terms and generated."""
    frontend = YatetoFrontend(target, attrs={})
    for n, operator in enumerate(operators):
        frontend.add_linear_operation(
            _Term("C", "ij", DenseMemoryLayout([ROWS, COLS])),
            [operator, _Term("B", "kj", DenseMemoryLayout([ROWS, COLS]))],
            [[0, -1], [-1, 1]], [[0, 1], [0, 1]], n > 0)
    cache = _RoutineCache()
    with contextlib.redirect_stdout(io.StringIO()):
        frontend.generate(_Cpp(), cache)
    writer, = cache.routines.values()
    return frontend, writer._generator


#: One target of each vendor that would store this operator another way than
#: described; the explicit-SIMD backend reads it as it lies.
TARGETS = [('sm_86', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi')]


@pytest.fixture
def collected():
    """Nothing pending from another test's kernel, and nothing left behind."""
    YatetoFrontend._unclaimed = None
    yield
    YatetoFrontend._unclaimed = None


@pytest.mark.parametrize('operators', [1, 4], ids=['one', 'four'])
@pytest.mark.parametrize('arch,backend', TARGETS, ids=[a for a, _ in TARGETS])
def test_the_operands_of_a_kernel_of_terms_are_read_as_described(
        collected, monkeypatch, arch, backend, operators):
    """A yateto that sends terms never asks how a kernel wants its operands
    stored, so none may be given an order: the host fills the buffer as it
    described it.  Whatever `TF_OPTIONS` says -- the order would be read by
    this kernel and written by nobody."""
    constants = [_triangle(f"A{n}", n) for n in range(operators)]

    # The default would: which is what makes the rest of the test one.
    with monkeypatch.context() as patch:
        patch.setattr(yateto, 'AS_DESCRIBED', {})
        frontend, _ = _apply(_Target(arch, backend), constants)
        assert frontend._rearranged()
        YatetoFrontend._unclaimed = None

    monkeypatch.setenv('TF_OPTIONS', 'prepare_operands=1,pack_operands=runs')
    frontend, generator = _apply(_Target(arch, backend), constants)

    assert not frontend._rearranged()
    for tensor in frontend._emitter.tensors().values():
        assert tensor.storage_order is None and tensor.packing is None
        assert tensor.storage_parts == 1
    # and the kernel behind it is not stopped for an order nobody collected
    _apply(_Target(arch, backend), constants)


def test_a_kernel_of_terms_computes_from_the_operands_as_described(collected):
    """On the host oracle, whose memory holds each operator cell for cell
    where its terms say it lies."""
    constants = [_triangle(f"A{n}", n) for n in range(2)]
    frontend, gen = _apply(_Target('sm_86', 'cuda'), constants)

    tensors = frontend._emitter.tensors()

    def buffer(alias):
        # The oracle runs the first element, and names what its pointer
        # reaches after it.
        tensor = tensors[alias]
        first = '@0' if tensor.addressing is Addressing.PTR_BASED else ''
        return tensor.name + first

    operators = {}
    for term in constants:
        operators[term.name] = np.zeros((ROWS, ROWS))
        for cell, value in term.values.items():
            operators[term.name][cell] = value

    seed = kernel_eval.Slot(5)
    b = np.array([seed.read(buffer("B"), i) for i in range(ROWS * COLS)]
                 ).reshape((ROWS, COLS), order='F')

    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(
        gen.get_kernel(), lanes, seed=5, globals_only=True, mults=mults,
        block=True, preset={buffer(alias): a.flatten(order='F').tolist()
                            for alias, a in operators.items()})
    got = np.array([mem.get((buffer("C"), i), np.nan)
                    for i in range(ROWS * COLS)]).reshape((ROWS, COLS),
                                                          order='F')
    assert np.allclose(got, sum(operators.values()) @ b, rtol=1e-6, atol=1e-6)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""End-to-end runner: one case + one target -> pass/fail."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from tensorforge.common.basic_types import Addressing
from tensorforge.common.context import Context
from tensorforge.common.options import Options
from tensorforge.generators.generator import Generator
from tensorforge.reference.descriptors import multilinear_reference

from . import driver_emit, gpu_detect, layout, oracle
from .buffers import device_buffer, host_array
from .toolchain import BuildInputs, Target, build


@dataclass
class RunResult:
    passed: bool
    max_abs_err: float
    max_rel_err: float
    detail: str           # path to artifacts on failure, empty on success


class CaseError(Exception):
    """A case that cannot be run or compared as it is written."""


def input_seed(name: str, arch: str) -> int:
    """The seed of a case's inputs on a target, the same in every process.

    A digest and not `hash`: Python salts the hash of a string anew in every
    process, and the numbers a run failed on would be gone with it."""
    digest = hashlib.sha256(f"{name}\0{arch}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


# ----------------------------------------------------------------------
# Reference dispatch
# ----------------------------------------------------------------------

def _whole(view) -> bool:
    """Whether a view is all of its tensor: box, storage and index space."""
    t = view.tensor
    whole = ([0] * len(t.shape), [int(s) for s in t.shape])
    return (not getattr(view, "sliced", False)
            and ([int(x) for x in view.bbox.lower()],
                 [int(x) for x in view.bbox.upper()]) == whole
            and ([int(x) for x in t.bbox.lower()],
                 [int(x) for x in t.bbox.upper()]) == whole)


def _reference_for_case(case, inputs: Dict[str, np.ndarray],
                       dest_in: np.ndarray) -> np.ndarray:
    """If the case provides its own ``reference()``, use it; else derive from descr."""
    if hasattr(case, "reference"):
        return case.reference(inputs, dest_in)

    # Auto-reference via the first descr's Multilinear structure.
    from tensorforge.plan.descriptions import MultilinearDescr
    descr_list = case.descr_list()
    if len(descr_list) != 1 or not isinstance(descr_list[0], MultilinearDescr):
        raise RuntimeError(
            "auto-reference only supports a single MultilinearDescr; "
            "give the case an explicit reference(inputs, dest_in) function"
        )
    d = descr_list[0]
    boxed = [v for v in [d.dest] + [o for o in d.ops if hasattr(o, "tensor")]
             if not _whole(v)]
    if boxed:
        # `multilinear_reference` knows no boxes: it contracts whole operands
        # into a whole destination.  That is yateto's `=` only where the boxes
        # are the tensors -- a narrower one is an eqspp window (the rest of
        # the destination zero, the rest of an operand unread) or a slice
        # (the rest of the destination someone else's), and neither is what
        # an einsum over the whole arrays computes.
        raise RuntimeError(
            "auto-reference evaluates whole tensors only; "
            f"{', '.join(v.tensor.alias or '?' for v in boxed)} "
            "view a box of theirs -- give the case an explicit "
            "reference(inputs, dest_in) function"
        )
    # Pull operand arrays by alias. Synthetic scalar operands (e.g. the
    # alpha tensor that GemmDescr injects for alpha != 1) carry their
    # value in op.tensor.data, not in the user-supplied inputs dict.
    operand_arrays = []
    for op in d.ops:
        if op.tensor.addressing == Addressing.SCALAR and op.tensor.has_values():
            val = np.asarray(op.tensor.get_values()).reshape(-1)[0]
            operand_arrays.append(np.array(val, dtype=layout.np_dtype(case.DTYPE)))
            continue
        key = op.tensor.alias
        if key is None or key not in inputs:
            raise RuntimeError(
                f"auto-reference cannot find input for operand alias={op.tensor.alias!r}; "
                "either set alias= on each Tensor or provide reference() yourself"
            )
        operand_arrays.append(inputs[key])
    # `target` alone says which index each dimension of an operand carries:
    # it is what the generator builds its loops from, and a transposed
    # operand is written there.  `permute` repeats the transpose of a
    # `GemmDescr` for the staging, which places an operand by it and computes
    # nothing from it.  `multilinear_reference` transposes by `permute` ahead
    # of `target`, so given both it transposes twice: `A^T B`, `A` 20 by 12
    # and `B` 20 by 16, contracted `A`'s 12 with `B`'s 20.
    return multilinear_reference(
        target=d.target, permute=[list(range(len(t))) for t in d.target],
        add=d.add, operands=operand_arrays, dest_in=dest_in,
    )


# ----------------------------------------------------------------------
# A case's kernel, its inputs and what they come to
# ----------------------------------------------------------------------

def _generate(case, arch: str, backend: str, **options) -> Generator:
    # A case that needs an option turned says so (`OPTIONS`), and a check of
    # its code may ask for more; everything else takes the target's defaults,
    # which is what most cases test.
    ctx = Context(arch=arch, backend=backend, fp_type=case.DTYPE,
                  options=Options(**{**getattr(case, "OPTIONS", {}),
                                     **options}))
    gen = Generator(case.descr_list(), ctx, attrs=getattr(case, "ATTRS", None))
    gen.generate()
    return gen


@dataclass
class Prepared:
    """The operands of a case as its kernel finds them, and what it has to
    leave in the one compared."""
    ops: List[driver_emit.DriverOperand]
    #: Kernel name -> device buffer, before the kernel.
    flats: Dict[str, np.ndarray]
    #: Kernel name -> the operand's own element, which the driver sizes and
    #: reads its file in (`DriverOperand.ctype`); the case's `DTYPE` is the
    #: kernel's.
    elems: Dict[str, object]
    #: The launch's index list, where the kernel reads one.
    indices: Optional[np.ndarray]
    sink: driver_emit.DriverOperand
    expected: np.ndarray
    rtol: Any
    atol: Any


def _prepare(case, gen: Generator, arch: str, batch: int) -> Prepared:
    """The inputs of `case` on `arch` for `batch` elements, drawn from a seed
    of the two (`input_seed`), and the reference over them.  Raises
    `CaseError` where the case leaves open what is compared."""
    dt = case.DTYPE
    tol = getattr(case, "TOL", (1e-5, 1e-5))
    ops_meta = driver_emit.collect_operands(gen, getattr(case, "SCALARS", None))
    rng = np.random.default_rng(input_seed(case.NAME, arch))

    # Optional case-side input domain shaping. The kernel sees the
    # transformed values; the reference reads them from
    # ``inputs_by_alias`` and must therefore use the same domain. The
    # transform writes back through the view, which aliases ``flat`` (see
    # layout.as_strided), so the bytes shipped to the GPU are also the
    # post-transform values. Typical use: clamp away from zero for
    # ``rcp``, force positivity for ``sqrt``/``log``.
    input_transform = getattr(case, "INPUT_TRANSFORM", {})

    # Which buffer is *the* output.  `reference()` returns one array and gets
    # one `dest_in`, so both ends have to name the same operand --- the
    # snapshot handed to the reference and the buffer read back afterwards.
    # Picked independently, one taking the last sink and the other the first,
    # they would agree only while every case has exactly one.
    sinks = [o for o in ops_meta if o.is_sink]
    if not sinks:
        raise CaseError("case has no sink operand -- nothing to compare")
    declared = getattr(case, "OUTPUT", None)
    if declared is not None:
        sink_op = next((o for o in sinks
                        if (o.alias or o.kernel_name) == declared), None)
        if sink_op is None:
            raise CaseError(f"OUTPUT={declared!r} is not a sink of this case; "
                            f"sinks are "
                            f"{[o.alias or o.kernel_name for o in sinks]}")
    elif len(sinks) == 1:
        sink_op = sinks[0]
    else:
        raise CaseError("case writes several tensors "
                        f"({[o.alias or o.kernel_name for o in sinks]}); "
                        "set OUTPUT to the one reference() returns")

    # The launch's index list, where the kernel reads one (`Addressing.
    # INDEXED`): the case's `INDICES(batch)`, or a fixed permutation of the
    # batch -- an order the identity would not catch a kernel ignoring.
    indices = None
    if driver_emit.reads_index_list(ops_meta):
        given = getattr(case, "INDICES", None)
        indices = (np.asarray(given(batch) if callable(given) else given,
                              dtype=np.int64) if given is not None
                   else np.random.default_rng(12345).permutation(batch))
        if indices.shape != (batch,) or indices.min() < 0:
            raise CaseError(f"INDICES gives {indices.shape} entries for a "
                            f"batch of {batch}, or a negative one")

    inputs_by_alias: Dict[str, np.ndarray] = {}
    flats: Dict[str, np.ndarray] = {}
    elems: Dict[str, object] = {}
    dest_in_view = None
    for op in ops_meta:
        if op.is_scalar:
            # Passed by value, the driver's literal (`scalar_value`): no
            # buffer, and nothing the reference is handed.
            continue
        key = op.alias or op.kernel_name
        elems[op.kernel_name] = odt = layout.datatype_of(op.ctype, dt)
        # Batch-constant operands (Addressing.NONE) live in one shared
        # storage block, not (batch, *shape). We still keep the leading
        # ``1`` axis in NumPy so the reference can broadcast it against
        # other (batch, *shape) operands without special-casing.
        op_batch = 1 if op.addressing == "none" else batch
        if op.is_sink and not op.is_source:
            # Numbers in a pure output as well: an accumulation that drops what
            # was there, an assignment that forgets its zeros and a store
            # outside the box all agree with a reference that starts from zero.
            view, _ = layout.make_batch(rng, op.shape, op_batch, odt)
            if op is sink_op:
                dest_in_view = np.array(view, copy=True)   # snapshot pre-kernel
        elif op.is_source and not op.is_sink:
            view, _ = layout.make_batch(rng, op.shape, op_batch, odt)
            if key in input_transform:
                view[...] = input_transform[key](np.asarray(view)).astype(
                    layout.np_dtype(odt), copy=False)
            if op.addressing in ("indexed", "indexed_pointer"):
                # Two entries of the list naming one cell read one cell's
                # data: the first such element's, for the reference too.
                first = {}
                for e, cell in enumerate(indices):
                    view[e] = view[first.setdefault(int(cell), e)]
            inputs_by_alias[key] = np.array(view, copy=True)
        else:
            # SOURCESINK: acts as both input and initial accumulator (beta!=0).
            view, _ = layout.make_batch(rng, op.shape, op_batch, odt)
            if key in input_transform:
                view[...] = input_transform[key](np.asarray(view)).astype(
                    layout.np_dtype(odt), copy=False)
            inputs_by_alias[key] = np.array(view, copy=True)
            if op is sink_op:
                dest_in_view = np.array(view, copy=True)
        flats[op.kernel_name] = device_buffer(op, view, odt, batch, indices)

    expected = _reference_for_case(case, inputs_by_alias, dest_in_view)
    leaves = getattr(case, "LEAVES", None)
    if leaves is not None:
        expected = leaves(gen, expected)
    # A case whose output's size is not known ahead -- a chain of products
    # whose rows grow by orders of magnitude -- states its tolerance as a
    # function of the expected array; `atol` may be an array then, which
    # broadcasts against it.
    rtol, atol = tol(np.asarray(expected)) if callable(tol) else tol
    return Prepared(ops_meta, flats, elems, indices, sink_op,
                    np.asarray(expected), rtol, atol)


def _view_of_sink(prepared: Prepared, buffer: np.ndarray,
                  batch: int) -> np.ndarray:
    """The compared operand's device buffer as `(batch, *shape)`."""
    return host_array(prepared.sink, buffer, batch, prepared.indices)


def _verdict(prepared: Prepared, got: np.ndarray) -> RunResult:
    abs_err = np.abs(np.asarray(got) - prepared.expected)
    denom = np.maximum(np.abs(prepared.expected), 1e-30)
    ok = np.allclose(np.asarray(got), prepared.expected,
                     rtol=prepared.rtol, atol=prepared.atol)
    return RunResult(ok, float(abs_err.max()), float((abs_err / denom).max()),
                     "" if ok else "mismatch")


# ----------------------------------------------------------------------
# A kernel and its driver on a device
# ----------------------------------------------------------------------

def _program(gen, target: Target, cache_root: Path, tensorforge_include: Path,
             batch: int, scalars=None, absent=None, files=None) -> Path:
    """`gen`'s kernel with the correctness driver around it, built or taken
    from the cache.  `scalars` names values of scalars passed at run time,
    `absent` the outputs that some elements leave out, and `files` what is to
    lie beside the kernel, by name."""
    # The generator's target headers: the PVC table may build it with options
    # of its own (`pvc_table`), whose headers the context does not name.
    headers = [*gen.get_target_headers(), *gen.get_helper_headers()]
    return build(BuildInputs(
        workdir=cache_root,
        includes_src="".join(f'#include "{header}"\n' for header in headers),
        kernel_src=gen.get_kernel(),
        header_src=gen.get_header(),
        launcher_src=gen.get_launcher(),
        driver_src=driver_emit.emit(gen, target.backend, default_batch=batch,
                                    scalars=scalars, absent=absent),
        target=target,
        tensorforge_include=tensorforge_include,
        files=files or {},
    ), cache_root)


def _launch(exe: Path, target: Target, ops, buffers: Dict[str, np.ndarray],
            elems: Dict[str, object], batch: int, indices, timeout: float):
    """One run of the driver: `(process, after)`, `after` the device buffer
    of every output by kernel name, none where the driver failed."""
    # A directory of the run's own, separate from the cache of the builds.
    with tempfile.TemporaryDirectory(prefix="tf_run_") as tmp:
        in_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        if indices is not None and driver_emit.reads_index_list(ops):
            (in_dir / "in_elementIndices.bin").write_bytes(
                np.asarray(indices).astype(np.uint32).tobytes())
        for op in ops:
            if not op.is_scalar:
                (in_dir / f"in_{op.kernel_name}.bin").write_bytes(
                    buffers[op.kernel_name].astype(layout.np_export_dtype(
                        elems[op.kernel_name])).tobytes())
        # The only device the driver finds is the target's, as its device 0.
        proc = subprocess.run(
            [str(exe), str(in_dir), str(out_dir), str(batch), "0"],
            capture_output=True, text=True, timeout=timeout, check=False,
            env={**os.environ, **gpu_detect.only(target.vendor,
                                                 target.device_index)})
        after = {}
        if proc.returncode == 0:
            for op in ops:
                if op.is_sink and not op.is_scalar:
                    elem = elems[op.kernel_name]
                    after[op.kernel_name] = np.frombuffer(
                        (out_dir / f"out_{op.kernel_name}.bin").read_bytes(),
                        dtype=layout.np_export_dtype(elem)).astype(
                            layout.np_dtype(elem))
        return proc, after


# ----------------------------------------------------------------------
# Main drivers
# ----------------------------------------------------------------------

def run_case_on_host(case, arch: str = "sm_86", batch: int = 5) -> RunResult:
    """`run_case` without a device: the case's CUDA kernel on the host oracle
    (`oracle.run`), from the inputs, against the reference and within the
    tolerance that the device run has.

    At most `batch` elements, since the oracle interprets every lane of each:
    five are past one block of four multiplications and past two groups of
    two, the odd element of either included.  Raises `kernel_eval.Abort`
    where the kernel leaves what the oracle interprets."""
    batch = min(batch, int(getattr(case, "BATCH", 8)))
    gen = _generate(case, arch, "cuda")
    try:
        prepared = _prepare(case, gen, arch, batch)
    except CaseError as e:
        return RunResult(False, float("inf"), float("inf"), str(e))
    races: List[Any] = []
    strays: List[Any] = []
    after = oracle.run(gen, prepared.ops, prepared.flats, batch,
                       prepared.indices, races, strays=strays)
    result = _verdict(prepared, _view_of_sink(
        prepared, after[prepared.sink.kernel_name], batch))
    if races:
        result.passed = False
        result.detail = f"unordered accesses: {races[:3]}"
    if strays:
        result.passed = False
        result.detail = ("outside the memory of the launch: "
                         + "; ".join(map(str, strays[:3])))
    return result


def run_case(case, target: Target, cache_root: Path,
             tensorforge_include: Path,
             runtime_timeout: float = 60.0) -> RunResult:
    """Generate, build (cached), execute, and compare.

    ``case`` is a loaded module object with the contract described in
    ``tests/README.md`` (``NAME``, ``descr_list()``, ``DTYPE``,
    ``BATCH``, optional ``reference()`` and ``TOL``).
    """
    batch = int(getattr(case, "BATCH", 8))
    gen = _generate(case, target.arch, target.backend)
    # The scalars passed by value the case names (`SCALARS`, by alias), the
    # driver's own numbers for the others.
    exe = _program(gen, target, cache_root, tensorforge_include, batch,
                   scalars=getattr(case, "SCALARS", None))
    try:
        prepared = _prepare(case, gen, target.arch, batch)
    except CaseError as e:
        return RunResult(False, float("inf"), float("inf"), str(e))

    detail_dir = cache_root / "_failures" / f"{case.NAME}-{target.id}"
    try:
        proc, after = _launch(exe, target, prepared.ops, prepared.flats,
                              prepared.elems, batch, prepared.indices,
                              runtime_timeout)
    except subprocess.TimeoutExpired:
        return RunResult(False, float("nan"), float("nan"),
                         f"timeout after {runtime_timeout}s")
    if proc.returncode != 0:
        detail_dir.mkdir(parents=True, exist_ok=True)
        (detail_dir / "stderr.txt").write_text(proc.stderr)
        (detail_dir / "stdout.txt").write_text(proc.stdout)
        return RunResult(False, float("nan"), float("nan"),
                         f"driver exit {proc.returncode}; see {detail_dir}")

    got_view = _view_of_sink(prepared, after[prepared.sink.kernel_name], batch)
    result = _verdict(prepared, got_view)
    if not result.passed:
        detail_dir.mkdir(parents=True, exist_ok=True)
        np.save(detail_dir / "expected.npy", prepared.expected)
        np.save(detail_dir / "got.npy", np.asarray(got_view))
        (detail_dir / "kernel.cpp").write_text(gen.get_kernel())
        result.detail = f"mismatch; see {detail_dir}"
    return result


# ----------------------------------------------------------------------
# One kernel over given inputs
# ----------------------------------------------------------------------

def execute(gen, target: Target, cache_root: Path, tensorforge_include: Path,
            batch: int, inputs: Dict[str, np.ndarray], indices=None,
            runtime_timeout: float = 60.0,
            scalars: Optional[Dict[str, float]] = None,
            absent: Optional[Dict[str, np.ndarray]] = None,
            files: Optional[Dict[str, str]] = None
            ) -> Dict[str, np.ndarray]:
    """Build `gen`'s kernel with the correctness driver, run it once over
    `batch` elements, and return what it wrote: every sink's `(batch,
    *shape)` array, by alias.

    For a comparison of two builds of one computation -- the same operands
    addressed two ways, where the one that already holds is the reference --
    or of a build with a reference of the caller's own.  `inputs` gives each
    source its batch, `(batch, *shape)` by alias, as `run_case` hands it to a
    reference; a batch-constant one is `(1, *shape)`.  An output given there
    starts from those numbers, one that is not from zero.  `indices` is the
    launch's index list where the kernel reads one; elements naming one cell
    have to be given the same numbers.  `scalars` are the values of scalars
    passed at run time, by alias, and `absent` says of an output, by alias,
    which elements leave it out, and of an input which need it for nothing.
    `files` are the headers of the functions that the kernel calls and that
    somebody writes, by name.
    """
    exe = _program(gen, target, cache_root, tensorforge_include, batch,
                   scalars, absent, files)
    ops = driver_emit.collect_operands(gen, scalars)
    if driver_emit.reads_index_list(ops) and indices is None:
        raise ValueError("the kernel reads an index list and none is given")
    buffers, elems = {}, {}
    for op in ops:
        if op.is_scalar:
            continue
        key = op.alias or op.kernel_name
        odt = layout.datatype_of(op.ctype, gen._context.fp_type)
        elems[op.kernel_name] = odt
        given = inputs.get(key)
        if given is None:
            if op.is_source:
                raise ValueError(f"no input for {key}")
            given = np.zeros((1 if op.addressing == "none" else batch,
                              *op.shape))
        buffers[op.kernel_name] = device_buffer(
            op, np.asarray(given, dtype=layout.np_dtype(odt)), odt, batch,
            indices)
    proc, after = _launch(exe, target, ops, buffers, elems, batch, indices,
                          runtime_timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"driver exit {proc.returncode}: "
                           f"{proc.stderr[-2000:]}")
    return {op.alias or op.kernel_name: np.array(host_array(
                op, after[op.kernel_name], batch, indices))
            for op in ops if op.kernel_name in after}

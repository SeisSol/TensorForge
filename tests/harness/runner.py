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
from tensorforge.common.matrix import prepare
from tensorforge.common.options import Options
from tensorforge.generators.generator import Generator
from tensorforge.reference.descriptors import multilinear_reference

from . import driver_emit, layout, oracle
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
    from tensorforge.generators.descriptions import MultilinearDescr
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
# Device layout of an operand with an address of its own
# ----------------------------------------------------------------------

def _laid_out(op) -> bool:
    """Whether the operand's device buffer is not the batch one element
    after another: an indexed kind, or a stride or an offset of its own."""
    per = op.storage_volume or op.volume
    if op.is_scalar or op.addressing == "none":
        return False
    return (op.addressing in ("indexed", "indexed_pointer") or op.offset != 0
            or (op.addressing == "strided" and op.stride != per))


def _scatter(flat: np.ndarray, op, batch: int, indices) -> np.ndarray:
    """The batch, one element after another, put where the device buffer
    holds each element (`driver_emit.device_layout`).  Elements naming one
    cell hold the same numbers, so which of them lands last is moot."""
    per = op.storage_volume or op.volume
    length, starts = driver_emit.device_layout(op, batch, indices)
    out = np.zeros(length, dtype=flat.dtype)
    for e, start in enumerate(starts):
        out[start:start + per] = flat[e * per:(e + 1) * per]
    return out


def _gather(buffer: np.ndarray, op, batch: int, indices) -> np.ndarray:
    """The inverse of `_scatter`: each element's data, one after another."""
    per = op.storage_volume or op.volume
    _, starts = driver_emit.device_layout(op, batch, indices)
    return np.concatenate([buffer[start:start + per] for start in starts])


# ----------------------------------------------------------------------
# A case's kernel, its inputs and what they come to
# ----------------------------------------------------------------------

def _generate(case, arch: str, backend: str) -> Generator:
    # A case that needs an option turned says so (`OPTIONS`); everything
    # else takes the target's defaults, which is what most cases test.
    ctx = Context(arch=arch, backend=backend, fp_type=case.DTYPE,
                  options=Options(**getattr(case, "OPTIONS", {})))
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
            # pure output: init to zero so reference can read a defined C_in
            view, flat = layout.zeros_batch(op.shape, op_batch, odt)
            if op is sink_op:
                dest_in_view = np.array(view, copy=True)   # snapshot pre-kernel
        elif op.is_source and not op.is_sink:
            view, flat = layout.make_batch(rng, op.shape, op_batch, odt)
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
            view, flat = layout.make_batch(rng, op.shape, op_batch, odt)
            if key in input_transform:
                view[...] = input_transform[key](np.asarray(view)).astype(
                    layout.np_dtype(odt), copy=False)
            inputs_by_alias[key] = np.array(view, copy=True)
            if op is sink_op:
                dest_in_view = np.array(view, copy=True)
        if op.pack_index is not None:
            # The kernel addresses this operand compressed, so the buffer it
            # reads is not the dense view the reference works on.  They stop
            # aliasing here: the view stays dense for the reference, the flat
            # buffer carries only the stored cells.
            flat = layout.pack(view, np.asarray(op.pack_index), odt)
        if op.storage_parts == 2:
            # The same seam, one step further on: `pack` changed which cells
            # the buffer holds, this changes how many scalars each of them
            # takes.  Both are invisible to `reference()`, which read its copy
            # of `view` above -- the tensor is the same matrix either way, and
            # only the kernel's reading of it differs.
            flat = layout.split_tf32(
                flat, odt, planar=(op.storage_volume // 2
                                  if op.storage_planar else 0))
        elif op.storage_parts == prepare.BF16_PARTS:
            # Three: the BF16 terms an emulated F32 product reads prepared
            # (`amd.prepared_order`), planar as the fragment order stores them.
            flat = layout.split_bf16(
                flat, odt, planar=(op.storage_volume // prepare.BF16_PARTS
                                   if op.storage_planar else 0))
        elif op.storage_parts != 1:
            raise NotImplementedError(
                f"{op.kernel_name}: no host-side preparation for "
                f"storage_parts={op.storage_parts}; the generator asked for a "
                f"form the harness cannot write, which would ship a buffer of "
                f"the right size and the wrong contents")
        if _laid_out(op):
            # Into the device layout the operand's address states: by its
            # stride and offset, by its entry of the index list.
            flat = _scatter(flat, op, batch, indices)
        flats[op.kernel_name] = flat

    expected = _reference_for_case(case, inputs_by_alias, dest_in_view)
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
    op = prepared.sink
    if _laid_out(op):
        buffer = _gather(buffer, op, batch, prepared.indices)
    if op.pack_index is not None:
        return layout.unpack(buffer, np.asarray(op.pack_index), op.shape, batch)
    return layout.view_of(buffer, op.shape, batch)


def _verdict(prepared: Prepared, got: np.ndarray) -> RunResult:
    abs_err = np.abs(np.asarray(got) - prepared.expected)
    denom = np.maximum(np.abs(prepared.expected), 1e-30)
    ok = np.allclose(np.asarray(got), prepared.expected,
                     rtol=prepared.rtol, atol=prepared.atol)
    return RunResult(ok, float(abs_err.max()), float((abs_err / denom).max()),
                     "" if ok else "mismatch")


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
    after = oracle.run(gen, prepared.ops, prepared.flats, batch,
                       prepared.indices, races)
    result = _verdict(prepared, _view_of_sink(
        prepared, after[prepared.sink.kernel_name], batch))
    if races:
        result.passed = False
        result.detail = f"unordered shared memory accesses: {races[:3]}"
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

    # Build or fetch cached executable.  The scalars passed by value the
    # case names (`SCALARS`, by alias), the driver's 0.5 for the others.
    driver_src = driver_emit.emit(gen, target.backend, default_batch=batch,
                                  scalars=getattr(case, "SCALARS", None))

    # The generator's target headers: the PVC table may build it with options
    # of its own (`pvc_table`), whose headers the case's context does not name.
    includes_src = "\n".join(f'#include "{header}"' for header in gen.get_target_headers()) + "\n"
    includes_src += "\n".join(f'#include "{header}"' for header in gen.get_helper_headers())

    bi = BuildInputs(
        workdir=cache_root,
        includes_src=includes_src,
        kernel_src=gen.get_kernel(),
        header_src=gen.get_header(),
        launcher_src=gen.get_launcher(),
        driver_src=driver_src,
        target=target,
        tensorforge_include=tensorforge_include,
    )
    exe = build(bi, cache_root)

    try:
        prepared = _prepare(case, gen, target.arch, batch)
    except CaseError as e:
        return RunResult(False, float("inf"), float("inf"), str(e))

    # Lay out a per-run work directory (separate from compile cache).
    with tempfile.TemporaryDirectory(prefix=f"tf_run_{case.NAME}_") as tmp:
        tmp = Path(tmp)
        in_dir = tmp / "in"; in_dir.mkdir()
        out_dir = tmp / "out"; out_dir.mkdir()
        if prepared.indices is not None:
            (in_dir / "in_elementIndices.bin").write_bytes(
                prepared.indices.astype(np.uint32).tobytes())
        for op in prepared.ops:
            if op.is_source and not op.is_scalar:
                elem = prepared.elems[op.kernel_name]
                (in_dir / f"in_{op.kernel_name}.bin").write_bytes(
                    prepared.flats[op.kernel_name].astype(
                        layout.np_export_dtype(elem)).tobytes()
                )
            # SINK that is also SOURCE (beta != 0): the kernel needs the
            # initial C on device, so dump it under the input name too.
            # A GemmDescr with beta != 0 sets SOURCESINK direction, which
            # already takes the is_source branch above.

        env = os.environ.copy()
        # Pin visible device so the index we pass actually lines up.
        if target.vendor == "nvidia":
            env["CUDA_VISIBLE_DEVICES"] = str(target.device_index)
        elif target.vendor == "amd":
            env["HIP_VISIBLE_DEVICES"] = str(target.device_index)

        try:
            proc = subprocess.run(
                [str(exe), str(in_dir), str(out_dir), str(batch), "0"],
                capture_output=True, text=True, timeout=runtime_timeout,
                check=False, env=env,
            )
        except subprocess.TimeoutExpired:
            return RunResult(False, float("nan"), float("nan"),
                             f"timeout after {runtime_timeout}s")

        if proc.returncode != 0:
            detail_dir = cache_root / "_failures" / f"{case.NAME}-{target.id}"
            detail_dir.mkdir(parents=True, exist_ok=True)
            (detail_dir / "stderr.txt").write_text(proc.stderr)
            (detail_dir / "stdout.txt").write_text(proc.stdout)
            return RunResult(False, float("nan"), float("nan"),
                             f"driver exit {proc.returncode}; see {detail_dir}")

        # Read back the chosen output buffer.
        sink = prepared.sink.kernel_name
        got_bytes = (out_dir / f"out_{sink}.bin").read_bytes()
        elem = prepared.elems[sink]
        got_flat = np.frombuffer(got_bytes, dtype=layout.np_export_dtype(elem)).astype(layout.np_dtype(elem))
        got_view = _view_of_sink(prepared, got_flat, batch)

        result = _verdict(prepared, got_view)
        if not result.passed:
            detail_dir = cache_root / "_failures" / f"{case.NAME}-{target.id}"
            detail_dir.mkdir(parents=True, exist_ok=True)
            np.save(detail_dir / "expected.npy", prepared.expected)
            np.save(detail_dir / "got.npy", np.asarray(got_view))
            (detail_dir / "kernel.cpp").write_text(gen.get_kernel())
            result.detail = f"mismatch; see {detail_dir}"
        return result


# ----------------------------------------------------------------------
# One kernel over given inputs, for a comparison between two builds
# ----------------------------------------------------------------------

def execute(gen, target: Target, cache_root: Path, tensorforge_include: Path,
            batch: int, inputs: Dict[str, np.ndarray], indices=None,
            runtime_timeout: float = 60.0) -> Dict[str, np.ndarray]:
    """Build `gen`'s kernel with the correctness driver, run it once over
    `batch` elements, and return what it wrote: every sink's `(batch,
    *shape)` array, by alias.

    For a comparison of two builds of one computation rather than of a build
    with a reference -- the same operands addressed two ways, where the one
    that already holds is the reference.  `inputs` gives each source its
    batch, `(batch, *shape)` by alias, as `run_case` hands it to a reference;
    a batch-constant one is `(1, *shape)`.  A sink that is not given starts
    at zero.  `indices` is the launch's index list where the kernel reads
    one; elements naming one cell have to be given the same numbers.
    """
    ctx = gen._context
    driver_src = driver_emit.emit(gen, target.backend, default_batch=batch)
    includes_src = "\n".join(f'#include "{header}"'
                             for header in ctx.target.headers()) + "\n"
    includes_src += "\n".join(f'#include "{header}"'
                              for header in gen.get_helper_headers())
    exe = build(BuildInputs(
        workdir=cache_root, includes_src=includes_src,
        kernel_src=gen.get_kernel(), header_src=gen.get_header(),
        launcher_src=gen.get_launcher(), driver_src=driver_src,
        target=target, tensorforge_include=tensorforge_include), cache_root)
    ops = driver_emit.collect_operands(gen)
    if driver_emit.reads_index_list(ops) and indices is None:
        raise ValueError("the kernel reads an index list and none is given")
    flats, elems = {}, {}
    for op in ops:
        if op.is_scalar:
            continue
        key = op.alias or op.kernel_name
        odt = layout.datatype_of(op.ctype, ctx.fp_type)
        elems[op.kernel_name] = odt
        op_batch = 1 if op.addressing == "none" else batch
        given = inputs.get(key)
        if given is None:
            if op.is_source:
                raise ValueError(f"no input for {key}")
            given = np.zeros((op_batch, *op.shape))
        given = np.asarray(given, dtype=layout.np_dtype(odt))
        flat = np.concatenate([np.asarray(given[b]).ravel(order="F")
                               for b in range(op_batch)])
        # Stored as the kernel reads it, as `run_case` stores it: packed,
        # then split into the parts a prepared operand takes.
        if op.pack_index is not None:
            flat = layout.pack(given, np.asarray(op.pack_index), odt)
        if op.storage_parts == 2:
            flat = layout.split_tf32(
                flat, odt, planar=(op.storage_volume // 2
                                   if op.storage_planar else 0))
        elif op.storage_parts == prepare.BF16_PARTS:
            flat = layout.split_bf16(
                flat, odt, planar=(op.storage_volume // prepare.BF16_PARTS
                                   if op.storage_planar else 0))
        elif op.storage_parts != 1:
            raise NotImplementedError(
                f"{key}: no host-side preparation for storage_parts="
                f"{op.storage_parts}")
        if _laid_out(op):
            flat = _scatter(flat, op, batch, indices)
        flats[op.kernel_name] = flat
    with tempfile.TemporaryDirectory(prefix="tf_exec_") as tmp:
        tmp = Path(tmp)
        in_dir = tmp / "in"; in_dir.mkdir()
        out_dir = tmp / "out"; out_dir.mkdir()
        if indices is not None and driver_emit.reads_index_list(ops):
            (in_dir / "in_elementIndices.bin").write_bytes(
                np.asarray(indices).astype(np.uint32).tobytes())
        for op in ops:
            if op.is_scalar or not op.is_source:
                continue
            (in_dir / f"in_{op.kernel_name}.bin").write_bytes(
                flats[op.kernel_name].astype(
                    layout.np_export_dtype(elems[op.kernel_name])).tobytes())
        env = os.environ.copy()
        if target.vendor == "nvidia":
            env["CUDA_VISIBLE_DEVICES"] = str(target.device_index)
        elif target.vendor == "amd":
            env["HIP_VISIBLE_DEVICES"] = str(target.device_index)
        proc = subprocess.run([str(exe), str(in_dir), str(out_dir), str(batch),
                               "0"], capture_output=True, text=True,
                              timeout=runtime_timeout, check=False, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"driver exit {proc.returncode}: "
                               f"{proc.stderr[-2000:]}")
        out = {}
        for op in ops:
            if op.is_scalar or not op.is_sink:
                continue
            elem = elems[op.kernel_name]
            got = np.frombuffer(
                (out_dir / f"out_{op.kernel_name}.bin").read_bytes(),
                dtype=layout.np_export_dtype(elem)).astype(
                    layout.np_dtype(elem))
            if _laid_out(op):
                got = _gather(got, op, batch, indices)
            if op.pack_index is not None:
                view = layout.unpack(got, np.asarray(op.pack_index),
                                     op.shape, batch)
            else:
                view = layout.view_of(got, op.shape, batch)
            out[op.alias or op.kernel_name] = np.array(view)
    return out

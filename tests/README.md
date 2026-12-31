<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# TensorForge end-to-end test harness

Numerical, on-device tests: generate → compile → run → compare against NumPy.

## Quickstart

```bash
pip install -e '.[test]'              # at the repo root
cd tests
pytest -v                             # auto-discovers GPUs and toolchains
```

What you should see at the top of the output:

```bash
tensorforge targets:
  - cuda-sm_86-dev0  (NVIDIA GeForce RTX 3090)
```

If no targets are found, all GPU-bound tests are skipped (with a clear
reason); the host-only checks still run, so the harness itself stays
covered.

## Where a test stands

In the folder of what it asks about:

| Folder                   | The tests of                                                                                |
|--------------------------|---------------------------------------------------------------------------------------------|
| `common`                 | options, targets, the spelling in each language, how a tensor is stored                     |
| `plan`                   | what is decided before anything is written: operations, runs of them, terms, accuracy, cost |
| `multi_element`          | kernels that hold several elements in a block                                               |
| `pir`                    | the pseudo-IR and its passes                                                                |
| `lowering`               | how a product, a load, a copy or a store becomes statements                                 |
| `generators`             | what is chosen for a whole kernel: lanes, cuts, copies of operators, launches               |
| `frontend`               | what yateto hands over, and what it is told                                                 |
| `kernels`                | whole kernels: the cases, SeisSol's, the snapshots                                          |
| `oracle`                 | the host oracle itself                                                                      |
| `nvidia`, `amd`, `intel` | what only one vendor's devices have                                                         |
| `bench`                  | `tools/bench`                                                                               |
| `tooling`                | the harness, the other tools, and how the sources are laid out                              |

One module of tests may import another by its name, whichever folder it is in
(`conftest.py` sees to it), so no two have the same name. What several folders
share is in `harness` or beside `conftest.py`. A test asks `harness/places.py`
where the cases, the sources and the tools are.

## Which tests run

`pytest` runs all there is but the long tier of SeisSol's kernels (below).
What the machine lacks is skipped, and the end of the output says what that
was. What a test needs of the machine, or that it takes long, its marker says
beforehand (`pytest.ini`):

| Marker      | The test                                                              | Time                |
|-------------|-----------------------------------------------------------------------|---------------------|
| none        | builds kernels and reads their code, or evaluates one in seconds      | two thirds          |
| `oracle`    | evaluates kernels on the host for a minute or more                    | 30 %                |
| `slow`      | goes through the whole corpus                                         | 5 %                 |
| `toolchain` | asks a compiler for a device or its tools: `nvcc`, `hipcc`, `clang++` | skipped without one |
| `gpu`       | compiles a kernel and runs it on each device of the machine           | skipped without one |

The first three are about 9 hours of one core together. So:

```bash
pytest -n auto                                # all, before a change goes in
pytest -n auto -m 'not oracle and not slow'   # two thirds of it, while working
pytest -m 'gpu or toolchain'                  # what a GPU and a compiler add
```

`-n auto` starts a worker a core, as far as the memory goes: each is counted
with 2 GB (`WORKER` in `harness/machine.py`), and the limits of a container
count as well. `-n 3` or `PYTEST_XDIST_AUTO_NUM_WORKERS=3` starts three.

A test that needs a compiler or a device asks `harness/machine.py` for it, or
takes the fixture `target` for each device in turn. It is handed what is there
or skipped with the reason, and it fails where it asks without its marker. A
program it starts there finds the one device it was started for. On a machine
that others use as well, `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` keep
a run to some of the devices.

## Known failures

A red run means a new failure. What is known to fail is listed in
`known_failures.txt`, each test by its id and under the reason why it fails,
and `conftest.py` expects it:

* a listed test runs, and where it fails it counts as `xfailed` and does not
  fail the run;
* any other failure does;
* a listed test that passes is named at the end of the run, under "known
  failures that passed".  Its line goes with the change that made it pass.
  It does not fail the run, as a test may fail for want of something that
  only another machine lacks.

`pytest --runxfail` sets the list aside and shows the listed failures in
full.

The list is for defects of TensorForge that nobody has fixed yet, with the
place named, and for what the toolkit of a test machine cannot build.  A test
whose expectation is out of date is corrected instead, and one that this
machine cannot answer -- no GPU, no compiler -- skips itself and says why.  A
test that runs on a device has an id for each device
(`...-cuda-sm_86-dev0]`), and is listed for the architecture: the number does
not count, as the next machine has its GPUs in another order.

`test_known_failures.py` holds the list to this, and to ids that exist.  A
mistake in it could excuse those tests too, so the CI runs them first, with
`--runxfail`.

## Snapshots

A file of `snapshots/` is for reading. It shows the code of one small kernel,
and there is one for each form the generator writes; `SHOWN` in
`test_snapshots.py` lists them, each with what it is shown for. The files do
not hold the bare text (`harness/shown.py`): a value goes without its number,
registers and buffers are numbered as they appear, and lines that repeat stand
once, with how many more there are. So a change of the generator shows as the
lines it writes differently, and one that only renumbers does not show.

A file that changes is not a failure in itself, it is a request to look. When
the change is intended:

```bash
pytest kernels/test_snapshots.py --snapshot-update
```

and commit the files in the same change that caused them. A new form of code
gets a line in `SHOWN`.

The code of every case is not recorded. It is generated in each run
(`harness/corpus.py`) and asked for what matters about it:

| Question                                                                   | Test                                        |
|----------------------------------------------------------------------------|---------------------------------------------|
| does every backend generate it, or refuse it as listed, twice the same?    | `test_corpus.py`                            |
| are its numbers right?                                                     | `test_case_references.py`, `test_kernels.py` |
| is it well-formed C++, and is every helper it calls in the headers?        | `test_syntax.py`, `test_shim_names.py`      |
| does the device's compiler take it?                                        | `test_syntax.py`, with `nvcc` or `hipcc`    |

Whether a change left all of it as it was is asked of two trees:

```bash
python3 tools/render_corpus.py --rev HEAD OLD    # at the repo root
python3 tools/render_corpus.py NEW
diff -r OLD NEW
```

## SeisSol's kernels

`test_seissol_numbers.py` asks whether the kernels of SeisSol compute what
their descriptions say. It takes a description as yateto sent it (the two
stores `seissol_suite.py` reads: nine equation systems, and a later SeisSol's
elastic and viscoelastic kernels), builds it, runs the build from random
numbers and holds every cell of every tensor it can reach against NumPy's
evaluation of the description (`harness/subject.py`, `harness/evaluate.py`).
An output holds numbers before the kernel, so a forgotten zero, a dropped
accumulation and a store beside its box show. Where the numbers happen to be
right, the oracle still shows an access to memory the lanes share, a tensor in
global memory among it, that no barrier orders, one outside the block's shared
memory and a store outside the elements of a tensor.

There are three tiers:

| Tier       | Command                                                                   | What runs                                                          | Cost                                      |
|------------|---------------------------------------------------------------------------|--------------------------------------------------------------------|-------------------------------------------|
| every run  | `pytest`                                                                  | 75 builds (`_OF_THE_STEP`), on the host oracle                     | 5.5 min on 4 cores                        |
| on request | `pytest kernels/test_seissol_numbers.py --seissol --seissol-results FILE` | all 19,824 kernels of orders 3 to 6 in three builds, on the oracle | 60 core-hours the first time              |
| with a GPU | `pytest kernels/test_seissol_numbers.py -m gpu`                           | the builds of every run, compiled and run on each device           | 18 min on an RTX 3080 (1 to 66 s a build) |

* *Every run* takes the kernels of a time step, of each system the smallest
  order that has the forms of code of the larger ones, by measured time, as
  the defaults build it, and in part with every run of products written out
  (`merge_variants=False`) and in the slots of the multi-element form, there
  with a whole group of elements and one of the next, and in blocks of one
  warp that writes whole cache lines (`slot_lines`). They
  show 370 of the 416 forms of a line of code that all kernels of the step
  have at orders 3 to 6. It leaves out the other kernels and orders, the
  second precision of most, and every target but `sm_90`.
* *On request* leaves out orders 2, 7 and 8. It takes hours: `-n` splits it,
  and `FILE` keeps what each build came to. Started again with the same file it
  goes on where it was stopped, and after a change of the generator it runs
  only the kernels whose code or whose operands' layout changed; the builds are
  made anew. `-k` keeps to a system (`-k viscoelastic-linearck-o5`).
* *With a GPU* the compiler, the launch, the rounding and the device have
  their say, on 67 elements. These fill a few blocks, and none of them turns
  to a second lot of elements: that is asked on the oracle alone.
  `--seissol -m gpu` takes every kernel there.

The two tiers on the oracle build for `sm_90`. What only another target gets,
such as AMD's copies of an operator a use at a time (`stream_shards`), is not
in them. `--seissol-target hip/gfx942` builds for an architecture of `cuda`,
`hip` or `oneapi` instead, and `FILE` serves several targets. A SYCL kernel is
put into the words of the oracle first (`sycl_oracle.py`). Where the oracle has
none, for DPAS and for block reads, the kernel is skipped, and the end of the
output says at what. Intel's explicit vector (`esimd`) is not read at all: it
is experimental and not developed any further.

A kernel that is known not to pass is in `KNOWN` of the test file and not in
`known_failures.txt`: the entry names the defect, the architectures it was
seen on and what the test says of such a kernel. Exactly that is expected,
and strictly. Another output wrong fails, and so does the kernel once it is
repaired, until its entry is taken out. Each defect of the generator in `KNOWN`
has a kernel in every run.

`WITHIN_A_WAVE` is a class of its own: kernels for AMD's GPUs in which lanes of
one wave read what others of it have stored in shared memory. The numbers do
not show whether the compiler is told to keep the two in order; the oracle's
race check does. Every run looks at five of them, `--seissol` at all 52. Four
of those are in `KNOWN`: their lanes read past the rows of an operator, into
the window behind it, for rows that are not stored. So do twelve that only
`--seissol-target hip/gfx942` builds, from what was recorded for Intel.

`test_plasticity_numbers.py` asks the same of the plasticity in one kernel, as
SeisSol's nodal branch has it, which is in neither store. It has what their
kernels do not: operations under a guard, steps counted in integers, and cells
found by their numbers in a list.

`test_numbers_harness.py` holds the comparison itself to kernels that were
altered to be wrong.

## Lists no kernel of SeisSol's has

SeisSol's kernels are few of the lists of operations that the forms over
several elements can be asked for, and each of those forms was wrong on lists
of two and three. `multi_element/test_random_lists.py` has the shortest list of
every such fault and draws others: up to about twenty products and copies over
windows of their tensors, into results and intermediates that later ones read,
some of a result as it was before the kernel writes it. Each is built in the
forms there are and held against NumPy on the oracle, which also names an
access that no barrier orders.

Every run draws the same 75. After a change of `plan/element_group` or of
`compute/multi_element` ask for more, 25 a block, here 500:

```bash
TF_RANDOM_LISTS=4:24 pytest -n 12 multi_element/test_random_lists.py
```

## What this suite covers

Cases live under `cases/`, grouped by feature:

| Group                 | Path                  | What it exercises                                                                       |
|-----------------------|-----------------------|-----------------------------------------------------------------------------------------|
| Plain GEMM            | `cases/*.py`          | dense GEMM in every dtype, transposes, alpha scaling, accumulation, fused chains        |
| Elementwise           | `cases/elementwise/`  | `ElementwiseDescr`, mostly one op per case (sqrt, exp, log1p, …)                        |
| Slicing               | `cases/slicing/`      | non-trivial `BoundingBox` inside larger `Tensor.shape`, temporaries written in parts    |
| Reductions            | `cases/reduction/`    | `ReductionDescr` for sum/min/max/prod outside the multilinear lowering                  |
| Mixed                 | `cases/mixed/`        | sequences of multilinear, elementwise and reduction descriptors sharing temporaries     |
| Barriers              | `cases/barrier/`      | `SiblingDescr` / `GridBarrierDescr` between descrs (multi-section, cooperative launch)  |
| Flags                 | `cases/flags/`        | the per-element mask: asked for, or attributes without it                               |

Top-level `cases/*.py` also include the *single-feature* coverage
cases — `trans_b`, `add_true`, `addressing_none`,
`addressing_ptr_based`, `sparsity_band` — each of which carries a
host-only smoke test in `test_kernels.py` asserting its distinguishing
property (so a case that gets accidentally rewritten into a plain GEMM
is caught).

### XFAIL strict

A case can be marked `XFAIL=True` with an `XFAIL_REASON` string,
which `conftest.py:pytest_generate_tests` translates into
`pytest.mark.xfail(strict=True, run=True)`. The strict flag matters:
the first time one of these cases passes, it turns into a hard
failure, which is the signal to drop the marker.

No case carries the marker at the moment.

## Selecting subsets

```bash
pytest -k square                       # only the square-GEMM case
pytest -k sm_86                        # only sm_86 targets
pytest -k 'sparse and sm_86'           # both
pytest --co -q                         # list, don't run
pytest --part 2/3                      # the second of three runs that are all
```

## When a case fails

The runner deposits artifacts under
`<cache>/_failures/<case>-<target>/`:

| File              | What it is                              |
|-------------------|-----------------------------------------|
| `kernel.cu`       | the generated kernel source             |
| `expected.npy`    | the NumPy reference output              |
| `got.npy`         | what the GPU actually wrote             |
| `compile.log`     | nvcc/hipcc output (if build itself died)|
| `stderr.txt`      | runtime stderr (if the binary died)     |

Default cache root is `~/.cache/tensorforge-tests`; override via
`TF_TEST_CACHE=/path/to/somewhere`.

## Adding a case

A case is one Python file under `cases/` (or a subdirectory of it).
The minimum:

```python
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.plan.descriptions import GemmDescr

NAME  = "my_case"           # unique; appears in pytest IDs
DTYPE = Datatype.F32
BATCH = 8                   # optional, default 8
TOL   = (1e-5, 1e-5)        # (rtol, atol); optional, sane defaults per dtype

def descr_list():
    a = SubTensor(Tensor([M, K], Addressing.STRIDED,
                         BoundingBox([0, 0], [M, K]),
                         alias="A", datatype=DTYPE))
    # ... b, c ...
    return [GemmDescr(False, False, a, b, c, alpha=1.0, beta=0.0)]
```

For a single `MultilinearDescr` (the GEMM case), the harness derives
the NumPy reference automatically — you only need to set `alias=` on
each operand. For anything more exotic (chains, fused operations,
custom epilogues), define `reference(inputs, dest_in)` returning the
expected `(batch, *shape)` array.

`dest_in` is what the output held before the launch: random numbers, also
where the kernel only writes it. An assignment to a tensor as a whole (a
`SubTensor` with no offset that is not `sliced`) defines all of the tensor's
box: where the operation computes a part of it, the rest becomes zero. An
assignment to a slice, and any `+=`, leaves the rest as it was.

Optional module-level knobs the harness recognizes:

| Name              | Type               | Effect                                                                                              |
|-------------------|--------------------|-----------------------------------------------------------------------------------------------------|
| `NAME`            | `str`              | required; becomes the pytest parametrize ID                                                         |
| `DTYPE`           | `Datatype`         | required; selects the kernel float type                                                             |
| `BATCH`           | `int`              | batch size (default 8)                                                                              |
| `TOL`             | `(rtol, atol)`     | NumPy `allclose` tolerances; or a function of the expected array that returns them                  |
| `descr_list()`    | `-> List[Descr]`   | required; the description sequence the generator consumes                                           |
| `reference(...)`  | `-> np.ndarray`    | optional; per-case NumPy oracle, otherwise auto-derived for single-MultilinearDescr cases           |
| `INPUT_TRANSFORM` | `Dict[str, fn]`    | optional; per-input domain shaping, applied before both kernel and reference see the values         |
| `LEAVES`          | `fn(gen, array)`   | optional; the expected array where the kernel `gen` leaves something else in cells no operation names |
| `XFAIL`           | `bool`             | optional; when true, conftest attaches `pytest.mark.xfail(strict=True, run=True)`                   |
| `XFAIL_REASON`    | `str`              | optional but required-with-XFAIL; what's broken upstream and what fix turns the marker into xpass  |
| `ATTRS`           | `dict`             | optional; the kernel attributes a frontend would pass. Omitting it is *not* `{}`: no `ATTRS` means the flag mask is generated with a null check (what a frontend without attributes gets), `{}` means no mask at all, `{"flags": True}` means a mask the launcher requires |
| `INDICES`         | `fn(batch)` / list | optional; the launch's index list for a kernel with indexed operands (`Addressing.INDEXED`), default a fixed permutation of the batch. Elements naming one cell get the same input numbers; a list a destination is written through must name no cell twice |

### Elementwise cases

`tensorforge.generators.elementwise` builds an `ElementwiseDescr` per
operation, destination first:

```python
from tensorforge.generators import elementwise as ew

def descr_list():
    a = SubTensor(Tensor([16, 16], Addressing.STRIDED,
                         BoundingBox([0, 0], [16, 16]),
                         alias="A", datatype=DTYPE))
    b = SubTensor(Tensor([16, 16], Addressing.STRIDED,
                         BoundingBox([0, 0], [16, 16]),
                         alias="B", datatype=DTYPE))
    return [ew.sqrt(b, a)]

def reference(inputs, dest_in):
    return np.sqrt(inputs["A"])
```

For domain-sensitive ops (`sqrt`, `log`, `rcp`), set
`INPUT_TRANSFORM = {"A": lambda x: np.abs(x) + 0.1}` to constrain
the RNG-generated input before it reaches both the kernel and the
reference. The transform writes through the per-element view, which
aliases the underlying flat buffer (see `harness/layout.py`), so the
bytes shipped to the GPU are the post-transform values.

Most cases in this group apply one operation, which keeps each a focused
contract: if it fails, that operation is the suspect.  They cover `abs`,
`exp`, `expm1`, `log`, `log1p`, `rcp`, `sin`, `sqrt` and `tanh`, and the
general power in `pow_int` (an exponent no identity rewrites into another
operation).  `slice_after_whole` and `sliced_max` combine
elementwise writes with slices of a shared tensor.

### Slicing cases

When `Tensor.shape` is larger than the active `BoundingBox`, the
generator allocates and addresses the full storage but only reads from
and writes to the bbox region. The harness mirrors that: the input
buffer `inputs["A"]` is full-storage and the reference is responsible
for the bbox math.

The standard pattern:

```python
STORAGE = (32, 32)
SUB = (slice(8, 24), slice(8, 24))      # bbox as numpy slices

def descr_list():
    a = SubTensor(Tensor(list(STORAGE), Addressing.STRIDED,
                         BoundingBox([8, 8], [24, 24]),
                         alias="A", datatype=DTYPE))
    # ... b, c with matching pattern ...

def reference(inputs, dest_in):
    out = np.array(dest_in, copy=True)  # non-bbox cells preserved
    A_sub = inputs["A"][:, *SUB]
    B_sub = inputs["B"][:, *SUB]
    out[:, *SUB] = np.einsum("bik,bkj->bij", A_sub, B_sub)
    return out
```

Two invariants the reference must respect:

* the kernel does **not** touch non-bbox cells — the reference must
  copy `dest_in` and overwrite only the bbox window;
* the host-side input arrays the kernel sees include both bbox and
  non-bbox cells (filled with RNG noise) — the reference must
  contract/operate only over the bbox window, otherwise its result
  silently disagrees with what the kernel actually computes.

Coverage includes `slicing/inner_region` (offset bbox in larger
storage), `offset_a` (only A sliced — exercises the mixed-stride code
path), `slice_offset_a`, and `chain` (a chain over sliced inputs, where a
GEMM in the middle has to keep the offset); the `slicing/temp_*` cases
write temporaries in parts and read them back whole or sliced.

### Barriers

`SiblingDescr` and `GridBarrierDescr` split the descr list into
multiple sections.  Sibling sections stay in *one* kernel; a grid barrier
cuts the kernel into launches, one `__global__` function each, issued one
after the other on the stream (`tests/generators/test_launch_boundary.py`) --
or, under `Options.cooperative_grid`, keeps one cooperative kernel with a
barrier of the whole grid inside it. Two cases under `cases/barrier/`:

* `siblings_two_gemms` — `SiblingDescr.trueBarrier()` returns `False`;
  two sections inside one kernel, plain `<<<...>>>` launch.  The two
  GEMMs are independent, because sibling sections are not ordered;
  the case pins the per-section launcher parameters and the offset
  traversal that still covers every element.
* `barrier_two_gemms` — `GridBarrierDescr.trueBarrier()` returns
  `True`, and the case asks for `cooperative_grid`; switches the
  generator into persistent-threading mode and
  emits `cudaLaunchCooperativeKernel`, which needs
  `tensorforge_aux.h::argsPtrs` (on the driver's include path via
  `toolchain.py`) and `cooperative_groups.h` (included by
  `tensorforge_device/cuda.h`).  Its batch exceeds the grid, which is
  what guards where the grid sync sits.

The docstrings of both cases say what they can and cannot show.

#### Multi-section dispatch in the driver

The launcher signature carries one `numElements{i}` and one
`flags{i}` parameter per section. `driver_emit.py` counts the sections
of the generator and emits that many arguments at the call site; a
fixed single pair would be an arity mismatch for every case with a
fence or a barrier.

### Reduction cases

`ReductionInstruction` emits the *non-lead* fold: every contracted axis
is a sequential axis, so each lane owns one point of the kept iteration
space and folds into a register, with no cross-lane traffic, no shared
memory and no barrier. `sum_axis`, `max_axis`, `min_axis` and
`prod_axis` take that path.

`max_all`, `sum_axis0` and `sum_axis0_40` contract the lead axis, so
their fold crosses lanes.  In `max_all`, for one, each
lane folds what it owns, taking the neutral element where it owns nothing,
then one `tensorforge::reduction` call over the lane partials, then lane 0
stores. The guard around step one is an `if`/`else` yielding a value rather
than a bare bounds check, because a shuffle reached by only part of the warp
is undefined.

The cases reflect the operator space:

* `sum_axis` — `AddOperator` (numerically equivalent to
`cases/trace.py` which uses `MultilinearDescr`);

* `max_axis`, `min_axis` — the cases that genuinely
need `ReductionDescr` (max/min aren't multilinear), and the pair that
pins down the `±inf` neutral elements;

* `max_all` — full reduction to a single-element
sink, and the lead-axis contraction;

* `prod_axis` — `MulOperator` with neutral element
1 (constrained-domain inputs to avoid overflow), the one operator
`Op.ACCUM` cannot express since it lowers to `+=`;

* `sum_axis0`, `sum_axis0_40` — the lead axis contracted and the other
kept, with one lead element per lane and with more lead elements than
lanes.

### F64 variants

Feature axes get an F64 sibling: `add_true_f64`,
`addressing_none_f64`, `slicing/inner_region_f64`,
`elementwise/{exp,sqrt,tanh}_f64`, `sparsity_band_f64`. They exist because
several emit paths split on dtype — the F64 `exp` and `tanh` ESIMD
composes (`tensorforge::expF64`), `0.0f` vs `0.0` in the sparsity unrolled
sequences, dtype-dependent literals in the
`NONE`/`PTR_BASED` offset arithmetic — and a regression that only
breaks F64 is invisible to the F32 cases.

A host-only check (`test_f64_variant_cases_use_double_precision`)
asserts that every `*_f64.py` actually carries `Datatype.F64` on its
operand tensors, catching the copy-paste mistake of changing the
module-level `DTYPE` constant but forgetting the per-tensor argument.

### Yateto frontend

`tensorforge.frontend.yateto.YatetoFrontend` is the production entry
point used by SeisSol. The in-repo suite carries one host-only smoke
(`test_yateto_frontend_imports_and_constructs`) that imports
`YatetoFrontend` and constructs an instance — enough to catch
interface drift in `tensorforge.interface` that would break SeisSol's
import path. The descriptions it hands over are in
`test_seissol_numbers.py` ("SeisSol's kernels" above); that SeisSol calls the
kernels rightly is for SeisSol's CI.

### Cases that target a single feature

The top-level `cases/*.py` includes some files that look like plain
GEMMs but each tests exactly one feature axis:

| File                       | Feature                                            | Notes                                                                                                                    |
|----------------------------|----------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| `trans_a.py`               | `trans_a=True` (transpose first operand)           | green                                                                                                                    |
| `trans_b.py`               | `trans_b=True` (transpose second operand)          | green                                                                                                                    |
| `csa_alpha.py`             | `alpha != 1` synthetic-scalar path                 | green; alpha travels as a scalar tensor with the operands' datatype                                                       |
| `add_true.py`              | `add=True` on bare `MultilinearDescr`              | green; the constructor the yateto frontend calls, rather than `GemmDescr` with `beta=1`                                  |
| `addressing_none.py`       | `Addressing.NONE` (batch-constant operator matrix) | green; SeisSol's static-operator pattern                                                                                  |
| `addressing_ptr_based.py`  | `Addressing.PTR_BASED` (heterogeneous batches)     | green; the driver builds the per-batch pointer array (`T**`)                                                             |
| `addressing_indexed*.py`   | `Addressing.INDEXED`, `INDEXED_POINTER`, `ElementAddressing` | green; the driver reads the index list and lays every operand out by its stride, offset and slot (`driver_emit.device_layout`) |
| `sparsity_band.py`         | `Tensor(..., spp=MaskSPP(...))`                    | green; banded `B` operand with cells outside the mask zeroed by `INPUT_TRANSFORM`                                          |
| `f64.py`, `f128.py`        | non-F32 dtypes                                     | green; F128 requires a compiler with `__float128` support                                                                 |

Each of these has a dedicated host-only smoke test in
`test_kernels.py` that asserts the distinguishing property (e.g. that
`trans_b` actually sets `permute=[1, 0]` on the second operand). That
way a case that gets refactored into "just another GEMM" is caught
even if no GPU is available.

## Backends

The harness supports four backends:

| Backend  | Compiler  | Vendor required | Notes                          |
|----------|-----------|-----------------|--------------------------------|
| `cuda`   | `nvcc`    | NVIDIA          | sets `-arch=sm_XX`             |
| `hip`    | `hipcc`   | AMD             | sets `--offload-arch=gfxYYY`   |
| `oneapi` | `icpx`    | Intel           | uses `-fsycl` (JIT)            |
| `acpp`   | `acpp`    | any but AMD     | AdaptiveCpp                    |

Override the compiler binary via `$TF_NVCC`, `$TF_HIPCC`, `$TF_ICPX` or
`$TF_ACPP`; the plain `$NVCC`, `$HIPCC`, `$ICPX` and `$ACPP` are honored
where the `TF_` one is not set (`tensorforge.toolchain`).  `TF_SYCL_AOT=1`
builds the SYCL binaries ahead of time for the detected device, and
`$TF_ICPX_DEVICE_OPTIONS` reaches its device compiler.  `TF_TMEM_ACCESS_CHECK=1`
builds every target with tcgen05 (`sm_100a`, `sm_100f`, ...) with ptxas's
checks of tensor memory (`-Xptxas=-g-tmem-access-check`,
`toolchain.Nvcc.check_flags`): a tcgen05 test that reaches tensor memory it
did not allocate, or leaves some allocated, stops with `CUDA_EXCEPTION_20` or
`CUDA_EXCEPTION_21`.  Off by default.

## CI use

`.github/workflows/tests.yml` runs all of the suite on every push. What needs
Python alone runs on GitHub's machines, which have four cores and end a job
after six hours: in four jobs, each a part of it (`--part`), under the oldest
Python there is support for and under a current one. What a compiler and a
device add, `-m 'gpu or toolchain'`, runs on a machine with a GPU.

A runner without a GPU can still validate generation + compile by
setting `TF_TEST_FAKE_GPUS=sm_86,gfx90a`. The probe still requires a
real toolchain — that's the point: catch a generator change that
produces uncompilable C++ before it reaches a hardware runner.

## Extending

* A comparison of a kernel's numbers written by hand: take the functions of
  `harness/compare.py`. `max(abs(got - want) ...)` and
  `abs(got - want) > tolerance` pass over a NaN, and that is what a test reads
  where the kernel wrote nothing. `tools/host/blind_tests.py <file>` names the
  tests that pass whatever the kernel computes.
* New backend: add a probe + compile recipe in `harness/toolchain.py`,
  plus a preamble in `harness/driver_emit.py`. The driver template is
  otherwise shared.
* New addressing mode: handle it in `driver_emit.collect_operands` and
  in `harness/layout.py`. The generator already emits the right device
  code; the harness just needs to mirror the host-side allocation.
* New `OperationDescription` subclass (custom epilogue, fused
  reduction-then-elementwise, etc.): add a branch in `Generator._emit_ir`
  and an `Instruction` to back it; the test side just needs `XFAIL=True`
  until the path lights up.

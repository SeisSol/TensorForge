<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# How a kernel comes about

From a list of operations to the text of a kernel and its launcher. Paths are
below `src/tensorforge`.

## The way through

1. **Reading.** `frontend/yateto.py` turns a description
   ([descriptions.md](descriptions.md)) into tensors
   (`common/matrix/tensor.py`) and operations (`plan/descriptions.py`).
   `generators/legalize.py` rewrites what no builder takes as it is stated.
2. **Deciding.** `generators/generator.py` settles what the kernel looks like:
   over how many lanes an element goes (`generators/lanes.py`), whether a block
   computes one element at a time or several (`plan/element_group`), which runs
   of alike operations become a loop (`generators/rolling.py`), where a kernel
   is cut in two.
3. **Building.** Each operation has a builder
   (`backend/instructions/builders`), which makes instructions
   (`backend/instructions`). They state what they compute in an intermediate
   representation of TensorForge's own, `backend/pir`.
4. **Improving.** All that a batch loop runs is one body of that
   representation. `backend/pir/pipeline.py` has its passes in their order:
   loads moved ahead, numbers known from the description folded into the
   statements, values kept in registers, barriers placed where lanes meet.
5. **Writing.** `backend/pir/emit.py` writes the body in CUDA, HIP or SYCL. How
   a statement is spelled in each is in `common/vm/lexic`.
6. **Launching.** Beside the kernel stands its launcher, the function that the
   caller calls. It sizes the grid and, where a kernel has several builds,
   takes one by the number of elements. What both need at run time is in
   `include/tensorforge_device`.

## Two forms of a kernel

- **One element at a time.** The rows of an element's matrices lie over the
  lanes, twenty rows over thirty-two of them, and each lane holds the columns
  of its row in registers. Lanes that compute one element are a
  *multiplication*. A block has several, each of which loops over its share of
  the batch. Every target has this form. A list that computes at points alone,
  such as the friction law of a fault, gives each point a lane of its own, and
  under CUDA its blocks are small and share a processor
  (`generators/lanes.py`).
- **Several elements a block, in slots.** A lane holds a *column*, with its
  rows in registers, so an element has as many lanes as it has columns, nine
  for elastic waves. Multiplying by an operator stays inside the lane. What
  mixes the columns goes through shuffles and shared memory. Under CUDA on
  sm_90 and sm_100 a kernel has this form where it was measured to be faster
  (`plan/element_group/measured.py`). `multi_element` is the option, and
  `backend/instructions/compute/multi_element` writes it.

A launcher can have more than one kernel to choose from, by the number of
elements: the first form for small batches beside the second
(`form_dispatch`), the first form on eight lanes for large batches
(`lanes_dispatch`), and the same kernel with fewer registers a thread, of
which a processor holds more blocks at once (`ceiling_dispatch`).

## Where a decision comes from

- **From a count**: instructions, registers, bytes of shared memory
  (`analysis/cost.py`, `analysis/icache.py`).
- **From a build on trial.** The generator builds much twice and keeps the
  better one: a list merged into loops and written out, a body whose values are
  held and one that reads them again. A trial that raises an exception is
  dropped, so *a fault there is silent and only changes the choice*. Findings of
  the verifier are not dropped that way (`ir_verify`).
- **From a measurement.** Tables name the kernel, the device and the job that
  timed it: `plan/element_group/measured.py`, `generators/pvc_table.py`,
  `generators/preferences.yml`. A device that is not in them gets the form that
  needs no measurement.

## What is where

A package reads itself and those above it in this table, no other
(`tests/tooling/test_layers.py` has the exceptions).

| | |
|---|---|
| `common` | types, tensors and how they are stored, options, devices, languages |
| `plan` | the operations of a list, and what is decided about them before anything is written |
| `analysis` | what a finished body costs; which bodies are alike |
| `backend` | instructions, the intermediate representation, its passes, the text |
| `reference` | an interpreter of the generated text, for tests without a GPU |
| `generators` | the kernel as a whole: lanes, loops, builds, launcher |
| `frontend` | yateto |

## Words

| | |
|---|---|
| element | one cell of the mesh; the batch is all those of a launch |
| lane | a thread of a warp, a work-item of a sub-group |
| multiplication | the lanes that compute one element together |
| block | a thread block, a work-group |
| section | operations that run in one batch loop; a kernel has one or more |
| round | as many elements as the device holds at once |
| operator | a matrix that all elements share, most often with known numbers |
| star | a small matrix that each element has of its own |
| arena | the shared memory of a block |

## When something is wrong

- `TF_IR_DEBUG=1` prints what the verifier finds, `TF_IR_VERIFY=passes` stops
  at the pass that broke a rule.
- The oracle runs the generated text on the host and compares with NumPy
  ([tests/README.md](../tests/README.md)). A new kind of list belongs there
  first: `tests/small_lists.py` states one in a few lines.
- `python tools/mutation_check.py GROUP` breaks the sources in known ways and
  looks whether a test notices.

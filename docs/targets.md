<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# Devices and languages

A target is an architecture and a backend, `Context('sm_90', 'cuda', ...)`.

| Backend | | Architectures |
|---|---|---|
| `cuda` | | `sm_60` to `sm_121` |
| `hip` | | `gfx900` to `gfx1251` |
| `oneapi` | SYCL by DPC++, a lane a work-item | `pvc`, Xe and Gen |
| `acpp` | SYCL by AdaptiveCpp | NVIDIA's and Intel's |
| `esimd` | SYCL by DPC++, explicit vectors | `pvc`; experimental, not developed any further |

## Another architecture of a known vendor

1. An entry in `common/vm/hw_descr_db.yml`. `base` names the one it takes
   everything else from: how wide a warp is, registers, shared memory,
   instruction cache.
2. What it can do that its `base` cannot, in `common/target.py`. Most questions
   there are asked by family (`AMD_GLOBAL_LOAD_LDS`, `sm_of`).
3. The oracle runs the text of any architecture on the host and holds it
   against NumPy: `Subject` in `tests/harness/subject.py` takes a description
   and the architecture's name.
4. Nothing is tuned for it at first. The tables of measurements
   ([architecture.md](architecture.md)) name architectures, and one they do not
   name keeps the general rules.

## Another language

1. A lexic in `common/vm/lexic`, from `lexic.py`: how loops, barriers, shuffles
   and launches are spelled. `lexic_factory` finds it by the backend's name.
2. A header in `include/tensorforge_device` for what the language lacks.
3. What the intermediate representation may use there, in `common/target.py`:
   registers that lanes read of each other, asynchronous copies, atomics.
4. A host shim in `tests/shim`, with which `g++` compiles a kernel's text and
   the oracle reads it, and a row in `BACKENDS` of `tests/harness/corpus.py`.

Not every feature has to come at once: `interop.FEATURES` states which backend
each was checked under, and a builder refuses what it cannot do by a
`GenerationError` that says so.

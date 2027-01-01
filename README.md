<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# TensorForge

A code generator for small (batched) tensor contraction kernels on GPUs.

It is told what one element of a mesh has to compute, a list of small matrix
and tensor operations, and writes a kernel that does it for a batch of
elements, with the function that launches it: in CUDA, HIP or SYCL.
[SeisSol](https://github.com/SeisSol/SeisSol) gets its GPU kernels this way,
described by [yateto](https://github.com/SeisSol/yateto).

## Installation

TensorForge is a Python package, i.e. you may run

```bash
pip install .
```

to install it.

## A first kernel

The product of two small matrices, for every element of a batch:

```python
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator

sizes = {'A': [20, 9], 'B': [9, 9], 'C': [20, 9]}
description = {
    'version': 14,
    'tensors': [{
        'name': name, 'datatype': 'f32', 'residence': 'memory',
        'addressing': 'n&+o&',   # an array of pointers, one an element
        'binding': None, 'flags': {'temporary': False}, 'values': None,
        'storage': {'type': 'bbox', 'shape': size,
                    'start': [0, 0], 'sizes': size}}
        for name, size in sizes.items()],
    'operations': [{             # C_ij = A_ik B_kj
        'type': 'multilinear', 'condition': [],
        'result': {'name': 'C', 'indices': ['i', 'j']},
        'args': [{'name': 'A', 'indices': ['i', 'k']},
                 {'name': 'B', 'indices': ['k', 'j']}],
        'target': [[0, -1], [-1, 1]], 'permute': [[0, 1], [0, 1]]}]}

descrs, _ = DescriptionReader('sm_90').read(description)
generator = Generator(descrs, Context('sm_90', 'cuda', Datatype.F32))
generator.generate()
print(generator.get_kernel())
print(generator.get_launcher())
```

What the numbers and letters of a description mean is in
[docs/descriptions.md](docs/descriptions.md).

The text includes what `generator.get_target_headers()` and
`generator.get_helper_headers()` name, and is linked with one file for the
language, `tensorforge_aux`. Both come with the package, and CMake finds them:

```cmake
execute_process(
  COMMAND python3 -c "import tensorforge; tensorforge.print_cmake_path()"
  OUTPUT_VARIABLE TensorForge_DIR)
set(DEVICE_BACKEND cuda)
find_package(TensorForge REQUIRED)
# TensorForge_INCLUDE_DIRS, TensorForge_SOURCES
```

## Documentation

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | how a kernel comes about, and where that is in the sources |
| [docs/descriptions.md](docs/descriptions.md) | what a frontend hands over: tensors, operations, versions |
| [docs/options.md](docs/options.md) | how an option is set, and those that matter most |
| [docs/targets.md](docs/targets.md) | the devices and languages, and how to add one |
| [tests/README.md](tests/README.md) | the tests: with a GPU, and without one |
| [tools/README.md](tools/README.md) | what looks into the generated code, and what times it |

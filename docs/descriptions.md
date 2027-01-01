<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# What a frontend hands over

A description states one kernel: its tensors, and the operations on them in
their order, for *one* element. It is plain data, dictionaries and lists, as
JSON holds them. `frontend/yateto.py` reads it (`DescriptionReader.read`), and
yateto writes it. The README has a complete one.

```text
{"version": 14, "tensors": [...], "operations": [...]}
```

## A tensor

| Field | What it says |
|---|---|
| `name` | how the operations call it |
| `datatype` | `f32`, `f64`, `i32`, `bool`, ... |
| `residence` | `memory`; `argument`, a number passed by value; `code`, numbers that stand in the kernel |
| `addressing` | where an element's copy lies, see below |
| `binding` | the address in numbers or at run time (`stride`, `offset`, `slots`, `slot`), `null` for the plain case |
| `storage` | the shape, and what of it is stored: `bbox`, a box (`start`, `sizes`), or `spp`, a list of `entries` |
| `values` | the numbers where they are known, by entry, else `null` |
| `flags` | `temporary`: nobody reads it behind the kernel; `optional`: an element may leave this output out, by a null pointer |
| `attrs` | what the caller permits and nobody has to use, e.g. `padded`, the bytes that each element starts on a multiple of |

The first axis is the one that lies contiguously in memory.

| `addressing` | |
|---|---|
| `&` | one tensor for all elements |
| `n*N+o&` | one behind the other |
| `n&+o&` | an array of pointers |
| `i*N+o&`, `i*K+k&+o&` | the same two by a list of cell numbers |
| empty | a number |

## An operation

| `type` | |
|---|---|
| `multilinear` | a product of any number of tensors, summed over the axes that the result does not have |
| `elementwise` | `optype` on each entry: `Add`, `Sqrt`, `CmpLt`, `Ternary`, ... |
| `reduction` | along axes, by `optype` |
| `repeat` | a loop that each element leaves for itself |
| `batch_reduction` | one result for all elements of a launch |
| `call` | a function of C++ that somebody else writes, for each element |

An operand has a name and the `indices` of its axes, and where it is a part of
the tensor the box that is read (`bbox`) and where that begins (`offset`). In a
`multilinear`, `target` says for each operand where its axes go: to axis 0, 1,
... of the result, or, negative, to an axis that is summed over. `permute` is
the order of the axes in `indices`. `linear` has the factor, `alpha`, and
whether the result is added to what is there, `add`.

`condition` is a list of terms that must all hold for the element, each a
number without axes (`tensor`, `version`, `negated`). An empty list means
always.

## Versions

A description states the version whose fields it uses. What a version adds is
in the comment of `YatetoFrontend.INTERFACE_VERSION`, in short:

| | |
|---|---|
| 7 | the first that is still read |
| 8 | `binding` and the two addressings by cell numbers |
| 9 | `optional` |
| 10 | `options`, those of the generator that this kernel alone asks for |
| 11 | the `bit` of a number as a condition |
| 12 | `repeat` |
| 13 | `batch_reduction` |
| 14 | `call` |

A field that is missing where its version demands it, or stated where its
version has none, is refused. A caller that has to work with an older
TensorForge as well asks `tensorforge.supports(feature, backend)`. The features
are listed in `interop.py`.

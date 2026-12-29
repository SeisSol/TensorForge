# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What is decided about a kernel before any of it is written, and what both
the generator and the lowering read of it.

* `descriptions`: the operations of a kernel, as the frontend states them.
* `stacking`: consecutive elements of the batch as one more axis of their
  operands, so that one multiplication computes them all.
* `element_group`: a section over several elements, a warp for each of them:
  its lanes, its tiles and its slots.
* `split`, `terms`: a product of a wide type made of products of narrower
  terms, which of them there are and in which order they are added.
* `budgets`: a block's registers, shared among its threads.
* `tables`: the tables of numbers a kernel's file holds.

The modules here read `common` and each other.  They read nothing of
`backend`, which writes what they decide, and nothing of `generators`, which
asks them.  `tests/tooling/test_layers.py` holds the packages to that order.
"""

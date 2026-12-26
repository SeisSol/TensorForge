# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How the text of a kernel writes an access to an array."""

#: What is added to an array's name in brackets: names, numbers and one more
#: level of brackets among them.
_LANES = r'[^][()]+(?:\([^][()]*\)[^][()]*)*'


def access(array: str) -> str:
    """A regular expression for the start of an access to `array`, as far as
    the bracket its index opens with; `array` is one itself.

    Every access reads `glb_m1[...`, but for one with a cache hint on CUDA
    whose address counts from the lane: that is `(glb_m1 + v3_lead)[...`
    (`Lexic.HINTED_ACCESS_IS_ASM`).  A test that looks for the first alone
    finds nothing where the second stands, and one that asks for no access
    passes on it."""
    return rf'(?:(?<!\w)(?:{array})|\((?:{array}) \+ {_LANES}\))\['

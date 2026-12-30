# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Zeros behind the last number of an element, in the slot form
(`tests/multi_element/test_slot_tails.py`)."""

from .edits import sub
from .files import ME_GROUP, ME_SECTION, TENSOR, YATETO

GROUPS = {
    'slottails': ('tests/multi_element/test_slot_tails.py -n 8', [
        # `Tensor.padded`, `Tensor.free_tail`: what room there is.
        ("room up to a multiple that the element does not start on",
         sub(TENSOR, "        room = min(self.padded, starts or 0)\n", "        room = self.padded\n", 1)),
        ("room between elements that lie side by side",
         sub(TENSOR, "            padded = min(padded, apart & -apart)\n", "", 1)),
        ("a promise of any number of bytes",
         sub(YATETO, "                       'padded': (16, 32, 64, 128)}\n",
             "                       'padded': range(1, 1000)}\n", 1)),
        # `slot_tails`: behind which pass.
        ("zeros behind what is added to alone",
         sub(ME_GROUP, "    for t in _slot_fresh(passes):\n        tensor = tensors[t]\n"
                       "        count = (0 if tensor.is_tmp",
             "    for t in tensors:\n        tensor = tensors[t]\n        count = (0 if tensor.is_tmp", 1)),
        ("zeros behind the last pass, whoever takes part in it",
         sub(ME_GROUP, "                      and each.when == begun)].append((tensor, count))\n",
             "                      )].append((tensor, count))\n", 1)),
        ("zeros behind the first pass that writes",
         sub(ME_GROUP, "            tails[max(n for n, each in enumerate(passes)\n",
             "            tails[min(n for n, each in enumerate(passes)\n", 1)),
        ("the zeros written twice, by the lanes and by the warp",
         sub(ME_GROUP, "or unstored(tensor) or t in staged\n", "or unstored(tensor)\n", 1)),
        # `_SlotTrip.close`: by whom, and how.
        ("the zeros written by each lane",
         sub(ME_SECTION, "                        int(tensor.bbox.upper()[1]) - 1, hint='in')\n"
                         "            live = self.stores(tensor)\n",
             "                        self.placed(tensor, self.column), hint='in')\n"
             "            live = self.stores(tensor)\n",
             1)),
        ("the zeros of an element that has no such output",
         sub(ME_SECTION, "            with b.if_(last if live is None else b.op(\n"
                         "                    'and', BOOL, live, last, hint='in')):\n",
             "            with b.if_(last):\n", 1)),
        ("a store that starts on no multiple of itself",
         sub(ME_SECTION, "        while first % width or width > count:\n", "        while width > count:\n", 1)),
        ("a store past the room",
         sub(ME_SECTION, "        while first % width or width > count:\n", "        while first % width:\n", 1)),
        # `SlotArea.tail`: with the lines out of shared memory.
        ("lines that end with the last number",
         sub(ME_GROUP, "        tail = (tensor.free_tail(align(tensor)) if begin + columns * height\n"
                       "                == int(tensor.get_actual_volume()) else 0)\n", "        tail = 0\n", 1)),
        ("the lanes of the next element over the zeros of the one ahead",
         sub(ME_SECTION, "        if area.tail and trip.mapping.elements > 1:\n", "        if False:\n", 1)),
        ("the zeros of the area left out",
         sub(ME_SECTION, "        if fresh and area.tail:\n", "        if False:\n", 1)),
        ("room for the numbers and none for the zeros",
         sub(ME_GROUP, "            + elements * tail)),\n", "            )),\n", 1)),
        ("a pitch that skips numbers, which the zeros would lie behind",
         sub(ME_GROUP, "        if self.height % self.width or self.tail:\n",
             "        if self.height % self.width:\n", 1)),
        ("the stores of the zeros not counted",
         sub(ME_GROUP, "        return (self.height * columns + self.tail) // self.width\n",
             "        return self.height * columns // self.width\n", 1)),
    ]),
}

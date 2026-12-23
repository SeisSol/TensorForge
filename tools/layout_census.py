# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How many *distinct* register layouts does the generator actually produce?

The choice between a layout algebra and a table of named layouts turns on
this number.  If the set is small and closed, a table plus an equality test
answers every question a pass can ask.  If it is open -- if new layouts keep
appearing as the operator shapes change -- the relayouts have to be derived
rather than enumerated, and that needs an algebra.

    python3 tools/layout_census.py              # all cases, half an hour
    python3 tools/layout_census.py --every 10 --target hip/gfx90a
"""
from collections import Counter

import census
from tensorforge.backend.pir import build as pirbuild

TARGETS = ['hip/gfx900', 'hip/gfx906', 'hip/gfx908', 'hip/gfx90a',
           'hip/gfx942', 'hip/gfx950', 'hip/gfx1010', 'hip/gfx1030',
           'hip/gfx1100', 'hip/gfx1200', 'hip/gfx1250', 'hip/gfx1251']

seen = Counter()
orig = pirbuild.IRBuilder.value
def value(self, *args, **kw):
    # Asked of the value that was made: which arguments made it is the
    # builder's affair, and it gets more of them.
    made = orig(self, *args, **kw)
    if made.layout is not None:
        seen[repr(made.layout)] += 1
    return made
pirbuild.IRBuilder.value = value

for _ in census.builds(census.arguments(__doc__, TARGETS).parse_args()):
    pass
print(f'distinct layouts produced: {len(seen)}')
for k, v in seen.most_common():
    print(f'   {k:28s} {v:6d} values')

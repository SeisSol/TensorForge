# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Does the A operand of fmacdpp{step} always arrive at LaneAxis(step, 1)?

If it does, that is an invariant the layouts can *check* -- the first thing
they would do beyond describing. If it does not always, the exceptions are
the interesting part.

    python3 tools/operand_layouts.py              # all cases, half an hour
    python3 tools/operand_layouts.py --every 10 --target hip/gfx90a
"""
import re
from collections import Counter

import census
from tensorforge.backend.pir import build as pirbuild
from tensorforge.backend.pir.core import LaneAxis, RegisterLayout, Value

TARGETS = ['hip/gfx900', 'hip/gfx906', 'hip/gfx908', 'hip/gfx90a',
           'hip/gfx942', 'hip/gfx1010', 'hip/gfx1100', 'hip/gfx1251']

stats = Counter()
orig = pirbuild.IRBuilder.call_stmt
def call_stmt(self, callee, *args, **kw):
    m = re.match(r'tensorforge::fmacdpp(\d+)<', callee)
    if m:
        step = int(m.group(1))
        A = args[1] if len(args) > 1 else None
        want = RegisterLayout((LaneAxis(step, 1),))
        got = A.layout if isinstance(A, Value) else None
        if got is None:
            stats['A untracked'] += 1
        elif got == want:
            stats[f'A == LaneAxis({step},1)  as expected'] += 1
        else:
            stats[f'A is {got!r}, expected {want!r}'] += 1
    m2 = re.match(r'tensorforge::transpose4x4b32', callee)
    if m2:
        stats['transposes'] += 1
    return orig(self, callee, *args, **kw)
pirbuild.IRBuilder.call_stmt = call_stmt

# and the MFMA, which is a matrix op (`IRBuilder.matrix_mac`)
origm = pirbuild.IRBuilder.matrix_mac
def matrix_mac(self, engine, shape, types, a, b, c, **kw):
    if kw.get('instruction') == 'mfma_f32_4x4x1f32':
        A = a[0] if a else None
        got = A.layout if isinstance(A, Value) else None
        stats['mfma A: ' + (repr(got) if got else 'untracked')] += 1
    return origm(self, engine, shape, types, a, b, c, **kw)
pirbuild.IRBuilder.matrix_mac = matrix_mac

for _ in census.builds(census.arguments(__doc__, TARGETS).parse_args()):
    pass
for k, v in stats.most_common():
    print(f'{v:8d}  {k}')

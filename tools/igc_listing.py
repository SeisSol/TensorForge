# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""igc_listing.py LISTING-OR-DIR...: what IGC's listing of a kernel says about
how the compiler took it, one JSON line a listing -- the figures the choices of
`Options.sycl_lane_anchor` and `Options.spmd_block_runs` are measured by.

A listing is the `*.asm` IGC writes with `IGC_ShaderDumpEnable=1` (and
`IGC_DumpToCustomDir`), plain or gzipped; a directory is searched for the
listings of TensorForge's kernels (`kernel_kernel_` in the `//.kernel` line).

  kernel, num_grf, inst_count  the header's
  spill_size, spill_refs       `//.spill size` and `//.spill GRF est. ref
                               count` of the attempt the listing is
  retry                        whether it is IGC's second attempt: the dump
                               names its files `..._1_...`, and the first
                               attempt, given up past its spill, leaves none
  loop_inst, loop_spills,      the first batch loop's instructions and scratch
  loop_fills                   writes and reads -- what an element runs: from
                               the label a backward `goto.b` (or `while`)
                               jumps to, to that jump
  mad, mad_chained,            the loop's `mad`s, those whose accumulator
  chain_share                  source is the previous `mad`'s destination,
                               and their share -- the accumulations IGC's
                               schedule put one after another, each waiting
                               for the last

The chain share is what told the losses of the anchor from its gains on the
Max 1550: 29-82 % of the `mad`s chained where it lost 1.10-1.58x the time,
within a few points of the build without it where it won.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

_HEAD = {
    'num_grf': re.compile(r'//\.thread_config numGRF=(\d+)'),
    'inst_count': re.compile(r'//\.instCount (\d+)'),
    'spill_size': re.compile(r'//\.spill size (\d+)'),
    'spill_refs': re.compile(r'//\.spill GRF est\. ref count (\d+)'),
}
_KERNEL = re.compile(r'//\.kernel (\S+)')
_LABEL = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*):$')
_BACK = re.compile(r'\b(?:goto\.b|while)\b.*?\s(_[A-Za-z0-9_]+|L\d+)'
                   r'\s+(_[A-Za-z0-9_]+|L\d+)')
_INSTR = re.compile(r'^\s*(?:\([^)]*\)\s*)?([a-z_0-9]+)(?:\.[a-z0-9.]+)?'
                    r'\s+\(\d+\|M\d+\)\s+(\S+)\s+(\S+)')


def _register(operand: str) -> str:
    """`r20` of `r20.0<1>:f` or `-r20.0<1;1,0>:f`."""
    return operand.lstrip('-~(').split('<')[0].split('.')[0]


def _read(path: Path) -> str:
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', errors='replace') as f:
            return f.read()
    return path.read_text(errors='replace')


def stats(text: str, name: str = '') -> dict:
    """The figures of one listing's text (see the module's doc)."""
    head = text[:65536]
    kernel = _KERNEL.search(head)
    out = {'file': name, 'kernel': kernel.group(1) if kernel else None,
           'retry': '_1_' in name}
    for key, rx in _HEAD.items():
        m = rx.search(head)
        out[key] = int(m.group(1)) if m else (0 if key.startswith('spill')
                                              else None)
    code, labels = [], {}
    for line in text.split('\n'):
        s = line.strip()
        m = _LABEL.match(s)
        if m:
            labels[m.group(1)] = len(code)
        elif s and not s.startswith('//'):
            code.append(line)
    loop = None
    for i, line in enumerate(code):
        m = _BACK.search(line)
        if not m:
            continue
        for target in (m.group(2), m.group(1)):
            if target in labels and labels[target] <= i:
                if loop is None or labels[target] < loop[0]:
                    loop = (labels[target], i)
                break
    first, last = loop if loop is not None else (0, len(code) - 1)
    mads = chained = spills = fills = 0
    previous = None
    for line in code[first:last + 1]:
        if 'scratch space spill' in line:
            spills += 1
        elif 'scratch space fill' in line:
            fills += 1
        m = _INSTR.match(line.split('//')[0])
        if m and m.group(1) == 'mad':
            mads += 1
            if previous is not None and _register(m.group(3)) == previous:
                chained += 1
            previous = _register(m.group(2))
    out.update(loop_found=loop is not None, loop_inst=last - first + 1,
               loop_spills=spills, loop_fills=fills, mad=mads,
               mad_chained=chained,
               chain_share=round(chained / mads, 4) if mads else 0.0)
    return out


def listings(path: Path):
    """The listings of TensorForge's kernels at `path`, a file or a dump."""
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob('*.asm*')):
        if p.name.endswith(('.asm', '.asm.gz')):
            text = _read(p)[:65536]
            m = _KERNEL.search(text)
            if m and 'kernel_kernel_' in m.group(1):
                yield p


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 2
    found = 0
    for arg in argv:
        for p in listings(Path(arg)):
            print(json.dumps(stats(_read(p), p.name)))
            found += 1
    return 0 if found else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""igc_listing.py [--check] LISTING-OR-DIR...: what IGC's listing of a kernel
says about how the compiler took it, one JSON line a listing -- the figures the
choices of `Options.sycl_lane_anchor` and `Options.spmd_block_runs` are measured
by -- and whether it lost a value on the way.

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
  unwritten                    the registers the kernel's vISA text reads and
                               nothing writes; null where the dump has no such
                               text (`*.visaasm`) beside the listing

With `--check`, only the listings with such a register, or without the text,
and a status of 1 where there are any: what a kernel reads from a register
nothing wrote is a wrong number, or none at all.  An inline asm IGC left out
showed itself this way (`tensorforge::pin`, `tensorforge_device/sycl_spmd.h`),
where the kernels were right or wrong by what the register held.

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

#: Of a vISA text: a variable's declaration, the one it lies in where it has no
#: place of its own, a variable's name, an instruction -- its predicate, its
#: name, the lanes that run it, its operands -- and a jump, its predicate and
#: where it goes.
_DECL = re.compile(r'\.decl (\w+) v_type=\w+(.*)')
_ALIAS = re.compile(r'\balias=<(%?\w+),')
_VARIABLE = re.compile(r'\b[VPTA]\d+\b')
_VISA = re.compile(r'(?:\(!?(P\d+)[^)]*\)\s*)?\S+\s*(?:\([^)]*\)\s*)?(.*)')
_JUMP = re.compile(r'(\(!?P\d+[^)]*\)\s*)?goto\s*\([^)]*\)\s*(\w+)')


def _register(operand: str) -> str:
    """`r20` of `r20.0<1>:f` or `-r20.0<1;1,0>:f`."""
    return operand.lstrip('-~(').split('<')[0].split('.')[0]


def _read(path: Path) -> str:
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', errors='replace') as f:
            return f.read()
    return path.read_text(errors='replace')


def unwritten(visa: str) -> list:
    """The variables a kernel's vISA text, as IGC writes it for the Max 1550,
    reads and nothing writes, in the order it reads them.

    What an instruction writes is its first operand, a message as well; a
    store has an address there.  A variable that lies in another one is written
    with it, and the hardware's own registers (`%r0`) and the kernel's
    arguments are written before it starts.  A branch both ways of which come
    to the same instruction decides nothing: IGC leaves such ones behind, on a
    predicate of no value."""
    place, declared, written, read = {}, set(), set(), {}
    code, labels = [], {}
    for line in visa.split('\n'):
        line = line.split('///')[0].strip()
        m = _DECL.match(line)
        if m:
            declared.add(m.group(1))
            alias = _ALIAS.search(m.group(2))
            if alias:
                place[m.group(1)] = alias.group(1)
            continue
        if line.startswith('.input'):
            written.update(_VARIABLE.findall(line))
            continue
        if line.endswith(':'):
            labels[line[:-1]] = len(code)
        elif line and not line.startswith(('.', '//')):
            code.append(line)

    def comes_to(at):
        """The first instruction from `at` on that is no jump of all lanes."""
        passed = set()
        while at < len(code) and at not in passed:
            passed.add(at)
            jump = _JUMP.match(code[at])
            if jump and not jump.group(1):
                at = labels[jump.group(2)]
        return at
    for at, line in enumerate(code):
        predicate, operands = _VISA.match(line).groups()
        jump = _JUMP.match(line)
        if predicate and not (jump and comes_to(at + 1) == comes_to(
                labels[jump.group(2)])):
            read.setdefault(predicate)
        named = _VARIABLE.findall(operands)
        if named and operands.startswith(named[0]):
            written.add(named.pop(0))
        read.update(dict.fromkeys(named))

    def lies_in(name):
        while name in place:
            name = place[name]
        return name
    filled = {lies_in(name) for name in written}
    return [name for name in read
            if lies_in(name) in declared and lies_in(name) not in filled]


def _visa(path: Path):
    """The vISA text beside the listing `path`, or None."""
    base = path.with_suffix('') if path.suffix == '.gz' else path
    for beside in (base.with_suffix('.visaasm'),
                   base.with_suffix('.visaasm.gz')):
        if beside.exists():
            return _read(beside)
    return None


def stats(text: str, name: str = '', visa: str = None) -> dict:
    """The figures of one listing's text, `visa` the vISA text beside it (see
    the module's doc)."""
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
               chain_share=round(chained / mads, 4) if mads else 0.0,
               unwritten=None if visa is None else unwritten(visa))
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
    check = '--check' in argv
    paths = [arg for arg in argv if arg != '--check']
    if not paths:
        print(__doc__)
        return 2
    found = lost = 0
    for arg in paths:
        for p in listings(Path(arg)):
            got = stats(_read(p), p.name, _visa(p))
            found += 1
            lost += got['unwritten'] != []
            if not check or got['unwritten'] != []:
                print(json.dumps(got))
    return 0 if found and not (check and lost) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

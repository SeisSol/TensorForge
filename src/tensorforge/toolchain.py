# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The vendor compilers: where they are, how a target is named to them, and
what they report about a kernel.

Everything that compiles generated code asks here -- the autotuner's
`CompiledScore`, the test harness, the benchmark builds and
`tools/register_usage.py`.  So a compiler is found the same way wherever it is
needed, an architecture is spelled the same way on every command line, and a
compiler's account of a kernel is read by one parser per vendor rather than by
one per caller.

What stays with the caller is what it builds -- an object, a cubin, a linked
test binary -- and at which optimization level: those answer the caller's
question, not the compiler's.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# -- the compilers ----------------------------------------------------------- #

@dataclass(frozen=True)
class Compiler:
    """One vendor compiler, as the generator backend it builds for sees it.

    `env` names the environment variables that point at the binary, looked up
    in order: the `TF_` spelling first, which is the package's convention, then
    the plain one other tooling tends to set.
    """
    backend: str
    binary: str
    env: Tuple[str, ...]
    #: The runtime translation unit for this language.  A linked binary needs
    #: it even though nothing calls it directly: the generated launcher does,
    #: through `CHECK_ERR`.
    aux: str
    suffix: str = '.cpp'
    #: Whether the report's register count decides how many blocks an SM
    #: holds (`register_blocks`).  Elsewhere `Resources.register_blocks` is
    #: the compiler's own occupancy figure, which is not a count of blocks.
    blocks_from_registers: bool = False

    def find(self, path: Optional[str] = None) -> Optional[str]:
        """The binary: `path` where given, else the first environment variable
        that is set, else the default name on `PATH`; None where none has one."""
        if path:
            return path
        for name in self.env:
            value = os.environ.get(name)
            if value:
                return value
        return shutil.which(self.binary)

    def language_flags(self) -> List[str]:
        """What every compilation of generated code needs, whatever it builds."""
        return ['-std=c++17']

    def target_flags(self, arch: str) -> List[str]:
        """The flags that make the build one for `arch`."""
        raise NotImplementedError

    def report_flags(self) -> List[str]:
        """The flags that make the compiler say what a kernel costs it."""
        return []

    def report_build(self, compiler: str, src: str, out_dir: str, arch: str,
                     include: str) -> Tuple[List[str], str]:
        """The command that compiles `src` for `arch` far enough for the
        compiler to report on the kernel, and the file it writes."""
        raise NotImplementedError

    def reported_spill(self, product: str) -> Optional[int]:
        """What the file `report_build` wrote says was spilled, where the log
        is not the whole account; None where it is."""
        return None

    def code_bytes(self, product: str) -> Optional[int]:
        """Bytes of machine code in the file `report_build` wrote, which the
        log does not state; None where it cannot be read."""
        return None

    def register_blocks(self, registers: int, threads: int,
                        hw) -> Optional[int]:
        """Blocks of `threads` an SM holds at `registers` per thread, where
        that is what the compiler's figure decides (`blocks_from_registers`);
        None elsewhere."""
        return None

    def listing_env(self, out_dir: str) -> Optional[Dict[str, str]]:
        """Environment under which `report_build` also writes the compiler's
        listing of the kernel into `out_dir`, for `spill_references`; None
        where the compiler writes none that says it."""
        return None

    def spill_references(self, out_dir: str) -> Optional[int]:
        """How often the kernel touches what was spilled, by the compiler's
        own estimate in the listing `listing_env` had it write; None where
        no listing says."""
        return None

    def listed_instructions(self, out_dir: str) -> Optional[int]:
        """How many instructions the listing `listing_env` had the compiler
        write counts; None where no listing says."""
        return None


def _arch_specific(arch: str) -> bool:
    """`sm_90a`, `sm_100a`: an NVIDIA part's arch-specific target."""
    return (arch.startswith('sm_') and arch.endswith('a')
            and arch[len('sm_'):-1].isdigit())


def _family_specific(arch: str) -> bool:
    """`sm_100f`: an NVIDIA family's family-specific target."""
    return (arch.startswith('sm_') and arch.endswith('f')
            and arch[len('sm_'):-1].isdigit())


def _switched_on(name: str) -> bool:
    return os.environ.get(name, '') in ('1', 'true', 'yes', 'on')


@dataclass(frozen=True)
class Nvcc(Compiler):
    blocks_from_registers: bool = True

    #: ptxas's guardrails on tensor memory (`check_flags`).
    TMEM_ACCESS_CHECK = '-Xptxas=-g-tmem-access-check'

    def language_flags(self):
        # The device headers call `constexpr` host functions from device code.
        return ['-std=c++17', '--expt-relaxed-constexpr']

    def target_flags(self, arch):
        """`-arch=sm_90` for a part; for its arch-specific target (`sm_90a`)
        the build of that target alone, and for a family-specific one
        (`sm_100f`) the build of the family's (nvcc 12.9 on).  `-arch=sm_90a`
        compiles the source for `compute_90` as well, the PTX a driver would
        JIT for another part, and ptxas refuses there every instruction only
        `sm_90a` has -- wgmma, and tcgen05 on `sm_100a` (nvcc 13.4,
        2026-11-20).

        `TF_TMEM_ACCESS_CHECK=1` rides along with a target that has tcgen05,
        as ptxas's guardrails on tensor memory (`check_flags`); off by
        default."""
        return self._target(arch) + self.check_flags(arch)

    def _target(self, arch):
        if _arch_specific(arch):
            level = arch[len('sm_'):-1]
            return [f'-gencode=arch=compute_{level}a,code=sm_{level}a']
        if _family_specific(arch):
            level = arch[len('sm_'):-1]
            return [f'-gencode=arch=compute_{level}f,code=sm_{level}f']
        return [f'-arch={arch}']

    def check_flags(self, arch) -> List[str]:
        """The checks the environment asks to have built into the code for
        `arch`: ptxas's guardrails on tensor memory where
        `TF_TMEM_ACCESS_CHECK` is set and `arch` has tcgen05
        (`Target.tcgen05`) -- `-g-tmem-access-check`, ptxas's
        `--g-tensor-memory-access-check` (CUDA 12.8 on, and on under `-g`
        already).  A tcgen05 instruction on tensor memory nobody allocated,
        at an address that is none, or a misused allocator stops the kernel
        with `CUDA_EXCEPTION_20` ("Warp Tensor Memory Access Check"), and
        tensor memory still allocated at its exit with `CUDA_EXCEPTION_21`
        ("Warp Tensor Memory Leak").

        For the GPU tests of tcgen05 to run once with the checks on -- and
        so for whatever else builds through `target_flags`, the benchmark
        and the tuner's builds among them.  Off by default: the guardrails
        are code of their own.  Not asked elsewhere, where ptxas would
        ignore the option with a note.  CUDA 13.4's ptxas has a known bug
        with an exclusive allocation of 576 columns under it (sm_107,
        `hw_descr_db.yml`): nothing here allocates exclusively yet, and
        nvcc 13.5 builds one with the check."""
        if not _switched_on('TF_TMEM_ACCESS_CHECK') or not (
                _arch_specific(arch) or _family_specific(arch)):
            return []
        from tensorforge.common.target import Target
        try:
            tcgen05 = Target(arch, 'cuda').tcgen05()
        except ValueError:
            return []
        return [self.TMEM_ACCESS_CHECK] if tcgen05 else []

    def report_flags(self):
        return ['-Xptxas=-v']

    #: Parts whose arch-specific features (`sm_90a`) the generated code may
    #: use, so that the report is for the instructions it will run.  Thor is
    #: `sm_110` (`hw_descr.RENAMED`).
    ARCH_SPECIFIC = ('sm_90', 'sm_100', 'sm_103', 'sm_107', 'sm_110',
                     'sm_120', 'sm_121')

    def report_build(self, compiler, src, out_dir, arch, include):
        flags = self.target_flags(arch)
        if not arch.endswith('a') and arch in self.ARCH_SPECIFIC:
            # A cubin is the one target, so `-arch` builds no PTX besides.
            flags = [f'-arch={arch}a']
        product = os.path.join(out_dir, 'k.cubin')
        return ([compiler, '-cubin', *self.language_flags(),
                 *self.report_flags(), *flags,
                 '-I', include, '-o', product, src], product)

    def register_blocks(self, registers, threads, hw):
        # Registers are allocated per thread in units of eight.
        per_thread = -(-registers // 8) * 8
        return hw.max_reg_per_block // max(1, per_thread * threads)

    def code_bytes(self, product):
        # A cubin holds each kernel's code in a `.text.<name>` section, and
        # the source holds one kernel: the sum is the kernel with whatever
        # it calls and did not inline.
        sizes = elf_section_sizes(product)
        text = [size for name, size in sizes.items() if name.startswith('.text.')]
        return sum(text) if text else None


@dataclass(frozen=True)
class Hipcc(Compiler):
    """ROCm's `hipcc`.

    `TF_HIPCC_OPTIONS` rides along with the target, split as a shell would,
    e.g. `-mllvm -amdgpu-sched-strategy=max-ilp`: the AMDGPU backend's
    scheduler and occupancy knobs exist only as compiler flags, clang has no
    source spelling for them, and an experiment with them is otherwise a
    patched toolchain.  With the target, every build of generated code takes
    them -- the benchmark, the harness, the compiler's report -- and so does
    every cache keyed on the flags.
    """

    def target_flags(self, arch):
        extra = shlex.split(os.environ.get('TF_HIPCC_OPTIONS', ''))
        return [f'--offload-arch={arch}', *extra]

    def report_flags(self):
        return ['-Rpass-analysis=kernel-resource-usage']

    def report_build(self, compiler, src, out_dir, arch, include):
        # The code object itself rather than an offload bundle around it,
        # so that its size can be read (`code_bytes`).
        product = os.path.join(out_dir, 'k.o')
        return ([compiler, '-x', 'hip', '-c', *self.language_flags(),
                 *self.report_flags(), *self.target_flags(arch),
                 '--offload-device-only', '--no-gpu-bundle-output', '-O3',
                 '-I', include, '-o', product, src], product)

    def code_bytes(self, product):
        # A code object holds its functions in `.text`: the kernel with
        # whatever it calls and did not inline.  MI210's 32 KB of
        # instruction cache is where the size decides (`hw_descr_db.yml`).
        sizes = elf_section_sizes(product)
        text = [size for name, size in sizes.items()
                if name == '.text' or name.startswith('.text.')]
        return sum(text) if text else None


@dataclass(frozen=True)
class Icpx(Compiler):
    """oneAPI's `icpx`, for the SPMD and the explicit-SIMD lowering alike.

    A target means an ahead-of-time build: a JIT build never reaches IGC, so
    it reports nothing, and it moves the device compilation into the first
    launch.  `TF_ICPX_DEVICE_OPTIONS` reaches the device compiler, e.g.
    `-internal_options -ze-opt-disable-sendwarwa`.  The binary needs the
    environment `setvars.sh` makes; a path alone reaches the driver, not the
    device compiler behind it.
    """

    def language_flags(self):
        return ['-fsycl', '-std=c++17']

    def target_flags(self, arch):
        extra = os.environ.get('TF_ICPX_DEVICE_OPTIONS', '').strip()
        return ['-fsycl-targets=spir64_gen', '-Xsycl-target-backend',
                f'-device {arch}' + (f' {extra}' if extra else '')]

    def report_build(self, compiler, src, out_dir, arch, include):
        # Linked, as a shared object: the ahead-of-time device build runs at
        # link time, and `-c` leaves `-device` unused and IGC silent.
        product = os.path.join(out_dir, 'k.so')
        return ([compiler, *self.language_flags(), *self.report_flags(),
                 *self.target_flags(arch), '-O3', '-shared', '-fPIC',
                 '-I', include, '-o', product, src], product)

    def reported_spill(self, product):
        return zeinfo_spill(product)

    def listing_env(self, out_dir):
        return {'IGC_ShaderDumpEnable': '1',
                'IGC_DumpToCustomDir': os.path.join(out_dir, 'listing')}

    def spill_references(self, out_dir):
        return igc_spill_references(os.path.join(out_dir, 'listing'))

    def listed_instructions(self, out_dir):
        return igc_instructions(os.path.join(out_dir, 'listing'))


@dataclass(frozen=True)
class Acpp(Compiler):
    #: What AdaptiveCpp calls the way to a vendor's devices, by how the
    #: vendor's architectures begin.
    WAYS = {'sm_': 'cuda', 'gfx': 'hip'}

    def target_flags(self, arch):
        """NVIDIA's devices and AMD's are named with the way to them,
        `cuda:sm_90` and `hip:gfx942`; every other one is reached by
        `generic`, the code AdaptiveCpp compiles when the kernels run."""
        way = next((way for prefix, way in self.WAYS.items()
                    if arch.startswith(prefix)), None)
        return ['--acpp-targets=' + (f'{way}:{arch}' if way else 'generic')]


#: Keyed by the generator backend.  `oneapi` and `esimd` are one compiler and
#: two code generators, so they share an entry's settings but not its name.
COMPILERS: Dict[str, Compiler] = {
    'cuda': Nvcc('cuda', 'nvcc', ('TF_NVCC', 'NVCC'), 'tensorforge_aux.cu',
                 suffix='.cu'),
    'hip': Hipcc('hip', 'hipcc', ('TF_HIPCC', 'HIPCC'), 'tensorforge_aux.cpp'),
    'oneapi': Icpx('oneapi', 'icpx', ('TF_ICPX', 'ICPX'),
                   'tensorforge_aux_sycl.cpp'),
    'esimd': Icpx('esimd', 'icpx', ('TF_ICPX', 'ICPX'),
                  'tensorforge_aux_sycl.cpp'),
    'acpp': Acpp('acpp', 'acpp', ('TF_ACPP', 'ACPP'),
                 'tensorforge_aux_sycl.cpp'),
}

#: The compiler that reports on a vendor's hardware.
_VENDOR = {'nvidia': 'cuda', 'amd': 'hip', 'intel': 'oneapi'}


def compiler_for_vendor(vendor: str) -> Optional[Compiler]:
    backend = _VENDOR.get(vendor)
    return COMPILERS[backend] if backend else None


def include_dir() -> str:
    """The device headers of this installation."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'include')


def runtime_digest(root: Optional[str] = None) -> str:
    """A digest of the device runtime a generated kernel is compiled with:
    every file under `root` (`include_dir` by default), by path and content.

    For whoever caches a build by what went into it.  The generated source
    names the runtime's functions and does not hold them, so a cache keyed on
    that source alone hands back a binary compiled against the runtime as it
    was -- the test harness did exactly that after `transpose16x16b32` was
    corrected in `hip.h`, and every product on the sixteen-wide tile kept
    failing on an MI300A with the fix in place.
    """
    import hashlib
    root = root or include_dir()
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in sorted(os.walk(root)):
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            h.update(os.path.relpath(path, root).encode())
            with open(path, 'rb') as f:
                h.update(f.read())
    return h.hexdigest()[:16]


@dataclass
class Toolchain:
    """Compiler paths a caller names, per vendor.

    A path given here wins; otherwise `Compiler.find` decides, from the
    environment and then from `PATH`.
    """
    nvcc: Optional[str] = None
    hipcc: Optional[str] = None
    icpx: Optional[str] = None
    include: Optional[str] = None

    def compiler(self, vendor: str) -> Optional[str]:
        entry = compiler_for_vendor(vendor)
        if entry is None:
            return None
        given = {'nvidia': self.nvcc, 'amd': self.hipcc,
                 'intel': self.icpx}[vendor]
        return entry.find(given)

    def include_dir(self) -> str:
        return self.include or include_dir()


# -- what they report -------------------------------------------------------- #
#
# Each reader returns the fields it found, keyed in the vocabulary of AMDGPU's
# resource remarks -- `vgprs`, `agprs`, `sgprs`, `scratchsize`, `ldssize`,
# `occupancy`, `vgprsspill` -- so that a caller comparing configurations needs
# no per-vendor case.  A field the compiler did not state is absent, not zero:
# a missing number compared as zero would rank configurations equal instead of
# declining to rank them.  Where a translation unit holds several kernels,
# each field is the largest, since a budget is per kernel and the largest is
# the only reading that cannot understate.

#: `-Rpass-analysis=kernel-resource-usage`, one remark per field.  Not a list
#: of field names: half of them carry their unit in brackets before the colon
#: -- `ScratchSize [bytes/lane]`, `Occupancy [waves/SIMD]`, `LDS Size
#: [bytes/block]` -- and the spills are `SGPRs Spill` and `VGPRs Spill`, not
#: one count.  So this takes whatever `name: integer` the remarks contain and
#: normalizes the name afterwards; `Function Name` and `Dynamic Stack: False`
#: do not match.
_REMARK = re.compile(
    r'remark:\s*(?P<field>[A-Za-z][A-Za-z ]*?)\s*'
    r'(?:\[[^\]]*\])?\s*:\s*(?P<value>-?[0-9]+)\b')

#: `nvcc -Xptxas=-v`: a comma-separated list of `<number> bytes <what>`, with
#: the register count written the other way round (`Used 93 registers`), so
#: it takes two patterns.  `cmem[0]` is constant memory and matches neither.
_PTXAS_REGS = re.compile(r'Used\s+(?P<value>\d+)\s+registers')
_PTXAS_FIELD = re.compile(
    r'(?P<value>\d+)\s+bytes\s+(?P<field>smem|spill stores|spill loads|'
    r'stack frame)')

#: What IGC prints about an ahead-of-time build.  It has no per-kernel
#: resource remark -- the register count goes to a shader dump under
#: `/tmp/IntelIGC`, whose format moves with the driver -- so what the command
#: line carries is when a kernel spills.  `Spill memory used = 33088 bytes for
#: kernel ...` is the spelling of IGC 2026, for ESIMD and SPMD alike; the other
#: two are older ones.
_IGC_SPILL = re.compile(
    r"(?:kernel|Kernel)\s+.*?\bspill(?:s|ed)?\b.*?(?P<value>\d+)\s*bytes"
    r"|spill(?:ed)?\s+(?P<value2>\d+)\s*bytes"
    r"|spill memory used\s*=\s*(?P<value3>\d+)\s*bytes", re.I)
#: IGC's word for a kernel it compiled twice: the first attempt blew the
#: register file and it retries with another strategy.
_IGC_RETRY = re.compile(r'\[RetryManager\]\s+Start recompilation', re.I)
#: The warning IGC prints for a kernel that spills, with the register file it
#: was given -- 128 or 256 general registers a thread (`Options.sycl_grf`) --
#: and the spill, without a unit in oneAPI 2025 and 2026: `kernel _ZTS...
#: compiled SIMD16 allocated 128 regs and spilled around 404`.  The first
#: pattern of `_IGC_SPILL` needs the "bytes" older drivers wrote, so before
#: this every SeisSol kernel on PVC read as one that fits.
_IGC_ALLOC = re.compile(
    r'compiled\s+SIMD\d+\s+allocated\s+(?P<grf>\d+)\s+regs'
    r'(?:\s+and\s+spilled\s+around\s+(?P<spill>\d+))?', re.I)


def _keep_max(fields: Dict[str, int], key: str, value: int) -> None:
    fields[key] = max(fields.get(key, value), value)


def remark_fields(log: str) -> Dict[str, int]:
    """Every numeric AMDGPU resource remark, keyed by its squashed lower-case
    name (`VGPRs Spill` -> `vgprsspill`)."""
    fields: Dict[str, int] = {}
    for m in _REMARK.finditer(log):
        key = m.group('field').strip().lower().replace(' ', '')
        _keep_max(fields, key, int(m.group('value')))
    return fields


def ptxas_fields(log: str) -> Dict[str, int]:
    """`nvcc -Xptxas=-v`, in the AMDGPU vocabulary.

    The register count lands under `vgprs`: NVIDIA has one register file where
    CDNA has two, so `vgprs + agprs` reads correctly with `agprs` absent.  The
    stack frame is `scratchsize`, shared memory `ldssize`.  Spill stores and
    spill loads are kept as they are, and `vgprsspill` is the larger of the
    two -- the same traffic seen from both ends -- where either is nonzero.
    """
    fields: Dict[str, int] = {}
    for m in _PTXAS_REGS.finditer(log):
        _keep_max(fields, 'vgprs', int(m.group('value')))
    names = {'smem': 'ldssize', 'stack frame': 'scratchsize',
             'spill stores': 'spillstores', 'spill loads': 'spillloads'}
    for m in _PTXAS_FIELD.finditer(log):
        _keep_max(fields, names[m.group('field')], int(m.group('value')))
    spill = max(fields.get('spillstores', 0), fields.get('spillloads', 0))
    if spill:
        fields['vgprsspill'] = spill
    return fields


#: The heading `nvcc -Xptxas=-v` gives each entry function it reports on,
#: under its linkage name; that entry's lines follow, up to the next one.
_PTXAS_ENTRY = re.compile(r"Compiling entry function '(?P<name>[^']+)'")


def _source_name(linkage: str) -> str:
    """A function's own name from its linkage name: C's as it stands, a
    mangled global one's -- `_Z<length><name><parameters>` -- the name."""
    m = re.match(r'_Z(\d+)', linkage)
    if m is None:
        return linkage
    return linkage[m.end():m.end() + int(m.group(1))]


def ptxas_entries(log: str, names: Tuple[str, ...]) -> str:
    """What `nvcc -Xptxas=-v` said about the entry functions `names` alone:
    each one's heading and the lines after it, up to the next heading; empty
    where it names none of them.  For a translation unit that holds other
    kernels besides -- the small batches' (`Options.batch_dispatch`) --
    whose figures `ptxas_fields` would otherwise take the largest of."""
    heads = list(_PTXAS_ENTRY.finditer(log))
    parts = []
    for i, m in enumerate(heads):
        if _source_name(m.group('name')) in names:
            end = heads[i + 1].start() if i + 1 < len(heads) else len(log)
            parts.append(log[m.start():end])
    return ''.join(parts)


def igc_fields(log: str) -> Dict[str, int]:
    """What an Intel build says, which is whether it spilled.

    `vgprsspill` in bytes where IGC states a size, and 1 -- spilled, amount
    unknown -- where it only reports a retry, so that such a build ranks
    behind every one that did not; `grf`, the general registers a thread was
    given, where the spill warning names them.  Silence is the answer "no
    spill", not a failure to parse: IGC says nothing about a kernel that
    fits.
    """
    spill = 0
    grf = 0
    for m in _IGC_SPILL.finditer(log):
        spill = max(spill, int(m.group('value') or m.group('value2')
                               or m.group('value3')))
    for m in _IGC_ALLOC.finditer(log):
        grf = max(grf, int(m.group('grf')))
        if m.group('spill'):
            spill = max(spill, int(m.group('spill')))
    if not spill and _IGC_RETRY.search(log):
        spill = 1
    out = {'vgprsspill': spill} if spill else {}
    if grf:
        # General registers a thread, not registers a lane: a field of its
        # own, which nothing reads as `vgprs`.
        out['grf'] = grf
    return out


def report_fields(backend: str, log: str) -> Dict[str, int]:
    """What the compiler of `backend` said about a build, in one vocabulary."""
    if backend == 'cuda':
        return ptxas_fields(log)
    if backend == 'hip':
        return remark_fields(log)
    if backend in ('oneapi', 'esimd'):
        return igc_fields(log)
    return {}


@dataclass(frozen=True)
class Resources:
    """What a compiler reports for one kernel, in the terms a ranking uses."""
    registers: Optional[int]
    spill_bytes: int
    #: Blocks the register file admits per SM, where it can be said.
    register_blocks: Optional[int] = None
    #: Bytes of machine code, where the build's file says (`code_bytes`).
    code_bytes: Optional[int] = None
    #: Bytes of spill stores alone, where the report tells them from the
    #: loads (ptxas); None elsewhere.  What `Options.wrap_outputs`' check
    #: weighs, as its slack was measured (`Generator._check_outputs`).
    spill_stores: Optional[int] = None


def elf_section_sizes(path: str) -> Dict[str, int]:
    """Section name to size for a 64-bit little-endian ELF file -- a cubin,
    an AMD code object -- and empty for anything else or nothing at all."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError:
        return {}
    if len(data) < 64 or data[:4] != b'\x7fELF' or data[4:6] != b'\x02\x01':
        return {}
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3A)
    if shoff + shnum * shentsize > len(data) or shstrndx >= shnum:
        return {}

    def header(index):
        # sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size
        return struct.unpack_from('<IIQQQQ', data, shoff + index * shentsize)

    names = header(shstrndx)[4]
    sizes = {}
    for index in range(shnum):
        name, _, _, _, _, size = header(index)
        start = names + name
        end = data.find(b'\0', start)
        if end < 0:
            return {}
        sizes[data[start:end].decode('ascii', 'replace')] = size
    return sizes


def resources(backend: str, log: str) -> Optional[Resources]:
    """The report as a ranking reads it, or None where it states nothing.

    On NVIDIA the spilling is the traffic, stores and loads together, and
    the stores are kept apart besides.  On AMD the registers are both files
    and the spilling is the scratch size; the occupancy it reports, waves per
    SIMD, stands in for the blocks.  An Intel build is always a report -- see
    `igc_fields` -- and never has registers.
    """
    fields = report_fields(backend, log)
    if backend == 'cuda':
        if 'vgprs' not in fields:
            return None
        return Resources(fields['vgprs'], fields.get('spillstores', 0)
                         + fields.get('spillloads', 0),
                         spill_stores=fields.get('spillstores', 0))
    if backend == 'hip':
        if 'vgprs' not in fields:
            return None
        return Resources(fields['vgprs'] + fields.get('agprs', 0),
                         fields.get('scratchsize', 0), fields.get('occupancy'))
    if backend in ('oneapi', 'esimd'):
        return Resources(None, fields.get('vgprsspill', 0))
    return None


#: `spill_size:      13888` in the binary's `.ze_info`, which is the only
#: place IGC states it for a SPMD build.
_IGC_SPILL_REFS = re.compile(r'//\.spill GRF est\. ref count\s+(\d+)')
_IGC_INSTRUCTIONS = re.compile(r'//\.instCount\s+(\d+)')


def igc_spill_references(listing_dir: str) -> Optional[int]:
    """IGC's estimate of how often a kernel references what it spilled, from
    the listings its shader dump writes (`IGC_ShaderDumpEnable`): the header
    line `//.spill GRF est. ref count N` of each `.asm`, the largest where a
    build left more than one (a retried compile writes a second, a few
    references apart).  None where no listing states it -- no dump, or a
    kernel that spills nothing, whose header has no such line, which is
    then 0 if a listing exists at all.

    The scratch IGC reports (`zeinfo_spill`) is how much it spilled, and
    not how often it goes there: eight lanes of the order-6
    `neighboringFlux` in double precision hold 1.38 times the scratch of
    sixteen and reference it 7.6 times as often (5086 against 672,
    IGC 2.41.5).
    """
    listings = []
    for root, _, files in os.walk(listing_dir):
        listings += [os.path.join(root, f) for f in files
                     if f.endswith('.asm')]
    if not listings:
        return None
    refs = 0
    for path in listings:
        try:
            with open(path, errors='replace') as f:
                head = f.read(65536)
        except OSError:
            continue
        m = _IGC_SPILL_REFS.search(head)
        if m:
            refs = max(refs, int(m.group(1)))
    return refs


def igc_instructions(listing_dir: str) -> Optional[int]:
    """How many instructions IGC wrote for the kernel, from the header line
    `//.instCount N` of the listings its shader dump writes -- the largest
    where a build left more than one; None where none says.  What the
    kernel's code comes to, where the build reports no size of its own: an
    order-8 `derivative` in double is 95188 of them (IGC 2.41.5)."""
    count = None
    for root, _, files in os.walk(listing_dir):
        for name in files:
            if not name.endswith('.asm'):
                continue
            try:
                with open(os.path.join(root, name), errors='replace') as f:
                    head = f.read(65536)
            except OSError:
                continue
            m = _IGC_INSTRUCTIONS.search(head)
            if m:
                count = max(count or 0, int(m.group(1)))
    return count


_ZEINFO_SPILL = re.compile(rb'spill_size:\s*(\d+)')
#: The note itself, to tell "it says no spilling" from "it does not say
#: anything because it is not there".
_ZEINFO_NOTE = re.compile(rb'ze_info|payload_arguments|execution_env')
#: What the vector backend writes instead.  A `-vc-codegen` build carries no
#: `spill_size:` line at all; what it spills appears as the per-thread scratch
#: buffer it asks the runtime for, and a build that spills nothing has no such
#: buffer.
_ZEINFO_SCRATCH = re.compile(
    rb'-\s*type:\s*scratch\s*\n\s*usage:\s*\w+\s*\n\s*size:\s*(\d+)')


def zeinfo_spill(path: str) -> Optional[int]:
    """What an ahead-of-time Intel binary says it spilled, or None where
    there is nothing to ask.

    IGC says nothing on the console about a SPMD kernel that spills -- the
    build of `elastic-o6s:neighboringFlux` at sixteen lanes prints not one
    word and carries 13888 bytes of spilling, 55 spill and 72 fill messages in
    its ISA, while the same kernel at 32 lanes has none.  So the log is not
    where to look: the figure is in the `.ze_info` note of the object, and
    that is in the file whatever the compiler chose to print.

    Read as bytes rather than parsed as ELF: the note is text in a section
    whose name has moved between releases, and one regular expression over the
    file is both shorter and harder to break.

    Three answers and not two.  No object: nothing is known.  An object whose
    note is there and names neither a `spill_size` nor a scratch buffer: no
    spilling, which is what the note not mentioning it means.  An object with
    no note at all: nothing is known either, which is not the same as zero.

    Two spellings, because the two backends do not write the same note.  A
    SPMD build states `spill_size:`.  A `-vc-codegen` build -- every
    explicit-SIMD kernel -- states none, ever, and puts what it spills in the
    per-thread scratch buffer it asks the runtime for:

        per_thread_memory_buffers:
          - type:            scratch
            usage:           single_space
            size:            10688

    That is the 32-lane build of `elastic-o6d:localFluxAll`, whose ISA carries
    1376 spill messages; the same kernel at sixteen lanes has no such buffer
    and spills nothing.  Reading only the first spelling would make every
    explicit-SIMD candidate come back spill-free -- the two lane counts
    indistinguishable to the one scorer able to tell them apart, since the
    modelled footprint puts them half a percent apart (79760 B against 79396)
    while the clock puts them at 99.45 ns an element against 33.07.
    """
    try:
        with open(path, 'rb') as f:
            blob = f.read()
    except OSError:
        return None                    # no object: nothing is known
    figures = [int(m.group(1)) for m in _ZEINFO_SPILL.finditer(blob)]
    if figures:
        return max(figures)            # it says so
    scratch = [int(m.group(1)) for m in _ZEINFO_SCRATCH.finditer(blob)]
    if scratch:
        return max(scratch)            # the vector backend says it this way
    if _ZEINFO_NOTE.search(blob):
        return 0                       # the note is there and does not
    return None                        # no note: nothing is known either


_NEO_REVISION: Dict[str, Optional[str]] = {}

#: The environment variable that names the compute-runtime the kernels are
#: built with, for a build that generates them on one machine and compiles them
#: on another: the `ocloc` on PATH, if there is one, is not theirs then.  It
#: takes what `ocloc query NEO_REVISION` says on the other machine, `40196.8`,
#: or the release, `26.40.40196.8`.
NEO_REVISION_ENV = 'TF_INTEL_NEO_REVISION'

_STATED_REVISION = re.compile(r'(?:\d\d\.\d\d?\.)?(\d{5,6}(?:\.\d+)?)')


def stated_neo_revision() -> Optional[str]:
    """The compute-runtime build `NEO_REVISION_ENV` names, or None where it
    names none.  What is no build is an error, since the kernels would go by
    the `ocloc` on PATH otherwise, and nobody would know."""
    stated = os.environ.get(NEO_REVISION_ENV, '').strip()
    if not stated:
        return None
    build = _STATED_REVISION.fullmatch(stated)
    if build is None:
        raise ValueError(
            f'{NEO_REVISION_ENV}={stated!r} names no build of the Intel '
            f'compute-runtime: it takes what `ocloc query NEO_REVISION` says '
            f'where the kernels are compiled, such as 40196.8, or the '
            f'release, such as 26.40.40196.8')
    return build.group(1)


def intel_neo_revision(ocloc: Optional[str] = None) -> Optional[str]:
    """The compute-runtime build `ocloc` belongs to, or None where there is no
    `ocloc` to ask: `39758` for 26.35.39758.x, `40196.8` for 26.40.40196.8.

    The runtime pins the IGC it ships with, and IGC is what a kernel's
    correctness can depend on: 26.35 pairs with IGC 2.41.5, which miscompiles
    a lane-guarded register write that 2.42.6 gets right
    (`GlbToRegLoader._fresh_window`).  2.40.13 (NEO 39395.13) gets that write
    right in the volume, but not in the elastic order-5 `fsgKernel`'s DPAS
    build (SNG2 569382), and shares a register across the arms of a lane
    branch in other shapes as 2.41.5 does (569217): the window loads go
    unguarded under both (`load.UNGUARD_REVISIONS`), and DPAS needs 2.42 or
    later (`intel_spmd.GATE_REVISION`).  Asked once per `ocloc`, in a directory of
    its own: `ocloc query` writes its answer into a file there too.  Not asked
    where another one is stated (`NEO_REVISION_ENV`), but for an `ocloc` the
    caller names.
    """
    import subprocess
    import tempfile
    stated = stated_neo_revision()
    if stated is not None and ocloc is None:
        return stated
    path = ocloc or shutil.which('ocloc')
    if path is None:
        return None
    if path not in _NEO_REVISION:
        answer = None
        try:
            with tempfile.TemporaryDirectory() as cwd:
                p = subprocess.run([path, 'query', 'NEO_REVISION'], cwd=cwd,
                                   capture_output=True, text=True, timeout=60)
                lines = [l.strip() for l in p.stdout.splitlines() if l.strip()]
                if p.returncode == 0 and lines:
                    answer = lines[-1]
        except (OSError, subprocess.SubprocessError):
            answer = None
        _NEO_REVISION[path] = answer
    return _NEO_REVISION[path]


class CompilerFaultWarning(UserWarning):
    """The kernels are built with a compiler that gets some of them wrong."""


#: The first compute-runtime build whose IGC has the repairs kernels for the
#: Data Center GPU Max need: 25.22.33944.8, with IGC 2.12.5.  Up to version
#: 2.11 IGC puts a thread's accesses to scratch space in order by 16 bits of
#: their places, so that what is spilled past 64 KiB may be read back before
#: it is there.  Up to 2.7.1 its workaround `PVCSendWARWA` is missing or
#: switched off: a register that is written right behind the message that read
#: it may change what the message carries, in one launch of ten or of many
#: thousand.
NEO_BUILD_FROM = 33944

#: Whether `warn_of_igc` has looked at the compiler.
_LOOKED_AT_IGC = False


def _compute_runtime() -> Optional[str]:
    """The compute-runtime the kernels are built with: the build that is stated
    (`NEO_REVISION_ENV`), or the release the `ocloc` on PATH belongs to,
    `26.40.40196.8`; None where neither says.

    The release and not the build (`intel_neo_revision`), and from the file
    `ocloc query` writes: 23.43 prints nothing, and for its build it writes the
    name of a variable that nobody filled in."""
    import subprocess
    import tempfile
    stated = stated_neo_revision()
    path = shutil.which('ocloc')
    if stated is not None or path is None:
        return stated
    try:
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run([path, 'query', 'OCL_DRIVER_VERSION'], cwd=cwd,
                           capture_output=True, timeout=60)
            with open(os.path.join(cwd, 'OCL_DRIVER_VERSION'),
                      errors='replace') as f:
                return f.read().strip('\0\n ')
    except (OSError, subprocess.SubprocessError):
        return None


def warn_of_igc(target) -> None:
    """Say, once a process, that the kernels for `target` are built with an
    IGC that is known to get some of them wrong: on the Data Center GPU Max,
    one before `NEO_BUILD_FROM`.  Nothing where no `ocloc` is on PATH or it
    does not say which it is, and nothing for AdaptiveCpp, whose kernels the
    driver compiles where they run."""
    global _LOOKED_AT_IGC
    if (_LOOKED_AT_IGC or target.hw.model != 'pvc'
            or not isinstance(COMPILERS.get(target.backend), Icpx)):
        return
    _LOOKED_AT_IGC = True
    runtime = _compute_runtime()
    build = _STATED_REVISION.fullmatch(runtime or '')
    if build is None or int(build.group(1).split('.')[0]) >= NEO_BUILD_FROM:
        return
    import warnings
    where = (NEO_REVISION_ENV if stated_neo_revision() is not None
             else 'the `ocloc` on PATH')
    warnings.warn(
        f'The compute-runtime {runtime} ({where}) may build kernels for the '
        f'Data Center GPU Max that return wrong numbers, some in every launch '
        f'and any of them in a rare one: its IGC mixes up what a thread '
        f'spills past 64 KiB, and one before 2.7.2 lacks a workaround the '
        f'hardware needs.  Use the compute-runtime 25.22 (IGC 2.12.5) or '
        f'later; TensorForge is tested with 26.40.40196.8 (IGC 2.42.6).',
        CompilerFaultWarning, stacklevel=4)


def elf_undefined_symbols(path: str) -> Optional[List[str]]:
    """The names a 64-bit little-endian ELF file's symbol tables leave
    undefined -- what its loader has to find elsewhere -- or None for
    anything that is not such a file."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError:
        return None
    if len(data) < 64 or data[:4] != b'\x7fELF' or data[4:6] != b'\x02\x01':
        return None
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum = struct.unpack_from('<HH', data, 0x3A)
    if shoff + shnum * shentsize > len(data):
        return None

    def header(index):
        # sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link,
        # sh_info, sh_addralign, sh_entsize
        return struct.unpack_from('<IIQQQQIIQQ', data, shoff + index * shentsize)

    names = []
    for index in range(shnum):
        _, kind, _, _, offset, size, link, _, _, entsize = header(index)
        if kind not in (2, 11) or entsize < 24 or link >= shnum:
            continue                   # neither SHT_SYMTAB nor SHT_DYNSYM
        strings = header(link)[4]
        for at in range(offset, min(offset + size, len(data)) - 23, entsize):
            # st_name, st_info, st_other, st_shndx
            name, _, _, shndx = struct.unpack_from('<IBBH', data, at)
            if shndx or not name:
                continue               # defined, or the null symbol
            start = strings + name
            end = data.find(b'\0', start)
            if end > start:
                names.append(data[start:end].decode('ascii', 'replace'))
    return names


#: The builtin `Options.sycl_dpas` calls, and a kernel that calls it the way
#: `tensorforge_device/sycl_spmd.h` declares it: by name, for IGC to resolve.
DPAS_TF32_BUILTIN = 'intel_sub_group_tf32_tf32_matrix_mad_k8'
#: The earliest compute-runtime build seen to resolve it, with IGC 2.40.13:
#: what is said of a build that is stated and cannot be asked.
DPAS_TF32_FROM = 39395

_DPAS_TF32_PROBE = f'''\
float8 __attribute__((overloadable)) {DPAS_TF32_BUILTIN}(float4 a, float8 b,
                                                        float8 acc);
__attribute__((intel_reqd_sub_group_size(16)))
kernel void probe(global float8 *out, global const float4 *a,
                  global const float8 *b) {{
  size_t i = get_global_id(0);
  out[i] = {DPAS_TF32_BUILTIN}(a[i], b[i], out[i]);
}}
'''

_DPAS_TF32: Dict[Tuple[str, str], Optional[bool]] = {}


def intel_dpas_tf32(device: str = 'pvc',
                    ocloc: Optional[str] = None) -> Optional[bool]:
    """Whether the IGC behind `ocloc` -- the one on PATH, which an
    ahead-of-time DPC++ build runs -- resolves the TF32 DPAS builtin for
    `device`; None where there is no `ocloc` to ask.

    Asked by building a kernel that calls it, since nothing else says so:
    IGC 2.41.5 (runtime 26.35) turns the call into `dpas.8x8`, while IGC
    1.0.15468 (runtime 23.43, SNG2's own) reports "Build succeeded" and leaves
    it an undefined symbol of the binary, which the runtime's link of the
    module stops at, at the first launch.  So the answer is the binary's
    symbol table, not ocloc's word; a build that fails is a no as well.
    Asked once per `ocloc` and device, in a directory of its own.  For a
    compute-runtime that is stated (`NEO_REVISION_ENV`) its build answers
    (`DPAS_TF32_FROM`).
    """
    import subprocess
    import tempfile
    stated = stated_neo_revision()
    if ocloc is None and stated is not None:
        return int(stated.split('.')[0]) >= DPAS_TF32_FROM
    path = ocloc or shutil.which('ocloc')
    if path is None:
        return None
    key = (path, device)
    if key not in _DPAS_TF32:
        answer: Optional[bool] = None
        try:
            with tempfile.TemporaryDirectory() as cwd:
                with open(os.path.join(cwd, 'probe.cl'), 'w') as f:
                    f.write(_DPAS_TF32_PROBE)
                out = os.path.join(cwd, 'out')
                p = subprocess.run([path, 'compile', '-file', 'probe.cl',
                                    '-device', device, '-out_dir', out,
                                    '-output', 'probe', '-q'], cwd=cwd,
                                   capture_output=True, text=True,
                                   timeout=300)
                answer = False
                if p.returncode == 0 and os.path.isdir(out):
                    tables = [elf_undefined_symbols(os.path.join(out, name))
                              for name in sorted(os.listdir(out))]
                    tables = [t for t in tables if t is not None]
                    answer = bool(tables) and not any(
                        DPAS_TF32_BUILTIN in name
                        for table in tables for name in table)
        except (OSError, subprocess.SubprocessError):
            answer = None
        _DPAS_TF32[key] = answer
    return _DPAS_TF32[key]


#: IGC's own forms of the 2D block messages that take an LSC cache option:
#: a read and a write of a lane slot, and a prefetch (`sycl_spmd.h`,
#: `Options.sycl_element_streaming`, `Options.sycl_element_prefetch`).
BLOCK2D_CACHEOPTS_BUILTINS = (
    '__builtin_IB_subgroup_block_read_flat_cacheopts_u32_wi8_m8k16v1',
    '__builtin_IB_subgroup_block_write_flat_cacheopts_u32_wi8_m8k16v1',
    '__builtin_IB_subgroup_block_read_flat_prefetch_u32_m8k64v1')

_BLOCK2D_CACHEOPTS_PROBE = f'''\
uint8 {BLOCK2D_CACHEOPTS_BUILTINS[0]}(long base, int width, int height,
    int pitch, int2 coord, int cache);
void {BLOCK2D_CACHEOPTS_BUILTINS[1]}(long base, int width, int height,
    int pitch, int2 coord, uint8 data, int cache);
void {BLOCK2D_CACHEOPTS_BUILTINS[2]}(long base, int width, int height,
    int pitch, int2 coord, int cache);
__attribute__((intel_reqd_sub_group_size(16)))
kernel void probe(global float *p) {{
  long at = (long)p;
  uint8 v = {BLOCK2D_CACHEOPTS_BUILTINS[0]}(at, 255, 8, 255, (int2)(0, 0), 2);
  {BLOCK2D_CACHEOPTS_BUILTINS[1]}(at + 4096, 255, 8, 255, (int2)(0, 0), v, 2);
  {BLOCK2D_CACHEOPTS_BUILTINS[2]}(at + 8192, 255, 8, 255, (int2)(0, 0), 2);
}}
'''

_BLOCK2D_CACHEOPTS: Dict[Tuple[str, str], Optional[bool]] = {}


def intel_block2d_cacheopts(device: str = 'pvc',
                            ocloc: Optional[str] = None) -> Optional[bool]:
    """Whether the IGC behind `ocloc` -- the one on PATH -- resolves its own
    cache-opts and prefetch forms of the 2D block messages for `device`
    (`BLOCK2D_CACHEOPTS_BUILTINS`); None where there is no `ocloc` to ask.

    IGC-internal names, which no extension promises: IGC 2.41.5 and 2.42.6
    turn them into `load_block2d` / `store_block2d` with the cache controls
    asked for.  Asked as the DPAS builtin is (`intel_dpas_tf32`): by a
    kernel that calls them, the answer the binary's symbol table -- a name
    IGC does not know stays an undefined symbol -- and a build that fails is
    a no.  Asked once per `ocloc` and device, and nobody is where another
    machine builds the kernels (`NEO_REVISION_ENV`)."""
    import subprocess
    import tempfile
    path = ocloc or shutil.which('ocloc')
    if path is None or ocloc is None and stated_neo_revision() is not None:
        return None
    key = (path, device)
    if key not in _BLOCK2D_CACHEOPTS:
        answer: Optional[bool] = None
        try:
            with tempfile.TemporaryDirectory() as cwd:
                with open(os.path.join(cwd, 'probe.cl'), 'w') as f:
                    f.write(_BLOCK2D_CACHEOPTS_PROBE)
                out = os.path.join(cwd, 'out')
                p = subprocess.run([path, 'compile', '-file', 'probe.cl',
                                    '-device', device, '-out_dir', out,
                                    '-output', 'probe', '-q'], cwd=cwd,
                                   capture_output=True, text=True,
                                   timeout=300)
                answer = False
                if p.returncode == 0 and os.path.isdir(out):
                    tables = [elf_undefined_symbols(os.path.join(out, name))
                              for name in sorted(os.listdir(out))]
                    tables = [t for t in tables if t is not None]
                    answer = bool(tables) and not any(
                        builtin in name
                        for table in tables for name in table
                        for builtin in BLOCK2D_CACHEOPTS_BUILTINS)
        except (OSError, subprocess.SubprocessError):
            answer = None
        _BLOCK2D_CACHEOPTS[key] = answer
    return _BLOCK2D_CACHEOPTS[key]


#: A named barrier's signal and wait under ESIMD, for the IGC behind an
#: ahead-of-time build to write (`intel_named_barrier_signal`).
_NAMED_SIGNAL_PROBE = r'''#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
void probe(sycl::queue &q) {
  q.parallel_for(sycl::nd_range<1>(2, 2), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
    sycl::ext::intel::esimd::named_barrier_init<2>();
    sycl::ext::intel::esimd::named_barrier_signal(1, 1, 1, 1);
    sycl::ext::intel::esimd::named_barrier_wait(1);
  });
}
'''

_NAMED_SIGNAL: Dict[Tuple[str, str], Optional[str]] = {}


def named_barrier_signal_form(visa: str) -> Optional[str]:
    """How a vISA listing writes a named barrier's signal: `gateway` -- the
    whole message to the gateway, id, flag and both counts in its payload
    (`raw_sends.3`), as IGC 2.7.11 and 2.41.5 write it; `flag-producers` --
    vISA's `nbarrier.signal <flag> <producers>`, the flag in the barrier
    id's place and the consumers' count dropped, as IGC 1.0.15468 writes
    `llvm.genx.nbarrier.arrive(id, flag, producers, consumers)`, whose waits
    never complete; None where the listing has neither."""
    if re.search(r'^\s*nbarrier\.signal\b', visa, re.M):
        return 'flag-producers'
    if re.search(r'^\s*raw_sends?\.3\b', visa, re.M):
        return 'gateway'
    return None


def intel_named_barrier_signal(device: str = 'pvc',
                               icpx: Optional[str] = None) -> Optional[str]:
    """How the IGC behind an ahead-of-time ESIMD build -- `icpx` (the one
    `COMPILERS['esimd']` finds) and the `ocloc` on PATH it runs -- writes a
    named barrier's signal for `device` (`named_barrier_signal_form`), or
    None where there is no toolchain to ask or its listing says neither.

    Asked by building a kernel that signals, IGC writing its listings
    (`IGC_ShaderDumpEnable`), since nothing else says so: the runtime and
    the driver are not the compiler, and IGC 1.0.15468 reports "Build
    succeeded" for a signal that hangs every wait (SNG2, jobs 564780 and
    564782).  Asked once per `icpx`, `ocloc` and device, in a directory of
    its own."""
    import subprocess
    import tempfile
    path = icpx or COMPILERS['esimd'].find()
    ocloc = shutil.which('ocloc')
    if path is None or ocloc is None:
        return None
    key = (path, ocloc, device)
    if key not in _NAMED_SIGNAL:
        answer: Optional[str] = None
        try:
            with tempfile.TemporaryDirectory() as cwd:
                with open(os.path.join(cwd, 'probe.cpp'), 'w') as f:
                    f.write(_NAMED_SIGNAL_PROBE)
                listing = os.path.join(cwd, 'listing')
                env = {**os.environ, 'IGC_ShaderDumpEnable': '1',
                       'IGC_DumpToCustomDir': listing}
                p = subprocess.run(
                    [path, '-fsycl', '-fsycl-targets=spir64_gen',
                     '-Xsycl-target-backend', f'-device {device}', '-O2',
                     '-shared', '-fPIC', 'probe.cpp', '-o', 'probe.so'],
                    cwd=cwd, env=env, capture_output=True, text=True,
                    timeout=600)
                if p.returncode == 0 and os.path.isdir(listing):
                    visa = ''
                    for name in sorted(os.listdir(listing)):
                        if name.endswith('.visaasm'):
                            with open(os.path.join(listing, name),
                                      errors='replace') as f:
                                visa += f.read()
                    answer = named_barrier_signal_form(visa)
        except (OSError, subprocess.SubprocessError):
            answer = None
        _NAMED_SIGNAL[key] = answer
    return _NAMED_SIGNAL[key]

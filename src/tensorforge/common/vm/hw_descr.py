# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
import yaml
import os

def parseBytes(string):
  if isinstance(string, int):
    return string
  else:
    suffix = ''
    while string[-1].isalpha():
      suffix = string[-1] + suffix
      string = string[:-1]
    count = int(string)
    if suffix == 'B':
      return count
    elif suffix == 'kB':
      return count * 1024
    elif suffix == 'MB':
      return count * 1024**2


def _int_or_none(value):
  return int(value) if value is not None else None


#: Models the table no longer has under that name, and the one it has them
#: under.  Thor was `sm_101` up to CUDA 12.9 and is `sm_110` from CUDA 13.0
#: (PTX ISA 9.0) on; nvcc 13 refuses `compute_101` and `compute_101a`, so
#: the old name would only generate code no current toolchain builds.
RENAMED = {'sm_101': 'sm_110', 'sm_101a': 'sm_110a'}

#: Bytes of shared memory an NVIDIA device gives a block whose function never
#: had its maximum raised (`cudaFuncSetAttribute`), as CUDA's launcher does.
UNRAISED = 48 * 1024


class HwDecription:
  def __init__(self, param_table, arch, backend):
    self.vec_unit_length = param_table['vec_unit_length']
    self.hw_fp_word_size = param_table['hw_fp_word_size']
    self.mem_access_align_size = param_table['mem_access_align_size']
    #: Shared memory one core has, for all the blocks in it.
    self.local_mem_size_per_sm = parseBytes(
        param_table['max_local_mem_size_per_block'])
    #: The most of it one block may ask for: all of it, but `UNRAISED` on an
    #: NVIDIA device that something else than CUDA launches on.  AdaptiveCpp
    #: raises no maximum, and drops a launch that asks for more: SeisSol's
    #: viscoelastic `gpu_derivative` of order 6 in double precision, 92 kB,
    #: did not run on an RTX A5000.  Its outputs were as they had been, and
    #: nothing said so.
    self.max_local_mem_size_per_block = self.local_mem_size_per_sm
    if param_table['name'] == 'nvidia' and backend != 'cuda':
      self.max_local_mem_size_per_block = min(self.local_mem_size_per_sm,
                                              UNRAISED)
    self.max_threads_per_block = param_table['max_num_threads']
    self.max_reg_per_block = parseBytes(param_table['max_reg_per_block'])
    #: Register file one *thread* -- or, where the whole wave is one work-item,
    #: one work-item -- may use before it spills.
    #:
    #: Not `max_reg_per_block / max_threads_per_block`.  That quotient is what
    #: the occupancy heuristics want and it is a different number: a block may
    #: run fewer threads than the maximum and each of them still cannot exceed
    #: the per-thread file.  Under SPMD nothing here approached the limit, so
    #: the distinction never came up; under an explicit vector a value is
    #: `lanes` wide and ten of the corpus's 46 ESIMD kernels are over it.
    #:
    #: Absent means "not stated for this target", which is different from
    #: "unlimited" -- consumers check for None rather than comparing against a
    #: default that would quietly pass everything.
    self.max_reg_per_thread = (
        parseBytes(param_table['max_reg_per_thread'])
        if param_table.get('max_reg_per_thread') is not None else None)
    #: Scalar register file one *wave* has, where the target holds values the
    #: whole wave agrees on apart from the lane-varying ones.  AMD's SGPRs;
    #: None elsewhere, and not because the others have nothing of the kind:
    #: NVIDIA's uniform datapath carries integer and address arithmetic only,
    #: so a uniform *float* is a vector register there and no budget of its
    #: own applies.  `BuildMetrics.peak_uniform_pressure` is what it is
    #: compared against.
    self.max_scalar_reg_per_wave = (
        parseBytes(param_table['max_scalar_reg_per_wave'])
        if param_table.get('max_scalar_reg_per_wave') is not None else None)
    self.max_threads_per_sm = param_table['max_threads_per_sm']
    self.max_block_per_sm = param_table['max_block_per_sm']
    self.vendor = param_table['name']
    self.shmem_banks = param_table['shmem_banks']
    #: Bytes of parameters one kernel may take, the operands it is passed by
    #: value (`Residence.ARGUMENT`) included.  A property of the target and its
    #: runtime rather than of a spelling: CUDA's limit moved with the toolchain
    #: from Volta on, and a SYCL device reports its own.
    self.max_argument_size = parseBytes(param_table['max_argument_size'])
    #: Bytes of instruction cache that serve one kernel's resident loop, or
    #: None where the target states none -- not stated is not unlimited, and
    #: `analysis.icache` then judges nothing.
    self.icache_size = (parseBytes(param_table['icache_size'])
                        if param_table.get('icache_size') is not None
                        else None)
    #: How many times longer an instruction takes when the code it is in lies
    #: past `icache_size`, by microbenchmark, or None where none was run --
    #: and then nothing is charged for it (`tuning.lanes_rule`).
    self.icache_miss_factor = (float(param_table['icache_miss_factor'])
                               if param_table.get('icache_miss_factor')
                               is not None else None)
    #: Barrier objects a block may assign to a subset of its waves, besides
    #: the block's own barrier: what lets several multiplications wider than
    #: a wave share a block and still meet apart (`Target.sync_mult`).  0
    #: where the shader sees the block barrier alone.  Stated per device
    #: because the instructions are not the objects: clang accepts the AMD
    #: named-barrier builtins from gfx12 on and emits them for gfx1200, where
    #: no object is allocated and the hardware treats each as a no-op.
    #: NVIDIA's sixteen are numbered by PTX, one of them `__syncthreads()`'s,
    #: and counted by the lexic (`CudaLexic.NAMED_BARRIERS`).
    self.named_barriers = int(param_table.get('named_barriers') or 0)
    #: Tensor memory (tcgen05): its lanes, and the 32-bit columns of them one
    #: block may allocate -- a power of two from 32 up to `tmem_columns`
    #: (PTX ISA, "tcgen05.alloc").  None where the part has none.  Whether a
    #: target may use it is `Target.tcgen05`.
    self.tmem_lanes = _int_or_none(param_table.get('tmem_lanes'))
    self.tmem_columns = _int_or_none(param_table.get('tmem_columns'))
    #: The columns an exclusive allocation reaches past `tmem_columns`
    #: (`tcgen05.alloc.exclusive`, PTX ISA 9.4): 576 on sm_107.  None where
    #: it reaches no further.
    self.tmem_exclusive_columns = _int_or_none(
        param_table.get('tmem_exclusive_columns'))
    #: Bytes of shared memory a block may have past
    #: `max_local_mem_size_per_block` once its kernel opts in -- sm_107's
    #: oversized shared memory.  None where there is no such opt-in.  The
    #: planner plans against the other; nothing opts in yet.
    self.max_local_mem_size_per_block_oversized = (
        parseBytes(param_table['max_local_mem_size_per_block_oversized'])
        if param_table.get('max_local_mem_size_per_block_oversized')
        is not None else None)
    #: Bits of the start address in a shared-memory matrix descriptor
    #: (wgmma's, tcgen05's), in 16-byte units: 14, 15 on sm_107.  None where
    #: the part reads no operand through one.
    self.matrix_descriptor_address_bits = _int_or_none(
        param_table.get('matrix_descriptor_address_bits'))
    self.model = arch
    #: The device's backend: `oneapi` for both Intel lowerings.  Which one a
    #: kernel is written in is `Target.backend`.
    self.backend = backend

  def sm_level(self):
    """`sm_80` -> 80, and None for anything that is not an `sm_` model.

    Every digit after the prefix, not a fixed slice: the numbering is three
    digits from sm_100 on, so a two-character read would rank Blackwell below
    Pascal.  None rather than 0 keeps "this target has no compute capability"
    distinct from "it has a low one" -- a comparison against 0 would answer
    every NVIDIA question for a gfx target as well.
    """
    text = str(self.model)
    if not text.startswith('sm_'):
      return None
    digits = ''.join(c for c in text[3:] if c.isdigit())
    return int(digits) if digits else None

  def gfx_level(self):
    """`gfx1030` -> 0x1030, and None for anything that is not a gfx model.

    Hexadecimal, the way `amd/arch.py` reads the same string: the letters in
    gfx90a are digits of the number, and a decimal read would both fail on them
    and sort gfx940 above gfx1030.  None rather than 0 keeps "this is not an AMD
    part" apart from "it is an early one", so a `sm_90` model does not answer an
    AMD question by comparing low.
    """
    text = str(self.model)
    if not text.startswith('gfx'):
      return None
    try:
      return int(text[3:], base=16)
    except ValueError:
      return None

  @property
  def family(self) -> str:
    """The architecture family the calibrations are fitted per: `nvidia`,
    `gfx9` (GCN and CDNA), `gfx1` (RDNA and gfx125x) or `intel`.

    Coarser than the model on purpose: a fit is taken on one part of a family
    (`analysis.icache`, `analysis.pipeline`) and stands for the rest of it.
    """
    if self.vendor == 'amd':
      return 'gfx9' if str(self.model).startswith('gfx9') else 'gfx1'
    return self.vendor

  @property
  def instruction_bytes(self) -> int:
    """Bytes one machine instruction takes in the instruction cache, on
    average.

    NVIDIA from Volta on encodes every instruction in 128 bits, scheduling
    control included; Maxwell and Pascal use 64 and add a control word per
    three, about 11.  AMD mixes 32- and 64-bit encodings, plus 32 bits for a
    literal constant: 6 is the middle of what the corpus's ISA shows.  Intel
    is 128 bits, 64 where compacted: 12.  What the calibration fits
    (`analysis.icache.INSTRUCTIONS_PER_UNIT`) is the count, not these.
    """
    if self.vendor == 'nvidia':
      level = self.sm_level()
      return 16 if level is None or level >= 70 else 11
    if self.vendor == 'amd':
      return 6
    return 12


def report_error(usr_vendor, user_sub_arch):
  print(f'{user_sub_arch} is not listed in allowed set for {usr_vendor}')


def hw_descr_factory(arch, backend):
  if backend == "hipsycl":
    backend = "acpp"
  if backend == "dpcpp":
    backend = "oneapi"
  # The lowering differs, the device does not: `esimd` runs on the same
  # hardware `oneapi` does and reads the same row of the table.
  from .lexic import EXPLICIT_SIMD_BACKENDS
  backend = EXPLICIT_SIMD_BACKENDS.get(backend, backend)
  if arch in RENAMED:
    raise ValueError(f'{arch} is {RENAMED[arch]} from CUDA 13.0 on, and nvcc '
                     f'13 builds no {arch}: ask for {RENAMED[arch]}')

  script_dir = os.path.dirname(os.path.realpath(__file__))
  db_file_path = os.path.join(script_dir, 'hw_descr_db.yml')
  with open(db_file_path, 'r') as file:
    yaml_data = yaml.safe_load(file)

  arch_dict = {item['arch']: item for item in yaml_data}
  known_arch = {}
  for arch_name in arch_dict:
    known_arch = process_arch(arch_name, arch_dict, known_arch)

  nvidia_map = retrieve_arch(arch_table=known_arch, vendor='nvidia')
  amd_map = retrieve_arch(arch_table=known_arch, vendor='amd')
  intel_map = retrieve_arch(arch_table=known_arch, vendor='intel')
  # a device chosen when the kernels run; only AdaptiveCpp compiles for one
  generic_map = retrieve_arch(arch_table=known_arch, vendor='generic')

  if backend == 'cuda':
    if arch in nvidia_map.keys():
      return HwDecription(known_arch[arch], arch, backend)
    else:
      report_error(backend, arch)
  elif backend == 'hip':
    if arch in nvidia_map.keys() or arch in amd_map.keys():
      return HwDecription(known_arch[arch], arch, backend)
    else:
      report_error(backend, arch)
  elif backend == 'oneapi' or backend == 'acpp':
    # In one line: SeisSol's configuration asks here and shows the last one.
    compiler = 'DPC++' if backend == 'oneapi' else 'AdaptiveCpp'
    if arch in amd_map:
      raise ValueError(f'{compiler} on AMD GPUs is not supported ({arch}): '
                       'the kernels for them use helpers and builtins of HIP')
    if backend == 'oneapi' and arch in nvidia_map:
      raise ValueError(f'{compiler} on NVIDIA GPUs is not supported ({arch}): '
                       'the kernels for them include a header of CUDA')
    if (arch in nvidia_map.keys() or arch in intel_map.keys()
        or (backend == 'acpp' and arch in generic_map.keys())):
      return HwDecription(known_arch[arch], arch, backend)
    else:
      report_error(backend, arch)
  elif backend == 'omptarget' or backend == 'targetdart':
    if arch in nvidia_map.keys() or arch in amd_map.keys() or arch in intel_map.keys():
      return HwDecription(known_arch[arch], arch, backend)
    else:
      report_error(backend, arch)

  raise ValueError(f'Unknown gpu architecture: {backend} {arch}')


def retrieve_arch(arch_table, vendor):
  hardware_map = {}
  for arch, item in arch_table.items():

    if vendor in item["name"]:
      hardware_map[arch] =  item
  return hardware_map

def process_arch(arch, arch_dict, known_arch):
    # If the architecture has already been processed, return its data
    if arch in known_arch:
        return known_arch[arch]

    # If the architecture has a base, process the base first
    if 'base' in arch_dict[arch]:
        base_data = process_arch(arch_dict[arch]['base'], arch_dict, known_arch)
    else:
        base_data = {}

    # Copy the base data and update it with the architecture's own data
    data = base_data.copy()
    data.update(arch_dict[arch])
    known_arch[arch] = data
    return known_arch

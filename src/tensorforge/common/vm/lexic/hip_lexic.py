# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from .cuda_lexic import CudaLexic

#: Element types HIP spells otherwise than `Datatype.ctype` does: BF16 as
#: clang's `__bf16`.
HIP_TYPE_NAMES = {'bfloat16': '__bf16'}


class HipLexic(CudaLexic):
  def __init__(self, backend, underlying_hardware):
    super().__init__(backend, underlying_hardware)
    self._backend = backend
    self.thread_idx_y = "threadIdx.y"
    self.thread_idx_x = "threadIdx.x"
    self.thread_idx_z = "threadIdx.z"
    self.block_idx_x = "blockIdx.x"
    self.block_dim_x = "blockDim.x"
    self.block_dim_y = "blockDim.y"
    self.block_dim_z = "blockDim.z"
    self.grid_dim_x = "gridDim.x"
    self.stream_type = "hipStream_t"

  def module_constant(self, elem: str, name: str, values, align=None,
                      space=None) -> str:
    # A uniform index into a module constant is an `s_load` out of the
    # scalar cache, which is the same read the kernarg segment gives.
    numbers = ', '.join(v if isinstance(v, str) else str(int(v))
                        for v in values)
    aligned = '' if not align else f'__attribute__((aligned({align}))) '
    return (f'__device__ {aligned}const {elem} {name}[{len(values)}] = '
            f'{{{numbers}}};')

  def storage_class(self, space):
    # Nothing, and not by omission: HIP kernel arguments already live in the
    # constant address space, and a uniform index into one is a scalar load.
    # Stated rather than inherited, since this shares its base with the backend
    # that does need the annotation.
    return ''

  def kept_value(self, value, datatype):
    return None

  def covering(self, address, datatype, width, ahead):
    return None

  def global_hint(self, name):
    # The pointer's type says it (`pointer_type`).
    return None

  #: `hip.h`'s names for the address spaces clang numbers.
  MEMSPACE = {'GLOBAL': 'tensorforge::GlobalMemspace',
              'CONSTANT': 'tensorforge::ConstantMemspace',
              'PARAM': 'tensorforge::ConstantMemspace'}

  def pointer_type(self, elem, space=None, readonly=False, restrict=False,
                   const=False, depth=1, inner_const=False):
    """The space-qualified pointer, where `hip.h` has a name for the space.

    A named space is worth spelling here and nowhere else: the attribute sits
    on the *pointee*, so `SpacePtr<T, S>` and `T*` are different types and the
    conversion between them runs one way only -- a space-qualified pointer
    converts to a generic one implicitly, and back only through a cast.  With
    the type unsayable, the only way to have it would be never to name it -- a
    cast on the right of one binding with `auto` on the left -- and a pass
    declaring a copy of that value from its type would get the generic pointer
    and lose the space silently.

    Restrict is fused rather than appended.  The alias carries both, and
    `SpacePtr<T, S> __restrict` is not the same declaration -- the attribute
    would apply to the alias rather than through it.

    Only at one level of indirection.  A `PTR_BASED` operand arrives as an
    array of pointers, and the space belongs to what those point at -- which
    is where `ptr_manip` casts it, on the pointer it loads out.

    Shared and register are left generic.  LDS pointers are produced by the
    arena binding, which spells its own declarator, and giving them a space
    here would make every window incompatible with the arena it is a window
    into.
    """
    name = self.MEMSPACE.get(getattr(space, 'name', None))
    if name is None or depth != 1:
      return super().pointer_type(elem, space, readonly, restrict, const,
                                  depth, inner_const)
    ro = 'const ' if readonly else ''
    alias = 'SpacePtrRestrict' if restrict else 'SpacePtr'
    # `SpacePtrRestrict<T, S> const` is `T *__restrict const`, which is the
    # declaration the generic spelling writes as `T *const __restrict__`.  The
    # alias ends in the pointer, so the qualifier goes after it and means the
    # same thing.
    tail = ' const' if const else ''
    return f'tensorforge::{alias}<{ro}{elem}, {name}>{tail}'

  def get_launch_size(self, func_name, block, shmem, resident=False):
    # ROCm up to 7.2 sizes a block's LDS against one CU's 64 KB even in WGP
    # mode, where a "multiprocessor" is a WGP of two CUs and 128 KB -- the
    # waves and SIMDs it does count per WGP, so only the LDS bound is halved.
    # An LDS-bound kernel therefore gets half the grid on RDNA: `local_flux`
    # with its 51 KB preload one block per WGP where two fit, 36 % slower on
    # gfx1150.  Fixed upstream (`localMemSizePerCU_ * (isWGPMode_ ? 2 : 1)` in
    # clr's `hip_platform.cpp`), so this only ever raises the runtime's answer
    # and lets a corrected runtime stand.  gfx9 has no WGPs and is untouched.
    #
    # Not for a cooperative launch: there every block has to be resident at
    # once, and the runtime's count is the one it checks the launch against.
    wgp = "" if resident else f"""
      int gfxMajor = 0;
      CHECK_RES(hipDeviceGetAttribute(&gfxMajor, hipDeviceAttributeComputeCapabilityMajor, device));
      if (gfxMajor >= 10 && ({shmem}) > 0) {{
        int ldsPerMP = 0, blocksNoLds = 0;
        CHECK_RES(hipDeviceGetAttribute(&ldsPerMP, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, device));
        CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksNoLds, {func_name}, {block}.x * {block}.y * {block}.z, 0));
        const int blocksByLds = static_cast<int>((2 * static_cast<std::size_t>(ldsPerMP)) / ({shmem}));
        blocksPerSM = std::max(blocksPerSM, std::min(blocksNoLds, blocksByLds));
      }}"""
    return f"""static std::size_t gridsize = 0;
    if (gridsize == 0) {{
      int device, smCount, blocksPerSM;
      CHECK_RES(hipGetDevice(&device));
      CHECK_RES(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
      CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, {func_name}, {block}.x * {block}.y * {block}.z, {shmem}));
      CHECK_ERR;{wgp}
      if (blocksPerSM > 0) {{
        gridsize = smCount * blocksPerSM;
      }}
      else {{
        gridsize = smCount;
      }}
    }}
    """

  def multiprocessor_count(self, var):
    return f"""int {var} = 0;
    {{
      int device = 0;
      CHECK_RES(hipGetDevice(&device));
      CHECK_RES(hipDeviceGetAttribute(&{var}, hipDeviceAttributeMultiprocessorCount, device));
    }}"""

  def set_shmem_size(self, func_name, shmem):
    return f"""static bool shmemsizeset = false;
    if (!shmemsizeset) {{
      CHECK_RES(hipFuncSetAttribute(reinterpret_cast<const void*>(&{func_name}), hipFuncAttributeMaxDynamicSharedMemorySize, {shmem}));
      CHECK_ERR;
      shmemsizeset = true;
    }}
    """

  def get_launch_code(self, func_name, grid, block, stream, func_params, shmem, coop):
    if coop:
      return f"""
  auto args = tensorforge::argsPtrs({func_params});
  hipLaunchCooperativeKernel({func_name}, {grid}, {block}, args.data(), {shmem}, {stream});
"""
    return f"hipLaunchKernelGGL({func_name}, {grid}, {block}, {shmem}, {stream}, {func_params})"

  def coherent_entry(self, entry, elem):
    # `__ldcg` is CUDA's read past the read-only path, and nothing moved the
    # pointers on AMD (`Options.coherent_pointers`).
    return None

  def sync_simd(self):
    if self._underlying_hardware != 'amd':
      return super().sync_simd()
    # A wave runs its lanes in step: they meet without an instruction, and
    # the compiler gets a fence (`handoff_fence`).
    return None

  #: The barrier objects a kernel declares where its multiplications meet on
  #: objects of their own (`named_barrier_prologue`), one a multiplication of
  #: the block.
  NAMED_BARRIERS = 'tfBarriers'

  def sync_mult(self, num_threads: int, hw):
    if self._underlying_hardware != 'amd':
      return super().sync_mult(num_threads, hw)
    if num_threads <= hw.vec_unit_length:
      return None
    if not getattr(hw, 'named_barriers', 0):
      # Reached above a wave only through a barrier that asks for the
      # multiplication on its own, which the target refuses where the device
      # has no barrier objects (`Target.sync_mult`).
      return self.sync_block()
    # The multiplication's object, which the prologue gave its count and
    # every wave of the multiplication joined.  The row is the
    # multiplication: one of whole waves is a row of the block
    # (`Generator._make_launch_config`), the row a wave holds alike.
    return (f'tensorforge::syncNamedBarrier('
            f'&{self.NAMED_BARRIERS}[{self.thread_idx_y}]);')

  def named_barrier_prologue(self, num_threads: int, mults: int, hw):
    """The statements a kernel opens with where a multiplication of
    `num_threads`, `mults` of them a block, meets on a barrier object of its
    own (`sync_mult`): the objects, one a multiplication, and the prologue
    that gives each its count of waves and has every wave join its own
    (`tensorforge::joinNamedBarrier`).

    The count is in waves, because that is what the hardware counts: a
    wave signals once for all of its lanes.  The prologue holds the block's
    own barrier, so it stands where every wave of the block arrives -- at
    the head of the kernel, ahead of every guard and loop.  Its row is the
    hardware's, `threadIdx.y`: the multiplication's own spelling is bound
    within a section and not ahead of the sections.
    """
    wave = hw.vec_unit_length
    available = getattr(hw, 'named_barriers', 0)
    if (not available or num_threads <= wave or num_threads % wave
            or self._underlying_hardware != 'amd'):
      return ()
    if mults > available:
      raise ValueError(f'{mults} multiplications a block, and {available} '
                       f'barrier objects to tell them apart')
    return (f'__shared__ __amdgpu_named_workgroup_barrier_t '
            f'{self.NAMED_BARRIERS}[{mults}];',
            f'tensorforge::joinNamedBarrier<{num_threads // wave}>('
            f'&{self.NAMED_BARRIERS}[threadIdx.y]);')

  def first_lane(self, value, lanes, ctype=None):
    if self._underlying_hardware != 'amd':
      return super().first_lane(value, lanes, ctype)
    # The lane count goes with the value: `hip.h` reads the first lane only
    # where it is a whole number of the waves the compile builds.
    targs = f'{lanes}, {ctype}' if ctype else f'{lanes}'
    return f'tensorforge::wave_uniform<{targs}>({value})'

  def pick(self, index, values):
    if self._underlying_hardware != 'amd':
      return super().pick(index, values)
    return f'tensorforge::pick<{len(values)}>({index}, {", ".join(values)})'

  def handoff_fence(self):
    """A fence at wavefront scope: no instruction on any AMD target (the
    memory model orders a wave's own accesses), but a statement LLVM will not
    move a load or a store across.  Without it, `X1 = all(B >= C)` stored by
    the owner lane and read back by the guard would read the old `X1` in the
    other lanes on gfx1150 -- one element in a thousand would take both
    branches.

    Of every address space: named `"local"` as well, for the shared memory
    alone, clang 24 writes the same code, since its schedule keeps every
    access on its side of either.

    What it costs is a load where a lane reads back what it has stored
    itself, which the compiler would have kept in a register: 335 loads from
    the LDS for 314 in SeisSol's `fsgKernel` of order 3 with eight fused
    simulations.  Most of SeisSol's kernels have one such fence, at the end of
    the batch loop, where nothing waits to be moved."""
    if self._underlying_hardware != 'amd':
      return super().handoff_fence()
    return '__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");'

  def active_sub_group_mask(self):
    return None

  def broadcast(self, variable, lane, block=None, subblock=None):
    if block is None:
      return f'tensorforge::readlane({variable}, {lane})'
    else:
      if subblock is None:
        subblock = 1
      return f'tensorforge::broadcast<{block}, {subblock}, {lane}>({variable})'

  def get_headers(self):
    return ["hip/hip_runtime.h", "hip/hip_cooperative_groups.h", "tensorforge_device/hip.h"]

  def pin_fence(self):
    if self._underlying_hardware != 'amd':
      return super().pin_fence()
    # The scheduling barrier of `loop_body_fence`: nothing moves across it, and
    # it is no rendezvous, so a lane guard does not keep it out.  On MI300A
    # SeisSol's order-8 derivative in single precision, its third operator
    # read from global memory, spilled 172 VGPRs with its loads hoisted and 42
    # with barriers around them -- 22 % faster.
    return '__builtin_amdgcn_sched_barrier(0);', False

  def reread_fence(self, num_threads=None, hw=None):
    if self._underlying_hardware != 'amd':
      return super().reread_fence(num_threads, hw)
    # LLVM merges such loads as well, and is better left to it: of 16 kernels
    # of SeisSol's that would have the fence, compiled for gfx942, five keep
    # their registers and their spills with it, two take fewer and nine more,
    # up to 12 %.
    return None

  def opaque_zero(self, value):
    if self._underlying_hardware != 'amd':
      return super().opaque_zero(value)
    # An empty `asm volatile` that writes it (`hip.h`): a side effect, which
    # nothing hoists, merges or folds.
    return 'tensorforge::opaqueZero()'

  def chained_zero(self, value):
    if self._underlying_hardware != 'amd':
      return super().chained_zero(value)
    # An empty `asm volatile` that reads `value` and writes the zero
    # (`hip.h`): AMDGPU's instruction selection puts every read of a block
    # ahead of its FMAs, which no scheduling barrier undoes; a read whose
    # address is formed of this comes after `value`.  The lanes form's flux
    # kernels so: localFlux[0] o6 F32 on gfx1150 from 964 B of spill to none
    # at 194 VGPRs, localFluxAll o4 F64 from 5.3 kB to 0.2 kB.
    return f'tensorforge::opaqueZeroAfter({value})'

  def opaque_value(self, value):
    if self._underlying_hardware != 'amd':
      return super().opaque_value(value)
    # An empty `asm volatile` that reads and writes it (`hip.h`): InstCombine
    # sinks a value used only under a guard into the guard's block, and with
    # it every FMA the value takes -- the lanes form's column behind its
    # loads: localFluxAll at o4 in F32 spilled 1.2 kB a lane on gfx942 and
    # 2.2 kB on gfx1150 so, none and 1.0 kB with the column's values held
    # here.
    return f'tensorforge::opaque({value})'

  def loop_body_fence(self):
    if self._underlying_hardware != 'amd':
      return super().loop_body_fence()
    # LLVM hoists the loads of the preloaded operators out of an unguarded
    # batch loop: on `local_flux`, 112 values from LDS held in registers across
    # the loop -- 256 VGPRs and half the occupancy on gfx942, 232 bytes of
    # scratch on gfx1250, and +90 % runtime on gfx1150 with the transfers
    # wrapped.  NVIDIA's compiler does not do it (150 registers either way).
    #
    # A scheduling barrier stops it, and not by accident: the intrinsic is
    # `IntrHasSideEffects`, which it has to be so that nothing deletes or moves
    # it, and a side effect is an unknown memory effect to LICM.  `sched_barrier`
    # rather than an asm memory clobber, because the clobber is opaque to
    # `SIInsertWaitcnts` and to the scheduler as well (see `wait_async`); the
    # barrier is what the backend knows how to schedule around.  Mask 0 keeps
    # the scheduler from moving anything across it, which at the head of the
    # body is only the head itself.
    return '__builtin_amdgcn_sched_barrier(0);'

  # CDNA has no __pipeline_*; the equivalent is a direct global->LDS load
  # plus an explicit vmcnt wait (`Target.copy_async_sizes`), and on gfx1250
  # and gfx1251 their copy into the LDS plus an explicit asynccnt wait
  # (`engine` 'async_lds'), each behind a fence of the compiler alone
  # (`_async_to_lds`): two lines.
  def copy_async(self, dst, src, nbytes, zfill: int = 0, engine=None,
                 valid=None):
    if self._underlying_hardware != 'amd':
      return super().copy_async(dst, src, nbytes, zfill, engine, valid)
    if zfill or valid is not None:
      # `global_load_lds` has no src-size operand: it moves `nbytes` and reads
      # them.  Refused rather than approximated, so the caller narrows.
      # Nor has gfx1250's copy.
      return None
    if engine == 'async_lds':
      return _async_to_lds(dst, src, nbytes)

    # The source is cast to a pointer to non-const: ROCm 7.14's clang (23)
    # declares the parameter `void __global *`, and a pointer to const does
    # not convert to it; ROCm 7.2's clang took either.
    # TODO: use address space templates from tensorforge_device/hip.h
    return (f'__builtin_amdgcn_global_load_lds('
            f'(__attribute__((address_space(1))) uint32_t*)({src}), '
            f'(__attribute__((address_space(3))) uint32_t*)({dst}), '
            f'{nbytes}, 0, 0);')

  def commit_async(self):
    if self._underlying_hardware != 'amd':
      return super().commit_async()
    return ''

  def wait_async(self, prior):
    if self._underlying_hardware != 'amd':
      return super().wait_async(prior)
    # Nothing here: the wait for an LDS-DMA copy is written on its counter,
    # as a statement of its own where TF places it (`engines.WAIT_COUNTER`,
    # `vmcnt(N)` through `__builtin_amdgcn_s_waitcnt`), and a full drain in a
    # body of such copies is that counter at zero (`Emitter._copy_counter`).
    #
    # It is not the compiler's to place.  `SIInsertWaitcnts` puts no wait at
    # all between a `global_load_lds` and a `ds_read` of what it wrote --
    # clang 22 and 23 on gfx942, checked 2026-10-29 and 2026-11-17 -- since
    # the copy's write to the LDS is no dependency it tracks.  Only a block
    # barrier waits for it, because the fence of `__syncthreads` drains
    # vmcnt; a copy read behind the barrier of one wave, which is spelled as
    # nothing, would be read in flight.
    #
    # The builtin, not inline assembly: an asm statement with a "memory"
    # clobber is opaque to the pass that computes the counts of every other
    # wait around it, and to the scheduler.  And spelled per model by the
    # registry rather than here: gfx12 splits the counter (loadcnt,
    # storecnt, ... and gfx1250's asynccnt and tensorcnt for this class of
    # transfer), which an instruction written here would have to follow.
    return ''

  def wait_async_regs(self, prior):
    # Also nothing, and here it never needed saying at all: a global load
    # into a VGPR has a register dependency, which is the thing
    # `SIInsertWaitcnts` was built to see.  It waits before the first use of
    # the destination register and not one instruction earlier.
    if self._underlying_hardware != 'amd':
      return super().wait_async_regs(prior)
    return ''

  def prefetch(self, address, *, datatype, elems=1, level='l2'):
    """`__builtin_prefetch`, which has no cache level to be given.

    The builtin takes (address, rw, locality) and always asks for the data
    cache. On AMDGPU the locality is what becomes a memory *scope* -- 0 is
    SCOPE_SYS, 1 SCOPE_DEV, 2 and 3 SCOPE_SE -- so there is no L1/L2 choice
    to make here and the requested level is honored by being ignored.
    SCOPE_CU, which is what a locality argument would have to reach for the
    nearest cache, is not generated at all: it is unsafe on an address that
    does not resolve, and a prefetch that faults is worse than one that
    misses.

    The builtin rather than the intrinsic, because which instruction it means
    follows the target: `s_prefetch_data` from gfx12, and the VMEM
    `global_prefetch` into GL2 on gfx1250, where that exists. Naming one of
    them here would fix the other in place.
    """
    if self._underlying_hardware != 'amd':
      # Unreachable through `Target.prefetch`, and spelled out rather than
      # inherited: this class extends the CUDA one, so a `super()` call here
      # would hand a HIP-on-NVIDIA build the PTX helper from `cuda.h`, which
      # that translation unit does not include.
      return None
    return f'__builtin_prefetch({address}, 0, 3);'

  def fused_fma(self, a, b, c):
    # The math library's overloaded `fma`, float or double: one operation,
    # which hipcc neither splits nor reassociates (`Lexic.fused_fma`).
    return f'fma({a}, {b}, {c})'

  def vector_fma(self, a, b, c):
    # GNU vectors: the infix form contracts, into packed FMAs where the
    # target has them.  `hip.h` declares no `tensorforge::fma` to call.
    return None

  def get_fptype(self, fptype, length=1, relaxed=False):
    kind = 'VectorRelaxedT' if relaxed else 'VectorT'
    # BF16 is clang's `__bf16` on HIP, which gfx950's BF16 matrix builtins
    # take vectors of (`catalog.MatrixOp.registers`).
    fptype = HIP_TYPE_NAMES.get(fptype, fptype)
    return f'tensorforge::{kind}<{fptype}, {length}>'

  def glb_store(self, lhs, rhs, *, datatype, length=1, nontemporal=False):
    if nontemporal:
      return f'__builtin_nontemporal_store({rhs}, &{lhs});'
    else:
      return f'{lhs} = {rhs};'

  #: `__builtin_nontemporal_load` is a load with an attribute, which the
  #: compiler addresses like any other.
  HINTED_ACCESS_IS_ASM = False

  def glb_load(self, rhs, *, datatype, length=1, nontemporal=False):
    if nontemporal:
      return f'__builtin_nontemporal_load(&{rhs})'
    else:
      return f'{rhs}'

  # The helpers of `hip.h` (`tensorforge::bufferLoad`): the element type and
  # the count are template arguments, since the instruction is chosen by the
  # bytes and the words it returns are reinterpreted as the element.

  def buffer_resource_type(self):
    if self._underlying_hardware != 'amd':
      return super().buffer_resource_type()
    return 'tensorforge::BufferResource'

  def buffer_resource(self, base, nbytes):
    if self._underlying_hardware != 'amd':
      return super().buffer_resource(base, nbytes)
    return f'tensorforge::bufferResource({base}, {nbytes})'

  def buffer_load(self, resource, index, *, datatype, length=1, keep=None,
                  nontemporal=False):
    if self._underlying_hardware != 'amd':
      return super().buffer_load(resource, index, datatype=datatype,
                                 length=length, keep=keep,
                                 nontemporal=nontemporal)
    args = (f'{datatype.ctype()}, {length}, true' if nontemporal
            else _buffer_args(datatype, length))
    return f'tensorforge::bufferLoad<{args}>({resource}, {index}{_kept(keep)})'

  def buffer_store(self, resource, index, value, *, datatype, length=1,
                   keep=None, nontemporal=False, atomic=False):
    if self._underlying_hardware != 'amd':
      return super().buffer_store(resource, index, value, datatype=datatype,
                                  length=length, keep=keep,
                                  nontemporal=nontemporal, atomic=atomic)
    args = (f'{datatype.ctype()}, {length}, true' if nontemporal
            else _buffer_args(datatype, length))
    return (f'tensorforge::{"bufferAdd" if atomic else "bufferStore"}<{args}>('
            f'{resource}, {index}, {value}{_kept(keep)});')

  # The tensor data mover's helpers (`tensorforge::tensorDescriptor`,
  # `tensorLoad`): the element is a template argument, whose size the
  # descriptor states; the copy's leader predicate is the emitter's.

  def tensor_descriptor_type(self):
    if self._underlying_hardware != 'amd':
      return super().tensor_descriptor_type()
    return 'tensorforge::TensorDescriptor'

  # NVIDIA's shared-memory matrix descriptors are CUDA's alone: HIP spells
  # none of the instructions that read one, on either vendor's part.

  def matrix_descriptor_type(self):
    return None

  def matrix_descriptor(self, address, layout):
    return None

  def tmem_address_type(self):
    return None

  def tensor_descriptor(self, dst, src, rows, cols, pitch, *, datatype):
    if self._underlying_hardware != 'amd':
      return super().tensor_descriptor(dst, src, rows, cols, pitch,
                                       datatype=datatype)
    return (f'tensorforge::tensorDescriptor<{datatype.ctype()}>({dst}, '
            f'{src}, {rows}, {cols}, {pitch})')

  def tensor_load(self, descriptor):
    if self._underlying_hardware != 'amd':
      return super().tensor_load(descriptor)
    return f'tensorforge::tensorLoad({descriptor});'

  def buffer_load_lds(self, resource, index, lds, *, datatype):
    if self._underlying_hardware != 'amd':
      return super().buffer_load_lds(resource, index, lds, datatype=datatype)
    return (f'tensorforge::bufferLoadLds<{datatype.ctype()}>({resource}, '
            f'{lds}, {index});')

  def atomic_store(self, ctx, access, variable, op, datatype, length=1):
    """The intrinsic where this target has one, `__hip_atomic_fetch_add` else.

    `__builtin_amdgcn_global_atomic_fadd_f32` is gated on
    `atomic-fadd-rtn-insts` and `..._f64` on `gfx90a-insts`, so emitting the
    intrinsic unconditionally would be a compile error on gfx900, gfx906,
    gfx908, gfx1010 and gfx1030 -- and on gfx1250 and gfx1251 for f64, which
    have the instruction under a different feature and not the builtin.
    `atomics.amd_add_builtin` asks LLVM's own table rather than the vendor
    string.

    Where there is no builtin the fallback is not a retreat to a
    compare-and-swap loop: agent scope and relaxed ordering are what let the
    backend select `global_atomic_add_*`, and it does so given an assurance
    that the pointer is not fine-grained (`unsafe_fp_atomics_required` names
    the targets where that assurance has to come from the build).  Relaxed
    because an add carries no ordering an accumulation depends on, and agent
    rather than system because system scope is what forces the loop.

    And it is reached at all only when `_underlying_hardware` is AMD.  HIP
    compiles for NVIDIA as well, where every name here is undeclared -- the
    same condition `glb_store` carries.
    """
    if self._underlying_hardware != 'amd':
      return super().atomic_store(ctx, access, variable, op, datatype, length)
    # No packed FP32 or FP64 add exists here, so `Target.native_atomic` refuses
    # every width but one and this never sees a vector.  Asserted rather than
    # assumed: the builtin below takes a scalar and would take a GNU vector
    # by silent truncation of nothing -- it simply would not compile, which
    # is a worse way to learn it than this.
    assert length == 1, f'no packed atomic add on AMD (length {length})'
    from tensorforge.backend import atomics
    builtin = atomics.amd_add_builtin(ctx.target, datatype)
    if builtin is not None:
      return f'{builtin}(&{access}, {variable});'
    return (f'__hip_atomic_fetch_add(&{access}, {variable}, '
            f'__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);')


#: The element gfx1250's copy into the LDS is declared over, by the bytes a
#: lane moves: `__builtin_amdgcn_global_load_async_to_lds_b8` to `_b128`
#: (clang 22) take a `char`, an `int` and two and four of them as a vector.
_ASYNC_LDS_ELEMENT = {1: 'char', 4: 'int', 8: 'tensorforge::VectorT<int, 2>',
                      16: 'tensorforge::VectorT<int, 4>'}


def _async_to_lds(dst, src, nbytes):
  """gfx1250's copy of `nbytes` bytes a lane from `src` into the LDS at
  `dst`: each lane's own address, unlike the LDS-DMA's one a wave, and no
  offset or cache policy of its own (the two trailing immediates).  None
  for a size it does not take (`Target.copy_async_sizes`).

  Behind a fence of the compiler alone, on a line of its own
  (`engines.COMPILER_FENCE`): the compiler takes the copy to write its own
  lane's place and no other, and would move a read of another lane's place
  -- which that lane's copy writes -- from ahead of the copy to behind it."""
  from tensorforge.backend.pir.engines import COMPILER_FENCE
  elem = _ASYNC_LDS_ELEMENT.get(nbytes)
  if elem is None:
    return None
  return (f'{COMPILER_FENCE}\n'
          f'__builtin_amdgcn_global_load_async_to_lds_b{8 * nbytes}('
          f'(__attribute__((address_space(1))) {elem}*)({src}), '
          f'(__attribute__((address_space(3))) {elem}*)({dst}), 0, 0);')


def _buffer_args(datatype, length):
  """`T` or `T, N`: the element of the buffer and how many an access moves."""
  elem = datatype.ctype()
  return elem if length == 1 else f'{elem}, {length}'


def _kept(keep):
  """The guard of a buffer access, as its last argument -- none for one
  every lane makes."""
  return '' if keep is None else f', {keep}'

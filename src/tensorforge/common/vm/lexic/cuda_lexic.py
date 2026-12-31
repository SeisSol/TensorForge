# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from typing import List

from .lexic import STD_MATH, Lexic, Operation
from tensorforge.common.basic_types import Datatype
from tensorforge.common.basic_types import GeneralLexicon
from tensorforge.backend.writer import MultiBlock

class CudaLexic(Lexic):

  def __init__(self, backend, underlying_hardware):
    super().__init__(underlying_hardware)
    self._backend = backend
    self.thread_idx_y = "threadIdx.y"
    self.thread_idx_x = "threadIdx.x"
    self.thread_idx_z = "threadIdx.z"
    self.block_idx_x = "blockIdx.x"
    self.block_dim_x = "blockDim.x"
    self.block_dim_y = "blockDim.y"
    self.block_dim_z = "blockDim.z"
    self.grid_dim_x = "gridDim.x"
    self.stream_type = "cudaStream_t"
    self.restrict_kw = "__restrict__"
    # sm_70 and up; below it the annotation does not exist and the parameter
    # is copied per thread, which is the behavior without it anyway.

  def kept_value(self, value, datatype):
    return (f'tensorforge::opaque({value})'
            if datatype in (Datatype.F32, Datatype.F64) else None)

  def covering(self, address, datatype, width, ahead):
    return (f'tensorforge::covering<{width}, {ahead}>({address})'
            if width == {Datatype.F32: 4, Datatype.F64: 2}.get(datatype)
            else None)

  def place_in_access(self, address, width):
    return f'tensorforge::placeInAccess<{width}>({address})'

  def global_hint(self, name):
    """An element's pointer is read from a table, and nvcc takes it for one
    into any space: `LD` and `ST`, which look the space up at each access,
    order against those of shared memory, and take 16 bytes at most where
    `LDG` and `STG` take 32 (sm_100)."""
    return f'__builtin_assume(__isGlobal({name}));'

  def get_launch_size(self, func_name, block, shmem, resident=False):
    # The kernel's dynamic shared memory allowed first, as `set_shmem_size`
    # allows it before the launch: until then CUDA answers 0 blocks for more
    # than the default 48 KB, and the grid -- kept in a static, so for good --
    # fell back to one block per SM.  SeisSol's viscoelastic time derivatives
    # (51 to 97 KB) ran at half the occupancy they had room for.  Here and
    # not in the launcher alone, so that whoever asks `launch_config_*` is
    # answered for the launch that follows.
    return f"""static std::size_t gridsize = 0;
    if (gridsize == 0) {{
      int device, smCount, blocksPerSM;
      cudaGetDevice(&device);
      CHECK_ERR;
      cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
      CHECK_ERR;
      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});
      CHECK_ERR;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, {func_name}, {block}.x * {block}.y * {block}.z, {shmem});
      CHECK_ERR;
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
      cudaGetDevice(&device);
      CHECK_ERR;
      cudaDeviceGetAttribute(&{var}, cudaDevAttrMultiProcessorCount, device);
      CHECK_ERR;
    }}"""

  def function_room(self, blocks, local, func_name, block, shmem):
    """Statements that leave in `blocks`, an `int` they declare, how many
    blocks of `func_name` an SM holds at once -- its dynamic shared memory
    allowed first, as in `get_launch_size` -- and in `local`, a
    `std::size_t`, the bytes of local memory a thread of it takes: what the
    compiler spilled is in it."""
    return f"""int {blocks} = 0;
    std::size_t {local} = 0;
    {{
      cudaFuncAttributes attributes;
      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});
      CHECK_ERR;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&{blocks}, {func_name}, {block}.x * {block}.y * {block}.z, {shmem});
      CHECK_ERR;
      cudaFuncGetAttributes(&attributes, {func_name});
      CHECK_ERR;
      {local} = attributes.localSizeBytes;
    }}"""

  def local_memory(self, local, func_name):
    """Statements that leave in `local`, a `std::size_t` they declare, the
    bytes of local memory a thread of `func_name` takes (`function_room`)."""
    return f"""std::size_t {local} = 0;
    {{
      cudaFuncAttributes attributes;
      cudaFuncGetAttributes(&attributes, {func_name});
      CHECK_ERR;
      {local} = attributes.localSizeBytes;
    }}"""

  def set_shmem_size(self, func_name, shmem):
    return f"""static bool shmemsizeset = false;
    if (!shmemsizeset) {{
      cudaFuncSetAttribute({func_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {shmem});
      CHECK_ERR;
      shmemsizeset = true;
    }}
    """

  def get_launch_code(self, func_name, grid, block, stream, func_params, shmem, coop):
    if coop:
      # The C API's form, which every CUDA takes: CUDA 12's template takes
      # `const T *func`, which nvcc 12's front end does not deduce from a
      # kernel (CUDA 13's takes `T *`).
      return f"""
  auto args = tensorforge::argsPtrs({func_params});
  cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(&{func_name}), {grid}, {block}, args.data(), {shmem}, {stream});
"""
    else:
      return f"{func_name}<<<{grid},{block},{shmem},{stream}>>>({func_params})"

  def get_programmatic_launch_code(self, func_name, grid, block, stream,
                                   func_params, shmem):
    """The launch as the programmatic dependent of the work ahead of it on
    the stream (`Options.programmatic_launch`; `tensorforge::
    launchProgrammatic` in `cuda.h`)."""
    return (f"tensorforge::launchProgrammatic({func_name}, {grid}, {block}, "
            f"{shmem}, {stream}, {func_params})")

  def declare_shared_memory(self, name, precision, size=None):
    return f'auto* {name} = reinterpret_cast<{precision}*>({GeneralLexicon.TOTAL_SHR_MEM}Ptr)'

  def module_constant(self, elem: str, name: str, values, align=None,
                      space=None) -> str:
    # nvcc materializes a `constexpr` array in device code only with
    # `--expt-relaxed-constexpr`, which a caller need not be passing; the
    # `__device__` spelling asks for nothing.  In constant memory where
    # `space` says `constant` (`Options.tile_tables`): a warp's read at
    # one index is a uniform load there (LDCU), into uniform registers.
    numbers = ', '.join(v if isinstance(v, str) else str(int(v))
                        for v in values)
    aligned = '' if not align else f'__align__({align}) '
    storage = '__constant__' if space == 'constant' else '__device__'
    return (f'{storage} {aligned}const {elem} {name}[{len(values)}] = '
            f'{{{numbers}}};')

  def storage_class(self, space):
    # The one space CUDA needs told: without it a by-value parameter whose
    # address is taken, or which a runtime value indexes, is copied to `.local`
    # per thread -- which is the whole cost `TableForm.PARAM` exists to avoid.
    if getattr(space, 'name', None) == 'PARAM':
      return '__grid_constant__'
    return ''

  def kernel_definition(self, file, kernel_bounds, base_name, params, precision=None,
                        total_shared_mem_size=None, global_symbols=None,
                        lanes=None, grf=None, maxnreg=None):
    args = [str(item) for item in kernel_bounds]
    bounds = f"\n__launch_bounds__({', '.join(args)})\n"
    if maxnreg is not None:
      # The registers a thread holds at the kernel's entry, fixed: what a
      # warpgroup's `setmaxnreg` moves to and from the block's pool
      # (`engines.register_budget`), and which `__launch_bounds__` would
      # leave to ptxas -- the two exclude each other.
      bounds = f"\n__maxnreg__({int(maxnreg)})\n"
    header = f'__global__ void {bounds} kernel_{base_name}({params})'
    shmdef = f'extern __shared__ char {GeneralLexicon.TOTAL_SHR_MEM}Ptr[];\n'
    return MultiBlock(file, [header, shmdef])

  def sync_block(self):
    return "__syncthreads();"

  def sync_simd(self):
    return "__syncwarp();"

  def coherent_entry(self, entry, elem):
    # `ld.global.cg`, which ptxas keeps where it stands among the body's
    # memory accesses, where the read-only path's `ld.global.nc` is a load it
    # may move down to the pointer's first use (`Options.coherent_pointers`).
    return (f'reinterpret_cast<{elem} *>(__ldcg(reinterpret_cast<'
            f'const unsigned long long *>(&{entry})))')

  def pin_fence(self):
    # No instruction in converged code, and one ptxas moves no memory access
    # across (`Emitter._pin_load`); a full mask waits for every lane.
    return "__syncwarp();", True

  def reread_fence(self, num_threads=None, hw=None):
    # Two compilers merge the loads of one address: the one in front of ptxas
    # within a basic block, which a statement that may write any memory
    # keeps from it, and ptxas over the whole body, which sees through that
    # and takes nothing across a `__syncwarp()` -- a NOP where the whole warp
    # is converged.
    if num_threads:
      wave = hw.vec_unit_length
      if num_threads % wave == 0:
        return self.sync_simd()
      if wave % num_threads == 0:
        # Twelve lanes, or twenty-four, lie in two warps here and in one
        # there, which no mask of a warp tells.
        return self.sync_mult(num_threads, hw)
    return 'asm volatile("" ::: "memory");'

  def sync_grid(self):
    return "cooperative_groups::this_grid().sync();"

  #: Sixteen barrier resources per CTA, 0 through 15.  `__syncthreads()` is
  #: barrier 0, so a multiplication may take one of the remaining fifteen.
  NAMED_BARRIERS = 16

  def sync_mult(self, num_threads: int, hw):
    wave = hw.vec_unit_length
    if num_threads < wave:
      # The lanes of this multiplication and no others.  A full mask here
      # would wait for the neighboring multiplications in the same warp,
      # which are free to run the body a different number of times.
      mults = wave // num_threads
      mask = ((1 << num_threads) - 1)
      return (f'__syncwarp(0x{mask:08x}u << '
              f'({self.thread_idx_y} % {mults} * {num_threads}));')
    # `threadIdx.y + 1`, because barrier 0 is the one `__syncthreads()` takes.
    # Two multiplications sharing an id rendezvous with each other, which is a
    # deadlock the moment they run the body a different number of times -- so
    # the id has to be per multiplication, and `mults_per_block` is capped to
    # the resources by the thread-block policy (`Target.separable_mults`).
    return (f'asm volatile("barrier.sync %0, %1;" :: '
            f'"r"({self.thread_idx_y} + 1), "r"({num_threads}) : "memory");')

  def active_sub_group_mask(self):
    return "__activemask()"

  def gather(self, variable, lane, block):
    # `tensorforge_device`'s, which both headers define: `__shfl_sync` within
    # `block` lanes on CUDA, `ds_bpermute` on AMD.
    return f'tensorforge::gather<{block}>({variable}, {lane})'

  def broadcast(self, variable, lane, block=None, subblock=1):
    if block is None or block == 32:
      return f'tensorforge::readlane({variable}, {lane})'
    else:
      if subblock is None:
        subblock = 1
      return f'tensorforge::broadcast<{block}, {subblock}, {lane}>({variable})'

  def kernel_range_object(self, name, values):
    return f"dim3 {name} ({values})"

  def get_stream_via_pointer(self, file, stream_name, pointer_name):
    if_stream_exists = f'({pointer_name} != nullptr)'
    stream_obj = f'static_cast<{self.stream_type}>({pointer_name})'
    file(f'{self.stream_type} stream = {if_stream_exists} ? {stream_obj} : 0;')

  def get_headers(self):
    return ["tensorforge_device/cuda.h", "cuda_pipeline.h"]

  def copy_async(self, dst, src, nbytes, zfill: int = 0, engine=None,
                 valid=None):
    # The size is not only a count here.  Measured from what this toolchain
    # emits for sm_120: sixteen bytes lower to `cp.async.cg` and
    # `LDGSTS.E.BYPASS.128`, four and eight to `cp.async.ca`, which fills L1 on
    # the way -- so a staging transfer that ends in narrower accesses evicts
    # the working set of every other read in the kernel.
    #
    # `zfill` is the src-size operand: the copy moves `nbytes - zfill` from
    # global memory and zeroes the rest, and it stays on the bypass
    # (`LDGSTS.E.BYPASS.128.ZFILL`).  That is what lets a run whose length is
    # not a whole number of accesses be covered at sixteen anyway.
    #
    # A copy that fills (`valid`) takes the source size as a value: what it
    # reads where the condition holds, zero where not.  Its own helper
    # (`tensorforge::copyAsyncFill`): one `LDGSTS` with the source ignored
    # under a predicate, where `__pipeline_memcpy_async`'s switch over a
    # zero-fill it does not know is two (nvcc 13.4, sm_80, 2026-11-20).
    if valid is not None:
      return (f'tensorforge::copyAsyncFill<{nbytes}>({dst}, {src}, '
              f'({valid}) ? {nbytes - zfill}u : 0u);')
    if zfill:
      return f'__pipeline_memcpy_async({dst}, {src}, {nbytes}, {zfill});'
    return f'__pipeline_memcpy_async({dst}, {src}, {nbytes});'

  def commit_async(self):
    return '__pipeline_commit();'

  def matrix_descriptor_type(self):
    return 'uint64_t'

  def matrix_descriptor(self, address, layout):
    # The start address goes in on the device, from where the buffer is
    # (`cuda.h`); the rest is a constant of the layout.
    return f'tensorforge::matrixDescriptor({address}, {layout:#018x}ull)'

  def tmem_address_type(self):
    return 'uint32_t'

  def wait_async(self, prior):
    return f'__pipeline_wait_prior({prior});'

  def prefetch(self, address, *, datatype, elems=1, level='l2'):
    """The one target where the cache level is part of the instruction.

    `elems` is not: `prefetch.global` names an address and brings in the line
    around it, with no count to widen that. A run longer than a line is
    therefore several statements, which is the caller's business since only
    it knows the line width.
    """
    fn = 'prefetchL1' if str(level).lower() == 'l1' else 'prefetchL2'
    return f'tensorforge::{fn}({address});'

  def get_fptype(self, fptype, length=1, relaxed=False):
    if length == 1:
      return f'{fptype}'
    # Not `float2`/`float4`.  Those are CUDA's own structs: they have no
    # arithmetic operators, so an elementwise op on one does not compile, and
    # they are unrelated to `VectorRelaxedT`, so the two spellings cannot be
    # assigned to each other -- a staging transfer would load a `float4` and
    # try to store it through a relaxed pointer of a different type.  `hip.h`
    # and `cuda.h` declare the same pair, and both are usable as values and as
    # cast targets.
    kind = 'VectorRelaxedT' if relaxed else 'VectorT'
    return f'tensorforge::{kind}<{fptype}, {length}>'

  def vector_fma(self, a, b, c):
    # `cuda.h`: pairwise `__ffma2_rn` where there is a paired FMA, the plain
    # contracted expression everywhere else.
    return f'tensorforge::fma({a}, {b}, {c})'

  #: The C++ standard library's functions, which CUDA declares for device
  #: code, and CUDA's own reciprocal roots (`rsqrtf`, `rcbrtf`), which it has
  #: no `std::` name for.  HIP declares the same.
  MATH = {
    **STD_MATH,
    Operation.RSQRT: 'rsqrt{f}({0})',
    Operation.RCBRT: 'rcbrt{f}({0})',
  }
  #: CUDA's integer functions, overloaded on the integer types.  Not
  #: `std::min`, a host function nvcc lets device code call only under
  #: `--expt-relaxed-constexpr`.
  INTEGER_MATH = {
    Operation.POPCOUNT: '__popc({0})',
    Operation.MIN: 'min({0}, {1})',
    Operation.MAX: 'max({0}, {1})',
    Operation.ABS: 'abs({0})',
  }

  #: C++ `tensorforge::Operation` members, by the `Operation` they lower from.
  REDUCTION_OPS = {
      Operation.ADD: 'Add',
      Operation.MUL: 'Mul',
      Operation.MIN: 'Min',
      Operation.MAX: 'Max',
      Operation.AND: 'And',
      Operation.OR: 'Or',
      Operation.XOR: 'Xor',
  }

  def reduction(self, variable, optype, fptype, block, subblock=1):
    """An all-reduce across `block` lanes, in groups of `subblock`.

    A call rather than a butterfly spelled out here, for the same reason
    `broadcast` is one: the exchange already exists in `tensorforge_device`,
    both backends define it under the same name, and `multilinear`'s
    lead-dimension fold wants the same thing.  A lexic that emitted the
    intrinsics directly would be a second copy of it -- and `HipLexic`
    inherits this method, so an intrinsic spelled here would reach HIP too.
    """
    op = self._reduction_operation(optype, fptype)
    return (f'tensorforge::reduction<{op}, {block}, {subblock}, '
            f'{fptype.ctype()}>({variable})')

  def _reduction_operation(self, optype, datatype) -> str:
    """The type by which the headers know an operator over a type."""
    if optype not in self.REDUCTION_OPS:
      raise NotImplementedError(f'reduction over {optype}')
    return (f'tensorforge::ReductionOperation<{datatype.ctype()}, '
            f'tensorforge::Operation::{self.REDUCTION_OPS[optype]}>')

  def launch_reduction_headers(self) -> List[str]:
    return ['tensorforge_device/launch_reduction.h']

  def wave_reduction(self, value, op, datatype):
    operation = self._reduction_operation(op, datatype)
    return f'tensorforge::reduceWave<{operation}>({value})'

  def wave_leader(self):
    return 'tensorforge::leadsWave()'

  def atomic_update(self, ctx, access, variable, op, datatype):
    """The add that an accumulation takes too (`atomic_store`).  For all else
    `atomicUpdate` of the header: no device of NVIDIA has a minimum of
    numbers with a point in memory, and of AMD's some have."""
    if op is Operation.ADD and datatype in (Datatype.F32, Datatype.F64):
      return self.atomic_store(ctx, access, variable, op, datatype)
    return (f'tensorforge::atomicUpdate<'
            f'{self._reduction_operation(op, datatype)}>'
            f'(&{access}, {variable});')

  #: `__ldcg` and `__stcg` are inline asm in CUDA's headers
  #: (`ld.global.cg.f32 %0, [%1];`), as `tensorforge::ldL2` is in `cuda.h`.
  HINTED_ACCESS_IS_ASM = True

  @staticmethod
  def _hint_kind(nontemporal):
    """`cs` where the access asked to stream (`Options.cache_hints`), `cg`
    for any other hint -- a bare `True` included.  `__ldcs`/`__stcs` are
    declared beside `__ldcg`/`__stcg`, over the same types."""
    return 'cs' if nontemporal == 'cs' else 'cg'

  @staticmethod
  def _l2_evict(nontemporal):
    """The priority of the L2 policy an access with the cache policy
    `nontemporal` is spelled through (`engines.CACHE_POLICIES`:
    `tensorforge::ldL2`, `stL2`), or None for a cache operator."""
    from tensorforge.backend.pir.engines import l2_evict_of
    return l2_evict_of(nontemporal)

  def glb_store(self, lhs, rhs, *, datatype, length=1, nontemporal=False):
    if nontemporal:
      evict = self._l2_evict(nontemporal)
      if evict is not None:
        return (f'tensorforge::stL2<tensorforge::L2Evict::{evict}>'
                f'(&{lhs}, {rhs});')
      return f'__st{self._hint_kind(nontemporal)}(&{lhs}, {rhs});'
    else:
      return f'{lhs} = {rhs};'

  def glb_load(self, rhs, *, datatype, length=1, nontemporal=False):
    if nontemporal:
      evict = self._l2_evict(nontemporal)
      if evict is not None:
        return f'tensorforge::ldL2<tensorforge::L2Evict::{evict}>(&{rhs})'
      return f'__ld{self._hint_kind(nontemporal)}(&{rhs})'
    else:
      return f'{rhs}'

  def atomic_store(self, ctx, access, variable, op, datatype, length=1):
    """`atomicAdd` with the result dropped, which is what makes it a `RED`.

    ptxas emits the reduction form -- fire-and-forget, no return path to
    scoreboard -- only when nothing reads the old value.  Binding the result
    to a name gets `ATOM` instead, at the same address and for nothing, so the
    call is a statement here rather than an expression a caller might keep.

    Device scope, not block: the reason an accumulation is atomic at all is
    that another block may be writing the same element.  `atomicAdd_block` is
    the cheaper spelling for a destination one block owns, and a destination
    one block owns does not need an atomic.

    A wide update goes through the vector overloads, which exist from sm_90
    for `float2` and `float4` and are global-memory only.  The cast is what
    the spelling costs: the value arrives as `tensorforge::VectorT<float, N>`,
    a struct of `cuda.h`, and `atomicAdd` is declared over CUDA's `floatN` --
    same size, same alignment, no implicit conversion between them.  Only
    reached when `Target.native_atomic` agreed for this width, so the overload
    it names exists.
    """
    if length == 1 and datatype in (Datatype.F32, Datatype.F64):
      # The state space, named.  `atomicAdd` takes a *generic* pointer, and
      # where the compiler cannot prove which space it points into it emits
      # the whole decision tree: a `QSPC` address-space query, a global
      # reduction, and a shared path spelled as a compare-and-swap spin loop.
      # SeisSol's destinations are `Addressing.PTR_BASED` -- the pointer is
      # loaded out of an array -- so the proof never succeeds, and
      # `localFluxAll` carried eighteen queries and nine CAS loops for nine
      # accumulated elements: 991 instructions in the steady-state loop body
      # against 775 with the space named, and 4.4 % of its runtime.
      #
      # Casting the *binding* does not help, which is the difference from
      # AMD: there `__builtin_amdgcn_global_atomic_fadd_f32` carries the
      # space in the name, and clang has address-space-qualified pointer
      # types to carry it in. CUDA C++ has neither, and a round trip through
      # `__cvta_generic_to_global` at the binding is lost again by the time
      # the access is emitted -- measured, the queries stayed. So the
      # assurance is restated here, at the one access that needs it.
      wide = datatype == Datatype.F64
      reg, ptx = ('d', 'f64') if wide else ('f', 'f32')
      return (f'asm volatile("red.global.add.{ptx} [%0], %1;" :: '
              f'"l"(__cvta_generic_to_global(&{access})), '
              f'"{reg}"({variable}) : "memory");')
    if length == 1:
      return f'atomicAdd(&{access}, {variable});'
    vec = f'float{length}' if datatype == Datatype.F32 else f'{datatype}{length}'
    return (f'atomicAdd(reinterpret_cast<{vec}*>(&{access}), '
            f'*reinterpret_cast<const {vec}*>(&{variable}));')

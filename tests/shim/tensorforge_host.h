// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
#ifndef SEISSOL_TESTS_SHIM_TENSORFORGE_HOST_H_
#define SEISSOL_TESTS_SHIM_TENSORFORGE_HOST_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

// --------------------------------------------------------------------------
// Execution-space keywords and the thread geometry.
// --------------------------------------------------------------------------

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(...)
#define __constant__
#define __align__(n) alignas(n)
// Where a kernel argument resides, which on the host is nowhere in
// particular (`MemSpace.PARAM`, `CudaLexic.storage_class`).
#define __grid_constant__

struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
extern dim3 threadIdx, blockIdx, blockDim, gridDim;

inline void __syncthreads() {}
inline void __threadfence() {}
inline void __threadfence_block() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}

// from include/tensorforge_device/base.h
namespace tensorforge {
inline namespace literals {
constexpr std::int32_t operator""_i32(unsigned long long value) {
  return static_cast<std::int32_t>(value);
}
constexpr std::int64_t operator""_i64(unsigned long long value) {
  return static_cast<std::int64_t>(value);
}
} // namespace literals

/// What a function that somebody writes takes and gives of a cell's rows.
template <typename T, std::size_t N> struct Numbers {
  T number[N];
  constexpr const T &operator[](std::size_t row) const { return number[row]; }
  constexpr T &operator[](std::size_t row) { return number[row]; }
};

/// The struct an operand or a table passed by value is a parameter of
/// (`KernelParam.numbers`, `ValueParam`).  A struct and not an array so
/// that it stays a value; here it only has to index.
template <typename T, std::size_t N> struct ValueArray {
  T v[N];
  const T &operator[](std::size_t i) const { return v[i]; }
  static ValueArray from(const T *values) {
    ValueArray out{};
    for (std::size_t i = 0; i < N; ++i) {
      out.v[i] = values[i];
    }
    return out;
  }
};
} // namespace tensorforge

// --------------------------------------------------------------------------
// Vector types.
//
// GCC silently drops a `vector_size` attribute written on an alias template,
// which degrades `VectorT<float, 4>` to plain `float` -- and then every MFMA
// call type-checks for the wrong reason and the whole check is worthless
// while looking green.  The attribute therefore goes on a member typedef, and
// the property is asserted below rather than assumed.
// --------------------------------------------------------------------------

namespace tfshim {
template <typename T, std::size_t N> struct Vec {
  typedef T type __attribute__((__vector_size__(N * sizeof(T))));
  // Same width, element alignment only.  The register side of a staging
  // transfer uses this: a private address cannot be made to name a
  // contiguous 16 bytes, so there is no alignment to prove there and an
  // over-aligned type cast onto a 4-byte-aligned array would be undefined.
  typedef T relaxed
      __attribute__((__vector_size__(N * sizeof(T)), __aligned__(sizeof(T))));
};
} // namespace tfshim

// --------------------------------------------------------------------------
// Compiler builtins.  These have no declaration in any header -- they come
// from clang -- so the conformance test cannot check them and the signatures
// here are taken from the LLVM definitions.
// --------------------------------------------------------------------------

typedef tfshim::Vec<float, 4>::type __tfshim_v4f;
typedef tfshim::Vec<float, 16>::type __tfshim_v16f;
typedef tfshim::Vec<double, 4>::type __tfshim_v4d;

// (a, b, acc, cbsz, abid, blgp) -> acc
__tfshim_v4f __builtin_amdgcn_mfma_f32_4x4x1f32(float, float, __tfshim_v4f, int,
                                                int, int);
__tfshim_v16f __builtin_amdgcn_mfma_f32_16x16x1f32(float, float, __tfshim_v16f,
                                                   int, int, int);
// The stacked tiles (`primitives.amd.stacked`).
__tfshim_v4d __builtin_amdgcn_mfma_f64_16x16x4f64(double, double, __tfshim_v4d,
                                                  int, int, int);
__tfshim_v4f __builtin_amdgcn_mfma_f32_16x16x4f32(float, float, __tfshim_v4f,
                                                  int, int, int);
typedef tfshim::Vec<short, 4>::type __tfshim_v4s;
__tfshim_v4f __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(__tfshim_v4s,
                                                       __tfshim_v4s,
                                                       __tfshim_v4f, int, int,
                                                       int);

// The fence a handoff between the lanes of a wave stands behind
// (`Lexic.handoff_fence`): an ordering, a memory scope by name.
void __builtin_amdgcn_fence(int, const char *);

// The wait for gfx1250's tensor copies (`pir.engines`, `tensorcnt`).
void __builtin_amdgcn_s_wait_tensorcnt(int);

// The device library's integer `min` and `max`, which index arithmetic is
// spelled with on CUDA and HIP (`Operation.MIN`, `pir.emit._LEXIC_BINOP`).
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a < b ? b : a; }

// The scheduling barrier a batch loop without a guard is fenced with.
void __builtin_amdgcn_sched_barrier(int);
// The wait for CDNA's LDS-DMA copies (`pir.engines`, `vmcnt`), the gfx9
// immediate.
void __builtin_amdgcn_s_waitcnt(int);
// The scheduling groups the stacked tiles interleave their issues and the next
// step's reads with (`Options.amd_matrix_k4_pipeline`): mask, size, sync id.
void __builtin_amdgcn_sched_group_barrier(int, int, int);

// A barrier object of gfx1250 and gfx1251, which a kernel holding a barrier
// of one multiplication across waves declares
// (`HipLexic.named_barrier_prologue`): a type clang builds in, opaque here.
struct __amdgpu_named_workgroup_barrier_t {};

template <typename T> T __builtin_amdgcn_global_atomic_fadd_f32(T *, T);
template <typename T> T __builtin_amdgcn_global_atomic_fadd_f64(T *, T);
template <typename T> T __builtin_nontemporal_load(const T *);
template <typename T> void __builtin_nontemporal_store(T, T *);

// NVIDIA cache-control loads and the warp collectives.
template <typename T> T __ldg(const T *);
template <typename T> T __ldca(const T *);
template <typename T> T __ldcg(const T *);
template <typename T> T __ldcs(const T *);
template <typename T> void __stcg(T *, T);
template <typename T> void __stwt(T *, T);
template <typename T> T __shfl_sync(unsigned, T, int, int = 32);
template <typename T> T __shfl_xor_sync(unsigned, T, int, int = 32);
inline unsigned __ballot_sync(unsigned, int) { return 0; }
inline int __popc(unsigned) { return 0; }
inline float __uint_as_float(unsigned) { return 0.f; }
inline unsigned __float_as_uint(float) { return 0u; }
template <typename T> T atomicAdd(T *, T);
// clang's own for HIP (`HipLexic.atomic_store`).
enum { __HIP_MEMORY_SCOPE_AGENT = 4 };
template <typename P, typename T> T __hip_atomic_fetch_add(P, T, int, int);
// The global address that `red.global.add` takes (`CudaLexic.atomic_store`).
const void *__cvta_generic_to_global(const void *);

struct float2 {
  float x, y;
};
struct float4 {
  float x, y, z, w;
};
inline float2 make_float2(float a, float b) { return {a, b}; }
inline float4 make_float4(float a, float b, float c, float d) {
  return {a, b, c, d};
}

// --------------------------------------------------------------------------
// The `__pipeline_*` primitives from <cuda_pipeline.h>, which the structured
// copy path lowers to.  `__pipeline_wait_prior` takes the number of committed
// groups to leave in flight.
// --------------------------------------------------------------------------

void __pipeline_memcpy_async(void *, const void *, std::size_t);
void __pipeline_commit();
void __pipeline_wait_prior(std::size_t);

namespace cooperative_groups {
struct grid_group {
  void sync() const {}
};
inline grid_group this_grid() { return {}; }
} // namespace cooperative_groups

// --------------------------------------------------------------------------
// include/tensorforge_device/{hip,cuda}.h
//
// Signatures only.  A body would drag in the DPP builtins that only an
// AMDGPU compiler has, and would be a second implementation of something
// that already exists.
// --------------------------------------------------------------------------

namespace tensorforge {

template <typename T, std::size_t N>
using VectorT = typename tfshim::Vec<T, N>::type;

template <typename T, std::size_t N>
using VectorRelaxedT = typename tfshim::Vec<T, N>::relaxed;

constexpr std::size_t GlobalMemspace = 1;
constexpr std::size_t ConstantMemspace = 4;

// `address_space` is an AMDGPU attribute with no host equivalent.  Dropping
// it changes nothing this check can see -- the generated code only ever
// forms, indexes and passes these pointers.
template <typename T, std::size_t Space> using SpacePtr = T *;
template <typename T, std::size_t Space> using SpacePtrRestrict = T *__restrict;

// `x * y + z` in one rounding per component.  Which instruction that is
// belongs to the target -- sm_100 reaches a paired FMA only through
// `__ffma2_rn`, and nothing else has one -- so the real headers differ and
// only the signature is checkable here.  Declared over the whole value
// rather than over `VectorT<T, N>`, which is an alias and not a deducible
// context.
template <typename V> V fma(V x, V y, V z);

template <typename T>
void transpose4x4b32(T &w1, T &w2, T &w3, T &w4, T v1, T v2, T v3, T v4);

// The same exchange with the shuffle fused into the selection
// (`Options.amd_fused_transpose`).
template <typename T>
void transpose4x4b32Fused(T &w1, T &w2, T &w3, T &w4, T v1, T v2, T v3, T v4);

// The data prefetch. A body would be inline PTX, which this front end reads
// as its own assembler, so the signature is all the shim can carry -- and all
// it needs to: what is checked here is that the generated call is well-formed.
template <typename T> void prefetchL1(const T *);
template <typename T> void prefetchL2(const T *);

template <typename T>
void transpose16x16b32(T &w1, T &w2, T &w3, T &w4, T &w5, T &w6, T &w7, T &w8,
                       T &w9, T &w10, T &w11, T &w12, T &w13, T &w14, T &w15,
                       T &w16);

template <typename T> void transpose16x2(T &w1, T &w2, T v1, T v2);

// The exchange's pieces, as the 16x16 accumulator gather emits them.
template <std::size_t Block, typename T> T swap(T value);
template <int Dpp1, int Dpp2, int Dpp3, bool Dpp4, typename T>
T dppUpdate(T value, T prev);
template <std::uint64_t Mask, typename T> T laneMerge(T value, T into);

template <typename T>
void transpose16x4(T &w1, T &w2, T &w3, T &w4, T v1, T v2, T v3, T v4);

template <int Row> void fmacdpp4(float &c, float a, float b);
template <int Row> void fmacdpp16(float &c, float a, float b);
template <int Row> void fmacdpp16(double &c, double a, double b);
// The packed pair.  `codegen.py` reaches it only through the `bcst` path,
// which is switched off today -- so nothing in the corpus calls it, and a
// shim written from the corpus alone would not have it.  The header is the
// reference here, not the corpus: the moment `bcst` is switched on the missing
// overload would be reported as a generator defect.
template <int Row> void fmacdpp16(float2 &c, float2 a, float2 b);

template <std::size_t Block, std::size_t Subblock, std::size_t Lane, typename T>
T broadcast(T value);

// Lane `lane` of every `Block` lanes, `lane` a value of each lane's own.
template <std::size_t Block, typename T> T gather(T value, int lane);

// The row, or an address formed from it, read as the wave's where every lane
// of `Lanes` holds it alike.  Explicit `T` for the row, whose HIP spelling is
// a coordinate proxy rather than an integer.
template <int Lanes, typename T> T wave_uniform(T value);

// Multiplication `mult`'s value out of one per multiplication of the wave.
template <int G, typename T, typename... Ts>
T pick(unsigned mult, T first, Ts... rest);

// The operator tag is a type, so `Operation` and `ReductionOperation` have to
// be here too -- a `reduction` declared over an opaque `typename Op` would
// accept `ReductionOperation<float, Operation::Nonsense>` and report nothing.
enum class Operation { Add, Mul, And, Or, Xor, Min, Max };

template <typename T, Operation OpT> struct ReductionOperation {
  static constexpr Operation Op = OpT;
  static T applyOperation(const T &a1, const T &a2);
  static T neutral();
};

template <typename Op, std::size_t Block, std::size_t Subblock, typename T>
T reduction(const T &value);

// One result for all the elements of a launch (`launch_reduction.h`).
template <typename Op, typename T> T reduceWave(const T &value);
bool leadsWave();
template <typename Op, typename P, typename T> void atomicUpdate(P to, T value);

// One template, as in the header: `movdpp16` moves any trivially copyable
// value, in 64-bit units where the target can -- a float, a `VectorT<float,
// 2>` pair of broadcast values, a `double`.
template <int Row, typename T> T movdpp16(T a);
// An ordering point on a register: an empty `asm volatile` on the device.
template <typename T> void pin(T &v);
template <int Row, typename T> T movdpp16Kept(T a);

// The barrier objects of gfx1250 and gfx1251 (`HipLexic.sync_mult`): the
// prologue that counts and joins a multiplication's object, and its
// rendezvous.  Over the barrier's type, as in the header.
template <unsigned Waves, typename Barrier> void joinNamedBarrier(Barrier *);
template <typename Barrier> void syncNamedBarrier(Barrier *);
template <typename Barrier> void arriveNamedBarrier(Barrier *);
// The objects of a block's roles (`pir.roles`): every role's counted, the
// wave's own joined.
template <unsigned... Waves, typename Barrier>
void joinRoleBarriers(Barrier *, unsigned);
// A ring's barriers as LDS counters on AMD (`engines.RingSpec`, kind
// `lds_arrive`).
void ldsRingInit(std::uint64_t *, std::uint32_t);
void ldsRingArrive(std::uint64_t *, bool);
void ldsRingWait(std::uint64_t *, std::uint32_t);

// The buffer resources (`pir.buffers`): AMDGPU's resource type is opaque
// here, made over a pointer of either space, and an access through one
// moves `N` elements of `T`, its guard last.  The parameters are the
// header's word for word (`tests/amd/test_buffer_transfers.py`).
struct BufferResource {};
template <typename Pointer>
BufferResource bufferResource(Pointer base, std::int32_t bytes);
template <typename T, std::size_t N>
using BufferValue = typename std::conditional<N == 1, T, VectorT<T, N>>::type;
template <typename T, std::size_t N = 1, bool Nontemporal = false>
BufferValue<T, N> bufferLoad(BufferResource resource, std::int32_t index,
                             bool keep = true);
template <typename T, std::size_t N = 1, bool Nontemporal = false>
void bufferStore(BufferResource resource, std::int32_t index,
                 BufferValue<T, N> value, bool keep = true);
template <typename T, std::size_t N = 1>
void bufferAdd(BufferResource resource, std::int32_t index, T value,
               bool keep = true);
// Their LDS form: the LDS-DMA through a resource.
template <typename T, typename LdsPointer>
void bufferLoadLds(BufferResource resource, LdsPointer lds, std::int32_t index);

// The tensor copies (`pir.tensors`): a tile's descriptor, opaque here, made
// over pointers of any space, and the copy through one.
struct TensorDescriptor {};
template <typename T, typename LdsPointer, typename GlobalPointer>
TensorDescriptor tensorDescriptor(LdsPointer lds, GlobalPointer global,
                                  std::uint32_t rows, std::uint32_t cols,
                                  std::uint64_t pitch);
template <typename Descriptor> void tensorLoad(const Descriptor &d);

// cuda.h
//
// `tf32` is a typedef for `std::uint32_t` there and has to be: the halves go
// into `mma.sync` under the `"r"` constraint, which binds a 32-bit register
// and not a class type.  The name still earns its place -- the generator
// spells the halves `Datatype.TF32` rather than "four bytes of something" --
// and on the Intel side the same name *is* a distinct class, which is
// where the mix-up it guards against can actually happen.
using tf32 = std::uint32_t;

void splitFloatTF32(tf32 &upper, tf32 &lower, float value);

} // namespace tensorforge

// The one property this file can get wrong without any other check noticing.
static_assert(sizeof(tensorforge::VectorT<float, 4>) == 4 * sizeof(float),
              "VectorT lost its vector_size attribute: every check that "
              "passes through it is now meaningless");
static_assert(sizeof(tensorforge::VectorT<double, 2>) == 2 * sizeof(double),
              "VectorT lost its vector_size attribute");
// The relaxed twin is the same width and deliberately *not* the same
// alignment.  If these two ever agree, the twin has stopped being one and
// every register-side cast claims an alignment it does not have.
static_assert(sizeof(tensorforge::VectorRelaxedT<float, 4>) ==
                  4 * sizeof(float),
              "VectorRelaxedT lost its vector_size attribute");
static_assert(alignof(tensorforge::VectorRelaxedT<float, 4>) == alignof(float),
              "VectorRelaxedT is over-aligned: it exists to be castable onto "
              "an array that only has element alignment");
#endif // SEISSOL_TESTS_SHIM_TENSORFORGE_HOST_H_

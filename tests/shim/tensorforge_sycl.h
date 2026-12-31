// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
#ifndef SEISSOL_TESTS_SHIM_TENSORFORGE_SYCL_H_
#define SEISSOL_TESTS_SHIM_TENSORFORGE_SYCL_H_

// Declaration-only SYCL, for the same reason `tensorforge_host.h` is
// declaration-only CUDA/HIP: deciding whether the generated source is
// *well-formed* needs a C++ front end, not a device toolchain, and requiring
// oneAPI to answer that question would mean the answer is never asked in CI.
//
// The surface below is not "SYCL"; it is exactly the names the generator
// emits, which `tools/sycl_surface.py` enumerates from the corpus.  Anything
// outside that set is deliberately absent -- a shim that accepts more than
// the real header would make this check green for the wrong reason, the way
// a `vector_size` attribute on an alias template would in
// `tensorforge_host.h`.
//
// This is a copy of a fact that lives in someone else's specification, and
// copies drift.  `tests/tooling/test_syntax.py` therefore treats a real front
// end (`icpx -fsycl -fsyntax-only`, when `TF_SYCL_CXX` names one) as the
// authority and this file as the always-available approximation.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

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
} // namespace tensorforge

namespace sycl {

// -- geometry --------------------------------------------------------------

template <int Dim> class range {
public:
  template <typename... Ts>
  range(Ts... vs) : _v{static_cast<std::size_t>(vs)...} {}
  std::size_t get(int i) const { return _v[i]; }
  std::size_t operator[](int i) const { return _v[i]; }

private:
  std::size_t _v[Dim > 0 ? Dim : 1]{};
};

template <int Dim> class id {
public:
  std::size_t operator[](int i) const { return _v[i]; }
  operator std::size_t() const { return _v[0]; }

private:
  std::size_t _v[Dim > 0 ? Dim : 1]{};
};

template <int Dim> class nd_range {
public:
  nd_range(range<Dim> global, range<Dim> local) : _g(global), _l(local) {}

private:
  range<Dim> _g, _l;
};

template <int Dim> class group {
public:
  std::size_t get_group_id(int) const { return 0; }
  std::size_t get_local_range(int) const { return 0; }
};

class sub_group {
public:
  id<1> get_local_id() const { return {}; }
  std::size_t get_local_linear_id() const { return 0; }
  bool leader() const { return true; }
};

template <int Dim> class nd_item {
public:
  std::size_t get_local_id(int) const { return 0; }
  std::size_t get_global_id(int) const { return 0; }
  std::size_t get_global_range(int) const { return 0; }
  std::size_t get_group_range(int) const { return 0; }
  group<Dim> get_group() const { return {}; }
  sub_group get_sub_group() const { return {}; }
  void barrier() const {}
};

// -- vectors ---------------------------------------------------------------
//
// A plain aggregate with the subscript SYCL 2020 gives it.  Most of the
// generated uses are bit-casts through the whole value
// (`*(sycl::vec<float,4>*)&p[i] = *(sycl::vec<float,4>*)&q[j]`), but an
// operand stored in the SIMT interleave is read a group at a time and one
// row taken out of it (`Symbol._interleaved_load`), and that is an
// element access.

template <typename T, int N> struct vec {
  T data[N > 0 ? N : 1];
  // SYCL 2020 gives `vec` a subscript, and the generated code uses it to
  // take one row out of the group an interleaved operand is read in
  // (`Symbol._interleaved_load`).  Absent here until the reads that take
  // it became reachable by default.
  T &operator[](int i) { return data[i]; }
  const T &operator[](int i) const { return data[i]; }
};

// -- accessors -------------------------------------------------------------

namespace access {
enum class mode { read, write, read_write };
enum class target { local, global_buffer };
enum class address_space {
  global_space,
  local_space,
  constant_space,
  private_space,
  generic_space
};
enum class decorated { no, yes, legacy };
} // namespace access

/// The SYCL 2020 surface the SPMD data prefetch is spelled through:
/// `address_space_cast<global_space, decorated::no>(p).prefetch(n)`.
template <typename T, access::address_space Space, access::decorated Dec>
class multi_ptr {
public:
  explicit multi_ptr(T *) {}
  void prefetch(std::size_t) const {}
};

template <access::address_space Space, access::decorated Dec, typename T>
multi_ptr<T, Space, Dec> address_space_cast(T *p) {
  return multi_ptr<T, Space, Dec>(p);
}

template <typename T, int Dim, access::mode Mode, access::target Target>
class accessor {
public:
  template <typename H> accessor(std::size_t, H &) {}
  T &operator[](std::size_t) const { return *_p; }

private:
  T *_p = nullptr;
};

template <typename T, int Dim> class local_accessor {
public:
  template <typename H> local_accessor(std::size_t, H &) {}
  T &operator[](std::size_t) const { return *_p; }

private:
  T *_p = nullptr;
};

// -- kernel properties ---------------------------------------------------

// What a launch on Intel passes between the range and the kernel: the
// register file as a compile-time property (`Options.sycl_grf`; the large one
// by default under ESIMD).  Only the shape matters here.
namespace ext::oneapi::experimental {
template <typename... Ps> struct properties {
  constexpr properties(Ps...) {}
};
template <typename... Ps> properties(Ps...) -> properties<Ps...>;
} // namespace ext::oneapi::experimental
namespace ext::intel::experimental {
template <unsigned N> struct grf_size_value {};
template <unsigned N> inline constexpr grf_size_value<N> grf_size{};
struct grf_size_automatic_value {};
inline constexpr grf_size_automatic_value grf_size_automatic{};
} // namespace ext::intel::experimental

// -- queue / handler -------------------------------------------------------

class handler {
public:
  template <int Dim, typename F> void parallel_for(nd_range<Dim>, F &&f) {
    (void)sizeof(f);
  }
  template <int Dim, typename P, typename F>
  void parallel_for(nd_range<Dim>, P, F &&f) {
    (void)sizeof(f);
  }
  // A named kernel (`SyclLexic.kernel_name_class`): the name a type the call
  // states, which the launch's occupancy query looks the kernel up by.
  template <typename Name, int Dim, typename F>
  void parallel_for(nd_range<Dim>, F &&f) {
    (void)sizeof(f);
  }
  template <typename Name, int Dim, typename P, typename F>
  void parallel_for(nd_range<Dim>, P, F &&f) {
    (void)sizeof(f);
  }
};

class event {};

class queue {
public:
  template <typename F> event submit(F &&f) {
    (void)sizeof(f);
    return {};
  }
  void wait() {}
};

// -- collectives -----------------------------------------------------------

template <typename G, typename T> T group_broadcast(G, T x, std::size_t) {
  return x;
}

// A lane index per work-item, where `group_broadcast` takes one for all:
// what a multiplication narrower than its sub-group reads its lanes with.
template <typename G, typename T> T select_from_group(G, T x, std::size_t) {
  return x;
}

// One step of a butterfly: what an SPMD cross-lane reduction is built from.
template <typename G, typename T> T permute_group_by_xor(G, T x, std::size_t) {
  return x;
}

// A value from the lane `delta` above or below: what an element's last slot
// read or written as the block ending with its column is rotated with
// (`element_blocks.overlap_shift`).
template <typename G, typename T> T shift_group_left(G, T x, std::size_t = 1) {
  return x;
}
template <typename G, typename T> T shift_group_right(G, T x, std::size_t = 1) {
  return x;
}

template <typename G> void group_barrier(G) {}

// What a result of all the elements is made of: one number of a sub-group's,
// and memory that takes it.
template <typename T> struct plus {
  T operator()(const T &x, const T &y) const { return x + y; }
};
template <typename T> struct minimum {
  T operator()(const T &x, const T &y) const { return y < x ? y : x; }
};
template <typename T> struct maximum {
  T operator()(const T &x, const T &y) const { return x < y ? y : x; }
};
template <typename G, typename T, typename Op>
T reduce_over_group(G, T x, Op op) {
  return op(x, x);
}

enum class memory_order { relaxed, acquire, release, acq_rel, seq_cst };
enum class memory_scope { work_item, sub_group, work_group, device, system };

template <typename T, memory_order Order, memory_scope Scope,
          access::address_space Space>
class atomic_ref {
public:
  explicit atomic_ref(T &to) : _to(to) {}
  T fetch_add(T x) const { return _to += x; }
  T fetch_min(T x) const { return _to = minimum<T>()(_to, x); }
  T fetch_max(T x) const { return _to = maximum<T>()(_to, x); }

private:
  T &_to;
};

// -- math ------------------------------------------------------------------
//
// Templates rather than overloads: the generator instantiates these at
// float, double and __float128, and a missing overload set would report a
// generator defect that is not there.

template <typename T> T fabs(T x) { return x; }
template <typename T> T abs(T x) { return x; }
template <typename T> T sqrt(T x) { return x; }
template <typename T> T cbrt(T x) { return x; }
template <typename T> T exp(T x) { return x; }
template <typename T> T log(T x) { return x; }
template <typename T> T expm1(T x) { return x; }
template <typename T> T log1p(T x) { return x; }
template <typename T> T sin(T x) { return x; }
template <typename T> T cos(T x) { return x; }
template <typename T> T tan(T x) { return x; }
template <typename T> T asin(T x) { return x; }
template <typename T> T acos(T x) { return x; }
template <typename T> T atan(T x) { return x; }
template <typename T> T sinh(T x) { return x; }
template <typename T> T cosh(T x) { return x; }
template <typename T> T tanh(T x) { return x; }
template <typename T> T asinh(T x) { return x; }
template <typename T> T acosh(T x) { return x; }
template <typename T> T atanh(T x) { return x; }
template <typename T> T pow(T x, T) { return x; }
template <typename T> T min(T x, T y) { return x < y ? x : y; }
template <typename T> T max(T x, T y) { return x < y ? y : x; }
template <typename T> T fmin(T x, T y) { return y < x ? y : x; }
template <typename T> T fmax(T x, T y) { return x < y ? y : x; }
// SYCL 2020's integer functions, of which the generator reaches one: the
// population count a bitset packing addresses a slot with
// (`Symbol._bitset_index`).
template <typename T> T popcount(T x) { return x; }

} // namespace sycl

// -- ESIMD -----------------------------------------------------------------
//
// `simd<T, N>` is a value type over N elements; `select<Size, Stride>(offset)`
// is a *reference* into it, which is why the generator can assign through it.
// Both properties are load-bearing for the ESIMD path and both are asserted
// in `tests/cpp/sycl_shim.cpp` rather than assumed here.

namespace tensorforge {

// `tensorforge_device/sycl_spmd.h`: the broadcast of a multiplication narrower
// than its sub-group, one `group_broadcast` per block and a select.  Its
// signature, and that it takes what the generator passes, is what parsing can
// check; the lanes it reads wait for a device.
template <int Block, int Size, typename T>
inline T split_broadcast(const sycl::sub_group &group, T value, int lane) {
  static_assert(Size % Block == 0, "the blocks tile the sub-group");
  T out = sycl::group_broadcast(group, value, lane);
  const int block = static_cast<int>(group.get_local_linear_id()) / Block;
  for (int b = 1; b < Size / Block; ++b) {
    const T other = sycl::group_broadcast(group, value, b * Block + lane);
    out = block == b ? other : out;
  }
  return out;
}

// `tensorforge_device/sycl_spmd.h`: what holds a value where it stands, ahead
// of a lane guard (`pir.values.pin_crosslane_sources`).  That it is handed
// something it can write to.
template <typename T> inline void pin(T &) {}

// `tensorforge_device/sycl_spmd.h`: a run's sub-group block read
// (`Options.spmd_block_runs`).  Its signature; which lane gets what is the
// device's.
template <int N, typename T>
inline sycl::vec<T, N> subGroupRun(const sycl::sub_group &, const T *) {
  return {};
}

// `tensorforge_device/sycl_spmd.h`: a 2D block read by a sub-group of 16
// (`pir.block_reads.load_block2d`).  Its signature: a work-item's column of
// `Rows` elements, or its row of `Cols` where the read transposes, one of
// them a number; the elements are the device's.
template <typename T, int Rows, int Cols, bool Transposed>
inline std::conditional_t<(Transposed ? Cols : Rows) == 1, T,
                          sycl::vec<T, Transposed ? Cols : Rows>>
subGroupBlock2d(const sycl::sub_group &, const T *, int, int, int, int, int) {
  return {};
}

// `tensorforge_device/sycl_spmd.h`: a 2D block written by a sub-group of 16
// (`pir.block_reads.store_block2d`), each work-item its column of `Rows` in
// any vector that indexes them.
template <typename T, int Rows, typename Share>
inline void subGroupBlock2dStore(const sycl::sub_group &, T *, int, int, int,
                                 int, int, Share) {}

// `tensorforge_device/sycl_spmd.h`: an element's own storage as a 2D surface
// (`Options.sycl_element_blocks`): the check of its address, a block read and
// a block write, with the cache option of `Options.sycl_element_streaming`,
// and the 2D block prefetch of `Options.sycl_element_prefetch`.  The
// signatures; the arithmetic is the header's.
template <int Pitch>
inline bool elementBlocks(const sycl::sub_group &, const void *) {
  return true;
}
template <typename T, int Rows, int Pitch, int Columns, int Cache = 0>
inline std::conditional_t<Rows == 1, T, sycl::vec<T, Rows>>
elementBlock2d(const sycl::sub_group &, const T *, int, int) {
  return {};
}
template <typename T, int Rows, int Pitch, int Columns, int Cache = 0,
          typename Share>
inline void elementBlock2dStore(const sycl::sub_group &, T *, int, int, Share) {
}
template <int Bytes>
inline void elementPrefetch2d(const sycl::sub_group &, const void *) {}

// `tensorforge_device/sycl_spmd.h`: DPAS from the SPMD lowering
// (`Options.sycl_dpas`).  The signatures, which is what parsing can check:
// the A fragment four floats a work-item, B and the accumulator eight, the
// sub-group the instruction runs over, and a tile of an operator surface
// sixteen (`dpasBlock2d`).  The vectors are OpenCL's under clang
// and `sycl::vec` elsewhere, as here.  The arithmetic is the header's, and
// `tests/intel/test_sycl_dpas.py` models it.
typedef sycl::vec<float, 4> NativeFloat4;
typedef sycl::vec<float, 8> NativeFloat8;
typedef sycl::vec<float, 16> NativeFloat16;
inline NativeFloat16 dpasBlock2d(const sycl::sub_group &, const float *, int,
                                 int, int, int, int) {
  return {};
}
inline float roundTF32(float x) { return x; }
inline NativeFloat8 dpasTF32(const sycl::sub_group &, NativeFloat4,
                             NativeFloat8, NativeFloat8 acc) {
  return acc;
}

namespace intel_esimd {

template <typename T, int N> class simd;
template <int N> class simd_mask;

template <typename T, int N, int Size, int Stride> class simd_view {
public:
  /// The number of elements the view names, as the real view states it.
  static constexpr int length = Size;

  explicit simd_view(T *base) : _base(base) {}
  simd_view &operator=(const simd_view &o) {
    _base[0] = o._base[0];
    return *this;
  }
  template <int S2, int St2>
  simd_view &operator=(const simd_view<T, N, S2, St2> &) {
    return *this;
  }
  template <typename U, int M> simd_view &operator=(const simd<U, M> &) {
    return *this;
  }
  simd_view &operator=(T v) {
    _base[0] = v;
    return *this;
  }
  simd_view &operator+=(const simd_view &) { return *this; }
  simd_view &operator+=(T) { return *this; }
  operator T() const { return _base[0]; }

private:
  T *_base;
};

template <typename T, int N> class simd {
public:
  /// The element count, which the helpers in `isycl.h` read off a view or
  /// vector type to find `N`.
  static constexpr int length = N;

  simd() = default;
  explicit simd(T v) {
    for (int i = 0; i < N; ++i)
      _v[i] = v;
  }
  /// Implicit conversion from another `simd` of the same length: the elements
  /// are type-converted.  Documented on `simd_obj_impl` and load-bearing here
  /// -- it is what turns a `simd<float, N>` into the `simd<TF32, N>` a DPAS
  /// operand has to be.
  template <typename U> simd(const simd<U, N> &) {}
  /// From a view of any parent width: `simd<float, 8>(frag.select<8,1>(k))`
  /// is how a run is read back out, and the view's type carries the parent's
  /// length, not the run's.
  template <typename U, int PN, int Sz, int St>
  explicit simd(const simd_view<U, PN, Sz, St> &) {}
  /// Assigning a view *into* a vector is an ordinary read of the run it
  /// names, and the accumulator read-out does exactly that:
  /// `acc.select<16, 1>(m * 16)` is one output column.
  template <typename U, int PN, int Sz, int St>
  simd &operator=(const simd_view<U, PN, Sz, St> &) {
    return *this;
  }

  /// Linear progression `base, base+step, ...` -- `simd_obj_impl(Ty, Ty)` in
  /// the real header.  This is how a lane index is built when there is no
  /// thread id to ask.
  simd(T base, T step) {
    for (int i = 0; i < N; ++i)
      _v[i] = static_cast<T>(base + T(i) * step);
  }
  template <typename U> explicit simd(U *p) { (void)p; }

  template <int Size, int Stride = 1>
  simd_view<T, N, Size, Stride> select(int offset = 0) {
    return simd_view<T, N, Size, Stride>(&_v[offset % N]);
  }

  T &operator[](int i) { return _v[i]; }
  const T &operator[](int i) const { return _v[i]; }

  /// `merge(Val, Mask)`: take `Val`'s elements where the mask is set, keep
  /// this object's where it is not.  The vector form of a select, and the
  /// reason a predicated declaration is two statements rather than a ternary.
  template <int M> void merge(const simd &, const simd_mask<M> &) {}

  void copy_to(T *p) const { (void)p; }
  void copy_from(const T *p) { (void)p; }

  // Arithmetic takes a scalar on either side as well as another vector --
  // `v * 2.0f` is ordinary ESIMD and the generator emits it.  Templated on
  // the scalar type because the generator mixes `float` literals into
  // `simd<double, N>` expressions and the real API converts.
  simd operator+(const simd &) const { return *this; }
  simd operator-(const simd &) const { return *this; }
  simd operator*(const simd &) const { return *this; }
  simd operator/(const simd &) const { return *this; }
  template <typename U> simd operator+(U) const { return *this; }
  template <typename U> simd operator-(U) const { return *this; }
  template <typename U> simd operator*(U) const { return *this; }
  template <typename U> simd operator/(U) const { return *this; }
  simd operator-() const { return *this; }
  simd &operator+=(const simd &) { return *this; }

private:
  T _v[N > 0 ? N : 1]{};
};

// -- math ------------------------------------------------------------------
//
// Only what `sycl/ext/intel/esimd/math.hpp` actually declares.  A shim with a
// wider surface than the real header would make `test_syntax.py` accept a
// call that does not exist -- which is the whole class of defect this check
// is for, and the reason `sycl::tanh` is deliberately absent here too.

template <typename T, int N> simd<T, N> abs(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> sqrt(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> rsqrt(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> inv(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> exp(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> log(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> sin(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> cos(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> trunc(simd<T, N> x) { return x; }
template <typename T, int N> simd<T, N> min(simd<T, N> a, simd<T, N>) {
  return a;
}
template <typename T, int N> simd<T, N> max(simd<T, N> a, simd<T, N>) {
  return a;
}
template <typename T, int N> simd<T, N> pow(simd<T, N> a, simd<T, N>) {
  return a;
}
template <typename T, int N, typename U> simd<T, N> pow(simd<T, N> a, U) {
  return a;
}

/// `simd_mask<N>`: what a comparison over a `simd` yields, and the only thing
/// a predicated operation accepts.  A distinct family, as in the real header
/// -- it deliberately does *not* convert to `bool`, so that a mask reaching a
/// branch condition is a compile error here as well as there.
/// `SCALAR BINOP simd`: ESIMD defines these as free operators that broadcast
/// the scalar (see `__ESIMD_DEF_SIMD_OBJ_IMPL_BIN_OP` in
/// `detail/operators.hpp`).  The member overloads above only cover a scalar on
/// the *right*, and a broadcast matmul writes `B[k] * A` with the scalar on
/// the left -- which is the natural order and not worth reversing to suit a
/// shim.
template <typename U, typename T, int N>
simd<T, N> operator+(U, const simd<T, N> &r) {
  return r;
}
template <typename U, typename T, int N>
simd<T, N> operator-(U, const simd<T, N> &r) {
  return r;
}
template <typename U, typename T, int N>
simd<T, N> operator*(U, const simd<T, N> &r) {
  return r;
}
template <typename U, typename T, int N>
simd<T, N> operator/(U, const simd<T, N> &r) {
  return r;
}

template <int N> class simd_mask {
public:
  simd_mask() = default;
  simd_mask operator&(const simd_mask &) const { return *this; }
  simd_mask operator|(const simd_mask &) const { return *this; }
  /// The header defines both for masks alone, element by element.
  simd_mask operator&&(const simd_mask &) const { return *this; }
  simd_mask operator||(const simd_mask &) const { return *this; }
  simd_mask operator!() const { return *this; }
};

template <typename T, int N, typename U>
simd_mask<N> operator<(const simd<T, N> &, U) {
  return {};
}
template <typename T, int N, typename U>
simd_mask<N> operator<=(const simd<T, N> &, U) {
  return {};
}
template <typename T, int N, typename U>
simd_mask<N> operator>(const simd<T, N> &, U) {
  return {};
}
template <typename T, int N, typename U>
simd_mask<N> operator>=(const simd<T, N> &, U) {
  return {};
}
template <typename T, int N, typename U>
simd_mask<N> operator==(const simd<T, N> &, U) {
  return {};
}
template <typename T, int N, typename U>
simd_mask<N> operator!=(const simd<T, N> &, U) {
  return {};
}

/// Whole-vector reductions.  `reduce` covers `std::plus` and
/// `std::multiplies` only -- the real header's other branches fall through to
/// nothing -- and min/max have their own entry points, which is why the
/// lexic's table has four rows and not seven.
template <typename T0, typename T1, int N, typename BinaryOperation>
T0 reduce(simd<T1, N>, BinaryOperation) {
  return T0{};
}
template <typename T0, typename T1, int N> T0 hmax(simd<T1, N>) { return T0{}; }
template <typename T0, typename T1, int N> T0 hmin(simd<T1, N>) { return T0{}; }

} // namespace intel_esimd

/// `xmx::dpas<SystolicDepth, RepeatCount, T>(C, B, A)`.
///
/// The operand sizes are the header's own arithmetic, not this shim's
/// invention: `|A| = M*K`, `|B| = K*N`, `|C| = |result| = M*N`, with
/// `M = RepeatCount`, `K = SystolicDepth * OpsPerChannel` and `N` deduced
/// from `|B|`.  Declared with free sizes here because the real header derives
/// them and static_asserts them; `tests/intel/test_intel_gate.py` recomputes
/// them against the same formulas so the table cannot drift silently.

namespace intel_xmx {

/// `Result = C + B x A`, with the shape fixed by (SystolicDepth, RepeatCount)
/// and the element types.  Declaration only: what it computes needs a device,
/// what it *accepts* does not, and the second is what this check is for.
template <int SystolicDepth, int RepeatCount, typename T, typename CT,
          typename BT, typename AT, int N, int BN, int AN>
intel_esimd::simd<T, N> dpas(intel_esimd::simd<CT, N> C,
                             intel_esimd::simd<BT, BN> B,
                             intel_esimd::simd<AT, AN> A);

} // namespace intel_xmx

/// Stand-in for `sycl::ext::intel::experimental::esimd::tfloat32`: a distinct
/// type that converts from and to float, which is all the generator needs it
/// to be here.
class tf32 {
public:
  tf32() = default;
  tf32(float v) : _v(v) {}
  operator float() const { return _v; }

private:
  float _v = 0.0f;
};
using TF32 = tf32;

/// -- shared local memory ---------------------------------------------------
///
/// Mirrors `SlmPtr`/`SlmRef` in `isycl.h`, which exist because SLM on this
/// target is not addressable as a pointer: the ESIMD accessors for it take a
/// byte offset into a chunk `slm_init` reserved, so a shared window is an
/// offset that carries `+` and `[]` and nothing else.
///
/// The surface is deliberately exactly that.  No `operator&` and no
/// conversion to `T*`, so a shared window reaching something that wants a
/// pointer -- `copy_from`, a reinterpret cast, `&s0[i]` -- is a compile error
/// here as well as there.  That is the whole point of the type, and a shim
/// that quietly allowed it would make this check green for exactly the case
/// the type exists to rule out.

template <typename T> class SlmRef;

template <typename T> class SlmPtr {
public:
  SlmPtr() = default;
  explicit constexpr SlmPtr(std::uint32_t elements) : elements_(elements) {}

  constexpr std::uint32_t elements() const { return elements_; }
  constexpr std::uint32_t bytes() const {
    return elements_ * static_cast<std::uint32_t>(sizeof(T));
  }

  // Templated on the index type, as in the real header: the addresses the
  // generator builds are `size_t` out of `get_local_id` and `int32_t` out of
  // a literal, and a fixed parameter would make each one a narrowing
  // conversion.
  template <typename I> constexpr SlmPtr operator+(I n) const {
    return SlmPtr(elements_ + static_cast<std::uint32_t>(n));
  }
  template <typename I> constexpr SlmRef<T> operator[](I n) const;

private:
  std::uint32_t elements_{0};
};

template <typename T> class SlmRef {
public:
  explicit constexpr SlmRef(SlmPtr<T> at) : at_(at) {}

  operator T() const { return T{}; }

  // `const`, so that the assignment binds to the prvalue `s0[i]` produces.
  const SlmRef &operator=(T) const { return *this; }
  const SlmRef &operator=(const SlmRef &) const { return *this; }

private:
  SlmPtr<T> at_;
};

template <typename T>
template <typename I>
constexpr SlmRef<T> SlmPtr<T>::operator[](I n) const {
  return SlmRef<T>(*this + n);
}

/// Mirrors `slmCast` in `isycl.h`: a window of one element into an arena of
/// another -- the double temporary of a kernel that reads floats -- the same
/// bytes counted in the window's element.
template <typename T, typename U> constexpr SlmPtr<T> slmCast(SlmPtr<U> at) {
  return SlmPtr<T>(at.bytes() / static_cast<std::uint32_t>(sizeof(T)));
}

template <typename T, int N> intel_esimd::simd<T, N> slmLoad(SlmPtr<T>) {
  return {};
}
template <typename T, int N>
void slmStore(SlmPtr<T>, intel_esimd::simd<T, N>) {}

/// Mirrors `loadSpaced` in `isycl.h`: elements `Spacing` apart, out of global
/// or of shared memory.
template <typename T, int N, int Spacing>
intel_esimd::simd<T, N> loadSpaced(const T *) {
  return {};
}
template <typename T, int N, int Spacing>
intel_esimd::simd<T, N> loadSpaced(SlmPtr<T>) {
  return {};
}

/// Mirrors `blockLoad2d` in `isycl.h`: a block of `Width` x `Height` of a
/// surface, one 2D block message (`pir.block_reads.load_block2d`).
template <typename T, int Width, int Height, bool Transposed>
intel_esimd::simd<T, Width * Height> blockLoad2d(const T *, unsigned, unsigned,
                                                 unsigned, int, int) {
  return {};
}

/// Mirrors `prefetchL1`/`prefetchL2` in `isycl.h`: one element, or `N` from
/// the address as one block message.
template <int N = 1, typename T> void prefetchL1(const T *) {}
template <int N = 1, typename T> void prefetchL2(const T *) {}
template <int... Bytes, typename... P> void prefetchRunsL1(const P *...) {}
template <int... Bytes, typename... P> void prefetchRunsL2(const P *...) {}

template <std::size_t Bytes> void slmReserve() {}

template <std::size_t Bytes, typename T> SlmPtr<T> slmArena() {
  return SlmPtr<T>(0);
}

/// Mirrors the signature in `isycl.h`: a whole run at a time, with the
/// destinations as views into a fragment, so they are templates by value.
template <int N, typename UpperT, typename LowerT, typename ValueT>
void splitFloatTF32(UpperT upper, LowerT lower, ValueT value) {
  // `N` is explicit at the call site rather than deduced: all three operands
  // can be views into larger fragments -- `Src2` is filled a repeat row at a
  // time out of an operand that is itself a run -- and a view carries the
  // *parent's* length in its type, so nothing here could deduce the run
  // width from it.
  const intel_esimd::simd<float, N> v(value);
  const intel_esimd::simd<tf32, N> hi(v);
  const intel_esimd::simd<float, N> hiF(hi);
  upper = hi;
  lower = intel_esimd::simd<tf32, N>(v - hiF);
}

/// Mirrors `castTF32` in `isycl.h`: one half of an operand stored split.
template <int N, typename PartT, typename ValueT>
void castTF32(PartT part, ValueT value) {
  part = intel_esimd::simd<tf32, N>(intel_esimd::simd<float, N>(value));
}

/// Mirrors `expF64` in `isycl.h`: e^x for doubles, a vector, one, or a view.
template <int N>
intel_esimd::simd<double, N> expF64(intel_esimd::simd<double, N> x) {
  return x;
}
inline double expF64(double x) { return x; }
template <typename T, typename = std::enable_if_t<!std::is_arithmetic_v<
                          std::remove_cv_t<std::remove_reference_t<T>>>>>
auto expF64(const T &x) {
  constexpr int N = std::remove_cv_t<std::remove_reference_t<T>>::length;
  return expF64<N>(intel_esimd::simd<double, N>(x));
}

/// Mirrors `tanhF32` in `isycl.h`: tanh for floats, one or a view.
inline float tanhF32(float x) { return x; }
template <typename T, typename = std::enable_if_t<!std::is_arithmetic_v<
                          std::remove_cv_t<std::remove_reference_t<T>>>>>
auto tanhF32(const T &x) {
  constexpr int N = std::remove_cv_t<std::remove_reference_t<T>>::length;
  return intel_esimd::simd<float, N>(x);
}

/// Mirrors `tanhF64` in `isycl.h`: tanh for doubles, a vector, one, or a view.
template <int N>
intel_esimd::simd<double, N> tanhF64(intel_esimd::simd<double, N> x) {
  return x;
}
inline double tanhF64(double x) { return x; }
template <typename T, typename = std::enable_if_t<!std::is_arithmetic_v<
                          std::remove_cv_t<std::remove_reference_t<T>>>>>
auto tanhF64(const T &x) {
  constexpr int N = std::remove_cv_t<std::remove_reference_t<T>>::length;
  return tanhF64<N>(intel_esimd::simd<double, N>(x));
}

} // namespace tensorforge

#endif // SEISSOL_TESTS_SHIM_TENSORFORGE_SYCL_H_

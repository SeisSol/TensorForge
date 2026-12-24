// A product under DPC++, in explicit vectors
// gemm_square_16 for esimd pvc

#ifndef TENSORFORGE_LAUNCH_TYPES
#define TENSORFORGE_LAUNCH_TYPES
#include <cstddef>
namespace tensorforge {
// Fixed when the kernel is generated: `launch_info_<kernel>`.
struct LaunchInfo {
  unsigned block[3];
  unsigned threadsPerMult;
  unsigned activeThreads;
  unsigned leadWidth;
  unsigned multsPerBlock;
  std::size_t sharedMemBytes;
  bool cooperative;
  bool persistent;
  unsigned sections;
};
// What one launch uses, the grid included: `launch_config_<kernel>`.
struct LaunchConfig {
  std::size_t grid[3];
  std::size_t block[3];
  std::size_t sharedMemBytes;
  bool cooperative;
};
} // namespace tensorforge
#endif
inline constexpr tensorforge::LaunchInfo launch_info_kernel = {{1, 16, 1}, 16, 16, 1, 16, 17408, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel(
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    size_t m1_extraOffset,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0 = nullptr,
    void* streamPtr = nullptr);

#ifndef TENSORFORGE_LAUNCH_TYPES
#define TENSORFORGE_LAUNCH_TYPES
#include <cstddef>
namespace tensorforge {
// Fixed when the kernel is generated: `launch_info_<kernel>`.
struct LaunchInfo {
  unsigned block[3];
  unsigned threadsPerMult;
  unsigned activeThreads;
  unsigned leadWidth;
  unsigned multsPerBlock;
  std::size_t sharedMemBytes;
  bool cooperative;
  bool persistent;
  unsigned sections;
};
// What one launch uses, the grid included: `launch_config_<kernel>`.
struct LaunchConfig {
  std::size_t grid[3];
  std::size_t block[3];
  std::size_t sharedMemBytes;
  bool cooperative;
};
} // namespace tensorforge
#endif
tensorforge::LaunchConfig launch_config_kernel(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  sycl::range<3> block (1, 16, 1);
  tensorforge::LaunchConfig config{};
  config.grid[0] = (numElements0 + 16 - 1) / 16;
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 1;
  ... 2 more like it
  config.sharedMemBytes = 4352 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel(
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    size_t m1_extraOffset,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0,
    void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel(numElements0, streamPtr);
  sycl::range<3> block (config.block[0], config.block[1], config.block[2]);
  sycl::range<3> grid (config.grid[0], config.grid[1], config.grid[2]);
  if (streamPtr == nullptr) {
    throw std::invalid_argument("stream may not be null!");
  }
  sycl::queue *stream = static_cast<sycl::queue *>(streamPtr);
  kernel_kernel(stream, grid, block, m0, m0_extraOffset, m1, m1_extraOffset, m2, m2_extraOffset, numElements0, flags0);
  CHECK_ERR;
}

class kernel_kernel_k;
inline void kernel_kernel(
    sycl::queue *stream,
    sycl::range<3> group_count,
    sycl::range<3> group_size,
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    size_t m1_extraOffset,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    cgh.parallel_for<kernel_kernel_k>(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, [=](sycl::nd_item<3> item) [[intel::sycl_explicit_simd]] [[intel::kernel_args_restrict]] {
      tensorforge::slmReserve<4352 * sizeof(float)>(); {
        using namespace tensorforge::literals;
        // options: default
        // launch: 16 lanes x 16 per block = block 1x16x1, 17408 B shared, occupancy grid
        // operands:
        //   m0 16×16(16×16) {0..16}×{0..16} strided
        //   m1 16×16(16×16) {0..16}×{0..16} strided
        //   m2 16×16(16×16) {0..16}×{0..16} strided
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          tensorforge::SlmPtr<float> totalShrMem = tensorforge::SlmPtr<float>(0);
          tensorforge::SlmPtr<float> localShrMem0 = totalShrMem + (272 * item.get_local_id(1) + 0);
          size_t batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          tensorforge::SlmPtr<float> s0 = localShrMem0 + (0);
          tensorforge::intel_esimd::simd<float, 256> r0(0.0f);
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
          size_t flagSecondAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
          const float *const __restrict__ peel_glb_m1 = &m1[batchId1 * 256 + 0 + m1_extraOffset];
          // r0 = load{g>r}(peel_glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = i0 * 16;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              int32_t a = lead + (i1 * 16);
              tensorforge::intel_esimd::simd<float, 16> data;
              data.copy_from(peel_glb_m1 + (a));
              r0.template select<16, 1>(a) = data;
            }
          }
          const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
          // s0 = load{g>s}(peel_glb_m2[0, 1])
          tensorforge::intel_esimd::simd<float, 64> ld;
          ld.copy_from(peel_glb_m2 + (0 + 0 + 4 * 0 + 0));
          tensorforge::slmStore<float, 64>(s0 + (0 + 0 + 4 * 0 + 0), ld);
          ... 3 more like these 3 lines
          uint32_t flagWord(flagWordFirst);
          uint32_t flagWordNext(flagWordSecond);
          for (size_t batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); batchId0 < numElements0; batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            const float *const __restrict__ wrap_glb_m1 = &m1[batchId1 * 256 + 0 + m1_extraOffset];
            const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
            size_t flagAheadAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
            const bool allowed = static_cast<bool>(flagWord);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[batchId0 * 256 + 0 + m0_extraOffset];
              tensorforge::intel_esimd::simd<float, 256> r1(0.0f);
              // ir1 = +(r0 * s0)
              // [(0, 16), (0, 16)] [(0, 16)]
              tensorforge::intel_esimd::simd<float, 256> ir1(0.0f);
              tensorforge::intel_esimd::simd<float, 16> data(r0.template select<16, 1>(0));
              ... 15 more like it
              tensorforge::intel_esimd::simd<float, 16> acc{};
              tensorforge::intel_esimd::simd<float, 16> data = tensorforge::slmLoad<float, 16>(s0 + (0_i32));
              acc += ((static_cast<float>(data[0])) * data);
              ... 15 more like it
              ir1.template select<16, 1>(0) = acc;
              ... 4 more like these 5 lines
              tensorforge::intel_esimd::simd<float, 16> acc{};
              tensorforge::intel_esimd::simd<float, 16> data = tensorforge::slmLoad<float, 16>(s0 + (80_i32));
              acc += ((static_cast<float>(data[0])) * data);
              ... 4 more like it
              float bc = static_cast<float>(data[5]);
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = i0 * 16;
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  int32_t a = lead + (i1 * 16);
                  tensorforge::intel_esimd::simd<float, 16> data;
                  data.copy_from(wrap_glb_m1 + (a));
                  r0.template select<16, 1>(a) = data;
                }
              }
              acc += (bc * data);
              acc += ((static_cast<float>(data[6])) * data);
              ... 9 more like it
              ir1.template select<16, 1>(80) = acc;
              tensorforge::intel_esimd::simd<float, 16> acc{};
              tensorforge::intel_esimd::simd<float, 16> data = tensorforge::slmLoad<float, 16>(s0 + (96_i32));
              ... 9 more like these 5 lines
              acc += ((static_cast<float>(data[0])) * data);
              ... 15 more like it
              ir1.template select<16, 1>(240) = acc;
              // r1 = ir1
              // glb_m0 = store{r>g}(r1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t a = i0 * 16;
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  int32_t a = i1 * 16;
                  tensorforge::intel_esimd::simd<float, 16> data(ir1.template select<16, 1>(a));
                  data.copy_to(glb_m0 + ((a + a)));
                }
              }
            }
            else {
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = i0 * 16;
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  int32_t a = lead + (i1 * 16);
                  tensorforge::intel_esimd::simd<float, 16> data;
                  data.copy_from(wrap_glb_m1 + (a));
                  r0.template select<16, 1>(a) = data;
                }
              }
            }
            // s0 = load{g>s}(wrap_glb_m2[0, 1])
            tensorforge::intel_esimd::simd<float, 64> ld;
            ld.copy_from(wrap_glb_m2 + (0 + 0 + 4 * 0 + 0));
            tensorforge::slmStore<float, 64>(s0 + (0 + 0 + 4 * 0 + 0), ld);
            ... 3 more like these 3 lines
            flagWord = flagWordNext;
            flagWordNext = flagWordAhead;
          }
        }
      }
    });
  });
}

// A product in two functions, the one for large batches in fewer registers
// gemm_addressing_none_operator for cuda sm_90, multi_element=off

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel = {{16, 8, 1}, 16, 16, 1, 8, 8704, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel(
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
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
static bool fewer_rounds_kernel(std::size_t count) {
  struct Round { std::size_t first, second; };
  static const Round round = [] {
    dim3 block (16, 8, 1);
    int smCount = 0;
        {
          int device = 0;
          cudaGetDevice(&device);
          CHECK_ERR;
          cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
          CHECK_ERR;
        }
    int held = 0;
        std::size_t local = 0;
        {
          cudaFuncAttributes attributes;
          cudaFuncSetAttribute(kernel_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 2176 * sizeof(float));
          CHECK_ERR;
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&held, kernel_kernel, block.x * block.y * block.z, 2176 * sizeof(float));
          CHECK_ERR;
          cudaFuncGetAttributes(&attributes, kernel_kernel);
          CHECK_ERR;
          local = attributes.localSizeBytes;
        }
    int heldLarge = 0;
        std::size_t localLarge = 0;
        {
          cudaFuncAttributes attributes;
          cudaFuncSetAttribute(kernel_kernel_large, cudaFuncAttributeMaxDynamicSharedMemorySize, 2176 * sizeof(float));
          CHECK_ERR;
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&heldLarge, kernel_kernel_large, block.x * block.y * block.z, 2176 * sizeof(float));
          CHECK_ERR;
          cudaFuncGetAttributes(&attributes, kernel_kernel_large);
          CHECK_ERR;
          localLarge = attributes.localSizeBytes;
        }
    const std::size_t first = std::max<std::size_t>(1, static_cast<std::size_t>(8) * smCount * held);
    if (heldLarge > held && localLarge <= local + 64) {
      return Round{first, static_cast<std::size_t>(8) * smCount * heldLarge};
    }
    return Round{first, first};
  }();
  return (count + round.second - 1) / round.second < (count + round.first - 1) / round.first;
}
static tensorforge::LaunchConfig launch_config_kernel_large(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  dim3 block (16, 8, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        cudaGetDevice(&device);
        CHECK_ERR;
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
        CHECK_ERR;
        cudaFuncSetAttribute(kernel_kernel_large, cudaFuncAttributeMaxDynamicSharedMemorySize, 2176 * sizeof(float));
        CHECK_ERR;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_large, block.x * block.y * block.z, 2176 * sizeof(float));
        CHECK_ERR;
        if (blocksPerSM > 0) {
          gridsize = smCount * blocksPerSM;
        }
        else {
          gridsize = smCount;
        }
      }
  tensorforge::LaunchConfig config{};
  config.grid[0] = std::min(gridsize, (numElements0 + 8 - 1) / 8);
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 16;
  ... 2 more like it
  config.sharedMemBytes = 2176 * sizeof(float);
  config.cooperative = false;
  return config;
}
tensorforge::LaunchConfig launch_config_kernel(size_t numElements0, void* streamPtr) {
  if (fewer_rounds_kernel(numElements0)) {
    return launch_config_kernel_large(numElements0, streamPtr);
  }
  (void)numElements0;
  (void)streamPtr;
  dim3 block (16, 8, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        cudaGetDevice(&device);
        CHECK_ERR;
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
        CHECK_ERR;
        cudaFuncSetAttribute(kernel_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 2176 * sizeof(float));
        CHECK_ERR;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel, block.x * block.y * block.z, 2176 * sizeof(float));
        CHECK_ERR;
        if (blocksPerSM > 0) {
          gridsize = smCount * blocksPerSM;
        }
        else {
          gridsize = smCount;
        }
      }
  tensorforge::LaunchConfig config{};
  config.grid[0] = std::min(gridsize, (numElements0 + 8 - 1) / 8);
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 16;
  ... 2 more like it
  config.sharedMemBytes = 2176 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel(
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0,
    void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel(numElements0, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  cudaStream_t stream = (streamPtr != nullptr) ? static_cast<cudaStream_t>(streamPtr) : 0;
  const unsigned * flags0Arg = (const unsigned *)flags0;
  if (fewer_rounds_kernel(numElements0)) {
    static bool shmemsizeset = false;
        if (!shmemsizeset) {
          cudaFuncSetAttribute(kernel_kernel_large, cudaFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes);
          CHECK_ERR;
          shmemsizeset = true;
        }
    kernel_kernel_large<<<grid,block,config.sharedMemBytes,stream>>>(m0, m0_extraOffset, m1, m2, m2_extraOffset, numElements0, flags0Arg);
    CHECK_ERR;
    return;
  }
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        cudaFuncSetAttribute(kernel_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes);
        CHECK_ERR;
        shmemsizeset = true;
      }
  kernel_kernel<<<grid,block,config.sharedMemBytes,stream>>>(m0, m0_extraOffset, m1, m2, m2_extraOffset, numElements0, flags0Arg);
  CHECK_ERR;
}

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     float * m0,
     size_t m0_extraOffset,
     const float * m1,
     const float * m2,
     size_t m2_extraOffset,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: multi_element=off
    // ceiling_dispatch: where the device needs fewer rounds of it than of this function, kernel_kernel_large, the same body in at most 96 registers a thread, 5 blocks an SM -- where that spills no more than 64 B a thread on top of this one
    // launch: 16 lanes x 8 per block = block 16x8x1, 8704 B shared, occupancy grid
    // operands:
    //   m0 16×16(16×16) {0..16}×{0..16} strided
    //   m1 16×16(16×16) {0..16}×{0..16} none
    //   m2 16×16(16×16) {0..16}×{0..16} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[272 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        int32_t a = threadIdx.x + (i * 16);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m2[a], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 256 + 0 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r0[16]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 16), (0, 16)] [(0, 16)]
          float ir0[16]{};
          int32_t lead = threadIdx.x % 16;
          float data = glb_m1[lead];
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
          float data = s0[0];
          ... 15 more like it
          float data = glb_m1[(lead + 16)];
          ... 13 more like these 3 lines
          float data = s0[14];
          float data = s0[30];
          float p = (data * data ... 15 terms);
          ... 14 more like these 2 lines
          float data = glb_m1[(lead + 240)];
          float data = s0[15];
          ir0[0] = (data * data ... 16 terms);
          float data = s0[31];
          ir0[1] = (p + (data * data));
          ... 14 more like these 2 lines
          // r0 = ir0
          // glb_m0 = store{r>g}(r0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = ir0[i1];
              glb_m0[(lead + (i1 * 16))] = data;
            }
          }
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        }
        else {
          __pipeline_wait_prior(0);
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        #pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          int32_t a = threadIdx.x + (i * 16);
          __pipeline_memcpy_async(&s0[a], &wrap_glb_m2[a], 4);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}
__global__ void
__launch_bounds__(128, 5)
 kernel_kernel_large(
     float * m0,
     size_t m0_extraOffset,
     const float * m1,
     const float * m2,
     size_t m2_extraOffset,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // the body of the kernel above, in at most 96 registers a thread, for large batches
    ... 81 lines as above

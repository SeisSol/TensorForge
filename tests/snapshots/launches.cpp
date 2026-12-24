// Two products and a barrier of the grid between them: two launches
// barrier_two_gemms_16x16 for cuda sm_86, cooperative_grid=False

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel = {{32, 4, 1}, 32, 32, 1, 4, 4096, false, true, 2};
tensorforge::LaunchConfig launch_config_kernel(size_t numElements0, size_t numElements1, void* streamPtr = nullptr);
void launcher_kernel(
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    size_t m1_extraOffset,
    const float * m2,
    size_t m2_extraOffset,
    float * m3,
    size_t m3_extraOffset,
    const float * m4,
    size_t m4_extraOffset,
    size_t numElements0,
    size_t numElements1,
    unsigned * flags0 = nullptr,
    unsigned * flags1 = nullptr,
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
tensorforge::LaunchConfig launch_config_kernel(size_t numElements0, size_t numElements1, void* streamPtr) {
  (void)numElements0;
  (void)numElements1;
  (void)streamPtr;
  dim3 block (32, 4, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        cudaGetDevice(&device);
        CHECK_ERR;
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
        CHECK_ERR;
        cudaFuncSetAttribute(kernel_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 * sizeof(float));
        CHECK_ERR;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel, block.x * block.y * block.z, 1024 * sizeof(float));
        CHECK_ERR;
        if (blocksPerSM > 0) {
          gridsize = smCount * blocksPerSM;
        }
        else {
          gridsize = smCount;
        }
      }
  tensorforge::LaunchConfig config{};
  config.grid[0] = std::min(gridsize, (numElements0 + 4 - 1) / 4);
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 32;
  ... 2 more like it
  config.sharedMemBytes = 1024 * sizeof(float);
  config.cooperative = false;
  return config;
}
tensorforge::LaunchConfig launch_config_kernel_launch1(size_t numElements0, size_t numElements1, void* streamPtr) {
  (void)numElements0;
  (void)numElements1;
  (void)streamPtr;
  dim3 block (32, 4, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        cudaGetDevice(&device);
        CHECK_ERR;
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
        CHECK_ERR;
        cudaFuncSetAttribute(kernel_kernel_launch1, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 * sizeof(float));
        CHECK_ERR;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_launch1, block.x * block.y * block.z, 1024 * sizeof(float));
        CHECK_ERR;
        if (blocksPerSM > 0) {
          gridsize = smCount * blocksPerSM;
        }
        else {
          gridsize = smCount;
        }
      }
  tensorforge::LaunchConfig config{};
  config.grid[0] = std::min(gridsize, (numElements1 + 4 - 1) / 4);
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 32;
  ... 2 more like it
  config.sharedMemBytes = 1024 * sizeof(float);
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
    float * m3,
    size_t m3_extraOffset,
    const float * m4,
    size_t m4_extraOffset,
    size_t numElements0,
    size_t numElements1,
    unsigned * flags0,
    unsigned * flags1,
    void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel(numElements0, numElements1, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        cudaFuncSetAttribute(kernel_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes);
        CHECK_ERR;
        shmemsizeset = true;
      }
  cudaStream_t stream = (streamPtr != nullptr) ? static_cast<cudaStream_t>(streamPtr) : 0;
  const unsigned * flags0Arg = (const unsigned *)flags0;
  const unsigned * flags1Arg = (const unsigned *)flags1;
  kernel_kernel<<<grid,block,config.sharedMemBytes,stream>>>(m0, m0_extraOffset, m1, m1_extraOffset, m2, m2_extraOffset, m3, m3_extraOffset, m4, m4_extraOffset, numElements0, numElements1, flags0Arg, flags1Arg);
  CHECK_ERR;
  {
    const tensorforge::LaunchConfig config1 = launch_config_kernel_launch1(numElements0, numElements1, streamPtr);
    dim3 block1 (config1.block[0], config1.block[1], config1.block[2]);
    dim3 grid1 (config1.grid[0], config1.grid[1], config1.grid[2]);
    static bool shmemsizeset = false;
        if (!shmemsizeset) {
          cudaFuncSetAttribute(
              kernel_kernel_launch1,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              config1.sharedMemBytes);
          CHECK_ERR;
          shmemsizeset = true;
        }
    kernel_kernel_launch1<<<grid1,block1,config1.sharedMemBytes,stream>>>(m0, m0_extraOffset, m1, m1_extraOffset, m2, m2_extraOffset, m3, m3_extraOffset, m4, m4_extraOffset, numElements0, numElements1, flags0Arg, flags1Arg);
    CHECK_ERR;
  }
}

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     float * m0,
     size_t m0_extraOffset,
     const float * m1,
     size_t m1_extraOffset,
     const float * m2,
     size_t m2_extraOffset,
     float * m3,
     size_t m3_extraOffset,
     const float * m4,
     size_t m4_extraOffset,
     size_t numElements0,
     size_t numElements1,
     const unsigned * __restrict__ flags0,
     const unsigned * __restrict__ flags1) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 32 lanes x 4 per block = block 32x4x1, 4096 B shared, occupancy grid
    // launches: 2, cut at the grid barriers, one after the other on the stream: sections 0 | 1
    // operands:
    //   m0 16×16(16×16) {0..16}×{0..16} strided
    //   m1 16×16(16×16) {0..16}×{0..16} strided
    //   m2 16×16(16×16) {0..16}×{0..16} strided
    //   m3 16×16(16×16) {0..16}×{0..16} strided
    //   m4 16×16(16×16) {0..16}×{0..16} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    //   barrier
    //   m3[i,j] = m0[i,k] × m4[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[256 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float * __restrict__ s0 = &localShrMem0[0];
      float r0[16]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m1 = &m1[batchId1 * 256 + 0 + m1_extraOffset];
      int32_t lead = threadIdx.x % 32;
      bool g = lead < 16;
      // r0 = load{g>r}(peel_glb_m1);
      if (g) {
        #pragma unroll
        for (int32_t i1 = 0; i1 < 16; ++i1) {
          float data = __ldcg(&peel_glb_m1[(lead + (i1 * 16))]);
          r0[i1] = data;
        }
      }
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        int32_t a = threadIdx.x + (i * 32);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m2[a], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m1 = &m1[batchId1 * 256 + 0 + m1_extraOffset];
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 256 + 0 + m0_extraOffset];
          float *const __restrict__ glb_m3 = &m3[batchId0 * 256 + 0 + m3_extraOffset];
          const float *const __restrict__ glb_m4 = &m4[batchId0 * 256 + 0 + m4_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r1[16]{};
          // ir1 = +(r0 * s0)
          // [(0, 16), (0, 16)] [(0, 16)]
          float ir1[16]{};
          float data = r0[0];
          __syncwarp();
          float data = s0[0];
          ... 15 more like it
          float data = r0[1];
          ... 13 more like these 3 lines
          float data = s0[14];
          float p = (data * data ... 15 terms);
          ... 15 more like these 2 lines
          float data = r0[15];
          // r0 = load{g>r}(wrap_glb_m1);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = __ldcg(&wrap_glb_m1[(lead + (i1 * 16))]);
              r0[i1] = data;
            }
          }
          float data = s0[15];
          ir1[0] = (p + (data * data));
          ... 15 more like these 2 lines
          // r1 = ir1
          // glb_m0 = store{r>g}(r1);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = ir1[i1];
              glb_m0[(lead + (i1 * 16))] = data;
            }
          }
          __syncwarp();
        }
        else {
          __pipeline_wait_prior(0);
          // r0 = load{g>r}(wrap_glb_m1);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = __ldcg(&wrap_glb_m1[(lead + (i1 * 16))]);
              r0[i1] = data;
            }
          }
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          int32_t a = threadIdx.x + (i * 32);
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
__launch_bounds__(128, 1)
 kernel_kernel_launch1(
     float * m0,
     size_t m0_extraOffset,
     const float * m1,
     size_t m1_extraOffset,
     const float * m2,
     size_t m2_extraOffset,
     float * m3,
     size_t m3_extraOffset,
     const float * m4,
     size_t m4_extraOffset,
     size_t numElements0,
     size_t numElements1,
     const unsigned * __restrict__ flags0,
     const unsigned * __restrict__ flags1) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // launch 1 of 2, after a grid barrier: section 1 of the kernel above
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[256 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements1) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float * __restrict__ s0 = &localShrMem0[0];
      float r0[16]{};
      const uint32_t flagWordFirst = flags1 == nullptr ? 1 : flags1[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags1 == nullptr ? 1 : flags1[((flagSecondAhead < numElements1) ? flagSecondAhead : batchId1)];
      float *const __restrict__ peel_glb_m0 = &m0[batchId1 * 256 + 0 + m0_extraOffset];
      int32_t lead = threadIdx.x % 32;
      bool g = lead < 16;
      // r0 = load{g>r}(peel_glb_m0);
      if (g) {
        #pragma unroll
        for (int32_t i1 = 0; i1 < 16; ++i1) {
          float data = __ldcg(&peel_glb_m0[(lead + (i1 * 16))]);
          r0[i1] = data;
        }
      }
      const float *const __restrict__ peel_glb_m4 = &m4[batchId1 * 256 + 0 + m4_extraOffset];
      // s0 = load{g>s}(peel_glb_m4[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        int32_t a = threadIdx.x + (i * 32);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m4[a], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements1; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements1) ? ahead1 : batchId0;
        float *const __restrict__ wrap_glb_m0 = &m0[batchId1 * 256 + 0 + m0_extraOffset];
        const float *const __restrict__ wrap_glb_m4 = &m4[batchId1 * 256 + 0 + m4_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags1 == nullptr ? 1 : flags1[((flagAheadAhead < numElements1) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          const float *const __restrict__ glb_m1 = &m1[batchId0 * 256 + 0 + m1_extraOffset];
          const float *const __restrict__ glb_m2 = &m2[batchId0 * 256 + 0 + m2_extraOffset];
          float *const __restrict__ glb_m3 = &m3[batchId0 * 256 + 0 + m3_extraOffset];
          // wait(s0 = load{g>s}(glb_m4[0, 1]));
          __pipeline_wait_prior(0);
          float r1[16]{};
          // ir1 = +(r0 * s0)
          // [(0, 16), (0, 16)] [(0, 16)]
          float ir1[16]{};
          float data = r0[0];
          __syncwarp();
          float data = s0[0];
          ... 15 more like it
          float data = r0[1];
          ... 13 more like these 3 lines
          float data = s0[14];
          float p = (data * data ... 15 terms);
          ... 15 more like these 2 lines
          float data = r0[15];
          // r0 = load{g>r}(wrap_glb_m0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = __ldcg(&wrap_glb_m0[(lead + (i1 * 16))]);
              r0[i1] = data;
            }
          }
          float data = s0[15];
          ir1[0] = (p + (data * data));
          ... 15 more like these 2 lines
          // r1 = ir1
          // glb_m3 = store{r>g}(r1);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = ir1[i1];
              glb_m3[(lead + (i1 * 16))] = data;
            }
          }
          __syncwarp();
        }
        else {
          __pipeline_wait_prior(0);
          // r0 = load{g>r}(wrap_glb_m0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = __ldcg(&wrap_glb_m0[(lead + (i1 * 16))]);
              r0[i1] = data;
            }
          }
        }
        // s0 = load{g>s}(wrap_glb_m4[0, 1])
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          int32_t a = threadIdx.x + (i * 32);
          __pipeline_memcpy_async(&s0[a], &wrap_glb_m4[a], 4);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

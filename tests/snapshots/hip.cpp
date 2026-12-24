// A product on AMD's matrix cores
// gemm_square_16 for hip gfx90a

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel = {{16, 16, 1}, 16, 16, 1, 16, 1024, false, true, 1};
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
  dim3 block (16, 16, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        CHECK_RES(hipGetDevice(&device));
        CHECK_RES(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
        CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel, block.x * block.y * block.z, 256 * sizeof(float)));
        CHECK_ERR;
        int gfxMajor = 0;
        CHECK_RES(hipDeviceGetAttribute(&gfxMajor, hipDeviceAttributeComputeCapabilityMajor, device));
        if (gfxMajor >= 10 && (256 * sizeof(float)) > 0) {
          int ldsPerMP = 0, blocksNoLds = 0;
          CHECK_RES(hipDeviceGetAttribute(&ldsPerMP, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, device));
          CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocksNoLds,
              kernel_kernel,
              block.x * block.y * block.z,
              0));
          const int blocksByLds = static_cast<int>((2 * static_cast<std::size_t>(ldsPerMP)) / (256 * sizeof(float)));
          blocksPerSM = std::max(blocksPerSM, std::min(blocksNoLds, blocksByLds));
        }
        if (blocksPerSM > 0) {
          gridsize = smCount * blocksPerSM;
        }
        else {
          gridsize = smCount;
        }
      }
  tensorforge::LaunchConfig config{};
  config.grid[0] = std::min(gridsize, (numElements0 + 16 - 1) / 16);
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 16;
  ... 2 more like it
  config.sharedMemBytes = 256 * sizeof(float);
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
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        CHECK_RES(hipFuncSetAttribute(reinterpret_cast<const void*>(&kernel_kernel), hipFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes));
        CHECK_ERR;
        shmemsizeset = true;
      }
  hipStream_t stream = (streamPtr != nullptr) ? static_cast<hipStream_t>(streamPtr) : 0;
  tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0Arg = (tensorforge::SpacePtr<float, tensorforge::GlobalMemspace>)m0;
  tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m1Arg = (tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace>)m1;
  tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2Arg = (tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace>)m2;
  tensorforge::SpacePtr<const unsigned, tensorforge::GlobalMemspace> flags0Arg = (tensorforge::SpacePtr<const unsigned, tensorforge::GlobalMemspace>)flags0;
  hipLaunchKernelGGL(
      kernel_kernel,
      grid,
      block,
      config.sharedMemBytes,
      stream,
      m0Arg,
      m0_extraOffset,
      m1Arg,
      m1_extraOffset,
      m2Arg,
      m2_extraOffset,
      numElements0,
      flags0Arg);
  CHECK_ERR;
}

__global__ void
__launch_bounds__(256)
 kernel_kernel(
     tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0,
     size_t m0_extraOffset,
     tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m1,
     size_t m1_extraOffset,
     tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2,
     size_t m2_extraOffset,
     size_t numElements0,
     tensorforge::SpacePtrRestrict<const unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 16 lanes x 16 per block = block 16x16x1, 1024 B shared, occupancy grid
    // operands:
    //   m0 16×16(16×16) {0..16}×{0..16} strided
    //   m1 16×16(16×16) {0..16}×{0..16} strided
    //   m2 16×16(16×16) {0..16}×{0..16} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 0];
      size_t batchIdLane0 = threadIdx.y % 4;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) : 0u;
      int32_t lead = threadIdx.x % 16;
      float r0[16]{};
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[(peel_batchIdActive0 ? row : batchIdGroup0First) * 256 + 0 + m1_extraOffset];
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t i0 = 0; i0 < 1; ++i0) {
        int32_t lead = lead + (i0 * 16);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 16; ++i1) {
          float data = __builtin_nontemporal_load(&peel_glb_m1[(lead + (i1 * 16))]);
          r0[(i0 + i1)] = data;
        }
      }
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[(wrap_batchIdActive0 ? row : groupNext) * 256 + 0 + m1_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[batchId0 * 256 + 0 + m0_extraOffset];
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[batchId0 * 256 + 0 + m2_extraOffset];
        float r1[16]{};
        // r1 = load{g>r}(glb_m2);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          int32_t lead = lead + (i0 * 16);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data = __builtin_nontemporal_load(&glb_m2[(lead + (i1 * 16))]);
            r1[(i0 + i1)] = data;
          }
        }
        float r2[16]{};
        // ir2 = +(r0 * r1)
        // [(0, 16), (0, 16)] [(0, 16)]
        float ir2[16]{};
        float data = r1[0];
        ... 15 more like it
        tensorforge::transpose16x16b32(data, data, ... 13 more, data);
        tensorforge::VectorT<float, 16> acc{};
        float data = r0[0];
        ... 15 more like it
        // r0 = load{g>r}(wrap_glb_m1);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          int32_t lead = lead + (i0 * 16);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data = __builtin_nontemporal_load(&wrap_glb_m1[(lead + (i1 * 16))]);
            r0[(i0 + i1)] = data;
          }
        }
        tensorforge::VectorT<float, 16> acc = __builtin_amdgcn_mfma_f32_16x16x1f32(data, data, acc, 0, 0, 0);
        ... 15 more like it
        float el = acc[0];
        float el = acc[4];
        float sw = tensorforge::swap<32>(el);
        ... 1 more like these 3 lines
        ir2[0] = (tensorforge::dppUpdate<228, 8, 15, false>((tensorforge::swap<64>(sw)), (tensorforge::dppUpdate<228, 4, 15, false>((tensorforge::swap<64>(el)), (tensorforge::dppUpdate<228, 2, 15, false>(sw, (tensorforge::dppUpdate<228, 1, 15, false>(el, el))))))));
        ... 3 more like these 5 lines
        float sw = tensorforge::swap<32>(el);
        float sw = tensorforge::swap<32>(el);
        ir2[4] = (tensorforge::dppUpdate<228, 8, 15, false>((tensorforge::swap<64>(el)), (tensorforge::dppUpdate<228, 4, 15, false>((tensorforge::swap<64>(sw)), (tensorforge::dppUpdate<228, 2, 15, false>(el, (tensorforge::dppUpdate<228, 1, 15, false>(sw, sw))))))));
        ... 3 more like these 3 lines
        float sw = tensorforge::swap<64>(el);
        ir2[8] = (tensorforge::dppUpdate<228, 8, 15, false>(sw, (tensorforge::dppUpdate<228, 4, 15, false>(el, (tensorforge::dppUpdate<228, 2, 15, false>((tensorforge::swap<64>(sw)), (tensorforge::dppUpdate<228, 1, 15, false>(sw, sw))))))));
        ... 3 more like these 2 lines
        float sw = tensorforge::swap<64>(sw);
        ir2[12] = (tensorforge::dppUpdate<228, 8, 15, false>(el, (tensorforge::dppUpdate<228, 4, 15, false>(sw, (tensorforge::dppUpdate<228, 2, 15, false>((tensorforge::swap<64>(el)), (tensorforge::dppUpdate<228, 1, 15, false>(sw, sw))))))));
        ... 3 more like these 2 lines
        // r2 = ir2
        // glb_m0 = store{r>g}(r2);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data = ir2[i1];
            if (batchIdActive0) {
              glb_m0[((lead + (i0 * 16)) + (i1 * 16))] = data;
            }
          }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      }
    }
  }
}

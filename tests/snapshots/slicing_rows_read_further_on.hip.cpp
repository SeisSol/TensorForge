// === base name ===
kernel_a30cbd537b27b1c3

// === header ===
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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_a30cbd537b27b1c3 = {{32, 8, 1}, 32, 64, 1, 8, 0, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_a30cbd537b27b1c3(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_a30cbd537b27b1c3(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


// === launcher ===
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
tensorforge::LaunchConfig launch_config_kernel_a30cbd537b27b1c3(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  dim3 block (32, 8, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        CHECK_RES(hipGetDevice(&device));
        CHECK_RES(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
        CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_a30cbd537b27b1c3, block.x * block.y * block.z, 0 * sizeof(float)));
        CHECK_ERR;
        int gfxMajor = 0;
        CHECK_RES(hipDeviceGetAttribute(&gfxMajor, hipDeviceAttributeComputeCapabilityMajor, device));
        if (gfxMajor >= 10 && (0 * sizeof(float)) > 0) {
          int ldsPerMP = 0, blocksNoLds = 0;
          CHECK_RES(hipDeviceGetAttribute(&ldsPerMP, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, device));
          CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksNoLds, kernel_kernel_a30cbd537b27b1c3, block.x * block.y * block.z, 0));
          const int blocksByLds = static_cast<int>((2 * static_cast<std::size_t>(ldsPerMP)) / (0 * sizeof(float)));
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
  config.grid[0] = std::min(gridsize, numElements0);
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 32;
  config.block[1] = 8;
  config.block[2] = 1;
  config.sharedMemBytes = 0 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_a30cbd537b27b1c3(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_a30cbd537b27b1c3(numElements0, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        CHECK_RES(hipFuncSetAttribute(reinterpret_cast<const void*>(&kernel_kernel_a30cbd537b27b1c3), hipFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes));
        CHECK_ERR;
        shmemsizeset = true;
      }
      
  hipStream_t stream = (streamPtr != nullptr) ? static_cast<hipStream_t>(streamPtr) : 0;
  float *const * m0Arg = (float *const *)m0;
  const float *const * m1Arg = (const float *const *)m1;
  const float *const * m2Arg = (const float *const *)m2;
  float *const * m3Arg = (float *const *)m3;
  const float *const * m4Arg = (const float *const *)m4;
  tensorforge::SpacePtr<const unsigned, tensorforge::GlobalMemspace> flags0Arg = (tensorforge::SpacePtr<const unsigned, tensorforge::GlobalMemspace>)flags0;
  hipLaunchKernelGGL(kernel_kernel_a30cbd537b27b1c3, grid, block, config.sharedMemBytes, stream, m0Arg, m0_extraOffset, m1Arg, m1_extraOffset, m2Arg, m2_extraOffset, m3Arg, m3_extraOffset, m4Arg, m4_extraOffset, numElements0, flags0Arg);
  CHECK_ERR;
}


// === kernel ===
__global__ void 
__launch_bounds__(256)
 kernel_kernel_a30cbd537b27b1c3(float *const * __restrict__ m0, size_t m0_extraOffset, const float *const * __restrict__ m1, size_t m1_extraOffset, const float *const * __restrict__ m2, size_t m2_extraOffset, float *const * __restrict__ m3, size_t m3_extraOffset, const float *const * __restrict__ m4, size_t m4_extraOffset, size_t numElements0, tensorforge::SpacePtrRestrict<const unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // generated with TensorForge. Version: 0.0.1
    // options: default
    // launch: 32 lanes (64 active) x 8 per block = block 32x8x1, 0 B shared, occupancy grid
    // operands:
    //   m0 64×9(64×9) {0..64}×{0..9} pointer_based
    //   m1 64×9(64×9) {0..64}×{0..9} pointer_based
    //   m2 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m3 32×9(32×9) {0..32}×{0..9} pointer_based
    //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    //   m3[i,j] = m0[i,k]@{8..40}×{0..9} × m4[k,j]
    // tensorforge-meta: {"fp":"float","launch":{"active_threads":64,"block":[32,8,1],"cooperative":false,"lead_width":1,"mults_per_block":8,"persistent":true,"sections":[{"barrier":false,"mults_per_block":8,"shared_elements":0}],"shared_bytes":0,"shared_elements":0,"threads_per_mult":32},"loops":[],"operands":[{"addressing":"pointer_based","alias":"M","bbox":[[0,0],[64,9]],"name":"m0","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"A","bbox":[[0,0],[64,9]],"name":"m1","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"B","bbox":[[0,0],[9,9]],"name":"m2","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"pointer_based","alias":"C","bbox":[[0,0],[32,9]],"name":"m3","ordered":false,"parts":1,"shape":[32,9],"variant":false},{"addressing":"pointer_based","alias":"E","bbox":[[0,0],[9,9]],"name":"m4","ordered":false,"parts":1,"shape":[9,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m3","offset":[0,0],"shape":[32,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m0","offset":[8,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m4","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
    {
      size_t v3_batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float r0[18]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[v3_batchId1];
      size_t v302_flagSecondAhead = v3_batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((v302_flagSecondAhead < numElements0) ? v302_flagSecondAhead : v3_batchId1)];
      const bool allowed_peel = static_cast<bool>(flagWordFirst);
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[v3_batchId1][0 + m1_extraOffset];
      int32_t v312_lead = threadIdx.x % 32;
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t v325_i0 = 0; v325_i0 < 2; ++v325_i0) {
        int32_t v327_lead = v312_lead + (v325_i0 * 32);
        #pragma unroll
        for (int32_t v328_i1 = 0; v328_i1 < 9; ++v328_i1) {
          float v331_data = allowed_peel ? (__builtin_nontemporal_load(&peel_glb_m1[(v327_lead + (v328_i1 * 64))])) : (0.0f);
          r0[(v325_i0 + (v328_i1 * 2))] = v331_data;
        }
      }
      uint32_t v306_flagWord = flagWordFirst;
      uint32_t v307_flagWordNext = flagWordSecond;
      for (size_t v7_batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); v7_batchId0 < numElements0; v7_batchId0 += (gridDim.x * blockDim.y)) {
        size_t v8_ahead1 = v7_batchId0 + (gridDim.x * blockDim.y);
        size_t v10_batchId1 = (v8_ahead1 < numElements0) ? v8_ahead1 : v7_batchId0;
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[v10_batchId1][0 + m1_extraOffset];
        size_t v345_flagAheadAhead = v10_batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((v345_flagAheadAhead < numElements0) ? v345_flagAheadAhead : v10_batchId1)];
        const bool allowed = static_cast<bool>(v306_flagWord);
        const bool allowed_next = static_cast<bool>(v307_flagWordNext);
        if (allowed) {
          tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[v7_batchId0][0 + m0_extraOffset];
          tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[v7_batchId0][0 + m2_extraOffset];
          tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m3 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m3[v7_batchId0][0 + m3_extraOffset];
          tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m4 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m4[v7_batchId0][0 + m4_extraOffset];
          float r1[9]{};
          // r1 = load{g>r}(glb_m2);
          bool v39_g = v312_lead < 9;
          #pragma unroll
          for (int32_t v34_i1 = 0; v34_i1 < 9; ++v34_i1) {
            float v40_data = v39_g ? (__builtin_nontemporal_load(&glb_m2[(v312_lead + (v34_i1 * 9))])) : (0.0f);
            r1[v34_i1] = v40_data;
          }
          float r2[18]{};
          // ir2 = +(r0 * r1)
          // [(0, 64), (0, 9)] [(0, 9)]
          float ir2[18]{};
          float v44_data = r1[0];
          float v45_data = r1[1];
          float v46_data = r1[2];
          float v47_data = r1[3];
          float v48_tp{};
          float v49_tp{};
          float v50_tp{};
          float v51_tp{};
          tensorforge::transpose4x4b32Fused(v48_tp, v49_tp, v50_tp, v51_tp, v44_data, v45_data, v46_data, v47_data);
          tensorforge::VectorT<float, 4> v52_acc{};
          float v53_data = r0[0];
          float v54_data = r0[2];
          float v55_data = r0[4];
          float v56_data = r0[6];
          tensorforge::VectorT<float, 4> v57_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v48_tp, v53_data, v52_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v58_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v49_tp, v54_data, v57_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v59_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v50_tp, v55_data, v58_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v60_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v51_tp, v56_data, v59_acc, 3, 0, 0);
          float v61_data = r0[8];
          float v62_data = r0[10];
          float v63_data = r0[12];
          float v64_data = r0[14];
          tensorforge::VectorT<float, 4> v65_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v48_tp, v61_data, v60_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v66_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v49_tp, v62_data, v65_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v67_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v50_tp, v63_data, v66_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v68_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v51_tp, v64_data, v67_acc, 3, 1, 0);
          float v69_data = r0[16];
          tensorforge::VectorT<float, 4> v71_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v48_tp, v69_data, v68_acc, 3, 2, 0);
          ir2[0] = (v71_acc[0]);
          ir2[2] = (v71_acc[1]);
          ir2[4] = (v71_acc[2]);
          ir2[6] = (v71_acc[3]);
          tensorforge::VectorT<float, 4> v76_acc{};
          float v77_data = r0[1];
          float v78_data = r0[3];
          float v79_data = r0[5];
          float v80_data = r0[7];
          tensorforge::VectorT<float, 4> v81_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v48_tp, v77_data, v76_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v82_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v49_tp, v78_data, v81_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v83_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v50_tp, v79_data, v82_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v84_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v51_tp, v80_data, v83_acc, 3, 0, 0);
          float v85_data = r0[9];
          float v86_data = r0[11];
          float v87_data = r0[13];
          float v88_data = r0[15];
          tensorforge::VectorT<float, 4> v89_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v48_tp, v85_data, v84_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v90_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v49_tp, v86_data, v89_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v91_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v50_tp, v87_data, v90_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v92_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v51_tp, v88_data, v91_acc, 3, 1, 0);
          float v93_data = r0[17];
          tensorforge::VectorT<float, 4> v95_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v48_tp, v93_data, v92_acc, 3, 2, 0);
          ir2[1] = (v95_acc[0]);
          ir2[3] = (v95_acc[1]);
          ir2[5] = (v95_acc[2]);
          ir2[7] = (v95_acc[3]);
          float v100_data = r1[4];
          float v101_data = r1[5];
          float v102_data = r1[6];
          float v103_data = r1[7];
          float v104_tp{};
          float v105_tp{};
          float v106_tp{};
          float v107_tp{};
          tensorforge::transpose4x4b32Fused(v104_tp, v105_tp, v106_tp, v107_tp, v100_data, v101_data, v102_data, v103_data);
          tensorforge::VectorT<float, 4> v108_acc{};
          tensorforge::VectorT<float, 4> v113_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v104_tp, v53_data, v108_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v114_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v105_tp, v54_data, v113_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v115_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v106_tp, v55_data, v114_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v116_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v107_tp, v56_data, v115_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v121_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v104_tp, v61_data, v116_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v122_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v105_tp, v62_data, v121_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v123_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v106_tp, v63_data, v122_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v124_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v107_tp, v64_data, v123_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v127_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v104_tp, v69_data, v124_acc, 3, 2, 0);
          ir2[8] = (v127_acc[0]);
          ir2[10] = (v127_acc[1]);
          ir2[12] = (v127_acc[2]);
          ir2[14] = (v127_acc[3]);
          tensorforge::VectorT<float, 4> v132_acc{};
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t v334_i0 = 0; v334_i0 < 2; ++v334_i0) {
            int32_t v336_lead = v312_lead + (v334_i0 * 32);
            #pragma unroll
            for (int32_t v337_i1 = 0; v337_i1 < 9; ++v337_i1) {
              float v340_data = allowed_next ? (__builtin_nontemporal_load(&wrap_glb_m1[(v336_lead + (v337_i1 * 64))])) : (0.0f);
              r0[(v334_i0 + (v337_i1 * 2))] = v340_data;
            }
          }
          tensorforge::VectorT<float, 4> v137_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v104_tp, v77_data, v132_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v138_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v105_tp, v78_data, v137_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v139_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v106_tp, v79_data, v138_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v140_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v107_tp, v80_data, v139_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v145_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v104_tp, v85_data, v140_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v146_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v105_tp, v86_data, v145_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v147_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v106_tp, v87_data, v146_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v148_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v107_tp, v88_data, v147_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v151_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v104_tp, v93_data, v148_acc, 3, 2, 0);
          ir2[9] = (v151_acc[0]);
          ir2[11] = (v151_acc[1]);
          ir2[13] = (v151_acc[2]);
          ir2[15] = (v151_acc[3]);
          float v174_acc{};
          float v175_acc{};
          float v176_data = r1[8];
          float v177_bc = tensorforge::broadcast<32, 16, 0>(v176_data);
          asm("s_nop 1\n\t"
          "v_fmac_f32_dpp %0, %2, %3 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %4 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %5 row_newbcast:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %6 row_newbcast:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %7 row_newbcast:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %8 row_newbcast:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %9 row_newbcast:3 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %10 row_newbcast:3 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %11 row_newbcast:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %12 row_newbcast:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %13 row_newbcast:5 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %14 row_newbcast:5 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %15 row_newbcast:6 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %16 row_newbcast:6 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %17 row_newbcast:7 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %18 row_newbcast:7 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %19 row_newbcast:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %20 row_newbcast:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "s_nop 1\n\t"
          : "+&v"(v174_acc), "+&v"(v175_acc)
          : "v"(v177_bc), "v"(v53_data), "v"(v77_data), "v"(v54_data), "v"(v78_data), "v"(v55_data), "v"(v79_data), "v"(v56_data), "v"(v80_data), "v"(v61_data), "v"(v85_data), "v"(v62_data), "v"(v86_data), "v"(v63_data), "v"(v87_data), "v"(v64_data), "v"(v88_data), "v"(v69_data), "v"(v93_data)
          );
          ir2[16] = v174_acc;
          ir2[17] = v175_acc;
          // r2 = ir2
          // glb_m0 = store{r>g}(r2);
          #pragma unroll
          for (int32_t v183_i0 = 0; v183_i0 < 2; ++v183_i0) {
            int32_t v189_lead = v312_lead + (v183_i0 * 32);
            #pragma unroll
            for (int32_t v184_i1 = 0; v184_i1 < 9; ++v184_i1) {
              float v187_data = ir2[(v183_i0 + (v184_i1 * 2))];
              glb_m0[(v189_lead + (v184_i1 * 64))] = v187_data;
            }
          }
          float r3[9]{};
          // r3 = load{g>r}(glb_m0);
          __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
          #pragma unroll
          for (int32_t v193_i0 = 0; v193_i0 < 1; ++v193_i0) {
            int32_t v197_off = (v312_lead + (v193_i0 * 32)) + 8;
            #pragma unroll
            for (int32_t v194_i1 = 0; v194_i1 < 9; ++v194_i1) {
              float v200_data = glb_m0[(v197_off + (v194_i1 * 64))];
              r3[(v193_i0 + v194_i1)] = v200_data;
            }
          }
          float r4[9]{};
          // r4 = load{g>r}(glb_m4);
          #pragma unroll
          for (int32_t v203_i1 = 0; v203_i1 < 9; ++v203_i1) {
            float v209_data = v39_g ? (__builtin_nontemporal_load(&glb_m4[(v312_lead + (v203_i1 * 9))])) : (0.0f);
            r4[v203_i1] = v209_data;
          }
          float r5[9]{};
          // ir5 = +(r3 * r4)
          // [(0, 32), (0, 9)] [(0, 9)]
          float ir5[9]{};
          float v213_data = r4[0];
          float v214_data = r4[1];
          float v215_data = r4[2];
          float v216_data = r4[3];
          float v217_tp{};
          float v218_tp{};
          float v219_tp{};
          float v220_tp{};
          tensorforge::transpose4x4b32Fused(v217_tp, v218_tp, v219_tp, v220_tp, v213_data, v214_data, v215_data, v216_data);
          tensorforge::VectorT<float, 4> v221_acc{};
          float v222_data = r3[0];
          float v223_data = r3[1];
          float v224_data = r3[2];
          float v225_data = r3[3];
          tensorforge::VectorT<float, 4> v226_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v217_tp, v222_data, v221_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v227_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v218_tp, v223_data, v226_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v228_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v219_tp, v224_data, v227_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v229_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v220_tp, v225_data, v228_acc, 3, 0, 0);
          float v230_data = r3[4];
          float v231_data = r3[5];
          float v232_data = r3[6];
          float v233_data = r3[7];
          tensorforge::VectorT<float, 4> v234_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v217_tp, v230_data, v229_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v235_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v218_tp, v231_data, v234_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v236_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v219_tp, v232_data, v235_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v237_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v220_tp, v233_data, v236_acc, 3, 1, 0);
          float v238_data = r3[8];
          tensorforge::VectorT<float, 4> v240_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v217_tp, v238_data, v237_acc, 3, 2, 0);
          ir5[0] = (v240_acc[0]);
          ir5[1] = (v240_acc[1]);
          ir5[2] = (v240_acc[2]);
          ir5[3] = (v240_acc[3]);
          float v245_data = r4[4];
          float v246_data = r4[5];
          float v247_data = r4[6];
          float v248_data = r4[7];
          float v249_tp{};
          float v250_tp{};
          float v251_tp{};
          float v252_tp{};
          tensorforge::transpose4x4b32Fused(v249_tp, v250_tp, v251_tp, v252_tp, v245_data, v246_data, v247_data, v248_data);
          tensorforge::VectorT<float, 4> v253_acc{};
          tensorforge::VectorT<float, 4> v258_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v249_tp, v222_data, v253_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v259_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v250_tp, v223_data, v258_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v260_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v251_tp, v224_data, v259_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v261_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v252_tp, v225_data, v260_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v266_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v249_tp, v230_data, v261_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v267_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v250_tp, v231_data, v266_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v268_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v251_tp, v232_data, v267_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v269_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v252_tp, v233_data, v268_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v272_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v249_tp, v238_data, v269_acc, 3, 2, 0);
          ir5[4] = (v272_acc[0]);
          ir5[5] = (v272_acc[1]);
          ir5[6] = (v272_acc[2]);
          ir5[7] = (v272_acc[3]);
          float v286_acc{};
          float v287_data = r4[8];
          float v288_bc = tensorforge::broadcast<32, 16, 0>(v287_data);
          asm("s_nop 1\n\t"
          "v_fmac_f32_dpp %0, %1, %2 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %3 row_newbcast:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %4 row_newbcast:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %5 row_newbcast:3 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %6 row_newbcast:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %7 row_newbcast:5 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %8 row_newbcast:6 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %9 row_newbcast:7 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %1, %10 row_newbcast:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "s_nop 1\n\t"
          : "+&v"(v286_acc)
          : "v"(v288_bc), "v"(v222_data), "v"(v223_data), "v"(v224_data), "v"(v225_data), "v"(v230_data), "v"(v231_data), "v"(v232_data), "v"(v233_data), "v"(v238_data)
          );
          ir5[8] = v286_acc;
          // r5 = ir5
          // glb_m3 = store{r>g}(r5);
          #pragma unroll
          for (int32_t v293_i0 = 0; v293_i0 < 1; ++v293_i0) {
            int32_t v298_lead = v312_lead + (v293_i0 * 32);
            #pragma unroll
            for (int32_t v294_i1 = 0; v294_i1 < 9; ++v294_i1) {
              float v296_data = ir5[v294_i1];
              glb_m3[(v298_lead + (v294_i1 * 32))] = v296_data;
            }
          }
        }
        else {
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t v316_i0 = 0; v316_i0 < 2; ++v316_i0) {
            int32_t v318_lead = v312_lead + (v316_i0 * 32);
            #pragma unroll
            for (int32_t v319_i1 = 0; v319_i1 < 9; ++v319_i1) {
              float v322_data = allowed_next ? (__builtin_nontemporal_load(&wrap_glb_m1[(v318_lead + (v319_i1 * 64))])) : (0.0f);
              r0[(v316_i0 + (v319_i1 * 2))] = v322_data;
            }
          }
        }
        v306_flagWord = v307_flagWordNext;
        v307_flagWordNext = flagWordAhead;
      }
    }
  }
}


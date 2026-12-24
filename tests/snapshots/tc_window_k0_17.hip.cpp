// === base name ===
kernel_5909b255ccb02cbb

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_5909b255ccb02cbb = {{16, 16, 1}, 16, 16, 1, 16, 2304, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_5909b255ccb02cbb(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_5909b255ccb02cbb(float * m0, size_t m0_extraOffset, const float * m1, const float * m2, size_t m2_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_5909b255ccb02cbb(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  dim3 block (16, 16, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        CHECK_RES(hipGetDevice(&device));
        CHECK_RES(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
        CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_5909b255ccb02cbb, block.x * block.y * block.z, 576 * sizeof(float)));
        CHECK_ERR;
        int gfxMajor = 0;
        CHECK_RES(hipDeviceGetAttribute(&gfxMajor, hipDeviceAttributeComputeCapabilityMajor, device));
        if (gfxMajor >= 10 && (576 * sizeof(float)) > 0) {
          int ldsPerMP = 0, blocksNoLds = 0;
          CHECK_RES(hipDeviceGetAttribute(&ldsPerMP, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, device));
          CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksNoLds, kernel_kernel_5909b255ccb02cbb, block.x * block.y * block.z, 0));
          const int blocksByLds = static_cast<int>((2 * static_cast<std::size_t>(ldsPerMP)) / (576 * sizeof(float)));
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
  config.block[0] = 16;
  config.block[1] = 16;
  config.block[2] = 1;
  config.sharedMemBytes = 576 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_5909b255ccb02cbb(float * m0, size_t m0_extraOffset, const float * m1, const float * m2, size_t m2_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_5909b255ccb02cbb(numElements0, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        CHECK_RES(hipFuncSetAttribute(reinterpret_cast<const void*>(&kernel_kernel_5909b255ccb02cbb), hipFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes));
        CHECK_ERR;
        shmemsizeset = true;
      }
      
  hipStream_t stream = (streamPtr != nullptr) ? static_cast<hipStream_t>(streamPtr) : 0;
  tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0Arg = (tensorforge::SpacePtr<float, tensorforge::GlobalMemspace>)m0;
  tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m1Arg = (tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace>)m1;
  tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2Arg = (tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace>)m2;
  tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace> flags0Arg = (tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace>)flags0;
  hipLaunchKernelGGL(kernel_kernel_5909b255ccb02cbb, grid, block, config.sharedMemBytes, stream, m0Arg, m0_extraOffset, m1Arg, m2Arg, m2_extraOffset, numElements0, flags0Arg);
  CHECK_ERR;
}


// === kernel ===
__global__ void 
__launch_bounds__(256)
 kernel_kernel_5909b255ccb02cbb(tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0, size_t m0_extraOffset, tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m1, tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2, size_t m2_extraOffset, size_t numElements0, tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // generated with TensorForge. Version: 0.0.1
    // options: default
    // launch: 16 lanes x 16 per block = block 16x16x1, 2304 B shared, occupancy grid
    // operands:
    //   m0 16×9(16×9) {0..16}×{0..9} strided
    //   m1 16×20(16×17) {0..16}×{0..17} none
    //   m2 20×9(17×9) {0..17}×{0..9} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    // tensorforge-meta: {"fp":"float","launch":{"active_threads":16,"block":[16,16,1],"cooperative":false,"lead_width":1,"mults_per_block":16,"persistent":true,"sections":[{"barrier":false,"mults_per_block":16,"shared_elements":576}],"shared_bytes":2304,"shared_elements":576,"threads_per_mult":16},"loops":[],"operands":[{"addressing":"strided","alias":"C","bbox":[[0,0],[16,9]],"name":"m0","ordered":false,"parts":1,"shape":[16,9],"variant":false},{"addressing":"none","alias":"A","bbox":[[0,0],[16,17]],"name":"m1","ordered":false,"parts":1,"shape":[16,20],"variant":false},{"addressing":"strided","alias":"B","bbox":[[0,0],[17,9]],"name":"m2","ordered":false,"parts":1,"shape":[20,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[16,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[16,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,0],[16,17]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[16,20]},{"addressing":"strided","bbox":[[0,0],[17,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[20,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 320];
      tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace> const ptr_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace>)&m1[0];
      float * __restrict__ glb_m1 = &totalShrMem[0];
      // glb_m1 = load{g>s}(ptr_glb_m1[0, 1])
      float v9_ld = __builtin_nontemporal_load(&ptr_glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0]);
      glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0] = v9_ld;
      if ((threadIdx.x + threadIdx.y * blockDim.x) < 16) {
        float v10_ld = __builtin_nontemporal_load(&ptr_glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 256]);
        glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 256] = v10_ld;
      }
      __syncthreads();
      size_t v12_batchIdLane0 = threadIdx.y % 4;
      size_t v15_batchIdGroup0First = ((threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) : 0u;
      int32_t v31_lead = threadIdx.x % 16;
      int32_t v43_lead = v31_lead + 16_i32;
      bool v46_g = v31_lead < 1;
      int32_t v72_a = v31_lead + ((threadIdx.y % 4) * 16);
      int32_t v79_a = v72_a + 64;
      int32_t v85_a = v72_a + 128;
      int32_t v91_a = v72_a + 192;
      int32_t v97_a = v31_lead + 256;
      int32_t v161_a = v31_lead + 16;
      int32_t v163_a = v31_lead + 32;
      int32_t v165_a = v31_lead + 48;
      int32_t v167_a = v31_lead + 64;
      int32_t v169_a = v31_lead + 80;
      int32_t v171_a = v31_lead + 96;
      int32_t v173_a = v31_lead + 112;
      int32_t v175_a = v31_lead + 128;
      int32_t v177_a = v31_lead + 144;
      int32_t v179_a = v31_lead + 160;
      int32_t v181_a = v31_lead + 176;
      int32_t v183_a = v31_lead + 192;
      int32_t v185_a = v31_lead + 208;
      int32_t v187_a = v31_lead + 224;
      int32_t v189_a = v31_lead + 240;
      float r0[18]{};
      size_t v207_row = v15_batchIdGroup0First + v12_batchIdLane0;
      const bool peel_batchIdActive0 = v207_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v207_row]));
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[(peel_batchIdActive0 ? v207_row : v15_batchIdGroup0First) * 153 + 0 + m2_extraOffset];
      // r0 = load{g>r}(peel_glb_m2);
      #pragma unroll
      for (int32_t v215_i0 = 0; v215_i0 < 1; ++v215_i0) {
        int32_t v217_lead = v31_lead + (v215_i0 * 16);
        #pragma unroll
        for (int32_t v218_i1 = 0; v218_i1 < 9; ++v218_i1) {
          float v221_data = __builtin_nontemporal_load(&peel_glb_m2[(v217_lead + (v218_i1 * 17))]);
          r0[(v215_i0 + (v218_i1 * 2))] = v221_data;
        }
      }
      #pragma unroll
      for (int32_t v224_i1 = 0; v224_i1 < 9; ++v224_i1) {
        float v227_data = v46_g ? (__builtin_nontemporal_load(&peel_glb_m2[(v43_lead + (v224_i1 * 17))])) : (0.0f);
        r0[(1 + (v224_i1 * 2))] = v227_data;
      }
      for (size_t v16_batchIdGroup0 = (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x); v16_batchIdGroup0 < numElements0; v16_batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t v204_groupNextAhead = v16_batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t v206_groupNext = (v204_groupNextAhead < numElements0) ? v204_groupNextAhead : v16_batchIdGroup0;
        size_t v211_row = v206_groupNext + v12_batchIdLane0;
        const bool wrap_batchIdActive0 = v211_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v211_row]));
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[(wrap_batchIdActive0 ? v211_row : v206_groupNext) * 153 + 0 + m2_extraOffset];
        size_t v17_row = v16_batchIdGroup0 + v12_batchIdLane0;
        const bool batchIdActive0 = v17_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v17_row]));
        size_t v19_batchId0 = batchIdActive0 ? v17_row : v16_batchIdGroup0;
        size_t v20_ahead1 = v19_batchId0 + (gridDim.x * blockDim.y);
        size_t v22_batchId1 = (v20_ahead1 < numElements0) ? v20_ahead1 : v19_batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[v19_batchId0 * 144 + 0 + m0_extraOffset];
        float r1[9]{};
        // r1 = +(glb_m1 * r0) + None
        // [(0, 16), (0, 9)] [(0, 17)]
        float v51_data = r0[0];
        float v52_data = r0[2];
        float v53_data = r0[4];
        float v54_data = r0[6];
        float v55_tp{};
        float v56_tp{};
        float v57_tp{};
        float v58_tp{};
        tensorforge::transpose4x4b32(v55_tp, v56_tp, v57_tp, v58_tp, v51_data, v52_data, v53_data, v54_data);
        float v59_data = r0[1];
        float v60_data = r0[3];
        float v61_data = r0[5];
        float v62_data = r0[7];
        float v63_tp{};
        float v64_tp{};
        float v65_tp{};
        float v66_tp{};
        tensorforge::transpose4x4b32(v63_tp, v64_tp, v65_tp, v66_tp, v59_data, v60_data, v61_data, v62_data);
        tensorforge::VectorT<float, 4> v67_acc{};
        float v74_data = glb_m1[v72_a];
        tensorforge::VectorT<float, 4> v75_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v55_tp, v74_data, v67_acc, 2, 0, 4);
        tensorforge::VectorT<float, 4> v76_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v74_data, v75_acc, 2, 0, 5);
        tensorforge::VectorT<float, 4> v77_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v74_data, v76_acc, 2, 0, 6);
        tensorforge::VectorT<float, 4> v78_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v74_data, v77_acc, 2, 0, 7);
        float v80_data = glb_m1[v79_a];
        tensorforge::VectorT<float, 4> v81_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v55_tp, v80_data, v78_acc, 2, 1, 4);
        tensorforge::VectorT<float, 4> v82_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v80_data, v81_acc, 2, 1, 5);
        tensorforge::VectorT<float, 4> v83_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v80_data, v82_acc, 2, 1, 6);
        tensorforge::VectorT<float, 4> v84_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v80_data, v83_acc, 2, 1, 7);
        float v86_data = glb_m1[v85_a];
        tensorforge::VectorT<float, 4> v87_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v55_tp, v86_data, v84_acc, 2, 2, 4);
        tensorforge::VectorT<float, 4> v88_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v86_data, v87_acc, 2, 2, 5);
        tensorforge::VectorT<float, 4> v89_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v86_data, v88_acc, 2, 2, 6);
        tensorforge::VectorT<float, 4> v90_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v86_data, v89_acc, 2, 2, 7);
        float v92_data = glb_m1[v91_a];
        tensorforge::VectorT<float, 4> v93_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v55_tp, v92_data, v90_acc, 2, 3, 4);
        tensorforge::VectorT<float, 4> v94_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v92_data, v93_acc, 2, 3, 5);
        tensorforge::VectorT<float, 4> v95_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v92_data, v94_acc, 2, 3, 6);
        tensorforge::VectorT<float, 4> v96_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v92_data, v95_acc, 2, 3, 7);
        float v98_data = glb_m1[v97_a];
        tensorforge::VectorT<float, 4> v99_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v98_data, v96_acc, 2, 0, 0);
        r1[0] = (v99_acc[0]);
        r1[1] = (v99_acc[1]);
        r1[2] = (v99_acc[2]);
        r1[3] = (v99_acc[3]);
        float v104_data = r0[8];
        float v105_data = r0[10];
        float v106_data = r0[12];
        float v107_data = r0[14];
        float v108_tp{};
        float v109_tp{};
        float v110_tp{};
        float v111_tp{};
        tensorforge::transpose4x4b32(v108_tp, v109_tp, v110_tp, v111_tp, v104_data, v105_data, v106_data, v107_data);
        float v112_data = r0[9];
        float v113_data = r0[11];
        float v114_data = r0[13];
        float v115_data = r0[15];
        float v116_tp{};
        float v117_tp{};
        float v118_tp{};
        float v119_tp{};
        tensorforge::transpose4x4b32(v116_tp, v117_tp, v118_tp, v119_tp, v112_data, v113_data, v114_data, v115_data);
        tensorforge::VectorT<float, 4> v120_acc{};
        float v127_data = glb_m1[v72_a];
        tensorforge::VectorT<float, 4> v128_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v108_tp, v127_data, v120_acc, 2, 0, 4);
        tensorforge::VectorT<float, 4> v129_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v127_data, v128_acc, 2, 0, 5);
        tensorforge::VectorT<float, 4> v130_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v127_data, v129_acc, 2, 0, 6);
        tensorforge::VectorT<float, 4> v131_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v127_data, v130_acc, 2, 0, 7);
        float v133_data = glb_m1[v79_a];
        tensorforge::VectorT<float, 4> v134_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v108_tp, v133_data, v131_acc, 2, 1, 4);
        tensorforge::VectorT<float, 4> v135_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v133_data, v134_acc, 2, 1, 5);
        tensorforge::VectorT<float, 4> v136_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v133_data, v135_acc, 2, 1, 6);
        tensorforge::VectorT<float, 4> v137_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v133_data, v136_acc, 2, 1, 7);
        float v139_data = glb_m1[v85_a];
        tensorforge::VectorT<float, 4> v140_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v108_tp, v139_data, v137_acc, 2, 2, 4);
        tensorforge::VectorT<float, 4> v141_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v139_data, v140_acc, 2, 2, 5);
        tensorforge::VectorT<float, 4> v142_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v139_data, v141_acc, 2, 2, 6);
        tensorforge::VectorT<float, 4> v143_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v139_data, v142_acc, 2, 2, 7);
        float v145_data = glb_m1[v91_a];
        tensorforge::VectorT<float, 4> v146_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v108_tp, v145_data, v143_acc, 2, 3, 4);
        tensorforge::VectorT<float, 4> v147_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v145_data, v146_acc, 2, 3, 5);
        tensorforge::VectorT<float, 4> v148_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v145_data, v147_acc, 2, 3, 6);
        tensorforge::VectorT<float, 4> v149_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v145_data, v148_acc, 2, 3, 7);
        tensorforge::VectorT<float, 4> v152_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v116_tp, v98_data, v149_acc, 2, 0, 0);
        r1[4] = (v152_acc[0]);
        r1[5] = (v152_acc[1]);
        r1[6] = (v152_acc[2]);
        r1[7] = (v152_acc[3]);
        float v160_data = glb_m1[v31_lead];
        float v162_data = glb_m1[v161_a];
        float v164_data = glb_m1[v163_a];
        float v166_data = glb_m1[v165_a];
        float v168_data = glb_m1[v167_a];
        float v170_data = glb_m1[v169_a];
        float v172_data = glb_m1[v171_a];
        float v174_data = glb_m1[v173_a];
        float v176_data = glb_m1[v175_a];
        float v178_data = glb_m1[v177_a];
        float v180_data = glb_m1[v179_a];
        float v182_data = glb_m1[v181_a];
        float v184_data = glb_m1[v183_a];
        float v186_data = glb_m1[v185_a];
        float v188_data = glb_m1[v187_a];
        float v190_data = glb_m1[v189_a];
        float v193_acc{};
        float v194_data = r0[16];
        float v195_data = r0[17];
        // r0 = load{g>r}(wrap_glb_m2);
        #pragma unroll
        for (int32_t v230_i0 = 0; v230_i0 < 1; ++v230_i0) {
          int32_t v232_lead = v31_lead + (v230_i0 * 16);
          #pragma unroll
          for (int32_t v233_i1 = 0; v233_i1 < 9; ++v233_i1) {
            float v236_data = __builtin_nontemporal_load(&wrap_glb_m2[(v232_lead + (v233_i1 * 17))]);
            r0[(v230_i0 + (v233_i1 * 2))] = v236_data;
          }
        }
        #pragma unroll
        for (int32_t v239_i1 = 0; v239_i1 < 9; ++v239_i1) {
          float v242_data = v46_g ? (__builtin_nontemporal_load(&wrap_glb_m2[(v43_lead + (v239_i1 * 17))])) : (0.0f);
          r0[(1 + (v239_i1 * 2))] = v242_data;
        }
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
        "v_fmac_f32_dpp %0, %1, %11 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %12 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %13 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %14 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %15 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %16 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %17 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %18, %19 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\t"
        : "+&v"(v193_acc)
        : "v"(v194_data), "v"(v160_data), "v"(v162_data), "v"(v164_data), "v"(v166_data), "v"(v168_data), "v"(v170_data), "v"(v172_data), "v"(v174_data), "v"(v176_data), "v"(v178_data), "v"(v180_data), "v"(v182_data), "v"(v184_data), "v"(v186_data), "v"(v188_data), "v"(v190_data), "v"(v195_data), "v"(v98_data)
        );
        r1[8] = v193_acc;
        // glb_m0 = store{r>g}(r1);
        #pragma unroll
        for (int32_t v196_i0 = 0; v196_i0 < 1; ++v196_i0) {
          #pragma unroll
          for (int32_t v197_i1 = 0; v197_i1 < 9; ++v197_i1) {
            float v199_data = r1[(v196_i0 + v197_i1)];
            if (batchIdActive0) {
              glb_m0[((v31_lead + (v196_i0 * 16)) + (v197_i1 * 16))] = v199_data;
            }
          }
        }
      }
    }
  }
}


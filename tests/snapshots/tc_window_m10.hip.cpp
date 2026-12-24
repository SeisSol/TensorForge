// === base name ===
kernel_5272cd93a3adec4d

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_5272cd93a3adec4d = {{16, 16, 1}, 16, 10, 1, 16, 1792, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_5272cd93a3adec4d(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_5272cd93a3adec4d(float * m0, size_t m0_extraOffset, const float * m1, const float * m2, size_t m2_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_5272cd93a3adec4d(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  dim3 block (16, 16, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        CHECK_RES(hipGetDevice(&device));
        CHECK_RES(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
        CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_5272cd93a3adec4d, block.x * block.y * block.z, 448 * sizeof(float)));
        CHECK_ERR;
        int gfxMajor = 0;
        CHECK_RES(hipDeviceGetAttribute(&gfxMajor, hipDeviceAttributeComputeCapabilityMajor, device));
        if (gfxMajor >= 10 && (448 * sizeof(float)) > 0) {
          int ldsPerMP = 0, blocksNoLds = 0;
          CHECK_RES(hipDeviceGetAttribute(&ldsPerMP, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, device));
          CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksNoLds, kernel_kernel_5272cd93a3adec4d, block.x * block.y * block.z, 0));
          const int blocksByLds = static_cast<int>((2 * static_cast<std::size_t>(ldsPerMP)) / (448 * sizeof(float)));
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
  config.sharedMemBytes = 448 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_5272cd93a3adec4d(float * m0, size_t m0_extraOffset, const float * m1, const float * m2, size_t m2_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_5272cd93a3adec4d(numElements0, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        CHECK_RES(hipFuncSetAttribute(reinterpret_cast<const void*>(&kernel_kernel_5272cd93a3adec4d), hipFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes));
        CHECK_ERR;
        shmemsizeset = true;
      }
      
  hipStream_t stream = (streamPtr != nullptr) ? static_cast<hipStream_t>(streamPtr) : 0;
  tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0Arg = (tensorforge::SpacePtr<float, tensorforge::GlobalMemspace>)m0;
  tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m1Arg = (tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace>)m1;
  tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2Arg = (tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace>)m2;
  tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace> flags0Arg = (tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace>)flags0;
  hipLaunchKernelGGL(kernel_kernel_5272cd93a3adec4d, grid, block, config.sharedMemBytes, stream, m0Arg, m0_extraOffset, m1Arg, m2Arg, m2_extraOffset, numElements0, flags0Arg);
  CHECK_ERR;
}


// === kernel ===
__global__ void 
__launch_bounds__(256)
 kernel_kernel_5272cd93a3adec4d(tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0, size_t m0_extraOffset, tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m1, tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2, size_t m2_extraOffset, size_t numElements0, tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // generated with TensorForge. Version: 0.0.1
    // options: default
    // launch: 16 lanes (10 active) x 16 per block = block 16x16x1, 1792 B shared, occupancy grid
    // operands:
    //   m0 10×9(10×9) {0..10}×{0..9} strided
    //   m1 16×20(10×17) {0..10}×{1..18} none
    //   m2 20×9(17×9) {1..18}×{0..9} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    // tensorforge-meta: {"fp":"float","launch":{"active_threads":10,"block":[16,16,1],"cooperative":false,"lead_width":1,"mults_per_block":16,"persistent":true,"sections":[{"barrier":false,"mults_per_block":16,"shared_elements":448}],"shared_bytes":1792,"shared_elements":448,"threads_per_mult":16},"loops":[],"operands":[{"addressing":"strided","alias":"C","bbox":[[0,0],[10,9]],"name":"m0","ordered":false,"parts":1,"shape":[10,9],"variant":false},{"addressing":"none","alias":"A","bbox":[[0,1],[10,18]],"name":"m1","ordered":false,"parts":1,"shape":[16,20],"variant":false},{"addressing":"strided","alias":"B","bbox":[[1,0],[18,9]],"name":"m2","ordered":false,"parts":1,"shape":[20,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[10,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[10,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,1],[10,18]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[16,20]},{"addressing":"strided","bbox":[[1,0],[18,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[20,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 192];
      tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace> const ptr_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace>)&m1[0];
      float * __restrict__ glb_m1 = &totalShrMem[0];
      // glb_m1 = load{g>s}(ptr_glb_m1[0, 1])
      if ((threadIdx.x + threadIdx.y * blockDim.x) < 170) {
        float v9_ld = __builtin_nontemporal_load(&ptr_glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0]);
        glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0] = v9_ld;
      }
      __syncthreads();
      size_t v11_batchIdLane0 = threadIdx.y % 4;
      size_t v14_batchIdGroup0First = ((threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) : 0u;
      int32_t v30_lead = threadIdx.x % 16;
      bool v31_g = v30_lead >= 1;
      bool v41_g = v30_lead < 2;
      int32_t v73_a = v30_lead + ((threadIdx.y % 4) * 10);
      int32_t v80_a = v73_a + 40;
      int32_t v86_a = v73_a + 80;
      int32_t v92_a = v73_a + 120;
      int32_t v98_a = v30_lead + 160;
      int32_t v162_a = v30_lead + 10;
      int32_t v164_a = v30_lead + 20;
      int32_t v166_a = v30_lead + 30;
      int32_t v168_a = v30_lead + 40;
      int32_t v170_a = v30_lead + 50;
      int32_t v172_a = v30_lead + 60;
      int32_t v174_a = v30_lead + 70;
      int32_t v176_a = v30_lead + 80;
      int32_t v178_a = v30_lead + 90;
      int32_t v180_a = v30_lead + 100;
      int32_t v182_a = v30_lead + 110;
      int32_t v184_a = v30_lead + 120;
      int32_t v186_a = v30_lead + 130;
      int32_t v188_a = v30_lead + 140;
      int32_t v190_a = v30_lead + 150;
      bool v197_g = v30_lead < 10;
      float r0[18]{};
      size_t v208_row = v14_batchIdGroup0First + v11_batchIdLane0;
      const bool peel_batchIdActive0 = v208_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v208_row]));
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[(peel_batchIdActive0 ? v208_row : v14_batchIdGroup0First) * 153 + 0 + m2_extraOffset];
      // r0 = load{g>r}(peel_glb_m2);
      if (v31_g) {
        int32_t v216_a = v30_lead - 1;
        #pragma unroll
        for (int32_t v217_i1 = 0; v217_i1 < 9; ++v217_i1) {
          float v220_data = __builtin_nontemporal_load(&peel_glb_m2[(v216_a + (v217_i1 * 17))]);
          r0[(v217_i1 * 2)] = v220_data;
        }
      }
      if (v41_g) {
        int32_t v224_a = (v30_lead + 16_i32) - 1;
        #pragma unroll
        for (int32_t v225_i1 = 0; v225_i1 < 9; ++v225_i1) {
          float v228_data = __builtin_nontemporal_load(&peel_glb_m2[(v224_a + (v225_i1 * 17))]);
          r0[(1 + (v225_i1 * 2))] = v228_data;
        }
      }
      for (size_t v15_batchIdGroup0 = (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x); v15_batchIdGroup0 < numElements0; v15_batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t v205_groupNextAhead = v15_batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t v207_groupNext = (v205_groupNextAhead < numElements0) ? v205_groupNextAhead : v15_batchIdGroup0;
        size_t v212_row = v207_groupNext + v11_batchIdLane0;
        const bool wrap_batchIdActive0 = v212_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v212_row]));
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[(wrap_batchIdActive0 ? v212_row : v207_groupNext) * 153 + 0 + m2_extraOffset];
        size_t v16_row = v15_batchIdGroup0 + v11_batchIdLane0;
        const bool batchIdActive0 = v16_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v16_row]));
        size_t v18_batchId0 = batchIdActive0 ? v16_row : v15_batchIdGroup0;
        size_t v19_ahead1 = v18_batchId0 + (gridDim.x * blockDim.y);
        size_t v21_batchId1 = (v19_ahead1 < numElements0) ? v19_ahead1 : v18_batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[v18_batchId0 * 90 + 0 + m0_extraOffset];
        float r1[9]{};
        // r1 = +(glb_m1 * r0) + None
        // [(0, 10), (0, 9)] [(1, 18)]
        float v52_data = r0[0];
        float v53_data = r0[2];
        float v54_data = r0[4];
        float v55_data = r0[6];
        float v56_tp{};
        float v57_tp{};
        float v58_tp{};
        float v59_tp{};
        tensorforge::transpose4x4b32(v56_tp, v57_tp, v58_tp, v59_tp, v52_data, v53_data, v54_data, v55_data);
        float v60_data = r0[1];
        float v61_data = r0[3];
        float v62_data = r0[5];
        float v63_data = r0[7];
        float v64_tp{};
        float v65_tp{};
        float v66_tp{};
        float v67_tp{};
        tensorforge::transpose4x4b32(v64_tp, v65_tp, v66_tp, v67_tp, v60_data, v61_data, v62_data, v63_data);
        tensorforge::VectorT<float, 4> v68_acc{};
        float v75_data = glb_m1[v73_a];
        tensorforge::VectorT<float, 4> v76_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v75_data, v68_acc, 2, 0, 4);
        tensorforge::VectorT<float, 4> v77_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v75_data, v76_acc, 2, 0, 5);
        tensorforge::VectorT<float, 4> v78_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v59_tp, v75_data, v77_acc, 2, 0, 6);
        tensorforge::VectorT<float, 4> v79_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v75_data, v78_acc, 2, 1, 7);
        float v81_data = glb_m1[v80_a];
        tensorforge::VectorT<float, 4> v82_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v81_data, v79_acc, 2, 1, 4);
        tensorforge::VectorT<float, 4> v83_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v81_data, v82_acc, 2, 1, 5);
        tensorforge::VectorT<float, 4> v84_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v59_tp, v81_data, v83_acc, 2, 1, 6);
        tensorforge::VectorT<float, 4> v85_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v81_data, v84_acc, 2, 2, 7);
        float v87_data = glb_m1[v86_a];
        tensorforge::VectorT<float, 4> v88_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v87_data, v85_acc, 2, 2, 4);
        tensorforge::VectorT<float, 4> v89_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v87_data, v88_acc, 2, 2, 5);
        tensorforge::VectorT<float, 4> v90_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v59_tp, v87_data, v89_acc, 2, 2, 6);
        tensorforge::VectorT<float, 4> v91_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v56_tp, v87_data, v90_acc, 2, 3, 7);
        float v93_data = glb_m1[v92_a];
        tensorforge::VectorT<float, 4> v94_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v57_tp, v93_data, v91_acc, 2, 3, 4);
        tensorforge::VectorT<float, 4> v95_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v58_tp, v93_data, v94_acc, 2, 3, 5);
        tensorforge::VectorT<float, 4> v96_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v59_tp, v93_data, v95_acc, 2, 3, 6);
        tensorforge::VectorT<float, 4> v97_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v93_data, v96_acc, 2, 0, 7);
        float v99_data = glb_m1[v98_a];
        tensorforge::VectorT<float, 4> v100_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v65_tp, v99_data, v97_acc, 2, 0, 0);
        r1[0] = (v100_acc[0]);
        r1[1] = (v100_acc[1]);
        r1[2] = (v100_acc[2]);
        r1[3] = (v100_acc[3]);
        float v105_data = r0[8];
        float v106_data = r0[10];
        float v107_data = r0[12];
        float v108_data = r0[14];
        float v109_tp{};
        float v110_tp{};
        float v111_tp{};
        float v112_tp{};
        tensorforge::transpose4x4b32(v109_tp, v110_tp, v111_tp, v112_tp, v105_data, v106_data, v107_data, v108_data);
        float v113_data = r0[9];
        float v114_data = r0[11];
        float v115_data = r0[13];
        float v116_data = r0[15];
        float v117_tp{};
        float v118_tp{};
        float v119_tp{};
        float v120_tp{};
        tensorforge::transpose4x4b32(v117_tp, v118_tp, v119_tp, v120_tp, v113_data, v114_data, v115_data, v116_data);
        tensorforge::VectorT<float, 4> v121_acc{};
        float v128_data = glb_m1[v73_a];
        tensorforge::VectorT<float, 4> v129_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v128_data, v121_acc, 2, 0, 4);
        tensorforge::VectorT<float, 4> v130_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v128_data, v129_acc, 2, 0, 5);
        tensorforge::VectorT<float, 4> v131_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v112_tp, v128_data, v130_acc, 2, 0, 6);
        tensorforge::VectorT<float, 4> v132_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v128_data, v131_acc, 2, 1, 7);
        float v134_data = glb_m1[v80_a];
        tensorforge::VectorT<float, 4> v135_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v134_data, v132_acc, 2, 1, 4);
        tensorforge::VectorT<float, 4> v136_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v134_data, v135_acc, 2, 1, 5);
        tensorforge::VectorT<float, 4> v137_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v112_tp, v134_data, v136_acc, 2, 1, 6);
        tensorforge::VectorT<float, 4> v138_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v134_data, v137_acc, 2, 2, 7);
        float v140_data = glb_m1[v86_a];
        tensorforge::VectorT<float, 4> v141_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v140_data, v138_acc, 2, 2, 4);
        tensorforge::VectorT<float, 4> v142_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v140_data, v141_acc, 2, 2, 5);
        tensorforge::VectorT<float, 4> v143_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v112_tp, v140_data, v142_acc, 2, 2, 6);
        tensorforge::VectorT<float, 4> v144_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v109_tp, v140_data, v143_acc, 2, 3, 7);
        float v146_data = glb_m1[v92_a];
        tensorforge::VectorT<float, 4> v147_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v110_tp, v146_data, v144_acc, 2, 3, 4);
        tensorforge::VectorT<float, 4> v148_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v111_tp, v146_data, v147_acc, 2, 3, 5);
        tensorforge::VectorT<float, 4> v149_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v112_tp, v146_data, v148_acc, 2, 3, 6);
        tensorforge::VectorT<float, 4> v150_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v117_tp, v146_data, v149_acc, 2, 0, 7);
        tensorforge::VectorT<float, 4> v153_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v118_tp, v99_data, v150_acc, 2, 0, 0);
        r1[4] = (v153_acc[0]);
        r1[5] = (v153_acc[1]);
        r1[6] = (v153_acc[2]);
        r1[7] = (v153_acc[3]);
        float v161_data = glb_m1[v30_lead];
        float v163_data = glb_m1[v162_a];
        float v165_data = glb_m1[v164_a];
        float v167_data = glb_m1[v166_a];
        float v169_data = glb_m1[v168_a];
        float v171_data = glb_m1[v170_a];
        float v173_data = glb_m1[v172_a];
        float v175_data = glb_m1[v174_a];
        float v177_data = glb_m1[v176_a];
        float v179_data = glb_m1[v178_a];
        float v181_data = glb_m1[v180_a];
        float v183_data = glb_m1[v182_a];
        float v185_data = glb_m1[v184_a];
        float v187_data = glb_m1[v186_a];
        float v189_data = glb_m1[v188_a];
        float v191_data = glb_m1[v190_a];
        float v194_acc{};
        float v195_data = r0[16];
        float v196_data = r0[17];
        // r0 = load{g>r}(wrap_glb_m2);
        if (v31_g) {
          int32_t v231_a = v30_lead - 1;
          #pragma unroll
          for (int32_t v232_i1 = 0; v232_i1 < 9; ++v232_i1) {
            float v235_data = __builtin_nontemporal_load(&wrap_glb_m2[(v231_a + (v232_i1 * 17))]);
            r0[(v232_i1 * 2)] = v235_data;
          }
        }
        if (v41_g) {
          int32_t v239_a = (v30_lead + 16_i32) - 1;
          #pragma unroll
          for (int32_t v240_i1 = 0; v240_i1 < 9; ++v240_i1) {
            float v243_data = __builtin_nontemporal_load(&wrap_glb_m2[(v239_a + (v240_i1 * 17))]);
            r0[(1 + (v240_i1 * 2))] = v243_data;
          }
        }
        asm("s_nop 1\n\t"
        "v_fmac_f32_dpp %0, %1, %2 row_newbcast:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %3 row_newbcast:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %4 row_newbcast:3 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %5 row_newbcast:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %6 row_newbcast:5 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %7 row_newbcast:6 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %8 row_newbcast:7 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %9 row_newbcast:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %10 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %11 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %12 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %13 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %14 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %15 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %1, %16 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %17, %18 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %17, %19 row_newbcast:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\t"
        : "+&v"(v194_acc)
        : "v"(v195_data), "v"(v161_data), "v"(v163_data), "v"(v165_data), "v"(v167_data), "v"(v169_data), "v"(v171_data), "v"(v173_data), "v"(v175_data), "v"(v177_data), "v"(v179_data), "v"(v181_data), "v"(v183_data), "v"(v185_data), "v"(v187_data), "v"(v189_data), "v"(v196_data), "v"(v191_data), "v"(v99_data)
        );
        r1[8] = v194_acc;
        // glb_m0 = store{r>g}(r1);
        if (v197_g) {
          #pragma unroll
          for (int32_t v198_i1 = 0; v198_i1 < 9; ++v198_i1) {
            float v200_data = r1[v198_i1];
            if (batchIdActive0) {
              glb_m0[(v30_lead + (v198_i1 * 10))] = v200_data;
            }
          }
        }
      }
    }
  }
}


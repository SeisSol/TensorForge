// === base name ===
kernel_a4c028c7ae57d328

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_a4c028c7ae57d328 = {{32, 8, 1}, 32, 56, 1, 8, 12544, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_a4c028c7ae57d328(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_a4c028c7ae57d328(const float * m0, const float ** m1, size_t m1_extraOffset, float ** m2, size_t m2_extraOffset, const float ** m3, size_t m3_extraOffset, const float * m4, const float ** m5, size_t m5_extraOffset, const float * m6, const float ** m7, size_t m7_extraOffset, const float * m8, const float ** m9, size_t m9_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_a4c028c7ae57d328(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  dim3 block (32, 8, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        CHECK_RES(hipGetDevice(&device));
        CHECK_RES(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
        CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_a4c028c7ae57d328, block.x * block.y * block.z, 3136 * sizeof(float)));
        CHECK_ERR;
        int gfxMajor = 0;
        CHECK_RES(hipDeviceGetAttribute(&gfxMajor, hipDeviceAttributeComputeCapabilityMajor, device));
        if (gfxMajor >= 10 && (3136 * sizeof(float)) > 0) {
          int ldsPerMP = 0, blocksNoLds = 0;
          CHECK_RES(hipDeviceGetAttribute(&ldsPerMP, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, device));
          CHECK_RES(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocksNoLds, kernel_kernel_a4c028c7ae57d328, block.x * block.y * block.z, 0));
          const int blocksByLds = static_cast<int>((2 * static_cast<std::size_t>(ldsPerMP)) / (3136 * sizeof(float)));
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
  config.sharedMemBytes = 3136 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_a4c028c7ae57d328(const float * m0, const float ** m1, size_t m1_extraOffset, float ** m2, size_t m2_extraOffset, const float ** m3, size_t m3_extraOffset, const float * m4, const float ** m5, size_t m5_extraOffset, const float * m6, const float ** m7, size_t m7_extraOffset, const float * m8, const float ** m9, size_t m9_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_a4c028c7ae57d328(numElements0, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        CHECK_RES(hipFuncSetAttribute(reinterpret_cast<const void*>(&kernel_kernel_a4c028c7ae57d328), hipFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes));
        CHECK_ERR;
        shmemsizeset = true;
      }
      
  hipStream_t stream = (streamPtr != nullptr) ? static_cast<hipStream_t>(streamPtr) : 0;
  tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m0Arg = (tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace>)m0;
  tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m4Arg = (tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace>)m4;
  tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m6Arg = (tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace>)m6;
  tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m8Arg = (tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace>)m8;
  tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace> flags0Arg = (tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace>)flags0;
  hipLaunchKernelGGL(kernel_kernel_a4c028c7ae57d328, grid, block, config.sharedMemBytes, stream, m0Arg, m1, m1_extraOffset, m2, m2_extraOffset, m3, m3_extraOffset, m4Arg, m5, m5_extraOffset, m6Arg, m7, m7_extraOffset, m8Arg, m9, m9_extraOffset, numElements0, flags0Arg);
  CHECK_ERR;
}


// === kernel ===
__global__ void 
__launch_bounds__(256)
 kernel_kernel_a4c028c7ae57d328(tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m0, const float ** m1, size_t m1_extraOffset, float ** m2, size_t m2_extraOffset, const float ** m3, size_t m3_extraOffset, tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m4, const float ** m5, size_t m5_extraOffset, tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m6, const float ** m7, size_t m7_extraOffset, tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m8, const float ** m9, size_t m9_extraOffset, size_t numElements0, tensorforge::SpacePtr<unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // generated with TensorForge. Version: 0.0.1
    // options: default
    // launch: 32 lanes (56 active) x 8 per block = block 32x8x1, 12544 B shared, occupancy grid
    // operands:
    //   m0 56×56(56×56) {0..56}×{0..56} none
    //   m1 64×9(56×9) {0..56}×{0..9} pointer_based
    //   m2 64×9(56×9) {0..56}×{0..9} pointer_based
    //   m3 9×9(9×9) {0..9}×{0..9} pointer_based
    //   v0 56×56(56×56) {0..56}×{0..56} none
    //   v1 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m4 56×56(56×56) {0..56}×{0..56} none
    //   m5 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m6 56×56(56×56) {0..56}×{0..56} none
    //   m7 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m8 56×56(56×56) {0..56}×{0..56} none
    //   m9 9×9(9×9) {0..9}×{0..9} pointer_based
    // operations:
    //   t0[i,j] = m0[i,k] × m1[k,j]
    //   m2[i,j] = t0[i,k] × m3[k,j]
    //   for 3 iterations (any order):
    //     t0[i,j] = v0[i,k] × m1[k,j]
    //     m2[i,j] += t0[i,k] × v1[k,j]
    //     v0 ∈ {m4, m6, m8}
    //     v1 ∈ {m5, m7, m9}
    // tensorforge-meta: {"fp":"float","launch":{"active_threads":56,"block":[32,8,1],"cooperative":false,"lead_width":1,"mults_per_block":8,"persistent":true,"sections":[{"barrier":false,"mults_per_block":8,"shared_elements":3136}],"shared_bytes":12544,"shared_elements":3136,"threads_per_mult":32},"loops":[{"body":[{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,0],[56,56]],"is_tmp":false,"name":"v0","offset":[0,0],"shape":[56,56]},{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":true,"dest":{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"v1","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"holes":[{"members":["m4","m6","m8"],"stand_in":"v0"},{"members":["m5","m7","m9"],"stand_in":"v1"}],"iterations":3,"kind":"for","sequential":false}],"operands":[{"addressing":"none","alias":"A0","bbox":[[0,0],[56,56]],"name":"m0","ordered":false,"parts":1,"shape":[56,56],"variant":false},{"addressing":"pointer_based","alias":"B","bbox":[[0,0],[56,9]],"name":"m1","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"R","bbox":[[0,0],[56,9]],"name":"m2","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"C0","bbox":[[0,0],[9,9]],"name":"m3","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"none","alias":"variant0","bbox":[[0,0],[56,56]],"name":"v0","ordered":false,"parts":1,"shape":[56,56],"variant":true},{"addressing":"pointer_based","alias":"variant1","bbox":[[0,0],[9,9]],"name":"v1","ordered":false,"parts":1,"shape":[9,9],"variant":true},{"addressing":"none","alias":"A1","bbox":[[0,0],[56,56]],"name":"m4","ordered":false,"parts":1,"shape":[56,56],"variant":false},{"addressing":"pointer_based","alias":"C1","bbox":[[0,0],[9,9]],"name":"m5","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"none","alias":"A2","bbox":[[0,0],[56,56]],"name":"m6","ordered":false,"parts":1,"shape":[56,56],"variant":false},{"addressing":"pointer_based","alias":"C2","bbox":[[0,0],[9,9]],"name":"m7","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"none","alias":"A3","bbox":[[0,0],[56,56]],"name":"m8","ordered":false,"parts":1,"shape":[56,56],"variant":false},{"addressing":"pointer_based","alias":"C3","bbox":[[0,0],[9,9]],"name":"m9","ordered":false,"parts":1,"shape":[9,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,0],[56,56]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[56,56]},{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m3","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,0],[56,56]],"is_tmp":false,"name":"m4","offset":[0,0],"shape":[56,56]},{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":true,"dest":{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m5","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,0],[56,56]],"is_tmp":false,"name":"m6","offset":[0,0],"shape":[56,56]},{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":true,"dest":{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m7","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,0],[56,56]],"is_tmp":false,"name":"m8","offset":[0,0],"shape":[56,56]},{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":true,"dest":{"addressing":"pointer_based","bbox":[[0,0],[56,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"strided","bbox":[[0,0],[56,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[56,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m9","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[0 * threadIdx.y + 3136];
      tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace> const ptr_glb_m0 = (tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace>)&m0[0];
      float * __restrict__ glb_m0 = &totalShrMem[0];
      // glb_m0 = load{g>s}(ptr_glb_m0[0, 1])
      tensorforge::VectorT<float, 4> v9_ld = __builtin_nontemporal_load(&*(tensorforge::VectorRelaxedT<float, 4>*)&ptr_glb_m0[0 + 0 + 4 * (threadIdx.x + threadIdx.y * blockDim.x) + 0]);
      *(tensorforge::VectorT<float, 4>*)&glb_m0[0 + 0 + 4 * (threadIdx.x + threadIdx.y * blockDim.x) + 0] = v9_ld;
      tensorforge::VectorT<float, 4> v10_ld = __builtin_nontemporal_load(&*(tensorforge::VectorRelaxedT<float, 4>*)&ptr_glb_m0[0 + 0 + 4 * (threadIdx.x + threadIdx.y * blockDim.x) + 1024]);
      *(tensorforge::VectorT<float, 4>*)&glb_m0[0 + 0 + 4 * (threadIdx.x + threadIdx.y * blockDim.x) + 1024] = v10_ld;
      tensorforge::VectorT<float, 4> v11_ld = __builtin_nontemporal_load(&*(tensorforge::VectorRelaxedT<float, 4>*)&ptr_glb_m0[0 + 0 + 4 * (threadIdx.x + threadIdx.y * blockDim.x) + 2048]);
      *(tensorforge::VectorT<float, 4>*)&glb_m0[0 + 0 + 4 * (threadIdx.x + threadIdx.y * blockDim.x) + 2048] = v11_ld;
      if ((threadIdx.x + threadIdx.y * blockDim.x) < 64) {
        float v12_ld = __builtin_nontemporal_load(&ptr_glb_m0[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 3072]);
        glb_m0[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 3072] = v12_ld;
      }
      __syncthreads();
      size_t v14_batchIdLane0 = threadIdx.y % 2;
      size_t v17_batchIdGroup0First = ((threadIdx.y - threadIdx.y % 2) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 2) + blockDim.y * (blockIdx.x) : 0u;
      int32_t v37_lead = threadIdx.x % 32;
      int32_t v49_lead = v37_lead + 32_i32;
      bool v52_g = v37_lead < 24;
      int32_t v75_r = (threadIdx.y % 2) * 56;
      int32_t v78_a = v37_lead + v75_r;
      int32_t v83_a = v78_a + 112;
      int32_t v87_a = v78_a + 224;
      int32_t v91_a = v78_a + 336;
      int32_t v95_a = v78_a + 448;
      int32_t v99_a = v78_a + 560;
      int32_t v103_a = v78_a + 672;
      int32_t v107_a = v78_a + 784;
      int32_t v111_a = v78_a + 896;
      int32_t v115_a = v78_a + 1008;
      int32_t v119_a = v78_a + 1120;
      int32_t v123_a = v78_a + 1232;
      int32_t v127_a = v78_a + 1344;
      int32_t v131_a = v78_a + 1456;
      int32_t v135_a = v78_a + 1568;
      int32_t v139_a = v78_a + 1680;
      int32_t v143_a = v78_a + 1792;
      int32_t v147_a = v78_a + 1904;
      int32_t v151_a = v78_a + 2016;
      int32_t v155_a = v78_a + 2128;
      int32_t v159_a = v78_a + 2240;
      int32_t v163_a = v78_a + 2352;
      int32_t v167_a = v78_a + 2464;
      int32_t v171_a = v78_a + 2576;
      int32_t v175_a = v78_a + 2688;
      int32_t v179_a = v78_a + 2800;
      int32_t v183_a = v78_a + 2912;
      int32_t v187_a = v78_a + 3024;
      int32_t v200_a = v49_lead + v75_r;
      int32_t v205_a = v200_a + 112;
      int32_t v209_a = v200_a + 224;
      int32_t v213_a = v200_a + 336;
      int32_t v217_a = v200_a + 448;
      int32_t v221_a = v200_a + 560;
      int32_t v225_a = v200_a + 672;
      int32_t v229_a = v200_a + 784;
      int32_t v233_a = v200_a + 896;
      int32_t v237_a = v200_a + 1008;
      int32_t v241_a = v200_a + 1120;
      int32_t v245_a = v200_a + 1232;
      int32_t v249_a = v200_a + 1344;
      int32_t v253_a = v200_a + 1456;
      int32_t v257_a = v200_a + 1568;
      int32_t v261_a = v200_a + 1680;
      int32_t v265_a = v200_a + 1792;
      int32_t v269_a = v200_a + 1904;
      int32_t v273_a = v200_a + 2016;
      int32_t v277_a = v200_a + 2128;
      int32_t v281_a = v200_a + 2240;
      int32_t v285_a = v200_a + 2352;
      int32_t v289_a = v200_a + 2464;
      int32_t v293_a = v200_a + 2576;
      int32_t v297_a = v200_a + 2688;
      int32_t v301_a = v200_a + 2800;
      int32_t v305_a = v200_a + 2912;
      int32_t v309_a = v200_a + 3024;
      bool v819_g = v37_lead < 9;
      int32_t v585_a = v37_lead + 56;
      int32_t v587_a = v49_lead + 56;
      int32_t v589_a = v37_lead + 112;
      int32_t v591_a = v49_lead + 112;
      int32_t v593_a = v37_lead + 168;
      int32_t v595_a = v49_lead + 168;
      int32_t v597_a = v37_lead + 224;
      int32_t v599_a = v49_lead + 224;
      int32_t v601_a = v37_lead + 280;
      int32_t v603_a = v49_lead + 280;
      int32_t v605_a = v37_lead + 336;
      int32_t v607_a = v49_lead + 336;
      int32_t v609_a = v37_lead + 392;
      int32_t v611_a = v49_lead + 392;
      int32_t v613_a = v37_lead + 448;
      int32_t v615_a = v49_lead + 448;
      int32_t v617_a = v37_lead + 504;
      int32_t v619_a = v49_lead + 504;
      int32_t v621_a = v37_lead + 560;
      int32_t v623_a = v49_lead + 560;
      int32_t v625_a = v37_lead + 616;
      int32_t v627_a = v49_lead + 616;
      int32_t v629_a = v37_lead + 672;
      int32_t v631_a = v49_lead + 672;
      int32_t v633_a = v37_lead + 728;
      int32_t v635_a = v49_lead + 728;
      int32_t v637_a = v37_lead + 784;
      int32_t v639_a = v49_lead + 784;
      int32_t v641_a = v37_lead + 840;
      int32_t v643_a = v49_lead + 840;
      int32_t v645_a = v37_lead + 896;
      int32_t v647_a = v49_lead + 896;
      int32_t v649_a = v37_lead + 952;
      int32_t v651_a = v49_lead + 952;
      int32_t v653_a = v37_lead + 1008;
      int32_t v655_a = v49_lead + 1008;
      int32_t v657_a = v37_lead + 1064;
      int32_t v659_a = v49_lead + 1064;
      int32_t v661_a = v37_lead + 1120;
      int32_t v663_a = v49_lead + 1120;
      int32_t v665_a = v37_lead + 1176;
      int32_t v667_a = v49_lead + 1176;
      int32_t v669_a = v37_lead + 1232;
      int32_t v671_a = v49_lead + 1232;
      int32_t v673_a = v37_lead + 1288;
      int32_t v675_a = v49_lead + 1288;
      int32_t v677_a = v37_lead + 1344;
      int32_t v679_a = v49_lead + 1344;
      int32_t v681_a = v37_lead + 1400;
      int32_t v683_a = v49_lead + 1400;
      int32_t v685_a = v37_lead + 1456;
      int32_t v687_a = v49_lead + 1456;
      int32_t v689_a = v37_lead + 1512;
      int32_t v691_a = v49_lead + 1512;
      int32_t v693_a = v37_lead + 1568;
      int32_t v695_a = v49_lead + 1568;
      int32_t v697_a = v37_lead + 1624;
      int32_t v699_a = v49_lead + 1624;
      int32_t v701_a = v37_lead + 1680;
      int32_t v703_a = v49_lead + 1680;
      int32_t v705_a = v37_lead + 1736;
      int32_t v707_a = v49_lead + 1736;
      int32_t v709_a = v37_lead + 1792;
      int32_t v711_a = v49_lead + 1792;
      int32_t v713_a = v37_lead + 1848;
      int32_t v715_a = v49_lead + 1848;
      int32_t v717_a = v37_lead + 1904;
      int32_t v719_a = v49_lead + 1904;
      int32_t v721_a = v37_lead + 1960;
      int32_t v723_a = v49_lead + 1960;
      int32_t v725_a = v37_lead + 2016;
      int32_t v727_a = v49_lead + 2016;
      int32_t v729_a = v37_lead + 2072;
      int32_t v731_a = v49_lead + 2072;
      int32_t v733_a = v37_lead + 2128;
      int32_t v735_a = v49_lead + 2128;
      int32_t v737_a = v37_lead + 2184;
      int32_t v739_a = v49_lead + 2184;
      int32_t v741_a = v37_lead + 2240;
      int32_t v743_a = v49_lead + 2240;
      int32_t v745_a = v37_lead + 2296;
      int32_t v747_a = v49_lead + 2296;
      int32_t v749_a = v37_lead + 2352;
      int32_t v751_a = v49_lead + 2352;
      int32_t v753_a = v37_lead + 2408;
      int32_t v755_a = v49_lead + 2408;
      int32_t v757_a = v37_lead + 2464;
      int32_t v759_a = v49_lead + 2464;
      int32_t v761_a = v37_lead + 2520;
      int32_t v763_a = v49_lead + 2520;
      int32_t v765_a = v37_lead + 2576;
      int32_t v767_a = v49_lead + 2576;
      int32_t v769_a = v37_lead + 2632;
      int32_t v771_a = v49_lead + 2632;
      int32_t v773_a = v37_lead + 2688;
      int32_t v775_a = v49_lead + 2688;
      int32_t v777_a = v37_lead + 2744;
      int32_t v779_a = v49_lead + 2744;
      int32_t v781_a = v37_lead + 2800;
      int32_t v783_a = v49_lead + 2800;
      int32_t v785_a = v37_lead + 2856;
      int32_t v787_a = v49_lead + 2856;
      int32_t v789_a = v37_lead + 2912;
      int32_t v791_a = v49_lead + 2912;
      int32_t v793_a = v37_lead + 2968;
      int32_t v795_a = v49_lead + 2968;
      int32_t v797_a = v37_lead + 3024;
      int32_t v799_a = v49_lead + 3024;
      int32_t v801_a = v37_lead + 3080;
      int32_t v803_a = v49_lead + 3080;
      float r0[18]{};
      size_t v1985_row = v17_batchIdGroup0First + v14_batchIdLane0;
      const bool peel_batchIdActive0 = v1985_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v1985_row]));
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[(peel_batchIdActive0 ? v1985_row : v17_batchIdGroup0First)][0 + m1_extraOffset];
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t v1993_i0 = 0; v1993_i0 < 1; ++v1993_i0) {
        int32_t v1995_lead = v37_lead + (v1993_i0 * 32);
        #pragma unroll
        for (int32_t v1996_i1 = 0; v1996_i1 < 9; ++v1996_i1) {
          float v1999_data = __builtin_nontemporal_load(&peel_glb_m1[(v1995_lead + (v1996_i1 * 56))]);
          r0[(v1993_i0 + (v1996_i1 * 2))] = v1999_data;
        }
      }
      #pragma unroll
      for (int32_t v2002_i1 = 0; v2002_i1 < 9; ++v2002_i1) {
        float v2005_data = v52_g ? (__builtin_nontemporal_load(&peel_glb_m1[(v49_lead + (v2002_i1 * 56))])) : (0.0f);
        r0[(1 + (v2002_i1 * 2))] = v2005_data;
      }
      for (size_t v18_batchIdGroup0 = (threadIdx.y - threadIdx.y % 2) + blockDim.y * (blockIdx.x); v18_batchIdGroup0 < numElements0; v18_batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t v1982_groupNextAhead = v18_batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t v1984_groupNext = (v1982_groupNextAhead < numElements0) ? v1982_groupNextAhead : v18_batchIdGroup0;
        size_t v1989_row = v1984_groupNext + v14_batchIdLane0;
        const bool wrap_batchIdActive0 = v1989_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v1989_row]));
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[(wrap_batchIdActive0 ? v1989_row : v1984_groupNext)][0 + m1_extraOffset];
        size_t v19_row = v18_batchIdGroup0 + v14_batchIdLane0;
        const bool batchIdActive0 = v19_row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[v19_row]));
        size_t v21_batchId0 = batchIdActive0 ? v19_row : v18_batchIdGroup0;
        size_t v22_ahead1 = v21_batchId0 + (gridDim.x * blockDim.y);
        size_t v24_batchId1 = (v22_ahead1 < numElements0) ? v22_ahead1 : v21_batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m2 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m2[v21_batchId0][0 + m2_extraOffset];
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m3 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m3[v21_batchId0][0 + m3_extraOffset];
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m5 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m5[v21_batchId0][0 + m5_extraOffset];
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m7 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m7[v21_batchId0][0 + m7_extraOffset];
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m9 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m9[v21_batchId0][0 + m9_extraOffset];
        float r2[9]{};
        float r1[18]{};
        // r1 = +(glb_m0 * r0) + None
        // [(0, 56), (0, 9)] [(0, 56)]
        float v57_data = r0[0];
        float v58_data = r0[2];
        float v59_data = r0[4];
        float v60_data = r0[6];
        float v61_tp{};
        float v62_tp{};
        float v63_tp{};
        float v64_tp{};
        tensorforge::transpose4x4b32(v61_tp, v62_tp, v63_tp, v64_tp, v57_data, v58_data, v59_data, v60_data);
        float v65_data = r0[1];
        float v66_data = r0[3];
        float v67_data = r0[5];
        float v68_data = r0[7];
        float v69_tp{};
        float v70_tp{};
        float v71_tp{};
        float v72_tp{};
        tensorforge::transpose4x4b32(v69_tp, v70_tp, v71_tp, v72_tp, v65_data, v66_data, v67_data, v68_data);
        tensorforge::VectorT<float, 4> v73_acc{};
        float v80_data = glb_m0[v78_a];
        tensorforge::VectorT<float, 4> v81_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v80_data, v73_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v82_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v80_data, v81_acc, 3, 0, 2);
        float v84_data = glb_m0[v83_a];
        tensorforge::VectorT<float, 4> v85_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v84_data, v82_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v86_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v84_data, v85_acc, 3, 0, 2);
        float v88_data = glb_m0[v87_a];
        tensorforge::VectorT<float, 4> v89_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v88_data, v86_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v90_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v88_data, v89_acc, 3, 1, 2);
        float v92_data = glb_m0[v91_a];
        tensorforge::VectorT<float, 4> v93_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v92_data, v90_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v94_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v92_data, v93_acc, 3, 1, 2);
        float v96_data = glb_m0[v95_a];
        tensorforge::VectorT<float, 4> v97_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v96_data, v94_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v98_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v96_data, v97_acc, 3, 2, 2);
        float v100_data = glb_m0[v99_a];
        tensorforge::VectorT<float, 4> v101_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v100_data, v98_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v102_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v100_data, v101_acc, 3, 2, 2);
        float v104_data = glb_m0[v103_a];
        tensorforge::VectorT<float, 4> v105_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v104_data, v102_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v106_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v104_data, v105_acc, 3, 3, 2);
        float v108_data = glb_m0[v107_a];
        tensorforge::VectorT<float, 4> v109_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v108_data, v106_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v110_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v108_data, v109_acc, 3, 3, 2);
        float v112_data = glb_m0[v111_a];
        tensorforge::VectorT<float, 4> v113_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v112_data, v110_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v114_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v112_data, v113_acc, 3, 4, 2);
        float v116_data = glb_m0[v115_a];
        tensorforge::VectorT<float, 4> v117_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v116_data, v114_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v118_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v116_data, v117_acc, 3, 4, 2);
        float v120_data = glb_m0[v119_a];
        tensorforge::VectorT<float, 4> v121_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v120_data, v118_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v122_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v120_data, v121_acc, 3, 5, 2);
        float v124_data = glb_m0[v123_a];
        tensorforge::VectorT<float, 4> v125_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v124_data, v122_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v126_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v124_data, v125_acc, 3, 5, 2);
        float v128_data = glb_m0[v127_a];
        tensorforge::VectorT<float, 4> v129_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v128_data, v126_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v130_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v128_data, v129_acc, 3, 6, 2);
        float v132_data = glb_m0[v131_a];
        tensorforge::VectorT<float, 4> v133_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v132_data, v130_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v134_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v132_data, v133_acc, 3, 6, 2);
        float v136_data = glb_m0[v135_a];
        tensorforge::VectorT<float, 4> v137_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v136_data, v134_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v138_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v136_data, v137_acc, 3, 7, 2);
        float v140_data = glb_m0[v139_a];
        tensorforge::VectorT<float, 4> v141_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v140_data, v138_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v142_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v140_data, v141_acc, 3, 7, 2);
        float v144_data = glb_m0[v143_a];
        tensorforge::VectorT<float, 4> v145_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v144_data, v142_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v146_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v144_data, v145_acc, 3, 0, 2);
        float v148_data = glb_m0[v147_a];
        tensorforge::VectorT<float, 4> v149_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v148_data, v146_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v150_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v148_data, v149_acc, 3, 0, 2);
        float v152_data = glb_m0[v151_a];
        tensorforge::VectorT<float, 4> v153_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v152_data, v150_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v154_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v152_data, v153_acc, 3, 1, 2);
        float v156_data = glb_m0[v155_a];
        tensorforge::VectorT<float, 4> v157_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v156_data, v154_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v158_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v156_data, v157_acc, 3, 1, 2);
        float v160_data = glb_m0[v159_a];
        tensorforge::VectorT<float, 4> v161_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v160_data, v158_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v162_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v160_data, v161_acc, 3, 2, 2);
        float v164_data = glb_m0[v163_a];
        tensorforge::VectorT<float, 4> v165_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v164_data, v162_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v166_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v164_data, v165_acc, 3, 2, 2);
        float v168_data = glb_m0[v167_a];
        tensorforge::VectorT<float, 4> v169_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v168_data, v166_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v170_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v168_data, v169_acc, 3, 3, 2);
        float v172_data = glb_m0[v171_a];
        tensorforge::VectorT<float, 4> v173_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v172_data, v170_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v174_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v172_data, v173_acc, 3, 3, 2);
        float v176_data = glb_m0[v175_a];
        tensorforge::VectorT<float, 4> v177_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v176_data, v174_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v178_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v176_data, v177_acc, 3, 4, 2);
        float v180_data = glb_m0[v179_a];
        tensorforge::VectorT<float, 4> v181_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v180_data, v178_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v182_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v180_data, v181_acc, 3, 4, 2);
        float v184_data = glb_m0[v183_a];
        tensorforge::VectorT<float, 4> v185_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v184_data, v182_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v186_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v184_data, v185_acc, 3, 5, 2);
        float v188_data = glb_m0[v187_a];
        tensorforge::VectorT<float, 4> v189_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v188_data, v186_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v190_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v188_data, v189_acc, 3, 5, 2);
        r1[0] = (v190_acc[0]);
        r1[2] = (v190_acc[1]);
        r1[4] = (v190_acc[2]);
        r1[6] = (v190_acc[3]);
        tensorforge::VectorT<float, 4> v195_acc{};
        float v202_data = glb_m0[v200_a];
        tensorforge::VectorT<float, 4> v203_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v202_data, v195_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v204_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v202_data, v203_acc, 3, 0, 2);
        float v206_data = glb_m0[v205_a];
        tensorforge::VectorT<float, 4> v207_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v206_data, v204_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v208_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v206_data, v207_acc, 3, 0, 2);
        float v210_data = glb_m0[v209_a];
        tensorforge::VectorT<float, 4> v211_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v210_data, v208_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v212_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v210_data, v211_acc, 3, 1, 2);
        float v214_data = glb_m0[v213_a];
        tensorforge::VectorT<float, 4> v215_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v214_data, v212_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v216_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v214_data, v215_acc, 3, 1, 2);
        float v218_data = glb_m0[v217_a];
        tensorforge::VectorT<float, 4> v219_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v218_data, v216_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v220_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v218_data, v219_acc, 3, 2, 2);
        float v222_data = glb_m0[v221_a];
        tensorforge::VectorT<float, 4> v223_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v222_data, v220_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v224_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v222_data, v223_acc, 3, 2, 2);
        float v226_data = glb_m0[v225_a];
        tensorforge::VectorT<float, 4> v227_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v226_data, v224_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v228_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v226_data, v227_acc, 3, 3, 2);
        float v230_data = glb_m0[v229_a];
        tensorforge::VectorT<float, 4> v231_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v230_data, v228_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v232_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v230_data, v231_acc, 3, 3, 2);
        float v234_data = glb_m0[v233_a];
        tensorforge::VectorT<float, 4> v235_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v234_data, v232_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v236_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v234_data, v235_acc, 3, 4, 2);
        float v238_data = glb_m0[v237_a];
        tensorforge::VectorT<float, 4> v239_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v238_data, v236_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v240_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v238_data, v239_acc, 3, 4, 2);
        float v242_data = glb_m0[v241_a];
        tensorforge::VectorT<float, 4> v243_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v242_data, v240_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v244_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v242_data, v243_acc, 3, 5, 2);
        float v246_data = glb_m0[v245_a];
        tensorforge::VectorT<float, 4> v247_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v246_data, v244_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v248_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v246_data, v247_acc, 3, 5, 2);
        float v250_data = glb_m0[v249_a];
        tensorforge::VectorT<float, 4> v251_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v250_data, v248_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v252_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v250_data, v251_acc, 3, 6, 2);
        float v254_data = glb_m0[v253_a];
        tensorforge::VectorT<float, 4> v255_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v254_data, v252_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v256_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v254_data, v255_acc, 3, 6, 2);
        float v258_data = glb_m0[v257_a];
        tensorforge::VectorT<float, 4> v259_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v61_tp, v258_data, v256_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v260_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v62_tp, v258_data, v259_acc, 3, 7, 2);
        float v262_data = glb_m0[v261_a];
        tensorforge::VectorT<float, 4> v263_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v63_tp, v262_data, v260_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v264_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v64_tp, v262_data, v263_acc, 3, 7, 2);
        float v266_data = glb_m0[v265_a];
        tensorforge::VectorT<float, 4> v267_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v266_data, v264_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v268_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v266_data, v267_acc, 3, 0, 2);
        float v270_data = glb_m0[v269_a];
        tensorforge::VectorT<float, 4> v271_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v270_data, v268_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v272_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v270_data, v271_acc, 3, 0, 2);
        float v274_data = glb_m0[v273_a];
        tensorforge::VectorT<float, 4> v275_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v274_data, v272_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v276_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v274_data, v275_acc, 3, 1, 2);
        float v278_data = glb_m0[v277_a];
        tensorforge::VectorT<float, 4> v279_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v278_data, v276_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v280_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v278_data, v279_acc, 3, 1, 2);
        float v282_data = glb_m0[v281_a];
        tensorforge::VectorT<float, 4> v283_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v282_data, v280_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v284_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v282_data, v283_acc, 3, 2, 2);
        float v286_data = glb_m0[v285_a];
        tensorforge::VectorT<float, 4> v287_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v286_data, v284_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v288_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v286_data, v287_acc, 3, 2, 2);
        float v290_data = glb_m0[v289_a];
        tensorforge::VectorT<float, 4> v291_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v290_data, v288_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v292_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v290_data, v291_acc, 3, 3, 2);
        float v294_data = glb_m0[v293_a];
        tensorforge::VectorT<float, 4> v295_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v294_data, v292_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v296_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v294_data, v295_acc, 3, 3, 2);
        float v298_data = glb_m0[v297_a];
        tensorforge::VectorT<float, 4> v299_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v298_data, v296_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v300_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v298_data, v299_acc, 3, 4, 2);
        float v302_data = glb_m0[v301_a];
        tensorforge::VectorT<float, 4> v303_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v302_data, v300_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v304_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v302_data, v303_acc, 3, 4, 2);
        float v306_data = glb_m0[v305_a];
        tensorforge::VectorT<float, 4> v307_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v69_tp, v306_data, v304_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v308_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v70_tp, v306_data, v307_acc, 3, 5, 2);
        float v310_data = glb_m0[v309_a];
        tensorforge::VectorT<float, 4> v311_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v71_tp, v310_data, v308_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v312_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v72_tp, v310_data, v311_acc, 3, 5, 2);
        r1[1] = (v312_acc[0]);
        r1[3] = (v312_acc[1]);
        r1[5] = (v312_acc[2]);
        r1[7] = (v312_acc[3]);
        float v317_data = r0[8];
        float v318_data = r0[10];
        float v319_data = r0[12];
        float v320_data = r0[14];
        float v321_tp{};
        float v322_tp{};
        float v323_tp{};
        float v324_tp{};
        tensorforge::transpose4x4b32(v321_tp, v322_tp, v323_tp, v324_tp, v317_data, v318_data, v319_data, v320_data);
        float v325_data = r0[9];
        float v326_data = r0[11];
        float v327_data = r0[13];
        float v328_data = r0[15];
        float v329_tp{};
        float v330_tp{};
        float v331_tp{};
        float v332_tp{};
        tensorforge::transpose4x4b32(v329_tp, v330_tp, v331_tp, v332_tp, v325_data, v326_data, v327_data, v328_data);
        tensorforge::VectorT<float, 4> v333_acc{};
        float v340_data = glb_m0[v78_a];
        tensorforge::VectorT<float, 4> v341_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v340_data, v333_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v342_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v340_data, v341_acc, 3, 0, 2);
        float v344_data = glb_m0[v83_a];
        tensorforge::VectorT<float, 4> v345_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v344_data, v342_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v346_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v344_data, v345_acc, 3, 0, 2);
        float v348_data = glb_m0[v87_a];
        tensorforge::VectorT<float, 4> v349_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v348_data, v346_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v350_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v348_data, v349_acc, 3, 1, 2);
        float v352_data = glb_m0[v91_a];
        tensorforge::VectorT<float, 4> v353_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v352_data, v350_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v354_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v352_data, v353_acc, 3, 1, 2);
        float v356_data = glb_m0[v95_a];
        tensorforge::VectorT<float, 4> v357_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v356_data, v354_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v358_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v356_data, v357_acc, 3, 2, 2);
        float v360_data = glb_m0[v99_a];
        tensorforge::VectorT<float, 4> v361_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v360_data, v358_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v362_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v360_data, v361_acc, 3, 2, 2);
        float v364_data = glb_m0[v103_a];
        tensorforge::VectorT<float, 4> v365_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v364_data, v362_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v366_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v364_data, v365_acc, 3, 3, 2);
        float v368_data = glb_m0[v107_a];
        tensorforge::VectorT<float, 4> v369_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v368_data, v366_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v370_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v368_data, v369_acc, 3, 3, 2);
        float v372_data = glb_m0[v111_a];
        tensorforge::VectorT<float, 4> v373_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v372_data, v370_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v374_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v372_data, v373_acc, 3, 4, 2);
        float v376_data = glb_m0[v115_a];
        tensorforge::VectorT<float, 4> v377_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v376_data, v374_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v378_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v376_data, v377_acc, 3, 4, 2);
        float v380_data = glb_m0[v119_a];
        tensorforge::VectorT<float, 4> v381_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v380_data, v378_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v382_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v380_data, v381_acc, 3, 5, 2);
        float v384_data = glb_m0[v123_a];
        tensorforge::VectorT<float, 4> v385_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v384_data, v382_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v386_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v384_data, v385_acc, 3, 5, 2);
        float v388_data = glb_m0[v127_a];
        tensorforge::VectorT<float, 4> v389_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v388_data, v386_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v390_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v388_data, v389_acc, 3, 6, 2);
        float v392_data = glb_m0[v131_a];
        tensorforge::VectorT<float, 4> v393_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v392_data, v390_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v394_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v392_data, v393_acc, 3, 6, 2);
        float v396_data = glb_m0[v135_a];
        tensorforge::VectorT<float, 4> v397_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v396_data, v394_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v398_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v396_data, v397_acc, 3, 7, 2);
        float v400_data = glb_m0[v139_a];
        tensorforge::VectorT<float, 4> v401_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v400_data, v398_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v402_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v400_data, v401_acc, 3, 7, 2);
        float v404_data = glb_m0[v143_a];
        tensorforge::VectorT<float, 4> v405_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v404_data, v402_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v406_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v404_data, v405_acc, 3, 0, 2);
        float v408_data = glb_m0[v147_a];
        tensorforge::VectorT<float, 4> v409_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v408_data, v406_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v410_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v408_data, v409_acc, 3, 0, 2);
        float v412_data = glb_m0[v151_a];
        tensorforge::VectorT<float, 4> v413_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v412_data, v410_acc, 3, 1, 1);
        // r2 = load{g>r}(glb_m3);
        #pragma unroll
        for (int32_t v814_i1 = 0; v814_i1 < 9; ++v814_i1) {
          float v820_data = v819_g ? (__builtin_nontemporal_load(&glb_m3[(v37_lead + (v814_i1 * 9))])) : (0.0f);
          r2[v814_i1] = v820_data;
        }
        tensorforge::VectorT<float, 4> v414_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v412_data, v413_acc, 3, 1, 2);
        float v416_data = glb_m0[v155_a];
        tensorforge::VectorT<float, 4> v417_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v416_data, v414_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v418_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v416_data, v417_acc, 3, 1, 2);
        float v420_data = glb_m0[v159_a];
        tensorforge::VectorT<float, 4> v421_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v420_data, v418_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v422_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v420_data, v421_acc, 3, 2, 2);
        float v424_data = glb_m0[v163_a];
        tensorforge::VectorT<float, 4> v425_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v424_data, v422_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v426_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v424_data, v425_acc, 3, 2, 2);
        float v428_data = glb_m0[v167_a];
        tensorforge::VectorT<float, 4> v429_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v428_data, v426_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v430_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v428_data, v429_acc, 3, 3, 2);
        float v432_data = glb_m0[v171_a];
        tensorforge::VectorT<float, 4> v433_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v432_data, v430_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v434_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v432_data, v433_acc, 3, 3, 2);
        float v436_data = glb_m0[v175_a];
        tensorforge::VectorT<float, 4> v437_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v436_data, v434_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v438_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v436_data, v437_acc, 3, 4, 2);
        float v440_data = glb_m0[v179_a];
        tensorforge::VectorT<float, 4> v441_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v440_data, v438_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v442_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v440_data, v441_acc, 3, 4, 2);
        float v444_data = glb_m0[v183_a];
        tensorforge::VectorT<float, 4> v445_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v444_data, v442_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v446_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v444_data, v445_acc, 3, 5, 2);
        float v448_data = glb_m0[v187_a];
        tensorforge::VectorT<float, 4> v449_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v448_data, v446_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v450_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v448_data, v449_acc, 3, 5, 2);
        r1[8] = (v450_acc[0]);
        r1[10] = (v450_acc[1]);
        r1[12] = (v450_acc[2]);
        r1[14] = (v450_acc[3]);
        tensorforge::VectorT<float, 4> v455_acc{};
        float v462_data = glb_m0[v200_a];
        tensorforge::VectorT<float, 4> v463_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v462_data, v455_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v464_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v462_data, v463_acc, 3, 0, 2);
        float v466_data = glb_m0[v205_a];
        tensorforge::VectorT<float, 4> v467_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v466_data, v464_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v468_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v466_data, v467_acc, 3, 0, 2);
        float v470_data = glb_m0[v209_a];
        tensorforge::VectorT<float, 4> v471_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v470_data, v468_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v472_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v470_data, v471_acc, 3, 1, 2);
        float v474_data = glb_m0[v213_a];
        tensorforge::VectorT<float, 4> v475_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v474_data, v472_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v476_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v474_data, v475_acc, 3, 1, 2);
        float v478_data = glb_m0[v217_a];
        tensorforge::VectorT<float, 4> v479_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v478_data, v476_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v480_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v478_data, v479_acc, 3, 2, 2);
        float v482_data = glb_m0[v221_a];
        tensorforge::VectorT<float, 4> v483_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v482_data, v480_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v484_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v482_data, v483_acc, 3, 2, 2);
        float v486_data = glb_m0[v225_a];
        tensorforge::VectorT<float, 4> v487_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v486_data, v484_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v488_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v486_data, v487_acc, 3, 3, 2);
        float v490_data = glb_m0[v229_a];
        tensorforge::VectorT<float, 4> v491_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v490_data, v488_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v492_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v490_data, v491_acc, 3, 3, 2);
        float v494_data = glb_m0[v233_a];
        tensorforge::VectorT<float, 4> v495_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v494_data, v492_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v496_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v494_data, v495_acc, 3, 4, 2);
        float v498_data = glb_m0[v237_a];
        tensorforge::VectorT<float, 4> v499_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v498_data, v496_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v500_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v498_data, v499_acc, 3, 4, 2);
        float v502_data = glb_m0[v241_a];
        tensorforge::VectorT<float, 4> v503_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v502_data, v500_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v504_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v502_data, v503_acc, 3, 5, 2);
        float v506_data = glb_m0[v245_a];
        tensorforge::VectorT<float, 4> v507_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v506_data, v504_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v508_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v506_data, v507_acc, 3, 5, 2);
        float v510_data = glb_m0[v249_a];
        tensorforge::VectorT<float, 4> v511_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v510_data, v508_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v512_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v510_data, v511_acc, 3, 6, 2);
        float v514_data = glb_m0[v253_a];
        tensorforge::VectorT<float, 4> v515_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v514_data, v512_acc, 3, 6, 1);
        tensorforge::VectorT<float, 4> v516_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v514_data, v515_acc, 3, 6, 2);
        float v518_data = glb_m0[v257_a];
        tensorforge::VectorT<float, 4> v519_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v321_tp, v518_data, v516_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v520_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v322_tp, v518_data, v519_acc, 3, 7, 2);
        float v522_data = glb_m0[v261_a];
        tensorforge::VectorT<float, 4> v523_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v323_tp, v522_data, v520_acc, 3, 7, 1);
        tensorforge::VectorT<float, 4> v524_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v324_tp, v522_data, v523_acc, 3, 7, 2);
        float v526_data = glb_m0[v265_a];
        tensorforge::VectorT<float, 4> v527_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v526_data, v524_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v528_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v526_data, v527_acc, 3, 0, 2);
        float v530_data = glb_m0[v269_a];
        tensorforge::VectorT<float, 4> v531_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v530_data, v528_acc, 3, 0, 1);
        tensorforge::VectorT<float, 4> v532_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v530_data, v531_acc, 3, 0, 2);
        float v534_data = glb_m0[v273_a];
        tensorforge::VectorT<float, 4> v535_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v534_data, v532_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v536_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v534_data, v535_acc, 3, 1, 2);
        float v538_data = glb_m0[v277_a];
        tensorforge::VectorT<float, 4> v539_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v538_data, v536_acc, 3, 1, 1);
        tensorforge::VectorT<float, 4> v540_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v538_data, v539_acc, 3, 1, 2);
        float v542_data = glb_m0[v281_a];
        tensorforge::VectorT<float, 4> v543_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v542_data, v540_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v544_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v542_data, v543_acc, 3, 2, 2);
        float v546_data = glb_m0[v285_a];
        tensorforge::VectorT<float, 4> v547_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v546_data, v544_acc, 3, 2, 1);
        tensorforge::VectorT<float, 4> v548_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v546_data, v547_acc, 3, 2, 2);
        float v550_data = glb_m0[v289_a];
        tensorforge::VectorT<float, 4> v551_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v550_data, v548_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v552_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v550_data, v551_acc, 3, 3, 2);
        float v554_data = glb_m0[v293_a];
        tensorforge::VectorT<float, 4> v555_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v554_data, v552_acc, 3, 3, 1);
        tensorforge::VectorT<float, 4> v556_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v554_data, v555_acc, 3, 3, 2);
        float v558_data = glb_m0[v297_a];
        tensorforge::VectorT<float, 4> v559_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v558_data, v556_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v560_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v558_data, v559_acc, 3, 4, 2);
        float v562_data = glb_m0[v301_a];
        tensorforge::VectorT<float, 4> v563_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v562_data, v560_acc, 3, 4, 1);
        tensorforge::VectorT<float, 4> v564_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v562_data, v563_acc, 3, 4, 2);
        float v566_data = glb_m0[v305_a];
        tensorforge::VectorT<float, 4> v567_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v329_tp, v566_data, v564_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v568_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v330_tp, v566_data, v567_acc, 3, 5, 2);
        float v570_data = glb_m0[v309_a];
        tensorforge::VectorT<float, 4> v571_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v331_tp, v570_data, v568_acc, 3, 5, 1);
        tensorforge::VectorT<float, 4> v572_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v332_tp, v570_data, v571_acc, 3, 5, 2);
        r1[9] = (v572_acc[0]);
        r1[11] = (v572_acc[1]);
        r1[13] = (v572_acc[2]);
        r1[15] = (v572_acc[3]);
        float v580_data = glb_m0[v37_lead];
        float v584_data = glb_m0[v49_lead];
        float v586_data = glb_m0[v585_a];
        float v588_data = glb_m0[v587_a];
        float v590_data = glb_m0[v589_a];
        float v592_data = glb_m0[v591_a];
        float v594_data = glb_m0[v593_a];
        float v596_data = glb_m0[v595_a];
        float v598_data = glb_m0[v597_a];
        float v600_data = glb_m0[v599_a];
        float v602_data = glb_m0[v601_a];
        float v604_data = glb_m0[v603_a];
        float v606_data = glb_m0[v605_a];
        float v608_data = glb_m0[v607_a];
        float v610_data = glb_m0[v609_a];
        float v612_data = glb_m0[v611_a];
        float v614_data = glb_m0[v613_a];
        float v616_data = glb_m0[v615_a];
        float v618_data = glb_m0[v617_a];
        float v620_data = glb_m0[v619_a];
        float v622_data = glb_m0[v621_a];
        float v624_data = glb_m0[v623_a];
        float v626_data = glb_m0[v625_a];
        float v628_data = glb_m0[v627_a];
        float v630_data = glb_m0[v629_a];
        float v632_data = glb_m0[v631_a];
        float v634_data = glb_m0[v633_a];
        float v636_data = glb_m0[v635_a];
        float v638_data = glb_m0[v637_a];
        float v640_data = glb_m0[v639_a];
        float v642_data = glb_m0[v641_a];
        float v644_data = glb_m0[v643_a];
        float v646_data = glb_m0[v645_a];
        float v648_data = glb_m0[v647_a];
        float v650_data = glb_m0[v649_a];
        float v652_data = glb_m0[v651_a];
        float v654_data = glb_m0[v653_a];
        float v656_data = glb_m0[v655_a];
        float v658_data = glb_m0[v657_a];
        float v660_data = glb_m0[v659_a];
        float v662_data = glb_m0[v661_a];
        float v664_data = glb_m0[v663_a];
        float v666_data = glb_m0[v665_a];
        float v668_data = glb_m0[v667_a];
        float v670_data = glb_m0[v669_a];
        float v672_data = glb_m0[v671_a];
        float v674_data = glb_m0[v673_a];
        float v676_data = glb_m0[v675_a];
        float v678_data = glb_m0[v677_a];
        float v680_data = glb_m0[v679_a];
        float v682_data = glb_m0[v681_a];
        float v684_data = glb_m0[v683_a];
        float v686_data = glb_m0[v685_a];
        float v688_data = glb_m0[v687_a];
        float v690_data = glb_m0[v689_a];
        float v692_data = glb_m0[v691_a];
        float v694_data = glb_m0[v693_a];
        float v696_data = glb_m0[v695_a];
        float v698_data = glb_m0[v697_a];
        float v700_data = glb_m0[v699_a];
        float v702_data = glb_m0[v701_a];
        float v704_data = glb_m0[v703_a];
        float v706_data = glb_m0[v705_a];
        float v708_data = glb_m0[v707_a];
        float v710_data = glb_m0[v709_a];
        float v712_data = glb_m0[v711_a];
        float v714_data = glb_m0[v713_a];
        float v716_data = glb_m0[v715_a];
        float v718_data = glb_m0[v717_a];
        float v720_data = glb_m0[v719_a];
        float v722_data = glb_m0[v721_a];
        float v724_data = glb_m0[v723_a];
        float v726_data = glb_m0[v725_a];
        float v728_data = glb_m0[v727_a];
        float v730_data = glb_m0[v729_a];
        float v732_data = glb_m0[v731_a];
        float v734_data = glb_m0[v733_a];
        float v736_data = glb_m0[v735_a];
        float v738_data = glb_m0[v737_a];
        float v740_data = glb_m0[v739_a];
        float v742_data = glb_m0[v741_a];
        float v744_data = glb_m0[v743_a];
        float v746_data = glb_m0[v745_a];
        float v748_data = glb_m0[v747_a];
        float v750_data = glb_m0[v749_a];
        float v752_data = glb_m0[v751_a];
        float v754_data = glb_m0[v753_a];
        float v756_data = glb_m0[v755_a];
        float v758_data = glb_m0[v757_a];
        float v760_data = glb_m0[v759_a];
        float v762_data = glb_m0[v761_a];
        float v764_data = glb_m0[v763_a];
        float v766_data = glb_m0[v765_a];
        float v768_data = glb_m0[v767_a];
        float v770_data = glb_m0[v769_a];
        float v772_data = glb_m0[v771_a];
        float v774_data = glb_m0[v773_a];
        float v776_data = glb_m0[v775_a];
        float v778_data = glb_m0[v777_a];
        float v780_data = glb_m0[v779_a];
        float v782_data = glb_m0[v781_a];
        float v784_data = glb_m0[v783_a];
        float v786_data = glb_m0[v785_a];
        float v788_data = glb_m0[v787_a];
        float v790_data = glb_m0[v789_a];
        float v792_data = glb_m0[v791_a];
        float v794_data = glb_m0[v793_a];
        float v796_data = glb_m0[v795_a];
        float v798_data = glb_m0[v797_a];
        float v800_data = glb_m0[v799_a];
        float v802_data = glb_m0[v801_a];
        float v804_data = glb_m0[v803_a];
        float v805_acc{};
        float v806_acc{};
        float v807_data = r0[16];
        float v808_data = r0[17];
        float v809_bc = tensorforge::broadcast<32, 16, 0>(v807_data);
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
        "v_fmac_f32_dpp %0, %2, %21 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %22 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %23 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %24 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %25 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %26 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %27 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %28 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %29 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %30 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %31 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %32 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %33 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %34 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\t"
        : "+&v"(v805_acc), "+&v"(v806_acc)
        : "v"(v809_bc), "v"(v580_data), "v"(v584_data), "v"(v586_data), "v"(v588_data), "v"(v590_data), "v"(v592_data), "v"(v594_data), "v"(v596_data), "v"(v598_data), "v"(v600_data), "v"(v602_data), "v"(v604_data), "v"(v606_data), "v"(v608_data), "v"(v610_data), "v"(v612_data), "v"(v614_data), "v"(v616_data), "v"(v618_data), "v"(v620_data), "v"(v622_data), "v"(v624_data), "v"(v626_data), "v"(v628_data), "v"(v630_data), "v"(v632_data), "v"(v634_data), "v"(v636_data), "v"(v638_data), "v"(v640_data), "v"(v642_data), "v"(v644_data)
        );
        float v810_bc = tensorforge::broadcast<32, 16, 1>(v807_data);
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
        "v_fmac_f32_dpp %0, %2, %21 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %22 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %23 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %24 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %25 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %26 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %27 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %28 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %29 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %30 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %31 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %32 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %33 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %34 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\t"
        : "+&v"(v805_acc), "+&v"(v806_acc)
        : "v"(v810_bc), "v"(v646_data), "v"(v648_data), "v"(v650_data), "v"(v652_data), "v"(v654_data), "v"(v656_data), "v"(v658_data), "v"(v660_data), "v"(v662_data), "v"(v664_data), "v"(v666_data), "v"(v668_data), "v"(v670_data), "v"(v672_data), "v"(v674_data), "v"(v676_data), "v"(v678_data), "v"(v680_data), "v"(v682_data), "v"(v684_data), "v"(v686_data), "v"(v688_data), "v"(v690_data), "v"(v692_data), "v"(v694_data), "v"(v696_data), "v"(v698_data), "v"(v700_data), "v"(v702_data), "v"(v704_data), "v"(v706_data), "v"(v708_data)
        );
        float v811_bc = tensorforge::broadcast<32, 16, 0>(v808_data);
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
        "v_fmac_f32_dpp %0, %2, %21 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %22 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %23 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %24 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %25 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %26 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %27 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %28 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %29 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %30 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %31 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %32 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %0, %2, %33 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_fmac_f32_dpp %1, %2, %34 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\t"
        : "+&v"(v805_acc), "+&v"(v806_acc)
        : "v"(v811_bc), "v"(v710_data), "v"(v712_data), "v"(v714_data), "v"(v716_data), "v"(v718_data), "v"(v720_data), "v"(v722_data), "v"(v724_data), "v"(v726_data), "v"(v728_data), "v"(v730_data), "v"(v732_data), "v"(v734_data), "v"(v736_data), "v"(v738_data), "v"(v740_data), "v"(v742_data), "v"(v744_data), "v"(v746_data), "v"(v748_data), "v"(v750_data), "v"(v752_data), "v"(v754_data), "v"(v756_data), "v"(v758_data), "v"(v760_data), "v"(v762_data), "v"(v764_data), "v"(v766_data), "v"(v768_data), "v"(v770_data), "v"(v772_data)
        );
        float v812_bc = tensorforge::broadcast<32, 16, 1>(v808_data);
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
        "s_nop 1\n\t"
        : "+&v"(v805_acc), "+&v"(v806_acc)
        : "v"(v812_bc), "v"(v774_data), "v"(v776_data), "v"(v778_data), "v"(v780_data), "v"(v782_data), "v"(v784_data), "v"(v786_data), "v"(v788_data), "v"(v790_data), "v"(v792_data), "v"(v794_data), "v"(v796_data), "v"(v798_data), "v"(v800_data), "v"(v802_data), "v"(v804_data)
        );
        r1[16] = v805_acc;
        r1[17] = v806_acc;
        float r3[18]{};
        // r3 = +(r1 * r2) + None
        // [(0, 56), (0, 9)] [(0, 9)]
        float v823_data = r2[0];
        float v824_data = r2[1];
        float v825_data = r2[2];
        float v826_data = r2[3];
        float v827_tp{};
        float v828_tp{};
        float v829_tp{};
        float v830_tp{};
        tensorforge::transpose4x4b32(v827_tp, v828_tp, v829_tp, v830_tp, v823_data, v824_data, v825_data, v826_data);
        tensorforge::VectorT<float, 4> v831_acc{};
        float v832_data = r1[0];
        float v833_data = r1[2];
        float v834_data = r1[4];
        float v835_data = r1[6];
        tensorforge::VectorT<float, 4> v836_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v827_tp, v832_data, v831_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v837_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v828_tp, v833_data, v836_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v838_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v829_tp, v834_data, v837_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v839_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v830_tp, v835_data, v838_acc, 3, 0, 0);
        float v840_data = r1[8];
        float v841_data = r1[10];
        float v842_data = r1[12];
        float v843_data = r1[14];
        tensorforge::VectorT<float, 4> v844_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v827_tp, v840_data, v839_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v845_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v828_tp, v841_data, v844_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v846_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v829_tp, v842_data, v845_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v847_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v830_tp, v843_data, v846_acc, 3, 1, 0);
        float v848_data = r1[16];
        tensorforge::VectorT<float, 4> v850_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v827_tp, v848_data, v847_acc, 3, 2, 0);
        r3[0] = (v850_acc[0]);
        r3[2] = (v850_acc[1]);
        r3[4] = (v850_acc[2]);
        r3[6] = (v850_acc[3]);
        tensorforge::VectorT<float, 4> v855_acc{};
        float v856_data = r1[1];
        float v857_data = r1[3];
        float v858_data = r1[5];
        float v859_data = r1[7];
        tensorforge::VectorT<float, 4> v860_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v827_tp, v856_data, v855_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v861_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v828_tp, v857_data, v860_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v862_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v829_tp, v858_data, v861_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v863_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v830_tp, v859_data, v862_acc, 3, 0, 0);
        float v864_data = r1[9];
        float v865_data = r1[11];
        float v866_data = r1[13];
        float v867_data = r1[15];
        tensorforge::VectorT<float, 4> v868_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v827_tp, v864_data, v863_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v869_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v828_tp, v865_data, v868_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v870_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v829_tp, v866_data, v869_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v871_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v830_tp, v867_data, v870_acc, 3, 1, 0);
        float v872_data = r1[17];
        tensorforge::VectorT<float, 4> v874_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v827_tp, v872_data, v871_acc, 3, 2, 0);
        r3[1] = (v874_acc[0]);
        r3[3] = (v874_acc[1]);
        r3[5] = (v874_acc[2]);
        r3[7] = (v874_acc[3]);
        float v879_data = r2[4];
        float v880_data = r2[5];
        float v881_data = r2[6];
        float v882_data = r2[7];
        float v883_tp{};
        float v884_tp{};
        float v885_tp{};
        float v886_tp{};
        tensorforge::transpose4x4b32(v883_tp, v884_tp, v885_tp, v886_tp, v879_data, v880_data, v881_data, v882_data);
        tensorforge::VectorT<float, 4> v887_acc{};
        tensorforge::VectorT<float, 4> v892_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v883_tp, v832_data, v887_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v893_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v884_tp, v833_data, v892_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v894_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v885_tp, v834_data, v893_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v895_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v886_tp, v835_data, v894_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v900_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v883_tp, v840_data, v895_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v901_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v884_tp, v841_data, v900_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v902_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v885_tp, v842_data, v901_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v903_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v886_tp, v843_data, v902_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v906_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v883_tp, v848_data, v903_acc, 3, 2, 0);
        r3[8] = (v906_acc[0]);
        r3[10] = (v906_acc[1]);
        r3[12] = (v906_acc[2]);
        r3[14] = (v906_acc[3]);
        tensorforge::VectorT<float, 4> v911_acc{};
        tensorforge::VectorT<float, 4> v916_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v883_tp, v856_data, v911_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v917_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v884_tp, v857_data, v916_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v918_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v885_tp, v858_data, v917_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v919_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v886_tp, v859_data, v918_acc, 3, 0, 0);
        tensorforge::VectorT<float, 4> v924_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v883_tp, v864_data, v919_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v925_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v884_tp, v865_data, v924_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v926_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v885_tp, v866_data, v925_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v927_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v886_tp, v867_data, v926_acc, 3, 1, 0);
        tensorforge::VectorT<float, 4> v930_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v883_tp, v872_data, v927_acc, 3, 2, 0);
        r3[9] = (v930_acc[0]);
        r3[11] = (v930_acc[1]);
        r3[13] = (v930_acc[2]);
        r3[15] = (v930_acc[3]);
        float v953_acc{};
        float v954_acc{};
        float v955_data = r2[8];
        float v956_bc = tensorforge::broadcast<32, 16, 0>(v955_data);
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
        : "+&v"(v953_acc), "+&v"(v954_acc)
        : "v"(v956_bc), "v"(v832_data), "v"(v856_data), "v"(v833_data), "v"(v857_data), "v"(v834_data), "v"(v858_data), "v"(v835_data), "v"(v859_data), "v"(v840_data), "v"(v864_data), "v"(v841_data), "v"(v865_data), "v"(v842_data), "v"(v866_data), "v"(v843_data), "v"(v867_data), "v"(v848_data), "v"(v872_data)
        );
        r3[16] = v953_acc;
        r3[17] = v954_acc;
        float r4[18]{};
        float r5[9]{};
        float r6[18]{};
        const float *const peel_v1Table = (0 == 0) ? (const float *)glb_m5 : (0 == 1) ? (const float *)glb_m7 : (const float *)glb_m9;
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_v1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)peel_v1Table;
        // r5 = load{g>r}(peel_glb_v1);
        #pragma unroll
        for (int32_t v1974_i1 = 0; v1974_i1 < 9; ++v1974_i1) {
          float v1977_data = v819_g ? (__builtin_nontemporal_load(&peel_glb_v1[(v37_lead + (v1974_i1 * 9))])) : (0.0f);
          r5[v1974_i1] = v1977_data;
        }
        // r0 = load{g>r}(wrap_glb_m1);
        #pragma unroll
        for (int32_t v2008_i0 = 0; v2008_i0 < 1; ++v2008_i0) {
          int32_t v2010_lead = v37_lead + (v2008_i0 * 32);
          #pragma unroll
          for (int32_t v2011_i1 = 0; v2011_i1 < 9; ++v2011_i1) {
            float v2014_data = __builtin_nontemporal_load(&wrap_glb_m1[(v2010_lead + (v2011_i1 * 56))]);
            r0[(v2008_i0 + (v2011_i1 * 2))] = v2014_data;
          }
        }
        #pragma unroll
        for (int32_t v2017_i1 = 0; v2017_i1 < 9; ++v2017_i1) {
          float v2020_data = v52_g ? (__builtin_nontemporal_load(&wrap_glb_m1[(v49_lead + (v2017_i1 * 56))])) : (0.0f);
          r0[(1 + (v2017_i1 * 2))] = v2020_data;
        }
        for (int32_t batchIdv14 = 0; batchIdv14 < 3; ++batchIdv14) {
          int32_t v1967_tripAhead = batchIdv14 + 1;
          int32_t v1969_trip = (v1967_tripAhead < 3) ? v1967_tripAhead : batchIdv14;
          const float *const wrap_v1Table = (v1969_trip == 0) ? (const float *)glb_m5 : (v1969_trip == 1) ? (const float *)glb_m7 : (const float *)glb_m9;
          tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_v1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)wrap_v1Table;
          const float *const v0Table = (batchIdv14 == 0) ? (const float *)m4 : (batchIdv14 == 1) ? (const float *)m6 : (const float *)m8;
          tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace> const glb_v0 = (tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace>)v0Table;
          // ir4 = +(glb_v0 * r0)
          // [(0, 56), (0, 9)] [(0, 56)]
          float ir4[18]{};
          float v970_tp{};
          float v971_tp{};
          float v972_tp{};
          float v973_tp{};
          tensorforge::transpose4x4b32(v970_tp, v971_tp, v972_tp, v973_tp, v57_data, v58_data, v59_data, v60_data);
          float v978_tp{};
          float v979_tp{};
          float v980_tp{};
          float v981_tp{};
          tensorforge::transpose4x4b32(v978_tp, v979_tp, v980_tp, v981_tp, v65_data, v66_data, v67_data, v68_data);
          tensorforge::VectorT<float, 4> v982_acc{};
          float v989_data = glb_v0[v78_a];
          tensorforge::VectorT<float, 4> v990_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v989_data, v982_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v991_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v989_data, v990_acc, 3, 0, 2);
          float v993_data = glb_v0[v83_a];
          tensorforge::VectorT<float, 4> v994_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v993_data, v991_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v995_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v993_data, v994_acc, 3, 0, 2);
          float v997_data = glb_v0[v87_a];
          tensorforge::VectorT<float, 4> v998_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v997_data, v995_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v999_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v997_data, v998_acc, 3, 1, 2);
          float v1001_data = glb_v0[v91_a];
          tensorforge::VectorT<float, 4> v1002_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1001_data, v999_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1003_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1001_data, v1002_acc, 3, 1, 2);
          float v1005_data = glb_v0[v95_a];
          tensorforge::VectorT<float, 4> v1006_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1005_data, v1003_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1007_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1005_data, v1006_acc, 3, 2, 2);
          float v1009_data = glb_v0[v99_a];
          tensorforge::VectorT<float, 4> v1010_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1009_data, v1007_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1011_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1009_data, v1010_acc, 3, 2, 2);
          float v1013_data = glb_v0[v103_a];
          tensorforge::VectorT<float, 4> v1014_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1013_data, v1011_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1015_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1013_data, v1014_acc, 3, 3, 2);
          float v1017_data = glb_v0[v107_a];
          tensorforge::VectorT<float, 4> v1018_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1017_data, v1015_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1019_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1017_data, v1018_acc, 3, 3, 2);
          float v1021_data = glb_v0[v111_a];
          tensorforge::VectorT<float, 4> v1022_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1021_data, v1019_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1023_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1021_data, v1022_acc, 3, 4, 2);
          float v1025_data = glb_v0[v115_a];
          tensorforge::VectorT<float, 4> v1026_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1025_data, v1023_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1027_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1025_data, v1026_acc, 3, 4, 2);
          float v1029_data = glb_v0[v119_a];
          tensorforge::VectorT<float, 4> v1030_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1029_data, v1027_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1031_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1029_data, v1030_acc, 3, 5, 2);
          float v1033_data = glb_v0[v123_a];
          tensorforge::VectorT<float, 4> v1034_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1033_data, v1031_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1035_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1033_data, v1034_acc, 3, 5, 2);
          float v1037_data = glb_v0[v127_a];
          tensorforge::VectorT<float, 4> v1038_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1037_data, v1035_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1039_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1037_data, v1038_acc, 3, 6, 2);
          float v1041_data = glb_v0[v131_a];
          tensorforge::VectorT<float, 4> v1042_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1041_data, v1039_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1043_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1041_data, v1042_acc, 3, 6, 2);
          float v1045_data = glb_v0[v135_a];
          tensorforge::VectorT<float, 4> v1046_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1045_data, v1043_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1047_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1045_data, v1046_acc, 3, 7, 2);
          float v1049_data = glb_v0[v139_a];
          tensorforge::VectorT<float, 4> v1050_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1049_data, v1047_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1051_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1049_data, v1050_acc, 3, 7, 2);
          float v1053_data = glb_v0[v143_a];
          tensorforge::VectorT<float, 4> v1054_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1053_data, v1051_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1055_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1053_data, v1054_acc, 3, 0, 2);
          float v1057_data = glb_v0[v147_a];
          tensorforge::VectorT<float, 4> v1058_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1057_data, v1055_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1059_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1057_data, v1058_acc, 3, 0, 2);
          float v1061_data = glb_v0[v151_a];
          tensorforge::VectorT<float, 4> v1062_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1061_data, v1059_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1063_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1061_data, v1062_acc, 3, 1, 2);
          float v1065_data = glb_v0[v155_a];
          tensorforge::VectorT<float, 4> v1066_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1065_data, v1063_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1067_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1065_data, v1066_acc, 3, 1, 2);
          float v1069_data = glb_v0[v159_a];
          tensorforge::VectorT<float, 4> v1070_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1069_data, v1067_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1071_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1069_data, v1070_acc, 3, 2, 2);
          float v1073_data = glb_v0[v163_a];
          tensorforge::VectorT<float, 4> v1074_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1073_data, v1071_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1075_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1073_data, v1074_acc, 3, 2, 2);
          float v1077_data = glb_v0[v167_a];
          tensorforge::VectorT<float, 4> v1078_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1077_data, v1075_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1079_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1077_data, v1078_acc, 3, 3, 2);
          float v1081_data = glb_v0[v171_a];
          tensorforge::VectorT<float, 4> v1082_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1081_data, v1079_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1083_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1081_data, v1082_acc, 3, 3, 2);
          float v1085_data = glb_v0[v175_a];
          tensorforge::VectorT<float, 4> v1086_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1085_data, v1083_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1087_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1085_data, v1086_acc, 3, 4, 2);
          float v1089_data = glb_v0[v179_a];
          tensorforge::VectorT<float, 4> v1090_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1089_data, v1087_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1091_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1089_data, v1090_acc, 3, 4, 2);
          float v1093_data = glb_v0[v183_a];
          tensorforge::VectorT<float, 4> v1094_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1093_data, v1091_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1095_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1093_data, v1094_acc, 3, 5, 2);
          float v1097_data = glb_v0[v187_a];
          tensorforge::VectorT<float, 4> v1098_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1097_data, v1095_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1099_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1097_data, v1098_acc, 3, 5, 2);
          ir4[0] = (v1099_acc[0]);
          ir4[2] = (v1099_acc[1]);
          ir4[4] = (v1099_acc[2]);
          ir4[6] = (v1099_acc[3]);
          tensorforge::VectorT<float, 4> v1104_acc{};
          float v1111_data = glb_v0[v200_a];
          tensorforge::VectorT<float, 4> v1112_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1111_data, v1104_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1113_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1111_data, v1112_acc, 3, 0, 2);
          float v1115_data = glb_v0[v205_a];
          tensorforge::VectorT<float, 4> v1116_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1115_data, v1113_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1117_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1115_data, v1116_acc, 3, 0, 2);
          float v1119_data = glb_v0[v209_a];
          tensorforge::VectorT<float, 4> v1120_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1119_data, v1117_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1121_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1119_data, v1120_acc, 3, 1, 2);
          float v1123_data = glb_v0[v213_a];
          tensorforge::VectorT<float, 4> v1124_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1123_data, v1121_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1125_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1123_data, v1124_acc, 3, 1, 2);
          float v1127_data = glb_v0[v217_a];
          tensorforge::VectorT<float, 4> v1128_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1127_data, v1125_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1129_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1127_data, v1128_acc, 3, 2, 2);
          float v1131_data = glb_v0[v221_a];
          tensorforge::VectorT<float, 4> v1132_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1131_data, v1129_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1133_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1131_data, v1132_acc, 3, 2, 2);
          float v1135_data = glb_v0[v225_a];
          tensorforge::VectorT<float, 4> v1136_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1135_data, v1133_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1137_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1135_data, v1136_acc, 3, 3, 2);
          float v1139_data = glb_v0[v229_a];
          tensorforge::VectorT<float, 4> v1140_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1139_data, v1137_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1141_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1139_data, v1140_acc, 3, 3, 2);
          float v1143_data = glb_v0[v233_a];
          tensorforge::VectorT<float, 4> v1144_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1143_data, v1141_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1145_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1143_data, v1144_acc, 3, 4, 2);
          float v1147_data = glb_v0[v237_a];
          tensorforge::VectorT<float, 4> v1148_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1147_data, v1145_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1149_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1147_data, v1148_acc, 3, 4, 2);
          float v1151_data = glb_v0[v241_a];
          tensorforge::VectorT<float, 4> v1152_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1151_data, v1149_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1153_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1151_data, v1152_acc, 3, 5, 2);
          float v1155_data = glb_v0[v245_a];
          tensorforge::VectorT<float, 4> v1156_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1155_data, v1153_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1157_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1155_data, v1156_acc, 3, 5, 2);
          float v1159_data = glb_v0[v249_a];
          tensorforge::VectorT<float, 4> v1160_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1159_data, v1157_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1161_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1159_data, v1160_acc, 3, 6, 2);
          float v1163_data = glb_v0[v253_a];
          tensorforge::VectorT<float, 4> v1164_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1163_data, v1161_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1165_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1163_data, v1164_acc, 3, 6, 2);
          float v1167_data = glb_v0[v257_a];
          tensorforge::VectorT<float, 4> v1168_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v970_tp, v1167_data, v1165_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1169_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v971_tp, v1167_data, v1168_acc, 3, 7, 2);
          float v1171_data = glb_v0[v261_a];
          tensorforge::VectorT<float, 4> v1172_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v972_tp, v1171_data, v1169_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1173_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v973_tp, v1171_data, v1172_acc, 3, 7, 2);
          float v1175_data = glb_v0[v265_a];
          tensorforge::VectorT<float, 4> v1176_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1175_data, v1173_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1177_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1175_data, v1176_acc, 3, 0, 2);
          float v1179_data = glb_v0[v269_a];
          tensorforge::VectorT<float, 4> v1180_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1179_data, v1177_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1181_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1179_data, v1180_acc, 3, 0, 2);
          float v1183_data = glb_v0[v273_a];
          tensorforge::VectorT<float, 4> v1184_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1183_data, v1181_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1185_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1183_data, v1184_acc, 3, 1, 2);
          float v1187_data = glb_v0[v277_a];
          tensorforge::VectorT<float, 4> v1188_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1187_data, v1185_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1189_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1187_data, v1188_acc, 3, 1, 2);
          float v1191_data = glb_v0[v281_a];
          tensorforge::VectorT<float, 4> v1192_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1191_data, v1189_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1193_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1191_data, v1192_acc, 3, 2, 2);
          float v1195_data = glb_v0[v285_a];
          tensorforge::VectorT<float, 4> v1196_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1195_data, v1193_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1197_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1195_data, v1196_acc, 3, 2, 2);
          float v1199_data = glb_v0[v289_a];
          tensorforge::VectorT<float, 4> v1200_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1199_data, v1197_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1201_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1199_data, v1200_acc, 3, 3, 2);
          float v1203_data = glb_v0[v293_a];
          tensorforge::VectorT<float, 4> v1204_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1203_data, v1201_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1205_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1203_data, v1204_acc, 3, 3, 2);
          float v1207_data = glb_v0[v297_a];
          tensorforge::VectorT<float, 4> v1208_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1207_data, v1205_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1209_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1207_data, v1208_acc, 3, 4, 2);
          float v1211_data = glb_v0[v301_a];
          tensorforge::VectorT<float, 4> v1212_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1211_data, v1209_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1213_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1211_data, v1212_acc, 3, 4, 2);
          float v1215_data = glb_v0[v305_a];
          tensorforge::VectorT<float, 4> v1216_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v978_tp, v1215_data, v1213_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1217_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v979_tp, v1215_data, v1216_acc, 3, 5, 2);
          float v1219_data = glb_v0[v309_a];
          tensorforge::VectorT<float, 4> v1220_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v980_tp, v1219_data, v1217_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1221_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v981_tp, v1219_data, v1220_acc, 3, 5, 2);
          ir4[1] = (v1221_acc[0]);
          ir4[3] = (v1221_acc[1]);
          ir4[5] = (v1221_acc[2]);
          ir4[7] = (v1221_acc[3]);
          float v1230_tp{};
          float v1231_tp{};
          float v1232_tp{};
          float v1233_tp{};
          tensorforge::transpose4x4b32(v1230_tp, v1231_tp, v1232_tp, v1233_tp, v317_data, v318_data, v319_data, v320_data);
          float v1238_tp{};
          float v1239_tp{};
          float v1240_tp{};
          float v1241_tp{};
          tensorforge::transpose4x4b32(v1238_tp, v1239_tp, v1240_tp, v1241_tp, v325_data, v326_data, v327_data, v328_data);
          tensorforge::VectorT<float, 4> v1242_acc{};
          float v1249_data = glb_v0[v78_a];
          tensorforge::VectorT<float, 4> v1250_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1249_data, v1242_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1251_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1249_data, v1250_acc, 3, 0, 2);
          float v1253_data = glb_v0[v83_a];
          tensorforge::VectorT<float, 4> v1254_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1253_data, v1251_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1255_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1253_data, v1254_acc, 3, 0, 2);
          float v1257_data = glb_v0[v87_a];
          tensorforge::VectorT<float, 4> v1258_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1257_data, v1255_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1259_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1257_data, v1258_acc, 3, 1, 2);
          float v1261_data = glb_v0[v91_a];
          tensorforge::VectorT<float, 4> v1262_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1261_data, v1259_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1263_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1261_data, v1262_acc, 3, 1, 2);
          float v1265_data = glb_v0[v95_a];
          tensorforge::VectorT<float, 4> v1266_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1265_data, v1263_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1267_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1265_data, v1266_acc, 3, 2, 2);
          float v1269_data = glb_v0[v99_a];
          tensorforge::VectorT<float, 4> v1270_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1269_data, v1267_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1271_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1269_data, v1270_acc, 3, 2, 2);
          float v1273_data = glb_v0[v103_a];
          tensorforge::VectorT<float, 4> v1274_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1273_data, v1271_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1275_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1273_data, v1274_acc, 3, 3, 2);
          float v1277_data = glb_v0[v107_a];
          tensorforge::VectorT<float, 4> v1278_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1277_data, v1275_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1279_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1277_data, v1278_acc, 3, 3, 2);
          float v1281_data = glb_v0[v111_a];
          tensorforge::VectorT<float, 4> v1282_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1281_data, v1279_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1283_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1281_data, v1282_acc, 3, 4, 2);
          float v1285_data = glb_v0[v115_a];
          tensorforge::VectorT<float, 4> v1286_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1285_data, v1283_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1287_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1285_data, v1286_acc, 3, 4, 2);
          float v1289_data = glb_v0[v119_a];
          tensorforge::VectorT<float, 4> v1290_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1289_data, v1287_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1291_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1289_data, v1290_acc, 3, 5, 2);
          float v1293_data = glb_v0[v123_a];
          tensorforge::VectorT<float, 4> v1294_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1293_data, v1291_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1295_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1293_data, v1294_acc, 3, 5, 2);
          float v1297_data = glb_v0[v127_a];
          tensorforge::VectorT<float, 4> v1298_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1297_data, v1295_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1299_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1297_data, v1298_acc, 3, 6, 2);
          float v1301_data = glb_v0[v131_a];
          tensorforge::VectorT<float, 4> v1302_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1301_data, v1299_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1303_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1301_data, v1302_acc, 3, 6, 2);
          float v1305_data = glb_v0[v135_a];
          tensorforge::VectorT<float, 4> v1306_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1305_data, v1303_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1307_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1305_data, v1306_acc, 3, 7, 2);
          float v1309_data = glb_v0[v139_a];
          tensorforge::VectorT<float, 4> v1310_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1309_data, v1307_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1311_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1309_data, v1310_acc, 3, 7, 2);
          float v1313_data = glb_v0[v143_a];
          tensorforge::VectorT<float, 4> v1314_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1313_data, v1311_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1315_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1313_data, v1314_acc, 3, 0, 2);
          float v1317_data = glb_v0[v147_a];
          tensorforge::VectorT<float, 4> v1318_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1317_data, v1315_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1319_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1317_data, v1318_acc, 3, 0, 2);
          float v1321_data = glb_v0[v151_a];
          tensorforge::VectorT<float, 4> v1322_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1321_data, v1319_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1323_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1321_data, v1322_acc, 3, 1, 2);
          float v1325_data = glb_v0[v155_a];
          tensorforge::VectorT<float, 4> v1326_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1325_data, v1323_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1327_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1325_data, v1326_acc, 3, 1, 2);
          float v1329_data = glb_v0[v159_a];
          tensorforge::VectorT<float, 4> v1330_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1329_data, v1327_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1331_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1329_data, v1330_acc, 3, 2, 2);
          float v1333_data = glb_v0[v163_a];
          tensorforge::VectorT<float, 4> v1334_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1333_data, v1331_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1335_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1333_data, v1334_acc, 3, 2, 2);
          float v1337_data = glb_v0[v167_a];
          tensorforge::VectorT<float, 4> v1338_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1337_data, v1335_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1339_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1337_data, v1338_acc, 3, 3, 2);
          float v1341_data = glb_v0[v171_a];
          tensorforge::VectorT<float, 4> v1342_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1341_data, v1339_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1343_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1341_data, v1342_acc, 3, 3, 2);
          float v1345_data = glb_v0[v175_a];
          tensorforge::VectorT<float, 4> v1346_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1345_data, v1343_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1347_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1345_data, v1346_acc, 3, 4, 2);
          float v1349_data = glb_v0[v179_a];
          tensorforge::VectorT<float, 4> v1350_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1349_data, v1347_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1351_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1349_data, v1350_acc, 3, 4, 2);
          float v1353_data = glb_v0[v183_a];
          tensorforge::VectorT<float, 4> v1354_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1353_data, v1351_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1355_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1353_data, v1354_acc, 3, 5, 2);
          float v1357_data = glb_v0[v187_a];
          tensorforge::VectorT<float, 4> v1358_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1357_data, v1355_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1359_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1357_data, v1358_acc, 3, 5, 2);
          ir4[8] = (v1359_acc[0]);
          ir4[10] = (v1359_acc[1]);
          ir4[12] = (v1359_acc[2]);
          ir4[14] = (v1359_acc[3]);
          tensorforge::VectorT<float, 4> v1364_acc{};
          float v1371_data = glb_v0[v200_a];
          tensorforge::VectorT<float, 4> v1372_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1371_data, v1364_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1373_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1371_data, v1372_acc, 3, 0, 2);
          float v1375_data = glb_v0[v205_a];
          tensorforge::VectorT<float, 4> v1376_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1375_data, v1373_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1377_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1375_data, v1376_acc, 3, 0, 2);
          float v1379_data = glb_v0[v209_a];
          tensorforge::VectorT<float, 4> v1380_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1379_data, v1377_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1381_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1379_data, v1380_acc, 3, 1, 2);
          float v1383_data = glb_v0[v213_a];
          tensorforge::VectorT<float, 4> v1384_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1383_data, v1381_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1385_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1383_data, v1384_acc, 3, 1, 2);
          float v1387_data = glb_v0[v217_a];
          tensorforge::VectorT<float, 4> v1388_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1387_data, v1385_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1389_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1387_data, v1388_acc, 3, 2, 2);
          float v1391_data = glb_v0[v221_a];
          tensorforge::VectorT<float, 4> v1392_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1391_data, v1389_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1393_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1391_data, v1392_acc, 3, 2, 2);
          float v1395_data = glb_v0[v225_a];
          tensorforge::VectorT<float, 4> v1396_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1395_data, v1393_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1397_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1395_data, v1396_acc, 3, 3, 2);
          float v1399_data = glb_v0[v229_a];
          tensorforge::VectorT<float, 4> v1400_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1399_data, v1397_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1401_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1399_data, v1400_acc, 3, 3, 2);
          float v1403_data = glb_v0[v233_a];
          tensorforge::VectorT<float, 4> v1404_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1403_data, v1401_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1405_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1403_data, v1404_acc, 3, 4, 2);
          float v1407_data = glb_v0[v237_a];
          tensorforge::VectorT<float, 4> v1408_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1407_data, v1405_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1409_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1407_data, v1408_acc, 3, 4, 2);
          float v1411_data = glb_v0[v241_a];
          tensorforge::VectorT<float, 4> v1412_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1411_data, v1409_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1413_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1411_data, v1412_acc, 3, 5, 2);
          float v1415_data = glb_v0[v245_a];
          tensorforge::VectorT<float, 4> v1416_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1415_data, v1413_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1417_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1415_data, v1416_acc, 3, 5, 2);
          float v1419_data = glb_v0[v249_a];
          tensorforge::VectorT<float, 4> v1420_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1419_data, v1417_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1421_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1419_data, v1420_acc, 3, 6, 2);
          float v1423_data = glb_v0[v253_a];
          tensorforge::VectorT<float, 4> v1424_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1423_data, v1421_acc, 3, 6, 1);
          tensorforge::VectorT<float, 4> v1425_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1423_data, v1424_acc, 3, 6, 2);
          float v1427_data = glb_v0[v257_a];
          tensorforge::VectorT<float, 4> v1428_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1230_tp, v1427_data, v1425_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1429_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1231_tp, v1427_data, v1428_acc, 3, 7, 2);
          float v1431_data = glb_v0[v261_a];
          tensorforge::VectorT<float, 4> v1432_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1232_tp, v1431_data, v1429_acc, 3, 7, 1);
          tensorforge::VectorT<float, 4> v1433_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1233_tp, v1431_data, v1432_acc, 3, 7, 2);
          float v1435_data = glb_v0[v265_a];
          tensorforge::VectorT<float, 4> v1436_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1435_data, v1433_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1437_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1435_data, v1436_acc, 3, 0, 2);
          float v1439_data = glb_v0[v269_a];
          tensorforge::VectorT<float, 4> v1440_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1439_data, v1437_acc, 3, 0, 1);
          tensorforge::VectorT<float, 4> v1441_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1439_data, v1440_acc, 3, 0, 2);
          float v1443_data = glb_v0[v273_a];
          tensorforge::VectorT<float, 4> v1444_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1443_data, v1441_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1445_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1443_data, v1444_acc, 3, 1, 2);
          float v1447_data = glb_v0[v277_a];
          tensorforge::VectorT<float, 4> v1448_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1447_data, v1445_acc, 3, 1, 1);
          tensorforge::VectorT<float, 4> v1449_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1447_data, v1448_acc, 3, 1, 2);
          float v1451_data = glb_v0[v281_a];
          tensorforge::VectorT<float, 4> v1452_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1451_data, v1449_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1453_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1451_data, v1452_acc, 3, 2, 2);
          float v1455_data = glb_v0[v285_a];
          tensorforge::VectorT<float, 4> v1456_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1455_data, v1453_acc, 3, 2, 1);
          tensorforge::VectorT<float, 4> v1457_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1455_data, v1456_acc, 3, 2, 2);
          float v1459_data = glb_v0[v289_a];
          tensorforge::VectorT<float, 4> v1460_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1459_data, v1457_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1461_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1459_data, v1460_acc, 3, 3, 2);
          float v1463_data = glb_v0[v293_a];
          tensorforge::VectorT<float, 4> v1464_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1463_data, v1461_acc, 3, 3, 1);
          tensorforge::VectorT<float, 4> v1465_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1463_data, v1464_acc, 3, 3, 2);
          float v1467_data = glb_v0[v297_a];
          tensorforge::VectorT<float, 4> v1468_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1467_data, v1465_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1469_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1467_data, v1468_acc, 3, 4, 2);
          float v1471_data = glb_v0[v301_a];
          tensorforge::VectorT<float, 4> v1472_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1471_data, v1469_acc, 3, 4, 1);
          tensorforge::VectorT<float, 4> v1473_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1471_data, v1472_acc, 3, 4, 2);
          float v1475_data = glb_v0[v305_a];
          tensorforge::VectorT<float, 4> v1476_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1238_tp, v1475_data, v1473_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1477_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1239_tp, v1475_data, v1476_acc, 3, 5, 2);
          float v1479_data = glb_v0[v309_a];
          tensorforge::VectorT<float, 4> v1480_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1240_tp, v1479_data, v1477_acc, 3, 5, 1);
          tensorforge::VectorT<float, 4> v1481_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1241_tp, v1479_data, v1480_acc, 3, 5, 2);
          ir4[9] = (v1481_acc[0]);
          ir4[11] = (v1481_acc[1]);
          ir4[13] = (v1481_acc[2]);
          ir4[15] = (v1481_acc[3]);
          float v1492_data = glb_v0[v78_a];
          float v1498_data = glb_v0[v200_a];
          float v1499_bc = tensorforge::broadcast<64, 32, 0>(v1498_data);
          float v1501_bc = tensorforge::broadcast<64, 32, 1>(v1492_data);
          float v1503_bc = tensorforge::broadcast<64, 32, 1>(v1498_data);
          float v1505_data = glb_v0[v83_a];
          float v1506_bc = tensorforge::broadcast<64, 32, 0>(v1505_data);
          float v1508_data = glb_v0[v205_a];
          float v1509_bc = tensorforge::broadcast<64, 32, 0>(v1508_data);
          float v1511_bc = tensorforge::broadcast<64, 32, 1>(v1505_data);
          float v1513_bc = tensorforge::broadcast<64, 32, 1>(v1508_data);
          float v1515_data = glb_v0[v87_a];
          float v1516_bc = tensorforge::broadcast<64, 32, 0>(v1515_data);
          float v1518_data = glb_v0[v209_a];
          float v1519_bc = tensorforge::broadcast<64, 32, 0>(v1518_data);
          float v1521_bc = tensorforge::broadcast<64, 32, 1>(v1515_data);
          float v1523_bc = tensorforge::broadcast<64, 32, 1>(v1518_data);
          float v1525_data = glb_v0[v91_a];
          float v1526_bc = tensorforge::broadcast<64, 32, 0>(v1525_data);
          float v1528_data = glb_v0[v213_a];
          float v1529_bc = tensorforge::broadcast<64, 32, 0>(v1528_data);
          float v1531_bc = tensorforge::broadcast<64, 32, 1>(v1525_data);
          float v1533_bc = tensorforge::broadcast<64, 32, 1>(v1528_data);
          float v1535_data = glb_v0[v95_a];
          float v1536_bc = tensorforge::broadcast<64, 32, 0>(v1535_data);
          float v1538_data = glb_v0[v217_a];
          float v1539_bc = tensorforge::broadcast<64, 32, 0>(v1538_data);
          float v1541_bc = tensorforge::broadcast<64, 32, 1>(v1535_data);
          float v1543_bc = tensorforge::broadcast<64, 32, 1>(v1538_data);
          float v1545_data = glb_v0[v99_a];
          float v1546_bc = tensorforge::broadcast<64, 32, 0>(v1545_data);
          float v1548_data = glb_v0[v221_a];
          float v1549_bc = tensorforge::broadcast<64, 32, 0>(v1548_data);
          float v1551_bc = tensorforge::broadcast<64, 32, 1>(v1545_data);
          float v1553_bc = tensorforge::broadcast<64, 32, 1>(v1548_data);
          float v1555_data = glb_v0[v103_a];
          float v1556_bc = tensorforge::broadcast<64, 32, 0>(v1555_data);
          float v1558_data = glb_v0[v225_a];
          float v1559_bc = tensorforge::broadcast<64, 32, 0>(v1558_data);
          float v1561_bc = tensorforge::broadcast<64, 32, 1>(v1555_data);
          float v1563_bc = tensorforge::broadcast<64, 32, 1>(v1558_data);
          float v1565_data = glb_v0[v107_a];
          float v1566_bc = tensorforge::broadcast<64, 32, 0>(v1565_data);
          float v1568_data = glb_v0[v229_a];
          float v1569_bc = tensorforge::broadcast<64, 32, 0>(v1568_data);
          float v1571_bc = tensorforge::broadcast<64, 32, 1>(v1565_data);
          float v1573_bc = tensorforge::broadcast<64, 32, 1>(v1568_data);
          float v1575_data = glb_v0[v111_a];
          float v1576_bc = tensorforge::broadcast<64, 32, 0>(v1575_data);
          float v1578_data = glb_v0[v233_a];
          float v1579_bc = tensorforge::broadcast<64, 32, 0>(v1578_data);
          float v1581_bc = tensorforge::broadcast<64, 32, 1>(v1575_data);
          float v1583_bc = tensorforge::broadcast<64, 32, 1>(v1578_data);
          float v1585_data = glb_v0[v115_a];
          float v1586_bc = tensorforge::broadcast<64, 32, 0>(v1585_data);
          float v1588_data = glb_v0[v237_a];
          float v1589_bc = tensorforge::broadcast<64, 32, 0>(v1588_data);
          float v1591_bc = tensorforge::broadcast<64, 32, 1>(v1585_data);
          float v1593_bc = tensorforge::broadcast<64, 32, 1>(v1588_data);
          float v1595_data = glb_v0[v119_a];
          float v1596_bc = tensorforge::broadcast<64, 32, 0>(v1595_data);
          float v1598_data = glb_v0[v241_a];
          float v1599_bc = tensorforge::broadcast<64, 32, 0>(v1598_data);
          float v1601_bc = tensorforge::broadcast<64, 32, 1>(v1595_data);
          float v1603_bc = tensorforge::broadcast<64, 32, 1>(v1598_data);
          float v1605_data = glb_v0[v123_a];
          float v1606_bc = tensorforge::broadcast<64, 32, 0>(v1605_data);
          float v1608_data = glb_v0[v245_a];
          float v1609_bc = tensorforge::broadcast<64, 32, 0>(v1608_data);
          float v1611_bc = tensorforge::broadcast<64, 32, 1>(v1605_data);
          float v1613_bc = tensorforge::broadcast<64, 32, 1>(v1608_data);
          float v1615_data = glb_v0[v127_a];
          float v1616_bc = tensorforge::broadcast<64, 32, 0>(v1615_data);
          float v1618_data = glb_v0[v249_a];
          float v1619_bc = tensorforge::broadcast<64, 32, 0>(v1618_data);
          float v1621_bc = tensorforge::broadcast<64, 32, 1>(v1615_data);
          float v1623_bc = tensorforge::broadcast<64, 32, 1>(v1618_data);
          float v1625_data = glb_v0[v131_a];
          float v1626_bc = tensorforge::broadcast<64, 32, 0>(v1625_data);
          float v1628_data = glb_v0[v253_a];
          float v1629_bc = tensorforge::broadcast<64, 32, 0>(v1628_data);
          float v1631_bc = tensorforge::broadcast<64, 32, 1>(v1625_data);
          float v1633_bc = tensorforge::broadcast<64, 32, 1>(v1628_data);
          float v1635_data = glb_v0[v135_a];
          float v1636_bc = tensorforge::broadcast<64, 32, 0>(v1635_data);
          float v1638_data = glb_v0[v257_a];
          float v1639_bc = tensorforge::broadcast<64, 32, 0>(v1638_data);
          float v1641_bc = tensorforge::broadcast<64, 32, 1>(v1635_data);
          float v1643_bc = tensorforge::broadcast<64, 32, 1>(v1638_data);
          float v1645_data = glb_v0[v139_a];
          float v1646_bc = tensorforge::broadcast<64, 32, 0>(v1645_data);
          float v1648_data = glb_v0[v261_a];
          float v1649_bc = tensorforge::broadcast<64, 32, 0>(v1648_data);
          float v1651_bc = tensorforge::broadcast<64, 32, 1>(v1645_data);
          float v1653_bc = tensorforge::broadcast<64, 32, 1>(v1648_data);
          float v1655_data = glb_v0[v143_a];
          float v1656_bc = tensorforge::broadcast<64, 32, 0>(v1655_data);
          float v1658_data = glb_v0[v265_a];
          float v1659_bc = tensorforge::broadcast<64, 32, 0>(v1658_data);
          float v1661_bc = tensorforge::broadcast<64, 32, 1>(v1655_data);
          float v1663_bc = tensorforge::broadcast<64, 32, 1>(v1658_data);
          float v1665_data = glb_v0[v147_a];
          float v1666_bc = tensorforge::broadcast<64, 32, 0>(v1665_data);
          float v1668_data = glb_v0[v269_a];
          float v1669_bc = tensorforge::broadcast<64, 32, 0>(v1668_data);
          float v1671_bc = tensorforge::broadcast<64, 32, 1>(v1665_data);
          float v1673_bc = tensorforge::broadcast<64, 32, 1>(v1668_data);
          float v1675_data = glb_v0[v151_a];
          float v1676_bc = tensorforge::broadcast<64, 32, 0>(v1675_data);
          float v1678_data = glb_v0[v273_a];
          float v1679_bc = tensorforge::broadcast<64, 32, 0>(v1678_data);
          float v1681_bc = tensorforge::broadcast<64, 32, 1>(v1675_data);
          float v1683_bc = tensorforge::broadcast<64, 32, 1>(v1678_data);
          float v1685_data = glb_v0[v155_a];
          float v1686_bc = tensorforge::broadcast<64, 32, 0>(v1685_data);
          float v1688_data = glb_v0[v277_a];
          float v1689_bc = tensorforge::broadcast<64, 32, 0>(v1688_data);
          float v1691_bc = tensorforge::broadcast<64, 32, 1>(v1685_data);
          float v1693_bc = tensorforge::broadcast<64, 32, 1>(v1688_data);
          float v1695_data = glb_v0[v159_a];
          float v1696_bc = tensorforge::broadcast<64, 32, 0>(v1695_data);
          float v1698_data = glb_v0[v281_a];
          float v1699_bc = tensorforge::broadcast<64, 32, 0>(v1698_data);
          float v1701_bc = tensorforge::broadcast<64, 32, 1>(v1695_data);
          float v1703_bc = tensorforge::broadcast<64, 32, 1>(v1698_data);
          float v1705_data = glb_v0[v163_a];
          float v1706_bc = tensorforge::broadcast<64, 32, 0>(v1705_data);
          float v1708_data = glb_v0[v285_a];
          float v1709_bc = tensorforge::broadcast<64, 32, 0>(v1708_data);
          float v1711_bc = tensorforge::broadcast<64, 32, 1>(v1705_data);
          float v1713_bc = tensorforge::broadcast<64, 32, 1>(v1708_data);
          float v1715_data = glb_v0[v167_a];
          float v1716_bc = tensorforge::broadcast<64, 32, 0>(v1715_data);
          float v1718_data = glb_v0[v289_a];
          float v1719_bc = tensorforge::broadcast<64, 32, 0>(v1718_data);
          float v1721_bc = tensorforge::broadcast<64, 32, 1>(v1715_data);
          float v1723_bc = tensorforge::broadcast<64, 32, 1>(v1718_data);
          float v1725_data = glb_v0[v171_a];
          float v1726_bc = tensorforge::broadcast<64, 32, 0>(v1725_data);
          float v1728_data = glb_v0[v293_a];
          float v1729_bc = tensorforge::broadcast<64, 32, 0>(v1728_data);
          float v1731_bc = tensorforge::broadcast<64, 32, 1>(v1725_data);
          float v1733_bc = tensorforge::broadcast<64, 32, 1>(v1728_data);
          float v1735_data = glb_v0[v175_a];
          float v1736_bc = tensorforge::broadcast<64, 32, 0>(v1735_data);
          float v1738_data = glb_v0[v297_a];
          float v1739_bc = tensorforge::broadcast<64, 32, 0>(v1738_data);
          float v1741_bc = tensorforge::broadcast<64, 32, 1>(v1735_data);
          float v1743_bc = tensorforge::broadcast<64, 32, 1>(v1738_data);
          float v1745_data = glb_v0[v179_a];
          float v1746_bc = tensorforge::broadcast<64, 32, 0>(v1745_data);
          float v1748_data = glb_v0[v301_a];
          float v1749_bc = tensorforge::broadcast<64, 32, 0>(v1748_data);
          float v1751_bc = tensorforge::broadcast<64, 32, 1>(v1745_data);
          float v1753_bc = tensorforge::broadcast<64, 32, 1>(v1748_data);
          float v1755_data = glb_v0[v183_a];
          float v1756_bc = tensorforge::broadcast<64, 32, 0>(v1755_data);
          float v1758_data = glb_v0[v305_a];
          float v1759_bc = tensorforge::broadcast<64, 32, 0>(v1758_data);
          float v1761_bc = tensorforge::broadcast<64, 32, 1>(v1755_data);
          float v1763_bc = tensorforge::broadcast<64, 32, 1>(v1758_data);
          float v1765_data = glb_v0[v187_a];
          float v1766_bc = tensorforge::broadcast<64, 32, 0>(v1765_data);
          float v1768_data = glb_v0[v309_a];
          float v1769_bc = tensorforge::broadcast<64, 32, 0>(v1768_data);
          float v1771_bc = tensorforge::broadcast<64, 32, 1>(v1765_data);
          float v1773_bc = tensorforge::broadcast<64, 32, 1>(v1768_data);
          float v1774_acc{};
          float v1775_acc{};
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
          "v_fmac_f32_dpp %0, %2, %21 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %22 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %23 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %24 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %25 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %26 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %27 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %28 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %29 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %30 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %31 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %32 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %33 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %34 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "s_nop 1\n\t"
          : "+&v"(v1774_acc), "+&v"(v1775_acc)
          : "v"(v809_bc), "v"((tensorforge::broadcast<64, 32, 0>(v1492_data))), "v"(v1499_bc), "v"(v1501_bc), "v"(v1503_bc), "v"(v1506_bc), "v"(v1509_bc), "v"(v1511_bc), "v"(v1513_bc), "v"(v1516_bc), "v"(v1519_bc), "v"(v1521_bc), "v"(v1523_bc), "v"(v1526_bc), "v"(v1529_bc), "v"(v1531_bc), "v"(v1533_bc), "v"(v1536_bc), "v"(v1539_bc), "v"(v1541_bc), "v"(v1543_bc), "v"(v1546_bc), "v"(v1549_bc), "v"(v1551_bc), "v"(v1553_bc), "v"(v1556_bc), "v"(v1559_bc), "v"(v1561_bc), "v"(v1563_bc), "v"(v1566_bc), "v"(v1569_bc), "v"(v1571_bc), "v"(v1573_bc)
          );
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
          "v_fmac_f32_dpp %0, %2, %21 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %22 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %23 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %24 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %25 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %26 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %27 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %28 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %29 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %30 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %31 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %32 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %33 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %34 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "s_nop 1\n\t"
          : "+&v"(v1774_acc), "+&v"(v1775_acc)
          : "v"(v810_bc), "v"(v1576_bc), "v"(v1579_bc), "v"(v1581_bc), "v"(v1583_bc), "v"(v1586_bc), "v"(v1589_bc), "v"(v1591_bc), "v"(v1593_bc), "v"(v1596_bc), "v"(v1599_bc), "v"(v1601_bc), "v"(v1603_bc), "v"(v1606_bc), "v"(v1609_bc), "v"(v1611_bc), "v"(v1613_bc), "v"(v1616_bc), "v"(v1619_bc), "v"(v1621_bc), "v"(v1623_bc), "v"(v1626_bc), "v"(v1629_bc), "v"(v1631_bc), "v"(v1633_bc), "v"(v1636_bc), "v"(v1639_bc), "v"(v1641_bc), "v"(v1643_bc), "v"(v1646_bc), "v"(v1649_bc), "v"(v1651_bc), "v"(v1653_bc)
          );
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
          "v_fmac_f32_dpp %0, %2, %21 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %22 row_newbcast:9 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %23 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %24 row_newbcast:10 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %25 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %26 row_newbcast:11 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %27 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %28 row_newbcast:12 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %29 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %30 row_newbcast:13 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %31 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %32 row_newbcast:14 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %0, %2, %33 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "v_fmac_f32_dpp %1, %2, %34 row_newbcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          "s_nop 1\n\t"
          : "+&v"(v1774_acc), "+&v"(v1775_acc)
          : "v"(v811_bc), "v"(v1656_bc), "v"(v1659_bc), "v"(v1661_bc), "v"(v1663_bc), "v"(v1666_bc), "v"(v1669_bc), "v"(v1671_bc), "v"(v1673_bc), "v"(v1676_bc), "v"(v1679_bc), "v"(v1681_bc), "v"(v1683_bc), "v"(v1686_bc), "v"(v1689_bc), "v"(v1691_bc), "v"(v1693_bc), "v"(v1696_bc), "v"(v1699_bc), "v"(v1701_bc), "v"(v1703_bc), "v"(v1706_bc), "v"(v1709_bc), "v"(v1711_bc), "v"(v1713_bc), "v"(v1716_bc), "v"(v1719_bc), "v"(v1721_bc), "v"(v1723_bc), "v"(v1726_bc), "v"(v1729_bc), "v"(v1731_bc), "v"(v1733_bc)
          );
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
          "s_nop 1\n\t"
          : "+&v"(v1774_acc), "+&v"(v1775_acc)
          : "v"(v812_bc), "v"(v1736_bc), "v"(v1739_bc), "v"(v1741_bc), "v"(v1743_bc), "v"(v1746_bc), "v"(v1749_bc), "v"(v1751_bc), "v"(v1753_bc), "v"(v1756_bc), "v"(v1759_bc), "v"(v1761_bc), "v"(v1763_bc), "v"(v1766_bc), "v"(v1769_bc), "v"(v1771_bc), "v"(v1773_bc)
          );
          ir4[16] = v1774_acc;
          ir4[17] = v1775_acc;
          // r4 = ir4
          #pragma unroll
          for (int32_t v1782_n0 = 0; v1782_n0 < 1; ++v1782_n0) {
            #pragma unroll
            for (int32_t v1783_n1 = 0; v1783_n1 < 9; ++v1783_n1) {
              int32_t v1785_a = v1782_n0 + (v1783_n1 * 2);
              float v1786_data = ir4[v1785_a];
              r4[v1785_a] = v1786_data;
            }
          }
          if (v52_g) {
            #pragma unroll
            for (int32_t v1788_n1 = 0; v1788_n1 < 9; ++v1788_n1) {
              int32_t v1790_a = 1 + (v1788_n1 * 2);
              float v1791_data = ir4[v1790_a];
              r4[v1790_a] = v1791_data;
            }
          }
          // ir6 = +(r4 * r5)
          // [(0, 56), (0, 9)] [(0, 9)]
          float ir6[18]{};
          float v1801_data = r5[0];
          float v1802_data = r5[1];
          float v1803_data = r5[2];
          float v1804_data = r5[3];
          float v1805_tp{};
          float v1806_tp{};
          float v1807_tp{};
          float v1808_tp{};
          tensorforge::transpose4x4b32(v1805_tp, v1806_tp, v1807_tp, v1808_tp, v1801_data, v1802_data, v1803_data, v1804_data);
          tensorforge::VectorT<float, 4> v1809_acc{};
          float v1810_data = r4[0];
          float v1811_data = r4[2];
          float v1812_data = r4[4];
          float v1813_data = r4[6];
          tensorforge::VectorT<float, 4> v1814_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1805_tp, v1810_data, v1809_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1815_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1806_tp, v1811_data, v1814_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1816_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1807_tp, v1812_data, v1815_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1817_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1808_tp, v1813_data, v1816_acc, 3, 0, 0);
          float v1818_data = r4[8];
          float v1819_data = r4[10];
          float v1820_data = r4[12];
          float v1821_data = r4[14];
          tensorforge::VectorT<float, 4> v1822_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1805_tp, v1818_data, v1817_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1823_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1806_tp, v1819_data, v1822_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1824_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1807_tp, v1820_data, v1823_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1825_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1808_tp, v1821_data, v1824_acc, 3, 1, 0);
          float v1826_data = r4[16];
          tensorforge::VectorT<float, 4> v1828_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1805_tp, v1826_data, v1825_acc, 3, 2, 0);
          ir6[0] = (v1828_acc[0]);
          ir6[2] = (v1828_acc[1]);
          ir6[4] = (v1828_acc[2]);
          ir6[6] = (v1828_acc[3]);
          tensorforge::VectorT<float, 4> v1833_acc{};
          float v1834_data = r4[1];
          float v1835_data = r4[3];
          float v1836_data = r4[5];
          float v1837_data = r4[7];
          tensorforge::VectorT<float, 4> v1838_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1805_tp, v1834_data, v1833_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1839_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1806_tp, v1835_data, v1838_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1840_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1807_tp, v1836_data, v1839_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1841_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1808_tp, v1837_data, v1840_acc, 3, 0, 0);
          float v1842_data = r4[9];
          float v1843_data = r4[11];
          float v1844_data = r4[13];
          float v1845_data = r4[15];
          tensorforge::VectorT<float, 4> v1846_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1805_tp, v1842_data, v1841_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1847_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1806_tp, v1843_data, v1846_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1848_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1807_tp, v1844_data, v1847_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1849_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1808_tp, v1845_data, v1848_acc, 3, 1, 0);
          float v1850_data = r4[17];
          tensorforge::VectorT<float, 4> v1852_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1805_tp, v1850_data, v1849_acc, 3, 2, 0);
          ir6[1] = (v1852_acc[0]);
          ir6[3] = (v1852_acc[1]);
          ir6[5] = (v1852_acc[2]);
          ir6[7] = (v1852_acc[3]);
          float v1857_data = r5[4];
          float v1858_data = r5[5];
          float v1859_data = r5[6];
          float v1860_data = r5[7];
          float v1861_tp{};
          float v1862_tp{};
          float v1863_tp{};
          float v1864_tp{};
          tensorforge::transpose4x4b32(v1861_tp, v1862_tp, v1863_tp, v1864_tp, v1857_data, v1858_data, v1859_data, v1860_data);
          tensorforge::VectorT<float, 4> v1865_acc{};
          tensorforge::VectorT<float, 4> v1870_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1861_tp, v1810_data, v1865_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1871_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1862_tp, v1811_data, v1870_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1872_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1863_tp, v1812_data, v1871_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1873_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1864_tp, v1813_data, v1872_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1878_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1861_tp, v1818_data, v1873_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1879_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1862_tp, v1819_data, v1878_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1880_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1863_tp, v1820_data, v1879_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1881_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1864_tp, v1821_data, v1880_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1884_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1861_tp, v1826_data, v1881_acc, 3, 2, 0);
          ir6[8] = (v1884_acc[0]);
          ir6[10] = (v1884_acc[1]);
          ir6[12] = (v1884_acc[2]);
          ir6[14] = (v1884_acc[3]);
          tensorforge::VectorT<float, 4> v1889_acc{};
          tensorforge::VectorT<float, 4> v1894_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1861_tp, v1834_data, v1889_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1895_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1862_tp, v1835_data, v1894_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1896_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1863_tp, v1836_data, v1895_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1897_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1864_tp, v1837_data, v1896_acc, 3, 0, 0);
          tensorforge::VectorT<float, 4> v1902_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1861_tp, v1842_data, v1897_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1903_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1862_tp, v1843_data, v1902_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1904_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1863_tp, v1844_data, v1903_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1905_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1864_tp, v1845_data, v1904_acc, 3, 1, 0);
          tensorforge::VectorT<float, 4> v1908_acc = __builtin_amdgcn_mfma_f32_4x4x1f32(v1861_tp, v1850_data, v1905_acc, 3, 2, 0);
          ir6[9] = (v1908_acc[0]);
          ir6[11] = (v1908_acc[1]);
          ir6[13] = (v1908_acc[2]);
          ir6[15] = (v1908_acc[3]);
          float v1931_acc{};
          float v1932_acc{};
          float v1933_data = r5[8];
          float v1934_bc = tensorforge::broadcast<32, 16, 0>(v1933_data);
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
          : "+&v"(v1931_acc), "+&v"(v1932_acc)
          : "v"(v1934_bc), "v"(v1810_data), "v"(v1834_data), "v"(v1811_data), "v"(v1835_data), "v"(v1812_data), "v"(v1836_data), "v"(v1813_data), "v"(v1837_data), "v"(v1818_data), "v"(v1842_data), "v"(v1819_data), "v"(v1843_data), "v"(v1820_data), "v"(v1844_data), "v"(v1821_data), "v"(v1845_data), "v"(v1826_data), "v"(v1850_data)
          );
          ir6[16] = v1931_acc;
          ir6[17] = v1932_acc;
          // r3 = ir6 + r3
          #pragma unroll
          for (int32_t v1935_n0 = 0; v1935_n0 < 1; ++v1935_n0) {
            #pragma unroll
            for (int32_t v1936_n1 = 0; v1936_n1 < 9; ++v1936_n1) {
              int32_t v1938_a = v1935_n0 + (v1936_n1 * 2);
              float v1939_data = ir6[v1938_a];
              float v1940_data = r3[v1938_a];
              r3[v1938_a] = (v1940_data + v1939_data);
            }
          }
          if (v52_g) {
            #pragma unroll
            for (int32_t v1943_n1 = 0; v1943_n1 < 9; ++v1943_n1) {
              int32_t v1945_a = 1 + (v1943_n1 * 2);
              float v1946_data = ir6[v1945_a];
              float v1947_data = r3[v1945_a];
              r3[v1945_a] = (v1947_data + v1946_data);
            }
          }
          // r5 = load{g>r}(wrap_glb_v1);
          #pragma unroll
          for (int32_t v1978_i1 = 0; v1978_i1 < 9; ++v1978_i1) {
            float v1981_data = v819_g ? (__builtin_nontemporal_load(&wrap_glb_v1[(v37_lead + (v1978_i1 * 9))])) : (0.0f);
            r5[v1978_i1] = v1981_data;
          }
        }
        // glb_m2 = store{r>g}(r3);
        #pragma unroll
        for (int32_t v1949_i0 = 0; v1949_i0 < 1; ++v1949_i0) {
          #pragma unroll
          for (int32_t v1950_i1 = 0; v1950_i1 < 9; ++v1950_i1) {
            float v1953_data = r3[(v1949_i0 + (v1950_i1 * 2))];
            if (batchIdActive0) {
              glb_m2[((v37_lead + (v1949_i0 * 32)) + (v1950_i1 * 56))] = v1953_data;
            }
          }
        }
        if (v52_g) {
          #pragma unroll
          for (int32_t v1959_i1 = 0; v1959_i1 < 9; ++v1959_i1) {
            float v1962_data = r3[(1 + (v1959_i1 * 2))];
            if (batchIdActive0) {
              glb_m2[(v49_lead + (v1959_i1 * 56))] = v1962_data;
            }
          }
        }
      }
    }
  }
}


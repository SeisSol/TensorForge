// === base name ===
kernel_54f009878c94342e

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_54f009878c94342e = {{32, 4, 1}, 32, 64, 1, 4, 3072, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_54f009878c94342e(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_54f009878c94342e(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_54f009878c94342e(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  dim3 block (32, 4, 1);
  static std::size_t gridsize = 0;
      if (gridsize == 0) {
        int device, smCount, blocksPerSM;
        cudaGetDevice(&device);
        CHECK_ERR;
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
        CHECK_ERR;
        cudaFuncSetAttribute(kernel_kernel_54f009878c94342e, cudaFuncAttributeMaxDynamicSharedMemorySize, 768 * sizeof(float));
        CHECK_ERR;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel_kernel_54f009878c94342e, block.x * block.y * block.z, 768 * sizeof(float));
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
  config.block[1] = 4;
  config.block[2] = 1;
  config.sharedMemBytes = 768 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_54f009878c94342e(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_54f009878c94342e(numElements0, streamPtr);
  dim3 block (config.block[0], config.block[1], config.block[2]);
  dim3 grid (config.grid[0], config.grid[1], config.grid[2]);
  static bool shmemsizeset = false;
      if (!shmemsizeset) {
        cudaFuncSetAttribute(kernel_kernel_54f009878c94342e, cudaFuncAttributeMaxDynamicSharedMemorySize, config.sharedMemBytes);
        CHECK_ERR;
        shmemsizeset = true;
      }
      
  cudaStream_t stream = (streamPtr != nullptr) ? static_cast<cudaStream_t>(streamPtr) : 0;
  float *const * m0Arg = (float *const *)m0;
  const float *const * m1Arg = (const float *const *)m1;
  const float *const * m2Arg = (const float *const *)m2;
  float *const * m3Arg = (float *const *)m3;
  const float *const * m4Arg = (const float *const *)m4;
  const unsigned * flags0Arg = (const unsigned *)flags0;
  kernel_kernel_54f009878c94342e<<<grid,block,config.sharedMemBytes,stream>>>(m0Arg, m0_extraOffset, m1Arg, m1_extraOffset, m2Arg, m2_extraOffset, m3Arg, m3_extraOffset, m4Arg, m4_extraOffset, numElements0, flags0Arg);
  CHECK_ERR;
}


// === kernel ===
__global__ void 
__launch_bounds__(128, 1)
 kernel_kernel_54f009878c94342e(float *const * __restrict__ m0, size_t m0_extraOffset, const float *const * __restrict__ m1, size_t m1_extraOffset, const float *const * __restrict__ m2, size_t m2_extraOffset, float *const * __restrict__ m3, size_t m3_extraOffset, const float *const * __restrict__ m4, size_t m4_extraOffset, size_t numElements0, const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // generated with TensorForge. Version: 0.0.1
    // options: default
    // launch: 32 lanes (64 active) x 4 per block = block 32x4x1, 3072 B shared, occupancy grid
    // operands:
    //   m0 64×9(64×9) {0..64}×{0..9} pointer_based
    //   m1 64×9(64×9) {0..64}×{0..9} pointer_based
    //   m2 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m3 32×9(32×9) {0..32}×{0..9} pointer_based
    //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    //   m3[i,j] = m0[i,k]@{8..40}×{0..9} × m4[k,j]
    // tensorforge-meta: {"fp":"float","launch":{"active_threads":64,"block":[32,4,1],"cooperative":false,"lead_width":1,"mults_per_block":4,"persistent":true,"sections":[{"barrier":false,"mults_per_block":4,"shared_elements":768}],"shared_bytes":3072,"shared_elements":768,"threads_per_mult":32},"loops":[],"operands":[{"addressing":"pointer_based","alias":"M","bbox":[[0,0],[64,9]],"name":"m0","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"A","bbox":[[0,0],[64,9]],"name":"m1","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"B","bbox":[[0,0],[9,9]],"name":"m2","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"pointer_based","alias":"C","bbox":[[0,0],[32,9]],"name":"m3","ordered":false,"parts":1,"shape":[32,9],"variant":false},{"addressing":"pointer_based","alias":"E","bbox":[[0,0],[9,9]],"name":"m4","ordered":false,"parts":1,"shape":[9,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m3","offset":[0,0],"shape":[32,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m0","offset":[8,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m4","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[192 * threadIdx.y + 0];
      size_t v3_batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float * __restrict__ s0 = &localShrMem0[0];
      float * __restrict__ s1 = &localShrMem0[96];
      float r0[18]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[v3_batchId1];
      size_t v1298_flagSecondAhead = v3_batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((v1298_flagSecondAhead < numElements0) ? v1298_flagSecondAhead : v3_batchId1)];
      const bool allowed_peel = static_cast<bool>(flagWordFirst);
      const float *const __restrict__ peel_glb_m1 = &m1[v3_batchId1][0 + m1_extraOffset];
      int32_t v1308_lead = threadIdx.x % 32;
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t v1321_i0 = 0; v1321_i0 < 2; ++v1321_i0) {
        int32_t v1323_lead = v1308_lead + (v1321_i0 * 32);
        #pragma unroll
        for (int32_t v1324_i1 = 0; v1324_i1 < 9; ++v1324_i1) {
          float v1327_data = allowed_peel ? (__ldcg(&peel_glb_m1[(v1323_lead + (v1324_i1 * 64))])) : (0.0f);
          r0[(v1321_i0 + (v1324_i1 * 2))] = v1327_data;
        }
      }
      const float *const __restrict__ peel_glb_m2 = &m2[v3_batchId1][0 + m2_extraOffset];
      bool v1340_g = threadIdx.x < 17;
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      if (allowed_peel) {
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 0], 4);
      }
      if (allowed_peel) {
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 32], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 32], 4);
      }
      if (v1340_g) {
        if (allowed_peel) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 64], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 64], 4);
        }
      }
      __pipeline_commit();
      uint32_t v1302_flagWord = flagWordFirst;
      uint32_t v1303_flagWordNext = flagWordSecond;
      for (size_t v9_batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); v9_batchId0 < numElements0; v9_batchId0 += (gridDim.x * blockDim.y)) {
        size_t v10_ahead1 = v9_batchId0 + (gridDim.x * blockDim.y);
        size_t v12_batchId1 = (v10_ahead1 < numElements0) ? v10_ahead1 : v9_batchId0;
        const float *const __restrict__ wrap_glb_m1 = &m1[v12_batchId1][0 + m1_extraOffset];
        const float *const __restrict__ wrap_glb_m2 = &m2[v12_batchId1][0 + m2_extraOffset];
        size_t v1357_flagAheadAhead = v12_batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((v1357_flagAheadAhead < numElements0) ? v1357_flagAheadAhead : v12_batchId1)];
        const bool allowed = static_cast<bool>(v1302_flagWord);
        const bool allowed_next = static_cast<bool>(v1303_flagWordNext);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[v9_batchId0][0 + m0_extraOffset];
          float *const __restrict__ glb_m3 = &m3[v9_batchId0][0 + m3_extraOffset];
          const float *const __restrict__ glb_m4 = &m4[v9_batchId0][0 + m4_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r1[18]{};
          // ir1 = +(r0 * s0)
          // [(0, 64), (0, 9)] [(0, 9)]
          float ir1[18]{};
          float v41_data = r0[0];
          __syncwarp();
          float v42_data = s0[0];
          float v47_data = s0[9];
          float v52_data = s0[18];
          float v57_data = s0[27];
          float v62_data = s0[36];
          float v67_data = s0[45];
          float v72_data = s0[54];
          float v77_data = s0[63];
          float v82_data = s0[72];
          float v86_data = r0[1];
          float v131_data = r0[2];
          float v132_data = s0[1];
          float v137_data = s0[10];
          float v142_data = s0[19];
          float v147_data = s0[28];
          float v152_data = s0[37];
          float v157_data = s0[46];
          float v162_data = s0[55];
          float v167_data = s0[64];
          float v172_data = s0[73];
          float v176_data = r0[3];
          float v221_data = r0[4];
          float v222_data = s0[2];
          float v227_data = s0[11];
          float v232_data = s0[20];
          float v237_data = s0[29];
          float v242_data = s0[38];
          float v247_data = s0[47];
          float v252_data = s0[56];
          float v257_data = s0[65];
          float v262_data = s0[74];
          float v266_data = r0[5];
          float v311_data = r0[6];
          float v312_data = s0[3];
          float v317_data = s0[12];
          float v322_data = s0[21];
          float v327_data = s0[30];
          float v332_data = s0[39];
          float v337_data = s0[48];
          float v342_data = s0[57];
          float v347_data = s0[66];
          float v352_data = s0[75];
          float v356_data = r0[7];
          float v401_data = r0[8];
          float v402_data = s0[4];
          float v407_data = s0[13];
          float v412_data = s0[22];
          float v417_data = s0[31];
          float v422_data = s0[40];
          float v427_data = s0[49];
          float v432_data = s0[58];
          float v437_data = s0[67];
          float v442_data = s0[76];
          float v446_data = r0[9];
          float v465_p = ((((v86_data * v57_data) + (v176_data * v147_data)) + (v266_data * v237_data)) + (v356_data * v327_data)) + (v446_data * v417_data);
          float v470_p = ((((v86_data * v62_data) + (v176_data * v152_data)) + (v266_data * v242_data)) + (v356_data * v332_data)) + (v446_data * v422_data);
          float v475_p = ((((v86_data * v67_data) + (v176_data * v157_data)) + (v266_data * v247_data)) + (v356_data * v337_data)) + (v446_data * v427_data);
          float v480_p = ((((v86_data * v72_data) + (v176_data * v162_data)) + (v266_data * v252_data)) + (v356_data * v342_data)) + (v446_data * v432_data);
          float v485_p = ((((v86_data * v77_data) + (v176_data * v167_data)) + (v266_data * v257_data)) + (v356_data * v347_data)) + (v446_data * v437_data);
          float v490_p = ((((v86_data * v82_data) + (v176_data * v172_data)) + (v266_data * v262_data)) + (v356_data * v352_data)) + (v446_data * v442_data);
          float v491_data = r0[10];
          float v492_data = s0[5];
          float v495_p = (((((v41_data * v42_data) + (v131_data * v132_data)) + (v221_data * v222_data)) + (v311_data * v312_data)) + (v401_data * v402_data)) + (v491_data * v492_data);
          float v497_data = s0[14];
          float v500_p = (((((v41_data * v47_data) + (v131_data * v137_data)) + (v221_data * v227_data)) + (v311_data * v317_data)) + (v401_data * v407_data)) + (v491_data * v497_data);
          float v502_data = s0[23];
          float v505_p = (((((v41_data * v52_data) + (v131_data * v142_data)) + (v221_data * v232_data)) + (v311_data * v322_data)) + (v401_data * v412_data)) + (v491_data * v502_data);
          float v507_data = s0[32];
          float v510_p = (((((v41_data * v57_data) + (v131_data * v147_data)) + (v221_data * v237_data)) + (v311_data * v327_data)) + (v401_data * v417_data)) + (v491_data * v507_data);
          float v512_data = s0[41];
          float v515_p = (((((v41_data * v62_data) + (v131_data * v152_data)) + (v221_data * v242_data)) + (v311_data * v332_data)) + (v401_data * v422_data)) + (v491_data * v512_data);
          float v517_data = s0[50];
          float v520_p = (((((v41_data * v67_data) + (v131_data * v157_data)) + (v221_data * v247_data)) + (v311_data * v337_data)) + (v401_data * v427_data)) + (v491_data * v517_data);
          float v522_data = s0[59];
          float v525_p = (((((v41_data * v72_data) + (v131_data * v162_data)) + (v221_data * v252_data)) + (v311_data * v342_data)) + (v401_data * v432_data)) + (v491_data * v522_data);
          float v527_data = s0[68];
          float v530_p = (((((v41_data * v77_data) + (v131_data * v167_data)) + (v221_data * v257_data)) + (v311_data * v347_data)) + (v401_data * v437_data)) + (v491_data * v527_data);
          float v532_data = s0[77];
          float v535_p = (((((v41_data * v82_data) + (v131_data * v172_data)) + (v221_data * v262_data)) + (v311_data * v352_data)) + (v401_data * v442_data)) + (v491_data * v532_data);
          float v536_data = r0[11];
          float v540_p = (((((v86_data * v42_data) + (v176_data * v132_data)) + (v266_data * v222_data)) + (v356_data * v312_data)) + (v446_data * v402_data)) + (v536_data * v492_data);
          float v545_p = (((((v86_data * v47_data) + (v176_data * v137_data)) + (v266_data * v227_data)) + (v356_data * v317_data)) + (v446_data * v407_data)) + (v536_data * v497_data);
          float v550_p = (((((v86_data * v52_data) + (v176_data * v142_data)) + (v266_data * v232_data)) + (v356_data * v322_data)) + (v446_data * v412_data)) + (v536_data * v502_data);
          // s1 = load{g>s}(glb_m4[0, 1])
          __pipeline_memcpy_async(&s1[0 + 0 + 1 * threadIdx.x + 0], &glb_m4[0 + 0 + 1 * threadIdx.x + 0], 4);
          __pipeline_memcpy_async(&s1[0 + 0 + 1 * threadIdx.x + 32], &glb_m4[0 + 0 + 1 * threadIdx.x + 32], 4);
          if (v1340_g) {
            __pipeline_memcpy_async(&s1[0 + 0 + 1 * threadIdx.x + 64], &glb_m4[0 + 0 + 1 * threadIdx.x + 64], 4);
          }
          __pipeline_commit();
          float v581_data = r0[12];
          float v582_data = s0[6];
          float v587_data = s0[15];
          float v592_data = s0[24];
          float v597_data = s0[33];
          float v602_data = s0[42];
          float v607_data = s0[51];
          float v612_data = s0[60];
          float v617_data = s0[69];
          float v622_data = s0[78];
          float v626_data = r0[13];
          float v671_data = r0[14];
          float v672_data = s0[7];
          float v677_data = s0[16];
          float v680_p = (v500_p + (v581_data * v587_data)) + (v671_data * v677_data);
          float v682_data = s0[25];
          float v685_p = (v505_p + (v581_data * v592_data)) + (v671_data * v682_data);
          float v687_data = s0[34];
          float v690_p = (v510_p + (v581_data * v597_data)) + (v671_data * v687_data);
          float v692_data = s0[43];
          float v695_p = (v515_p + (v581_data * v602_data)) + (v671_data * v692_data);
          float v697_data = s0[52];
          float v700_p = (v520_p + (v581_data * v607_data)) + (v671_data * v697_data);
          float v702_data = s0[61];
          float v705_p = (v525_p + (v581_data * v612_data)) + (v671_data * v702_data);
          float v707_data = s0[70];
          float v710_p = (v530_p + (v581_data * v617_data)) + (v671_data * v707_data);
          float v712_data = s0[79];
          float v715_p = (v535_p + (v581_data * v622_data)) + (v671_data * v712_data);
          float v716_data = r0[15];
          float v720_p = (v540_p + (v626_data * v582_data)) + (v716_data * v672_data);
          float v725_p = (v545_p + (v626_data * v587_data)) + (v716_data * v677_data);
          float v730_p = (v550_p + (v626_data * v592_data)) + (v716_data * v682_data);
          float v735_p = ((v465_p + (v536_data * v507_data)) + (v626_data * v597_data)) + (v716_data * v687_data);
          float v740_p = ((v470_p + (v536_data * v512_data)) + (v626_data * v602_data)) + (v716_data * v692_data);
          float v745_p = ((v475_p + (v536_data * v517_data)) + (v626_data * v607_data)) + (v716_data * v697_data);
          float v750_p = ((v480_p + (v536_data * v522_data)) + (v626_data * v612_data)) + (v716_data * v702_data);
          float v755_p = ((v485_p + (v536_data * v527_data)) + (v626_data * v617_data)) + (v716_data * v707_data);
          float v760_p = ((v490_p + (v536_data * v532_data)) + (v626_data * v622_data)) + (v716_data * v712_data);
          float v761_data = r0[16];
          float v762_data = s0[8];
          ir1[0] = (((v495_p + (v581_data * v582_data)) + (v671_data * v672_data)) + (v761_data * v762_data));
          float v767_data = s0[17];
          ir1[2] = (v680_p + (v761_data * v767_data));
          float v772_data = s0[26];
          ir1[4] = (v685_p + (v761_data * v772_data));
          float v777_data = s0[35];
          ir1[6] = (v690_p + (v761_data * v777_data));
          float v782_data = s0[44];
          ir1[8] = (v695_p + (v761_data * v782_data));
          float v787_data = s0[53];
          ir1[10] = (v700_p + (v761_data * v787_data));
          float v792_data = s0[62];
          ir1[12] = (v705_p + (v761_data * v792_data));
          float v797_data = s0[71];
          ir1[14] = (v710_p + (v761_data * v797_data));
          float v802_data = s0[80];
          ir1[16] = (v715_p + (v761_data * v802_data));
          float v806_data = r0[17];
          ir1[1] = (v720_p + (v806_data * v762_data));
          ir1[3] = (v725_p + (v806_data * v767_data));
          ir1[5] = (v730_p + (v806_data * v772_data));
          ir1[7] = (v735_p + (v806_data * v777_data));
          ir1[9] = (v740_p + (v806_data * v782_data));
          ir1[11] = (v745_p + (v806_data * v787_data));
          ir1[13] = (v750_p + (v806_data * v792_data));
          ir1[15] = (v755_p + (v806_data * v797_data));
          ir1[17] = (v760_p + (v806_data * v802_data));
          // r1 = ir1
          // glb_m0 = store{r>g}(r1);
          #pragma unroll
          for (int32_t v856_i0 = 0; v856_i0 < 2; ++v856_i0) {
            int32_t v862_lead = v1308_lead + (v856_i0 * 32);
            #pragma unroll
            for (int32_t v857_i1 = 0; v857_i1 < 9; ++v857_i1) {
              float v860_data = ir1[(v856_i0 + (v857_i1 * 2))];
              glb_m0[(v862_lead + (v857_i1 * 64))] = v860_data;
            }
          }
          float r2[9]{};
          // r2 = load{g>r}(glb_m0);
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t v1330_i0 = 0; v1330_i0 < 2; ++v1330_i0) {
            int32_t v1332_lead = v1308_lead + (v1330_i0 * 32);
            #pragma unroll
            for (int32_t v1333_i1 = 0; v1333_i1 < 9; ++v1333_i1) {
              float v1336_data = allowed_next ? (__ldcg(&wrap_glb_m1[(v1332_lead + (v1333_i1 * 64))])) : (0.0f);
              r0[(v1330_i0 + (v1333_i1 * 2))] = v1336_data;
            }
          }
          __syncwarp();
          #pragma unroll
          for (int32_t v866_i0 = 0; v866_i0 < 1; ++v866_i0) {
            int32_t v870_off = (v1308_lead + (v866_i0 * 32)) + 8;
            #pragma unroll
            for (int32_t v867_i1 = 0; v867_i1 < 9; ++v867_i1) {
              float v873_data = glb_m0[(v870_off + (v867_i1 * 64))];
              r2[(v866_i0 + v867_i1)] = v873_data;
            }
          }
          // wait(s1 = load{g>s}(glb_m4[0, 1]));
          __pipeline_wait_prior(0);
          float r3[9]{};
          // ir3 = +(r2 * s1)
          // [(0, 32), (0, 9)] [(0, 9)]
          float ir3[9]{};
          float v880_data = r2[0];
          __syncwarp();
          float v881_data = s1[0];
          float v886_data = s1[9];
          float v891_data = s1[18];
          float v896_data = s1[27];
          float v901_data = s1[36];
          float v906_data = s1[45];
          float v911_data = s1[54];
          float v916_data = s1[63];
          float v921_data = s1[72];
          float v925_data = r2[1];
          float v926_data = s1[1];
          float v931_data = s1[10];
          float v936_data = s1[19];
          float v941_data = s1[28];
          float v946_data = s1[37];
          float v951_data = s1[46];
          float v956_data = s1[55];
          float v961_data = s1[64];
          float v966_data = s1[73];
          float v970_data = r2[2];
          float v971_data = s1[2];
          float v976_data = s1[11];
          float v981_data = s1[20];
          float v986_data = s1[29];
          float v991_data = s1[38];
          float v996_data = s1[47];
          float v1001_data = s1[56];
          float v1006_data = s1[65];
          float v1011_data = s1[74];
          float v1015_data = r2[3];
          float v1016_data = s1[3];
          float v1021_data = s1[12];
          float v1026_data = s1[21];
          float v1031_data = s1[30];
          float v1036_data = s1[39];
          float v1041_data = s1[48];
          float v1046_data = s1[57];
          float v1051_data = s1[66];
          float v1056_data = s1[75];
          float v1060_data = r2[4];
          float v1061_data = s1[4];
          float v1066_data = s1[13];
          float v1071_data = s1[22];
          float v1076_data = s1[31];
          float v1081_data = s1[40];
          float v1086_data = s1[49];
          float v1091_data = s1[58];
          float v1096_data = s1[67];
          float v1101_data = s1[76];
          float v1105_data = r2[5];
          float v1106_data = s1[5];
          float v1111_data = s1[14];
          float v1116_data = s1[23];
          float v1121_data = s1[32];
          float v1126_data = s1[41];
          float v1131_data = s1[50];
          float v1136_data = s1[59];
          float v1141_data = s1[68];
          float v1146_data = s1[77];
          float v1150_data = r2[6];
          float v1151_data = s1[6];
          float v1156_data = s1[15];
          float v1161_data = s1[24];
          float v1166_data = s1[33];
          float v1171_data = s1[42];
          float v1176_data = s1[51];
          float v1181_data = s1[60];
          float v1186_data = s1[69];
          float v1191_data = s1[78];
          float v1195_data = r2[7];
          float v1196_data = s1[7];
          float v1201_data = s1[16];
          float v1204_p = (((((((v880_data * v886_data) + (v925_data * v931_data)) + (v970_data * v976_data)) + (v1015_data * v1021_data)) + (v1060_data * v1066_data)) + (v1105_data * v1111_data)) + (v1150_data * v1156_data)) + (v1195_data * v1201_data);
          float v1206_data = s1[25];
          float v1209_p = (((((((v880_data * v891_data) + (v925_data * v936_data)) + (v970_data * v981_data)) + (v1015_data * v1026_data)) + (v1060_data * v1071_data)) + (v1105_data * v1116_data)) + (v1150_data * v1161_data)) + (v1195_data * v1206_data);
          float v1211_data = s1[34];
          float v1214_p = (((((((v880_data * v896_data) + (v925_data * v941_data)) + (v970_data * v986_data)) + (v1015_data * v1031_data)) + (v1060_data * v1076_data)) + (v1105_data * v1121_data)) + (v1150_data * v1166_data)) + (v1195_data * v1211_data);
          float v1216_data = s1[43];
          float v1219_p = (((((((v880_data * v901_data) + (v925_data * v946_data)) + (v970_data * v991_data)) + (v1015_data * v1036_data)) + (v1060_data * v1081_data)) + (v1105_data * v1126_data)) + (v1150_data * v1171_data)) + (v1195_data * v1216_data);
          float v1221_data = s1[52];
          float v1224_p = (((((((v880_data * v906_data) + (v925_data * v951_data)) + (v970_data * v996_data)) + (v1015_data * v1041_data)) + (v1060_data * v1086_data)) + (v1105_data * v1131_data)) + (v1150_data * v1176_data)) + (v1195_data * v1221_data);
          float v1226_data = s1[61];
          float v1229_p = (((((((v880_data * v911_data) + (v925_data * v956_data)) + (v970_data * v1001_data)) + (v1015_data * v1046_data)) + (v1060_data * v1091_data)) + (v1105_data * v1136_data)) + (v1150_data * v1181_data)) + (v1195_data * v1226_data);
          float v1231_data = s1[70];
          float v1234_p = (((((((v880_data * v916_data) + (v925_data * v961_data)) + (v970_data * v1006_data)) + (v1015_data * v1051_data)) + (v1060_data * v1096_data)) + (v1105_data * v1141_data)) + (v1150_data * v1186_data)) + (v1195_data * v1231_data);
          float v1236_data = s1[79];
          float v1239_p = (((((((v880_data * v921_data) + (v925_data * v966_data)) + (v970_data * v1011_data)) + (v1015_data * v1056_data)) + (v1060_data * v1101_data)) + (v1105_data * v1146_data)) + (v1150_data * v1191_data)) + (v1195_data * v1236_data);
          float v1240_data = r2[8];
          float v1241_data = s1[8];
          ir3[0] = (((((((((v880_data * v881_data) + (v925_data * v926_data)) + (v970_data * v971_data)) + (v1015_data * v1016_data)) + (v1060_data * v1061_data)) + (v1105_data * v1106_data)) + (v1150_data * v1151_data)) + (v1195_data * v1196_data)) + (v1240_data * v1241_data));
          float v1246_data = s1[17];
          ir3[1] = (v1204_p + (v1240_data * v1246_data));
          float v1251_data = s1[26];
          ir3[2] = (v1209_p + (v1240_data * v1251_data));
          float v1256_data = s1[35];
          ir3[3] = (v1214_p + (v1240_data * v1256_data));
          float v1261_data = s1[44];
          ir3[4] = (v1219_p + (v1240_data * v1261_data));
          float v1266_data = s1[53];
          ir3[5] = (v1224_p + (v1240_data * v1266_data));
          float v1271_data = s1[62];
          ir3[6] = (v1229_p + (v1240_data * v1271_data));
          float v1276_data = s1[71];
          ir3[7] = (v1234_p + (v1240_data * v1276_data));
          float v1281_data = s1[80];
          ir3[8] = (v1239_p + (v1240_data * v1281_data));
          // r3 = ir3
          // glb_m3 = store{r>g}(r3);
          #pragma unroll
          for (int32_t v1289_i0 = 0; v1289_i0 < 1; ++v1289_i0) {
            int32_t v1294_lead = v1308_lead + (v1289_i0 * 32);
            #pragma unroll
            for (int32_t v1290_i1 = 0; v1290_i1 < 9; ++v1290_i1) {
              float v1292_data = ir3[v1290_i1];
              glb_m3[(v1294_lead + (v1290_i1 * 32))] = v1292_data;
            }
          }
          __syncwarp();
        }
        else {
          __pipeline_wait_prior(0);
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t v1312_i0 = 0; v1312_i0 < 2; ++v1312_i0) {
            int32_t v1314_lead = v1308_lead + (v1312_i0 * 32);
            #pragma unroll
            for (int32_t v1315_i1 = 0; v1315_i1 < 9; ++v1315_i1) {
              float v1318_data = allowed_next ? (__ldcg(&wrap_glb_m1[(v1314_lead + (v1315_i1 * 64))])) : (0.0f);
              r0[(v1312_i0 + (v1315_i1 * 2))] = v1318_data;
            }
          }
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        if (allowed_next) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 0], 4);
        }
        if (allowed_next) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 32], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 32], 4);
        }
        if (v1340_g) {
          if (allowed_next) {
            __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 64], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 64], 4);
          }
        }
        __pipeline_commit();
        v1302_flagWord = v1303_flagWordNext;
        v1303_flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}


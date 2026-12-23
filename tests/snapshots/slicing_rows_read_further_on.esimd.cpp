// === base name ===
kernel_85b0acb99186b887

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_85b0acb99186b887 = {{1, 8, 1}, 32, 64, 1, 8, 6144, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_85b0acb99186b887(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_85b0acb99186b887(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_85b0acb99186b887(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  sycl::range<3> block (1, 8, 1);
  tensorforge::LaunchConfig config{};
  config.grid[0] = (numElements0 + 8 - 1) / 8;
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 1;
  config.block[1] = 8;
  config.block[2] = 1;
  config.sharedMemBytes = 1536 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_85b0acb99186b887(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_85b0acb99186b887(numElements0, streamPtr);
  sycl::range<3> block (config.block[0], config.block[1], config.block[2]);
  sycl::range<3> grid (config.grid[0], config.grid[1], config.grid[2]);
  if (streamPtr == nullptr) {
    throw std::invalid_argument("stream may not be null!");
  }
  sycl::queue *stream = static_cast<sycl::queue *>(streamPtr);
  kernel_kernel_85b0acb99186b887(stream, grid, block, m0, m0_extraOffset, m1, m1_extraOffset, m2, m2_extraOffset, m3, m3_extraOffset, m4, m4_extraOffset, numElements0, flags0);
  CHECK_ERR;
}


// === kernel ===
class kernel_kernel_85b0acb99186b887_k;
inline void kernel_kernel_85b0acb99186b887(sycl::queue *stream, sycl::range<3> group_count, sycl::range<3> group_size, float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    cgh.parallel_for<kernel_kernel_85b0acb99186b887_k>(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, [=](sycl::nd_item<3> item) [[intel::sycl_explicit_simd]] [[intel::kernel_args_restrict]] {
      tensorforge::slmReserve<1536 * sizeof(float)>(); {
        using namespace tensorforge::literals;
        // generated with TensorForge. Version: 0.0.1
        // options: default
        // launch: 32 lanes (64 active) x 8 per block = block 1x8x1, 6144 B shared, occupancy grid
        // operands:
        //   m0 64×9(64×9) {0..64}×{0..9} pointer_based
        //   m1 64×9(64×9) {0..64}×{0..9} pointer_based
        //   m2 9×9(9×9) {0..9}×{0..9} pointer_based
        //   m3 32×9(32×9) {0..32}×{0..9} pointer_based
        //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        //   m3[i,j] = m0[i,k]@{8..40}×{0..9} × m4[k,j]
        // tensorforge-meta: {"fp":"float","launch":{"active_threads":64,"block":[1,8,1],"cooperative":false,"lead_width":1,"mults_per_block":8,"persistent":true,"sections":[{"barrier":false,"mults_per_block":8,"shared_elements":1536}],"shared_bytes":6144,"shared_elements":1536,"threads_per_mult":32},"loops":[],"operands":[{"addressing":"pointer_based","alias":"M","bbox":[[0,0],[64,9]],"name":"m0","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"A","bbox":[[0,0],[64,9]],"name":"m1","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"B","bbox":[[0,0],[9,9]],"name":"m2","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"pointer_based","alias":"C","bbox":[[0,0],[32,9]],"name":"m3","ordered":false,"parts":1,"shape":[32,9],"variant":false},{"addressing":"pointer_based","alias":"E","bbox":[[0,0],[9,9]],"name":"m4","ordered":false,"parts":1,"shape":[9,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m3","offset":[0,0],"shape":[32,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m0","offset":[8,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m4","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
        {
          tensorforge::SlmPtr<float> totalShrMem = tensorforge::SlmPtr<float>(0);
          tensorforge::SlmPtr<float> localShrMem0 = totalShrMem + (192 * item.get_local_id(1) + 0);
          size_t v3_batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          tensorforge::SlmPtr<float> s0 = localShrMem0 + (0);
          tensorforge::SlmPtr<float> s1 = localShrMem0 + (96);
          tensorforge::intel_esimd::simd<float, 576> r0(0.0f);
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[v3_batchId1];
          size_t v1294_flagSecondAhead = v3_batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((v1294_flagSecondAhead < numElements0) ? v1294_flagSecondAhead : v3_batchId1)];
          const bool allowed_peel = static_cast<bool>(flagWordFirst);
          const float *const __restrict__ peel_glb_m1 = &m1[v3_batchId1][0 + m1_extraOffset];
          if (allowed_peel) {
            // r0 = load{g>r}(peel_glb_m1);
            #pragma unroll
            for (int32_t v1310_i0 = 0; v1310_i0 < 2; ++v1310_i0) {
              int32_t v1311_lead = v1310_i0 * 32;
              #pragma unroll
              for (int32_t v1312_i1 = 0; v1312_i1 < 9; ++v1312_i1) {
                int32_t v1314_a = v1311_lead + (v1312_i1 * 64);
                tensorforge::intel_esimd::simd<float, 32> v1315_data;
                v1315_data.copy_from(peel_glb_m1 + (v1314_a));
                r0.template select<32, 1>(v1314_a) = v1315_data;
              }
            }
          }
          const float *const __restrict__ peel_glb_m2 = &m2[v3_batchId1][0 + m2_extraOffset];
          if (allowed_peel) {
            // s0 = load{g>s}(peel_glb_m2[0, 1])
            tensorforge::intel_esimd::simd<float, 64> v1324_ld;
            v1324_ld.copy_from(peel_glb_m2 + (0 + 0 + 2 * 0 + 0));
            tensorforge::slmStore<float, 64>(s0 + (0 + 0 + 2 * 0 + 0), v1324_ld);
            tensorforge::intel_esimd::simd<float, 17> v1325_ld;
            v1325_ld.copy_from(peel_glb_m2 + (0 + 0 + 1 * 0 + 64));
            tensorforge::slmStore<float, 17>(s0 + (0 + 0 + 1 * 0 + 64), v1325_ld);
          }
          uint32_t v1298_flagWord(flagWordFirst);
          uint32_t v1299_flagWordNext(flagWordSecond);
          for (size_t v9_batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); v9_batchId0 < numElements0; v9_batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t v10_ahead1 = v9_batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t v12_batchId1 = (v10_ahead1 < numElements0) ? v10_ahead1 : v9_batchId0;
            const float *const __restrict__ wrap_glb_m1 = &m1[v12_batchId1][0 + m1_extraOffset];
            const float *const __restrict__ wrap_glb_m2 = &m2[v12_batchId1][0 + m2_extraOffset];
            size_t v1330_flagAheadAhead = v12_batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((v1330_flagAheadAhead < numElements0) ? v1330_flagAheadAhead : v12_batchId1)];
            const bool allowed = static_cast<bool>(v1298_flagWord);
            const bool allowed_next = static_cast<bool>(v1299_flagWordNext);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[v9_batchId0][0 + m0_extraOffset];
              float *const __restrict__ glb_m3 = &m3[v9_batchId0][0 + m3_extraOffset];
              const float *const __restrict__ glb_m4 = &m4[v9_batchId0][0 + m4_extraOffset];
              tensorforge::intel_esimd::simd<float, 576> r1(0.0f);
              // ir1 = +(r0 * s0)
              // [(0, 64), (0, 9)] [(0, 9)]
              tensorforge::intel_esimd::simd<float, 576> ir1(0.0f);
              tensorforge::intel_esimd::simd<float, 32> v35_data(r0.template select<32, 1>(0));
              tensorforge::intel_esimd::simd<float, 80> s0_w0 = tensorforge::slmLoad<float, 80>(s0 + 0);
              float v36_data = s0_w0[0];
              float v41_data = s0_w0[9];
              float v46_data = s0_w0[18];
              float v51_data = s0_w0[27];
              float v56_data = s0_w0[36];
              float v61_data = s0_w0[45];
              float v66_data = s0_w0[54];
              float v71_data = s0_w0[63];
              float v76_data = s0_w0[72];
              tensorforge::intel_esimd::simd<float, 32> v80_data(r0.template select<32, 1>(32));
              tensorforge::intel_esimd::simd<float, 32> v125_data(r0.template select<32, 1>(64));
              float v126_data = s0_w0[1];
              float v131_data = s0_w0[10];
              float v136_data = s0_w0[19];
              float v141_data = s0_w0[28];
              float v146_data = s0_w0[37];
              float v151_data = s0_w0[46];
              float v156_data = s0_w0[55];
              float v161_data = s0_w0[64];
              float v166_data = s0_w0[73];
              tensorforge::intel_esimd::simd<float, 32> v170_data(r0.template select<32, 1>(96));
              tensorforge::intel_esimd::simd<float, 32> v215_data(r0.template select<32, 1>(128));
              float v216_data = s0_w0[2];
              float v221_data = s0_w0[11];
              float v226_data = s0_w0[20];
              float v231_data = s0_w0[29];
              float v236_data = s0_w0[38];
              float v241_data = s0_w0[47];
              float v246_data = s0_w0[56];
              float v251_data = s0_w0[65];
              float v256_data = s0_w0[74];
              tensorforge::intel_esimd::simd<float, 32> v260_data(r0.template select<32, 1>(160));
              tensorforge::intel_esimd::simd<float, 32> v305_data(r0.template select<32, 1>(192));
              float v306_data = s0_w0[3];
              float v311_data = s0_w0[12];
              float v316_data = s0_w0[21];
              float v321_data = s0_w0[30];
              float v326_data = s0_w0[39];
              float v331_data = s0_w0[48];
              float v336_data = s0_w0[57];
              float v341_data = s0_w0[66];
              float v346_data = s0_w0[75];
              tensorforge::intel_esimd::simd<float, 32> v350_data(r0.template select<32, 1>(224));
              tensorforge::intel_esimd::simd<float, 32> v395_data(r0.template select<32, 1>(256));
              float v396_data = s0_w0[4];
              float v401_data = s0_w0[13];
              float v406_data = s0_w0[22];
              float v411_data = s0_w0[31];
              float v416_data = s0_w0[40];
              float v421_data = s0_w0[49];
              float v426_data = s0_w0[58];
              tensorforge::intel_esimd::simd<float, 32> v429_p = ((((v35_data * v66_data) + (v125_data * v156_data)) + (v215_data * v246_data)) + (v305_data * v336_data)) + (v395_data * v426_data);
              float v431_data = s0_w0[67];
              tensorforge::intel_esimd::simd<float, 32> v434_p = ((((v35_data * v71_data) + (v125_data * v161_data)) + (v215_data * v251_data)) + (v305_data * v341_data)) + (v395_data * v431_data);
              float v436_data = s0_w0[76];
              tensorforge::intel_esimd::simd<float, 32> v439_p = ((((v35_data * v76_data) + (v125_data * v166_data)) + (v215_data * v256_data)) + (v305_data * v346_data)) + (v395_data * v436_data);
              tensorforge::intel_esimd::simd<float, 32> v440_data(r0.template select<32, 1>(288));
              tensorforge::intel_esimd::simd<float, 32> v444_p = ((((v80_data * v36_data) + (v170_data * v126_data)) + (v260_data * v216_data)) + (v350_data * v306_data)) + (v440_data * v396_data);
              tensorforge::intel_esimd::simd<float, 32> v449_p = ((((v80_data * v41_data) + (v170_data * v131_data)) + (v260_data * v221_data)) + (v350_data * v311_data)) + (v440_data * v401_data);
              tensorforge::intel_esimd::simd<float, 32> v454_p = ((((v80_data * v46_data) + (v170_data * v136_data)) + (v260_data * v226_data)) + (v350_data * v316_data)) + (v440_data * v406_data);
              tensorforge::intel_esimd::simd<float, 32> v459_p = ((((v80_data * v51_data) + (v170_data * v141_data)) + (v260_data * v231_data)) + (v350_data * v321_data)) + (v440_data * v411_data);
              tensorforge::intel_esimd::simd<float, 32> v464_p = ((((v80_data * v56_data) + (v170_data * v146_data)) + (v260_data * v236_data)) + (v350_data * v326_data)) + (v440_data * v416_data);
              tensorforge::intel_esimd::simd<float, 32> v469_p = ((((v80_data * v61_data) + (v170_data * v151_data)) + (v260_data * v241_data)) + (v350_data * v331_data)) + (v440_data * v421_data);
              tensorforge::intel_esimd::simd<float, 32> v474_p = ((((v80_data * v66_data) + (v170_data * v156_data)) + (v260_data * v246_data)) + (v350_data * v336_data)) + (v440_data * v426_data);
              tensorforge::intel_esimd::simd<float, 32> v479_p = ((((v80_data * v71_data) + (v170_data * v161_data)) + (v260_data * v251_data)) + (v350_data * v341_data)) + (v440_data * v431_data);
              tensorforge::intel_esimd::simd<float, 32> v484_p = ((((v80_data * v76_data) + (v170_data * v166_data)) + (v260_data * v256_data)) + (v350_data * v346_data)) + (v440_data * v436_data);
              tensorforge::intel_esimd::simd<float, 32> v485_data(r0.template select<32, 1>(320));
              float v486_data = s0_w0[5];
              tensorforge::intel_esimd::simd<float, 32> v489_p = (((((v35_data * v36_data) + (v125_data * v126_data)) + (v215_data * v216_data)) + (v305_data * v306_data)) + (v395_data * v396_data)) + (v485_data * v486_data);
              float v491_data = s0_w0[14];
              tensorforge::intel_esimd::simd<float, 32> v494_p = (((((v35_data * v41_data) + (v125_data * v131_data)) + (v215_data * v221_data)) + (v305_data * v311_data)) + (v395_data * v401_data)) + (v485_data * v491_data);
              float v496_data = s0_w0[23];
              tensorforge::intel_esimd::simd<float, 32> v499_p = (((((v35_data * v46_data) + (v125_data * v136_data)) + (v215_data * v226_data)) + (v305_data * v316_data)) + (v395_data * v406_data)) + (v485_data * v496_data);
              float v501_data = s0_w0[32];
              tensorforge::intel_esimd::simd<float, 32> v504_p = (((((v35_data * v51_data) + (v125_data * v141_data)) + (v215_data * v231_data)) + (v305_data * v321_data)) + (v395_data * v411_data)) + (v485_data * v501_data);
              float v506_data = s0_w0[41];
              tensorforge::intel_esimd::simd<float, 32> v509_p = (((((v35_data * v56_data) + (v125_data * v146_data)) + (v215_data * v236_data)) + (v305_data * v326_data)) + (v395_data * v416_data)) + (v485_data * v506_data);
              float v511_data = s0_w0[50];
              tensorforge::intel_esimd::simd<float, 32> v514_p = (((((v35_data * v61_data) + (v125_data * v151_data)) + (v215_data * v241_data)) + (v305_data * v331_data)) + (v395_data * v421_data)) + (v485_data * v511_data);
              float v516_data = s0_w0[59];
              // s1 = load{g>s}(glb_m4[0, 1])
              tensorforge::intel_esimd::simd<float, 64> v870_ld;
              v870_ld.copy_from(glb_m4 + (0 + 0 + 2 * 0 + 0));
              tensorforge::slmStore<float, 64>(s1 + (0 + 0 + 2 * 0 + 0), v870_ld);
              tensorforge::intel_esimd::simd<float, 17> v871_ld;
              v871_ld.copy_from(glb_m4 + (0 + 0 + 1 * 0 + 64));
              tensorforge::slmStore<float, 17>(s1 + (0 + 0 + 1 * 0 + 64), v871_ld);
              tensorforge::intel_esimd::simd<float, 80> s0_w1 = tensorforge::slmLoad<float, 80>(s0 + 6);
              float v521_data = s0_w1[62];
              float v526_data = s0_w1[71];
              tensorforge::intel_esimd::simd<float, 32> v530_data(r0.template select<32, 1>(352));
              tensorforge::intel_esimd::simd<float, 32> v575_data(r0.template select<32, 1>(384));
              float v576_data = s0_w1[0];
              float v581_data = s0_w1[9];
              float v586_data = s0_w1[18];
              float v591_data = s0_w1[27];
              float v596_data = s0_w1[36];
              float v601_data = s0_w1[45];
              float v606_data = s0_w1[54];
              float v611_data = s0_w1[63];
              float v616_data = s0_w1[72];
              tensorforge::intel_esimd::simd<float, 32> v620_data(r0.template select<32, 1>(416));
              tensorforge::intel_esimd::simd<float, 32> v665_data(r0.template select<32, 1>(448));
              float v666_data = s0_w1[1];
              float v671_data = s0_w1[10];
              tensorforge::intel_esimd::simd<float, 32> v674_p = (v494_p + (v575_data * v581_data)) + (v665_data * v671_data);
              float v676_data = s0_w1[19];
              tensorforge::intel_esimd::simd<float, 32> v679_p = (v499_p + (v575_data * v586_data)) + (v665_data * v676_data);
              float v681_data = s0_w1[28];
              tensorforge::intel_esimd::simd<float, 32> v684_p = (v504_p + (v575_data * v591_data)) + (v665_data * v681_data);
              float v686_data = s0_w1[37];
              tensorforge::intel_esimd::simd<float, 32> v689_p = (v509_p + (v575_data * v596_data)) + (v665_data * v686_data);
              float v691_data = s0_w1[46];
              tensorforge::intel_esimd::simd<float, 32> v694_p = (v514_p + (v575_data * v601_data)) + (v665_data * v691_data);
              float v696_data = s0_w1[55];
              tensorforge::intel_esimd::simd<float, 32> v699_p = ((v429_p + (v485_data * v516_data)) + (v575_data * v606_data)) + (v665_data * v696_data);
              float v701_data = s0_w1[64];
              tensorforge::intel_esimd::simd<float, 32> v704_p = ((v434_p + (v485_data * v521_data)) + (v575_data * v611_data)) + (v665_data * v701_data);
              float v706_data = s0_w1[73];
              tensorforge::intel_esimd::simd<float, 32> v709_p = ((v439_p + (v485_data * v526_data)) + (v575_data * v616_data)) + (v665_data * v706_data);
              tensorforge::intel_esimd::simd<float, 32> v710_data(r0.template select<32, 1>(480));
              tensorforge::intel_esimd::simd<float, 32> v714_p = ((v444_p + (v530_data * v486_data)) + (v620_data * v576_data)) + (v710_data * v666_data);
              tensorforge::intel_esimd::simd<float, 32> v719_p = ((v449_p + (v530_data * v491_data)) + (v620_data * v581_data)) + (v710_data * v671_data);
              tensorforge::intel_esimd::simd<float, 32> v724_p = ((v454_p + (v530_data * v496_data)) + (v620_data * v586_data)) + (v710_data * v676_data);
              tensorforge::intel_esimd::simd<float, 32> v729_p = ((v459_p + (v530_data * v501_data)) + (v620_data * v591_data)) + (v710_data * v681_data);
              tensorforge::intel_esimd::simd<float, 32> v734_p = ((v464_p + (v530_data * v506_data)) + (v620_data * v596_data)) + (v710_data * v686_data);
              tensorforge::intel_esimd::simd<float, 32> v739_p = ((v469_p + (v530_data * v511_data)) + (v620_data * v601_data)) + (v710_data * v691_data);
              tensorforge::intel_esimd::simd<float, 32> v744_p = ((v474_p + (v530_data * v516_data)) + (v620_data * v606_data)) + (v710_data * v696_data);
              tensorforge::intel_esimd::simd<float, 32> v749_p = ((v479_p + (v530_data * v521_data)) + (v620_data * v611_data)) + (v710_data * v701_data);
              tensorforge::intel_esimd::simd<float, 32> v754_p = ((v484_p + (v530_data * v526_data)) + (v620_data * v616_data)) + (v710_data * v706_data);
              tensorforge::intel_esimd::simd<float, 32> v755_data(r0.template select<32, 1>(512));
              float v756_data = s0_w1[2];
              ir1.template select<32, 1>(0) = (((v489_p + (v575_data * v576_data)) + (v665_data * v666_data)) + (v755_data * v756_data));
              float v761_data = s0_w1[11];
              ir1.template select<32, 1>(64) = (v674_p + (v755_data * v761_data));
              float v766_data = s0_w1[20];
              ir1.template select<32, 1>(128) = (v679_p + (v755_data * v766_data));
              float v771_data = s0_w1[29];
              ir1.template select<32, 1>(192) = (v684_p + (v755_data * v771_data));
              float v776_data = s0_w1[38];
              ir1.template select<32, 1>(256) = (v689_p + (v755_data * v776_data));
              float v781_data = s0_w1[47];
              ir1.template select<32, 1>(320) = (v694_p + (v755_data * v781_data));
              float v786_data = s0_w1[56];
              ir1.template select<32, 1>(384) = (v699_p + (v755_data * v786_data));
              float v791_data = s0_w1[65];
              ir1.template select<32, 1>(448) = (v704_p + (v755_data * v791_data));
              float v796_data = s0_w1[74];
              ir1.template select<32, 1>(512) = (v709_p + (v755_data * v796_data));
              tensorforge::intel_esimd::simd<float, 32> v800_data(r0.template select<32, 1>(544));
              ir1.template select<32, 1>(32) = (v714_p + (v800_data * v756_data));
              ir1.template select<32, 1>(96) = (v719_p + (v800_data * v761_data));
              ir1.template select<32, 1>(160) = (v724_p + (v800_data * v766_data));
              ir1.template select<32, 1>(224) = (v729_p + (v800_data * v771_data));
              ir1.template select<32, 1>(288) = (v734_p + (v800_data * v776_data));
              ir1.template select<32, 1>(352) = (v739_p + (v800_data * v781_data));
              ir1.template select<32, 1>(416) = (v744_p + (v800_data * v786_data));
              ir1.template select<32, 1>(480) = (v749_p + (v800_data * v791_data));
              ir1.template select<32, 1>(544) = (v754_p + (v800_data * v796_data));
              // r1 = ir1
              // glb_m0 = store{r>g}(r1);
              #pragma unroll
              for (int32_t v851_i0 = 0; v851_i0 < 2; ++v851_i0) {
                int32_t v853_a = v851_i0 * 32;
                #pragma unroll
                for (int32_t v852_i1 = 0; v852_i1 < 9; ++v852_i1) {
                  int32_t v854_a = v852_i1 * 64;
                  tensorforge::intel_esimd::simd<float, 32> v856_data(ir1.template select<32, 1>((v853_a + v854_a)));
                  v856_data.copy_to(glb_m0 + ((v853_a + v854_a)));
                }
              }
              tensorforge::intel_esimd::simd<float, 288> r2(0.0f);
              // r2 = load{g>r}(glb_m0);
              if (allowed_next) {
                // r0 = load{g>r}(wrap_glb_m1);
                #pragma unroll
                for (int32_t v1316_i0 = 0; v1316_i0 < 2; ++v1316_i0) {
                  int32_t v1317_lead = v1316_i0 * 32;
                  #pragma unroll
                  for (int32_t v1318_i1 = 0; v1318_i1 < 9; ++v1318_i1) {
                    int32_t v1320_a = v1317_lead + (v1318_i1 * 64);
                    tensorforge::intel_esimd::simd<float, 32> v1321_data;
                    v1321_data.copy_from(wrap_glb_m1 + (v1320_a));
                    r0.template select<32, 1>(v1320_a) = v1321_data;
                  }
                }
              }
              #pragma unroll
              for (int32_t v860_i0 = 0; v860_i0 < 1; ++v860_i0) {
                int32_t v862_lead = v860_i0 * 32;
                int32_t v864_off = v862_lead + 8;
                #pragma unroll
                for (int32_t v861_i1 = 0; v861_i1 < 9; ++v861_i1) {
                  tensorforge::intel_esimd::simd<float, 32> v867_data;
                  v867_data.copy_from(glb_m0 + ((v864_off + (v861_i1 * 64))));
                  r2.template select<32, 1>((v862_lead + (v861_i1 * 32))) = v867_data;
                }
              }
              tensorforge::intel_esimd::simd<float, 288> r3(0.0f);
              // ir3 = +(r2 * s1)
              // [(0, 32), (0, 9)] [(0, 9)]
              tensorforge::intel_esimd::simd<float, 288> ir3(0.0f);
              tensorforge::intel_esimd::simd<float, 32> v874_data(r2.template select<32, 1>(0));
              tensorforge::intel_esimd::simd<float, 96> s1_w2 = tensorforge::slmLoad<float, 96>(s1 + 0);
              float v875_data = s1_w2[0];
              float v880_data = s1_w2[9];
              float v885_data = s1_w2[18];
              float v890_data = s1_w2[27];
              float v895_data = s1_w2[36];
              float v900_data = s1_w2[45];
              float v905_data = s1_w2[54];
              float v910_data = s1_w2[63];
              float v915_data = s1_w2[72];
              tensorforge::intel_esimd::simd<float, 32> v919_data(r2.template select<32, 1>(32));
              float v920_data = s1_w2[1];
              float v925_data = s1_w2[10];
              float v930_data = s1_w2[19];
              float v935_data = s1_w2[28];
              float v940_data = s1_w2[37];
              float v945_data = s1_w2[46];
              float v950_data = s1_w2[55];
              float v955_data = s1_w2[64];
              float v960_data = s1_w2[73];
              tensorforge::intel_esimd::simd<float, 32> v964_data(r2.template select<32, 1>(64));
              float v965_data = s1_w2[2];
              float v970_data = s1_w2[11];
              float v975_data = s1_w2[20];
              float v980_data = s1_w2[29];
              float v985_data = s1_w2[38];
              float v990_data = s1_w2[47];
              float v995_data = s1_w2[56];
              float v1000_data = s1_w2[65];
              float v1005_data = s1_w2[74];
              tensorforge::intel_esimd::simd<float, 32> v1009_data(r2.template select<32, 1>(96));
              float v1010_data = s1_w2[3];
              float v1015_data = s1_w2[12];
              float v1020_data = s1_w2[21];
              float v1025_data = s1_w2[30];
              float v1030_data = s1_w2[39];
              float v1035_data = s1_w2[48];
              float v1040_data = s1_w2[57];
              float v1045_data = s1_w2[66];
              float v1050_data = s1_w2[75];
              tensorforge::intel_esimd::simd<float, 32> v1054_data(r2.template select<32, 1>(128));
              float v1055_data = s1_w2[4];
              float v1060_data = s1_w2[13];
              float v1065_data = s1_w2[22];
              float v1070_data = s1_w2[31];
              float v1075_data = s1_w2[40];
              float v1080_data = s1_w2[49];
              float v1085_data = s1_w2[58];
              float v1090_data = s1_w2[67];
              float v1095_data = s1_w2[76];
              tensorforge::intel_esimd::simd<float, 32> v1099_data(r2.template select<32, 1>(160));
              float v1100_data = s1_w2[5];
              float v1105_data = s1_w2[14];
              float v1110_data = s1_w2[23];
              float v1115_data = s1_w2[32];
              float v1120_data = s1_w2[41];
              float v1125_data = s1_w2[50];
              float v1130_data = s1_w2[59];
              float v1135_data = s1_w2[68];
              float v1140_data = s1_w2[77];
              tensorforge::intel_esimd::simd<float, 32> v1144_data(r2.template select<32, 1>(192));
              float v1145_data = s1_w2[6];
              float v1150_data = s1_w2[15];
              float v1155_data = s1_w2[24];
              float v1160_data = s1_w2[33];
              float v1165_data = s1_w2[42];
              float v1170_data = s1_w2[51];
              float v1175_data = s1_w2[60];
              float v1180_data = s1_w2[69];
              float v1185_data = s1_w2[78];
              tensorforge::intel_esimd::simd<float, 32> v1189_data(r2.template select<32, 1>(224));
              float v1190_data = s1_w2[7];
              float v1195_data = s1_w2[16];
              tensorforge::intel_esimd::simd<float, 32> v1198_p = (((((((v874_data * v880_data) + (v919_data * v925_data)) + (v964_data * v970_data)) + (v1009_data * v1015_data)) + (v1054_data * v1060_data)) + (v1099_data * v1105_data)) + (v1144_data * v1150_data)) + (v1189_data * v1195_data);
              float v1200_data = s1_w2[25];
              tensorforge::intel_esimd::simd<float, 32> v1203_p = (((((((v874_data * v885_data) + (v919_data * v930_data)) + (v964_data * v975_data)) + (v1009_data * v1020_data)) + (v1054_data * v1065_data)) + (v1099_data * v1110_data)) + (v1144_data * v1155_data)) + (v1189_data * v1200_data);
              float v1205_data = s1_w2[34];
              tensorforge::intel_esimd::simd<float, 32> v1208_p = (((((((v874_data * v890_data) + (v919_data * v935_data)) + (v964_data * v980_data)) + (v1009_data * v1025_data)) + (v1054_data * v1070_data)) + (v1099_data * v1115_data)) + (v1144_data * v1160_data)) + (v1189_data * v1205_data);
              float v1210_data = s1_w2[43];
              tensorforge::intel_esimd::simd<float, 32> v1213_p = (((((((v874_data * v895_data) + (v919_data * v940_data)) + (v964_data * v985_data)) + (v1009_data * v1030_data)) + (v1054_data * v1075_data)) + (v1099_data * v1120_data)) + (v1144_data * v1165_data)) + (v1189_data * v1210_data);
              float v1215_data = s1_w2[52];
              tensorforge::intel_esimd::simd<float, 32> v1218_p = (((((((v874_data * v900_data) + (v919_data * v945_data)) + (v964_data * v990_data)) + (v1009_data * v1035_data)) + (v1054_data * v1080_data)) + (v1099_data * v1125_data)) + (v1144_data * v1170_data)) + (v1189_data * v1215_data);
              float v1220_data = s1_w2[61];
              tensorforge::intel_esimd::simd<float, 32> v1223_p = (((((((v874_data * v905_data) + (v919_data * v950_data)) + (v964_data * v995_data)) + (v1009_data * v1040_data)) + (v1054_data * v1085_data)) + (v1099_data * v1130_data)) + (v1144_data * v1175_data)) + (v1189_data * v1220_data);
              float v1225_data = s1_w2[70];
              tensorforge::intel_esimd::simd<float, 32> v1228_p = (((((((v874_data * v910_data) + (v919_data * v955_data)) + (v964_data * v1000_data)) + (v1009_data * v1045_data)) + (v1054_data * v1090_data)) + (v1099_data * v1135_data)) + (v1144_data * v1180_data)) + (v1189_data * v1225_data);
              float v1230_data = s1_w2[79];
              tensorforge::intel_esimd::simd<float, 32> v1233_p = (((((((v874_data * v915_data) + (v919_data * v960_data)) + (v964_data * v1005_data)) + (v1009_data * v1050_data)) + (v1054_data * v1095_data)) + (v1099_data * v1140_data)) + (v1144_data * v1185_data)) + (v1189_data * v1230_data);
              tensorforge::intel_esimd::simd<float, 32> v1234_data(r2.template select<32, 1>(256));
              float v1235_data = s1_w2[8];
              ir3.template select<32, 1>(0) = (((((((((v874_data * v875_data) + (v919_data * v920_data)) + (v964_data * v965_data)) + (v1009_data * v1010_data)) + (v1054_data * v1055_data)) + (v1099_data * v1100_data)) + (v1144_data * v1145_data)) + (v1189_data * v1190_data)) + (v1234_data * v1235_data));
              float v1240_data = s1_w2[17];
              ir3.template select<32, 1>(32) = (v1198_p + (v1234_data * v1240_data));
              float v1245_data = s1_w2[26];
              ir3.template select<32, 1>(64) = (v1203_p + (v1234_data * v1245_data));
              float v1250_data = s1_w2[35];
              ir3.template select<32, 1>(96) = (v1208_p + (v1234_data * v1250_data));
              float v1255_data = s1_w2[44];
              ir3.template select<32, 1>(128) = (v1213_p + (v1234_data * v1255_data));
              float v1260_data = s1_w2[53];
              ir3.template select<32, 1>(160) = (v1218_p + (v1234_data * v1260_data));
              float v1265_data = s1_w2[62];
              ir3.template select<32, 1>(192) = (v1223_p + (v1234_data * v1265_data));
              float v1270_data = s1_w2[71];
              ir3.template select<32, 1>(224) = (v1228_p + (v1234_data * v1270_data));
              float v1275_data = s1_w2[80];
              ir3.template select<32, 1>(256) = (v1233_p + (v1234_data * v1275_data));
              // r3 = ir3
              // glb_m3 = store{r>g}(r3);
              #pragma unroll
              for (int32_t v1285_i0 = 0; v1285_i0 < 1; ++v1285_i0) {
                int32_t v1287_a = v1285_i0 * 32;
                #pragma unroll
                for (int32_t v1286_i1 = 0; v1286_i1 < 9; ++v1286_i1) {
                  int32_t v1288_a = v1286_i1 * 32;
                  tensorforge::intel_esimd::simd<float, 32> v1290_data(ir3.template select<32, 1>(v1288_a));
                  v1290_data.copy_to(glb_m3 + ((v1287_a + v1288_a)));
                }
              }
            }
            else {
              if (allowed_next) {
                // r0 = load{g>r}(wrap_glb_m1);
                #pragma unroll
                for (int32_t v1304_i0 = 0; v1304_i0 < 2; ++v1304_i0) {
                  int32_t v1305_lead = v1304_i0 * 32;
                  #pragma unroll
                  for (int32_t v1306_i1 = 0; v1306_i1 < 9; ++v1306_i1) {
                    int32_t v1308_a = v1305_lead + (v1306_i1 * 64);
                    tensorforge::intel_esimd::simd<float, 32> v1309_data;
                    v1309_data.copy_from(wrap_glb_m1 + (v1308_a));
                    r0.template select<32, 1>(v1308_a) = v1309_data;
                  }
                }
              }
            }
            if (allowed_next) {
              // s0 = load{g>s}(wrap_glb_m2[0, 1])
              tensorforge::intel_esimd::simd<float, 64> v1326_ld;
              v1326_ld.copy_from(wrap_glb_m2 + (0 + 0 + 2 * 0 + 0));
              tensorforge::slmStore<float, 64>(s0 + (0 + 0 + 2 * 0 + 0), v1326_ld);
              tensorforge::intel_esimd::simd<float, 17> v1327_ld;
              v1327_ld.copy_from(wrap_glb_m2 + (0 + 0 + 1 * 0 + 64));
              tensorforge::slmStore<float, 17>(s0 + (0 + 0 + 1 * 0 + 64), v1327_ld);
            }
            v1298_flagWord = v1299_flagWordNext;
            v1299_flagWordNext = flagWordAhead;
          }
        }
      }
    });
  });
}


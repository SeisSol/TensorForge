// === base name ===
kernel_8865a39f21a3219e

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_8865a39f21a3219e = {{1, 16, 1}, 16, 40, 1, 16, 36864, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_8865a39f21a3219e(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_8865a39f21a3219e(const double * m0, size_t m0_extraOffset, const double * m1, size_t m1_extraOffset, double * m2, size_t m2_extraOffset, const double * m3, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_8865a39f21a3219e(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  sycl::range<3> block (1, 16, 1);
  tensorforge::LaunchConfig config{};
  config.grid[0] = (numElements0 + 16 - 1) / 16;
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 1;
  config.block[1] = 16;
  config.block[2] = 1;
  config.sharedMemBytes = 4608 * sizeof(double);
  config.cooperative = false;
  return config;
}
void launcher_kernel_8865a39f21a3219e(const double * m0, size_t m0_extraOffset, const double * m1, size_t m1_extraOffset, double * m2, size_t m2_extraOffset, const double * m3, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_8865a39f21a3219e(numElements0, streamPtr);
  sycl::range<3> block (config.block[0], config.block[1], config.block[2]);
  sycl::range<3> grid (config.grid[0], config.grid[1], config.grid[2]);
  if (streamPtr == nullptr) {
    throw std::invalid_argument("stream may not be null!");
  }
  sycl::queue *stream = static_cast<sycl::queue *>(streamPtr);
  kernel_kernel_8865a39f21a3219e(stream, grid, block, m0, m0_extraOffset, m1, m1_extraOffset, m2, m2_extraOffset, m3, numElements0, flags0);
  CHECK_ERR;
}


// === kernel ===
class kernel_kernel_8865a39f21a3219e_k;
inline void kernel_kernel_8865a39f21a3219e(sycl::queue *stream, sycl::range<3> group_count, sycl::range<3> group_size, const double * m0, size_t m0_extraOffset, const double * m1, size_t m1_extraOffset, double * m2, size_t m2_extraOffset, const double * m3, size_t numElements0, unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    cgh.parallel_for<kernel_kernel_8865a39f21a3219e_k>(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, [=](sycl::nd_item<3> item) [[intel::sycl_explicit_simd]] [[intel::kernel_args_restrict]] {
      tensorforge::slmReserve<4608 * sizeof(double)>(); {
        using namespace tensorforge::literals;
        // generated with TensorForge. Version: 0.0.1
        // options: amd_matrix_k4=1,lanes_per_mult=16
        // launch: 16 lanes (40 active) x 16 per block = block 1x16x1, 36864 B shared, occupancy grid
        // operands:
        //   m0 30×9(30×9) {0..30}×{0..9} strided
        //   m1 9×9(9×9) {0..9}×{0..9} strided
        //   m2 40×9(40×9) {0..40}×{0..9} strided
        //   m3 40×30(40×30) {0..40}×{0..30} none
        // operations:
        //   t0[i,j] = m0[i,k] × m1[k,j]
        //   m2[i,j] = m3[i,k]@{0..40}×{1..30} × t0[k,j]@{1..30}×{0..9}
        // tensorforge-meta: {"fp":"double","launch":{"active_threads":40,"block":[1,16,1],"cooperative":false,"lead_width":1,"mults_per_block":16,"persistent":true,"sections":[{"barrier":false,"mults_per_block":16,"shared_elements":4608}],"shared_bytes":36864,"shared_elements":4608,"threads_per_mult":16},"loops":[],"operands":[{"addressing":"strided","alias":"X","bbox":[[0,0],[30,9]],"name":"m0","ordered":false,"parts":1,"shape":[30,9],"variant":false},{"addressing":"strided","alias":"S","bbox":[[0,0],[9,9]],"name":"m1","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"strided","alias":"C","bbox":[[0,0],[40,9]],"name":"m2","ordered":false,"parts":1,"shape":[40,9],"variant":false},{"addressing":"none","alias":"A","bbox":[[0,0],[40,30]],"name":"m3","ordered":false,"parts":1,"shape":[40,30],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[30,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[30,9]},"kind":"multilinear","ops":[{"addressing":"strided","bbox":[[0,0],[30,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[30,9]},{"addressing":"strided","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"strided","bbox":[[0,0],[40,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[40,9]},"kind":"multilinear","ops":[{"addressing":"none","bbox":[[0,1],[40,30]],"is_tmp":false,"name":"m3","offset":[0,0],"shape":[40,30]},{"addressing":"strided","bbox":[[1,0],[30,9]],"is_tmp":true,"name":"t0","offset":[0,0],"shape":[30,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
        {
          tensorforge::SlmPtr<double> totalShrMem = tensorforge::SlmPtr<double>(0);
          tensorforge::SlmPtr<double> localShrMem0 = totalShrMem + (288 * item.get_local_id(1) + 0);
          size_t v3_batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          const double *const __restrict__ glb_m3 = &m3[0];
          tensorforge::SlmPtr<double> s0 = localShrMem0 + (0);
          tensorforge::SlmPtr<double> s1 = localShrMem0 + (0);
          tensorforge::intel_esimd::simd<double, 288> r0(0.0);
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[v3_batchId1];
          size_t v4453_flagSecondAhead = v3_batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((v4453_flagSecondAhead < numElements0) ? v4453_flagSecondAhead : v3_batchId1)];
          const double *const __restrict__ peel_glb_m0 = &m0[v3_batchId1 * 270 + 0 + m0_extraOffset];
          // r0 = load{g>r}(peel_glb_m0);
          #pragma unroll
          for (int32_t v4477_i0 = 0; v4477_i0 < 1; ++v4477_i0) {
            int32_t v4478_lead = v4477_i0 * 16;
            #pragma unroll
            for (int32_t v4479_i1 = 0; v4479_i1 < 9; ++v4479_i1) {
              tensorforge::intel_esimd::simd<double, 16> v4482_data;
              v4482_data.copy_from(peel_glb_m0 + ((v4478_lead + (v4479_i1 * 30))));
              r0.template select<16, 1>((v4478_lead + (v4479_i1 * 32))) = v4482_data;
            }
          }
          #pragma unroll
          for (int32_t v4485_i1 = 0; v4485_i1 < 9; ++v4485_i1) {
            tensorforge::intel_esimd::simd<double, 16> v4488_data(0.0);
            tensorforge::intel_esimd::simd<double, 14> v4488_data_part;
            v4488_data_part.copy_from(peel_glb_m0 + ((16_i32 + (v4485_i1 * 30))));
            v4488_data.template select<14, 1>(0) = v4488_data_part;
            r0.template select<16, 1>((16 + (v4485_i1 * 32))) = v4488_data;
          }
          const double *const __restrict__ peel_glb_m1 = &m1[v3_batchId1 * 81 + 0 + m1_extraOffset];
          // s0 = load{g>s}(peel_glb_m1[0, 1])
          tensorforge::intel_esimd::simd<double, 32> v4507_ld;
          v4507_ld.copy_from(peel_glb_m1 + (0 + 0 + 2 * 0 + 0));
          tensorforge::slmStore<double, 32>(s0 + (0 + 0 + 2 * 0 + 0), v4507_ld);
          tensorforge::intel_esimd::simd<double, 32> v4508_ld;
          v4508_ld.copy_from(peel_glb_m1 + (0 + 0 + 2 * 0 + 32));
          tensorforge::slmStore<double, 32>(s0 + (0 + 0 + 2 * 0 + 32), v4508_ld);
          tensorforge::intel_esimd::simd<double, 16> v4509_ld;
          v4509_ld.copy_from(peel_glb_m1 + (0 + 0 + 1 * 0 + 64));
          tensorforge::slmStore<double, 16>(s0 + (0 + 0 + 1 * 0 + 64), v4509_ld);
          double v4510_ld = peel_glb_m1[0 + 0 + 1 * 0 + 80];
          s0[0 + 0 + 1 * 0 + 80] = v4510_ld;
          uint32_t v4457_flagWord(flagWordFirst);
          uint32_t v4458_flagWordNext(flagWordSecond);
          for (size_t v10_batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); v10_batchId0 < numElements0; v10_batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t v11_ahead1 = v10_batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t v13_batchId1 = (v11_ahead1 < numElements0) ? v11_ahead1 : v10_batchId0;
            const double *const __restrict__ wrap_glb_m0 = &m0[v13_batchId1 * 270 + 0 + m0_extraOffset];
            const double *const __restrict__ wrap_glb_m1 = &m1[v13_batchId1 * 81 + 0 + m1_extraOffset];
            size_t v4517_flagAheadAhead = v13_batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((v4517_flagAheadAhead < numElements0) ? v4517_flagAheadAhead : v13_batchId1)];
            const bool allowed = static_cast<bool>(v4457_flagWord);
            if (allowed) {
              double *const __restrict__ glb_m2 = &m2[v10_batchId0 * 360 + 0 + m2_extraOffset];
              tensorforge::intel_esimd::simd<double, 288> r1(0.0);
              // r1 = +(r0 * s0) + None
              // [(0, 30), (0, 9)] [(0, 9)]
              tensorforge::intel_esimd::simd<double, 16> v45_data(r0.template select<16, 1>(0));
              tensorforge::intel_esimd::simd<double, 88> s0_w0 = tensorforge::slmLoad<double, 88>(s0 + 0);
              double v46_data = s0_w0[0];
              double v51_data = s0_w0[9];
              double v56_data = s0_w0[18];
              double v61_data = s0_w0[27];
              double v66_data = s0_w0[36];
              double v71_data = s0_w0[45];
              double v76_data = s0_w0[54];
              double v81_data = s0_w0[63];
              double v86_data = s0_w0[72];
              tensorforge::intel_esimd::simd<double, 16> v90_data(r0.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v135_data(r0.template select<16, 1>(32));
              double v136_data = s0_w0[1];
              double v141_data = s0_w0[10];
              double v146_data = s0_w0[19];
              double v151_data = s0_w0[28];
              double v156_data = s0_w0[37];
              double v161_data = s0_w0[46];
              double v166_data = s0_w0[55];
              double v171_data = s0_w0[64];
              double v176_data = s0_w0[73];
              tensorforge::intel_esimd::simd<double, 16> v180_data(r0.template select<16, 1>(48));
              tensorforge::intel_esimd::simd<double, 16> v225_data(r0.template select<16, 1>(64));
              double v226_data = s0_w0[2];
              double v231_data = s0_w0[11];
              double v236_data = s0_w0[20];
              double v241_data = s0_w0[29];
              double v246_data = s0_w0[38];
              double v251_data = s0_w0[47];
              double v256_data = s0_w0[56];
              double v261_data = s0_w0[65];
              double v266_data = s0_w0[74];
              tensorforge::intel_esimd::simd<double, 16> v270_data(r0.template select<16, 1>(80));
              tensorforge::intel_esimd::simd<double, 16> v315_data(r0.template select<16, 1>(96));
              double v316_data = s0_w0[3];
              double v321_data = s0_w0[12];
              double v326_data = s0_w0[21];
              double v331_data = s0_w0[30];
              double v336_data = s0_w0[39];
              double v341_data = s0_w0[48];
              double v346_data = s0_w0[57];
              double v351_data = s0_w0[66];
              double v356_data = s0_w0[75];
              tensorforge::intel_esimd::simd<double, 16> v360_data(r0.template select<16, 1>(112));
              tensorforge::intel_esimd::simd<double, 16> v405_data(r0.template select<16, 1>(128));
              double v406_data = s0_w0[4];
              double v411_data = s0_w0[13];
              double v416_data = s0_w0[22];
              double v421_data = s0_w0[31];
              double v426_data = s0_w0[40];
              double v431_data = s0_w0[49];
              double v436_data = s0_w0[58];
              double v441_data = s0_w0[67];
              double v446_data = s0_w0[76];
              tensorforge::intel_esimd::simd<double, 16> v450_data(r0.template select<16, 1>(144));
              tensorforge::intel_esimd::simd<double, 16> v495_data(r0.template select<16, 1>(160));
              double v496_data = s0_w0[5];
              double v501_data = s0_w0[14];
              double v506_data = s0_w0[23];
              double v511_data = s0_w0[32];
              double v516_data = s0_w0[41];
              double v521_data = s0_w0[50];
              double v526_data = s0_w0[59];
              double v531_data = s0_w0[68];
              double v536_data = s0_w0[77];
              tensorforge::intel_esimd::simd<double, 16> v540_data(r0.template select<16, 1>(176));
              tensorforge::intel_esimd::simd<double, 16> v585_data(r0.template select<16, 1>(192));
              double v586_data = s0_w0[6];
              double v591_data = s0_w0[15];
              double v596_data = s0_w0[24];
              double v601_data = s0_w0[33];
              double v606_data = s0_w0[42];
              double v611_data = s0_w0[51];
              double v616_data = s0_w0[60];
              double v621_data = s0_w0[69];
              double v626_data = s0_w0[78];
              tensorforge::intel_esimd::simd<double, 16> v630_data(r0.template select<16, 1>(208));
              tensorforge::intel_esimd::simd<double, 16> v675_data(r0.template select<16, 1>(224));
              double v676_data = s0_w0[7];
              double v681_data = s0_w0[16];
              tensorforge::intel_esimd::simd<double, 16> v684_p = (((((((v45_data * v51_data) + (v135_data * v141_data)) + (v225_data * v231_data)) + (v315_data * v321_data)) + (v405_data * v411_data)) + (v495_data * v501_data)) + (v585_data * v591_data)) + (v675_data * v681_data);
              double v686_data = s0_w0[25];
              tensorforge::intel_esimd::simd<double, 16> v689_p = (((((((v45_data * v56_data) + (v135_data * v146_data)) + (v225_data * v236_data)) + (v315_data * v326_data)) + (v405_data * v416_data)) + (v495_data * v506_data)) + (v585_data * v596_data)) + (v675_data * v686_data);
              double v691_data = s0_w0[34];
              tensorforge::intel_esimd::simd<double, 16> v694_p = (((((((v45_data * v61_data) + (v135_data * v151_data)) + (v225_data * v241_data)) + (v315_data * v331_data)) + (v405_data * v421_data)) + (v495_data * v511_data)) + (v585_data * v601_data)) + (v675_data * v691_data);
              double v696_data = s0_w0[43];
              tensorforge::intel_esimd::simd<double, 16> v699_p = (((((((v45_data * v66_data) + (v135_data * v156_data)) + (v225_data * v246_data)) + (v315_data * v336_data)) + (v405_data * v426_data)) + (v495_data * v516_data)) + (v585_data * v606_data)) + (v675_data * v696_data);
              double v701_data = s0_w0[52];
              tensorforge::intel_esimd::simd<double, 16> v704_p = (((((((v45_data * v71_data) + (v135_data * v161_data)) + (v225_data * v251_data)) + (v315_data * v341_data)) + (v405_data * v431_data)) + (v495_data * v521_data)) + (v585_data * v611_data)) + (v675_data * v701_data);
              double v706_data = s0_w0[61];
              tensorforge::intel_esimd::simd<double, 16> v709_p = (((((((v45_data * v76_data) + (v135_data * v166_data)) + (v225_data * v256_data)) + (v315_data * v346_data)) + (v405_data * v436_data)) + (v495_data * v526_data)) + (v585_data * v616_data)) + (v675_data * v706_data);
              double v711_data = s0_w0[70];
              tensorforge::intel_esimd::simd<double, 16> v714_p = (((((((v45_data * v81_data) + (v135_data * v171_data)) + (v225_data * v261_data)) + (v315_data * v351_data)) + (v405_data * v441_data)) + (v495_data * v531_data)) + (v585_data * v621_data)) + (v675_data * v711_data);
              double v716_data = s0_w0[79];
              tensorforge::intel_esimd::simd<double, 16> v719_p = (((((((v45_data * v86_data) + (v135_data * v176_data)) + (v225_data * v266_data)) + (v315_data * v356_data)) + (v405_data * v446_data)) + (v495_data * v536_data)) + (v585_data * v626_data)) + (v675_data * v716_data);
              tensorforge::intel_esimd::simd<double, 16> v720_data(r0.template select<16, 1>(240));
              tensorforge::intel_esimd::simd<double, 16> v724_p = (((((((v90_data * v46_data) + (v180_data * v136_data)) + (v270_data * v226_data)) + (v360_data * v316_data)) + (v450_data * v406_data)) + (v540_data * v496_data)) + (v630_data * v586_data)) + (v720_data * v676_data);
              tensorforge::intel_esimd::simd<double, 16> v729_p = (((((((v90_data * v51_data) + (v180_data * v141_data)) + (v270_data * v231_data)) + (v360_data * v321_data)) + (v450_data * v411_data)) + (v540_data * v501_data)) + (v630_data * v591_data)) + (v720_data * v681_data);
              tensorforge::intel_esimd::simd<double, 16> v734_p = (((((((v90_data * v56_data) + (v180_data * v146_data)) + (v270_data * v236_data)) + (v360_data * v326_data)) + (v450_data * v416_data)) + (v540_data * v506_data)) + (v630_data * v596_data)) + (v720_data * v686_data);
              tensorforge::intel_esimd::simd<double, 16> v739_p = (((((((v90_data * v61_data) + (v180_data * v151_data)) + (v270_data * v241_data)) + (v360_data * v331_data)) + (v450_data * v421_data)) + (v540_data * v511_data)) + (v630_data * v601_data)) + (v720_data * v691_data);
              tensorforge::intel_esimd::simd<double, 16> v744_p = (((((((v90_data * v66_data) + (v180_data * v156_data)) + (v270_data * v246_data)) + (v360_data * v336_data)) + (v450_data * v426_data)) + (v540_data * v516_data)) + (v630_data * v606_data)) + (v720_data * v696_data);
              tensorforge::intel_esimd::simd<double, 16> v749_p = (((((((v90_data * v71_data) + (v180_data * v161_data)) + (v270_data * v251_data)) + (v360_data * v341_data)) + (v450_data * v431_data)) + (v540_data * v521_data)) + (v630_data * v611_data)) + (v720_data * v701_data);
              tensorforge::intel_esimd::simd<double, 16> v754_p = (((((((v90_data * v76_data) + (v180_data * v166_data)) + (v270_data * v256_data)) + (v360_data * v346_data)) + (v450_data * v436_data)) + (v540_data * v526_data)) + (v630_data * v616_data)) + (v720_data * v706_data);
              tensorforge::intel_esimd::simd<double, 16> v759_p = (((((((v90_data * v81_data) + (v180_data * v171_data)) + (v270_data * v261_data)) + (v360_data * v351_data)) + (v450_data * v441_data)) + (v540_data * v531_data)) + (v630_data * v621_data)) + (v720_data * v711_data);
              tensorforge::intel_esimd::simd<double, 16> v764_p = (((((((v90_data * v86_data) + (v180_data * v176_data)) + (v270_data * v266_data)) + (v360_data * v356_data)) + (v450_data * v446_data)) + (v540_data * v536_data)) + (v630_data * v626_data)) + (v720_data * v716_data);
              tensorforge::intel_esimd::simd<double, 16> v765_data(r0.template select<16, 1>(256));
              double v766_data = s0_w0[8];
              r1.template select<16, 1>(0) = (((((((((v45_data * v46_data) + (v135_data * v136_data)) + (v225_data * v226_data)) + (v315_data * v316_data)) + (v405_data * v406_data)) + (v495_data * v496_data)) + (v585_data * v586_data)) + (v675_data * v676_data)) + (v765_data * v766_data));
              double v771_data = s0_w0[17];
              r1.template select<16, 1>(32) = (v684_p + (v765_data * v771_data));
              double v776_data = s0_w0[26];
              r1.template select<16, 1>(64) = (v689_p + (v765_data * v776_data));
              double v781_data = s0_w0[35];
              r1.template select<16, 1>(96) = (v694_p + (v765_data * v781_data));
              double v786_data = s0_w0[44];
              r1.template select<16, 1>(128) = (v699_p + (v765_data * v786_data));
              double v791_data = s0_w0[53];
              r1.template select<16, 1>(160) = (v704_p + (v765_data * v791_data));
              double v796_data = s0_w0[62];
              r1.template select<16, 1>(192) = (v709_p + (v765_data * v796_data));
              double v801_data = s0_w0[71];
              r1.template select<16, 1>(224) = (v714_p + (v765_data * v801_data));
              double v806_data = s0_w0[80];
              r1.template select<16, 1>(256) = (v719_p + (v765_data * v806_data));
              tensorforge::intel_esimd::simd<double, 16> v810_data(r0.template select<16, 1>(272));
              r1.template select<16, 1>(16) = (v724_p + (v810_data * v766_data));
              r1.template select<16, 1>(48) = (v729_p + (v810_data * v771_data));
              r1.template select<16, 1>(80) = (v734_p + (v810_data * v776_data));
              r1.template select<16, 1>(112) = (v739_p + (v810_data * v781_data));
              r1.template select<16, 1>(144) = (v744_p + (v810_data * v786_data));
              r1.template select<16, 1>(176) = (v749_p + (v810_data * v791_data));
              r1.template select<16, 1>(208) = (v754_p + (v810_data * v796_data));
              r1.template select<16, 1>(240) = (v759_p + (v810_data * v801_data));
              r1.template select<16, 1>(272) = (v764_p + (v810_data * v806_data));
              // r1 = 0 past (0, 30)
              tensorforge::intel_esimd::simd<int32_t, 16> v855_lead = tensorforge::intel_esimd::simd<int32_t, 16>(0, 1);
              // s1 = store{r>s}(localShrMem0, r1);
              #pragma unroll
              for (int32_t v857_i0 = 0; v857_i0 < 1; ++v857_i0) {
                int32_t v859_a = v857_i0 * 16;
                #pragma unroll
                for (int32_t v858_i1 = 0; v858_i1 < 9; ++v858_i1) {
                  tensorforge::intel_esimd::simd<double, 16> v862_data(r1.template select<16, 1>((v859_a + (v858_i1 * 32))));
                  tensorforge::slmStore<double, 16>(s1 + ((v859_a + (v858_i1 * 30))), v862_data);
                }
              }
              #pragma unroll
              for (int32_t v866_i1 = 0; v866_i1 < 9; ++v866_i1) {
                tensorforge::intel_esimd::simd<double, 14> v869_data(r1.template select<14, 1>((16 + (v866_i1 * 32))));
                tensorforge::slmStore<double, 14>(s1 + ((16_i32 + (v866_i1 * 30))), v869_data);
              }
              tensorforge::intel_esimd::simd<double, 432> r2(0.0);
              // ir2 = +(glb_m3 * s1)
              // [(0, 40), (0, 9)] [(1, 30)]
              tensorforge::intel_esimd::simd<double, 432> ir2(0.0);
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run0;
              glb_m3_run0.copy_from(glb_m3 + (40_i32));
              tensorforge::intel_esimd::simd<double, 16> v880_data(glb_m3_run0.template select<16, 1>(0));
              tensorforge::intel_esimd::simd<double, 271> s1_w1 = tensorforge::slmLoad<double, 271>(s1 + 1);
              double v881_data = s1_w1[0];
              double v886_data = s1_w1[30];
              double v891_data = s1_w1[60];
              double v896_data = s1_w1[90];
              double v901_data = s1_w1[120];
              double v906_data = s1_w1[150];
              double v911_data = s1_w1[180];
              double v916_data = s1_w1[210];
              double v921_data = s1_w1[240];
              tensorforge::intel_esimd::simd<double, 16> v928_data(glb_m3_run0.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v975_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v975_data_part;
              v975_data_part.copy_from(glb_m3 + (72_i32));
              v975_data.template select<8, 1>(0) = v975_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run1;
              glb_m3_run1.copy_from(glb_m3 + (80_i32));
              tensorforge::intel_esimd::simd<double, 16> v1021_data(glb_m3_run1.template select<16, 1>(0));
              double v1022_data = s1_w1[1];
              double v1027_data = s1_w1[31];
              double v1032_data = s1_w1[61];
              double v1037_data = s1_w1[91];
              double v1042_data = s1_w1[121];
              double v1047_data = s1_w1[151];
              double v1052_data = s1_w1[181];
              double v1057_data = s1_w1[211];
              double v1062_data = s1_w1[241];
              tensorforge::intel_esimd::simd<double, 16> v1067_data(glb_m3_run1.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1113_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1113_data_part;
              v1113_data_part.copy_from(glb_m3 + (112_i32));
              v1113_data.template select<8, 1>(0) = v1113_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run2;
              glb_m3_run2.copy_from(glb_m3 + (120_i32));
              tensorforge::intel_esimd::simd<double, 16> v1159_data(glb_m3_run2.template select<16, 1>(0));
              double v1160_data = s1_w1[2];
              double v1165_data = s1_w1[32];
              double v1170_data = s1_w1[62];
              double v1175_data = s1_w1[92];
              double v1180_data = s1_w1[122];
              double v1185_data = s1_w1[152];
              double v1190_data = s1_w1[182];
              double v1195_data = s1_w1[212];
              double v1200_data = s1_w1[242];
              tensorforge::intel_esimd::simd<double, 16> v1205_data(glb_m3_run2.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1251_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1251_data_part;
              v1251_data_part.copy_from(glb_m3 + (152_i32));
              v1251_data.template select<8, 1>(0) = v1251_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run3;
              glb_m3_run3.copy_from(glb_m3 + (160_i32));
              tensorforge::intel_esimd::simd<double, 16> v1297_data(glb_m3_run3.template select<16, 1>(0));
              double v1298_data = s1_w1[3];
              double v1303_data = s1_w1[33];
              double v1308_data = s1_w1[63];
              double v1313_data = s1_w1[93];
              double v1318_data = s1_w1[123];
              double v1323_data = s1_w1[153];
              double v1328_data = s1_w1[183];
              double v1333_data = s1_w1[213];
              double v1338_data = s1_w1[243];
              tensorforge::intel_esimd::simd<double, 16> v1343_data(glb_m3_run3.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1389_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1389_data_part;
              v1389_data_part.copy_from(glb_m3 + (192_i32));
              v1389_data.template select<8, 1>(0) = v1389_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run4;
              glb_m3_run4.copy_from(glb_m3 + (200_i32));
              tensorforge::intel_esimd::simd<double, 16> v1435_data(glb_m3_run4.template select<16, 1>(0));
              double v1436_data = s1_w1[4];
              double v1441_data = s1_w1[34];
              double v1446_data = s1_w1[64];
              double v1451_data = s1_w1[94];
              double v1456_data = s1_w1[124];
              double v1461_data = s1_w1[154];
              double v1466_data = s1_w1[184];
              double v1471_data = s1_w1[214];
              double v1476_data = s1_w1[244];
              tensorforge::intel_esimd::simd<double, 16> v1481_data(glb_m3_run4.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1527_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1527_data_part;
              v1527_data_part.copy_from(glb_m3 + (232_i32));
              v1527_data.template select<8, 1>(0) = v1527_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run5;
              glb_m3_run5.copy_from(glb_m3 + (240_i32));
              tensorforge::intel_esimd::simd<double, 16> v1573_data(glb_m3_run5.template select<16, 1>(0));
              double v1574_data = s1_w1[5];
              double v1579_data = s1_w1[35];
              double v1584_data = s1_w1[65];
              double v1589_data = s1_w1[95];
              double v1594_data = s1_w1[125];
              double v1599_data = s1_w1[155];
              double v1604_data = s1_w1[185];
              double v1609_data = s1_w1[215];
              double v1614_data = s1_w1[245];
              tensorforge::intel_esimd::simd<double, 16> v1619_data(glb_m3_run5.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1665_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1665_data_part;
              v1665_data_part.copy_from(glb_m3 + (272_i32));
              v1665_data.template select<8, 1>(0) = v1665_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run6;
              glb_m3_run6.copy_from(glb_m3 + (280_i32));
              tensorforge::intel_esimd::simd<double, 16> v1711_data(glb_m3_run6.template select<16, 1>(0));
              double v1712_data = s1_w1[6];
              double v1717_data = s1_w1[36];
              double v1722_data = s1_w1[66];
              double v1727_data = s1_w1[96];
              double v1732_data = s1_w1[126];
              double v1737_data = s1_w1[156];
              double v1742_data = s1_w1[186];
              double v1747_data = s1_w1[216];
              double v1752_data = s1_w1[246];
              tensorforge::intel_esimd::simd<double, 16> v1757_data(glb_m3_run6.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1803_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1803_data_part;
              v1803_data_part.copy_from(glb_m3 + (312_i32));
              v1803_data.template select<8, 1>(0) = v1803_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run7;
              glb_m3_run7.copy_from(glb_m3 + (320_i32));
              tensorforge::intel_esimd::simd<double, 16> v1849_data(glb_m3_run7.template select<16, 1>(0));
              double v1850_data = s1_w1[7];
              double v1855_data = s1_w1[37];
              double v1860_data = s1_w1[67];
              double v1865_data = s1_w1[97];
              double v1870_data = s1_w1[127];
              double v1875_data = s1_w1[157];
              double v1880_data = s1_w1[187];
              double v1885_data = s1_w1[217];
              double v1890_data = s1_w1[247];
              tensorforge::intel_esimd::simd<double, 16> v1895_data(glb_m3_run7.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v1941_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v1941_data_part;
              v1941_data_part.copy_from(glb_m3 + (352_i32));
              v1941_data.template select<8, 1>(0) = v1941_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run8;
              glb_m3_run8.copy_from(glb_m3 + (360_i32));
              tensorforge::intel_esimd::simd<double, 16> v1987_data(glb_m3_run8.template select<16, 1>(0));
              double v1988_data = s1_w1[8];
              double v1993_data = s1_w1[38];
              double v1998_data = s1_w1[68];
              double v2003_data = s1_w1[98];
              double v2008_data = s1_w1[128];
              double v2013_data = s1_w1[158];
              double v2018_data = s1_w1[188];
              double v2023_data = s1_w1[218];
              double v2028_data = s1_w1[248];
              tensorforge::intel_esimd::simd<double, 16> v2033_data(glb_m3_run8.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2079_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2079_data_part;
              v2079_data_part.copy_from(glb_m3 + (392_i32));
              v2079_data.template select<8, 1>(0) = v2079_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run9;
              glb_m3_run9.copy_from(glb_m3 + (400_i32));
              tensorforge::intel_esimd::simd<double, 16> v2125_data(glb_m3_run9.template select<16, 1>(0));
              double v2126_data = s1_w1[9];
              double v2131_data = s1_w1[39];
              double v2136_data = s1_w1[69];
              double v2141_data = s1_w1[99];
              double v2146_data = s1_w1[129];
              double v2151_data = s1_w1[159];
              double v2156_data = s1_w1[189];
              double v2161_data = s1_w1[219];
              double v2166_data = s1_w1[249];
              tensorforge::intel_esimd::simd<double, 16> v2171_data(glb_m3_run9.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2217_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2217_data_part;
              v2217_data_part.copy_from(glb_m3 + (432_i32));
              v2217_data.template select<8, 1>(0) = v2217_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run10;
              glb_m3_run10.copy_from(glb_m3 + (440_i32));
              tensorforge::intel_esimd::simd<double, 16> v2263_data(glb_m3_run10.template select<16, 1>(0));
              double v2264_data = s1_w1[10];
              double v2269_data = s1_w1[40];
              double v2274_data = s1_w1[70];
              double v2279_data = s1_w1[100];
              double v2284_data = s1_w1[130];
              double v2289_data = s1_w1[160];
              double v2294_data = s1_w1[190];
              double v2299_data = s1_w1[220];
              double v2304_data = s1_w1[250];
              tensorforge::intel_esimd::simd<double, 16> v2309_data(glb_m3_run10.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2355_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2355_data_part;
              v2355_data_part.copy_from(glb_m3 + (472_i32));
              v2355_data.template select<8, 1>(0) = v2355_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run11;
              glb_m3_run11.copy_from(glb_m3 + (480_i32));
              tensorforge::intel_esimd::simd<double, 16> v2401_data(glb_m3_run11.template select<16, 1>(0));
              double v2402_data = s1_w1[11];
              double v2407_data = s1_w1[41];
              double v2412_data = s1_w1[71];
              double v2417_data = s1_w1[101];
              double v2422_data = s1_w1[131];
              double v2427_data = s1_w1[161];
              double v2432_data = s1_w1[191];
              double v2437_data = s1_w1[221];
              double v2442_data = s1_w1[251];
              tensorforge::intel_esimd::simd<double, 16> v2447_data(glb_m3_run11.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2493_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2493_data_part;
              v2493_data_part.copy_from(glb_m3 + (512_i32));
              v2493_data.template select<8, 1>(0) = v2493_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run12;
              glb_m3_run12.copy_from(glb_m3 + (520_i32));
              tensorforge::intel_esimd::simd<double, 16> v2539_data(glb_m3_run12.template select<16, 1>(0));
              double v2540_data = s1_w1[12];
              double v2545_data = s1_w1[42];
              double v2550_data = s1_w1[72];
              double v2555_data = s1_w1[102];
              double v2560_data = s1_w1[132];
              double v2565_data = s1_w1[162];
              double v2570_data = s1_w1[192];
              double v2575_data = s1_w1[222];
              double v2580_data = s1_w1[252];
              tensorforge::intel_esimd::simd<double, 16> v2585_data(glb_m3_run12.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2631_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2631_data_part;
              v2631_data_part.copy_from(glb_m3 + (552_i32));
              v2631_data.template select<8, 1>(0) = v2631_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run13;
              glb_m3_run13.copy_from(glb_m3 + (560_i32));
              tensorforge::intel_esimd::simd<double, 16> v2677_data(glb_m3_run13.template select<16, 1>(0));
              double v2678_data = s1_w1[13];
              double v2683_data = s1_w1[43];
              double v2688_data = s1_w1[73];
              double v2693_data = s1_w1[103];
              double v2698_data = s1_w1[133];
              double v2703_data = s1_w1[163];
              double v2708_data = s1_w1[193];
              double v2713_data = s1_w1[223];
              double v2718_data = s1_w1[253];
              tensorforge::intel_esimd::simd<double, 16> v2723_data(glb_m3_run13.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2769_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2769_data_part;
              v2769_data_part.copy_from(glb_m3 + (592_i32));
              v2769_data.template select<8, 1>(0) = v2769_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run14;
              glb_m3_run14.copy_from(glb_m3 + (600_i32));
              tensorforge::intel_esimd::simd<double, 16> v2815_data(glb_m3_run14.template select<16, 1>(0));
              double v2816_data = s1_w1[14];
              double v2821_data = s1_w1[44];
              double v2826_data = s1_w1[74];
              double v2831_data = s1_w1[104];
              double v2836_data = s1_w1[134];
              double v2841_data = s1_w1[164];
              double v2846_data = s1_w1[194];
              double v2851_data = s1_w1[224];
              double v2856_data = s1_w1[254];
              tensorforge::intel_esimd::simd<double, 16> v2861_data(glb_m3_run14.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v2907_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v2907_data_part;
              v2907_data_part.copy_from(glb_m3 + (632_i32));
              v2907_data.template select<8, 1>(0) = v2907_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run15;
              glb_m3_run15.copy_from(glb_m3 + (640_i32));
              tensorforge::intel_esimd::simd<double, 16> v2953_data(glb_m3_run15.template select<16, 1>(0));
              double v2954_data = s1_w1[15];
              double v2959_data = s1_w1[45];
              double v2964_data = s1_w1[75];
              double v2969_data = s1_w1[105];
              double v2974_data = s1_w1[135];
              double v2979_data = s1_w1[165];
              double v2984_data = s1_w1[195];
              double v2989_data = s1_w1[225];
              double v2994_data = s1_w1[255];
              tensorforge::intel_esimd::simd<double, 16> v2999_data(glb_m3_run15.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v3045_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v3045_data_part;
              v3045_data_part.copy_from(glb_m3 + (672_i32));
              v3045_data.template select<8, 1>(0) = v3045_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run16;
              glb_m3_run16.copy_from(glb_m3 + (680_i32));
              tensorforge::intel_esimd::simd<double, 16> v3091_data(glb_m3_run16.template select<16, 1>(0));
              double v3092_data = s1_w1[16];
              double v3097_data = s1_w1[46];
              double v3102_data = s1_w1[76];
              double v3107_data = s1_w1[106];
              double v3112_data = s1_w1[136];
              double v3117_data = s1_w1[166];
              double v3122_data = s1_w1[196];
              double v3127_data = s1_w1[226];
              double v3132_data = s1_w1[256];
              tensorforge::intel_esimd::simd<double, 16> v3137_data(glb_m3_run16.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v3183_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v3183_data_part;
              v3183_data_part.copy_from(glb_m3 + (712_i32));
              v3183_data.template select<8, 1>(0) = v3183_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run17;
              glb_m3_run17.copy_from(glb_m3 + (720_i32));
              tensorforge::intel_esimd::simd<double, 16> v3229_data(glb_m3_run17.template select<16, 1>(0));
              double v3230_data = s1_w1[17];
              double v3235_data = s1_w1[47];
              tensorforge::intel_esimd::simd<double, 16> v3238_p = (((((((((((((((((v880_data * v886_data) + (v1021_data * v1027_data)) + (v1159_data * v1165_data)) + (v1297_data * v1303_data)) + (v1435_data * v1441_data)) + (v1573_data * v1579_data)) + (v1711_data * v1717_data)) + (v1849_data * v1855_data)) + (v1987_data * v1993_data)) + (v2125_data * v2131_data)) + (v2263_data * v2269_data)) + (v2401_data * v2407_data)) + (v2539_data * v2545_data)) + (v2677_data * v2683_data)) + (v2815_data * v2821_data)) + (v2953_data * v2959_data)) + (v3091_data * v3097_data)) + (v3229_data * v3235_data);
              double v3240_data = s1_w1[77];
              tensorforge::intel_esimd::simd<double, 16> v3243_p = (((((((((((((((((v880_data * v891_data) + (v1021_data * v1032_data)) + (v1159_data * v1170_data)) + (v1297_data * v1308_data)) + (v1435_data * v1446_data)) + (v1573_data * v1584_data)) + (v1711_data * v1722_data)) + (v1849_data * v1860_data)) + (v1987_data * v1998_data)) + (v2125_data * v2136_data)) + (v2263_data * v2274_data)) + (v2401_data * v2412_data)) + (v2539_data * v2550_data)) + (v2677_data * v2688_data)) + (v2815_data * v2826_data)) + (v2953_data * v2964_data)) + (v3091_data * v3102_data)) + (v3229_data * v3240_data);
              double v3245_data = s1_w1[107];
              tensorforge::intel_esimd::simd<double, 16> v3248_p = (((((((((((((((((v880_data * v896_data) + (v1021_data * v1037_data)) + (v1159_data * v1175_data)) + (v1297_data * v1313_data)) + (v1435_data * v1451_data)) + (v1573_data * v1589_data)) + (v1711_data * v1727_data)) + (v1849_data * v1865_data)) + (v1987_data * v2003_data)) + (v2125_data * v2141_data)) + (v2263_data * v2279_data)) + (v2401_data * v2417_data)) + (v2539_data * v2555_data)) + (v2677_data * v2693_data)) + (v2815_data * v2831_data)) + (v2953_data * v2969_data)) + (v3091_data * v3107_data)) + (v3229_data * v3245_data);
              double v3250_data = s1_w1[137];
              tensorforge::intel_esimd::simd<double, 16> v3253_p = (((((((((((((((((v880_data * v901_data) + (v1021_data * v1042_data)) + (v1159_data * v1180_data)) + (v1297_data * v1318_data)) + (v1435_data * v1456_data)) + (v1573_data * v1594_data)) + (v1711_data * v1732_data)) + (v1849_data * v1870_data)) + (v1987_data * v2008_data)) + (v2125_data * v2146_data)) + (v2263_data * v2284_data)) + (v2401_data * v2422_data)) + (v2539_data * v2560_data)) + (v2677_data * v2698_data)) + (v2815_data * v2836_data)) + (v2953_data * v2974_data)) + (v3091_data * v3112_data)) + (v3229_data * v3250_data);
              double v3255_data = s1_w1[167];
              tensorforge::intel_esimd::simd<double, 16> v3258_p = (((((((((((((((((v880_data * v906_data) + (v1021_data * v1047_data)) + (v1159_data * v1185_data)) + (v1297_data * v1323_data)) + (v1435_data * v1461_data)) + (v1573_data * v1599_data)) + (v1711_data * v1737_data)) + (v1849_data * v1875_data)) + (v1987_data * v2013_data)) + (v2125_data * v2151_data)) + (v2263_data * v2289_data)) + (v2401_data * v2427_data)) + (v2539_data * v2565_data)) + (v2677_data * v2703_data)) + (v2815_data * v2841_data)) + (v2953_data * v2979_data)) + (v3091_data * v3117_data)) + (v3229_data * v3255_data);
              double v3260_data = s1_w1[197];
              tensorforge::intel_esimd::simd<double, 16> v3263_p = (((((((((((((((((v880_data * v911_data) + (v1021_data * v1052_data)) + (v1159_data * v1190_data)) + (v1297_data * v1328_data)) + (v1435_data * v1466_data)) + (v1573_data * v1604_data)) + (v1711_data * v1742_data)) + (v1849_data * v1880_data)) + (v1987_data * v2018_data)) + (v2125_data * v2156_data)) + (v2263_data * v2294_data)) + (v2401_data * v2432_data)) + (v2539_data * v2570_data)) + (v2677_data * v2708_data)) + (v2815_data * v2846_data)) + (v2953_data * v2984_data)) + (v3091_data * v3122_data)) + (v3229_data * v3260_data);
              double v3265_data = s1_w1[227];
              tensorforge::intel_esimd::simd<double, 16> v3268_p = (((((((((((((((((v880_data * v916_data) + (v1021_data * v1057_data)) + (v1159_data * v1195_data)) + (v1297_data * v1333_data)) + (v1435_data * v1471_data)) + (v1573_data * v1609_data)) + (v1711_data * v1747_data)) + (v1849_data * v1885_data)) + (v1987_data * v2023_data)) + (v2125_data * v2161_data)) + (v2263_data * v2299_data)) + (v2401_data * v2437_data)) + (v2539_data * v2575_data)) + (v2677_data * v2713_data)) + (v2815_data * v2851_data)) + (v2953_data * v2989_data)) + (v3091_data * v3127_data)) + (v3229_data * v3265_data);
              double v3270_data = s1_w1[257];
              tensorforge::intel_esimd::simd<double, 16> v3273_p = (((((((((((((((((v880_data * v921_data) + (v1021_data * v1062_data)) + (v1159_data * v1200_data)) + (v1297_data * v1338_data)) + (v1435_data * v1476_data)) + (v1573_data * v1614_data)) + (v1711_data * v1752_data)) + (v1849_data * v1890_data)) + (v1987_data * v2028_data)) + (v2125_data * v2166_data)) + (v2263_data * v2304_data)) + (v2401_data * v2442_data)) + (v2539_data * v2580_data)) + (v2677_data * v2718_data)) + (v2815_data * v2856_data)) + (v2953_data * v2994_data)) + (v3091_data * v3132_data)) + (v3229_data * v3270_data);
              tensorforge::intel_esimd::simd<double, 16> v3275_data(glb_m3_run17.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v3279_p = (((((((((((((((((v928_data * v881_data) + (v1067_data * v1022_data)) + (v1205_data * v1160_data)) + (v1343_data * v1298_data)) + (v1481_data * v1436_data)) + (v1619_data * v1574_data)) + (v1757_data * v1712_data)) + (v1895_data * v1850_data)) + (v2033_data * v1988_data)) + (v2171_data * v2126_data)) + (v2309_data * v2264_data)) + (v2447_data * v2402_data)) + (v2585_data * v2540_data)) + (v2723_data * v2678_data)) + (v2861_data * v2816_data)) + (v2999_data * v2954_data)) + (v3137_data * v3092_data)) + (v3275_data * v3230_data);
              tensorforge::intel_esimd::simd<double, 16> v3284_p = (((((((((((((((((v928_data * v886_data) + (v1067_data * v1027_data)) + (v1205_data * v1165_data)) + (v1343_data * v1303_data)) + (v1481_data * v1441_data)) + (v1619_data * v1579_data)) + (v1757_data * v1717_data)) + (v1895_data * v1855_data)) + (v2033_data * v1993_data)) + (v2171_data * v2131_data)) + (v2309_data * v2269_data)) + (v2447_data * v2407_data)) + (v2585_data * v2545_data)) + (v2723_data * v2683_data)) + (v2861_data * v2821_data)) + (v2999_data * v2959_data)) + (v3137_data * v3097_data)) + (v3275_data * v3235_data);
              tensorforge::intel_esimd::simd<double, 16> v3289_p = (((((((((((((((((v928_data * v891_data) + (v1067_data * v1032_data)) + (v1205_data * v1170_data)) + (v1343_data * v1308_data)) + (v1481_data * v1446_data)) + (v1619_data * v1584_data)) + (v1757_data * v1722_data)) + (v1895_data * v1860_data)) + (v2033_data * v1998_data)) + (v2171_data * v2136_data)) + (v2309_data * v2274_data)) + (v2447_data * v2412_data)) + (v2585_data * v2550_data)) + (v2723_data * v2688_data)) + (v2861_data * v2826_data)) + (v2999_data * v2964_data)) + (v3137_data * v3102_data)) + (v3275_data * v3240_data);
              tensorforge::intel_esimd::simd<double, 16> v3294_p = (((((((((((((((((v928_data * v896_data) + (v1067_data * v1037_data)) + (v1205_data * v1175_data)) + (v1343_data * v1313_data)) + (v1481_data * v1451_data)) + (v1619_data * v1589_data)) + (v1757_data * v1727_data)) + (v1895_data * v1865_data)) + (v2033_data * v2003_data)) + (v2171_data * v2141_data)) + (v2309_data * v2279_data)) + (v2447_data * v2417_data)) + (v2585_data * v2555_data)) + (v2723_data * v2693_data)) + (v2861_data * v2831_data)) + (v2999_data * v2969_data)) + (v3137_data * v3107_data)) + (v3275_data * v3245_data);
              tensorforge::intel_esimd::simd<double, 16> v3299_p = (((((((((((((((((v928_data * v901_data) + (v1067_data * v1042_data)) + (v1205_data * v1180_data)) + (v1343_data * v1318_data)) + (v1481_data * v1456_data)) + (v1619_data * v1594_data)) + (v1757_data * v1732_data)) + (v1895_data * v1870_data)) + (v2033_data * v2008_data)) + (v2171_data * v2146_data)) + (v2309_data * v2284_data)) + (v2447_data * v2422_data)) + (v2585_data * v2560_data)) + (v2723_data * v2698_data)) + (v2861_data * v2836_data)) + (v2999_data * v2974_data)) + (v3137_data * v3112_data)) + (v3275_data * v3250_data);
              tensorforge::intel_esimd::simd<double, 16> v3304_p = (((((((((((((((((v928_data * v906_data) + (v1067_data * v1047_data)) + (v1205_data * v1185_data)) + (v1343_data * v1323_data)) + (v1481_data * v1461_data)) + (v1619_data * v1599_data)) + (v1757_data * v1737_data)) + (v1895_data * v1875_data)) + (v2033_data * v2013_data)) + (v2171_data * v2151_data)) + (v2309_data * v2289_data)) + (v2447_data * v2427_data)) + (v2585_data * v2565_data)) + (v2723_data * v2703_data)) + (v2861_data * v2841_data)) + (v2999_data * v2979_data)) + (v3137_data * v3117_data)) + (v3275_data * v3255_data);
              tensorforge::intel_esimd::simd<double, 16> v3309_p = (((((((((((((((((v928_data * v911_data) + (v1067_data * v1052_data)) + (v1205_data * v1190_data)) + (v1343_data * v1328_data)) + (v1481_data * v1466_data)) + (v1619_data * v1604_data)) + (v1757_data * v1742_data)) + (v1895_data * v1880_data)) + (v2033_data * v2018_data)) + (v2171_data * v2156_data)) + (v2309_data * v2294_data)) + (v2447_data * v2432_data)) + (v2585_data * v2570_data)) + (v2723_data * v2708_data)) + (v2861_data * v2846_data)) + (v2999_data * v2984_data)) + (v3137_data * v3122_data)) + (v3275_data * v3260_data);
              tensorforge::intel_esimd::simd<double, 16> v3314_p = (((((((((((((((((v928_data * v916_data) + (v1067_data * v1057_data)) + (v1205_data * v1195_data)) + (v1343_data * v1333_data)) + (v1481_data * v1471_data)) + (v1619_data * v1609_data)) + (v1757_data * v1747_data)) + (v1895_data * v1885_data)) + (v2033_data * v2023_data)) + (v2171_data * v2161_data)) + (v2309_data * v2299_data)) + (v2447_data * v2437_data)) + (v2585_data * v2575_data)) + (v2723_data * v2713_data)) + (v2861_data * v2851_data)) + (v2999_data * v2989_data)) + (v3137_data * v3127_data)) + (v3275_data * v3265_data);
              tensorforge::intel_esimd::simd<double, 16> v3319_p = (((((((((((((((((v928_data * v921_data) + (v1067_data * v1062_data)) + (v1205_data * v1200_data)) + (v1343_data * v1338_data)) + (v1481_data * v1476_data)) + (v1619_data * v1614_data)) + (v1757_data * v1752_data)) + (v1895_data * v1890_data)) + (v2033_data * v2028_data)) + (v2171_data * v2166_data)) + (v2309_data * v2304_data)) + (v2447_data * v2442_data)) + (v2585_data * v2580_data)) + (v2723_data * v2718_data)) + (v2861_data * v2856_data)) + (v2999_data * v2994_data)) + (v3137_data * v3132_data)) + (v3275_data * v3270_data);
              tensorforge::intel_esimd::simd<double, 16> v3321_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v3321_data_part;
              v3321_data_part.copy_from(glb_m3 + (752_i32));
              v3321_data.template select<8, 1>(0) = v3321_data_part;
              tensorforge::intel_esimd::simd<double, 16> v3325_p = (((((((((((((((((v975_data * v881_data) + (v1113_data * v1022_data)) + (v1251_data * v1160_data)) + (v1389_data * v1298_data)) + (v1527_data * v1436_data)) + (v1665_data * v1574_data)) + (v1803_data * v1712_data)) + (v1941_data * v1850_data)) + (v2079_data * v1988_data)) + (v2217_data * v2126_data)) + (v2355_data * v2264_data)) + (v2493_data * v2402_data)) + (v2631_data * v2540_data)) + (v2769_data * v2678_data)) + (v2907_data * v2816_data)) + (v3045_data * v2954_data)) + (v3183_data * v3092_data)) + (v3321_data * v3230_data);
              tensorforge::intel_esimd::simd<double, 16> v3330_p = (((((((((((((((((v975_data * v886_data) + (v1113_data * v1027_data)) + (v1251_data * v1165_data)) + (v1389_data * v1303_data)) + (v1527_data * v1441_data)) + (v1665_data * v1579_data)) + (v1803_data * v1717_data)) + (v1941_data * v1855_data)) + (v2079_data * v1993_data)) + (v2217_data * v2131_data)) + (v2355_data * v2269_data)) + (v2493_data * v2407_data)) + (v2631_data * v2545_data)) + (v2769_data * v2683_data)) + (v2907_data * v2821_data)) + (v3045_data * v2959_data)) + (v3183_data * v3097_data)) + (v3321_data * v3235_data);
              tensorforge::intel_esimd::simd<double, 16> v3335_p = (((((((((((((((((v975_data * v891_data) + (v1113_data * v1032_data)) + (v1251_data * v1170_data)) + (v1389_data * v1308_data)) + (v1527_data * v1446_data)) + (v1665_data * v1584_data)) + (v1803_data * v1722_data)) + (v1941_data * v1860_data)) + (v2079_data * v1998_data)) + (v2217_data * v2136_data)) + (v2355_data * v2274_data)) + (v2493_data * v2412_data)) + (v2631_data * v2550_data)) + (v2769_data * v2688_data)) + (v2907_data * v2826_data)) + (v3045_data * v2964_data)) + (v3183_data * v3102_data)) + (v3321_data * v3240_data);
              tensorforge::intel_esimd::simd<double, 16> v3340_p = (((((((((((((((((v975_data * v896_data) + (v1113_data * v1037_data)) + (v1251_data * v1175_data)) + (v1389_data * v1313_data)) + (v1527_data * v1451_data)) + (v1665_data * v1589_data)) + (v1803_data * v1727_data)) + (v1941_data * v1865_data)) + (v2079_data * v2003_data)) + (v2217_data * v2141_data)) + (v2355_data * v2279_data)) + (v2493_data * v2417_data)) + (v2631_data * v2555_data)) + (v2769_data * v2693_data)) + (v2907_data * v2831_data)) + (v3045_data * v2969_data)) + (v3183_data * v3107_data)) + (v3321_data * v3245_data);
              tensorforge::intel_esimd::simd<double, 16> v3345_p = (((((((((((((((((v975_data * v901_data) + (v1113_data * v1042_data)) + (v1251_data * v1180_data)) + (v1389_data * v1318_data)) + (v1527_data * v1456_data)) + (v1665_data * v1594_data)) + (v1803_data * v1732_data)) + (v1941_data * v1870_data)) + (v2079_data * v2008_data)) + (v2217_data * v2146_data)) + (v2355_data * v2284_data)) + (v2493_data * v2422_data)) + (v2631_data * v2560_data)) + (v2769_data * v2698_data)) + (v2907_data * v2836_data)) + (v3045_data * v2974_data)) + (v3183_data * v3112_data)) + (v3321_data * v3250_data);
              tensorforge::intel_esimd::simd<double, 16> v3350_p = (((((((((((((((((v975_data * v906_data) + (v1113_data * v1047_data)) + (v1251_data * v1185_data)) + (v1389_data * v1323_data)) + (v1527_data * v1461_data)) + (v1665_data * v1599_data)) + (v1803_data * v1737_data)) + (v1941_data * v1875_data)) + (v2079_data * v2013_data)) + (v2217_data * v2151_data)) + (v2355_data * v2289_data)) + (v2493_data * v2427_data)) + (v2631_data * v2565_data)) + (v2769_data * v2703_data)) + (v2907_data * v2841_data)) + (v3045_data * v2979_data)) + (v3183_data * v3117_data)) + (v3321_data * v3255_data);
              tensorforge::intel_esimd::simd<double, 16> v3355_p = (((((((((((((((((v975_data * v911_data) + (v1113_data * v1052_data)) + (v1251_data * v1190_data)) + (v1389_data * v1328_data)) + (v1527_data * v1466_data)) + (v1665_data * v1604_data)) + (v1803_data * v1742_data)) + (v1941_data * v1880_data)) + (v2079_data * v2018_data)) + (v2217_data * v2156_data)) + (v2355_data * v2294_data)) + (v2493_data * v2432_data)) + (v2631_data * v2570_data)) + (v2769_data * v2708_data)) + (v2907_data * v2846_data)) + (v3045_data * v2984_data)) + (v3183_data * v3122_data)) + (v3321_data * v3260_data);
              tensorforge::intel_esimd::simd<double, 16> v3360_p = (((((((((((((((((v975_data * v916_data) + (v1113_data * v1057_data)) + (v1251_data * v1195_data)) + (v1389_data * v1333_data)) + (v1527_data * v1471_data)) + (v1665_data * v1609_data)) + (v1803_data * v1747_data)) + (v1941_data * v1885_data)) + (v2079_data * v2023_data)) + (v2217_data * v2161_data)) + (v2355_data * v2299_data)) + (v2493_data * v2437_data)) + (v2631_data * v2575_data)) + (v2769_data * v2713_data)) + (v2907_data * v2851_data)) + (v3045_data * v2989_data)) + (v3183_data * v3127_data)) + (v3321_data * v3265_data);
              tensorforge::intel_esimd::simd<double, 16> v3365_p = (((((((((((((((((v975_data * v921_data) + (v1113_data * v1062_data)) + (v1251_data * v1200_data)) + (v1389_data * v1338_data)) + (v1527_data * v1476_data)) + (v1665_data * v1614_data)) + (v1803_data * v1752_data)) + (v1941_data * v1890_data)) + (v2079_data * v2028_data)) + (v2217_data * v2166_data)) + (v2355_data * v2304_data)) + (v2493_data * v2442_data)) + (v2631_data * v2580_data)) + (v2769_data * v2718_data)) + (v2907_data * v2856_data)) + (v3045_data * v2994_data)) + (v3183_data * v3132_data)) + (v3321_data * v3270_data);
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run18;
              glb_m3_run18.copy_from(glb_m3 + (760_i32));
              tensorforge::intel_esimd::simd<double, 16> v3367_data(glb_m3_run18.template select<16, 1>(0));
              double v3368_data = s1_w1[18];
              ir2.template select<16, 1>(0) = (((((((((((((((((((v880_data * v881_data) + (v1021_data * v1022_data)) + (v1159_data * v1160_data)) + (v1297_data * v1298_data)) + (v1435_data * v1436_data)) + (v1573_data * v1574_data)) + (v1711_data * v1712_data)) + (v1849_data * v1850_data)) + (v1987_data * v1988_data)) + (v2125_data * v2126_data)) + (v2263_data * v2264_data)) + (v2401_data * v2402_data)) + (v2539_data * v2540_data)) + (v2677_data * v2678_data)) + (v2815_data * v2816_data)) + (v2953_data * v2954_data)) + (v3091_data * v3092_data)) + (v3229_data * v3230_data)) + (v3367_data * v3368_data));
              double v3373_data = s1_w1[48];
              ir2.template select<16, 1>(48) = (v3238_p + (v3367_data * v3373_data));
              double v3378_data = s1_w1[78];
              ir2.template select<16, 1>(96) = (v3243_p + (v3367_data * v3378_data));
              double v3383_data = s1_w1[108];
              ir2.template select<16, 1>(144) = (v3248_p + (v3367_data * v3383_data));
              double v3388_data = s1_w1[138];
              ir2.template select<16, 1>(192) = (v3253_p + (v3367_data * v3388_data));
              double v3393_data = s1_w1[168];
              ir2.template select<16, 1>(240) = (v3258_p + (v3367_data * v3393_data));
              double v3398_data = s1_w1[198];
              ir2.template select<16, 1>(288) = (v3263_p + (v3367_data * v3398_data));
              double v3403_data = s1_w1[228];
              ir2.template select<16, 1>(336) = (v3268_p + (v3367_data * v3403_data));
              double v3408_data = s1_w1[258];
              ir2.template select<16, 1>(384) = (v3273_p + (v3367_data * v3408_data));
              tensorforge::intel_esimd::simd<double, 16> v3413_data(glb_m3_run18.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v3459_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v3459_data_part;
              v3459_data_part.copy_from(glb_m3 + (792_i32));
              v3459_data.template select<8, 1>(0) = v3459_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run19;
              glb_m3_run19.copy_from(glb_m3 + (816_i32));
              tensorforge::intel_esimd::simd<double, 16> v3505_data(glb_m3_run19.template select<16, 1>(0));
              double v3506_data = s1_w1[19];
              double v3511_data = s1_w1[49];
              double v3516_data = s1_w1[79];
              double v3521_data = s1_w1[109];
              double v3526_data = s1_w1[139];
              double v3531_data = s1_w1[169];
              double v3536_data = s1_w1[199];
              double v3541_data = s1_w1[229];
              double v3546_data = s1_w1[259];
              tensorforge::intel_esimd::simd<double, 16> v3551_data(glb_m3_run19.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run20;
              glb_m3_run20.copy_from(glb_m3 + (856_i32));
              tensorforge::intel_esimd::simd<double, 16> v3597_data(glb_m3_run20.template select<16, 1>(0));
              double v3598_data = s1_w1[20];
              double v3603_data = s1_w1[50];
              double v3608_data = s1_w1[80];
              double v3613_data = s1_w1[110];
              double v3618_data = s1_w1[140];
              double v3623_data = s1_w1[170];
              double v3628_data = s1_w1[200];
              double v3633_data = s1_w1[230];
              double v3638_data = s1_w1[260];
              tensorforge::intel_esimd::simd<double, 16> v3643_data(glb_m3_run20.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run21;
              glb_m3_run21.copy_from(glb_m3 + (896_i32));
              tensorforge::intel_esimd::simd<double, 16> v3689_data(glb_m3_run21.template select<16, 1>(0));
              double v3690_data = s1_w1[21];
              double v3695_data = s1_w1[51];
              double v3700_data = s1_w1[81];
              double v3705_data = s1_w1[111];
              double v3710_data = s1_w1[141];
              double v3715_data = s1_w1[171];
              double v3720_data = s1_w1[201];
              double v3725_data = s1_w1[231];
              double v3730_data = s1_w1[261];
              tensorforge::intel_esimd::simd<double, 16> v3735_data(glb_m3_run21.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run22;
              glb_m3_run22.copy_from(glb_m3 + (936_i32));
              tensorforge::intel_esimd::simd<double, 16> v3781_data(glb_m3_run22.template select<16, 1>(0));
              double v3782_data = s1_w1[22];
              double v3787_data = s1_w1[52];
              double v3792_data = s1_w1[82];
              double v3797_data = s1_w1[112];
              double v3802_data = s1_w1[142];
              double v3807_data = s1_w1[172];
              double v3812_data = s1_w1[202];
              double v3817_data = s1_w1[232];
              double v3822_data = s1_w1[262];
              tensorforge::intel_esimd::simd<double, 16> v3827_data(glb_m3_run22.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run23;
              glb_m3_run23.copy_from(glb_m3 + (976_i32));
              tensorforge::intel_esimd::simd<double, 16> v3873_data(glb_m3_run23.template select<16, 1>(0));
              double v3874_data = s1_w1[23];
              double v3879_data = s1_w1[53];
              double v3884_data = s1_w1[83];
              double v3889_data = s1_w1[113];
              double v3894_data = s1_w1[143];
              double v3899_data = s1_w1[173];
              double v3904_data = s1_w1[203];
              double v3909_data = s1_w1[233];
              double v3914_data = s1_w1[263];
              tensorforge::intel_esimd::simd<double, 16> v3919_data(glb_m3_run23.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run24;
              glb_m3_run24.copy_from(glb_m3 + (1016_i32));
              tensorforge::intel_esimd::simd<double, 16> v3965_data(glb_m3_run24.template select<16, 1>(0));
              double v3966_data = s1_w1[24];
              double v3971_data = s1_w1[54];
              double v3976_data = s1_w1[84];
              double v3981_data = s1_w1[114];
              double v3986_data = s1_w1[144];
              double v3991_data = s1_w1[174];
              double v3996_data = s1_w1[204];
              double v4001_data = s1_w1[234];
              double v4006_data = s1_w1[264];
              tensorforge::intel_esimd::simd<double, 16> v4011_data(glb_m3_run24.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run25;
              glb_m3_run25.copy_from(glb_m3 + (1056_i32));
              tensorforge::intel_esimd::simd<double, 16> v4057_data(glb_m3_run25.template select<16, 1>(0));
              double v4058_data = s1_w1[25];
              double v4063_data = s1_w1[55];
              double v4068_data = s1_w1[85];
              double v4073_data = s1_w1[115];
              double v4078_data = s1_w1[145];
              double v4083_data = s1_w1[175];
              double v4088_data = s1_w1[205];
              tensorforge::intel_esimd::simd<double, 16> v4091_p = (((((((v3309_p + (v3413_data * v3398_data)) + (v3505_data * v3536_data)) + (v3597_data * v3628_data)) + (v3689_data * v3720_data)) + (v3781_data * v3812_data)) + (v3873_data * v3904_data)) + (v3965_data * v3996_data)) + (v4057_data * v4088_data);
              double v4093_data = s1_w1[235];
              tensorforge::intel_esimd::simd<double, 16> v4096_p = (((((((v3314_p + (v3413_data * v3403_data)) + (v3505_data * v3541_data)) + (v3597_data * v3633_data)) + (v3689_data * v3725_data)) + (v3781_data * v3817_data)) + (v3873_data * v3909_data)) + (v3965_data * v4001_data)) + (v4057_data * v4093_data);
              double v4098_data = s1_w1[265];
              tensorforge::intel_esimd::simd<double, 16> v4101_p = (((((((v3319_p + (v3413_data * v3408_data)) + (v3505_data * v3546_data)) + (v3597_data * v3638_data)) + (v3689_data * v3730_data)) + (v3781_data * v3822_data)) + (v3873_data * v3914_data)) + (v3965_data * v4006_data)) + (v4057_data * v4098_data);
              tensorforge::intel_esimd::simd<double, 16> v4103_data(glb_m3_run25.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v4107_p = (((((((v3325_p + (v3459_data * v3368_data)) + (v3551_data * v3506_data)) + (v3643_data * v3598_data)) + (v3735_data * v3690_data)) + (v3827_data * v3782_data)) + (v3919_data * v3874_data)) + (v4011_data * v3966_data)) + (v4103_data * v4058_data);
              tensorforge::intel_esimd::simd<double, 16> v4112_p = (((((((v3330_p + (v3459_data * v3373_data)) + (v3551_data * v3511_data)) + (v3643_data * v3603_data)) + (v3735_data * v3695_data)) + (v3827_data * v3787_data)) + (v3919_data * v3879_data)) + (v4011_data * v3971_data)) + (v4103_data * v4063_data);
              tensorforge::intel_esimd::simd<double, 16> v4117_p = (((((((v3335_p + (v3459_data * v3378_data)) + (v3551_data * v3516_data)) + (v3643_data * v3608_data)) + (v3735_data * v3700_data)) + (v3827_data * v3792_data)) + (v3919_data * v3884_data)) + (v4011_data * v3976_data)) + (v4103_data * v4068_data);
              tensorforge::intel_esimd::simd<double, 16> v4122_p = (((((((v3340_p + (v3459_data * v3383_data)) + (v3551_data * v3521_data)) + (v3643_data * v3613_data)) + (v3735_data * v3705_data)) + (v3827_data * v3797_data)) + (v3919_data * v3889_data)) + (v4011_data * v3981_data)) + (v4103_data * v4073_data);
              tensorforge::intel_esimd::simd<double, 16> v4127_p = (((((((v3345_p + (v3459_data * v3388_data)) + (v3551_data * v3526_data)) + (v3643_data * v3618_data)) + (v3735_data * v3710_data)) + (v3827_data * v3802_data)) + (v3919_data * v3894_data)) + (v4011_data * v3986_data)) + (v4103_data * v4078_data);
              tensorforge::intel_esimd::simd<double, 16> v4132_p = (((((((v3350_p + (v3459_data * v3393_data)) + (v3551_data * v3531_data)) + (v3643_data * v3623_data)) + (v3735_data * v3715_data)) + (v3827_data * v3807_data)) + (v3919_data * v3899_data)) + (v4011_data * v3991_data)) + (v4103_data * v4083_data);
              tensorforge::intel_esimd::simd<double, 16> v4137_p = (((((((v3355_p + (v3459_data * v3398_data)) + (v3551_data * v3536_data)) + (v3643_data * v3628_data)) + (v3735_data * v3720_data)) + (v3827_data * v3812_data)) + (v3919_data * v3904_data)) + (v4011_data * v3996_data)) + (v4103_data * v4088_data);
              tensorforge::intel_esimd::simd<double, 16> v4142_p = (((((((v3360_p + (v3459_data * v3403_data)) + (v3551_data * v3541_data)) + (v3643_data * v3633_data)) + (v3735_data * v3725_data)) + (v3827_data * v3817_data)) + (v3919_data * v3909_data)) + (v4011_data * v4001_data)) + (v4103_data * v4093_data);
              tensorforge::intel_esimd::simd<double, 16> v4147_p = (((((((v3365_p + (v3459_data * v3408_data)) + (v3551_data * v3546_data)) + (v3643_data * v3638_data)) + (v3735_data * v3730_data)) + (v3827_data * v3822_data)) + (v3919_data * v3914_data)) + (v4011_data * v4006_data)) + (v4103_data * v4098_data);
              tensorforge::intel_esimd::simd<double, 16> v4149_data;
              v4149_data.copy_from(glb_m3 + (1096_i32));
              double v4150_data = s1_w1[26];
              tensorforge::intel_esimd::simd<double, 16> v4153_p = ((((((((v3279_p + (v3413_data * v3368_data)) + (v3505_data * v3506_data)) + (v3597_data * v3598_data)) + (v3689_data * v3690_data)) + (v3781_data * v3782_data)) + (v3873_data * v3874_data)) + (v3965_data * v3966_data)) + (v4057_data * v4058_data)) + (v4149_data * v4150_data);
              double v4155_data = s1_w1[56];
              tensorforge::intel_esimd::simd<double, 16> v4158_p = ((((((((v3284_p + (v3413_data * v3373_data)) + (v3505_data * v3511_data)) + (v3597_data * v3603_data)) + (v3689_data * v3695_data)) + (v3781_data * v3787_data)) + (v3873_data * v3879_data)) + (v3965_data * v3971_data)) + (v4057_data * v4063_data)) + (v4149_data * v4155_data);
              double v4160_data = s1_w1[86];
              tensorforge::intel_esimd::simd<double, 16> v4163_p = ((((((((v3289_p + (v3413_data * v3378_data)) + (v3505_data * v3516_data)) + (v3597_data * v3608_data)) + (v3689_data * v3700_data)) + (v3781_data * v3792_data)) + (v3873_data * v3884_data)) + (v3965_data * v3976_data)) + (v4057_data * v4068_data)) + (v4149_data * v4160_data);
              double v4165_data = s1_w1[116];
              tensorforge::intel_esimd::simd<double, 16> v4168_p = ((((((((v3294_p + (v3413_data * v3383_data)) + (v3505_data * v3521_data)) + (v3597_data * v3613_data)) + (v3689_data * v3705_data)) + (v3781_data * v3797_data)) + (v3873_data * v3889_data)) + (v3965_data * v3981_data)) + (v4057_data * v4073_data)) + (v4149_data * v4165_data);
              double v4170_data = s1_w1[146];
              tensorforge::intel_esimd::simd<double, 16> v4173_p = ((((((((v3299_p + (v3413_data * v3388_data)) + (v3505_data * v3526_data)) + (v3597_data * v3618_data)) + (v3689_data * v3710_data)) + (v3781_data * v3802_data)) + (v3873_data * v3894_data)) + (v3965_data * v3986_data)) + (v4057_data * v4078_data)) + (v4149_data * v4170_data);
              double v4175_data = s1_w1[176];
              tensorforge::intel_esimd::simd<double, 16> v4178_p = ((((((((v3304_p + (v3413_data * v3393_data)) + (v3505_data * v3531_data)) + (v3597_data * v3623_data)) + (v3689_data * v3715_data)) + (v3781_data * v3807_data)) + (v3873_data * v3899_data)) + (v3965_data * v3991_data)) + (v4057_data * v4083_data)) + (v4149_data * v4175_data);
              // r0 = load{g>r}(wrap_glb_m0);
              #pragma unroll
              for (int32_t v4491_i0 = 0; v4491_i0 < 1; ++v4491_i0) {
                int32_t v4492_lead = v4491_i0 * 16;
                #pragma unroll
                for (int32_t v4493_i1 = 0; v4493_i1 < 9; ++v4493_i1) {
                  tensorforge::intel_esimd::simd<double, 16> v4496_data;
                  v4496_data.copy_from(wrap_glb_m0 + ((v4492_lead + (v4493_i1 * 30))));
                  r0.template select<16, 1>((v4492_lead + (v4493_i1 * 32))) = v4496_data;
                }
              }
              #pragma unroll
              for (int32_t v4499_i1 = 0; v4499_i1 < 9; ++v4499_i1) {
                tensorforge::intel_esimd::simd<double, 16> v4502_data(0.0);
                tensorforge::intel_esimd::simd<double, 14> v4502_data_part;
                v4502_data_part.copy_from(wrap_glb_m0 + ((16_i32 + (v4499_i1 * 30))));
                v4502_data.template select<14, 1>(0) = v4502_data_part;
                r0.template select<16, 1>((16 + (v4499_i1 * 32))) = v4502_data;
              }
              double v4180_data = s1[207];
              double v4185_data = s1[237];
              double v4190_data = s1[267];
              tensorforge::intel_esimd::simd<double, 16> v4195_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v4195_data_part;
              v4195_data_part.copy_from(glb_m3 + (1112_i32));
              v4195_data.template select<8, 1>(0) = v4195_data_part;
              tensorforge::intel_esimd::simd<double, 32> glb_m3_run26;
              glb_m3_run26.copy_from(glb_m3 + (1136_i32));
              tensorforge::intel_esimd::simd<double, 16> v4241_data(glb_m3_run26.template select<16, 1>(0));
              double v4242_data = s1[28];
              double v4247_data = s1[58];
              tensorforge::intel_esimd::simd<double, 16> v4250_p = v4158_p + (v4241_data * v4247_data);
              double v4252_data = s1[88];
              tensorforge::intel_esimd::simd<double, 16> v4255_p = v4163_p + (v4241_data * v4252_data);
              double v4257_data = s1[118];
              tensorforge::intel_esimd::simd<double, 16> v4260_p = v4168_p + (v4241_data * v4257_data);
              double v4262_data = s1[148];
              tensorforge::intel_esimd::simd<double, 16> v4265_p = v4173_p + (v4241_data * v4262_data);
              double v4267_data = s1[178];
              tensorforge::intel_esimd::simd<double, 16> v4270_p = v4178_p + (v4241_data * v4267_data);
              double v4272_data = s1[208];
              tensorforge::intel_esimd::simd<double, 16> v4275_p = (v4091_p + (v4149_data * v4180_data)) + (v4241_data * v4272_data);
              double v4277_data = s1[238];
              tensorforge::intel_esimd::simd<double, 16> v4280_p = (v4096_p + (v4149_data * v4185_data)) + (v4241_data * v4277_data);
              double v4282_data = s1[268];
              tensorforge::intel_esimd::simd<double, 16> v4285_p = (v4101_p + (v4149_data * v4190_data)) + (v4241_data * v4282_data);
              tensorforge::intel_esimd::simd<double, 16> v4287_data(glb_m3_run26.template select<16, 1>(16));
              tensorforge::intel_esimd::simd<double, 16> v4291_p = (v4107_p + (v4195_data * v4150_data)) + (v4287_data * v4242_data);
              tensorforge::intel_esimd::simd<double, 16> v4296_p = (v4112_p + (v4195_data * v4155_data)) + (v4287_data * v4247_data);
              tensorforge::intel_esimd::simd<double, 16> v4301_p = (v4117_p + (v4195_data * v4160_data)) + (v4287_data * v4252_data);
              tensorforge::intel_esimd::simd<double, 16> v4306_p = (v4122_p + (v4195_data * v4165_data)) + (v4287_data * v4257_data);
              tensorforge::intel_esimd::simd<double, 16> v4311_p = (v4127_p + (v4195_data * v4170_data)) + (v4287_data * v4262_data);
              tensorforge::intel_esimd::simd<double, 16> v4316_p = (v4132_p + (v4195_data * v4175_data)) + (v4287_data * v4267_data);
              tensorforge::intel_esimd::simd<double, 16> v4321_p = (v4137_p + (v4195_data * v4180_data)) + (v4287_data * v4272_data);
              tensorforge::intel_esimd::simd<double, 16> v4326_p = (v4142_p + (v4195_data * v4185_data)) + (v4287_data * v4277_data);
              tensorforge::intel_esimd::simd<double, 16> v4331_p = (v4147_p + (v4195_data * v4190_data)) + (v4287_data * v4282_data);
              tensorforge::intel_esimd::simd<double, 16> v4333_data;
              v4333_data.copy_from(glb_m3 + (1176_i32));
              double v4334_data = s1[29];
              ir2.template select<16, 1>(16) = ((v4153_p + (v4241_data * v4242_data)) + (v4333_data * v4334_data));
              double v4339_data = s1[59];
              ir2.template select<16, 1>(64) = (v4250_p + (v4333_data * v4339_data));
              double v4344_data = s1[89];
              ir2.template select<16, 1>(112) = (v4255_p + (v4333_data * v4344_data));
              double v4349_data = s1[119];
              ir2.template select<16, 1>(160) = (v4260_p + (v4333_data * v4349_data));
              double v4354_data = s1[149];
              ir2.template select<16, 1>(208) = (v4265_p + (v4333_data * v4354_data));
              double v4359_data = s1[179];
              ir2.template select<16, 1>(256) = (v4270_p + (v4333_data * v4359_data));
              double v4364_data = s1[209];
              ir2.template select<16, 1>(304) = (v4275_p + (v4333_data * v4364_data));
              double v4369_data = s1[239];
              ir2.template select<16, 1>(352) = (v4280_p + (v4333_data * v4369_data));
              double v4374_data = s1[269];
              ir2.template select<16, 1>(400) = (v4285_p + (v4333_data * v4374_data));
              tensorforge::intel_esimd::simd<double, 16> v4379_data(0.0);
              tensorforge::intel_esimd::simd<double, 8> v4379_data_part;
              v4379_data_part.copy_from(glb_m3 + (1192_i32));
              v4379_data.template select<8, 1>(0) = v4379_data_part;
              ir2.template select<16, 1>(32) = (v4291_p + (v4379_data * v4334_data));
              ir2.template select<16, 1>(80) = (v4296_p + (v4379_data * v4339_data));
              ir2.template select<16, 1>(128) = (v4301_p + (v4379_data * v4344_data));
              ir2.template select<16, 1>(176) = (v4306_p + (v4379_data * v4349_data));
              ir2.template select<16, 1>(224) = (v4311_p + (v4379_data * v4354_data));
              ir2.template select<16, 1>(272) = (v4316_p + (v4379_data * v4359_data));
              ir2.template select<16, 1>(320) = (v4321_p + (v4379_data * v4364_data));
              ir2.template select<16, 1>(368) = (v4326_p + (v4379_data * v4369_data));
              ir2.template select<16, 1>(416) = (v4331_p + (v4379_data * v4374_data));
              // r2 = ir2
              // glb_m2 = store{r>g}(r2);
              #pragma unroll
              for (int32_t v4434_i0 = 0; v4434_i0 < 2; ++v4434_i0) {
                int32_t v4436_a = v4434_i0 * 16;
                #pragma unroll
                for (int32_t v4435_i1 = 0; v4435_i1 < 9; ++v4435_i1) {
                  tensorforge::intel_esimd::simd<double, 16> v4439_data(ir2.template select<16, 1>((v4436_a + (v4435_i1 * 48))));
                  v4439_data.copy_to(glb_m2 + ((v4436_a + (v4435_i1 * 40))));
                }
              }
              #pragma unroll
              for (int32_t v4443_i1 = 0; v4443_i1 < 9; ++v4443_i1) {
                tensorforge::intel_esimd::simd<double, 8> v4446_data(ir2.template select<8, 1>(((v4443_i1 * 48) + 32)));
                v4446_data.copy_to(glb_m2 + ((32_i32 + (v4443_i1 * 40))));
              }
            }
            else {
              // r0 = load{g>r}(wrap_glb_m0);
              #pragma unroll
              for (int32_t v4463_i0 = 0; v4463_i0 < 1; ++v4463_i0) {
                int32_t v4464_lead = v4463_i0 * 16;
                #pragma unroll
                for (int32_t v4465_i1 = 0; v4465_i1 < 9; ++v4465_i1) {
                  tensorforge::intel_esimd::simd<double, 16> v4468_data;
                  v4468_data.copy_from(wrap_glb_m0 + ((v4464_lead + (v4465_i1 * 30))));
                  r0.template select<16, 1>((v4464_lead + (v4465_i1 * 32))) = v4468_data;
                }
              }
              #pragma unroll
              for (int32_t v4471_i1 = 0; v4471_i1 < 9; ++v4471_i1) {
                tensorforge::intel_esimd::simd<double, 16> v4474_data(0.0);
                tensorforge::intel_esimd::simd<double, 14> v4474_data_part;
                v4474_data_part.copy_from(wrap_glb_m0 + ((16_i32 + (v4471_i1 * 30))));
                v4474_data.template select<14, 1>(0) = v4474_data_part;
                r0.template select<16, 1>((16 + (v4471_i1 * 32))) = v4474_data;
              }
            }
            // s0 = load{g>s}(wrap_glb_m1[0, 1])
            tensorforge::intel_esimd::simd<double, 32> v4511_ld;
            v4511_ld.copy_from(wrap_glb_m1 + (0 + 0 + 2 * 0 + 0));
            tensorforge::slmStore<double, 32>(s0 + (0 + 0 + 2 * 0 + 0), v4511_ld);
            tensorforge::intel_esimd::simd<double, 32> v4512_ld;
            v4512_ld.copy_from(wrap_glb_m1 + (0 + 0 + 2 * 0 + 32));
            tensorforge::slmStore<double, 32>(s0 + (0 + 0 + 2 * 0 + 32), v4512_ld);
            tensorforge::intel_esimd::simd<double, 16> v4513_ld;
            v4513_ld.copy_from(wrap_glb_m1 + (0 + 0 + 1 * 0 + 64));
            tensorforge::slmStore<double, 16>(s0 + (0 + 0 + 1 * 0 + 64), v4513_ld);
            double v4514_ld = wrap_glb_m1[0 + 0 + 1 * 0 + 80];
            s0[0 + 0 + 1 * 0 + 80] = v4514_ld;
            v4457_flagWord = v4458_flagWordNext;
            v4458_flagWordNext = flagWordAhead;
          }
        }
      }
    });
  });
}


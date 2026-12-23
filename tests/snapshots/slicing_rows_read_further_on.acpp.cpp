// === base name ===
kernel_fb2d883b1b5c170d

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
inline constexpr tensorforge::LaunchInfo launch_info_kernel_fb2d883b1b5c170d = {{32, 1, 1}, 32, 64, 1, 1, 0, false, true, 1};
tensorforge::LaunchConfig launch_config_kernel_fb2d883b1b5c170d(size_t numElements0, void* streamPtr = nullptr);
void launcher_kernel_fb2d883b1b5c170d(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0 = nullptr, void* streamPtr = nullptr);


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
tensorforge::LaunchConfig launch_config_kernel_fb2d883b1b5c170d(size_t numElements0, void* streamPtr) {
  (void)numElements0;
  (void)streamPtr;
  sycl::range<3> block (32, 1, 1);
  tensorforge::LaunchConfig config{};
  config.grid[0] = (numElements0 + 1 - 1) / 1;
  config.grid[1] = 1;
  config.grid[2] = 1;
  config.block[0] = 32;
  config.block[1] = 1;
  config.block[2] = 1;
  config.sharedMemBytes = 0 * sizeof(float);
  config.cooperative = false;
  return config;
}
void launcher_kernel_fb2d883b1b5c170d(float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0, void* streamPtr) {
  const tensorforge::LaunchConfig config = launch_config_kernel_fb2d883b1b5c170d(numElements0, streamPtr);
  sycl::range<3> block (config.block[0], config.block[1], config.block[2]);
  sycl::range<3> grid (config.grid[0], config.grid[1], config.grid[2]);
  if (streamPtr == nullptr) {
    throw std::invalid_argument("stream may not be null!");
  }
  sycl::queue *stream = static_cast<sycl::queue *>(streamPtr);
  kernel_kernel_fb2d883b1b5c170d(stream, grid, block, m0, m0_extraOffset, m1, m1_extraOffset, m2, m2_extraOffset, m3, m3_extraOffset, m4, m4_extraOffset, numElements0, flags0);
  CHECK_ERR;
}


// === kernel ===
inline void kernel_kernel_fb2d883b1b5c170d(sycl::queue *stream, sycl::range<3> group_count, sycl::range<3> group_size, float ** m0, size_t m0_extraOffset, const float ** m1, size_t m1_extraOffset, const float ** m2, size_t m2_extraOffset, float ** m3, size_t m3_extraOffset, const float ** m4, size_t m4_extraOffset, size_t numElements0, unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    sycl::accessor<float, 1, sycl::access::mode::read_write, sycl::access::target::local> totalShrMem (0, cgh); {
      cgh.parallel_for(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item)  {
        using namespace tensorforge::literals;
        // generated with TensorForge. Version: 0.0.1
        // options: default
        // launch: 32 lanes (64 active) x 1 per block = block 32x1x1, 0 B shared, occupancy grid
        // operands:
        //   m0 64×9(64×9) {0..64}×{0..9} pointer_based
        //   m1 64×9(64×9) {0..64}×{0..9} pointer_based
        //   m2 9×9(9×9) {0..9}×{0..9} pointer_based
        //   m3 32×9(32×9) {0..32}×{0..9} pointer_based
        //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        //   m3[i,j] = m0[i,k]@{8..40}×{0..9} × m4[k,j]
        // tensorforge-meta: {"fp":"float","launch":{"active_threads":64,"block":[32,1,1],"cooperative":false,"lead_width":1,"mults_per_block":1,"persistent":true,"sections":[{"barrier":false,"mults_per_block":1,"shared_elements":0}],"shared_bytes":0,"shared_elements":0,"threads_per_mult":32},"loops":[],"operands":[{"addressing":"pointer_based","alias":"M","bbox":[[0,0],[64,9]],"name":"m0","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"A","bbox":[[0,0],[64,9]],"name":"m1","ordered":false,"parts":1,"shape":[64,9],"variant":false},{"addressing":"pointer_based","alias":"B","bbox":[[0,0],[9,9]],"name":"m2","ordered":false,"parts":1,"shape":[9,9],"variant":false},{"addressing":"pointer_based","alias":"C","bbox":[[0,0],[32,9]],"name":"m3","ordered":false,"parts":1,"shape":[32,9],"variant":false},{"addressing":"pointer_based","alias":"E","bbox":[[0,0],[9,9]],"name":"m4","ordered":false,"parts":1,"shape":[9,9],"variant":false}],"operations":[{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m0","offset":[0,0],"shape":[64,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[64,9]],"is_tmp":false,"name":"m1","offset":[0,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m2","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]},{"add":false,"dest":{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m3","offset":[0,0],"shape":[32,9]},"kind":"multilinear","ops":[{"addressing":"pointer_based","bbox":[[0,0],[32,9]],"is_tmp":false,"name":"m0","offset":[8,0],"shape":[64,9]},{"addressing":"pointer_based","bbox":[[0,0],[9,9]],"is_tmp":false,"name":"m4","offset":[0,0],"shape":[9,9]}],"permute":[[0,1],[0,1]],"target":[[0,-1],[-1,1]]}],"version":"0.0.1"}
        {
          size_t v3_batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          float r0[18]{};
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[v3_batchId1];
          size_t v1550_flagSecondAhead = v3_batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((v1550_flagSecondAhead < numElements0) ? v1550_flagSecondAhead : v3_batchId1)];
          const bool allowed_peel = static_cast<bool>(flagWordFirst);
          const float *const __restrict__ peel_glb_m1 = &m1[v3_batchId1][0 + m1_extraOffset];
          int32_t v1560_lead = item.get_local_id(2) % 32;
          // r0 = load{g>r}(peel_glb_m1);
          #pragma unroll
          for (int32_t v1573_i0 = 0; v1573_i0 < 2; ++v1573_i0) {
            int32_t v1575_lead = v1560_lead + (v1573_i0 * 32);
            #pragma unroll
            for (int32_t v1576_i1 = 0; v1576_i1 < 9; ++v1576_i1) {
              float v1579_data_pre = peel_glb_m1[allowed_peel ? ((v1575_lead + (v1576_i1 * 64))) : (0)];
              float v1579_data = allowed_peel ? (v1579_data_pre) : (0.0f);
              r0[(v1573_i0 + (v1576_i1 * 2))] = v1579_data;
            }
          }
          uint32_t v1554_flagWord = flagWordFirst;
          uint32_t v1555_flagWordNext = flagWordSecond;
          for (size_t v7_batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); v7_batchId0 < numElements0; v7_batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t v8_ahead1 = v7_batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t v10_batchId1 = (v8_ahead1 < numElements0) ? v8_ahead1 : v7_batchId0;
            const float *const __restrict__ wrap_glb_m1 = &m1[v10_batchId1][0 + m1_extraOffset];
            size_t v1593_flagAheadAhead = v10_batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((v1593_flagAheadAhead < numElements0) ? v1593_flagAheadAhead : v10_batchId1)];
            const bool allowed = static_cast<bool>(v1554_flagWord);
            const bool allowed_next = static_cast<bool>(v1555_flagWordNext);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[v7_batchId0][0 + m0_extraOffset];
              const float *const __restrict__ glb_m2 = &m2[v7_batchId0][0 + m2_extraOffset];
              float *const __restrict__ glb_m3 = &m3[v7_batchId0][0 + m3_extraOffset];
              const float *const __restrict__ glb_m4 = &m4[v7_batchId0][0 + m4_extraOffset];
              float r1[9]{};
              // r1 = load{g>r}(glb_m2);
              bool v39_g = v1560_lead < 9;
              #pragma unroll
              for (int32_t v34_i1 = 0; v34_i1 < 9; ++v34_i1) {
                float v40_data_pre = glb_m2[v39_g ? ((v1560_lead + (v34_i1 * 9))) : (0)];
                float v40_data = v39_g ? (v40_data_pre) : (0.0f);
                r1[v34_i1] = v40_data;
              }
              float r2[18]{};
              // ir2 = +(r0 * r1)
              // [(0, 64), (0, 9)] [(0, 9)]
              float ir2[18]{};
              float v44_data = r0[0];
              float v45_data = r1[0];
              float v46_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v51_data = r1[1];
              float v52_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v57_data = r1[2];
              float v58_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v63_data = r1[3];
              float v64_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v69_data = r1[4];
              float v70_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v75_data = r1[5];
              float v76_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v81_data = r1[6];
              float v82_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v87_data = r1[7];
              float v88_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v93_data = r1[8];
              float v94_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v98_data = r0[1];
              float v152_data = r0[2];
              float v154_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v160_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v166_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v172_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v178_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v184_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v190_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v196_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v202_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v206_data = r0[3];
              float v260_data = r0[4];
              float v262_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v268_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v274_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v280_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v286_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v292_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v298_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v304_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v310_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v314_data = r0[5];
              float v368_data = r0[6];
              float v370_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v376_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v382_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v388_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v394_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v400_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v406_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v412_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v418_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v422_data = r0[7];
              float v476_data = r0[8];
              float v478_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v484_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v490_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v496_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v502_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v508_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v514_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v520_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v526_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v530_data = r0[9];
              float v584_data = r0[10];
              float v586_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v592_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v598_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v604_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v610_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v616_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v622_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v628_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v634_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v638_data = r0[11];
              float v692_data = r0[12];
              float v694_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v700_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v706_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v712_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v718_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v724_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v730_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v736_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v742_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v746_data = r0[13];
              float v800_data = r0[14];
              float v802_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v808_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v811_p = (((((((v44_data * v52_bc) + (v152_data * v160_bc)) + (v260_data * v268_bc)) + (v368_data * v376_bc)) + (v476_data * v484_bc)) + (v584_data * v592_bc)) + (v692_data * v700_bc)) + (v800_data * v808_bc);
              float v814_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v817_p = (((((((v44_data * v58_bc) + (v152_data * v166_bc)) + (v260_data * v274_bc)) + (v368_data * v382_bc)) + (v476_data * v490_bc)) + (v584_data * v598_bc)) + (v692_data * v706_bc)) + (v800_data * v814_bc);
              float v820_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v823_p = (((((((v44_data * v64_bc) + (v152_data * v172_bc)) + (v260_data * v280_bc)) + (v368_data * v388_bc)) + (v476_data * v496_bc)) + (v584_data * v604_bc)) + (v692_data * v712_bc)) + (v800_data * v820_bc);
              float v826_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v829_p = (((((((v44_data * v70_bc) + (v152_data * v178_bc)) + (v260_data * v286_bc)) + (v368_data * v394_bc)) + (v476_data * v502_bc)) + (v584_data * v610_bc)) + (v692_data * v718_bc)) + (v800_data * v826_bc);
              float v832_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v835_p = (((((((v44_data * v76_bc) + (v152_data * v184_bc)) + (v260_data * v292_bc)) + (v368_data * v400_bc)) + (v476_data * v508_bc)) + (v584_data * v616_bc)) + (v692_data * v724_bc)) + (v800_data * v832_bc);
              float v838_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v841_p = (((((((v44_data * v82_bc) + (v152_data * v190_bc)) + (v260_data * v298_bc)) + (v368_data * v406_bc)) + (v476_data * v514_bc)) + (v584_data * v622_bc)) + (v692_data * v730_bc)) + (v800_data * v838_bc);
              float v844_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v847_p = (((((((v44_data * v88_bc) + (v152_data * v196_bc)) + (v260_data * v304_bc)) + (v368_data * v412_bc)) + (v476_data * v520_bc)) + (v584_data * v628_bc)) + (v692_data * v736_bc)) + (v800_data * v844_bc);
              float v850_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v853_p = (((((((v44_data * v94_bc) + (v152_data * v202_bc)) + (v260_data * v310_bc)) + (v368_data * v418_bc)) + (v476_data * v526_bc)) + (v584_data * v634_bc)) + (v692_data * v742_bc)) + (v800_data * v850_bc);
              float v854_data = r0[15];
              float v859_p = (((((((v98_data * v46_bc) + (v206_data * v154_bc)) + (v314_data * v262_bc)) + (v422_data * v370_bc)) + (v530_data * v478_bc)) + (v638_data * v586_bc)) + (v746_data * v694_bc)) + (v854_data * v802_bc);
              float v865_p = (((((((v98_data * v52_bc) + (v206_data * v160_bc)) + (v314_data * v268_bc)) + (v422_data * v376_bc)) + (v530_data * v484_bc)) + (v638_data * v592_bc)) + (v746_data * v700_bc)) + (v854_data * v808_bc);
              float v871_p = (((((((v98_data * v58_bc) + (v206_data * v166_bc)) + (v314_data * v274_bc)) + (v422_data * v382_bc)) + (v530_data * v490_bc)) + (v638_data * v598_bc)) + (v746_data * v706_bc)) + (v854_data * v814_bc);
              float v877_p = (((((((v98_data * v64_bc) + (v206_data * v172_bc)) + (v314_data * v280_bc)) + (v422_data * v388_bc)) + (v530_data * v496_bc)) + (v638_data * v604_bc)) + (v746_data * v712_bc)) + (v854_data * v820_bc);
              float v883_p = (((((((v98_data * v70_bc) + (v206_data * v178_bc)) + (v314_data * v286_bc)) + (v422_data * v394_bc)) + (v530_data * v502_bc)) + (v638_data * v610_bc)) + (v746_data * v718_bc)) + (v854_data * v826_bc);
              float v889_p = (((((((v98_data * v76_bc) + (v206_data * v184_bc)) + (v314_data * v292_bc)) + (v422_data * v400_bc)) + (v530_data * v508_bc)) + (v638_data * v616_bc)) + (v746_data * v724_bc)) + (v854_data * v832_bc);
              float v895_p = (((((((v98_data * v82_bc) + (v206_data * v190_bc)) + (v314_data * v298_bc)) + (v422_data * v406_bc)) + (v530_data * v514_bc)) + (v638_data * v622_bc)) + (v746_data * v730_bc)) + (v854_data * v838_bc);
              float v901_p = (((((((v98_data * v88_bc) + (v206_data * v196_bc)) + (v314_data * v304_bc)) + (v422_data * v412_bc)) + (v530_data * v520_bc)) + (v638_data * v628_bc)) + (v746_data * v736_bc)) + (v854_data * v844_bc);
              float v907_p = (((((((v98_data * v94_bc) + (v206_data * v202_bc)) + (v314_data * v310_bc)) + (v422_data * v418_bc)) + (v530_data * v526_bc)) + (v638_data * v634_bc)) + (v746_data * v742_bc)) + (v854_data * v850_bc);
              float v908_data = r0[16];
              float v910_bc = sycl::select_from_group(item.get_sub_group(), v45_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[0] = (((((((((v44_data * v46_bc) + (v152_data * v154_bc)) + (v260_data * v262_bc)) + (v368_data * v370_bc)) + (v476_data * v478_bc)) + (v584_data * v586_bc)) + (v692_data * v694_bc)) + (v800_data * v802_bc)) + (v908_data * v910_bc));
              float v916_bc = sycl::select_from_group(item.get_sub_group(), v51_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[2] = (v811_p + (v908_data * v916_bc));
              float v922_bc = sycl::select_from_group(item.get_sub_group(), v57_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[4] = (v817_p + (v908_data * v922_bc));
              float v928_bc = sycl::select_from_group(item.get_sub_group(), v63_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[6] = (v823_p + (v908_data * v928_bc));
              float v934_bc = sycl::select_from_group(item.get_sub_group(), v69_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[8] = (v829_p + (v908_data * v934_bc));
              float v940_bc = sycl::select_from_group(item.get_sub_group(), v75_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[10] = (v835_p + (v908_data * v940_bc));
              float v946_bc = sycl::select_from_group(item.get_sub_group(), v81_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[12] = (v841_p + (v908_data * v946_bc));
              float v952_bc = sycl::select_from_group(item.get_sub_group(), v87_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[14] = (v847_p + (v908_data * v952_bc));
              float v958_bc = sycl::select_from_group(item.get_sub_group(), v93_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir2[16] = (v853_p + (v908_data * v958_bc));
              float v962_data = r0[17];
              ir2[1] = (v859_p + (v962_data * v910_bc));
              ir2[3] = (v865_p + (v962_data * v916_bc));
              ir2[5] = (v871_p + (v962_data * v922_bc));
              ir2[7] = (v877_p + (v962_data * v928_bc));
              ir2[9] = (v883_p + (v962_data * v934_bc));
              ir2[11] = (v889_p + (v962_data * v940_bc));
              ir2[13] = (v895_p + (v962_data * v946_bc));
              ir2[15] = (v901_p + (v962_data * v952_bc));
              ir2[17] = (v907_p + (v962_data * v958_bc));
              // r2 = ir2
              // glb_m0 = store{r>g}(r2);
              #pragma unroll
              for (int32_t v1021_i0 = 0; v1021_i0 < 2; ++v1021_i0) {
                int32_t v1027_lead = v1560_lead + (v1021_i0 * 32);
                #pragma unroll
                for (int32_t v1022_i1 = 0; v1022_i1 < 9; ++v1022_i1) {
                  float v1025_data = ir2[(v1021_i0 + (v1022_i1 * 2))];
                  glb_m0[(v1027_lead + (v1022_i1 * 64))] = v1025_data;
                }
              }
              float r3[9]{};
              // r3 = load{g>r}(glb_m0);
              item.barrier();
              #pragma unroll
              for (int32_t v1031_i0 = 0; v1031_i0 < 1; ++v1031_i0) {
                int32_t v1035_off = (v1560_lead + (v1031_i0 * 32)) + 8;
                #pragma unroll
                for (int32_t v1032_i1 = 0; v1032_i1 < 9; ++v1032_i1) {
                  float v1038_data = glb_m0[(v1035_off + (v1032_i1 * 64))];
                  r3[(v1031_i0 + v1032_i1)] = v1038_data;
                }
              }
              float r4[9]{};
              // r4 = load{g>r}(glb_m4);
              #pragma unroll
              for (int32_t v1041_i1 = 0; v1041_i1 < 9; ++v1041_i1) {
                float v1047_data_pre = glb_m4[v39_g ? ((v1560_lead + (v1041_i1 * 9))) : (0)];
                float v1047_data = v39_g ? (v1047_data_pre) : (0.0f);
                r4[v1041_i1] = v1047_data;
              }
              float r5[9]{};
              // ir5 = +(r3 * r4)
              // [(0, 32), (0, 9)] [(0, 9)]
              float ir5[9]{};
              float v1051_data = r3[0];
              float v1052_data = r4[0];
              float v1053_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1054_p = v1051_data * v1053_bc;
              float v1058_data = r4[1];
              float v1059_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1060_p = v1051_data * v1059_bc;
              float v1064_data = r4[2];
              float v1065_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1066_p = v1051_data * v1065_bc;
              float v1070_data = r4[3];
              float v1071_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1072_p = v1051_data * v1071_bc;
              float v1076_data = r4[4];
              float v1077_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1078_p = v1051_data * v1077_bc;
              float v1082_data = r4[5];
              float v1083_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1084_p = v1051_data * v1083_bc;
              float v1088_data = r4[6];
              float v1089_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1090_p = v1051_data * v1089_bc;
              float v1094_data = r4[7];
              float v1095_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t v1582_i0 = 0; v1582_i0 < 2; ++v1582_i0) {
                int32_t v1584_lead = v1560_lead + (v1582_i0 * 32);
                #pragma unroll
                for (int32_t v1585_i1 = 0; v1585_i1 < 9; ++v1585_i1) {
                  float v1588_data_pre = wrap_glb_m1[allowed_next ? ((v1584_lead + (v1585_i1 * 64))) : (0)];
                  float v1588_data = allowed_next ? (v1588_data_pre) : (0.0f);
                  r0[(v1582_i0 + (v1585_i1 * 2))] = v1588_data;
                }
              }
              float v1100_data = r4[8];
              float v1101_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (0));
              float v1105_data = r3[1];
              float v1107_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1113_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1119_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1125_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1131_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1137_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1143_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1149_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1155_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (1));
              float v1159_data = r3[2];
              float v1161_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1167_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1173_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1179_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1185_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1191_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1197_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1203_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1209_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (2));
              float v1213_data = r3[3];
              float v1215_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1221_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1227_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1233_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1239_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1245_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1251_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1257_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1263_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (3));
              float v1267_data = r3[4];
              float v1269_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1275_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1281_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1287_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1293_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1299_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1305_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1311_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1317_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (4));
              float v1321_data = r3[5];
              float v1323_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1329_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1335_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1341_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1347_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1353_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1359_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1365_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1371_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (5));
              float v1375_data = r3[6];
              float v1377_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1383_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1389_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1395_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1401_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1407_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1413_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1419_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1425_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (6));
              float v1429_data = r3[7];
              float v1431_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1437_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1440_p = ((((((v1060_p + (v1105_data * v1113_bc)) + (v1159_data * v1167_bc)) + (v1213_data * v1221_bc)) + (v1267_data * v1275_bc)) + (v1321_data * v1329_bc)) + (v1375_data * v1383_bc)) + (v1429_data * v1437_bc);
              float v1443_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1446_p = ((((((v1066_p + (v1105_data * v1119_bc)) + (v1159_data * v1173_bc)) + (v1213_data * v1227_bc)) + (v1267_data * v1281_bc)) + (v1321_data * v1335_bc)) + (v1375_data * v1389_bc)) + (v1429_data * v1443_bc);
              float v1449_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1452_p = ((((((v1072_p + (v1105_data * v1125_bc)) + (v1159_data * v1179_bc)) + (v1213_data * v1233_bc)) + (v1267_data * v1287_bc)) + (v1321_data * v1341_bc)) + (v1375_data * v1395_bc)) + (v1429_data * v1449_bc);
              float v1455_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1458_p = ((((((v1078_p + (v1105_data * v1131_bc)) + (v1159_data * v1185_bc)) + (v1213_data * v1239_bc)) + (v1267_data * v1293_bc)) + (v1321_data * v1347_bc)) + (v1375_data * v1401_bc)) + (v1429_data * v1455_bc);
              float v1461_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1464_p = ((((((v1084_p + (v1105_data * v1137_bc)) + (v1159_data * v1191_bc)) + (v1213_data * v1245_bc)) + (v1267_data * v1299_bc)) + (v1321_data * v1353_bc)) + (v1375_data * v1407_bc)) + (v1429_data * v1461_bc);
              float v1467_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1470_p = ((((((v1090_p + (v1105_data * v1143_bc)) + (v1159_data * v1197_bc)) + (v1213_data * v1251_bc)) + (v1267_data * v1305_bc)) + (v1321_data * v1359_bc)) + (v1375_data * v1413_bc)) + (v1429_data * v1467_bc);
              float v1473_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1476_p = (((((((v1051_data * v1095_bc) + (v1105_data * v1149_bc)) + (v1159_data * v1203_bc)) + (v1213_data * v1257_bc)) + (v1267_data * v1311_bc)) + (v1321_data * v1365_bc)) + (v1375_data * v1419_bc)) + (v1429_data * v1473_bc);
              float v1479_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (7));
              float v1482_p = (((((((v1051_data * v1101_bc) + (v1105_data * v1155_bc)) + (v1159_data * v1209_bc)) + (v1213_data * v1263_bc)) + (v1267_data * v1317_bc)) + (v1321_data * v1371_bc)) + (v1375_data * v1425_bc)) + (v1429_data * v1479_bc);
              float v1483_data = r3[8];
              float v1485_bc = sycl::select_from_group(item.get_sub_group(), v1052_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[0] = ((((((((v1054_p + (v1105_data * v1107_bc)) + (v1159_data * v1161_bc)) + (v1213_data * v1215_bc)) + (v1267_data * v1269_bc)) + (v1321_data * v1323_bc)) + (v1375_data * v1377_bc)) + (v1429_data * v1431_bc)) + (v1483_data * v1485_bc));
              float v1491_bc = sycl::select_from_group(item.get_sub_group(), v1058_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[1] = (v1440_p + (v1483_data * v1491_bc));
              float v1497_bc = sycl::select_from_group(item.get_sub_group(), v1064_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[2] = (v1446_p + (v1483_data * v1497_bc));
              float v1503_bc = sycl::select_from_group(item.get_sub_group(), v1070_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[3] = (v1452_p + (v1483_data * v1503_bc));
              float v1509_bc = sycl::select_from_group(item.get_sub_group(), v1076_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[4] = (v1458_p + (v1483_data * v1509_bc));
              float v1515_bc = sycl::select_from_group(item.get_sub_group(), v1082_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[5] = (v1464_p + (v1483_data * v1515_bc));
              float v1521_bc = sycl::select_from_group(item.get_sub_group(), v1088_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[6] = (v1470_p + (v1483_data * v1521_bc));
              float v1527_bc = sycl::select_from_group(item.get_sub_group(), v1094_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[7] = (v1476_p + (v1483_data * v1527_bc));
              float v1533_bc = sycl::select_from_group(item.get_sub_group(), v1100_data, (item.get_sub_group().get_local_linear_id() / 32) * 32 + (8));
              ir5[8] = (v1482_p + (v1483_data * v1533_bc));
              // r5 = ir5
              // glb_m3 = store{r>g}(r5);
              #pragma unroll
              for (int32_t v1541_i0 = 0; v1541_i0 < 1; ++v1541_i0) {
                int32_t v1546_lead = v1560_lead + (v1541_i0 * 32);
                #pragma unroll
                for (int32_t v1542_i1 = 0; v1542_i1 < 9; ++v1542_i1) {
                  float v1544_data = ir5[v1542_i1];
                  glb_m3[(v1546_lead + (v1542_i1 * 32))] = v1544_data;
                }
              }
              item.barrier();
            }
            else {
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t v1564_i0 = 0; v1564_i0 < 2; ++v1564_i0) {
                int32_t v1566_lead = v1560_lead + (v1564_i0 * 32);
                #pragma unroll
                for (int32_t v1567_i1 = 0; v1567_i1 < 9; ++v1567_i1) {
                  float v1570_data_pre = wrap_glb_m1[allowed_next ? ((v1566_lead + (v1567_i1 * 64))) : (0)];
                  float v1570_data = allowed_next ? (v1570_data_pre) : (0.0f);
                  r0[(v1564_i0 + (v1567_i1 * 2))] = v1570_data;
                }
              }
            }
            v1554_flagWord = v1555_flagWordNext;
            v1555_flagWordNext = flagWordAhead;
          }
        }
      });
    }
  });
}


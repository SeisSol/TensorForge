// An operand stored by the run of each column, read in blocks of a sub-group
// packed_runs for oneapi pvc

class kernel_kernel_k;
inline void kernel_kernel(
    sycl::queue *stream,
    sycl::range<3> group_count,
    sycl::range<3> group_size,
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> totalShrMem (256, cgh); {
      cgh.parallel_for<kernel_kernel_k>(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item) [[intel::reqd_sub_group_size(16)]] [[intel::kernel_args_restrict]] {
        using namespace tensorforge::literals;
        // options: pack_operands=runs
        // launch: 16 lanes (40 active) x 16 per block = block 16x16x1, 1024 B shared, occupancy grid
        // operands:
        //   m0 40×6(40×6) {0..40}×{0..6} strided
        //   m1 40×8(40×8) {0..40}×{0..8} none ordered runs-packed
        //   m2 8×6(8×6) {0..8}×{0..6} strided
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          float* localShrMem0 = &totalShrMem[16 * item.get_local_id(1) + 0];
          const float *const __restrict__ glb_m1 = &m1[0];
          for (size_t batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); batchId0 < numElements0; batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            const bool allowed = flags0 == nullptr ? true : static_cast<bool>(flags0[batchId0]);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[batchId0 * 240 + 0 + m0_extraOffset];
              const float *const __restrict__ glb_m2 = &m2[batchId0 * 48 + 0 + m2_extraOffset];
              float r0[6]{};
              // r0 = load{g>r}(glb_m2);
              int32_t lead = item.get_local_id(2) % 16;
              bool g = lead < 8;
              #pragma unroll
              for (int32_t i1 = 0; i1 < 6; ++i1) {
                float data_pre = glb_m2[g ? ((lead + (i1 * 8))) : (0)];
                float data = g ? (data_pre) : (0.0f);
                r0[i1] = data;
              }
              float r1[18]{};
              // ir1 = +(glb_m1 * r0)
              // [(0, 40), (0, 6)] [(0, 8)]
              float ir1[18]{};
              float data = glb_m1[lead];
              float data = r0[0];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 0);
              ... 1 more like these 2 lines
              float data = glb_m1[(lead + 16)];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 1);
              float p = (data * bc ... 2 terms);
              ... 1 more like these 2 lines
              int32_t lead = lead + 16_i32;
              int32_t off = lead + 16;
              sycl::vec<float, 2> glb_m1_run0 = tensorforge::subGroupRun<2>(item.get_sub_group(), &glb_m1[32]);
              float data = glb_m1_run0[0];
              int32_t off = lead + 32;
              float data = glb_m1_run0[1];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 2);
              float p = (data * bc ... 2 terms);
              ... 1 more like these 2 lines
              int32_t lead = lead + 32_i32;
              int32_t off = lead + 32;
              sycl::vec<float, 2> glb_m1_run1 = tensorforge::subGroupRun<2>(item.get_sub_group(), &glb_m1[64]);
              float data = glb_m1_run1[0];
              int32_t off = lead + 48;
              float data = glb_m1_run1[1];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 3);
              float p = (data * bc ... 2 terms);
              ... 1 more like these 2 lines
              float data = glb_m1[(lead + 80)];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 4);
              float p = p + (data * bc);
              ... 1 more like these 4 lines
              ... 1 more like these 2 lines
              int32_t off = lead + 112;
              sycl::vec<float, 2> glb_m1_run2 = tensorforge::subGroupRun<2>(item.get_sub_group(), &glb_m1[128]);
              float data = glb_m1_run2[0];
              float p = p + (data * bc);
              float p = p + (data * bc);
              int32_t off = lead + 128;
              float data = glb_m1_run2[1];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 6);
              float p = p + (data * bc);
              ... 1 more like these 2 lines
              int32_t off = lead + 128;
              sycl::vec<float, 2> glb_m1_run3 = tensorforge::subGroupRun<2>(item.get_sub_group(), &glb_m1[160]);
              float data = glb_m1_run3[0];
              float p = p + (data * bc);
              ir1[2] = p;
              ... 1 more like these 2 lines
              int32_t off = lead + 176;
              float data = glb_m1_run3[1];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 7);
              float p = p + (data * bc);
              ir1[0] = p;
              ... 1 more like these 3 lines
              float data = glb_m1[(lead + 176)];
              float p = p + (data * bc);
              ir1[1] = p;
              ... 1 more like these 2 lines
              float data = r0[2];
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 0);
              ... 1 more like these 2 lines
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 1);
              float p = (data * bc ... 2 terms);
              ... 5 more like these 2 lines
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 4);
              float p = p + (data * bc);
              ... 3 more like these 2 lines
              ... 2 more like it
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 6);
              float p = p + (data * bc);
              ... 1 more like these 2 lines
              float p = p + (data * bc);
              ir1[8] = p;
              ... 1 more like these 2 lines
              float bc = sycl::group_broadcast(item.get_sub_group(), data, 7);
              float p = p + (data * bc);
              ir1[6] = p;
              ... 1 more like these 3 lines
              ... 2 more like it
              // r1 = ir1
              // glb_m0 = store{r>g}(r1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 2; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 6; ++i1) {
                  float data = ir1[(i0 + (i1 * 3))];
                  glb_m0[(lead + (i1 * 40))] = data;
                }
              }
              #pragma unroll
              for (int32_t i1 = 0; i1 < 6; ++i1) {
                float data = ir1[((i1 * 3) + 2)];
                int32_t a = lead + (i1 * 40);
                tensorforge::pin(data);
                if (g) {
                  glb_m0[a] = data;
                }
              }
              sycl::group_barrier(item.get_sub_group());
            }
          }
        }
      });
    }
  });
}

// A product over a part of its operands, two in a sub-group
// tc_window_past_block for acpp pvc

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
    sycl::accessor<float, 1, sycl::access::mode::read_write, sycl::access::target::local> totalShrMem (16, cgh); {
      cgh.parallel_for(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item)  {
        using namespace tensorforge::literals;
        // options: default
        // launch: 8 lanes x 2 per block = block 8x2x1, 64 B shared, occupancy grid
        // operands:
        //   m0 8×9(8×9) {0..8}×{0..9} strided
        //   m1 8×16(8×4) {0..8}×{9..13} none
        //   m2 16×9(4×9) {9..13}×{0..9} strided
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          float* localShrMem0 = &totalShrMem[8 * item.get_local_id(1) + 0];
          const float *const __restrict__ glb_m1 = &m1[0];
          size_t batchIdLane0 = item.get_local_id(1) % 2;
          size_t batchIdGroup0First = ((item.get_local_id(1) - item.get_local_id(1) % 2) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2)) < numElements0) ? (item.get_local_id(1) - item.get_local_id(1) % 2) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2)) : 0u;
          int32_t lead = item.get_local_id(2) % 8;
          bool g = (lead >= 1) && (lead < 5);
          int32_t a = (lead + 8_i32) - 9;
          int32_t a = lead + 8;
          ... 2 more like it
          float r0[9]{};
          size_t row = batchIdGroup0First + batchIdLane0;
          const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
          const float *const __restrict__ peel_glb_m2 = &m2[(peel_batchIdActive0 ? row : batchIdGroup0First) * 36 + 0 + m2_extraOffset];
          // r0 = load{g>r}(peel_glb_m2);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 9; ++i1) {
            float data_pre = peel_glb_m2[g ? ((a + (i1 * 4))) : (0)];
            float data = g ? (data_pre) : (0.0f);
            if (g) {
              r0[i1] = data;
            }
          }
          for (size_t batchIdGroup0 = (item.get_local_id(1) - item.get_local_id(1) % 2) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2)); batchIdGroup0 < numElements0; batchIdGroup0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t groupNextAhead = batchIdGroup0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
            size_t row = groupNext + batchIdLane0;
            const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
            const float *const __restrict__ wrap_glb_m2 = &m2[(wrap_batchIdActive0 ? row : groupNext) * 36 + 0 + m2_extraOffset];
            size_t row = batchIdGroup0 + batchIdLane0;
            const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
            size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            float *const __restrict__ glb_m0 = &m0[batchId0 * 72 + 0 + m0_extraOffset];
            float r1[9]{};
            // ir1 = +(glb_m1 * r0)
            // [(0, 8), (0, 9)] [(9, 13)]
            float ir1[9]{};
            float data = glb_m1[lead];
            float data = r0[0];
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (1));
            float p = data * bc;
            ... 7 more like these 3 lines
            float data = r0[8];
            // r0 = load{g>r}(wrap_glb_m2);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data_pre = wrap_glb_m2[g ? ((a + (i1 * 4))) : (0)];
              float data = g ? (data_pre) : (0.0f);
              if (g) {
                r0[i1] = data;
              }
            }
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (1));
            float data = glb_m1[a];
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (2));
            ... 8 more like it
            float data = glb_m1[a];
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (3));
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (3));
            float p = (p + (data * bc)) + (data * bc);
            ... 6 more like these 2 lines
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (3));
            float p = (data * bc ... 3 terms);
            float data = glb_m1[a];
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (4));
            ir1[0] = (((p + (data * bc)) + (data * bc)) + (data * bc));
            float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 8) * 8 + (4));
            ir1[1] = (p + (data * bc));
            ... 7 more like these 2 lines
            // r1 = ir1
            // glb_m0 = store{r>g}(r1);
            #pragma unroll
            for (int32_t i0 = 0; i0 < 1; ++i0) {
              #pragma unroll
              for (int32_t i1 = 0; i1 < 9; ++i1) {
                float data = ir1[i1];
                if (batchIdActive0) {
                  glb_m0[((lead + (i0 * 8)) + (i1 * 8))] = data;
                }
              }
            }
            item.barrier();
          }
        }
      });
    }
  });
}

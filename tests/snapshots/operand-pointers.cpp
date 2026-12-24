// Operands behind a pointer for each element
// gemm_addressing_ptr_based for acpp pvc

inline void kernel_kernel(
    sycl::queue *stream,
    sycl::range<3> group_count,
    sycl::range<3> group_size,
    float ** m0,
    size_t m0_extraOffset,
    const float ** m1,
    size_t m1_extraOffset,
    const float ** m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    sycl::accessor<float, 1, sycl::access::mode::read_write, sycl::access::target::local> totalShrMem (256, cgh); {
      cgh.parallel_for(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item)  {
        using namespace tensorforge::literals;
        // options: default
        // launch: 16 lanes x 16 per block = block 16x16x1, 1024 B shared, occupancy grid
        // operands:
        //   m0 16×16(16×16) {0..16}×{0..16} pointer_based
        //   m1 16×16(16×16) {0..16}×{0..16} pointer_based
        //   m2 16×16(16×16) {0..16}×{0..16} pointer_based
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          float* localShrMem0 = &totalShrMem[16 * item.get_local_id(1) + 0];
          size_t batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          float r0[16]{};
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
          size_t flagSecondAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
          const bool allowed_peel = static_cast<bool>(flagWordFirst);
          const float *const __restrict__ peel_glb_m1 = &m1[batchId1][0 + m1_extraOffset];
          int32_t lead = item.get_local_id(2) % 16;
          // r0 = load{g>r}(peel_glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data_pre = peel_glb_m1[allowed_peel ? ((lead + (i1 * 16))) : (0)];
              float data = allowed_peel ? (data_pre) : (0.0f);
              r0[(i0 + i1)] = data;
            }
          }
          uint32_t flagWord = flagWordFirst;
          uint32_t flagWordNext = flagWordSecond;
          for (size_t batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); batchId0 < numElements0; batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            const float *const __restrict__ wrap_glb_m1 = &m1[batchId1][0 + m1_extraOffset];
            size_t flagAheadAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
            const bool allowed = static_cast<bool>(flagWord);
            const bool allowed_next = static_cast<bool>(flagWordNext);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[batchId0][0 + m0_extraOffset];
              const float *const __restrict__ glb_m2 = &m2[batchId0][0 + m2_extraOffset];
              float r1[16]{};
              // r1 = load{g>r}(glb_m2);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  float data = glb_m2[(lead + (i1 * 16))];
                  r1[(i0 + i1)] = data;
                }
              }
              float r2[16]{};
              // ir2 = +(r0 * r1)
              // [(0, 16), (0, 16)] [(0, 16)]
              float ir2[16]{};
              float data = r0[0];
              float data = r1[0];
              float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 16) * 16 + (0));
              ... 15 more like these 2 lines
              float data = r0[1];
              float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 16) * 16 + (1));
              ... 15 more like it
              ... 12 more like these 3 lines
              float data = r0[14];
              float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 16) * 16 + (14));
              float p = (data * bc ... 15 terms);
              ... 15 more like these 2 lines
              float data = r0[15];
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  float data_pre = wrap_glb_m1[allowed_next ? ((lead + (i1 * 16))) : (0)];
                  float data = allowed_next ? (data_pre) : (0.0f);
                  r0[(i0 + i1)] = data;
                }
              }
              float bc = sycl::select_from_group(item.get_sub_group(), data, (item.get_sub_group().get_local_linear_id() / 16) * 16 + (15));
              ir2[0] = (p + (data * bc));
              ... 15 more like these 2 lines
              // r2 = ir2
              // glb_m0 = store{r>g}(r2);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  float data = ir2[i1];
                  glb_m0[(lead + (i1 * 16))] = data;
                }
              }
              sycl::group_barrier(item.get_sub_group());
            }
            else {
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  float data_pre = wrap_glb_m1[allowed_next ? ((lead + (i1 * 16))) : (0)];
                  float data = allowed_next ? (data_pre) : (0.0f);
                  r0[(i0 + i1)] = data;
                }
              }
            }
            flagWord = flagWordNext;
            flagWordNext = flagWordAhead;
          }
        }
      });
    }
  });
}

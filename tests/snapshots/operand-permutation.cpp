// A permutation: no arithmetic is left
// structured_right_permutation for acpp pvc

inline void kernel_kernel(
    sycl::queue *stream,
    sycl::range<3> group_count,
    sycl::range<3> group_size,
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    size_t m1_extraOffset,
    size_t numElements0,
    unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    sycl::accessor<float, 1, sycl::access::mode::read_write, sycl::access::target::local> totalShrMem (0, cgh); {
      cgh.parallel_for(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item)  {
        using namespace tensorforge::literals;
        // options: default
        // launch: 32 lanes (24 active) x 1 per block = block 32x1x1, 0 B shared, occupancy grid
        // operands:
        //   m0 24×16(24×16) {0..24}×{0..16} strided
        //   m1 24×16(24×16) {0..24}×{0..16} strided
        //   m2 16×16(16×16) {0..16}×{0..16} none
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          size_t batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          float r0[16]{};
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
          size_t flagSecondAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
          const float *const __restrict__ peel_glb_m1 = &m1[batchId1 * 384 + 0 + m1_extraOffset];
          int32_t lead = item.get_local_id(2) % 32;
          bool g = lead < 24;
          // r0 = load{g>r}(peel_glb_m1);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data_pre = peel_glb_m1[g ? ((lead + (i1 * 24))) : (0)];
            float data = g ? (data_pre) : (0.0f);
            r0[i1] = data;
          }
          uint32_t flagWord = flagWordFirst;
          uint32_t flagWordNext = flagWordSecond;
          for (size_t batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); batchId0 < numElements0; batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            const float *const __restrict__ wrap_glb_m1 = &m1[batchId1 * 384 + 0 + m1_extraOffset];
            size_t flagAheadAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
            const bool allowed = static_cast<bool>(flagWord);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[batchId0 * 384 + 0 + m0_extraOffset];
              float r1[16]{};
              // ir1 = +(r0 * glb_m2)
              // [(0, 24), (0, 16)] [(0, 16)]
              float ir1[16]{};
              float data = r0[0];
              ir1[14] = data;
              ... 14 more like these 2 lines
              float data = r0[15];
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t i1 = 0; i1 < 16; ++i1) {
                float data_pre = wrap_glb_m1[g ? ((lead + (i1 * 24))) : (0)];
                float data = g ? (data_pre) : (0.0f);
                r0[i1] = data;
              }
              ir1[10] = data;
              // r1 = ir1
              // glb_m0 = store{r>g}(r1);
              #pragma unroll
              for (int32_t i1 = 0; i1 < 16; ++i1) {
                float data = ir1[i1];
                if (g) {
                  glb_m0[(lead + (i1 * 24))] = data;
                }
              }
              item.barrier();
            }
            else {
              // r0 = load{g>r}(wrap_glb_m1);
              #pragma unroll
              for (int32_t i1 = 0; i1 < 16; ++i1) {
                float data_pre = wrap_glb_m1[g ? ((lead + (i1 * 24))) : (0)];
                float data = g ? (data_pre) : (0.0f);
                r0[i1] = data;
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

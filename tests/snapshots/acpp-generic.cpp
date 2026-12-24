// A product for a device not known yet
// gemm_square_16 for acpp generic

inline void kernel_kernel(
    sycl::queue *stream,
    sycl::range<3> group_count,
    sycl::range<3> group_size,
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    size_t m1_extraOffset,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    sycl::accessor<float, 1, sycl::access::mode::read_write, sycl::access::target::local> totalShrMem (8192, cgh); {
      cgh.parallel_for(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item)  {
        using namespace tensorforge::literals;
        // options: default
        // launch: 1 lanes (16 active) x 32 per block = block 1x32x1, 32768 B shared, occupancy grid
        // operands:
        //   m0 16×16(16×16) {0..16}×{0..16} strided
        //   m1 16×16(16×16) {0..16}×{0..16} strided
        //   m2 16×16(16×16) {0..16}×{0..16} strided
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          float* localShrMem0 = &totalShrMem[256 * item.get_local_id(1) + 0];
          size_t batchId1 = ((item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) < numElements0) ? (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))) : 0u;
          float * __restrict__ s0 = &localShrMem0[0];
          const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
          size_t flagSecondAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
          const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
          const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
          // s0 = load{g>s}(peel_glb_m2[0, 1])
          #pragma unroll
          for (int32_t i = 0; i < 256; ++i) {
            int32_t a = item.get_local_id(2) + i;
            float ld = peel_glb_m2[a];
            s0[a] = ld;
          }
          uint32_t flagWord = flagWordFirst;
          uint32_t flagWordNext = flagWordSecond;
          for (size_t batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); batchId0 < numElements0; batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 256 + 0 + m2_extraOffset];
            size_t flagAheadAhead = batchId1 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
            const bool allowed = static_cast<bool>(flagWord);
            sycl::group_barrier(item.get_sub_group());
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[batchId0 * 256 + 0 + m0_extraOffset];
              const float *const __restrict__ glb_m1 = &m1[batchId0 * 256 + 0 + m1_extraOffset];
              float r0[256]{};
              // ir0 = +(glb_m1 * s0)
              // [(0, 16), (0, 16)] [(0, 16)]
              float ir0[256]{};
              #pragma unroll 1
              for (int32_t k0 = 0; k0 < 16; ++k0) {
                int32_t a = k0 * 16;
                float data = glb_m1[a];
                float data = s0[k0];
                float data = ir0[0];
                ir0[0] = (data + (data * data));
                float data = s0[(k0 + 16)];
                ... 14 more like these 3 lines
                float data = ir0[240];
                ir0[240] = (data + (data * data));
                float data = glb_m1[(1 + a)];
                float data = ir0[1];
                ir0[1] = (data + (data * data));
                ... 15 more like these 2 lines
                ... 14 more like these 4 lines
              }
              // r0 = ir0
              // glb_m0 = store{r>g}(r0);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 16; ++i0) {
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  int32_t a = i1 * 16;
                  float data = ir0[(i0 + a)];
                  glb_m0[(i0 + a)] = data;
                }
              }
              sycl::group_barrier(item.get_sub_group());
            }
            // s0 = load{g>s}(wrap_glb_m2[0, 1])
            #pragma unroll
            for (int32_t i = 0; i < 256; ++i) {
              int32_t a = item.get_local_id(2) + i;
              float ld = wrap_glb_m2[a];
              s0[a] = ld;
            }
            flagWord = flagWordNext;
            flagWordNext = flagWordAhead;
          }
        }
      });
    }
  });
}

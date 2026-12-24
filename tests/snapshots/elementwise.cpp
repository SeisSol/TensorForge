// A function of each entry of a product
// mixed_ml_then_ew for cuda sm_86

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     const float * m0,
     size_t m0_extraOffset,
     const float * m1,
     size_t m1_extraOffset,
     float * m2,
     size_t m2_extraOffset,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 8 lanes x 16 per block = block 8x16x1, 4608 B shared, occupancy grid
    // operands:
    //   m0 8×8(8×8) {0..8}×{0..8} strided
    //   m1 8×8(8×8) {0..8}×{0..8} strided
    //   m2 8×8(8×8) {0..8}×{0..8} strided
    // operations:
    //   t0[i,j] = m0[i,k] × m1[k,j]
    //   C = abs(TMP)
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[72 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float * __restrict__ s0 = &localShrMem0[0];
      float r0[8]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m0 = &m0[batchId1 * 64 + 0 + m0_extraOffset];
      int32_t lead = threadIdx.x % 8;
      // r0 = load{g>r}(peel_glb_m0);
      #pragma unroll
      for (int32_t i0 = 0; i0 < 1; ++i0) {
        int32_t lead = lead + (i0 * 8);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 8; ++i1) {
          float data = __ldcg(&peel_glb_m0[(lead + (i1 * 8))]);
          r0[(i0 + i1)] = data;
        }
      }
      const float *const __restrict__ peel_glb_m1 = &m1[batchId1 * 64 + 0 + m1_extraOffset];
      // s0 = load{g>s}(peel_glb_m1[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        int32_t a = threadIdx.x + (i * 8);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m1[a], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m0 = &m0[batchId1 * 64 + 0 + m0_extraOffset];
        const float *const __restrict__ wrap_glb_m1 = &m1[batchId1 * 64 + 0 + m1_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m2 = &m2[batchId0 * 64 + 0 + m2_extraOffset];
          // wait(s0 = load{g>s}(glb_m1[0, 1]));
          __pipeline_wait_prior(0);
          float r1[8]{};
          // r1 = +(r0 * s0) + None
          // [(0, 8), (0, 8)] [(0, 8)]
          float data = r0[0];
          __syncwarp(0x000000ffu << (threadIdx.y % 4 * 8));
          float data = s0[0];
          ... 7 more like it
          float data = r0[1];
          ... 5 more like these 3 lines
          float data = s0[6];
          float p = (data * data ... 7 terms);
          ... 7 more like these 2 lines
          float data = r0[7];
          // r0 = load{g>r}(wrap_glb_m0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 8);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 8; ++i1) {
              float data = __ldcg(&wrap_glb_m0[(lead + (i1 * 8))]);
              r0[(i0 + i1)] = data;
            }
          }
          float data = s0[7];
          r1[0] = (p + (data * data));
          ... 7 more like these 2 lines
          // r1 = 0 past (0, 8)
          // s1 = store{r>s}(localShrMem0, r1);
          // glb_m2 = abs(s1)
          #pragma unroll
          for (int32_t k0 = 0; k0 < 1; ++k0) {
            int32_t lead = lead + (k0 * 8);
            #pragma unroll
            for (int32_t k1 = 0; k1 < 8; ++k1) {
              float data = r1[k1];
              glb_m2[(lead + (k1 * 8))] = (std::fabs(data));
            }
          }
          __syncwarp(0x000000ffu << (threadIdx.y % 4 * 8));
        }
        else {
          __pipeline_wait_prior(0);
          // r0 = load{g>r}(wrap_glb_m0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 8);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 8; ++i1) {
              float data = __ldcg(&wrap_glb_m0[(lead + (i1 * 8))]);
              r0[(i0 + i1)] = data;
            }
          }
        }
        // s0 = load{g>s}(wrap_glb_m1[0, 1])
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          int32_t a = threadIdx.x + (i * 8);
          __pipeline_memcpy_async(&s0[a], &wrap_glb_m1[a], 4);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

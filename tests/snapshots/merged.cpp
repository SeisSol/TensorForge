// Four products into one output, merged into a loop over tables
// elastic-linearck-o3-s gpu_localFluxAll for cuda sm_86, multi_element=off, merge_variants=True

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     const float *const * __restrict__ m0,
     size_t m0_extraOffset,
     const float *const * __restrict__ m1,
     size_t m1_extraOffset,
     const float * m2,
     float *const * __restrict__ m3,
     size_t m3_extraOffset,
     const float * m4,
     const float *const * __restrict__ m5,
     size_t m5_extraOffset,
     const float * m6,
     const float * m7,
     const float *const * __restrict__ m8,
     size_t m8_extraOffset,
     const float * m9,
     const float * m10,
     const float *const * __restrict__ m11,
     size_t m11_extraOffset,
     const float * m12,
     const float * m13,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: merge_variants=1
    // launch: 16 lanes (10 active) x 8 per block = block 16x8x1, 6656 B shared, occupancy grid
    // operands:
    //   v0 9×9(9×9) {0..9}×{0..9} pointer_based
    //   v1 16×10(16×10) {0..16}×{0..10} none
    //   v2 16×6(16×6) {0..16}×{0..6} none
    //   m0 16×9(16×9) {0..16}×{0..9} pointer_based
    //   m1 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m2 16×10(16×10) {0..16}×{0..10} none
    //   m3 16×9(16×9) {0..16}×{0..9} pointer_based
    //   m4 16×6(16×6) {0..16}×{0..6} none
    //   m5 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m6 16×10(16×10) {0..16}×{0..10} none
    //   m7 16×6(16×6) {0..16}×{0..6} none
    //   m8 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m9 16×10(16×10) {0..16}×{0..10} none
    //   m10 16×6(16×6) {0..16}×{0..6} none
    //   m11 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m12 16×10(16×10) {0..16}×{0..10} none
    //   m13 16×6(16×6) {0..16}×{0..6} none
    // operations:
    //   for 4 iterations (any order):
    //     t0[i,j]@{0..10}×{0..9} = m0[i,k]@{0..10}×{0..9} × v0[k,j]
    //     t1[i,j]@{0..6}×{0..9} = v1[i,k]@{0..6}×{0..10} × t0[k,j]@{0..10}×{0..9}
    //     m3[i,j]@{0..10}×{0..9} += v2[i,k]@{0..10}×{0..6} × t1[k,j]@{0..6}×{0..9}
    //     v0 ∈ {m1, m5, m8, m11}
    //     v1 ∈ {m2, m6, m9, m12}
    //     v2 ∈ {m4, m7, m10, m13}
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[208 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m2 = &m2[0];
      const float *const __restrict__ glb_m4 = &m4[0];
      const float *const __restrict__ glb_m6 = &m6[0];
      const float *const __restrict__ glb_m7 = &m7[0];
      const float *const __restrict__ glb_m9 = &m9[0];
      const float *const __restrict__ glb_m10 = &m10[0];
      const float *const __restrict__ glb_m12 = &m12[0];
      const float *const __restrict__ glb_m13 = &m13[0];
      float r0[9]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const bool allowed_peel = static_cast<bool>(flagWordFirst);
      const float *const __restrict__ peel_glb_m0 = &m0[batchId1][0 + m0_extraOffset];
      int32_t lead = threadIdx.x % 16;
      bool g = lead < 10;
      // r0 = load{g>r}(peel_glb_m0);
      if (g) {
        #pragma unroll
        for (int32_t i1 = 0; i1 < 9; ++i1) {
          float data = allowed_peel ? (__ldcg(&peel_glb_m0[(lead + (i1 * 16))])) : (0.0f);
          r0[i1] = data;
        }
      }
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m0 = &m0[batchId1][0 + m0_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        const bool allowed_next = static_cast<bool>(flagWordNext);
        if (allowed) {
          const float *const __restrict__ glb_m1 = &m1[batchId0][0 + m1_extraOffset];
          float *const __restrict__ glb_m3 = &m3[batchId0][0 + m3_extraOffset];
          const float *const __restrict__ glb_m5 = &m5[batchId0][0 + m5_extraOffset];
          const float *const __restrict__ glb_m8 = &m8[batchId0][0 + m8_extraOffset];
          const float *const __restrict__ glb_m11 = &m11[batchId0][0 + m11_extraOffset];
          float * __restrict__ s0 = &localShrMem0[0];
          float * __restrict__ s1 = &localShrMem0[96];
          float * __restrict__ s2 = &localShrMem0[96];
          bool g = threadIdx.x < 1;
          int32_t a = lead + 16;
          ... 8 more like it
          bool g = lead < 6;
          float r1[9]{};
          // r1 = load{g>r}(glb_m3);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = glb_m3[(lead + (i1 * 16))];
              r1[i1] = data;
            }
          }
          const float *const peel_v0Table = (0 == 0) ? glb_m1 : (0 == 1) ? glb_m5 : (0 == 2) ? glb_m8 : glb_m11;
          const float *const __restrict__ peel_glb_v0 = peel_v0Table;
          // s0 = load{g>s}(peel_glb_v0[0, 1])
          #pragma unroll
          for (int32_t i = 0; i < 5; ++i) {
            int32_t a = threadIdx.x + (i * 16);
            __pipeline_memcpy_async(&s0[a], &peel_glb_v0[a], 4);
          }
          if (g) {
            __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 80], &peel_glb_v0[0 + 0 + 1 * threadIdx.x + 80], 4);
          }
          __pipeline_commit();
          for (int32_t batchIdv6 = 0; batchIdv6 < 4; ++batchIdv6) {
            int32_t tripAhead = batchIdv6 + 1;
            int32_t trip = (tripAhead < 4) ? tripAhead : batchIdv6;
            const float *const wrap_v0Table = (trip == 0) ? glb_m1 : (trip == 1) ? glb_m5 : (trip == 2) ? glb_m8 : glb_m11;
            const float *const __restrict__ wrap_glb_v0 = wrap_v0Table;
            const float *const v1Table = (batchIdv6 == 0) ? glb_m2 : (batchIdv6 == 1) ? glb_m6 : (batchIdv6 == 2) ? glb_m9 : glb_m12;
            const float *const v2Table = (batchIdv6 == 0) ? glb_m4 : (batchIdv6 == 1) ? glb_m7 : (batchIdv6 == 2) ? glb_m10 : glb_m13;
            const float *const __restrict__ glb_v1 = v1Table;
            const float *const __restrict__ glb_v2 = v2Table;
            // wait(s0 = load{g>s}(glb_v0[0, 1]));
            __pipeline_wait_prior(0);
            float r2[9]{};
            // r2 = +(r0 * s0) + None
            // [(0, 10), (0, 9)] [(0, 9)]
            float data = r0[0];
            __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
            float data = s0[0];
            ... 8 more like it
            float data = r0[1];
            ... 6 more like these 3 lines
            float data = s0[7];
            float data = s0[16];
            float p = (data * data ... 8 terms);
            ... 7 more like these 2 lines
            float data = r0[8];
            float data = s0[8];
            r2[0] = (data * data ... 9 terms);
            float data = s0[17];
            r2[1] = (p + (data * data));
            ... 7 more like these 2 lines
            // r2 = 0 past (0, 10)
            // s1 = store{r>s}(localShrMem0, r2);
            if (g) {
              #pragma unroll
              for (int32_t i1 = 0; i1 < 9; ++i1) {
                float data = r2[i1];
                s1[(lead + (i1 * 10))] = data;
              }
            }
            float r3[9]{};
            // r3 = +(glb_v1 * s1) + None
            // [(0, 6), (0, 9)] [(0, 10)]
            float data = glb_v1[lead];
            __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
            float data = s1[0];
            ... 8 more like it
            float data = glb_v1[a];
            ... 4 more like these 3 lines
            float data = s1[5];
            ... 5 more like it
            float p = (data * data ... 6 terms);
            float data = s1[65];
            ... 2 more like these 2 lines
            float p = (data * data ... 6 terms);
            float data = glb_v1[a];
            float data = s1[6];
            float p = (data * data ... 7 terms);
            ... 4 more like these 2 lines
            float data = s1[56];
            float p = data * data;
            // s0 = load{g>s}(wrap_glb_v0[0, 1])
            #pragma unroll
            for (int32_t i = 0; i < 5; ++i) {
              int32_t a = threadIdx.x + (i * 16);
              __pipeline_memcpy_async(&s0[a], &wrap_glb_v0[a], 4);
            }
            if (g) {
              __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 80], &wrap_glb_v0[0 + 0 + 1 * threadIdx.x + 80], 4);
            }
            __pipeline_commit();
            float data = s1[66];
            ... 2 more like it
            float data = glb_v1[a];
            ... 1 more like these 3 lines
            float data = s1[8];
            float data = s1[18];
            float p = (p + (data * data)) + (data * data);
            ... 3 more like these 2 lines
            float data = s1[58];
            float p = ((p + p) + (data * data)) + (data * data);
            float data = s1[68];
            float p = ((p + (data * data)) + (data * data)) + (data * data);
            ... 2 more like these 2 lines
            float data = glb_v1[a];
            float data = s1[9];
            r3[0] = (((p + (data * data)) + (data * data)) + (data * data));
            float data = s1[19];
            r3[1] = (p + (data * data));
            ... 7 more like these 2 lines
            // r3 = 0 past (0, 6)
            // s2 = store{r>s}(localShrMem0, r3);
            __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
            if (g) {
              #pragma unroll
              for (int32_t i1 = 0; i1 < 9; ++i1) {
                float data = r3[i1];
                s2[(lead + (i1 * 6))] = data;
              }
            }
            // ir4 = +(glb_v2 * s2)
            // [(0, 10), (0, 9)] [(0, 6)]
            float ir4[9]{};
            float data = glb_v2[lead];
            __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
            float data = s2[0];
            ... 8 more like it
            float data = glb_v2[a];
            ... 3 more like these 3 lines
            float data = s2[4];
            float data = s2[10];
            float p = (data * data ... 5 terms);
            ... 7 more like these 2 lines
            float data = glb_v2[a];
            float data = s2[5];
            ir4[0] = (data * data ... 6 terms);
            float data = s2[11];
            ir4[1] = (p + (data * data));
            ... 7 more like these 2 lines
            // r4 = ir4 + r1
            if (g) {
              #pragma unroll
              for (int32_t n1 = 0; n1 < 9; ++n1) {
                float data = ir4[n1];
                float data = r1[n1];
                r1[n1] = (data + data);
              }
            }
            // glb_m3 = store{r>g}(r4);
          }
          // r0 = load{g>r}(wrap_glb_m0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = allowed_next ? (__ldcg(&wrap_glb_m0[(lead + (i1 * 16))])) : (0.0f);
              r0[i1] = data;
            }
          }
          __pipeline_wait_prior(0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = r1[i1];
              glb_m3[(lead + (i1 * 16))] = data;
            }
          }
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        }
        else {
          // r0 = load{g>r}(wrap_glb_m0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = allowed_next ? (__ldcg(&wrap_glb_m0[(lead + (i1 * 16))])) : (0.0f);
              r0[i1] = data;
            }
          }
        }
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
    }
  }
}

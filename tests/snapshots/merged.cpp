// Four products into one output, merged into a loop over tables
// stacked_merged_chain_f64 for cuda sm_86

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     const double *const * __restrict__ m0,
     size_t m0_extraOffset,
     const double *const * __restrict__ m1,
     size_t m1_extraOffset,
     double *const * __restrict__ m2,
     size_t m2_extraOffset,
     const double * m3,
     const double *const * __restrict__ m4,
     size_t m4_extraOffset,
     const double * m5,
     const double *const * __restrict__ m6,
     size_t m6_extraOffset,
     const double * m7,
     const double *const * __restrict__ m8,
     size_t m8_extraOffset,
     const double * m9,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: amd_matrix_k4=1,lanes_per_mult=16,merge_variants=1,mma_d_layout=1,mma_d_layout_loops=1
    // launch: 16 lanes (20 active) x 8 per block = block 16x8x1, 13312 B shared, occupancy grid
    // operands:
    //   v0 9×9(9×9) {0..9}×{0..9} pointer_based
    //   v1 20×10(20×10) {0..20}×{0..10} none
    //   m0 20×9(20×9) {0..20}×{0..9} pointer_based
    //   m1 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m2 20×9(20×9) {0..20}×{0..9} pointer_based
    //   m3 20×10(20×10) {0..20}×{0..10} none ordered
    //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m5 20×10(20×10) {0..20}×{0..10} none ordered
    //   m6 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m7 20×10(20×10) {0..20}×{0..10} none ordered
    //   m8 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m9 20×10(20×10) {0..20}×{0..10} none ordered
    // operations:
    //   for 4 iterations (any order):
    //     t0[i,j] = m0[i,k]@{0..10}×{0..9} × v0[k,j]
    //     m2[i,j] += v1[i,k] × t0[k,j]
    //     v0 ∈ {m1, m4, m6, m8}
    //     v1 ∈ {m3, m5, m7, m9}
    {
      auto* totalShrMem = reinterpret_cast<double*>(totalShrMemPtr);
      double* localShrMem0 = &totalShrMem[208 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const double *const __restrict__ glb_m3 = &m3[0];
      const double *const __restrict__ glb_m5 = &m5[0];
      const double *const __restrict__ glb_m7 = &m7[0];
      const double *const __restrict__ glb_m9 = &m9[0];
      double r0[9]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const bool allowed_peel = static_cast<bool>(flagWordFirst);
      const double *const __restrict__ peel_glb_m0 = &m0[batchId1][0 + m0_extraOffset];
      int32_t lead = threadIdx.x % 16;
      bool g = lead < 10;
      // r0 = load{g>r}(peel_glb_m0);
      if (g) {
        #pragma unroll
        for (int32_t i1 = 0; i1 < 9; ++i1) {
          double data = allowed_peel ? (__ldcg(&peel_glb_m0[(lead + (i1 * 20))])) : (0.0);
          r0[i1] = data;
        }
      }
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const double *const __restrict__ wrap_glb_m0 = &m0[batchId1][0 + m0_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        const bool allowed_next = static_cast<bool>(flagWordNext);
        if (allowed) {
          const double *const __restrict__ glb_m1 = &m1[batchId0][0 + m1_extraOffset];
          double *const __restrict__ glb_m2 = &m2[batchId0][0 + m2_extraOffset];
          const double *const __restrict__ glb_m4 = &m4[batchId0][0 + m4_extraOffset];
          const double *const __restrict__ glb_m6 = &m6[batchId0][0 + m6_extraOffset];
          const double *const __restrict__ glb_m8 = &m8[batchId0][0 + m8_extraOffset];
          double * __restrict__ s0 = &localShrMem0[0];
          double * __restrict__ s1 = &localShrMem0[96];
          bool g = threadIdx.x < 1;
          int32_t lead = lead + 16_i32;
          bool g = lead < 4;
          int32_t a = lead * 2;
          int32_t a = 32 + a;
          ... 8 more like it
          double r1[18]{};
          // r1 = load{g>r}(glb_m2);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              double data = glb_m2[(lead + (i1 * 20))];
              r1[(i0 + (i1 * 2))] = data;
            }
          }
          #pragma unroll
          for (int32_t i1 = 0; i1 < 9; ++i1) {
            double data = g ? (glb_m2[(lead + (i1 * 20))]) : (0.0);
            r1[(1 + (i1 * 2))] = data;
          }
          const double *const peel_v0Table = (0 == 0) ? glb_m1 : (0 == 1) ? glb_m4 : (0 == 2) ? glb_m6 : glb_m8;
          const double *const __restrict__ peel_glb_v0 = peel_v0Table;
          // s0 = load{g>s}(peel_glb_v0[0, 1])
          #pragma unroll
          for (int32_t i = 0; i < 5; ++i) {
            int32_t a = threadIdx.x + (i * 16);
            __pipeline_memcpy_async(&s0[a], &peel_glb_v0[a], 8);
          }
          if (g) {
            __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 80], &peel_glb_v0[0 + 0 + 1 * threadIdx.x + 80], 8);
          }
          __pipeline_commit();
          for (int32_t batchIdv6 = 0; batchIdv6 < 4; ++batchIdv6) {
            int32_t tripAhead = batchIdv6 + 1;
            int32_t trip = (tripAhead < 4) ? tripAhead : batchIdv6;
            const double *const wrap_v0Table = (trip == 0) ? glb_m1 : (trip == 1) ? glb_m4 : (trip == 2) ? glb_m6 : glb_m8;
            const double *const __restrict__ wrap_glb_v0 = wrap_v0Table;
            const double *const v1Table = (batchIdv6 == 0) ? glb_m3 : (batchIdv6 == 1) ? glb_m5 : (batchIdv6 == 2) ? glb_m7 : glb_m9;
            const double *const __restrict__ glb_v1 = v1Table;
            // wait(s0 = load{g>s}(glb_v0[0, 1]));
            __pipeline_wait_prior(0);
            double r2[9]{};
            // r2 = +(r0 * s0) + None
            // [(0, 10), (0, 9)] [(0, 9)]
            double data = r0[0];
            __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
            double data = s0[0];
            ... 8 more like it
            double data = r0[1];
            ... 6 more like these 3 lines
            double data = s0[7];
            double data = s0[16];
            double p = (data * data ... 8 terms);
            ... 7 more like these 2 lines
            double data = r0[8];
            double data = s0[8];
            r2[0] = (data * data ... 9 terms);
            double data = s0[17];
            r2[1] = (p + (data * data));
            ... 7 more like these 2 lines
            // r2 = 0 past (0, 10)
            // s1 = store{r>s}(localShrMem0, r2);
            if (g) {
              #pragma unroll
              for (int32_t i1 = 0; i1 < 9; ++i1) {
                double data = r2[i1];
                s1[(lead + (i1 * 10))] = data;
              }
            }
            // ir3 = +(glb_v1 * s1)
            // [(0, 20), (0, 9)] [(0, 10)]
            double ir3[18]{};
            tensorforge::VectorT<double, 2> data = *(tensorforge::VectorT<double, 2>*)&glb_v1[a];
            double p = data[0];
            __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
            double data = s1[0];
            ... 8 more like it
            double p = data[1];
            tensorforge::VectorT<double, 2> data = *(tensorforge::VectorT<double, 2>*)&glb_v1[a];
            double p = data[0];
            ... 3 more like these 5 lines
            double data = s1[4];
            ... 4 more like it
            double p = (p * data ... 5 terms);
            double data = s1[54];
            ... 3 more like these 2 lines
            double p = (p * data ... 5 terms);
            double p = data[1];
            double p = (p * data ... 5 terms);
            ... 8 more like it
            tensorforge::VectorT<double, 2> data = *(tensorforge::VectorT<double, 2>*)&glb_v1[a];
            double p = data[0];
            double data = s1[5];
            double p = (p * data ... 6 terms);
            ... 3 more like these 2 lines
            double data = s1[45];
            double p = p * data;
            // s0 = load{g>s}(wrap_glb_v0[0, 1])
            #pragma unroll
            for (int32_t i = 0; i < 5; ++i) {
              int32_t a = threadIdx.x + (i * 16);
              __pipeline_memcpy_async(&s0[a], &wrap_glb_v0[a], 8);
            }
            if (g) {
              __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 80], &wrap_glb_v0[0 + 0 + 1 * threadIdx.x + 80], 8);
            }
            __pipeline_commit();
            double data = s1[55];
            ... 3 more like it
            double p = data[1];
            tensorforge::VectorT<double, 2> data = *(tensorforge::VectorT<double, 2>*)&glb_v1[a];
            double p = data[0];
            ... 2 more like these 5 lines
            double data = s1[8];
            double data = s1[18];
            double p = ((p + (p * data)) + (p * data)) + (p * data);
            ... 2 more like these 2 lines
            double data = s1[48];
            double p = (((p + p) + (p * data)) + (p * data)) + (p * data);
            double data = s1[58];
            double p = (((p + (p * data)) + (p * data)) + (p * data)) + (p * data);
            ... 3 more like these 2 lines
            double p = data[1];
            double p = (((p + (p * data)) + (p * data)) + (p * data)) + (p * data);
            ... 8 more like it
            tensorforge::VectorT<double, 2> data = *(tensorforge::VectorT<double, 2>*)&glb_v1[a];
            double p = data[0];
            double data = s1[9];
            ir3[0] = ((((p + (p * data)) + (p * data)) + (p * data)) + (p * data));
            double data = s1[19];
            ir3[2] = (p + (p * data));
            ... 7 more like these 2 lines
            double p = data[1];
            ir3[1] = (p + (p * data));
            ... 8 more like it
            // r3 = ir3 + r1
            #pragma unroll
            for (int32_t n0 = 0; n0 < 1; ++n0) {
              #pragma unroll
              for (int32_t n1 = 0; n1 < 9; ++n1) {
                int32_t a = n0 + (n1 * 2);
                double data = ir3[a];
                double data = r1[a];
                r1[a] = (data + data);
              }
            }
            if (g) {
              #pragma unroll
              for (int32_t n1 = 0; n1 < 9; ++n1) {
                int32_t a = 1 + (n1 * 2);
                double data = ir3[a];
                double data = r1[a];
                r1[a] = (data + data);
              }
            }
            // glb_m2 = store{r>g}(r3);
          }
          // r0 = load{g>r}(wrap_glb_m0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              double data = allowed_next ? (__ldcg(&wrap_glb_m0[(lead + (i1 * 20))])) : (0.0);
              r0[i1] = data;
            }
          }
          __pipeline_wait_prior(0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              double data = r1[(i0 + (i1 * 2))];
              glb_m2[(lead + (i1 * 20))] = data;
            }
          }
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              double data = r1[(1 + (i1 * 2))];
              glb_m2[(lead + (i1 * 20))] = data;
            }
          }
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        }
        else {
          // r0 = load{g>r}(wrap_glb_m0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              double data = allowed_next ? (__ldcg(&wrap_glb_m0[(lead + (i1 * 20))])) : (0.0);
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

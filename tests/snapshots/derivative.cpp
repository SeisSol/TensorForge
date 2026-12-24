// SeisSol's time derivative: every product is read by the next
// acoustic-linearck-o2-s gpu_derivative for cuda sm_86

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     float *const * __restrict__ m0,
     size_t m0_extraOffset,
     const float *const * __restrict__ m1,
     size_t m1_extraOffset,
     const float m2,
     float *const * __restrict__ m3,
     size_t m3_extraOffset,
     const float *const * __restrict__ m4,
     size_t m4_extraOffset,
     float *const * __restrict__ m5,
     size_t m5_extraOffset,
     const float * m6,
     const float *const * __restrict__ m7,
     size_t m7_extraOffset,
     const float * m8,
     const float *const * __restrict__ m9,
     size_t m9_extraOffset,
     const float * m10,
     const float m11,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 4 lanes x 32 per block = block 4x32x1, 12800 B shared, occupancy grid
    // operands:
    //   m0 16×4(16×4) {0..16}×{0..4} pointer_based
    //   m1 16×4(16×4) {0..16}×{0..4} pointer_based
    //   m2 ()  scalar
    //   m3 16×4(16×4) {0..16}×{0..4} pointer_based
    //   m4 4×4(4×4) {0..4}×{0..4} pointer_based
    //   m5 16×4(16×4) {0..16}×{0..4} pointer_based
    //   m6 16×4(16×1) {0..16}×{1..2} none ordered runs-packed
    //   m7 4×4(4×4) {0..4}×{0..4} pointer_based
    //   m8 16×4(16×2) {0..16}×{1..3} none ordered runs-packed
    //   m9 4×4(4×4) {0..4}×{0..4} pointer_based
    //   m10 16×4(16×3) {0..16}×{1..4} none ordered runs-packed
    //   m11 ()  scalar
    // operations:
    //   m0[i,j]@{0..4}×{0..4} = m1[i,j]@{0..4}×{0..4} × m2[]
    //   m3[i,j]@{0..4}×{0..4} = m1[i,j]@{0..4}×{0..4}
    //   t0[i,j]@{1..2}×{0..4} = m1[i,k]@{1..2}×{0..4} × m4[k,j]
    //   m5[i,j]@{0..1}×{0..4} = m6[i,k]@{0..1}×{1..2} × t0[k,j]@{1..2}×{0..4}
    //   t1[i,j]@{1..3}×{0..4} = m1[i,k]@{1..3}×{0..4} × m7[k,j]
    //   m5[i,j]@{0..1}×{0..4} += m8[i,k]@{0..1}×{1..3} × t1[k,j]@{1..3}×{0..4}
    //   t2[i,j]@{1..4}×{0..4} = m1[i,k]@{1..4}×{0..4} × m9[k,j]
    //   m5[i,j]@{0..1}×{0..4} += m10[i,k]@{0..1}×{1..4} × t2[k,j]@{1..4}×{0..4}
    //   m0[i,j]@{0..4}×{0..4} += m5[i,j]@{0..1}×{0..4} × m11[]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[100 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float glb_m2 = m2;
      const float *const __restrict__ glb_m6 = &m6[0];
      const float *const __restrict__ glb_m8 = &m8[0];
      const float *const __restrict__ glb_m10 = &m10[0];
      float glb_m11 = m11;
      float * __restrict__ s0 = &localShrMem0[0];
      float * __restrict__ s1 = &localShrMem0[0];
      float * __restrict__ s2 = &localShrMem0[32];
      float * __restrict__ s3 = &localShrMem0[0];
      float * __restrict__ s4 = &localShrMem0[64];
      float * __restrict__ s5 = &localShrMem0[0];
      float r0[4]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const bool allowed_peel = static_cast<bool>(flagWordFirst);
      const float *const __restrict__ peel_glb_m1 = &m1[batchId1][0 + m1_extraOffset];
      int32_t lead = threadIdx.x % 4;
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t i0 = 0; i0 < 1; ++i0) {
        int32_t lead = lead + (i0 * 4);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 4; ++i1) {
          float data = allowed_peel ? (__ldcg(&peel_glb_m1[(lead + (i1 * 16))])) : (0.0f);
          r0[(i0 + i1)] = data;
        }
      }
      const float *const __restrict__ peel_glb_m4 = &m4[batchId1][0 + m4_extraOffset];
      // s0 = load{g>s}(peel_glb_m4[0, 1])
      if (allowed_peel) {
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &peel_glb_m4[0 + 0 + 1 * threadIdx.x + 0], 4);
      }
      ... 3 more like these 3 lines
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m1 = &m1[batchId1][0 + m1_extraOffset];
        const float *const __restrict__ wrap_glb_m4 = &m4[batchId1][0 + m4_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        const bool allowed_next = static_cast<bool>(flagWordNext);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0][0 + m0_extraOffset];
          float *const __restrict__ glb_m3 = &m3[batchId0][0 + m3_extraOffset];
          float *const __restrict__ glb_m5 = &m5[batchId0][0 + m5_extraOffset];
          const float *const __restrict__ glb_m7 = &m7[batchId0][0 + m7_extraOffset];
          const float *const __restrict__ glb_m9 = &m9[batchId0][0 + m9_extraOffset];
          float r1[4]{};
          // r1 = load{g>r}(glb_m1);
          float r2[4]{};
          // ir2 = +(r0)
          // [(0, 4), (0, 4)] []
          float ir2[4]{};
          float data = r0[0];
          ... 3 more like it
          // r2 = ir2 * glb_m2
          #pragma unroll
          for (int32_t n0 = 0; n0 < 1; ++n0) {
            #pragma unroll
            for (int32_t n1 = 0; n1 < 4; ++n1) {
              float data = r0[n1];
              r2[(n0 + n1)] = (data * glb_m2);
            }
          }
          // glb_m0 = store{r>g}(r2);
          float r3[4]{};
          // r3 = load{g>r}(glb_m1);
          float r4[4]{};
          // ir4 = +(r1)
          // [(0, 4), (0, 4)] []
          float ir4[4]{};
          // r4 = ir4
          // glb_m3 = store{r>g}(r4);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 4);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r0[i1];
              glb_m3[(lead + (i1 * 16))] = data;
            }
          }
          float r5[4]{};
          // r5 = load{g>r}(glb_m1);
          // s2 = load{g>s}(glb_m7[0, 1])
          #pragma unroll
          for (int32_t z0 = 1; z0 < 4; ++z0) {
            int32_t lead = lead + (z0 * 4);
            #pragma unroll
            for (int32_t z1 = 0; z1 < 4; ++z1) {
              glb_m0[(lead + (z1 * 16))] = 0.0f;
            }
          }
          #pragma unroll
          for (int32_t z0 = 1; z0 < 4; ++z0) {
            int32_t lead = lead + (z0 * 4);
            #pragma unroll
            for (int32_t z1 = 0; z1 < 4; ++z1) {
              glb_m3[(lead + (z1 * 16))] = 0.0f;
            }
          }
          __pipeline_memcpy_async(&s2[0 + 0 + 1 * threadIdx.x + 0], &glb_m7[0 + 0 + 1 * threadIdx.x + 0], 4);
          ... 3 more like it
          __pipeline_commit();
          // wait(s0 = load{g>s}(glb_m4[0, 1]));
          __pipeline_wait_prior(1);
          float r6[4]{};
          // r6 = +(r3 * s0) + None
          // [(1, 2), (0, 4)] [(0, 4)]
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          float data = s0[0];
          ... 9 more like it
          float p = (data * data ... 3 terms);
          float data = s0[10];
          ... 2 more like these 2 lines
          r6[0] = (data * data ... 4 terms);
          float data = s0[7];
          r6[1] = (p + (data * data));
          ... 2 more like these 2 lines
          // s1 = store{r>s}(localShrMem0, r6);
          bool g = lead >= 1;
          bool g = g && (lead < 2);
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          if (g) {
            int32_t a = lead - 1;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r6[i1];
              s1[(a + i1)] = data;
            }
          }
          float r7[4]{};
          // ir7 = +(glb_m6 * s1)
          // [(0, 1), (0, 4)] [(1, 2)]
          float ir7[4]{};
          float data = glb_m6[lead];
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          float data = s1[0];
          ir7[0] = (data * data);
          ... 3 more like these 2 lines
          // r7 = ir7
          bool g = lead < 1;
          // glb_m5 = store{r>g}(r7);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 4; ++i1) {
            float data = ir7[i1];
            glb_m5[(lead + (i1 * 16))] = (g ? data : 0.0f);
          }
          float r8[4]{};
          // r8 = load{g>r}(glb_m5);
          // s4 = load{g>s}(glb_m9[0, 1])
          #pragma unroll
          for (int32_t z0 = 1; z0 < 4; ++z0) {
            int32_t lead = lead + (z0 * 4);
            #pragma unroll
            for (int32_t z1 = 0; z1 < 4; ++z1) {
              glb_m5[(lead + (z1 * 16))] = 0.0f;
            }
          }
          __pipeline_memcpy_async(&s4[0 + 0 + 1 * threadIdx.x + 0], &glb_m9[0 + 0 + 1 * threadIdx.x + 0], 4);
          ... 3 more like it
          __pipeline_commit();
          // wait(s2 = load{g>s}(glb_m7[0, 1]));
          __pipeline_wait_prior(1);
          float r9[4]{};
          // r9 = +(r5 * s2) + None
          // [(1, 3), (0, 4)] [(0, 4)]
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          float data = s2[0];
          ... 9 more like it
          float p = (data * data ... 3 terms);
          float data = s2[10];
          ... 2 more like these 2 lines
          r9[0] = (data * data ... 4 terms);
          float data = s2[7];
          r9[1] = (p + (data * data));
          ... 2 more like these 2 lines
          // s3 = store{r>s}(localShrMem0, r9);
          if (g && (lead < 3)) {
            int32_t a = lead - 1;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r9[i1];
              s3[(a + (i1 * 2))] = data;
            }
          }
          float r10[4]{};
          // ir10 = +(glb_m8 * s3)
          // [(0, 1), (0, 4)] [(1, 3)]
          float ir10[4]{};
          float data = glb_m8[lead];
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          float data = s3[0];
          float data = s3[2];
          float p = data * data;
          ... 2 more like these 2 lines
          int32_t off = lead + 4;
          float data = glb_m8[off];
          float data = s3[1];
          ir10[0] = (data * data ... 2 terms);
          float data = s3[3];
          ir10[1] = (p + (data * data));
          ... 2 more like these 2 lines
          float r11[4]{};
          // r11 = load{g>r}(glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r0[i1];
              r11[(i0 + i1)] = data;
            }
          }
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 4);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = allowed_next ? (__ldcg(&wrap_glb_m1[(lead + (i1 * 16))])) : (0.0f);
              r0[(i0 + i1)] = data;
            }
          }
          // r10 = ir10 + r8
          if (g) {
            #pragma unroll
            for (int32_t n1 = 0; n1 < 4; ++n1) {
              float data = ir10[n1];
              float data = ir7[n1];
              r10[n1] = (data + data);
            }
          }
          // glb_m5 = store{r>g}(r10);
          float r12[4]{};
          // r12 = load{g>r}(glb_m5);
          // wait(s4 = load{g>s}(glb_m9[0, 1]));
          __pipeline_wait_prior(0);
          float r13[4]{};
          // r13 = +(r11 * s4) + None
          // [(1, 4), (0, 4)] [(0, 4)]
          float data = r11[0];
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          float data = s4[0];
          ... 3 more like it
          float data = r11[1];
          ... 1 more like these 3 lines
          float data = s4[2];
          float data = s4[6];
          float p = (data * data ... 3 terms);
          ... 2 more like these 2 lines
          float data = r11[3];
          float data = s4[3];
          r13[0] = (data * data ... 4 terms);
          float data = s4[7];
          r13[1] = (p + (data * data));
          ... 2 more like these 2 lines
          // r13 = 0 past (1, 4)
          // s5 = store{r>s}(localShrMem0, r13);
          if (g) {
            int32_t a = lead - 1;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r13[i1];
              s5[(a + (i1 * 3))] = data;
            }
          }
          float r14[4]{};
          // ir14 = +(glb_m10 * s5)
          // [(0, 1), (0, 4)] [(1, 4)]
          float ir14[4]{};
          float data = glb_m10[lead];
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
          float data = s5[0];
          ... 3 more like it
          float data = glb_m10[off];
          float data = s5[1];
          float data = s5[4];
          float p = (data * data ... 2 terms);
          ... 2 more like these 2 lines
          float data = glb_m10[(lead + 8)];
          float data = s5[2];
          ir14[0] = (data * data ... 3 terms);
          float data = s5[5];
          ir14[1] = (p + (data * data));
          ... 2 more like these 2 lines
          // r14 = ir14 + r12
          if (g) {
            #pragma unroll
            for (int32_t n1 = 0; n1 < 4; ++n1) {
              float data = ir14[n1];
              float data = r10[n1];
              r14[n1] = (data + data);
            }
          }
          // glb_m5 = store{r>g}(r14);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r14[i1];
              glb_m5[(lead + (i1 * 16))] = data;
            }
          }
          float r15[4]{};
          // r15 = load{g>r}(glb_m5);
          float r16[4]{};
          // r16 = load{g>r}(glb_m0);
          float r17[4]{};
          // ir17 = +(r15)
          // [(0, 1), (0, 4)] []
          float ir17[4]{};
          // r17 = ir17 * glb_m11 + r16
          #pragma unroll
          for (int32_t n1 = 0; n1 < 4; ++n1) {
            float data = r14[n1];
            float data = r2[n1];
            r17[n1] = (data + (data * glb_m11));
          }
          // glb_m0 = store{r>g}(r17);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 4);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = r17[(i0 + i1)];
              glb_m0[(lead + (i1 * 16))] = data;
            }
          }
          __syncwarp(0x0000000fu << (threadIdx.y % 8 * 4));
        }
        else {
          __pipeline_wait_prior(0);
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 4);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 4; ++i1) {
              float data = allowed_next ? (__ldcg(&wrap_glb_m1[(lead + (i1 * 16))])) : (0.0f);
              r0[(i0 + i1)] = data;
            }
          }
        }
        // s0 = load{g>s}(wrap_glb_m4[0, 1])
        if (allowed_next) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &wrap_glb_m4[0 + 0 + 1 * threadIdx.x + 0], 4);
        }
        ... 3 more like these 3 lines
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

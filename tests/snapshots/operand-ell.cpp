// An operator with two nonzeros a row, gathered
// ell_left_two for cuda sm_86

#ifndef TENSORFORGE_TABLE_TF_ELLC_0
#define TENSORFORGE_TABLE_TF_ELLC_0
__device__ const int32_t tf_ellc_0[128] = {0, 33, 3, 1, ... 124 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_ELLW_0
#define TENSORFORGE_TABLE_TF_ELLW_0
__device__ const float tf_ellw_0[128] = {0.7475428467746998f, 1.329257847388763f, 1.30837791079303f, 0.7957805277035627f, ... 124 more};
#endif
__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     float * m0,
     size_t m0_extraOffset,
     const float * m1,
     const float * m2,
     size_t m2_extraOffset,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 32 lanes (40 active) x 4 per block = block 32x4x1, 6144 B shared, occupancy grid
    // operands:
    //   m0 40×9(40×9) {0..40}×{0..9} strided
    //   m1 40×40(40×40) {0..40}×{0..40} none ordered runs-packed
    //   m2 40×9(40×9) {0..40}×{0..9} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[384 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 360 + 0 + m2_extraOffset];
      bool g = threadIdx.x < 8;
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 11; ++i) {
        int32_t a = threadIdx.x + (i * 32);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m2[a], 4);
      }
      if (g) {
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 352], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 352], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 360 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 360 + 0 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r0[18]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 40), (0, 9)] [(0, 40)]
          float ir0[18]{};
          int32_t lead = threadIdx.x % 32;
          int32_t col = tf_ellc_0[lead];
          __syncwarp();
          float data = s0[col];
          float w = tf_ellw_0[lead];
          int32_t ell = lead + 32;
          int32_t col = tf_ellc_0[ell];
          float data = s0[col];
          float w = tf_ellw_0[ell];
          ir0[0] = (w * data ... 2 terms);
          float data = s0[(col + 40)];
          float data = s0[(col + 40)];
          ... 7 more like these 3 lines
          ir0[16] = (w * data ... 2 terms);
          int32_t ell = lead + 64;
          int32_t col = tf_ellc_0[ell];
          float data = s0[col];
          float w = tf_ellw_0[ell];
          ... 1 more like these 4 lines
          ir0[1] = (w * data ... 2 terms);
          float data = s0[(col + 40)];
          float data = s0[(col + 40)];
          ... 7 more like these 3 lines
          ir0[17] = (w * data ... 2 terms);
          // r0 = ir0
          bool g = lead < 8;
          // glb_m0 = store{r>g}(r0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 32);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = ir0[(i1 * 2)];
              glb_m0[(lead + (i1 * 40))] = data;
            }
          }
          if (g) {
            int32_t lead = lead + 32_i32;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = ir0[((i1 * 2) + 1)];
              glb_m0[(lead + (i1 * 40))] = data;
            }
          }
          __syncwarp();
        }
        else {
          __pipeline_wait_prior(0);
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        #pragma unroll
        for (int32_t i = 0; i < 11; ++i) {
          int32_t a = threadIdx.x + (i * 32);
          __pipeline_memcpy_async(&s0[a], &wrap_glb_m2[a], 4);
        }
        if (g) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 352], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 352], 4);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

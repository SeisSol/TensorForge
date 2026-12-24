// An operand stored by its nonzeros, found by a count of bits
// packed_bits for cuda sm_86

#ifndef TENSORFORGE_TABLE_TF_ELLC_0
#define TENSORFORGE_TABLE_TF_ELLC_0
__device__ const int32_t tf_ellc_0[96] = {0, 0, 0, 2, ... 92 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_ELLW_0
#define TENSORFORGE_TABLE_TF_ELLW_0
__device__ const float tf_ellw_0[96] = {1.345074792797901f, 0.660973091169107f, 1.057744547365692f, 0.7540409137926393f, ... 92 more};
#endif
__global__ void
__launch_bounds__(256, 1)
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
    // options: pack_operands=bits,preload_globals=1
    // launch: 32 lanes (24 active) x 8 per block = block 32x8x1, 2304 B shared, occupancy grid
    // operands:
    //   m0 24×6(24×6) {0..24}×{0..6} strided
    //   m1 24×7(24×7) {0..24}×{0..7} none ordered bits-packed
    //   m2 7×6(7×6) {0..7}×{0..6} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[64 * threadIdx.y + 64];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ ptr_glb_m1 = &m1[0];
      float * __restrict__ glb_m1 = &totalShrMem[0];
      // glb_m1 = load{g>s}(ptr_glb_m1[0, 1])
      if ((threadIdx.x + (threadIdx.y * 32)) < 47) {
        __pipeline_memcpy_async(&glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0], &ptr_glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0], 4);
      }
      __pipeline_commit();
      // wait(glb_m1 = load{g>s}(ptr_glb_m1[0, 1]));
      __pipeline_wait_prior(0);
      __syncthreads();
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 42 + 0 + m2_extraOffset];
      bool g = threadIdx.x < 10;
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 0], 4);
      if (g) {
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 32], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 32], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 42 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 144 + 0 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r0[6]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 24), (0, 6)] [(0, 7)]
          float ir0[6]{};
          int32_t lead = threadIdx.x % 32;
          int32_t col = tf_ellc_0[lead];
          __syncwarp();
          float data = s0[col];
          float w = tf_ellw_0[lead];
          int32_t ell = lead + 32;
          int32_t col = tf_ellc_0[ell];
          float data = s0[col];
          float w = tf_ellw_0[ell];
          ... 1 more like these 4 lines
          ir0[0] = (w * data ... 3 terms);
          float data = s0[(col + 7)];
          ... 2 more like it
          ... 4 more like these 3 lines
          ir0[5] = (w * data ... 3 terms);
          // r0 = ir0
          bool g = lead < 24;
          // glb_m0 = store{r>g}(r0);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 6; ++i1) {
              float data = ir0[i1];
              glb_m0[(lead + (i1 * 24))] = data;
            }
          }
          __syncwarp();
        }
        else {
          __pipeline_wait_prior(0);
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 0], 4);
        if (g) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 32], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 32], 4);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

// A rolled sum, its last steps written out
// k_unroll_tail for cuda sm_86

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
    // options: k_unroll_max=16,k_unroll_max_tail=3
    // launch: 32 lanes (40 active) x 4 per block = block 32x4x1, 5120 B shared, occupancy grid
    // operands:
    //   m0 40×9(40×9) {0..40}×{0..9} strided
    //   m1 40×35(40×35) {0..40}×{0..35} none ordered
    //   m2 35×9(35×9) {0..35}×{0..9} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[320 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 315 + 0 + m2_extraOffset];
      bool g = threadIdx.x < 27;
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 9; ++i) {
        int32_t a = threadIdx.x + (i * 32);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m2[a], 4);
      }
      if (g) {
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 288], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 288], 4);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 315 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 360 + 0 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r0[18]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 40), (0, 9)] [(0, 35)]
          float ir0[18]{};
          int32_t lead = threadIdx.x % 32;
          int32_t a = lead * 2;
          __syncwarp();
          #pragma unroll 16
          for (int32_t k0 = 0; k0 < 32; ++k0) {
            tensorforge::VectorT<float, 2> data = *(tensorforge::VectorT<float, 2>*)&glb_m1[((k0 * 64) + a)];
            float p = data[0];
            float data = s0[k0];
            float data = ir0[0];
            ir0[0] = (data + (p * data));
            float data = s0[(k0 + 35)];
            ... 7 more like these 3 lines
            float data = ir0[16];
            ir0[16] = (data + (p * data));
            float p = data[1];
            float data = ir0[1];
            ir0[1] = (data + (p * data));
            ... 8 more like these 2 lines
          }
          tensorforge::VectorT<float, 2> data = *(tensorforge::VectorT<float, 2>*)&glb_m1[(2048 + a)];
          float p = data[0];
          float data = s0[32];
          float data = ir0[0];
          ... 8 more like these 2 lines
          float p = data[1];
          float data = ir0[1];
          ... 8 more like it
          tensorforge::VectorT<float, 2> data = *(tensorforge::VectorT<float, 2>*)&glb_m1[(2112 + a)];
          float p = data[0];
          float data = s0[33];
          float data = s0[68];
          float p = (data + (p * data)) + (p * data);
          ... 7 more like these 2 lines
          float p = data[1];
          float p = (data + (p * data)) + (p * data);
          ... 8 more like it
          tensorforge::VectorT<float, 2> data = *(tensorforge::VectorT<float, 2>*)&glb_m1[(2176 + a)];
          float p = data[0];
          float data = s0[34];
          ir0[0] = (((data + (p * data)) + (p * data)) + (p * data));
          float data = s0[69];
          ir0[2] = (p + (p * data));
          ... 7 more like these 2 lines
          float p = data[1];
          ir0[1] = (p + (p * data));
          ... 8 more like it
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
        for (int32_t i = 0; i < 9; ++i) {
          int32_t a = threadIdx.x + (i * 32);
          __pipeline_memcpy_async(&s0[a], &wrap_glb_m2[a], 4);
        }
        if (g) {
          __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 288], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 288], 4);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

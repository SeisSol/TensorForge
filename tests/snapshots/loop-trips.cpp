// A rolled sum, the next trip's values read ahead
// trip_prepared for cuda sm_86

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
    // options: k_roll=2,trip_reads=1
    // launch: 32 lanes (56 active) x 4 per block = block 32x4x1, 1536 B shared, occupancy grid
    // operands:
    //   m0 56×6(56×6) {0..56}×{0..6} strided
    //   m1 56×16(56×16) {0..56}×{0..16} none ordered
    //   m2 16×6(16×6) {0..16}×{0..6} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[96 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 96 + 0 + m2_extraOffset];
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &peel_glb_m2[0 + 0 + 1 * threadIdx.x + 0], 4);
      ... 2 more like it
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 96 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 336 + 0 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r0[12]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 56), (0, 6)] [(0, 16)]
          float ir0[12]{};
          int32_t lead = threadIdx.x % 32;
          int32_t a = lead * 2;
          float trip[2]{};
          tensorforge::VectorT<float, 2> tripRead = *(tensorforge::VectorT<float, 2>*)&glb_m1[a];
          *(tensorforge::VectorT<float, 2>*)&trip[0_i32] = tripRead;
          __syncwarp();
          #pragma unroll 2
          for (int32_t k0 = 0; k0 < 16; ++k0) {
            int32_t tripAhead = k0 + 1;
            int32_t a = (((tripAhead < 16) ? tripAhead : k0) * 64) + a;
            tensorforge::VectorT<float, 2> data = *(tensorforge::VectorT<float, 2>*)&trip[0_i32];
            tensorforge::VectorT<float, 2> tripRead = *(tensorforge::VectorT<float, 2>*)&glb_m1[a];
            *(tensorforge::VectorT<float, 2>*)&trip[0_i32] = tripRead;
            float p = data[0];
            float data = s0[k0];
            float data = ir0[0];
            ir0[0] = (data + (p * data));
            float data = s0[(k0 + 16)];
            ... 4 more like these 3 lines
            float data = ir0[10];
            ir0[10] = (data + (p * data));
            float p = data[1];
            float data = ir0[1];
            ir0[1] = (data + (p * data));
            ... 5 more like these 2 lines
          }
          // r0 = ir0
          bool g = lead < 24;
          // glb_m0 = store{r>g}(r0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 32);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 6; ++i1) {
              float data = ir0[(i1 * 2)];
              glb_m0[(lead + (i1 * 56))] = data;
            }
          }
          if (g) {
            int32_t lead = lead + 32_i32;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 6; ++i1) {
              float data = ir0[((i1 * 2) + 1)];
              glb_m0[(lead + (i1 * 56))] = data;
            }
          }
          __syncwarp();
        }
        else {
          __pipeline_wait_prior(0);
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        __pipeline_memcpy_async(&s0[0 + 0 + 1 * threadIdx.x + 0], &wrap_glb_m2[0 + 0 + 1 * threadIdx.x + 0], 4);
        ... 2 more like it
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

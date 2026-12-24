// Four rows to a lane at once, and multiply-adds in pairs
// packed_vector for cuda sm_120

__global__ void
__launch_bounds__(32, 1)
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
    // options: lead_vectorize=1,pack_operands=runs
    // launch: 16 lanes (64 active), lead width 4 x 2 per block = block 16x2x1, 640 B shared, occupancy grid
    // operands:
    //   m0 64×6(64×6) {0..64}×{0..6} strided
    //   m1 64×8(64×8) {0..64}×{0..8} none ordered runs-packed
    //   m2 8×6(8×6) {0..8}×{0..6} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[80 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      const float *const __restrict__ peel_glb_m2 = &m2[batchId1 * 48 + 0 + m2_extraOffset];
      bool g = threadIdx.x < 12;
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      if (g) {
        __pipeline_memcpy_async(&s0[0 + 0 + 4 * threadIdx.x + 0], &peel_glb_m2[0 + 0 + 4 * threadIdx.x + 0], 16);
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ wrap_glb_m2 = &m2[batchId1 * 48 + 0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          float *const __restrict__ glb_m0 = &m0[batchId0 * 384 + 0 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1]));
          __pipeline_wait_prior(0);
          float r0[24]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 64), (0, 6)] [(0, 8)]
          float ir0[24]{};
          int32_t lead = threadIdx.x % 16;
          int32_t vlead = lead * 4;
          tensorforge::VectorT<float, 4> data = (lead < 2) ? (*(tensorforge::VectorT<float, 4>*)&glb_m1[vlead]) : (tensorforge::VectorT<float, 4>{});
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
          float data = s0[0];
          tensorforge::VectorT<float, 4> splat = {data, data, data, data};
          tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0];
          *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0] = (tensorforge::fma(data, splat, data));
          ... 5 more like these 4 lines
          tensorforge::VectorT<float, 4> data = ((lead >= 2) && (lead < 7)) ? (*(tensorforge::VectorT<float, 4>*)&glb_m1[vlead]) : (tensorforge::VectorT<float, 4>{});
          ... 1 more like these 6 lines
          float data = s0[2];
          tensorforge::VectorT<float, 4> splat = {data, data, data, data};
          tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0];
          *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0] = (tensorforge::fma(data, splat, data));
          ... 5 more like these 4 lines
          tensorforge::VectorT<float, 4> data = *(tensorforge::VectorT<float, 4>*)&glb_m1[(vlead + 36)];
          float data = s0[3];
          tensorforge::VectorT<float, 4> splat = {data, data, data, data};
          tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0];
          *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0] = (tensorforge::fma(data, splat, data));
          ... 5 more like these 4 lines
          tensorforge::VectorT<float, 4> data = ((lead >= 11) && (lead < 13)) ? (*(tensorforge::VectorT<float, 4>*)&glb_m1[(vlead + 56)]) : (tensorforge::VectorT<float, 4>{});
          ... 3 more like these 6 lines
          float data = s0[7];
          tensorforge::VectorT<float, 4> splat = {data, data, data, data};
          tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0];
          *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[0] = (tensorforge::fma(data, splat, data));
          ... 5 more like these 4 lines
          // r0 = ir0
          #pragma unroll
          for (int32_t n0 = 0; n0 < 1; ++n0) {
            int32_t vslot = n0 * 4;
            #pragma unroll
            for (int32_t n1 = 0; n1 < 6; ++n1) {
              int32_t a = vslot + (n1 * 4);
              tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&ir0[a];
              *(tensorforge::VectorRelaxedT<float, 4>*)&r0[a] = data;
            }
          }
          // glb_m0 = store{r>g}(r0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t vslot = i0 * 4;
            int32_t vlead = (lead + (i0 * 16)) * 4;
            #pragma unroll
            for (int32_t i1 = 0; i1 < 6; ++i1) {
              tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&r0[(vslot + (i1 * 4))];
              *(tensorforge::VectorRelaxedT<float, 4>*)&glb_m0[(vlead + (i1 * 64))] = data;
            }
          }
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        }
        else {
          __pipeline_wait_prior(0);
        }
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        if (g) {
          __pipeline_memcpy_async(&s0[0 + 0 + 4 * threadIdx.x + 0], &wrap_glb_m2[0 + 0 + 4 * threadIdx.x + 0], 16);
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

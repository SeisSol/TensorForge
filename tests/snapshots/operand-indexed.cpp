// Operands behind an index for each element, two elements stacked
// gemm_addressing_indexed_stacked for cuda sm_86

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     float * m0,
     size_t m0_extraOffset,
     const float * m1,
     const float *const * __restrict__ m2,
     size_t m2_extraOffset,
     size_t numElements0,
     const unsigned * __restrict__ elementIndices,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: stack_elements=2
    // launch: 16 lanes x 8 per block = block 16x8x1, 8704 B shared, occupancy grid
    // operands:
    //   m0 16×8×2(16×8×2) {0..16}×{0..8}×{0..2} indexed(stride=136, offset=4)
    //   m1 16×16(16×16) {0..16}×{0..16} none
    //   m2 16×8×2(16×8×2) {0..16}×{0..8}×{0..2} indexed_pointer(slots=3, slot=2)
    // operations:
    //   m0[i,j,l] = m1[i,k] × m2[k,j,l]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[272 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < ((numElements0 + 1) / 2)) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : (flags0[2 * batchId1] || (2 * batchId1 + 1 < numElements0 && flags0[2 * batchId1 + 1]));
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      size_t flagSecond = (flagSecondAhead < ((numElements0 + 1) / 2)) ? flagSecondAhead : batchId1;
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : (flags0[2 * flagSecond] || (2 * flagSecond + 1 < numElements0 && flags0[2 * flagSecond + 1]));
      const bool allowed_peel = static_cast<bool>(flagWordFirst);
      const bool peel_batchIdStack0_0 = 2 * batchId1 + 0 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[2 * batchId1 + 0]));
      const bool peel_batchIdStack0_1 = 2 * batchId1 + 1 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[2 * batchId1 + 1]));
      const size_t peel_elementIndex_s0 = static_cast<size_t>(elementIndices[(peel_batchIdStack0_0 ? 2 * batchId1 + 0 : (peel_batchIdStack0_0 ? 2 * batchId1 + 0 : peel_batchIdStack0_1 ? 2 * batchId1 + 1 : 2 * batchId1))]);
      const size_t peel_elementIndex_s1 = static_cast<size_t>(elementIndices[(peel_batchIdStack0_1 ? 2 * batchId1 + 1 : (peel_batchIdStack0_0 ? 2 * batchId1 + 0 : peel_batchIdStack0_1 ? 2 * batchId1 + 1 : 2 * batchId1))]);
      const float *const __restrict__ peel_glb_m2_s0 = &m2[peel_elementIndex_s0 * 3 + 2][0 + m2_extraOffset];
      const float *const __restrict__ peel_glb_m2_s1 = &m2[peel_elementIndex_s1 * 3 + 2][0 + m2_extraOffset];
      // s0 = load{g>s}(glb_m2[0, 1, 2])
      #pragma unroll
      for (int32_t i = 0; i < 8; i += 1) {
        if (allowed_peel) {
          __pipeline_memcpy_async(
              &s0[0 + 0 + 1 * threadIdx.x + i * 16],
              &peel_glb_m2_s0[0 + 0 + 1 * threadIdx.x + i * 16],
              4);
        }
      }
      #pragma unroll
      for (int32_t i = 0; i < 8; i += 1) {
        if (allowed_peel) {
          __pipeline_memcpy_async(
              &s0[0 + 128 + 1 * threadIdx.x + i * 16],
              &peel_glb_m2_s1[0 + 0 + 1 * threadIdx.x + i * 16],
              4);
        }
      }
      __pipeline_commit();
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < ((numElements0 + 1) / 2); batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < ((numElements0 + 1) / 2)) ? ahead1 : batchId0;
        const bool wrap_batchIdStack0_0 = 2 * batchId1 + 0 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[2 * batchId1 + 0]));
        const bool wrap_batchIdStack0_1 = 2 * batchId1 + 1 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[2 * batchId1 + 1]));
        const size_t wrap_elementIndex_s0 = static_cast<size_t>(elementIndices[(wrap_batchIdStack0_0 ? 2 * batchId1 + 0 : (wrap_batchIdStack0_0 ? 2 * batchId1 + 0 : wrap_batchIdStack0_1 ? 2 * batchId1 + 1 : 2 * batchId1))]);
        const size_t wrap_elementIndex_s1 = static_cast<size_t>(elementIndices[(wrap_batchIdStack0_1 ? 2 * batchId1 + 1 : (wrap_batchIdStack0_0 ? 2 * batchId1 + 0 : wrap_batchIdStack0_1 ? 2 * batchId1 + 1 : 2 * batchId1))]);
        const float *const __restrict__ wrap_glb_m2_s0 = &m2[wrap_elementIndex_s0 * 3 + 2][0 + m2_extraOffset];
        const float *const __restrict__ wrap_glb_m2_s1 = &m2[wrap_elementIndex_s1 * 3 + 2][0 + m2_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        size_t flagAhead = (flagAheadAhead < ((numElements0 + 1) / 2)) ? flagAheadAhead : batchId1;
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : (flags0[2 * flagAhead] || (2 * flagAhead + 1 < numElements0 && flags0[2 * flagAhead + 1]));
        const bool batchIdStack0_0 = 2 * batchId0 + 0 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[2 * batchId0 + 0]));
        const bool batchIdStack0_1 = 2 * batchId0 + 1 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[2 * batchId0 + 1]));
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          const size_t elementIndex_s0 = static_cast<size_t>(elementIndices[(batchIdStack0_0 ? 2 * batchId0 + 0 : (batchIdStack0_0 ? 2 * batchId0 + 0 : batchIdStack0_1 ? 2 * batchId0 + 1 : 2 * batchId0))]);
          const size_t elementIndex_s1 = static_cast<size_t>(elementIndices[(batchIdStack0_1 ? 2 * batchId0 + 1 : (batchIdStack0_0 ? 2 * batchId0 + 0 : batchIdStack0_1 ? 2 * batchId0 + 1 : 2 * batchId0))]);
          float *const glb_m0_s0 = &m0[elementIndex_s0 * 136 + 0 + 4 + m0_extraOffset];
          float *const glb_m0_s1 = &m0[elementIndex_s1 * 136 + 0 + 4 + m0_extraOffset];
          // wait(s0 = load{g>s}(glb_m2[0, 1, 2]));
          __pipeline_wait_prior(0);
          float r0[16]{};
          // ir0 = +(glb_m1 * s0)
          // [(0, 16), (0, 8), (0, 2)] [(0, 16)]
          float ir0[16]{};
          int32_t lead = threadIdx.x % 16;
          float data = glb_m1[lead];
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
          float data = s0[0];
          ... 15 more like it
          float data = glb_m1[(lead + 16)];
          ... 13 more like these 3 lines
          float data = s0[14];
          float data = s0[142];
          float p = (data * data ... 15 terms);
          ... 14 more like these 2 lines
          float data = glb_m1[(lead + 240)];
          float data = s0[15];
          ir0[0] = (data * data ... 16 terms);
          float data = s0[143];
          ir0[8] = (p + (data * data));
          ... 14 more like these 2 lines
          // r0 = ir0
          // glb_m0 = store{r>g}(r0);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 8; ++i1) {
              #pragma unroll
              for (int32_t i2 = 0; i2 < 2; ++i2) {
                float data = ir0[(i1 + (i2 * 8))];
                if ((i2 == 0 ? batchIdStack0_0 : batchIdStack0_1)) {
                  float *const glb_m0_se0 = i2 == 0 ? glb_m0_s0 : glb_m0_s1;
                  glb_m0_se0[((lead + (i0 * 16)) + (i1 * 16))] = data;
                }
              }
            }
          }
          __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        }
        else {
          __pipeline_wait_prior(0);
        }
        const bool allowed_next = static_cast<bool>(flagWordNext);
        // s0 = load{g>s}(glb_m2[0, 1, 2])
        #pragma unroll
        for (int32_t i = 0; i < 8; i += 1) {
          if (allowed_next) {
            __pipeline_memcpy_async(
                &s0[0 + 0 + 1 * threadIdx.x + i * 16],
                &wrap_glb_m2_s0[0 + 0 + 1 * threadIdx.x + i * 16],
                4);
          }
        }
        #pragma unroll
        for (int32_t i = 0; i < 8; i += 1) {
          if (allowed_next) {
            __pipeline_memcpy_async(
                &s0[0 + 128 + 1 * threadIdx.x + i * 16],
                &wrap_glb_m2_s1[0 + 0 + 1 * threadIdx.x + i * 16],
                4);
          }
        }
        __pipeline_commit();
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
      __pipeline_wait_prior(0);
    }
  }
}

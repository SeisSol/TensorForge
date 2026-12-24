// Elements side by side in one product, on wgmma
// packed_rows for cuda sm_90a, multi_element=force, matrix_engine=auto

__global__ void
__launch_bounds__(512, 1)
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
    // options: matrix_engine=auto,multi_element=force,pack_operands=rows
    // accuracy: 3xTF32 on NVIDIA's matrix engines (matrix_engine=auto, multi_element=force), relaxed, below accuracy=ffma: they accumulate with RZ, 4x to 9x FFMA's normwise error on SeisSol's volume from o4 to o14, growing with the contraction
    // launch: 32 lanes x 16 per block = block 32x16x1, 7296 B shared, occupancy grid
    // operands:
    //   m0 40×6(40×6) {0..40}×{0..6} strided
    //   m1 40×8(40×8) {0..40}×{0..8} none
    //   m2 8×6(8×6) {0..8}×{0..6} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[0 * threadIdx.y + 1824];
      const float *const __restrict__ glb_m1 = &m1[0];
      float * bA = &totalShrMem[0];
      for (int32_t i = (threadIdx.x + (threadIdx.y * 32)); i < 320; i += 512) {
        int32_t n = i / 8;
        int32_t k = i % 8;
        bool in = ((n >= 0) && (n < 40)) && (k < 8);
        float k = glb_m1[(in ? (n + (k * 40)) : 0_i32)];
        int32_t s = (((n / 8) * 64) + ((k / 4) * 32)) + (((n % 8) * 4) + (k % 4));
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, (in ? k : 0.0f));
        bA[s] = (__uint_as_float(u));
        bA[(s + 320)] = (__uint_as_float(l));
      }
      tensorforge::fenceProxyAsync();
      __syncthreads();
      size_t batchIdLane0 = threadIdx.y % 16;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 16) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 16) + blockDim.y * (blockIdx.x) : 0u;
      int32_t slot = threadIdx.y % 16;
      int32_t r = threadIdx.x % 12;
      int32_t c = threadIdx.x / 12;
      int32_t b = slot * 72;
      int32_t a = b + (r + (c * 12));
      int32_t a = ((r < 8) ? r : 0_i32) + (c * 8);
      int32_t j = threadIdx.x + 32;
      int32_t r = j % 12;
      int32_t c = j / 12;
      int32_t a = b + (r + (c * 12));
      int32_t a = ((r < 8) ? r : 0_i32) + (c * 8);
      int32_t j = threadIdx.x + 64;
      bool in = j < 72;
      bool in = threadIdx.x == 0;
      int32_t wg = slot / 4;
      int32_t q = threadIdx.x / 4;
      int32_t l = (threadIdx.x % 8) + (((threadIdx.x / 8) % 2) * 8);
      int32_t l = (threadIdx.x / 16) * 4;
      int32_t m = (slot % 4) * 16;
      uint64_t b = tensorforge::matrixDescriptor(&bA[0], 0x0000001000080000ull);
      uint64_t b = tensorforge::matrixDescriptor(&bA[320], 0x0000001000080000ull);
      int32_t n = (threadIdx.x % 4) * 2;
      bool in = n < 40;
      int32_t n = n + 1;
      bool in = n < 40;
      int32_t m = q + 8;
      int32_t n = n + 8;
      bool in = n < 40;
      ... 7 more like these 2 lines
      float * gB = &totalShrMem[640];
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      const float *const __restrict__ peel_glb_m2 = &m2[(peel_batchIdActive0 ? row : batchIdGroup0First) * 48 + 0 + m2_extraOffset];
      __pipeline_memcpy_async(&gB[a], &peel_glb_m2[a], 4);
      __pipeline_memcpy_async(&gB[a], &peel_glb_m2[a], 4);
      if (in) {
        int32_t r = j % 12;
        int32_t c = j / 12;
        __pipeline_memcpy_async(&gB[(b + (r + (c * 12)))], &peel_glb_m2[(((r < 8) ? r : 0_i32) + (c * 8))], 4);
      }
      __pipeline_commit();
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 16) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        const float *const __restrict__ wrap_glb_m2 = &m2[(wrap_batchIdActive0 ? row : groupNext) * 48 + 0 + m2_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        float *const __restrict__ glb_m0 = &m0[batchId0 * 240 + 0 + m0_extraOffset];
        int64_t * pC = reinterpret_cast<int64_t*>(&totalShrMem[1792]);
        __pipeline_wait_prior(0);
        if (in) {
          pC[slot] = (batchIdActive0 ? (reinterpret_cast<int64_t>(glb_m0)) : 0_i64);
        }
        __syncthreads();
        for (int32_t t = 0; t < 1; ++t) {
          int32_t m = ((wg + (t * 4)) * 64) + m;
          int32_t m = m + l;
          int32_t m = (m < 96) ? m : 0_i32;
          float c{};
          ... 19 more like it
          float a{};
          ... 3 more like it
          tensorforge::ldmatrixX4(a, a, a, a, gB, (((m / 6) * 72) + (l + ((m % 6) * 12))));
          tensorforge::tf32 u{};
          tensorforge::tf32 l{};
          tensorforge::splitFloatTF32(u, l, a);
          ... 3 more like these 3 lines
          asm volatile("" : "+f"(c), "+f"(c), ... 18 more, "+r"(u), ... 3 more, "+r"(l), "+r"(l), "+r"(l), "+r"(l) :: "memory");
          tensorforge::wgmmaFence();
          #if defined(__CUDA_ARCH_FEAT_SM90_ALL)
          asm volatile("wgmma.mma_async.sync.aligned.m64n40k8.f32.tf32.tf32 "
          "{%0, %1, ... 17 more, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1;"
          : "+f"(c), "+f"(c), ... 18 more
          : "r"(u), "r"(u), "r"(u), "r"(u), "l"(b)
          );
          #endif
          ... 1 more like these 7 lines
          #if defined(__CUDA_ARCH_FEAT_SM90_ALL)
          asm volatile("wgmma.mma_async.sync.aligned.m64n40k8.f32.tf32.tf32 "
          "{%0, %1, ... 17 more, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1;"
          : "+f"(c), "+f"(c), ... 18 more
          : "r"(l), "r"(l), "r"(l), "r"(l), "l"(b)
          );
          #endif
          tensorforge::wgmmaCommit();
          tensorforge::wgmmaWait<0>();
          asm volatile("" : "+f"(c), "+f"(c), ... 18 more, "+r"(u), ... 3 more, "+r"(l), "+r"(l), "+r"(l), "+r"(l) :: "memory");
          int32_t m = m + q;
          bool in = m < 96;
          int64_t p = pC[(in ? (m / 6) : 0_i32)];
          float *const eC_0 = reinterpret_cast<float*>(p);
          bool in = p != 0;
          int32_t c = (m % 6) * 40;
          if (((in && in) && in)) {
            eC_0[(n + c)] = c;
          }
          ... 1 more like these 3 lines
          int32_t m = m + m;
          bool in = m < 96;
          int64_t p = pC[(in ? (m / 6) : 0_i32)];
          float *const eC_1 = reinterpret_cast<float*>(p);
          bool in = p != 0;
          int32_t c = (m % 6) * 40;
          if (((in && in) && in)) {
            eC_1[(n + c)] = c;
          }
          ... 1 more like these 3 lines
          if (((in && in) && in)) {
            eC_0[(n + c)] = c;
          }
          ... 1 more like these 3 lines
          ... 3 more like these 8 lines
          if (((in && in) && in)) {
            eC_1[(n + c)] = c;
          }
          ... 1 more like these 3 lines
        }
        __syncwarp();
        __syncthreads();
        __pipeline_memcpy_async(&gB[a], &wrap_glb_m2[a], 4);
        __pipeline_memcpy_async(&gB[a], &wrap_glb_m2[a], 4);
        if (in) {
          int32_t r = j % 12;
          int32_t c = j / 12;
          __pipeline_memcpy_async(&gB[(b + (r + (c * 12)))], &wrap_glb_m2[(((r < 8) ? r : 0_i32) + (c * 8))], 4);
        }
        __pipeline_commit();
      }
      __pipeline_wait_prior(0);
    }
  }
}

// Elements side by side in one product, on tcgen05
// packed_rows for cuda sm_100a, multi_element=force, matrix_engine=auto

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
    // launch: 32 lanes x 16 per block = block 32x16x1, 23584 B shared, occupancy grid
    // operands:
    //   m0 40×6(40×6) {0..40}×{0..6} strided
    //   m1 40×8(40×8) {0..40}×{0..8} none
    //   m2 8×6(8×6) {0..8}×{0..6} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[0 * threadIdx.y + 5896];
      float * tcmma_barrier = &totalShrMem[0];
      tensorforge::BulkCursor tcmma_bulk = tensorforge::bulk_arm(tcmma_barrier, threadIdx.x == 0 && threadIdx.y == 0);
      __syncthreads();
      const float *const __restrict__ glb_m1 = &m1[0];
      float * bA = &totalShrMem[4];
      for (int32_t i = (threadIdx.x + (threadIdx.y * 32)); i < 384; i += 512) {
        int32_t n = i / 8;
        int32_t k = i % 8;
        bool in = ((n >= 0) && (n < 40)) && (k < 8);
        float k = glb_m1[(in ? (n + (k * 40)) : 0_i32)];
        int32_t s = (((n / 8) * 64) + ((k / 4) * 32)) + (((n % 8) * 4) + (k % 4));
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, (in ? k : 0.0f));
        bA[s] = (__uint_as_float(u));
        bA[(s + 384)] = (__uint_as_float(l));
      }
      int32_t * tmemSlot = reinterpret_cast<int32_t*>(&totalShrMem[772]);
      uint32_t tmem = tensorforge::tmemAlloc<64>(&tmemSlot[0]);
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
      int32_t tid = slot * 32;
      int32_t tid = threadIdx.x + tid;
      bool issue = tid == 0;
      bool lanes = slot < 4;
      int32_t m = tid + threadIdx.x;
      bool in = m < 96;
      int32_t m = in ? m : 0_i32;
      int32_t m = ((slot % 4) * 32) + threadIdx.x;
      bool in = m < 96;
      int32_t m = in ? m : 0_i32;
      bool mine = (slot / 4) == 0;
      uint64_t b = tensorforge::matrixDescriptor(&bA[0], 0x0000401000080000ull);
      uint64_t b = tensorforge::matrixDescriptor(&bA[384], 0x0000401000080000ull);
      float * gB = &totalShrMem[776];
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
        int64_t * pC = reinterpret_cast<int64_t*>(&totalShrMem[1928]);
        __pipeline_wait_prior(0);
        int64_t p = batchIdActive0 ? (reinterpret_cast<int64_t>(glb_m0)) : 0_i64;
        __syncthreads();
        if (in) {
          pC[slot] = p;
        }
        __syncthreads();
        if (mine) {
          int32_t b = (m / 6) * 72;
          int32_t c = (m % 6) * 12;
          float a = gB[(b + c)];
          float a = gB[(b + (1 + c))];
          ... 6 more like it
          tensorforge::tf32 u{};
          tensorforge::tf32 l{};
          tensorforge::splitFloatTF32(u, l, (in ? a : 0.0f));
          ... 7 more like these 3 lines
          #if defined(TENSORFORGE_TCGEN05)
          asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, ... 5 more, %8};"
          :
          : "r"(tensorforge::tmemWarpAddress(tmem, 48u)), "f"((__uint_as_float(u))), ... 7 more
          : "memory"
          );
          #endif
          tensorforge::tmemWaitSt();
          #if defined(TENSORFORGE_TCGEN05)
          asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, ... 5 more, %8};"
          :
          : "r"(tensorforge::tmemWarpAddress(tmem, 56u)), "f"((__uint_as_float(l))), ... 7 more
          : "memory"
          );
          #endif
          tensorforge::tmemWaitSt();
        }
        tensorforge::tcgen05FenceBefore();
        __syncthreads();
        tensorforge::tcgen05FenceAfter();
        #if defined(TENSORFORGE_TCGEN05)
        asm volatile("{\n.reg .pred e, p;\nsetp.ne.b32 e, %4, 0;\n"
        "@e tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, 0;\n}"
        :
        : "r"(tmem), "r"(tmem + 48u), "l"(b), "n"(0x080c0910u), "r"(static_cast<uint32_t>(issue))
        : "memory"
        );
        #endif
        ... 2 more like these 8 lines
        tensorforge::tcgen05Commit(tcmma_bulk, issue);
        tensorforge::bulk_wait(tcmma_bulk);
        tensorforge::tcgen05FenceAfter();
        float * dstage = &totalShrMem[1960];
        if (lanes) {
          float tm{};
          ... 31 more like it
          #if defined(TENSORFORGE_TCGEN05)
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, ... 29 more, %31}, [%32];"
          : "=f"(tm), "=f"(tm), ... 30 more
          : "r"(tensorforge::tmemWarpAddress(tmem, 0u))
          );
          #endif
          tensorforge::tmemWaitLd();
          int32_t d = m * 41;
          if (in) {
            dstage[d] = tm;
          }
          if (in) {
            dstage[(d + 1)] = tm;
          ... 30 more like these 3 lines
          }
          float tm{};
          ... 7 more like it
          #if defined(TENSORFORGE_TCGEN05)
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, ... 5 more, %7}, [%8];"
          : "=f"(tm), "=f"(tm), ... 6 more
          : "r"(tensorforge::tmemWarpAddress(tmem, 32u))
          );
          #endif
          tensorforge::tmemWaitLd();
          if (in) {
            dstage[(d + 32)] = tm;
          }
          ... 7 more like these 3 lines
        }
        tensorforge::tcgen05FenceBefore();
        __syncthreads();
        for (int32_t c = tid; c < 3840; c += 512) {
          int32_t m = c / 40;
          int32_t n = c % 40;
          float d = dstage[((m * 41) + n)];
          int64_t p = pC[(m / 6)];
          float *const eC_0 = reinterpret_cast<float*>(p);
          if (((n < 40) && (p != 0))) {
            eC_0[(n + ((m % 6) * 40))] = d;
          }
        }
        __syncwarp();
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
      tensorforge::tmemDealloc<64>(tmem);
    }
  }
}

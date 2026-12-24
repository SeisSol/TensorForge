// NVIDIA's matrix cores over one element, in F32 as three of TF32
// gemm_addressing_none_operator for cuda sm_86, tensor_cores=True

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
    // options: tensor_cores=1
    // accuracy: 3xTF32 on NVIDIA's matrix engines (tensor_cores=1), relaxed, below accuracy=ffma: they accumulate with RZ, 4x to 9x FFMA's normwise error on SeisSol's volume from o4 to o14, growing with the contraction
    // launch: 16 lanes x 8 per block = block 16x8x1, 13824 B shared, occupancy grid
    // operands:
    //   m0 16×16(16×16) {0..16}×{0..16} strided
    //   m1 16×16(16×16) {0..16}×{0..16} none ordered
    //   m2 16×16(16×16) {0..16}×{0..16} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[432 * threadIdx.y + 0];
      const float *const __restrict__ glb_m1 = &m1[0];
      float * __restrict__ s0 = &localShrMem0[0];
      size_t batchIdLane0 = threadIdx.y % 2;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 2) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 2) + blockDim.y * (blockIdx.x) : 0u;
      int32_t m = threadIdx.y % 2;
      int32_t m = m * 16;
      int32_t wl = threadIdx.x + m;
      int32_t r = m * -432;
      int32_t lane = threadIdx.x % 16;
      int32_t a = lane + 16;
      ... 6 more like it
      bool g = threadIdx.x < 8;
      int32_t a = (wl % 4) + ((wl / 4) * 8);
      int32_t sw = a ^ ((a >> 3) & 7);
      int32_t at = sw + r;
      int32_t r = r + 432;
      int32_t r = r + 24;
      int32_t at = sw + r;
      int32_t a = a + 4;
      int32_t sw = a ^ ((a >> 3) & 7);
      int32_t at = sw + r;
      int32_t at = sw + r;
      int32_t vlead = (lane + m) * 4;
      int32_t vlead = (lane + ((m + 2) * 16)) * 4;
      bool g = threadIdx.x >= 8;
      int32_t a = wl * 2;
      int32_t sw = a ^ ((a >> 5) & 31);
      int32_t at = sw + r;
      int32_t a = a + 1;
      ... 2 more like these 3 lines
      int32_t sw = a ^ ((a >> 5) & 31);
      int32_t at = sw + r;
      int32_t r = r + 20;
      int32_t at = sw + r;
      ... 3 more like it
      int32_t a = lane * 8;
      int32_t r = m * 20;
      int32_t at = (a ^ ((a >> 5) & 31)) + r;
      int32_t a = a + 1;
      ... 6 more like these 2 lines
      int32_t at = (a ^ ((a >> 5) & 31)) + r;
      int32_t a = lane + 128;
      ... 7 more like it
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      const float *const __restrict__ peel_glb_m2 = &m2[(peel_batchIdActive0 ? row : batchIdGroup0First) * 256 + 0 + m2_extraOffset];
      // s0 = load{g>s}(peel_glb_m2[0, 1])
      #pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        int32_t a = threadIdx.x + (i * 16);
        __pipeline_memcpy_async(&s0[a], &peel_glb_m2[a], 4);
      }
      __pipeline_commit();
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 2) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        const float *const __restrict__ wrap_glb_m2 = &m2[(wrap_batchIdActive0 ? row : groupNext) * 256 + 0 + m2_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        float *const __restrict__ glb_m0 = &m0[batchId0 * 256 + 0 + m0_extraOffset];
        // wait(s0 = load{g>s}(glb_m2[0, 1]));
        __pipeline_wait_prior(0);
        float r0[16]{};
        // ir0 = +(glb_m1 * s0)
        // [(0, 16), (0, 16)] [(0, 16)]
        float ir0[16]{};
        float * btile = &localShrMem0[256];
        float * ctile = &localShrMem0[256];
        __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        float data = s0[lane];
        float data = s0[a];
        ... 6 more like it
        float c{};
        ... 15 more like it
        __syncwarp();
        if (g) {
          int32_t a = threadIdx.x % 8;
          int32_t r = m * 24;
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
          int32_t a = a + 8;
          ... 6 more like these 2 lines
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
        }
        __syncwarp();
        float b = btile[at];
        ... 3 more like it
        tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&glb_m1[vlead];
        tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&glb_m1[vlead];
        float a = data[0];
        ... 3 more like it
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, (data[0]));
        ... 3 more like these 3 lines
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, b);
        ... 3 more like these 3 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), ... 4 more
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), "r"(u), "r"(u), "r"(l), "r"(l)
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(l), "r"(l), "r"(l), "r"(l), "r"(u), "r"(u)
        );
        ... 1 more like these 5 lines
        __syncwarp();
        if (g) {
          int32_t a = (threadIdx.x - 8) % 8;
          int32_t r = m * 24;
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
          int32_t a = a + 8;
          ... 6 more like these 2 lines
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
        }
        __syncwarp();
        float b = btile[at];
        ... 3 more like it
        tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&glb_m1[vlead];
        float a = data[0];
        ... 3 more like it
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, a);
        ... 3 more like these 3 lines
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, b);
        ... 3 more like these 3 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), ... 4 more
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), "r"(u), "r"(u), "r"(l), "r"(l)
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(l), "r"(l), "r"(l), "r"(l), "r"(u), "r"(u)
        );
        ... 1 more like these 5 lines
        float c{};
        ... 15 more like it
        __syncwarp();
        ctile[at] = c;
        ... 7 more like it
        __syncwarp();
        float data = ctile[at];
        c = data;
        ... 7 more like these 2 lines
        ... 1 more like these 7 lines
        __syncwarp();
        ir0[0] = c;
        ... 7 more like it
        float data = s0[a];
        ... 7 more like it
        float c{};
        ... 15 more like it
        __syncwarp();
        if (g) {
          int32_t a = threadIdx.x % 8;
          int32_t r = m * 24;
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
          int32_t a = a + 8;
          ... 6 more like these 2 lines
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
        }
        __syncwarp();
        float b = btile[at];
        ... 3 more like it
        tensorforge::VectorT<float, 4> data = *(tensorforge::VectorRelaxedT<float, 4>*)&glb_m1[vlead];
        float a = data[0];
        ... 3 more like it
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, a);
        ... 3 more like these 3 lines
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, b);
        ... 3 more like these 3 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), ... 4 more
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), "r"(u), "r"(u), "r"(l), "r"(l)
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(l), "r"(l), "r"(l), "r"(l), "r"(u), "r"(u)
        );
        ... 1 more like these 5 lines
        __syncwarp();
        if (g) {
          int32_t a = (threadIdx.x - 8) % 8;
          int32_t r = m * 24;
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
          int32_t a = a + 8;
          ... 6 more like these 2 lines
          btile[((a ^ ((a >> 3) & 7)) + r)] = data;
        }
        __syncwarp();
        float b = btile[at];
        ... 3 more like it
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, a);
        ... 3 more like these 3 lines
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, b);
        ... 3 more like these 3 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), ... 4 more
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(u), "r"(u), "r"(u), "r"(u), "r"(l), "r"(l)
        );
        ... 1 more like these 5 lines
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
        : "r"(l), "r"(l), "r"(l), "r"(l), "r"(u), "r"(u)
        );
        ... 1 more like these 5 lines
        float c{};
        ... 15 more like it
        __syncwarp();
        ctile[at] = c;
        ... 7 more like it
        __syncwarp();
        float data = ctile[at];
        c = data;
        ... 7 more like these 2 lines
        ... 1 more like these 7 lines
        __syncwarp();
        ir0[8] = c;
        ... 7 more like it
        // r0 = ir0
        // glb_m0 = store{r>g}(r0);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data = ir0[i1];
            if (batchIdActive0) {
              glb_m0[((lane + (i0 * 16)) + (i1 * 16))] = data;
            }
          }
        }
        __syncwarp(0x0000ffffu << (threadIdx.y % 2 * 16));
        // s0 = load{g>s}(wrap_glb_m2[0, 1])
        #pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          int32_t a = threadIdx.x + (i * 16);
          __pipeline_memcpy_async(&s0[a], &wrap_glb_m2[a], 4);
        }
        __pipeline_commit();
      }
      __pipeline_wait_prior(0);
    }
  }
}

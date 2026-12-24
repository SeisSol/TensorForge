// A sum into the output, by atomic additions
// gemm_add_accumulate for hip gfx90a

__global__ void
__launch_bounds__(256)
 kernel_kernel(
     tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0,
     size_t m0_extraOffset,
     tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m1,
     size_t m1_extraOffset,
     tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2,
     size_t m2_extraOffset,
     size_t numElements0,
     tensorforge::SpacePtrRestrict<const unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 16 lanes (12 active) x 16 per block = block 16x16x1, 1024 B shared, occupancy grid
    // operands:
    //   m0 12×8(12×8) {0..12}×{0..8} strided
    //   m1 12×16(12×16) {0..12}×{0..16} strided
    //   m2 16×8(16×8) {0..16}×{0..8} strided
    // operations:
    //   m0[i,j] += m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 0];
      size_t batchIdLane0 = threadIdx.y % 4;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) : 0u;
      int32_t lead = threadIdx.x % 16;
      bool g = lead < 12;
      float r0[16]{};
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[(peel_batchIdActive0 ? row : batchIdGroup0First) * 192 + 0 + m1_extraOffset];
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t i1 = 0; i1 < 16; ++i1) {
        float data = g ? (__builtin_nontemporal_load(&peel_glb_m1[(lead + (i1 * 12))])) : (0.0f);
        r0[i1] = data;
      }
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[(wrap_batchIdActive0 ? row : groupNext) * 192 + 0 + m1_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[batchId0 * 96 + 0 + m0_extraOffset];
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[batchId0 * 128 + 0 + m2_extraOffset];
        float r1[8]{};
        // r1 = load{g>r}(glb_m2);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          int32_t lead = lead + (i0 * 16);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 8; ++i1) {
            float data = __builtin_nontemporal_load(&glb_m2[(lead + (i1 * 16))]);
            r1[(i0 + i1)] = data;
          }
        }
        float r2[8]{};
        // r2 = load{g>r}(glb_m0);
        float r3[8]{};
        // ir3 = +(r0 * r1)
        // [(0, 12), (0, 8)] [(0, 16)]
        float ir3[8]{};
        float data = r1[0];
        ... 3 more like it
        float tp{};
        ... 3 more like it
        tensorforge::transpose4x4b32Fused(tp, tp, tp, tp, data, data, data, data);
        tensorforge::VectorT<float, 4> acc{};
        float data = r0[0];
        ... 3 more like it
        tensorforge::VectorT<float, 4> acc = __builtin_amdgcn_mfma_f32_4x4x1f32(tp, data, acc, 2, 0, 0);
        ... 3 more like it
        ... 2 more like these 4 lines
        float data = r0[12];
        ... 3 more like it
        // r0 = load{g>r}(wrap_glb_m1);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 16; ++i1) {
          float data = g ? (__builtin_nontemporal_load(&wrap_glb_m1[(lead + (i1 * 12))])) : (0.0f);
          r0[i1] = data;
        }
        tensorforge::VectorT<float, 4> acc = __builtin_amdgcn_mfma_f32_4x4x1f32(tp, data, acc, 2, 3, 0);
        ... 3 more like it
        ir3[0] = (acc[0]);
        ... 3 more like it
        float data = r1[4];
        ... 3 more like it
        float tp{};
        ... 3 more like it
        tensorforge::transpose4x4b32Fused(tp, tp, tp, tp, data, data, data, data);
        tensorforge::VectorT<float, 4> acc{};
        tensorforge::VectorT<float, 4> acc = __builtin_amdgcn_mfma_f32_4x4x1f32(tp, data, acc, 2, 0, 0);
        ... 15 more like it
        ir3[4] = (acc[0]);
        ... 3 more like it
        // r3 = ir3 + r2
        // glb_m0 = store{r>g}(r3);
        if (g) {
          #pragma unroll
          for (int32_t i1 = 0; i1 < 8; ++i1) {
            float data = ir3[i1];
            if (batchIdActive0) {
              __builtin_amdgcn_global_atomic_fadd_f32(&glb_m0[(lead + (i1 * 12))], data);
            }
          }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      }
    }
  }
}

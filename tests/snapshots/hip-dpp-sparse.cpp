// A product with a sparse operand, by DPP in waves of 64
// gemm_sparse_band_B for hip gfx90a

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
    // launch: 16 lanes x 16 per block = block 16x16x1, 1024 B shared, occupancy grid
    // operands:
    //   m0 16×16(16×16) {0..16}×{0..16} strided
    //   m1 16×16(16×16) {0..16}×{0..16} strided
    //   m2 16×16(16×16) {0..16}×{0..16} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 0];
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      float r0[16]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[batchId1 * 256 + 0 + m1_extraOffset];
      int32_t lead = threadIdx.x % 16;
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t i0 = 0; i0 < 1; ++i0) {
        int32_t lead = lead + (i0 * 16);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 16; ++i1) {
          float data = __builtin_nontemporal_load(&peel_glb_m1[(lead + (i1 * 16))]);
          r0[(i0 + i1)] = data;
        }
      }
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[batchId1 * 256 + 0 + m1_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[batchId0 * 256 + 0 + m0_extraOffset];
          tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[batchId0 * 46 + 0 + m2_extraOffset];
          float r1[16]{};
          // r1 = load{g>r}(glb_m2);
          float lin = glb_m2[0 + threadIdx.x * 1];
          float lin = glb_m2[16 + threadIdx.x * 1];
          float lin = glb_m2[32 + ((threadIdx.x * 1) < 14 ? (threadIdx.x * 1) : 14 - 1)];
          float r2[16]{};
          // ir2 = +(r0 * r1)
          // [(0, 16), (0, 16)] [(0, 16)]
          float ir2[16]{};
          float data = r0[0];
          ... 15 more like it
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = __builtin_nontemporal_load(&wrap_glb_m1[(lead + (i1 * 16))]);
              r0[(i0 + i1)] = data;
            }
          }
          float acc{};
          ... 15 more like it
          asm("s_nop 1\n\t"
          "v_fmac_f32_dpp %0, %11, %12 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          ... 31 more like it
          : "+&v"(acc), "+&v"(acc), ... 9 more
          : "v"(lin), "v"(data), ... 5 more, "v"(lin), "v"(data), ... 5 more
          );
          asm("s_nop 1\n\t"
          "v_fmac_f32_dpp %0, %5, %6 row_newbcast:0 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
          ... 13 more like it
          : "+&v"(acc), "+&v"(acc), ... 3 more
          : "v"(lin), "v"(data), ... 5 more
          );
          ir2[0] = acc;
          ... 15 more like it
          // r2 = ir2
          // glb_m0 = store{r>g}(r2);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = ir2[i1];
              glb_m0[(lead + (i1 * 16))] = data;
            }
          }
          __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        }
        else {
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t i0 = 0; i0 < 1; ++i0) {
            int32_t lead = lead + (i0 * 16);
            #pragma unroll
            for (int32_t i1 = 0; i1 < 16; ++i1) {
              float data = __builtin_nontemporal_load(&wrap_glb_m1[(lead + (i1 * 16))]);
              r0[(i0 + i1)] = data;
            }
          }
        }
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
    }
  }
}

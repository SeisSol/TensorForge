// A product without matrix cores, by DPP in waves of 32
// wide_cascade_tail for hip gfx1100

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
    // launch: 32 lanes (24 active) x 8 per block = block 32x8x1, 1024 B shared, occupancy grid
    // operands:
    //   m0 24×9(24×9) {0..24}×{0..9} strided
    //   m1 24×24(24×24) {0..24}×{0..24} strided
    //   m2 24×9(24×9) {0..24}×{0..9} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      const unsigned tfMult = tensorforge::wave_uniform<32, unsigned>(threadIdx.y);
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[32 * tfMult + 0];
      size_t batchId1 = ((tfMult + blockDim.y * (blockIdx.x)) < numElements0) ? (tfMult + blockDim.y * (blockIdx.x)) : 0u;
      float r0[24]{};
      const uint32_t flagWordFirst = flags0 == nullptr ? 1 : flags0[batchId1];
      size_t flagSecondAhead = batchId1 + (gridDim.x * blockDim.y);
      const uint32_t flagWordSecond = flags0 == nullptr ? 1 : flags0[((flagSecondAhead < numElements0) ? flagSecondAhead : batchId1)];
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[batchId1 * 576 + 0 + m1_extraOffset];
      int32_t lead = threadIdx.x % 32;
      bool g = lead < 24;
      // r0 = load{g>r}(peel_glb_m1);
      #pragma unroll
      for (int32_t i1 = 0; i1 < 24; ++i1) {
        float data = g ? (__builtin_nontemporal_load(&peel_glb_m1[(lead + (i1 * 24))])) : (0.0f);
        r0[i1] = data;
      }
      uint32_t flagWord = flagWordFirst;
      uint32_t flagWordNext = flagWordSecond;
      for (size_t batchId0 = (tfMult + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m1[batchId1 * 576 + 0 + m1_extraOffset];
        size_t flagAheadAhead = batchId1 + (gridDim.x * blockDim.y);
        const uint32_t flagWordAhead = flags0 == nullptr ? 1 : flags0[((flagAheadAhead < numElements0) ? flagAheadAhead : batchId1)];
        const bool allowed = static_cast<bool>(flagWord);
        if (allowed) {
          tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[batchId0 * 216 + 0 + m0_extraOffset];
          tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[batchId0 * 216 + 0 + m2_extraOffset];
          float r1[9]{};
          // r1 = load{g>r}(glb_m2);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 9; ++i1) {
            float data = g ? (__builtin_nontemporal_load(&glb_m2[(lead + (i1 * 24))])) : (0.0f);
            r1[i1] = data;
          }
          float r2[9]{};
          // ir2 = +(r0 * r1)
          // [(0, 24), (0, 9)] [(0, 24)]
          float ir2[9]{};
          float data = r0[0];
          ... 23 more like it
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 24; ++i1) {
            float data = g ? (__builtin_nontemporal_load(&wrap_glb_m1[(lead + (i1 * 24))])) : (0.0f);
            r0[i1] = data;
          }
          float acc{};
          ... 8 more like it
          float data = r1[0];
          ... 8 more like it
          float bc = tensorforge::broadcast<32, 16, 0>(data);
          tensorforge::fmacdpp16<0>(acc, bc, data);
          ... 17 more like these 3 lines
          ... 7 more like it
          ir2[0] = acc;
          ... 8 more like it
          // r2 = ir2
          // glb_m0 = store{r>g}(r2);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              float data = ir2[i1];
              glb_m0[(lead + (i1 * 24))] = data;
            }
          }
          __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        }
        else {
          // r0 = load{g>r}(wrap_glb_m1);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 24; ++i1) {
            float data = g ? (__builtin_nontemporal_load(&wrap_glb_m1[(lead + (i1 * 24))])) : (0.0f);
            r0[i1] = data;
          }
        }
        flagWord = flagWordNext;
        flagWordNext = flagWordAhead;
      }
    }
  }
}

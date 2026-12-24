// An operand of all elements, copied once for a block
// gemm_addressing_none_operator for hip gfx90a

__global__ void
__launch_bounds__(256)
 kernel_kernel(
     tensorforge::SpacePtr<float, tensorforge::GlobalMemspace> m0,
     size_t m0_extraOffset,
     tensorforge::SpacePtr<const float, tensorforge::ConstantMemspace> m1,
     tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m2,
     size_t m2_extraOffset,
     size_t numElements0,
     tensorforge::SpacePtrRestrict<const unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 16 lanes x 16 per block = block 16x16x1, 2048 B shared, occupancy grid
    // operands:
    //   m0 16×16(16×16) {0..16}×{0..16} strided
    //   m1 16×16(16×16) {0..16}×{0..16} none ordered
    //   m2 16×16(16×16) {0..16}×{0..16} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[16 * threadIdx.y + 256];
      tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace> const ptr_glb_m1 = (tensorforge::SpacePtrRestrict<const float, tensorforge::ConstantMemspace>)&m1[0];
      float * __restrict__ glb_m1 = &totalShrMem[0];
      // glb_m1 = load{g>s}(ptr_glb_m1[0, 1])
      float ld = ptr_glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0];
      glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 0] = ld;
      __syncthreads();
      size_t batchIdLane0 = threadIdx.y % 4;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) : 0u;
      int32_t lead = threadIdx.x % 16;
      int32_t vlead = (lead + ((threadIdx.y % 4) * 16)) * 4;
      float r0[16]{};
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const peel_glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[(peel_batchIdActive0 ? row : batchIdGroup0First) * 256 + 0 + m2_extraOffset];
      // r0 = load{g>r}(peel_glb_m2);
      #pragma unroll
      for (int32_t i0 = 0; i0 < 1; ++i0) {
        int32_t lead = lead + (i0 * 16);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 16; ++i1) {
          float data = __builtin_nontemporal_load(&peel_glb_m2[(lead + (i1 * 16))]);
          r0[(i0 + i1)] = data;
        }
      }
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const wrap_glb_m2 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m2[(wrap_batchIdActive0 ? row : groupNext) * 256 + 0 + m2_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<float, tensorforge::GlobalMemspace>)&m0[batchId0 * 256 + 0 + m0_extraOffset];
        float r1[16]{};
        // ir1 = +(glb_m1 * r0)
        // [(0, 16), (0, 16)] [(0, 16)]
        float ir1[16]{};
        float data = r0[0];
        ... 15 more like it
        // r0 = load{g>r}(wrap_glb_m2);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          int32_t lead = lead + (i0 * 16);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data = __builtin_nontemporal_load(&wrap_glb_m2[(lead + (i1 * 16))]);
            r0[(i0 + i1)] = data;
          }
        }
        tensorforge::transpose16x16b32(data, data, ... 13 more, data);
        tensorforge::VectorT<float, 16> acc{};
        tensorforge::VectorT<float, 4> data = *(tensorforge::VectorT<float, 4>*)&glb_m1[vlead];
        float el = data[0];
        tensorforge::VectorT<float, 16> acc = __builtin_amdgcn_mfma_f32_16x16x1f32(data, el, acc, 0, 0, 4);
        ... 3 more like these 2 lines
        ... 12 more like it
        float el = acc[0];
        float el = acc[4];
        float sw = tensorforge::swap<32>(el);
        ... 1 more like these 3 lines
        ir1[0] = (tensorforge::dppUpdate<228, 8, 15, false>((tensorforge::swap<64>(sw)), (tensorforge::dppUpdate<228, 4, 15, false>((tensorforge::swap<64>(el)), (tensorforge::dppUpdate<228, 2, 15, false>(sw, (tensorforge::dppUpdate<228, 1, 15, false>(el, el))))))));
        ... 3 more like these 5 lines
        float sw = tensorforge::swap<32>(el);
        float sw = tensorforge::swap<32>(el);
        ir1[4] = (tensorforge::dppUpdate<228, 8, 15, false>((tensorforge::swap<64>(el)), (tensorforge::dppUpdate<228, 4, 15, false>((tensorforge::swap<64>(sw)), (tensorforge::dppUpdate<228, 2, 15, false>(el, (tensorforge::dppUpdate<228, 1, 15, false>(sw, sw))))))));
        ... 3 more like these 3 lines
        float sw = tensorforge::swap<64>(el);
        ir1[8] = (tensorforge::dppUpdate<228, 8, 15, false>(sw, (tensorforge::dppUpdate<228, 4, 15, false>(el, (tensorforge::dppUpdate<228, 2, 15, false>((tensorforge::swap<64>(sw)), (tensorforge::dppUpdate<228, 1, 15, false>(sw, sw))))))));
        ... 3 more like these 2 lines
        float sw = tensorforge::swap<64>(sw);
        ir1[12] = (tensorforge::dppUpdate<228, 8, 15, false>(el, (tensorforge::dppUpdate<228, 4, 15, false>(sw, (tensorforge::dppUpdate<228, 2, 15, false>((tensorforge::swap<64>(el)), (tensorforge::dppUpdate<228, 1, 15, false>(sw, sw))))))));
        ... 3 more like these 2 lines
        // r1 = ir1
        // glb_m0 = store{r>g}(r1);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          #pragma unroll
          for (int32_t i1 = 0; i1 < 16; ++i1) {
            float data = ir1[i1];
            if (batchIdActive0) {
              glb_m0[((lead + (i0 * 16)) + (i1 * 16))] = data;
            }
          }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      }
    }
  }
}

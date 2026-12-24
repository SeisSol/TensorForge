// Four elements stacked along one matrix instruction, in F64
// stacked_ragged_f64 for hip gfx90a

__global__ void
__launch_bounds__(256)
 kernel_kernel(
     tensorforge::SpacePtr<double, tensorforge::GlobalMemspace> m0,
     size_t m0_extraOffset,
     tensorforge::SpacePtr<const double, tensorforge::ConstantMemspace> m1,
     tensorforge::SpacePtr<const double, tensorforge::GlobalMemspace> m2,
     size_t m2_extraOffset,
     size_t numElements0,
     tensorforge::SpacePtrRestrict<const unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: amd_matrix_k4=1,lanes_per_mult=16
    // launch: 16 lanes (48 active) x 16 per block = block 16x16x1, 11264 B shared, occupancy grid
    // operands:
    //   m0 48×8(48×8) {0..48}×{0..8} strided
    //   m1 48×24(48×24) {0..48}×{0..24} none
    //   m2 24×8(24×8) {0..24}×{0..8} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<double*>(totalShrMemPtr);
      double* localShrMem0 = &totalShrMem[16 * threadIdx.y + 1152];
      tensorforge::SpacePtrRestrict<const double, tensorforge::ConstantMemspace> const ptr_glb_m1 = (tensorforge::SpacePtrRestrict<const double, tensorforge::ConstantMemspace>)&m1[0];
      double * __restrict__ glb_m1 = &totalShrMem[0];
      // glb_m1 = load{g>s}(ptr_glb_m1[0, 1])
      tensorforge::VectorT<double, 2> ld = *(tensorforge::VectorRelaxedT<double, 2>*)&ptr_glb_m1[0 + 0 + 2 * (threadIdx.x + threadIdx.y * blockDim.x) + 0];
      *(tensorforge::VectorT<double, 2>*)&glb_m1[0 + 0 + 2 * (threadIdx.x + threadIdx.y * blockDim.x) + 0] = ld;
      ... 1 more like these 2 lines
      if ((threadIdx.x + (threadIdx.y * 16)) < 128) {
        double ld = ptr_glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 1024];
        glb_m1[0 + 0 + 1 * (threadIdx.x + threadIdx.y * blockDim.x) + 1024] = ld;
      }
      __syncthreads();
      size_t batchIdLane0 = threadIdx.y % 4;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x) : 0u;
      int32_t lead = threadIdx.x % 16;
      int32_t lead = lead + 16_i32;
      bool g = lead < 8;
      int32_t m = threadIdx.y % 4;
      int32_t c = threadIdx.x / 4;
      int32_t src = ((threadIdx.x % 4) * 16) + m;
      bool g = c == 2;
      ... 2 more like it
      int32_t r = m * 48;
      int32_t a = lead + r;
      int32_t a = lead + r;
      int32_t a = (lead + 32_i32) + r;
      int32_t src = src + 4;
      int32_t a = a + 192;
      ... 2 more like it
      ... 2 more like these 3 lines
      double r0[16]{};
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      tensorforge::SpacePtrRestrict<const double, tensorforge::GlobalMemspace> const peel_glb_m2 = (tensorforge::SpacePtrRestrict<const double, tensorforge::GlobalMemspace>)&m2[(peel_batchIdActive0 ? row : batchIdGroup0First) * 192 + 0 + m2_extraOffset];
      // r0 = load{g>r}(peel_glb_m2);
      #pragma unroll
      for (int32_t i0 = 0; i0 < 1; ++i0) {
        int32_t lead = lead + (i0 * 16);
        #pragma unroll
        for (int32_t i1 = 0; i1 < 8; ++i1) {
          double data = __builtin_nontemporal_load(&peel_glb_m2[(lead + (i1 * 24))]);
          r0[(i0 + (i1 * 2))] = data;
        }
      }
      #pragma unroll
      for (int32_t i1 = 0; i1 < 8; ++i1) {
        double data = g ? (__builtin_nontemporal_load(&peel_glb_m2[(lead + (i1 * 24))])) : (0.0);
        r0[(1 + (i1 * 2))] = data;
      }
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 4) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        tensorforge::SpacePtrRestrict<const double, tensorforge::GlobalMemspace> const wrap_glb_m2 = (tensorforge::SpacePtrRestrict<const double, tensorforge::GlobalMemspace>)&m2[(wrap_batchIdActive0 ? row : groupNext) * 192 + 0 + m2_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        __builtin_amdgcn_sched_barrier(0);
        tensorforge::SpacePtrRestrict<double, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<double, tensorforge::GlobalMemspace>)&m0[batchId0 * 384 + 0 + m0_extraOffset];
        double r1[24]{};
        // ir1 = +(glb_m1 * r0)
        // [(0, 48), (0, 8)] [(0, 24)]
        double ir1[24]{};
        tensorforge::VectorT<double, 4> acc{};
        ... 5 more like it
        double data = r0[0];
        double ga = tensorforge::gather<64>(data, src);
        ... 3 more like these 2 lines
        double af = g ? ga : (g ? ga : (g ? ga : ga));
        ... 1 more like these 4 lines
        double data = glb_m1[a];
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        ... 2 more like these 3 lines
        double ga = tensorforge::gather<64>(data, src);
        ... 3 more like it
        ... 2 more like these 8 lines
        double af = g ? ga : (g ? ga : (g ? ga : ga));
        ... 1 more like these 3 lines
        double data = glb_m1[a];
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        ... 2 more like these 3 lines
        double data = r0[1];
        double ga = tensorforge::gather<64>(data, src);
        ... 3 more like these 2 lines
        double af = g ? ga : (g ? ga : (g ? ga : ga));
        double data = r0[9];
        double ga = tensorforge::gather<64>(data, src);
        ... 2 more like these 2 lines
        double data = r0[15];
        // r0 = load{g>r}(wrap_glb_m2);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 1; ++i0) {
          int32_t lead = lead + (i0 * 16);
          #pragma unroll
          for (int32_t i1 = 0; i1 < 8; ++i1) {
            double data = __builtin_nontemporal_load(&wrap_glb_m2[(lead + (i1 * 24))]);
            r0[(i0 + (i1 * 2))] = data;
          }
        }
        #pragma unroll
        for (int32_t i1 = 0; i1 < 8; ++i1) {
          double data = g ? (__builtin_nontemporal_load(&wrap_glb_m2[(lead + (i1 * 24))])) : (0.0);
          r0[(1 + (i1 * 2))] = data;
        }
        double ga = tensorforge::gather<64>(data, src);
        double af = g ? ga : (g ? ga : (g ? ga : ga));
        double data = glb_m1[a];
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        ... 2 more like these 3 lines
        double ga = tensorforge::gather<64>(data, src);
        ... 3 more like it
        double af = g ? ga : (g ? ga : (g ? ga : ga));
        ... 1 more like these 3 lines
        double data = glb_m1[a];
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        tensorforge::VectorT<double, 4> acc = __builtin_amdgcn_mfma_f64_16x16x4f64(af, data, acc, 0, 0, 0);
        ... 2 more like these 3 lines
        ir1[0] = (acc[0]);
        ... 23 more like it
        // r1 = ir1
        // glb_m0 = store{r>g}(r1);
        #pragma unroll
        for (int32_t i0 = 0; i0 < 3; ++i0) {
          #pragma unroll
          for (int32_t i1 = 0; i1 < 8; ++i1) {
            double data = ir1[(i0 + (i1 * 3))];
            if (batchIdActive0) {
              glb_m0[((lead + (i0 * 16)) + (i1 * 48))] = data;
            }
          }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      }
    }
  }
}

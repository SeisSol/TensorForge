// A float operand in a product of doubles
// widen_then_ml for hip gfx1250

__global__ void
__launch_bounds__(256)
 kernel_kernel(
     tensorforge::SpacePtr<const float, tensorforge::GlobalMemspace> m0,
     size_t m0_extraOffset,
     tensorforge::SpacePtr<double, tensorforge::GlobalMemspace> m1,
     size_t m1_extraOffset,
     tensorforge::SpacePtr<const double, tensorforge::ConstantMemspace> m2,
     size_t numElements0,
     tensorforge::SpacePtrRestrict<const unsigned, tensorforge::GlobalMemspace> flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 32 lanes (20 active) x 8 per block = block 32x8x1, 2816 B shared, occupancy grid
    // operands:
    //   m0 10×9(10×9) {0..10}×{0..9} strided
    //   m1 20×9(20×9) {0..20}×{0..9} strided
    //   m2 20×10(20×10) {0..20}×{0..10} none
    // operations:
    //   wide = copy(I)
    //   m1[i,j] = m2[i,k] × t0[k,j]
    {
      const unsigned tfMult = tensorforge::wave_uniform<32, unsigned>(threadIdx.y);
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[32 * tfMult + 448];
      size_t batchId1 = ((tfMult + blockDim.y * (blockIdx.x)) < numElements0) ? (tfMult + blockDim.y * (blockIdx.x)) : 0u;
      tensorforge::SpacePtrRestrict<const double, tensorforge::ConstantMemspace> const ptr_glb_m2 = (tensorforge::SpacePtrRestrict<const double, tensorforge::ConstantMemspace>)&m2[0];
      double * __restrict__ glb_m2 = reinterpret_cast<double*>(&totalShrMem[0]);
      // glb_m2 = load{g>s}(ptr_glb_m2[0, 1])
      if ((threadIdx.x + (tfMult * 32)) < 200) {
        double ld = ptr_glb_m2[0 + 0 + 1 * (threadIdx.x + tfMult * blockDim.x) + 0];
        glb_m2[0 + 0 + 1 * (threadIdx.x + tfMult * blockDim.x) + 0] = ld;
      }
      __syncthreads();
      for (size_t batchId0 = (tfMult + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const bool allowed = flags0 == nullptr ? true : static_cast<bool>(flags0[batchId0]);
        if (allowed) {
          tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace> const glb_m0 = (tensorforge::SpacePtrRestrict<const float, tensorforge::GlobalMemspace>)&m0[batchId0 * 90 + 0 + m0_extraOffset];
          tensorforge::SpacePtrRestrict<double, tensorforge::GlobalMemspace> const glb_m1 = (tensorforge::SpacePtrRestrict<double, tensorforge::GlobalMemspace>)&m1[batchId0 * 180 + 0 + m1_extraOffset];
          double r0[9]{};
          // r0 = copy(glb_m0)
          int32_t lead = threadIdx.x % 32;
          bool g = lead < 10;
          if (g) {
            #pragma unroll
            for (int32_t k1 = 0; k1 < 9; ++k1) {
              float data = glb_m0[(lead + (k1 * 10))];
              r0[k1] = data;
            }
          }
          // s0 = store{r>s}(localShrMem0, r0);
          double r1[9]{};
          // r1 = load{g>r}(s0);
          double r2[9]{};
          // ir2 = +(glb_m2 * r1)
          // [(0, 20), (0, 9)] [(0, 10)]
          double ir2[9]{};
          double data = r0[0];
          ... 8 more like it
          double acc{};
          ... 8 more like it
          double bc = tensorforge::broadcast<32, 1, 0>(data);
          ... 7 more like it
          double data = glb_m2[lead];
          acc += ((tensorforge::broadcast<32, 1, 0>(data)) * data);
          acc += (bc * data);
          ... 7 more like it
          tensorforge::pin(acc);
          ... 8 more like it
          double bc = tensorforge::broadcast<32, 1, 1>(data);
          ... 7 more like it
          double data = glb_m2[(lead + 20)];
          ... 8 more like these 8 lines
          acc += ((tensorforge::broadcast<32, 1, 9>(data)) * data);
          acc += (bc * data);
          ... 7 more like it
          tensorforge::pin(acc);
          ... 8 more like it
          ir2[0] = acc;
          ... 8 more like it
          // r2 = ir2
          bool g = lead < 20;
          // glb_m1 = store{r>g}(r2);
          if (g) {
            #pragma unroll
            for (int32_t i1 = 0; i1 < 9; ++i1) {
              double data = ir2[i1];
              glb_m1[(lead + (i1 * 20))] = data;
            }
          }
          __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        }
      }
    }
  }
}

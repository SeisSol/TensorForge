// A sum over the axis the lanes run along, read by a product
// mixed_red_lead_then_ml for cuda sm_86

__global__ void
__launch_bounds__(128, 1)
 kernel_kernel(
     const float * m0,
     size_t m0_extraOffset,
     float * m1,
     size_t m1_extraOffset,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: default
    // launch: 32 lanes x 4 per block = block 32x4x1, 0 B shared, occupancy grid
    // operands:
    //   m0 24×6(24×6) {0..24}×{0..6} strided
    //   m1 6(6) {0..6} strided
    // operations:
    //   TMP = +(A, dims=[0])
    //   m1[i] = t0[i]
    {
      size_t batchId1 = ((threadIdx.y + blockDim.y * (blockIdx.x)) < numElements0) ? (threadIdx.y + blockDim.y * (blockIdx.x)) : 0u;
      for (size_t batchId0 = (threadIdx.y + blockDim.y * (blockIdx.x)); batchId0 < numElements0; batchId0 += (gridDim.x * blockDim.y)) {
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const bool allowed = flags0 == nullptr ? true : static_cast<bool>(flags0[batchId0]);
        if (allowed) {
          float own_s0[1]{};
          const float *const __restrict__ glb_m0 = &m0[batchId0 * 144 + 0 + m0_extraOffset];
          float *const __restrict__ glb_m1 = &m1[batchId0 * 6 + 0 + m1_extraOffset];
          float r0[1]{};
          // r0 = +(glb_m0, dims=[0])
          int32_t lead = threadIdx.x % 32;
          bool own = lead < 24;
          float sel0;
          if (own) {
            float data = glb_m0[lead];
            sel0 = data;
          }
          else {
            sel0 = 0.0f;
          }
          float red = tensorforge::reduction<tensorforge::ReductionOperation<float, tensorforge::Operation::Add>, 32, 1, float>(sel0);
          if (threadIdx.x == 0) {
            r0[0] = red;
          }
          float sel0;
          if (own) {
            float data = glb_m0[(lead + 24)];
          ... 4 more like these 12 lines
            sel0 = data;
          }
          else {
            sel0 = 0.0f;
          }
          float red = tensorforge::reduction<tensorforge::ReductionOperation<float, tensorforge::Operation::Add>, 32, 1, float>(sel0);
          if (threadIdx.x == 5) {
            r0[0] = red;
          }
          // s0 = store{r>s}(localShrMem0, r0);
          bool g = lead < 6;
          if (g) {
            float data = r0[0];
            own_s0[0] = data;
          }
          float r1[1]{};
          // r1 = load{g>r}(s0);
          if (g) {
            float data = own_s0[0];
            r1[0] = data;
          }
          float r2[1]{};
          // ir2 = +(r1)
          // [(0, 6)] []
          float ir2[1]{};
          float data = r1[0];
          // r2 = ir2
          // glb_m1 = store{r>g}(r2);
          if (g) {
            glb_m1[lead] = data;
          }
          __syncwarp();
        }
      }
    }
  }
}

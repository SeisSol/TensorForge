// An element to a lane
// elastic-linearck-o3-s gpu_volume for cuda sm_90, multi_element=force, multi_element_fma=lanes

__global__ void
__launch_bounds__(96, 1)
 kernel_kernel(
     const float *const * __restrict__ m0,
     size_t m0_extraOffset,
     const float *const * __restrict__ m1,
     size_t m1_extraOffset,
     float *const * __restrict__ m2,
     size_t m2_extraOffset,
     const float * m3,
     const float *const * __restrict__ m4,
     size_t m4_extraOffset,
     const float * m5,
     const float *const * __restrict__ m6,
     size_t m6_extraOffset,
     const float * m7,
     size_t numElements0,
     const unsigned * __restrict__ flags0) {
  extern __shared__ char totalShrMemPtr[];
   {
    using namespace tensorforge::literals;
    // options: multi_element=force,multi_element_fma=lanes
    // launch: 32 lanes x 3 per block = block 32x3x1, 0 B shared, occupancy grid
    // operands:
    //   m0 16×9(16×9) {0..16}×{0..9} pointer_based
    //   m1 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m2 16×9(16×9) {0..16}×{0..9} pointer_based
    //   m3 16×10(16×4) {0..16}×{0..4} none
    //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m5 16×10(16×4) {0..16}×{0..4} none
    //   m6 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m7 16×10(16×4) {0..16}×{0..4} none
    // operations:
    //   t0[i,j]@{0..4}×{0..9} = m0[i,k]@{0..4}×{0..9} × m1[k,j]
    //   m2[i,j]@{1..8}×{0..9} += m3[i,k]@{1..8}×{0..4} × t0[k,j]@{0..4}×{0..9}
    //   t1[i,j]@{0..4}×{0..9} = m0[i,k]@{0..4}×{0..9} × m4[k,j]
    //   m2[i,j]@{1..9}×{0..9} += m5[i,k]@{1..9}×{0..4} × t1[k,j]@{0..4}×{0..9}
    //   t2[i,j]@{0..4}×{0..9} = m0[i,k]@{0..4}×{0..9} × m6[k,j]
    //   m2[i,j]@{1..10}×{0..9} += m7[i,k]@{1..10}×{0..4} × t2[k,j]@{0..4}×{0..9}
    {
      const float *const __restrict__ glb_m3 = &m3[0];
      const float *const __restrict__ glb_m5 = &m5[0];
      const float *const __restrict__ glb_m7 = &m7[0];
      const auto batchIdLane0 = threadIdx.x;
      __syncwarp();
      for (size_t batchIdGroup0 = 32 * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * 32)) {
        const bool batchIdActive0 = batchIdGroup0 + batchIdLane0 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[batchIdGroup0 + batchIdLane0]));
        __syncwarp();
        const size_t batchId0 = batchIdActive0 ? batchIdGroup0 + batchIdLane0 : batchIdGroup0;
        __syncwarp();
        const auto batchId1 = batchId0 + (gridDim.x * 32) < numElements0 ? batchId0 + (gridDim.x * 32) : batchId0;
        __syncwarp();
        const auto batchId2 = batchId1 + (gridDim.x * 32) < numElements0 ? batchId1 + (gridDim.x * 32) : batchId1;
        const float *const __restrict__ glb_m0 = &m0[batchId0][0 + m0_extraOffset];
        const float *const __restrict__ glb_m1 = &m1[batchId0][0 + m1_extraOffset];
        float *const __restrict__ glb_m2 = &m2[batchId0][0 + m2_extraOffset];
        const float *const __restrict__ glb_m4 = &m4[batchId0][0 + m4_extraOffset];
        const float *const __restrict__ glb_m6 = &m6[batchId0][0 + m6_extraOffset];
        int32_t cls = threadIdx.y % 3;
        #pragma unroll 1
        for (int32_t c = 0; c < 3; ++c) {
          int32_t p = (c * 3) + cls;
          int32_t c = p * 16;
          tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m2[c];
          int32_t a = 4 + c;
          tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m2[a];
          ... 1 more like these 2 lines
          tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m0[0];
          float e = e[0];
          int32_t c = p * 9;
          float e = glb_m1[c];
          tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m0[16];
          float e = e[0];
          int32_t a = 1 + c;
          float e = glb_m1[a];
          ... 7 more like these 4 lines
          float t = e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))));
          float e = glb_m4[c];
          float e = glb_m4[a];
          ... 7 more like it
          float t = e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))));
          float e = glb_m6[c];
          float e = glb_m6[a];
          ... 7 more like it
          float t = e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))));
          float x = 3.333333333333333f * t + (10.0f * t + (e[2]));
          float x = 6.666666666666667f * t + (e[3]);
          float e = e[1];
          ... 8 more like it
          float t = e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))));
          float t = e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))));
          ... 1 more like these 4 lines
          float e = e[3];
          ... 8 more like it
          float t = e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))));
          ... 2 more like it
          float x = -3.5f * t + (-3.5f * t + (-3.5f * t + (-3.5f * t + (10.5f * t + (10.5f * t + (21.0f * (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))))) + (17.5f * t + (17.5f * t + (e[0])))))))));
          float x = -2.1f * t + (-2.1f * t + (-4.2f * t + (10.5f * t + (10.5f * t + (21.0f * (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e + (e * e))))))))) + (2.1f * t + (10.5f * t + (10.5f * t + (10.5f * t + (21.0f * t + (e[1])))))))))));
          float x = -0.7f * t + (1.4f * t + (5.6f * t + (14.0f * t + (3.5f * t + (-7.0f * t + (e[2]))))));
          float x = 12.6f * t + (12.6f * t + (25.2f * t + (8.4f * t + (7.0f * t + (7.0f * t + (14.0f * t + (e[3])))))));
          float x = 4.2f * t + (12.6f * t + (8.4f * t + (2.333333333333333f * t + (7.0f * t + (e[0])))));
          float x = 10.5f * t + (-5.833333333333333f * t + (e[1]));
          if (batchIdActive0) {
            glb_m2[(1 + c)] = (10.0f * t + (10.0f * t + (20.0f * t + (e[1]))));
          }
          if (batchIdActive0) {
            glb_m2[(2 + c)] = x;
          ... 1 more like these 3 lines
          }
          tensorforge::VectorT<float, 4> q = {x, x, x, x};
          if (batchIdActive0) {
            *(tensorforge::VectorT<float, 4>*)&glb_m2[a] = q;
          }
          if (batchIdActive0) {
            glb_m2[a] = x;
          }
          if (batchIdActive0) {
            glb_m2[(9 + c)] = x;
          }
        }
        __syncwarp();
      }
    }
  }
}

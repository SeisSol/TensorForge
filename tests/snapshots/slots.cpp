// Three elements to a warp, a lane for each column of an element
// elastic-linearck-o3-s gpu_volume for cuda sm_90, multi_element=force, multi_element_fma=slots

__global__ void
__launch_bounds__(128, 1)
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
    // options: multi_element=force,multi_element_fma=slots
    // launch: 32 lanes x 4 per block = block 32x4x1, 0 B shared, one block per element group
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
      const auto batchIdLane0 = 3 * threadIdx.y + threadIdx.x / 9;
      __syncwarp();
      for (size_t batchIdGroup0 = 12 * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * 12)) {
        const bool batchIdActive0 = threadIdx.x < 27 && batchIdGroup0 + batchIdLane0 < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[batchIdGroup0 + batchIdLane0]));
        __syncwarp();
        const size_t batchId0 = batchIdActive0 ? batchIdGroup0 + batchIdLane0 : batchIdGroup0;
        __syncwarp();
        const auto batchId1 = batchId0 + (gridDim.x * 12) < numElements0 ? batchId0 + (gridDim.x * 12) : batchId0;
        __syncwarp();
        const auto batchId2 = batchId1 + (gridDim.x * 12) < numElements0 ? batchId1 + (gridDim.x * 12) : batchId1;
        const float *const __restrict__ glb_m0 = &m0[batchId0][0 + m0_extraOffset];
        __builtin_assume(__isGlobal(glb_m0));
        const float *const __restrict__ glb_m1 = &m1[batchId0][0 + m1_extraOffset];
        __builtin_assume(__isGlobal(glb_m1));
        float *const __restrict__ glb_m2 = &m2[batchId0][0 + m2_extraOffset];
        __builtin_assume(__isGlobal(glb_m2));
        const float *const __restrict__ glb_m4 = &m4[batchId0][0 + m4_extraOffset];
        __builtin_assume(__isGlobal(glb_m4));
        const float *const __restrict__ glb_m6 = &m6[batchId0][0 + m6_extraOffset];
        __builtin_assume(__isGlobal(glb_m6));
        int32_t q = threadIdx.x % 9;
        int32_t f = threadIdx.x - q;
        int32_t c = q * 16;
        tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m2[c];
        int32_t a = 4 + c;
        tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m2[a];
        ... 1 more like these 2 lines
        tensorforge::VectorT<float, 4> e = *(tensorforge::VectorT<float, 4>*)&glb_m0[c];
        float e = e[0];
        float r = tensorforge::gather<32>(e, f);
        int32_t c = q * 9;
        float c = glb_m1[c];
        int32_t src = f + 1;
        float r = tensorforge::gather<32>(e, src);
        int32_t a = 1 + c;
        float c = glb_m1[a];
        float t = r * c + (r * c);
        int32_t src = f + 2;
        float r = tensorforge::gather<32>(e, src);
        int32_t a = 2 + c;
        float c = glb_m1[a];
        float t = r * c + t;
        ... 6 more like these 5 lines
        float c = glb_m4[c];
        float c = glb_m4[a];
        float t = r * c + (r * c);
        float c = glb_m4[a];
        float t = r * c + t;
        ... 6 more like these 2 lines
        float x = 10.0f * t + (20.0f * t);
        ... 2 more like it
        float c = glb_m6[c];
        float c = glb_m6[a];
        float t = r * c + (r * c);
        float c = glb_m6[a];
        float t = r * c + t;
        ... 6 more like these 2 lines
        float x = 10.0f * t + x;
        float x = 3.333333333333333f * t + (10.0f * t);
        float x = 17.5f * t + (17.5f * t);
        float x = 10.5f * t + x;
        float x = 3.5f * t + (-7.0f * t);
        float x = 7.0f * t + x;
        float x = 2.333333333333333f * t + (7.0f * t);
        float e = e[1];
        float r = tensorforge::gather<32>(e, f);
        float r = tensorforge::gather<32>(e, src);
        float t = r * c + (r * c);
        float r = tensorforge::gather<32>(e, src);
        float t = r * c + t;
        ... 6 more like these 2 lines
        float x = 21.0f * t + x;
        float t = r * c + (r * c);
        float t = r * c + t;
        ... 6 more like it
        float x = 10.5f * t + x;
        ... 1 more like these 5 lines
        ... 2 more like it
        float e = e[2];
        float r = tensorforge::gather<32>(e, f);
        float r = tensorforge::gather<32>(e, src);
        float t = r * c + (r * c);
        float r = tensorforge::gather<32>(e, src);
        float t = r * c + t;
        ... 6 more like these 2 lines
        float x = 21.0f * t + x;
        float t = r * c + (r * c);
        float t = r * c + t;
        ... 6 more like it
        float x = -3.5f * t + x;
        float x = 10.5f * t + x;
        ... 1 more like these 6 lines
        ... 2 more like it
        float e = e[3];
        float r = tensorforge::gather<32>(e, f);
        float r = tensorforge::gather<32>(e, src);
        float t = r * c + (r * c);
        float r = tensorforge::gather<32>(e, src);
        float t = r * c + t;
        ... 6 more like these 2 lines
        float x = -4.2f * t + x;
        float x = 25.2f * t + x;
        float t = r * c + (r * c);
        float t = r * c + t;
        ... 6 more like it
        float x = -3.5f * t + x;
        float x = -2.1f * t + x;
        float x = 1.4f * t + x;
        ... 2 more like it
        float t = r * c + (r * c);
        float t = r * c + t;
        ... 6 more like it
        float x = -3.5f * t + x;
        ... 2 more like it
        float x = 12.6f * t + x;
        float x = 4.2f * t + x;
        float x = 10.5f * t + (-5.833333333333333f * t);
        float q = (e[0]) + x;
        ... 5 more like it
        float q = tensorforge::opaque((e[2]));
        float q = tensorforge::opaque((e[3]));
        tensorforge::VectorT<float, 4> q = {(tensorforge::opaque((e[0]))), ((e[1]) + x), ((e[2]) + x), ((e[3]) + (6.666666666666667f * t))};
        if (batchIdActive0) {
          *(tensorforge::VectorT<float, 4>*)&glb_m2[c] = q;
        }
        tensorforge::VectorT<float, 4> q = {q, q, q, q};
        if (batchIdActive0) {
          *(tensorforge::VectorT<float, 4>*)&glb_m2[a] = q;
        ... 1 more like these 4 lines
        }
        __syncwarp();
      }
    }
  }
}

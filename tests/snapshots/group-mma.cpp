// Elements side by side in one product, on mma.sync
// packed_rows for cuda sm_90, multi_element=force, multi_element_fma=warp

#ifndef TENSORFORGE_TABLE_TF_MBK_0
#define TENSORFORGE_TABLE_TF_MBK_0
__device__ const int32_t tf_mbk_0[4] = {0, 0, 0, 0};
#endif
#ifndef TENSORFORGE_TABLE_TF_MBN_0
#define TENSORFORGE_TABLE_TF_MBN_0
__device__ const int32_t tf_mbn_0[4] = {0, 1, 2, 3};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTE_0
#define TENSORFORGE_TABLE_TF_MTE_0
__device__ const int32_t tf_mte_0[16] = {0, 1, 2, 3, ... 12 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTK_0
#define TENSORFORGE_TABLE_TF_MTK_0
__device__ const int32_t tf_mtk_0[12] = {0, 0, 0, 0, ... 8 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTM_0
#define TENSORFORGE_TABLE_TF_MTM_0
__device__ const int32_t tf_mtm_0[30] = {0, 2, 2, 4, ... 26 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTN_0
#define TENSORFORGE_TABLE_TF_MTN_0
__device__ const int32_t tf_mtn_0[15] = {0, 0, 0, 1, ... 11 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTO_0
#define TENSORFORGE_TABLE_TF_MTO_0
__device__ const int32_t tf_mto_0[12] = {0, 0, 0, 1, ... 8 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTU_0
#define TENSORFORGE_TABLE_TF_MTU_0
__device__ const int32_t tf_mtu_0[15] = {0, 1, 2, 3, ... 11 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_MTW_0
#define TENSORFORGE_TABLE_TF_MTW_0
__device__ const int32_t tf_mtw_0[17] = {0, 1, 2, 3, ... 13 more};
#endif
__global__ void
__launch_bounds__(512, 1)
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
    // options: multi_element=force,multi_element_fma=warp,pack_operands=rows
    // accuracy: 3xTF32 on NVIDIA's matrix engines (multi_element=force), relaxed, below accuracy=ffma: they accumulate with RZ, 4x to 9x FFMA's normwise error on SeisSol's volume from o4 to o14, growing with the contraction
    // launch: 32 lanes x 16 per block = block 32x16x1, 6784 B shared, occupancy grid
    // operands:
    //   m0 40×6(40×6) {0..40}×{0..6} strided
    //   m1 40×8(40×8) {0..40}×{0..8} none
    //   m2 8×6(8×6) {0..8}×{0..6} strided
    // operations:
    //   m0[i,j] = m1[i,k] × m2[k,j]
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[0 * threadIdx.y + 1696];
      const float *const __restrict__ glb_m1 = &m1[0];
      float * bA = &totalShrMem[0];
      for (int32_t i = (threadIdx.x + (threadIdx.y * 32)); i < 256; i += 512) {
        int32_t f = i / 2;
        int32_t j = i % 2;
        int32_t l = f % 32;
        int32_t t = f / 32;
        int32_t k = (((tf_mbk_0[t]) * 8) + (l % 4)) + (j * 4);
        int32_t n = ((tf_mbn_0[t]) * 8) + (l / 4);
        bool in = ((n >= 0) && (n < 40)) && (k < 8);
        float k = glb_m1[(in ? (n + (k * 40)) : 0_i32)];
        int32_t s = (f * 4) + j;
        tensorforge::tf32 u{};
        tensorforge::tf32 l{};
        tensorforge::splitFloatTF32(u, l, (in ? k : 0.0f));
        bA[s] = (__uint_as_float(u));
        bA[(s + 2)] = (__uint_as_float(l));
      }
      __syncthreads();
      size_t batchIdLane0 = threadIdx.y % 16;
      size_t batchIdGroup0First = ((threadIdx.y - threadIdx.y % 16) + blockDim.y * (blockIdx.x) < numElements0) ? (threadIdx.y - threadIdx.y % 16) + blockDim.y * (blockIdx.x) : 0u;
      int32_t slot = threadIdx.y % 16;
      int32_t r = threadIdx.x % 12;
      int32_t c = threadIdx.x / 12;
      int32_t b = slot * 72;
      int32_t a = b + (r + (c * 12));
      int32_t a = ((r < 8) ? r : 0_i32) + (c * 8);
      int32_t j = threadIdx.x + 32;
      int32_t r = j % 12;
      int32_t c = j / 12;
      int32_t a = b + (r + (c * 12));
      int32_t a = ((r < 8) ? r : 0_i32) + (c * 8);
      int32_t j = threadIdx.x + 64;
      bool in = j < 72;
      bool in = threadIdx.x == 0;
      int32_t q = threadIdx.x / 4;
      int32_t q = threadIdx.x % 4;
      int32_t l = (threadIdx.x % 8) + (((threadIdx.x / 8) % 2) * 8);
      int32_t l = (threadIdx.x / 16) * 4;
      int32_t u = tf_mtw_0[slot];
      int32_t u = tf_mtw_0[(slot + 1)];
      float * gB = &totalShrMem[512];
      size_t row = batchIdGroup0First + batchIdLane0;
      const bool peel_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
      const float *const __restrict__ peel_glb_m2 = &m2[(peel_batchIdActive0 ? row : batchIdGroup0First) * 48 + 0 + m2_extraOffset];
      __pipeline_memcpy_async(&gB[a], &peel_glb_m2[a], 4);
      __pipeline_memcpy_async(&gB[a], &peel_glb_m2[a], 4);
      if (in) {
        int32_t r = j % 12;
        int32_t c = j / 12;
        __pipeline_memcpy_async(&gB[(b + (r + (c * 12)))], &peel_glb_m2[(((r < 8) ? r : 0_i32) + (c * 8))], 4);
      }
      __pipeline_commit();
      for (size_t batchIdGroup0 = (threadIdx.y - threadIdx.y % 16) + blockDim.y * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * blockDim.y)) {
        size_t groupNextAhead = batchIdGroup0 + (gridDim.x * blockDim.y);
        size_t groupNext = (groupNextAhead < numElements0) ? groupNextAhead : batchIdGroup0;
        size_t row = groupNext + batchIdLane0;
        const bool wrap_batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        const float *const __restrict__ wrap_glb_m2 = &m2[(wrap_batchIdActive0 ? row : groupNext) * 48 + 0 + m2_extraOffset];
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * blockDim.y);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        float *const __restrict__ glb_m0 = &m0[batchId0 * 240 + 0 + m0_extraOffset];
        int64_t * pC = reinterpret_cast<int64_t*>(&totalShrMem[1664]);
        __pipeline_wait_prior(0);
        if (in) {
          pC[slot] = (batchIdActive0 ? (reinterpret_cast<int64_t>(glb_m0)) : 0_i64);
        }
        __syncthreads();
        for (int32_t u = u; u < u; ++u) {
          int32_t u = tf_mtu_0[u];
          int32_t u = u * 2;
          int32_t m = tf_mtm_0[(u + 1)];
          int32_t n = tf_mtn_0[u];
          int32_t g = m + -1;
          int32_t e = tf_mte_0[u];
          int32_t e = tf_mte_0[(u + 1)];
          bool in = n >= 0;
          for (int32_t g = (tf_mtm_0[u]); g < m; g += 2) {
            int32_t g = g + 1;
            bool in = g < m;
            float c{};
            ... 7 more like it
            int32_t m = g * 16;
            int32_t m = m + l;
            int32_t b = (m / 6) * 72;
            int32_t c = (m % 6) * 12;
            int32_t m = ((in ? g : g) * 16) + l;
            int32_t b = (m / 6) * 72;
            int32_t c = (m % 6) * 12;
            for (int32_t e = e; e < e; ++e) {
              int32_t k = l + ((tf_mtk_0[e]) * 8);
              float a{};
              ... 3 more like it
              tensorforge::ldmatrixX4(a, a, a, a, gB, (b + (k + c)));
              ... 1 more like these 3 lines
              tensorforge::tf32 u{};
              tensorforge::tf32 l{};
              tensorforge::splitFloatTF32(u, l, a);
              ... 7 more like these 3 lines
              tensorforge::VectorT<float, 4> b = *(tensorforge::VectorT<float, 4>*)&bA[((((tf_mto_0[e]) * 32) + threadIdx.x) * 4)];
              tensorforge::tf32 u = __float_as_uint((b[0]));
              ... 3 more like it
              asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
              : "r"(u), "r"(u), ... 4 more
              );
              ... 1 more like these 5 lines
              asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
              : "r"(l), "r"(l), "r"(l), "r"(l), "r"(u), "r"(u)
              );
              asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
              : "r"(u), "r"(u), ... 4 more
              ... 1 more like these 5 lines
              );
              asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c), "+f"(c), "+f"(c), "+f"(c)
              : "r"(l), "r"(l), "r"(l), "r"(l), "r"(u), "r"(u)
              );
            }
            if ((g < m) && in) {
              int32_t n = n * 8;
              int32_t m = m + q;
              int32_t n = q * 2;
              int32_t n = n + n;
              bool in = n < 40;
              int64_t p = pC[(m / 6)];
              float *const eC_0 = reinterpret_cast<float*>(p);
              bool in = p != 0;
              int32_t c = (m % 6) * 40;
              if ((in && in)) {
                eC_0[(n + c)] = c;
              }
              int32_t n = n + (n + 1);
              bool in = n < 40;
              if ((in && in)) {
                eC_0[(n + c)] = c;
              }
              int32_t m = m + (q + 8);
              int64_t p = pC[(m / 6)];
              float *const eC_1 = reinterpret_cast<float*>(p);
              bool in = p != 0;
              int32_t c = (m % 6) * 40;
              if ((in && in)) {
                eC_1[(n + c)] = c;
              }
              ... 1 more like these 3 lines
            }
            if (in && in) {
              int32_t m = g * 16;
              int32_t n = n * 8;
              int32_t m = m + q;
              int32_t n = q * 2;
              int32_t n = n + n;
              bool in = n < 40;
              int64_t p = pC[(m / 6)];
              float *const eC_2 = reinterpret_cast<float*>(p);
              bool in = p != 0;
              int32_t c = (m % 6) * 40;
              if ((in && in)) {
                eC_2[(n + c)] = c;
              }
              int32_t n = n + (n + 1);
              bool in = n < 40;
              if ((in && in)) {
                eC_2[(n + c)] = c;
              }
              int32_t m = m + (q + 8);
              int64_t p = pC[(m / 6)];
              float *const eC_3 = reinterpret_cast<float*>(p);
              bool in = p != 0;
              int32_t c = (m % 6) * 40;
              if ((in && in)) {
                eC_3[(n + c)] = c;
              }
              ... 1 more like these 3 lines
            }
          }
        }
        __syncwarp();
        __syncthreads();
        __pipeline_memcpy_async(&gB[a], &wrap_glb_m2[a], 4);
        __pipeline_memcpy_async(&gB[a], &wrap_glb_m2[a], 4);
        if (in) {
          int32_t r = j % 12;
          int32_t c = j / 12;
          __pipeline_memcpy_async(&gB[(b + (r + (c * 12)))], &wrap_glb_m2[(((r < 8) ? r : 0_i32) + (c * 8))], 4);
        }
        __pipeline_commit();
      }
      __pipeline_wait_prior(0);
    }
  }
}

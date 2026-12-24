// The high-order tile: warps with a task each, on tcgen05
// stacked_volume_f32 for cuda sm_100a, multi_element=force, matrix_engine=auto, matrix_tile=high

#ifndef TENSORFORGE_TABLE_TF_BK_0
#define TENSORFORGE_TABLE_TF_BK_0
__device__ __align__(128) const float tf_bk_0[13056] = {0.80615234375f, -0.86474609375f, 0.345458984375f, -0.054901123046875f, ... 13052 more};
#endif
#ifndef TENSORFORGE_TABLE_TF_TLC_0
#define TENSORFORGE_TABLE_TF_TLC_0
__constant__ const int32_t tf_tlc_0[5] = {0, 0, 0, 16, 32};
#endif
#ifndef TENSORFORGE_TABLE_TF_TNC_0
#define TENSORFORGE_TABLE_TF_TNC_0
__constant__ const int32_t tf_tnc_0[5] = {64, 64, 64, 48, 32};
#endif
__global__ void
__launch_bounds__(480, 1)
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
    // options: amd_matrix_k4=1,lanes_per_mult=16,matrix_engine=auto,matrix_tile=high,multi_element=force
    // accuracy: 3xTF32 on NVIDIA's matrix engines (amd_matrix_k4=1, matrix_engine=auto, matrix_tile=high, multi_element=force), relaxed, below accuracy=ffma: they accumulate with RZ, 4x to 9x FFMA's normwise error on SeisSol's volume from o4 to o14, growing with the contraction
    // launch: 32 lanes x 15 per block = block 32x15x1, 112916 B shared, occupancy grid
    // operator ring: B of kDivM0, kDivM1, kDivM2 into Q prepared from the description's numbers in tf_bk_0 (13056 floats), streamed through a ring of 4 slots, 5 chunks a trip; the operators' pointers are not read for it
    // star step: the star step folded into Q: A's halves into tensor memory, a block of 8 rows of every product at a time through a ring of 4 slots; its sums inline: 5 rows of K past the 35 it contracts, more than a tenth of them (`matrix_star_sums` `auto`)
    // output: matrix_output=bulk declined for Q: the high-order tile on tcgen05 adds D a cell at a time; a reduction a cell
    // tile: the high-order tile: 14 elements, 1 tile of 14 on 126 of 128 rows; warps 0 to 7 its star bands, A into tensor memory; warps 8 to 11 the epilogue, D out of tensor memory under the next trip's products (2 slots of D), a reduction a cell; warp 12 stages the inputs into a ring of 2 slots, every element's bulk copies by the lane elect.sync picks, warp 13 fills B's ring, warp 14 issues -- the lane elect.sync picks, the trip in one branch of its own
    // tile: B in kept spans: 85 % of the dense rows of N, 3 widths from 32 to 64; the 5 blocks of K one loop, a dispatch on their width, its tables in constant memory
    // operands:
    //   m0 56×9(56×9) {0..56}×{0..9} pointer_based
    //   m1 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m2 56×9(56×9) {0..56}×{0..9} pointer_based
    //   m3 56×56(56×35) {0..56}×{0..35} none
    //   m4 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m5 56×56(56×35) {0..56}×{0..35} none
    //   m6 9×9(9×9) {0..9}×{0..9} pointer_based
    //   m7 56×56(56×35) {0..56}×{0..35} none
    // operations:
    //   t0[i,j]@{0..35}×{0..9} = m0[i,k]@{0..35}×{0..9} × m1[k,j]
    //   m2[i,j]@{1..54}×{0..9} += m3[i,k]@{1..54}×{0..35} × t0[k,j]@{0..35}×{0..9}
    //   t1[i,j]@{0..35}×{0..9} = m0[i,k]@{0..35}×{0..9} × m4[k,j]
    //   m2[i,j]@{1..55}×{0..9} += m5[i,k]@{1..55}×{0..35} × t1[k,j]@{0..35}×{0..9}
    //   t2[i,j]@{0..35}×{0..9} = m0[i,k]@{0..35}×{0..9} × m6[k,j]
    //   m2[i,j]@{1..56}×{0..9} += m7[i,k]@{1..56}×{0..35} × t2[k,j]@{0..35}×{0..9}
    {
      auto* totalShrMem = reinterpret_cast<float*>(totalShrMemPtr);
      float* localShrMem0 = &totalShrMem[0 * threadIdx.y + 28229];
      float * bk3Ring = &totalShrMem[0];
      uint64_t * bk3_ring = reinterpret_cast<uint64_t *>(&bk3Ring[0]);
      if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int r = 0; r < 4; ++r) {
          tensorforge::mbarrierInit(&bk3_ring[r], 1);
          tensorforge::mbarrierInit(&bk3_ring[4 + r], 1);
        }
      }
      __syncthreads();
      float * meRing = &totalShrMem[16];
      uint64_t * me_ring = reinterpret_cast<uint64_t *>(&meRing[0]);
      if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int r = 0; r < 2; ++r) {
          tensorforge::mbarrierInit(&me_ring[r], 1);
          tensorforge::mbarrierInit(&me_ring[2 + r], 8);
        }
      }
      __syncthreads();
      float * ta3Ring = &totalShrMem[24];
      uint64_t * ta3_ring = reinterpret_cast<uint64_t *>(&ta3Ring[0]);
      if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int r = 0; r < 4; ++r) {
          tensorforge::mbarrierInit(&ta3_ring[r], 128);
          tensorforge::mbarrierInit(&ta3_ring[4 + r], 1);
        }
      }
      __syncthreads();
      float * tdRing = &totalShrMem[40];
      uint64_t * td_ring = reinterpret_cast<uint64_t *>(&tdRing[0]);
      if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int r = 0; r < 2; ++r) {
          tensorforge::mbarrierInit(&td_ring[r], 1);
          tensorforge::mbarrierInit(&td_ring[2 + r], 4);
        }
      }
      __syncthreads();
      const float *const __restrict__ glb_m3 = &m3[0];
      const float *const __restrict__ glb_m5 = &m5[0];
      const float *const __restrict__ glb_m7 = &m7[0];
      int32_t tid = threadIdx.x + (threadIdx.y * 32);
      float * bk3 = &totalShrMem[64];
      float * rI = &totalShrMem[12352 + (0) * 4536];
      for (int32_t z = tid; z < 4536; z += 480) {
        rI[z] = 0.0f;
      }
      ... 1 more like these 4 lines
      float * rstar0 = &totalShrMem[21424 + (0) * 1134];
      for (int32_t z = tid; z < 1134; z += 480) {
        rstar0[z] = 0.0f;
      }
      ... 1 more like these 4 lines
      float * rstar1 = &totalShrMem[23692 + (0) * 1134];
      for (int32_t z = tid; z < 1134; z += 480) {
        rstar1[z] = 0.0f;
      }
      ... 1 more like these 4 lines
      float * rstar2 = &totalShrMem[25960 + (0) * 1134];
      for (int32_t z = tid; z < 1134; z += 480) {
        rstar2[z] = 0.0f;
      }
      ... 1 more like these 4 lines
      int32_t * tmemSlot = reinterpret_cast<int32_t*>(&totalShrMem[28228]);
      uint32_t tmem = tensorforge::tmemAlloc<512>(&tmemSlot[0]);
      __syncthreads();
      size_t batchIdLane0 = threadIdx.y % 14;
      size_t batchIdGroup0First = (14 * (blockIdx.x) < numElements0) ? 14 * (blockIdx.x) : 0u;
      bool first = threadIdx.x == 0;
      bool star = threadIdx.y < 8;
      bool epilogue = (threadIdx.y >= 8) && (threadIdx.y < 12);
      bool input = (threadIdx.y >= 12) && (threadIdx.y < 13);
      bool operator = (threadIdx.y >= 13) && (threadIdx.y < 14);
      for (size_t batchIdGroup0 = 14 * (blockIdx.x); batchIdGroup0 < numElements0; batchIdGroup0 += (gridDim.x * 14)) {
        size_t row = batchIdGroup0 + batchIdLane0;
        const bool batchIdActive0 = row < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[row]));
        size_t batchId0 = batchIdActive0 ? row : batchIdGroup0;
        size_t ahead1 = batchId0 + (gridDim.x * 14);
        size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
        const float *const __restrict__ glb_m0 = &m0[batchId0][0 + m0_extraOffset];
        const float *const __restrict__ glb_m1 = &m1[batchId0][0 + m1_extraOffset];
        float *const __restrict__ glb_m2 = &m2[batchId0][0 + m2_extraOffset];
        const float *const __restrict__ glb_m4 = &m4[batchId0][0 + m4_extraOffset];
        const float *const __restrict__ glb_m6 = &m6[batchId0][0 + m6_extraOffset];
        int32_t k = ((batchIdGroup0 / 14) - blockIdx.x) / gridDim.x;
        int32_t rs = k % 2;
        int32_t rp = (k / 2) % 2;
        float * rI = &totalShrMem[12352 + (rs) * 4536];
        float * rstar0 = &totalShrMem[21424 + (rs) * 1134];
        float * rstar1 = &totalShrMem[23692 + (rs) * 1134];
        float * rstar2 = &totalShrMem[25960 + (rs) * 1134];
        int32_t db = rs * 64;
        int32_t g = k * 5;
        if (star) {
          tensorforge::mbarrierWait(&me_ring[rs], rp);
          int32_t band = threadIdx.y / 4;
          int32_t m = ((threadIdx.y % 4) * 32) + threadIdx.x;
          bool in = m < 126;
          int32_t m = in ? m : 0_i32;
          int32_t e = m / 9;
          int32_t b = e * 81;
          int32_t c = (m % 9) * 9;
          int32_t a = b + c;
          float s = rstar0[a];
          int32_t a = b + (1 + c);
          ... 7 more like these 2 lines
          float s = rstar0[a];
          float s = rstar1[a];
          ... 8 more like it
          float s = rstar2[a];
          ... 8 more like it
          if (star) {
            int32_t b = e * 324;
            #pragma unroll 1
            for (int32_t g = band; g < 5; g += 2) {
              int32_t tas = g % 4;
              int32_t tac = (tas * 48) + 128;
              tensorforge::mbarrierWait(&ta3_ring[4 + (tas)], (1 - (((k * ((8 - tas) / 4)) + (g / 4)) % 2)));
              int32_t k = g * 8;
              bool in = k < 35;
              int32_t k = in ? k : 0_i32;
              tensorforge::VectorT<float, 4> x = *(tensorforge::VectorT<float, 4>*)&rI[(b + k)];
              float x = x[0];
              ... 3 more like it
              tensorforge::VectorT<float, 4> x = *(tensorforge::VectorT<float, 4>*)&rI[(b + (k + 36))];
              ... 7 more like these 3 lines
              float x = x[0];
              ... 3 more like it
              bool in = in && in;
              bool in = ((k + 1) < 35) && in;
              ... 2 more like it
              float y = in ? (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x))))))))) : 0.0f;
              ... 7 more like it
              int32_t k = k + 4;
              bool in = k < 35;
              int32_t k = in ? k : 0_i32;
              tensorforge::VectorT<float, 4> x = *(tensorforge::VectorT<float, 4>*)&rI[(b + k)];
              float x = x[0];
              ... 3 more like it
              tensorforge::VectorT<float, 4> x = *(tensorforge::VectorT<float, 4>*)&rI[(b + (k + 36))];
              ... 7 more like these 3 lines
              float x = x[0];
              ... 3 more like it
              bool in = in && in;
              bool in = ((k + 1) < 35) && in;
              ... 2 more like it
              float y = in ? (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x))))))))) : 0.0f;
              ... 7 more like it
              tensorforge::tf32 u{};
              tensorforge::tf32 l{};
              tensorforge::splitFloatTF32(u, l, (in ? (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x + (s * x))))))))) : 0.0f));
              ... 7 more like these 3 lines
              #if defined(TENSORFORGE_TCGEN05)
              asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, ... 5 more, %8};"
              :
              : "r"(tensorforge::tmemWarpAddress(tmem, static_cast<uint32_t>(tac))), "f"((__uint_as_float(u))), ... 7 more
              : "memory"
              );
              #endif
              tensorforge::tmemWaitSt();
              #if defined(TENSORFORGE_TCGEN05)
              asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, ... 5 more, %8};"
              :
              : "r"(tensorforge::tmemWarpAddress(tmem, static_cast<uint32_t>((tac + 8)))), "f"((__uint_as_float(l))), ... 7 more
              : "memory"
              );
              #endif
              tensorforge::tmemWaitSt();
              tensorforge::tf32 u{};
              tensorforge::tf32 l{};
              tensorforge::splitFloatTF32(u, l, y);
              ... 7 more like these 3 lines
              #if defined(TENSORFORGE_TCGEN05)
              asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, ... 5 more, %8};"
              :
              : "r"(tensorforge::tmemWarpAddress(tmem, static_cast<uint32_t>((tac + 16)))), "f"((__uint_as_float(u))), ... 7 more
              ... 1 more like these 20 lines
              : "memory"
              );
              #endif
              tensorforge::tmemWaitSt();
              #if defined(TENSORFORGE_TCGEN05)
              asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, ... 5 more, %8};"
              :
              : "r"(tensorforge::tmemWarpAddress(tmem, static_cast<uint32_t>((tac + 40)))), "f"((__uint_as_float(l))), ... 7 more
              : "memory"
              );
              #endif
              tensorforge::tmemWaitSt();
              tensorforge::tcgen05FenceBefore();
              tensorforge::mbarrierArrive(&ta3_ring[tas], true);
            }
          }
          __syncwarp();
          tensorforge::mbarrierArrive(&me_ring[2 + (rs)], first);
        }
        else {
          if (epilogue) {
            tensorforge::mbarrierWait(&td_ring[rs], rp);
            tensorforge::tcgen05FenceAfter();
            int32_t m = ((threadIdx.y % 4) * 32) + threadIdx.x;
            float tm{};
            ... 31 more like it
            #if defined(TENSORFORGE_TCGEN05)
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, ... 29 more, %31}, [%32];"
            : "=f"(tm), "=f"(tm), ... 30 more
            : "r"(tensorforge::tmemWarpAddress(tmem, static_cast<uint32_t>(db)))
            );
            #endif
            tensorforge::tmemWaitLd();
            bool in = m < 126;
            size_t e = batchIdGroup0 + (in ? (m / 9) : 0_i32);
            const bool batchIdActive0e1 = e < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[e]));
            float *const eQ_0 = &m2[(batchIdActive0e1 ? e : batchIdGroup0)][0 + m2_extraOffset];
            bool in = in && batchIdActive0e1;
            int32_t c = (m % 9) * 56;
            if (in) {
              asm volatile("red.global.add.f32 [%0], %1;" :: "l"(__cvta_generic_to_global(&eQ_0[(1 + c)])), "f"(tm) : "memory");
            }
            ... 31 more like these 3 lines
            float tm{};
            ... 15 more like it
            #if defined(TENSORFORGE_TCGEN05)
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, ... 13 more, %15}, [%16];"
            : "=f"(tm), "=f"(tm), ... 14 more
            : "r"(tensorforge::tmemWarpAddress(tmem, static_cast<uint32_t>((db + 32))))
            );
            #endif
            tensorforge::tmemWaitLd();
            ... 1 more like these 13 lines
            if (in) {
              asm volatile("red.global.add.f32 [%0], %1;" :: "l"(__cvta_generic_to_global(&eQ_0[(49 + c)])), "f"(tm) : "memory");
            }
            ... 6 more like these 3 lines
            tensorforge::tcgen05FenceBefore();
            __syncwarp();
            tensorforge::mbarrierArrive(&td_ring[2 + (rs)], first);
          }
          else {
            if (input) {
              tensorforge::mbarrierWait(&me_ring[2 + (rs)], (1 - rp));
              bool pw = threadIdx.y == 12;
              bool ie = tensorforge::electOne();
              bool ie = pw && ie;
              size_t e = batchIdGroup0 + threadIdx.x;
              const bool batchIdActive0e2 = e < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[e]));
              if (pw) {
                int32_t me = threadIdx.x % 14;
                int32_t sh = threadIdx.x / 14;
                size_t e = batchIdGroup0 + me;
                const bool batchIdActive0e3 = e < numElements0 && (flags0 == nullptr || static_cast<bool>(flags0[e]));
                size_t e = batchIdActive0e3 ? e : batchIdGroup0;
                if (threadIdx.x < 28) {
                  const float *const eI_0 = &m0[e][0 + m0_extraOffset];
                  int32_t b = me * 324;
                  int32_t r = sh % 35;
                  int32_t c = sh / 35;
                  __pipeline_memcpy_async(&rI[(b + (r + (c * 36)))], &eI_0[(r + (c * 56))], 4);
                  int32_t j = sh + 2;
                  int32_t r = j % 35;
                  int32_t c = j / 35;
                  ... 155 more like these 4 lines
                  __pipeline_memcpy_async(&rI[(b + (r + (c * 36)))], &eI_0[(r + (c * 56))], 4);
                  int32_t j = sh + 314;
                  if (j < 315) {
                    int32_t r = j % 35;
                    int32_t c = j / 35;
                    __pipeline_memcpy_async(&rI[(b + (r + (c * 36)))], &eI_0[(r + (c * 56))], 4);
                  }
                  const float *const estar0_0 = &m1[e][0 + m1_extraOffset];
                  int32_t b = me * 81;
                  int32_t a = (sh % 9) + ((sh / 9) * 9);
                  int32_t d = b + a;
                  __pipeline_memcpy_async(&rstar0[d], &estar0_0[a], 4);
                  int32_t a = (j % 9) + ((j / 9) * 9);
                  ... 38 more like these 3 lines
                  int32_t d = b + a;
                  __pipeline_memcpy_async(&rstar0[d], &estar0_0[a], 4);
                  bool in = j < 81;
                  if (in) {
                    int32_t a = (j % 9) + ((j / 9) * 9);
                    __pipeline_memcpy_async(&rstar0[(b + a)], &estar0_0[a], 4);
                  }
                  const float *const estar1_0 = &m4[e][0 + m4_extraOffset];
                  __pipeline_memcpy_async(&rstar1[d], &estar1_0[a], 4);
                  ... 39 more like it
                  if (in) {
                    int32_t a = (j % 9) + ((j / 9) * 9);
                    __pipeline_memcpy_async(&rstar1[(b + a)], &estar1_0[a], 4);
                  }
                  const float *const estar2_0 = &m6[e][0 + m6_extraOffset];
                  __pipeline_memcpy_async(&rstar2[d], &estar2_0[a], 4);
                  ... 39 more like it
                  if (in) {
                    int32_t a = (j % 9) + ((j / 9) * 9);
                    __pipeline_memcpy_async(&rstar2[(b + a)], &estar2_0[a], 4);
                  }
                  __pipeline_commit();
                  __pipeline_wait_prior(0);
                }
              }
              __syncwarp();
              tensorforge::mbarrierArrive(&me_ring[rs], ie);
            }
            else {
              if (operator) {
                if (first) {
                  int32_t bks = g % 4;
                  int32_t bs = bks * 3072;
                  tensorforge::mbarrierWait(&bk3_ring[4 + (bks)], (1 - ((g / 4) % 2)));
                  if (first) {
                    tensorforge::bulkCopyOn(&bk3_ring[bks], &bk3[bs], &tf_bk_0[0], 12288, true);
                  }
                  tensorforge::mbarrierExpect(&bk3_ring[bks], 12288u, first);
                  int32_t g = g + 1;
                  ... 3 more like these 8 lines
                  int32_t bks = g % 4;
                  int32_t bs = bks * 3072;
                  tensorforge::mbarrierWait(&bk3_ring[4 + (bks)], (1 - ((g / 4) % 2)));
                  if (first) {
                    tensorforge::bulkCopyOn(&bk3_ring[bks], &bk3[bs], &tf_bk_0[11520], 6144, true);
                  }
                  tensorforge::mbarrierExpect(&bk3_ring[bks], 6144u, first);
                }
              }
              else {
                bool elect = tensorforge::electOne();
                if (elect) {
                  if (elect) {
                    tensorforge::mbarrierWait(&td_ring[2 + (rs)], (1 - rp));
                    tensorforge::tcgen05FenceAfter();
                  }
                  #pragma unroll 1
                  for (int32_t g = 0; g < 5; ++g) {
                    int32_t tas = g % 4;
                    int32_t tap = ((k * ((8 - tas) / 4)) + (g / 4)) % 2;
                    int32_t tac = (tas * 48) + 128;
                    if (elect) {
                      tensorforge::mbarrierWait(&ta3_ring[tas], tap);
                      tensorforge::tcgen05FenceAfter();
                    }
                    int32_t g = g + g;
                    int32_t bks = g % 4;
                    int32_t bkp = (g / 4) % 2;
                    int32_t bs = bks * 3072;
                    if (elect) {
                      tensorforge::mbarrierWait(&bk3_ring[bks], bkp);
                    }
                    int32_t gl = (tf_tlc_0[g]) + db;
                    int32_t gn = tf_tnc_0[g];
                    int32_t gp = gn * 8;
                    uint64_t b = tensorforge::matrixDescriptor(&bk3[(bs + (gp * 0))], 0x0000401000080000ull);
                    uint64_t b = tensorforge::matrixDescriptor(&bk3[(bs + gp)], 0x0000401000080000ull);
                    #if defined(TENSORFORGE_TCGEN05)
                    asm volatile("{\n.reg .pred e, p;\nsetp.ne.b32 e, %4, 0;\nsetp.ne.b32 p, %5, 0;\n"
                    "@e tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, p;\n}"
                    :
                    : "r"(tmem + static_cast<uint32_t>(gl)), "r"(tmem + static_cast<uint32_t>(tac)), "l"(b), "r"(0x08000910u | ((static_cast<uint32_t>(gn) >> 3) << 17)), "r"(static_cast<uint32_t>(elect)), "r"(static_cast<uint32_t>((g != 0)))
                    : "memory"
                    );
                    #endif
                    #if defined(TENSORFORGE_TCGEN05)
                    asm volatile("{\n.reg .pred e, p;\nsetp.ne.b32 e, %4, 0;\n"
                    "@e tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, 1;\n}"
                    :
                    : "r"(tmem + static_cast<uint32_t>(gl)), "r"(tmem + static_cast<uint32_t>(tac)), "l"(b), "r"(0x08000910u | ((static_cast<uint32_t>(gn) >> 3) << 17)), "r"(static_cast<uint32_t>(elect))
                    : "memory"
                    );
                    #endif
                    #if defined(TENSORFORGE_TCGEN05)
                    asm volatile("{\n.reg .pred e, p;\nsetp.ne.b32 e, %4, 0;\n"
                    "@e tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, 1;\n}"
                    :
                    : "r"(tmem + static_cast<uint32_t>(gl)), "r"(tmem + static_cast<uint32_t>((tac + 8))), "l"(b), "r"(0x08000910u | ((static_cast<uint32_t>(gn) >> 3) << 17)), "r"(static_cast<uint32_t>(elect))
                    : "memory"
                    );
                    #endif
                    uint64_t b = tensorforge::matrixDescriptor(&bk3[(bs + (gp * 2))], 0x0000401000080000ull);
                    uint64_t b = tensorforge::matrixDescriptor(&bk3[(bs + (gp * 3))], 0x0000401000080000ull);
                    int32_t gc = tac + 16;
                    #if defined(TENSORFORGE_TCGEN05)
                    asm volatile("{\n.reg .pred e, p;\nsetp.ne.b32 e, %4, 0;\n"
                    "@e tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, 1;\n}"
                    :
                    : "r"(tmem + static_cast<uint32_t>(gl)), "r"(tmem + static_cast<uint32_t>(gc)), "l"(b), "r"(0x08000910u | ((static_cast<uint32_t>(gn) >> 3) << 17)), "r"(static_cast<uint32_t>(elect))
                    : "memory"
                    );
                    #endif
                    ... 1 more like these 8 lines
                    ... 1 more like these 20 lines
                    #if defined(TENSORFORGE_TCGEN05)
                    asm volatile("{\n.reg .pred e, p;\nsetp.ne.b32 e, %4, 0;\n"
                    "@e tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, 1;\n}"
                    :
                    : "r"(tmem + static_cast<uint32_t>(gl)), "r"(tmem + static_cast<uint32_t>((tac + 40))), "l"(b), "r"(0x08000910u | ((static_cast<uint32_t>(gn) >> 3) << 17)), "r"(static_cast<uint32_t>(elect))
                    : "memory"
                    );
                    #endif
                    tensorforge::tcgen05CommitOn(&ta3_ring[4 + (tas)], elect);
                    tensorforge::tcgen05CommitOn(&bk3_ring[4 + (bks)], elect);
                  }
                  tensorforge::tcgen05CommitOn(&td_ring[rs], elect);
                }
              }
            }
          }
        }
        __syncwarp();
      }
      tensorforge::tmemDealloc<512>(tmem);
    }
  }
}

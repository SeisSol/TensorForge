// Intel's matrix engine, asked by a sub-group
// gemm_addressing_none_operator for oneapi pvc, sycl_dpas=True

class kernel_kernel_k;
inline void kernel_kernel(
    sycl::queue *stream,
    sycl::range<3> group_count,
    sycl::range<3> group_size,
    float * m0,
    size_t m0_extraOffset,
    const float * m1,
    const float * m2,
    size_t m2_extraOffset,
    size_t numElements0,
    unsigned * flags0) {
  stream->submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> totalShrMem (256, cgh); {
      cgh.parallel_for<kernel_kernel_k>(sycl::nd_range<3>{{group_count.get(2) * group_size.get(2), group_count.get(1) * group_size.get(1), group_count.get(0) * group_size.get(0)}, {group_size.get(2), group_size.get(1), group_size.get(0)}}, [=](sycl::nd_item<3> item) [[intel::reqd_sub_group_size(16)]] [[intel::kernel_args_restrict]] {
        using namespace tensorforge::literals;
        // options: sycl_dpas=1
        // launch: 16 lanes x 16 per block = block 16x16x1, 1024 B shared, occupancy grid
        // operands:
        //   m0 16×16(16×16) {0..16}×{0..16} strided
        //   m1 16×16(16×16) {0..16}×{0..16} none /2 planar ordered
        //   m2 16×16(16×16) {0..16}×{0..16} strided
        // operations:
        //   m0[i,j] = m1[i,k] × m2[k,j]
        {
          float* localShrMem0 = &totalShrMem[16 * item.get_local_id(1) + 0];
          const float *const __restrict__ glb_m1 = &m1[0];
          for (size_t batchId0 = (item.get_local_id(1) + item.get_group().get_local_range(1) * (item.get_group().get_group_id(2))); batchId0 < numElements0; batchId0 += (item.get_group_range(2) * item.get_group().get_local_range(1))) {
            size_t ahead1 = batchId0 + (item.get_group_range(2) * item.get_group().get_local_range(1));
            size_t batchId1 = (ahead1 < numElements0) ? ahead1 : batchId0;
            const bool allowed = flags0 == nullptr ? true : static_cast<bool>(flags0[batchId0]);
            if (allowed) {
              float *const __restrict__ glb_m0 = &m0[batchId0 * 256 + 0 + m0_extraOffset];
              const float *const __restrict__ glb_m2 = &m2[batchId0 * 256 + 0 + m2_extraOffset];
              float r0[16]{};
              // r0 = load{g>r}(glb_m2);
              int32_t lead = item.get_local_id(2) % 16;
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  float data = glb_m2[(lead + (i1 * 16))];
                  r0[(i0 + i1)] = data;
                }
              }
              float r1[16]{};
              // ir1 = +(glb_m1 * r0)
              // [(0, 16), (0, 16)] [(0, 16)]
              float ir1[16]{};
              tensorforge::NativeFloat8 dacc{};
              bool dlo = lead < 8;
              float data = r0[0];
              float data = r0[1];
              float dx = sycl::permute_group_by_xor(item.get_sub_group(), (dlo ? data : data), 8);
              tensorforge::pin(dx);
              float da = dlo ? data : dx;
              float dh = tensorforge::roundTF32(da);
              float dlw = da - dh;
              ... 2 more like these 7 lines
              float data = r0[6];
              float data = r0[7];
              float dx = sycl::permute_group_by_xor(item.get_sub_group(), (dlo ? data : data), 8);
              tensorforge::pin(dx);
              float da = dlo ? data : dx;
              float dh = tensorforge::roundTF32(da);
              tensorforge::NativeFloat4 dah = {dh, dh, dh, dh};
              tensorforge::NativeFloat4 dal = {dlw, dlw, dlw, (da - dh)};
              int32_t dz = batchId0 >> 63;
              int32_t vlead = (lead + (dz * 16)) * 8;
              tensorforge::NativeFloat8 data = *(tensorforge::NativeFloat8*)&glb_m1[vlead];
              tensorforge::NativeFloat8 data = *(tensorforge::NativeFloat8*)&glb_m1[(vlead + 256)];
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dal, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              float da = dlo ? dx : data;
              float dh = tensorforge::roundTF32(da);
              ... 3 more like these 2 lines
              tensorforge::NativeFloat4 dah = {dh, dh, dh, dh};
              tensorforge::NativeFloat4 dal = {(da - dh), (da - dh), (da - dh), (da - dh)};
              int32_t vlead = (lead + ((dz + 1) * 16)) * 8;
              tensorforge::NativeFloat8 data = *(tensorforge::NativeFloat8*)&glb_m1[vlead];
              tensorforge::NativeFloat8 data = *(tensorforge::NativeFloat8*)&glb_m1[(vlead + 256)];
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dal, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              ir1[0] = (dacc[0]);
              ... 7 more like it
              tensorforge::NativeFloat8 dacc{};
              float data = r0[8];
              float data = r0[9];
              float dx = sycl::permute_group_by_xor(item.get_sub_group(), (dlo ? data : data), 8);
              tensorforge::pin(dx);
              float da = dlo ? data : dx;
              float dh = tensorforge::roundTF32(da);
              float dlw = da - dh;
              ... 2 more like these 7 lines
              float data = r0[14];
              float data = r0[15];
              float dx = sycl::permute_group_by_xor(item.get_sub_group(), (dlo ? data : data), 8);
              tensorforge::pin(dx);
              float da = dlo ? data : dx;
              float dh = tensorforge::roundTF32(da);
              tensorforge::NativeFloat4 dah = {dh, dh, dh, dh};
              tensorforge::NativeFloat4 dal = {dlw, dlw, dlw, (da - dh)};
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dal, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              float da = dlo ? dx : data;
              float dh = tensorforge::roundTF32(da);
              ... 3 more like these 2 lines
              tensorforge::NativeFloat4 dah = {dh, dh, dh, dh};
              tensorforge::NativeFloat4 dal = {(da - dh), (da - dh), (da - dh), (da - dh)};
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dal, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              tensorforge::NativeFloat8 dacc = tensorforge::dpasTF32(item.get_sub_group(), dah, data, dacc);
              ir1[8] = (dacc[0]);
              ... 7 more like it
              // r1 = ir1
              // glb_m0 = store{r>g}(r1);
              #pragma unroll
              for (int32_t i0 = 0; i0 < 1; ++i0) {
                int32_t lead = lead + (i0 * 16);
                #pragma unroll
                for (int32_t i1 = 0; i1 < 16; ++i1) {
                  float data = ir1[i1];
                  glb_m0[(lead + (i1 * 16))] = data;
                }
              }
              sycl::group_barrier(item.get_sub_group());
            }
          }
        }
      });
    }
  });
}

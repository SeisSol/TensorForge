// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
#ifndef SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_ACPP_H_
#define SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_ACPP_H_

#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>

// AdaptiveCpp compiles a kernel for an NVIDIA or AMD device
// (`--acpp-targets=cuda:sm_90`) twice: for the device, and for the host,
// which it counts as a device as well.  A kernel TensorForge writes for the
// one is of no use on the other: its lanes are the device's, and an
// instruction or a builtin of the device does not even compile there.  So
// the host's pass leaves the body out (`SyclLexic.kernel_definition`), which
// this says is that pass.
#if defined(ACPP_LIBKERNEL_IS_DEVICE_PASS)
#if !ACPP_LIBKERNEL_IS_DEVICE_PASS
#define TENSORFORGE_HOST_PASS
#endif
#endif

namespace tensorforge {

/// In place of a kernel's body on the host: said, and not passed over, for a
/// queue that chose the host would otherwise compute nothing in silence.
[[noreturn]] inline void noHostKernel(const char *kernel) {
  std::fprintf(stderr,
               "TensorForge: %s was generated for a GPU and launched on the "
               "host.\n",
               kernel);
  std::abort();
}

} // namespace tensorforge

#endif // SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_ACPP_H_

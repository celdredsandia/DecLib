// Internal: what the generated kernels run on.
#pragma once

#include "ir/build_config.hpp"

namespace declib::ir {

// Host backends: loops over grid rows in plain C++, run by the library. Device backends: Kokkos functors. With the CMake
// option DECLIB_KERNEL_TARGET=device the kernels are written for devices on a host backend too, where they run with
// Kokkos' host loops: the check of that code in builds without a device.
inline constexpr bool host_kernels = !DECLIB_DEVICE_KERNELS;

} // namespace declib::ir

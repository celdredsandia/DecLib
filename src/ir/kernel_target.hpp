// Internal: what the generated kernels run on.
#pragma once

#include <type_traits>

#include "declib/core/types.hpp"

namespace declib::ir {

// Host backends: loops over grid rows in plain C++, run by the library. Device backends: Kokkos functors.
// DECLIB_DEVICE_KERNELS (the CMake option DECLIB_KERNEL_TARGET=device) writes the kernels for devices on a host backend
// too, where they run with Kokkos' host loops: the check of that code in builds without a device.
#ifdef DECLIB_DEVICE_KERNELS
inline constexpr bool host_kernels = false;
#else
inline constexpr bool host_kernels = std::is_same_v<ExecSpace, Kokkos::DefaultHostExecutionSpace>;
#endif

} // namespace declib::ir

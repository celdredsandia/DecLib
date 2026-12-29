/**
 * @file config.hpp
 * @brief What code that generated kernels contain may use: the function attribute and the elementary functions.
 *
 * The library and the generated kernels compile the headers of `declib/kernel` alike; a kernel gets their text
 * (declib_embed_kernel_headers()). A generated kernel for a device defines DECLIB_KERNEL_FUNCTION and
 * DECLIB_KERNEL_MATH before it.
 */
#pragma once

// Alone, with DECLIB_KERNEL_CHECK, the headers include nothing, so that a function of the standard library does not
// compile: the check of declib_embed_kernel_headers() that they hold nothing that a device lacks.
#ifdef DECLIB_KERNEL_CHECK
namespace declib {
using Real = double;
using Scalar = double;
namespace kernel_check {
double sqrt(double);
double exp(double);
double log(double);
double pow(double, double);
double sin(double);
double cos(double);
double tanh(double);
} // namespace kernel_check
} // namespace declib
#define DECLIB_KERNEL_MATH declib::kernel_check
#else
#include <cmath>

#include "declib/core/types.hpp"
#endif

/// The attribute of every function that a kernel calls; in the library that of Kokkos, for its loops on devices.
#ifndef DECLIB_KERNEL_FUNCTION
#ifdef KOKKOS_INLINE_FUNCTION
#define DECLIB_KERNEL_FUNCTION KOKKOS_INLINE_FUNCTION
#else
#define DECLIB_KERNEL_FUNCTION inline
#endif
#endif

/// The namespace with the elementary functions.
#ifndef DECLIB_KERNEL_MATH
#define DECLIB_KERNEL_MATH std
#endif

namespace declib::kernel {

// clang-format off
DECLIB_KERNEL_FUNCTION Real sqrt(Real x) { return DECLIB_KERNEL_MATH::sqrt(x); }
DECLIB_KERNEL_FUNCTION Real exp(Real x) { return DECLIB_KERNEL_MATH::exp(x); }
DECLIB_KERNEL_FUNCTION Real log(Real x) { return DECLIB_KERNEL_MATH::log(x); }
DECLIB_KERNEL_FUNCTION Real pow(Real x, Real p) { return DECLIB_KERNEL_MATH::pow(x, p); }
DECLIB_KERNEL_FUNCTION Real sin(Real x) { return DECLIB_KERNEL_MATH::sin(x); }
DECLIB_KERNEL_FUNCTION Real cos(Real x) { return DECLIB_KERNEL_MATH::cos(x); }
DECLIB_KERNEL_FUNCTION Real tanh(Real x) { return DECLIB_KERNEL_MATH::tanh(x); }
DECLIB_KERNEL_FUNCTION Real abs(Real x) { return x < 0 ? -x : x; }
DECLIB_KERNEL_FUNCTION Real min(Real x, Real y) { return y < x ? y : x; }
DECLIB_KERNEL_FUNCTION Real max(Real x, Real y) { return x < y ? y : x; }
DECLIB_KERNEL_FUNCTION bool isfinite(Real x) { return x - x == 0; }
// clang-format on

} // namespace declib::kernel

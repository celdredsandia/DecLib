/**
 * @file point_function.hpp
 * @brief A function of the values at one point, given by code that generated kernels call.
 */
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "declib/core/types.hpp"

namespace declib {

/// @brief The text of a header that generated kernels contain, from declib_embed_kernel_headers() (CMake).
struct KernelHeader {
    std::string name; ///< by which a kernel holds it once, whatever the number of functions that need it
    std::string text; ///< without its `#include "..."` lines
};

/**
 * @brief The code of a PointFunction, for generated kernels that contain it instead of a call.
 *
 * The code is a type with `static constexpr int inputs, outputs` and
 * `template <class S> int operator()(const S* in, S* out) const`, which returns 0 or the number of an error, for S =
 * declib::Real, declib::kernel::Dual and declib::kernel::HyperDual. An object of it is copied byte by byte into the
 * kernel (its members are the function's parameters). The code allocates nothing, throws nothing and calls only
 * functions marked DECLIB_KERNEL_FUNCTION, so that it runs on a GPU too.
 *
 * The kernel gets the text of the headers rather than an `#include`: cached kernels are found by their text, so that a
 * changed header never finds the kernel of the old one, and an installed application compiles kernels without its
 * headers.
 */
struct PointCode {
    std::vector<KernelHeader> headers; ///< each after those it needs; those of `declib/kernel` come first by themselves
    std::string type;                  ///< the type, `model::Pressure<model::Nasg>`
    std::vector<std::byte> object;     ///< the object; pointers in it are to memory of the default execution space
    /// True when the code iterates until convergence: kernels for the host then call the function, since such a loop
    /// does not vectorize and its code would only make them longer.
    bool iterates = false;
};

/**
 * @brief A function of a few values at one point, for Stencil::call().
 *
 * The statements of a StencilOperator are arithmetic, elementary functions
 * and selects. A computation at a point that has none of these forms, an
 * iteration until convergence (the inversion of an equation of state) or an
 * adaptive quadrature, enters them as a function instead: code with
 * num_inputs() values in and num_outputs() values out, which the loops of
 * the generated kernels call at every point.
 *
 * The function gives its derivatives too, as products with directions
 * (forward-mode dual numbers give both from one templated code), so that an
 * operator that calls it has exact first and second derivatives, transposes
 * and Jacobians like any other. Third derivatives do not exist: a graph that
 * needs them throws.
 *
 * The members are called from several threads at once and must not change
 * the object. A member may throw: the values are then NaN, and the
 * evaluation throws the message on every rank once its loop is done.
 *
 * The members run on the host, so on device backends an operator that calls
 * a function is evaluated on the host, outside the generated kernels, unless
 * the function hands over its code(): KernelFunction makes a function with
 * code, and its derivatives, from one template.
 */
class PointFunction {
public:
    virtual ~PointFunction() = default;

    [[nodiscard]] virtual int num_inputs() const noexcept = 0;
    [[nodiscard]] virtual int num_outputs() const noexcept = 0;
    /// @brief A short name for printed programs and messages.
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief y = f(x).
    virtual void value(const Scalar* x, Scalar* y) const = 0;
    /// @brief y = f'(x) v, the derivative along the direction @p v.
    virtual void derivative(const Scalar* x, const Scalar* v, Scalar* y) const = 0;
    /// @brief y = f''(x)[v, w].
    virtual void second_derivative(const Scalar* x, const Scalar* v, const Scalar* w, Scalar* y) const = 0;
    /// @brief The Jacobian, J[o * num_inputs() + i] = d y_o / d x_i: by default one derivative() per input.
    virtual void jacobian(const Scalar* x, Scalar* J) const;
    /// @brief H[o * num_inputs() + i] = f''_o(x)[v, e_i]: by default one second_derivative() per input.
    virtual void second_derivatives(const Scalar* x, const Scalar* v, Scalar* H) const;

    /// @brief True when the function branches where its value or its derivative jumps: its derivatives are then
    ///        those of the active branch (DerivativeQuality::Piecewise).
    [[nodiscard]] virtual bool piecewise() const noexcept { return false; }

    /// @brief The code for generated kernels, null when there is none. It gives the values that the members give, to
    ///        round-off; the object it points to lives as long as the function.
    [[nodiscard]] virtual const PointCode* code() const noexcept { return nullptr; }
};

} // namespace declib

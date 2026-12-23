/**
 * @file point_function.hpp
 * @brief A function of the values at one point, given by code that generated kernels call.
 */
#pragma once

#include <string>

#include "declib/core/types.hpp"

namespace declib {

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
 * evaluation throws the message on every rank once its loop is done. The
 * code runs on the host, so on device backends an operator that calls a
 * function is evaluated on the host, outside the generated kernels.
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
};

} // namespace declib

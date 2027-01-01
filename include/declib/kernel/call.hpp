/**
 * @file call.hpp
 * @brief The value and the derivatives of code at a point, from one template over the number type.
 */
#pragma once

#include "declib/kernel/dual.hpp"

namespace declib::kernel {

/// @brief What call() computes, with the arguments one after the other in @p x.
enum class Mode {
    Value,      ///< f(x)
    Derivative, ///< f'(x) v, from x, v
    Jacobian,   ///< J[o * inputs + i] = d f_o / d x_i
    Second,     ///< f''(x)[v, w], from x, v, w
    Hessian     ///< H[o * inputs + i] = f''_o(x)[v, e_i], from x, v
};

/// @brief The error of a derivative of code that takes `const Real*` only.
inline constexpr int no_derivatives = -1;

namespace detail {
/// @brief True for code that runs in dual numbers too.
template <class K>
inline constexpr bool differentiable = requires(const K& k, const HyperDual* x, HyperDual* y) { k(x, y); };
} // namespace detail

/**
 * @brief Runs @p k, a type with the constants `inputs` and `outputs` and the member template
 *        `int operator()(const S* in, S* out) const`, in the numbers that @p mode needs. With `const Real* in, Real* out` in its
 *        place @p k has values only: the other modes return no_derivatives.
 * @return 0, or the number of the error that @p k returned; @p y holds no values then.
 */
template <Mode mode, class K>
DECLIB_KERNEL_FUNCTION int call(const K& k, const Real* x, Real* y)
{
    constexpr int n = K::inputs, m = K::outputs;
    if constexpr (mode == Mode::Value) {
        return k(x, y);
    } else if constexpr (!detail::differentiable<K>) {
        return no_derivatives;
    } else if constexpr (mode == Mode::Derivative) {
        Dual in[n], out[m];
        for (int i = 0; i < n; ++i) in[i] = Dual(x[i], x[n + i]);
        const int error = k(static_cast<const Dual*>(in), out);
        for (int o = 0; o < m; ++o) y[o] = out[o].d;
        return error;
    } else if constexpr (mode == Mode::Jacobian) {
        Dual in[n], out[m];
        for (int i = 0; i < n; ++i) in[i] = Dual(x[i]);
        for (int i = 0; i < n; ++i) {
            in[i].d = 1;
            const int error = k(static_cast<const Dual*>(in), out);
            in[i].d = 0;
            if (error) return error;
            for (int o = 0; o < m; ++o) y[o * n + i] = out[o].d;
        }
        return 0;
    } else if constexpr (mode == Mode::Second) {
        HyperDual in[n], out[m];
        for (int i = 0; i < n; ++i) in[i] = HyperDual(x[i], x[n + i], x[2 * n + i]);
        const int error = k(static_cast<const HyperDual*>(in), out);
        for (int o = 0; o < m; ++o) y[o] = out[o].ab;
        return error;
    } else {
        HyperDual in[n], out[m];
        for (int i = 0; i < n; ++i) in[i] = HyperDual(x[i], x[n + i]);
        for (int i = 0; i < n; ++i) {
            in[i].b = 1;
            const int error = k(static_cast<const HyperDual*>(in), out);
            in[i].b = 0;
            if (error) return error;
            for (int o = 0; o < m; ++o) y[o * n + i] = out[o].ab;
        }
        return 0;
    }
}

/// @brief The Jacobian of @p K as code of its own, with values only: entry o * K::inputs + i is d f_o / d x_i.
template <class K>
struct JacobianOf {
    static constexpr int inputs = K::inputs, outputs = K::inputs * K::outputs;
    K k;
    DECLIB_KERNEL_FUNCTION int operator()(const Real* x, Real* J) const { return call<Mode::Jacobian>(k, x, J); }
};

} // namespace declib::kernel

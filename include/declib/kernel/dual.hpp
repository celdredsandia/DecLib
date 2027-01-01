/**
 * @file dual.hpp
 * @brief Dual numbers for the derivatives of code at a point: Dual (one direction, first order) and HyperDual (two
 *        directions and their mixed second-order part).
 *
 * Code written as a template over the number type runs in Real for values, in Dual for first and in HyperDual for
 * second derivatives. Comparisons are left to the caller: branch on value(x), so that every type takes the same branch.
 * The elementary functions are those of config.hpp, found by their arguments: write `sqrt(x)`, not `std::sqrt(x)`.
 */
#pragma once

#include "declib/kernel/config.hpp"

namespace declib::kernel {

/// @brief A first-order dual number v + d e, e^2 = 0.
struct Dual {
    Real v = 0; ///< value
    Real d = 0; ///< derivative along the direction
    Dual() = default;
    DECLIB_KERNEL_FUNCTION constexpr Dual(Real value, Real derivative = 0) : v(value), d(derivative) {} // NOLINT: constants mix in
};

/// @brief A second-order dual number in two directions: v + a e1 + b e2 + ab e1 e2, e1^2 = e2^2 = 0.
struct HyperDual {
    Real v = 0, a = 0, b = 0, ab = 0;
    HyperDual() = default;
    DECLIB_KERNEL_FUNCTION constexpr HyperDual(Real value, Real da = 0, Real db = 0, Real dab = 0) : v(value), a(da), b(db), ab(dab) {} // NOLINT
};

/// @brief The value of a number of any of the three types.
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Real value(Real x) noexcept { return x; }
/// @copydoc value(Real)
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Real value(const Dual& x) noexcept { return x.v; }
/// @copydoc value(Real)
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Real value(const HyperDual& x) noexcept { return x.v; }

/// @brief f(x) for a function with value @p f0, first derivative @p f1 and second derivative @p f2 at value(x).
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Real compose(Real, Real f0, Real, Real) noexcept { return f0; }
/// @copydoc compose(Real, Real, Real, Real)
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Dual compose(const Dual& x, Real f0, Real f1, Real) noexcept { return {f0, f1 * x.d}; }
/// @copydoc compose(Real, Real, Real, Real)
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr HyperDual compose(const HyperDual& x, Real f0, Real f1, Real f2) noexcept
{
    return {f0, f1 * x.a, f1 * x.b, f1 * x.ab + f2 * x.a * x.b};
}

/// @brief f(x, y) for a function with value @p f, first derivatives @p fx, @p fy and second
///        derivatives @p fxx, @p fxy, @p fyy at (value(x), value(y)).
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Real compose(Real, Real, Real f, Real, Real, Real, Real, Real) noexcept { return f; }
/// @copydoc compose(Real, Real, Real, Real, Real, Real, Real, Real)
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr Dual compose(const Dual& x, const Dual& y, Real f, Real fx, Real fy, Real, Real, Real) noexcept
{
    return {f, fx * x.d + fy * y.d};
}
/// @copydoc compose(Real, Real, Real, Real, Real, Real, Real, Real)
[[nodiscard]] DECLIB_KERNEL_FUNCTION constexpr HyperDual compose(const HyperDual& x, const HyperDual& y, Real f, Real fx, Real fy, Real fxx,
                                          Real fxy, Real fyy) noexcept
{
    return {f, fx * x.a + fy * y.a, fx * x.b + fy * y.b,
            fx * x.ab + fy * y.ab + fxx * x.a * x.b + fxy * (x.a * y.b + x.b * y.a) + fyy * y.a * y.b};
}

// Dual arithmetic.
DECLIB_KERNEL_FUNCTION constexpr Dual operator+(const Dual& x, const Dual& y) noexcept { return {x.v + y.v, x.d + y.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator-(const Dual& x, const Dual& y) noexcept { return {x.v - y.v, x.d - y.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator-(const Dual& x) noexcept { return {-x.v, -x.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator*(const Dual& x, const Dual& y) noexcept { return {x.v * y.v, x.v * y.d + x.d * y.v}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator/(const Dual& x, const Dual& y) noexcept
{
    const Real q = x.v / y.v;
    return {q, (x.d - q * y.d) / y.v};
}
DECLIB_KERNEL_FUNCTION constexpr Dual operator+(const Dual& x, Real c) noexcept { return {x.v + c, x.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator+(Real c, const Dual& x) noexcept { return {c + x.v, x.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator-(const Dual& x, Real c) noexcept { return {x.v - c, x.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator-(Real c, const Dual& x) noexcept { return {c - x.v, -x.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator*(const Dual& x, Real c) noexcept { return {x.v * c, x.d * c}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator*(Real c, const Dual& x) noexcept { return {c * x.v, c * x.d}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator/(const Dual& x, Real c) noexcept { return {x.v / c, x.d / c}; }
DECLIB_KERNEL_FUNCTION constexpr Dual operator/(Real c, const Dual& x) noexcept { return Dual(c) / x; }

// HyperDual arithmetic.
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator+(const HyperDual& x, const HyperDual& y) noexcept
{
    return {x.v + y.v, x.a + y.a, x.b + y.b, x.ab + y.ab};
}
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator-(const HyperDual& x, const HyperDual& y) noexcept
{
    return {x.v - y.v, x.a - y.a, x.b - y.b, x.ab - y.ab};
}
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator-(const HyperDual& x) noexcept { return {-x.v, -x.a, -x.b, -x.ab}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator*(const HyperDual& x, const HyperDual& y) noexcept
{
    return {x.v * y.v, x.v * y.a + x.a * y.v, x.v * y.b + x.b * y.v, x.v * y.ab + x.a * y.b + x.b * y.a + x.ab * y.v};
}
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator/(const HyperDual& x, const HyperDual& y) noexcept
{
    // q = x / y from x = q y: the value rounds as a plain division.
    const Real q = x.v / y.v, qa = (x.a - q * y.a) / y.v, qb = (x.b - q * y.b) / y.v;
    return {q, qa, qb, (x.ab - q * y.ab - qa * y.b - qb * y.a) / y.v};
}
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator+(const HyperDual& x, Real c) noexcept { return {x.v + c, x.a, x.b, x.ab}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator+(Real c, const HyperDual& x) noexcept { return {c + x.v, x.a, x.b, x.ab}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator-(const HyperDual& x, Real c) noexcept { return {x.v - c, x.a, x.b, x.ab}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator-(Real c, const HyperDual& x) noexcept { return {c - x.v, -x.a, -x.b, -x.ab}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator*(const HyperDual& x, Real c) noexcept { return {x.v * c, x.a * c, x.b * c, x.ab * c}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator*(Real c, const HyperDual& x) noexcept { return {c * x.v, c * x.a, c * x.b, c * x.ab}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator/(const HyperDual& x, Real c) noexcept { return {x.v / c, x.a / c, x.b / c, x.ab / c}; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual operator/(Real c, const HyperDual& x) noexcept { return HyperDual(c) / x; }

DECLIB_KERNEL_FUNCTION constexpr Dual& operator+=(Dual& x, const Dual& y) noexcept { return x = x + y; }
DECLIB_KERNEL_FUNCTION constexpr Dual& operator-=(Dual& x, const Dual& y) noexcept { return x = x - y; }
DECLIB_KERNEL_FUNCTION constexpr Dual& operator*=(Dual& x, const Dual& y) noexcept { return x = x * y; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual& operator+=(HyperDual& x, const HyperDual& y) noexcept { return x = x + y; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual& operator-=(HyperDual& x, const HyperDual& y) noexcept { return x = x - y; }
DECLIB_KERNEL_FUNCTION constexpr HyperDual& operator*=(HyperDual& x, const HyperDual& y) noexcept { return x = x * y; }

// Elementary functions (value-based branches for abs).
DECLIB_KERNEL_FUNCTION Dual sqrt(const Dual& x)
{
    const Real s = sqrt(x.v);
    return compose(x, s, 0.5 / s, 0);
}
DECLIB_KERNEL_FUNCTION HyperDual sqrt(const HyperDual& x)
{
    const Real s = sqrt(x.v);
    return compose(x, s, 0.5 / s, -0.25 / (s * x.v));
}
DECLIB_KERNEL_FUNCTION Dual exp(const Dual& x)
{
    const Real e = exp(x.v);
    return compose(x, e, e, e);
}
DECLIB_KERNEL_FUNCTION HyperDual exp(const HyperDual& x)
{
    const Real e = exp(x.v);
    return compose(x, e, e, e);
}
DECLIB_KERNEL_FUNCTION Dual log(const Dual& x) { return compose(x, log(x.v), 1 / x.v, 0); }
DECLIB_KERNEL_FUNCTION HyperDual log(const HyperDual& x) { return compose(x, log(x.v), 1 / x.v, -1 / (x.v * x.v)); }
DECLIB_KERNEL_FUNCTION Dual abs(const Dual& x) { return x.v < 0 ? -x : x; }
DECLIB_KERNEL_FUNCTION HyperDual abs(const HyperDual& x) { return x.v < 0 ? -x : x; }
/// @brief x^p for a constant exponent (x > 0 where p is no integer).
DECLIB_KERNEL_FUNCTION Dual pow(const Dual& x, Real p)
{
    const Real y = pow(x.v, p);
    return compose(x, y, p * pow(x.v, p - 1), 0);
}
/// @copydoc pow(const Dual&, Real)
DECLIB_KERNEL_FUNCTION HyperDual pow(const HyperDual& x, Real p)
{
    const Real y = pow(x.v, p);
    return compose(x, y, p * pow(x.v, p - 1), p * (p - 1) * pow(x.v, p - 2));
}
DECLIB_KERNEL_FUNCTION Dual sin(const Dual& x) { return compose(x, sin(x.v), cos(x.v), 0); }
DECLIB_KERNEL_FUNCTION HyperDual sin(const HyperDual& x) { return compose(x, sin(x.v), cos(x.v), -sin(x.v)); }
DECLIB_KERNEL_FUNCTION Dual cos(const Dual& x) { return compose(x, cos(x.v), -sin(x.v), 0); }
DECLIB_KERNEL_FUNCTION HyperDual cos(const HyperDual& x) { return compose(x, cos(x.v), -sin(x.v), -cos(x.v)); }
DECLIB_KERNEL_FUNCTION Dual tanh(const Dual& x)
{
    const Real t = tanh(x.v);
    return compose(x, t, 1 - t * t, 0);
}
DECLIB_KERNEL_FUNCTION HyperDual tanh(const HyperDual& x)
{
    const Real t = tanh(x.v), d = 1 - t * t;
    return compose(x, t, d, -2 * t * d);
}

} // namespace declib::kernel

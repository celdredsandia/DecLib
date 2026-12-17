/**
 * @file derivative_quality.hpp
 * @brief DerivativeQuality: how good a derivative an operator or a graph can give.
 */
#pragma once

namespace declib {

/**
 * @brief How good a derivative is: the quality of a derivative an operator
 *        or a graph can give, from best to worst.
 *
 * Reported per order of derivative by NonlinearOperator::differentiability(),
 * BilinearOperator::differentiability(), NaryOperator::differentiability(),
 * PointwiseMap::differentiability(), ComposedOperator::derivative_quality(),
 * ComposedFunctional::derivative_quality() and the free function
 * derivative_quality() of expressions (the weakest node on the paths).
 */
enum class DerivativeQuality {
    Exact,       ///< The derivative of the discrete operator.
    /**
     * The derivative of the active branch of an operator that is smooth
     * only between switching points (a sharp upwind switch, a sharp TENO
     * cutoff, limiters, \f$|x|\f$, \f$\min\f$, \f$\max\f$): the
     * derivative wherever the operator is differentiable, one element of the
     * generalized derivative at a switching point.
     */
    Piecewise,
    Approximate, ///< Terms dropped or frozen (a Picard linearization): available only as an approximation.
    None         ///< No derivative of this order.
};

/// @brief The weaker of @p a and @p b (the later in the order Exact, Piecewise, Approximate, None).
[[nodiscard]] constexpr DerivativeQuality weakest(DerivativeQuality a, DerivativeQuality b) noexcept
{
    return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

/// @brief The name of @p q: `exact`, `piecewise`, `approximate` or `none`.
[[nodiscard]] const char* to_string(DerivativeQuality q) noexcept;

/**
 * @brief The quality of the first derivative of an operator that reports
 *        exact, active-branch and approximate linearizations by the three
 *        flags: the first that holds, in that order, or DerivativeQuality::None.
 */
[[nodiscard]] constexpr DerivativeQuality quality_of(bool exact, bool piecewise, bool approximate) noexcept
{
    return exact ? DerivativeQuality::Exact
                 : piecewise ? DerivativeQuality::Piecewise
                             : approximate ? DerivativeQuality::Approximate : DerivativeQuality::None;
}

} // namespace declib

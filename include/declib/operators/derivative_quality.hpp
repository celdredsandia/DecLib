/**
 * @file derivative_quality.hpp
 * @brief DerivativeQuality: how good a derivative an operator or a graph can give; Linearization: which one to use.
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

/**
 * @brief How a nonlinear map is linearized.
 *
 * See ComposedOperator::jacobian(), tangent(), adjoint() and
 * NonlinearOperator::approximate_jacobian(). As a kind of Jacobian,
 * Exact and Piecewise apply to every node of a graph (a node that has no
 * such derivative throws TypeError) and Approximate lets each node use
 * its own rule (Expr::linearized()); as the rule of one node, each value
 * names the derivative that node uses.
 */
enum class Linearization {
    Exact,       ///< The true derivative.
    Approximate, ///< The operator's cheaper linearization (NonlinearOperator::approximate_jacobian(), BilinearOperator::approximate_jacobian_left() and approximate_jacobian_right()).
    Frozen,      ///< The derivative of the node is dropped: its inputs are treated as constants.
    /**
     * The true derivative where the operator has one, else the derivative
     * of its active branch (NonlinearOperator::piecewise_jacobian(),
     * BilinearOperator::piecewise_jacobian_left() and
     * piecewise_jacobian_right(), NaryOperator::piecewise_derivative()):
     * for upwind switches, TENO cutoffs, limiters and the other rules that
     * are smooth only between switching points (DerivativeQuality::Piecewise).
     */
    Piecewise
};

} // namespace declib

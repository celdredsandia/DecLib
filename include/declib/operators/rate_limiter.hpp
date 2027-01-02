#pragma once
/**
 * @file declib/operators/rate_limiter.hpp
 * @brief Local bounds of 0-forms inside a time step: LimitedRate, which limits the whole rate of change at a point.
 */

#include <array>
#include <limits>
#include <memory>

#include "declib/forms/global_space.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/composed_functional.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/stencil.hpp"

namespace declib {

/// @brief Options of LimitedRate: the bounds of the values of a 0-form.
struct LimitedRateOptions {
    /**
     * @brief How the bounds of a point follow from the values before the step.
     *
     * The rules of RatioBounds for the values of the 0-form, over the points of @ref neighbourhood. RatioBounds::Relaxed
     * and RatioBounds::SmoothExtrema widen the bounds by second differences along the axes; a point takes the largest
     * widening of its axes.
     */
    RatioBounds bounds = RatioBounds::Local;
    /// The points that bound a point: RatioNeighbourhood::Star (those along the axes) or RatioNeighbourhood::Block.
    RatioNeighbourhood neighbourhood = RatioNeighbourhood::Star;
    /// The factor \f$r\f$ of the widening of RatioBounds::Relaxed and RatioBounds::SmoothExtrema.
    Real relaxation = 0.5;
    /// The lower bound of all values, which also cuts the local bounds; infinite for none.
    Real lower = -std::numeric_limits<Real>::infinity();
    /// The upper bound of all values.
    Real upper = std::numeric_limits<Real>::infinity();
};

/**
 * @brief What LimitedRate knows of a step beside the values and their rate, in an expression graph. Each entry may be empty.
 */
struct RateSurroundings {
    /// The smallest and the largest value that enters through the walls beside each point, the point's own value where
    /// nothing enters: 0-forms, both or none. The range of a point covers them. With a reference state, of the deviation.
    Expr least_entering, most_entering;
    /// A reference state \f$\bar f\f$ and its rate \f$\bar R\f$, both or none: the local bounds are then those of the
    /// deviation \f$f - \bar f\f$, and \f$\bar R\f$ passes whole. LimitedRateOptions::lower and LimitedRateOptions::upper
    /// bound \f$f\f$ and limit the whole rate after that.
    Expr reference, reference_rate;
};

/**
 * @brief \f$(f, R, \Delta t) \mapsto \theta R\f$: the rate of change of a 0-form, limited point by point so that the
 *        step \f$f - \Delta t\, \theta R\f$ stays in the range of the values around each point.
 *
 * With \f$[m, M]\f$ the range of \f$f\f$ over a point and its neighbours (LimitedRateOptions),
 * \f[ \theta = \begin{cases} \min\bigl(1, (f - m) / (\Delta t\, R)\bigr) & R > 0, \\
 *                            \min\bigl(1, (M - f) / (-\Delta t\, R)\bigr) & R < 0, \end{cases} \f]
 * so \f$\theta R\f$ is \f$R\f$ clipped to \f$[-(M - f), f - m] / \Delta t\f$. A 0-form has no fluxes to conserve, so each
 * point limits its own rate, whatever scheme and however many axes it comes from. The step keeps the range for every
 * \f$\Delta t\f$, and so does every SSP Runge-Kutta method made of such steps. The upwind rate is never clipped up to its full
 * Courant number, \f$\Delta t \sum_b |u^b| / h_b \le 1\f$; beyond it a limited transport is bounded but no longer
 * consistent.
 *
 * FaceBound::Monotone bounds each axis by its upwind neighbour alone, without the time step; the range of all neighbours
 * admits more of an accurate rate, in 2D and 3D most of all.
 *
 * Derivatives: a graph of stencil statements, differentiable in every input. Linearization::Approximate holds the factors
 * fixed, Linearization::Piecewise differentiates the active branch.
 */
class LimitedRate final {
public:
    /**
     * @brief The limiter for the 0-forms of @p functions.
     * @param functions  Scalar 0-forms of a structured grid, on either complex, straight or twisted.
     * @param options    The bounds.
     * @param evaluation How apply() evaluates its graph.
     * @throws TypeError for another space or an unstructured grid, a lower bound that is not below the upper one,
     *         RatioNeighbourhood::Axis, RatioBounds::Global without a finite bound, a negative relaxation, and
     *         RatioBounds::Relaxed or RatioBounds::SmoothExtrema on a grid whose stencil width is below 2.
     */
    [[nodiscard]] static std::shared_ptr<const LimitedRate>
    create(const SpacePtr& functions, const LimitedRateOptions& options = {}, ComposedOptions evaluation = {});

    /// @brief The 0-forms.
    [[nodiscard]] const SpacePtr& functions() const noexcept { return functions_; }
    /// @brief The space of the time step: one number.
    [[nodiscard]] const std::shared_ptr<const GlobalSpace>& steps() const noexcept { return steps_; }
    /// @brief The options.
    [[nodiscard]] const LimitedRateOptions& options() const noexcept { return options_; }

    /**
     * @brief The factors \f$\theta \in [0, 1]\f$, a 0-form, as a node of an expression graph.
     * @param least_entering, most_entering As RateSurroundings::least_entering and RateSurroundings::most_entering.
     * @throws TypeError for forms of other spaces, and for one entering value without the other.
     */
    [[nodiscard]] Expr factors(const Expr& f, const Expr& rate, const ScalarExpr& dt, const Expr& least_entering = {},
                               const Expr& most_entering = {}) const;
    /**
     * @brief The limited rate \f$\theta R\f$, or with a reference state \f$\bar R + \theta\, (R - \bar R)\f$ with the factors of
     *        the deviation, limited once more by the bounds of all values.
     * @throws TypeError as factors(), and for a reference state without its rate or the other way round.
     */
    [[nodiscard]] Expr operator()(const Expr& f, const Expr& rate, const ScalarExpr& dt, const RateSurroundings& around = {}) const;
    /// @brief The limited rate, with the time step a form of a GlobalSpace of one number.
    [[nodiscard]] Expr operator()(const Expr& f, const Expr& rate, const Expr& dt, const RateSurroundings& around = {}) const;

    /// @brief The limited rate as an operator of the arguments `f`, `rate` and `dt` (in steps()).
    [[nodiscard]] const ComposedPtr& rate_operator() const noexcept { return op_; }
    /// @brief The limited rate of a step @p dt, with the values of the grid alone as bounds. @throws TypeError as factors().
    void apply(const Form& f, const Form& rate, Real dt, Form& limited) const;

private:
    LimitedRate(SpacePtr functions, const LimitedRateOptions& options, ComposedOptions evaluation);

    SpacePtr functions_;
    LimitedRateOptions options_;
    std::shared_ptr<const GlobalSpace> steps_;
    // Without and with values that enter: the factors of the options, and those of a deviation, whose range the bounds of all
    // values do not cut (null with RatioBounds::Global); those of the latter bounds alone (null without any).
    std::array<std::shared_ptr<const StencilOperator>, 2> theta_, deviation_;
    std::shared_ptr<const StencilOperator> global_;
    ComposedPtr op_;
};

} // namespace declib

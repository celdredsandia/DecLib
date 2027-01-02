#pragma once
/**
 * @file
 * @brief WallFlux: what a velocity carries through the walls of the dual cells
 *        that a wall cuts.
 */

#include <memory>
#include <vector>

#include "declib/operators/composed.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/stencil.hpp"

namespace declib {

class ClosedWalls;

/**
 * @brief The fluxes of a density through the walls of a grid whose dual cells carry the densities.
 *
 * Scalar twisted \f$n\f$-forms hosted on the dual complex of a bounded grid have half cells at the walls. The
 * faces of those cells inside the domain are values of the fluxes (twisted \f$(n-1)\f$-forms); the piece of a
 * cell that lies in the wall is none, so \f$d F\f$ alone lets nothing pass there. This class gives the flux through
 * the wall pieces as densities: one form per bounded axis, holding in each cell cut by a wall across that axis what
 * leaves it there (negative for what enters), so that
 * \f[ d F + \sum_b W_b \f]
 * is the divergence with open walls. It is the closure of LieDerivative with inflow data, written as stencil
 * statements that are differentiable in all their inputs, exterior values included:
 * - where the velocity, extrapolated linearly from the two nearest faces, leaves the domain, the flux \f$t\f$ of the
 *   density extrapolated to the wall from the nearest faces parallel to it (WallFluxOptions::outflow_points);
 * - where it enters, the velocity times the density of the exterior values, extrapolated to the wall from outside;
 * - zero where the density has no exterior values (Form::has_exterior_values()): walls are closed without inflow data.
 *
 * The velocity \f$X\f$ is a flux, a twisted \f$(n-1)\f$-form; its exterior values, if it has any, complete the
 * faces cut at edges and corners. Needs a stencil width of 3, and three cells along each bounded
 * axis, two of them on each rank.
 *
 * On a mapped geometry the densities are physical, the value of a cell over its volume, and \f$X\f$ and \f$t\f$ the
 * physical fluxes, extrapolated in the coordinates of the reference grid: the closure of a LieDerivative with
 * ExtrusionOptions::geometric_carrier. With it a uniform density stays uniform through the walls too (on grids
 * that are uniform along the bounded axes). A stored carrier of fluxes() needs its flux \f$G\f$ from the same option.
 */
class WallFlux final {
public:
    /**
     * @brief The operator for the densities of @p density.
     * @param density Scalar twisted \f$n\f$-forms on the dual complex.
     * @param outflow_points The faces that extrapolate the flux to an outflow wall: 3 (quadratic) or 2 (linear, what
     *        LieDerivative takes for the upwind reconstruction).
     * @param closed Walls that nothing passes, or null: those of LieOptions::closed_walls.
     * @throws TypeError for other spaces, a grid without walls, a stencil width below 3, or another
     *         number of points.
     */
    [[nodiscard]] static std::shared_ptr<const WallFlux> create(const SpacePtr& density, int outflow_points = 3,
                                                                const std::shared_ptr<const ClosedWalls>& closed = nullptr);

    /// @brief The densities.
    [[nodiscard]] const SpacePtr& densities() const noexcept { return density_; }
    /// @brief The fluxes, twisted \f$(n-1)\f$-forms.
    [[nodiscard]] const SpacePtr& flux_space() const noexcept { return flux_space_; }
    /// @brief The bounded axes, ascending: one flux each.
    [[nodiscard]] const std::vector<int>& axes() const noexcept { return axes_; }

    /**
     * @brief What leaves the cells through the walls, one density per axis of axes().
     * @param X     The velocity as a flux.
     * @param alpha The density, with its exterior values.
     * @param t     Its flux through the faces inside, \f$i_X \alpha\f$.
     * @throws TypeError for forms of other spaces.
     */
    [[nodiscard]] std::vector<Expr> operator()(const Expr& X, const Expr& alpha, const Expr& t) const;
    /**
     * @brief The volume that leaves the cells through the walls where @p alpha has exterior values: the fluxes of the
     *        density 1, whose flux is @p X itself.
     */
    [[nodiscard]] std::vector<Expr> volume(const Expr& X, const Expr& alpha) const;

    /**
     * @brief The exterior value of @p alpha next to the walls through which @p carrier enters: the part of a cut cell
     *        outside the domain, zero in cells that nothing enters.
     * @param alpha   A density with exterior values.
     * @param carrier The flux of the carrier through the walls, some of the forms of volume() or operator().
     */
    [[nodiscard]] Expr entering(const Expr& alpha, const std::vector<Expr>& carrier) const;
    /// @brief The volumes that go with entering(): of the parts of the cut cells outside the domain, where
    ///        @p carrier enters.
    [[nodiscard]] Expr entering_volume(const std::vector<Expr>& carrier) const;

    /**
     * @brief The fluxes through the walls for RatioLimitedFlux and LimitedFlux, with the volume moved by @p X as the carrier.
     * @param X     The velocity as a flux.
     * @param alpha The density, with its exterior values.
     * @param t     Its high-order flux through the faces inside.
     */
    [[nodiscard]] WallFluxes fluxes(const Expr& X, const Expr& alpha, const Expr& t) const;
    /// @brief The same with the carrier @p mu, a density with exterior values, and its flux @p G through the faces inside.
    [[nodiscard]] WallFluxes fluxes(const Expr& X, const Expr& alpha, const Expr& t, const Expr& mu, const Expr& G) const;

    /**
     * @brief The state @p reference with its fluxes through the walls (FluxReference::walls), for LimitedFlux.
     *
     * They are the statements of operator() for the reference and its flux, through the walls that are open to the density
     * @p alpha, so at \f$\alpha = \bar\alpha\f$ they are its fluxes to the last digit. Where @p alpha has exterior values
     * the reference needs its own there: without them the range of the deviation covers all of @p alpha outside.
     * @param X         The velocity as a flux.
     * @param alpha     The density.
     * @param reference The reference state and its flux through the faces inside.
     * @param walls     The fluxes of the density, from fluxes().
     * @throws TypeError for a reference without its density or its flux, and for @p walls of other axes.
     */
    [[nodiscard]] FluxReference reference(const Expr& X, const Expr& alpha, FluxReference reference, const WallFluxes& walls) const;

private:
    WallFlux(SpacePtr density, int points, const ClosedWalls* closed);
    // The fluxes of alpha, through the walls that are open where `open` has exterior values.
    std::vector<Expr> through(const Expr& X, const Expr& alpha, const Expr& t, const Expr& open) const;

    SpacePtr density_, flux_space_;
    std::vector<int> axes_;
    // By axis: alpha -> its density at the wall from outside; (X, that density, t, alpha) -> flux; (X, alpha) -> volume.
    std::vector<std::shared_ptr<const StencilOperator>> outside_, flux_, volume_;
    // By the number of fluxes less one: (alpha, fluxes) -> its exterior value where one of them enters.
    std::vector<std::shared_ptr<const StencilOperator>> entering_, entering_volume_;
};

} // namespace declib

#pragma once
/**
 * @file closed_walls.hpp
 * @brief Walls that nothing passes, and forms continued smoothly beyond them.
 */

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "declib/forms/form.hpp"
#include "declib/operators/composed.hpp"

namespace declib {

/**
 * @brief Which parts of the walls of a grid are closed, and the values of forms beyond them.
 *
 * Exterior values (Form::set_exterior_values()) are inflow data: a transport operator reads them on the upwind side
 * of the faces at every wall. At a wall that nothing passes (a slip wall, along which the fluid moves) there are no data,
 * and zeros there are wrong ones: the cells of a form on the dual complex are cut by the wall and count with their outer part.
 *
 * continued() replaces the exterior values beyond the closed walls by the parabola through the three
 * nearest cells inside, along the normal of the wall, and keeps the others. LieOptions::closed_walls puts it before both
 * terms of a LieDerivative and lets no density through these walls.
 *
 * A wall may be closed in part (a slip wall with an open segment). Cells beyond two walls continue the values beyond one
 * of them across the other if that is closed.
 */
class ClosedWalls final : public std::enable_shared_from_this<ClosedWalls> {
public:
    /**
     * @brief Whether the wall across @p axis on side @p side (0 low, 1 high) is closed at the point @p x of the wall.
     *
     * @p x is a point of the grid: on a mapped geometry, of its reference grid. Called once for every cell beside the wall
     * and kind of cell, at the cell's centre.
     */
    using Predicate = std::function<bool(int axis, int side, std::span<const Real> x)>;

    /**
     * @brief The walls of @p manifold that @p closed marks.
     * @param manifold A structured grid with a wall, rectilinear or mapped.
     * @param closed The closed walls; empty: all of them.
     * @throws TypeError for a grid without walls or another geometry, and fewer than four cells along an axis with walls.
     */
    [[nodiscard]] static std::shared_ptr<const ClosedWalls> create(std::shared_ptr<const DiscreteManifold> manifold,
                                                                   Predicate closed = {});

    /// @brief The axes with walls, ascending.
    [[nodiscard]] const std::vector<int>& axes() const noexcept { return axes_; }

    /**
     * @brief The map from the forms of @p space to the same values and natural boundary data, with exterior values
     *        continued beyond the closed walls.
     *
     * Linear in the values and the exterior values together, with transpose.
     * @param space    Forms of any degree and bundle on this grid.
     * @param physical For twisted \f$n\f$-forms: continue the values over the volumes of the cells, so that a uniform density stays
     *                 uniform on mapped grids (ExtrusionOptions::geometric_carrier); else the values over the cells
     *                 of the reference grid. Without effect elsewhere.
     */
    [[nodiscard]] ComposedPtr continuation(const SpacePtr& space, bool physical = false) const;
    /**
     * @brief continuation() of @p alpha, in a graph.
     * @param alpha    A form on this grid.
     * @param physical As for continuation().
     * @param rule     What an approximate Jacobian of the graph takes for the derivative: Linearization::Exact, or
     *                 Linearization::Approximate to hold the values beyond the walls fixed. The matrix of a Jacobian
     *                 that is not the derivative of the graph's statements (Picard, of a WENO scheme) is a product
     *                 of matrices of owned values, which has no other way to agree with the action.
     */
    [[nodiscard]] Expr continued(const Expr& alpha, bool physical = false,
                                 Linearization rule = Linearization::Exact) const;

    /**
     * @brief A form of @p space whose exterior values, at every cell of the ghosted box, are 1 where the wall across
     *        @p axis nearest to the cell is closed beside it and 0 where it is open.
     */
    [[nodiscard]] std::shared_ptr<const Form> marks(const SpacePtr& space, int axis) const;

private:
    ClosedWalls(std::shared_ptr<const DiscreteManifold> manifold, Predicate closed);

    std::shared_ptr<const DiscreteManifold> manifold_;
    Predicate closed_;
    std::vector<int> axes_;
    mutable std::map<std::pair<std::string, int>, std::shared_ptr<const Form>> marks_;
};

} // namespace declib

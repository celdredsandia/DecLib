/**
 * @file boundary_nodes.hpp
 * @brief Boundary data as expression nodes: exterior values, natural and
 *        essential values, and strong inflow.
 *
 * Forms carry boundary data beside their owned values: natural data on the
 * extended dual boundary cells (Form::set_boundary_values()), exterior
 * values on the cells outside the domain (Form::set_exterior_values()) and
 * essential values on primal boundary cells (set_essential_values()). The
 * nodes here put such data on a form inside a graph, so that data which
 * change in time are a parameter that the caller refills, and the operators
 * downstream read them as they read the data of an argument.
 *
 * Boundary data are data, not degrees of freedom: as for every operator of
 * the library, derivatives hold the linear part in the owned values. The
 * nodes that take natural or exterior data from a form therefore have no
 * derivative in that form; a graph whose data depend on an argument has no
 * exact Jacobian (TypeError under Linearization::Exact), and the
 * approximate one freezes the data. Essential values are owned values, and
 * with_essential_values() is linear in both its inputs.
 */
#pragma once

#include <memory>
#include <vector>

#include "declib/forms/boundary_condition.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/skew.hpp"

namespace declib {

/**
 * @brief @p x with the exterior values of @p data.
 *
 * The result has the owned values and natural boundary data of @p x and
 * the exterior values of @p data (none if @p data has none), a form of the
 * same space, usually a parameter whose exterior values the caller sets
 * with Form::set_exterior_values() (inflow data of LieDerivative and
 * SkewLieDerivative). Linear in @p x with the identity as derivative; no
 * derivative in @p data (see the file comment).
 *
 * @throws TypeError if @p data is not of the type of @p x.
 */
[[nodiscard]] Expr with_exterior_values(const Expr& x, const Expr& data);

/**
 * @brief @p x with the natural boundary data @p g.
 *
 * @p g is a form of `x.space()->boundary_space()`, one value per boundary
 * dual cell, written as by Form::set_boundary_values(const Form&): the
 * result has the owned values and exterior values of @p x and the
 * boundary data @p g. Linear in @p x with the identity as derivative; no
 * derivative in @p g (see the file comment).
 *
 * @throws TypeError if @p x is hosted on the primal complex, or @p g is not
 *         in its boundary space.
 */
[[nodiscard]] Expr with_boundary_values(const Expr& x, const Expr& g);

/**
 * @brief @p x with the natural boundary data its space declares
 *        (FormSpace::with_natural(), written as set_natural_values() does).
 *
 * Linear in @p x with the identity as derivative.
 * @throws TypeError if the space of @p x declares no natural data (see has_natural_values()).
 */
[[nodiscard]] Expr with_natural_values(const Expr& x);

/**
 * @brief @p x with its values on the primal boundary cells of @p regions
 *        replaced by those of @p g: \f$P x + (I - P) g\f$.
 *
 * \f$P\f$ is boundary_projection() of the space of @p x on @p regions. @p g
 * is a form of the same type, usually a parameter that the caller fills
 * with set_essential_values() or from boundary data that change in time;
 * only its values on the cells of @p regions are read. Linear in @p x and
 * @p g, with exact derivatives \f$P\f$ and \f$I - P\f$.
 *
 * @throws TypeError if @p x is hosted on the dual complex, @p g is not of
 *         its type, or a region is invalid for it.
 */
[[nodiscard]] Expr with_essential_values(const Expr& x, const Expr& g, const std::vector<BoundaryRegion>& regions);

/// @brief with_essential_values(x, g, regions) on the regions of the essential conditions of the space of @p x.
[[nodiscard]] Expr with_essential_values(const Expr& x, const Expr& g);

/**
 * @brief @p x with the values that the essential conditions of its space
 *        prescribe (FormSpace::with_essential()), as apply_essential() writes them.
 *
 * with_essential_values(x, g) with \f$g\f$ the constant form that
 * set_essential_values() fills at this call: conditions read when the
 * graph is built. Linear in @p x, with the derivative \f$P\f$.
 * @throws TypeError if the space of @p x has no essential conditions.
 */
[[nodiscard]] Expr with_essential_values(const Expr& x);

/**
 * @brief The strong inflow condition of @p L on @p alpha: its inflow cells
 *        set to its inflow data (SkewLieDerivative::impose_inflow()).
 *
 * The data are the exterior values of @p alpha on the inflow cells, so
 * inflow data that change in time enter as
 * `impose_inflow(L, with_exterior_values(alpha, data))`. Affine in
 * @p alpha, with the derivative \f$\mathrm{diag}(1 - m)\f$, \f$m\f$ the
 * inflow cells (SkewLieDerivative::inflow_cells()). The identity on a
 * periodic grid.
 *
 * @throws TypeError if @p alpha is not in the domain of @p L.
 */
[[nodiscard]] Expr impose_inflow(std::shared_ptr<const SkewLieDerivative> L, const Expr& alpha);

} // namespace declib

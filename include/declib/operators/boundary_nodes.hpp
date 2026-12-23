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
 * Boundary data are differentiable inputs. Tangents and covectors carry
 * data beside their values (Form::add_data(), Form::data_dot()):
 * with_boundary_values() and with_exterior_values() are linear in the form
 * and the data together, so the tangent of the result carries the data of
 * the direction, and the adjoint returns the data part of the covector to
 * the data input. Operators downstream that read the data state it
 * (LinearOperator::reads_boundary_data() and the like) and give their
 * transposes with the data parts (LinearOperator::has_data_transpose());
 * a graph whose data depend on a leaf and reach a node without a derivative
 * in them has no exact derivative (TypeError naming the node under
 * Linearization::Exact and Piecewise), and the approximate one freezes the
 * data. Assembled matrices and the solvers keep the linear part in the
 * owned values. Essential values are owned values: with_essential_values()
 * is linear in both its inputs, essential_data() makes the data a leaf and
 * constrained_residual() builds the residual the solvers solve.
 */
#pragma once

#include <memory>
#include <vector>

#include "declib/forms/boundary_condition.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/nonlinear_operator.hpp"
#include "declib/operators/skew.hpp"

namespace declib {

/**
 * @brief @p x with the exterior values of @p data.
 *
 * The result has the owned values and natural boundary data of @p x and
 * the exterior values of @p data (none if @p data has none), a form of the
 * same space, usually a parameter whose exterior values the caller sets
 * with Form::set_exterior_values() (inflow data of LieDerivative and
 * SkewLieDerivative). Linear in @p x and @p data together: the derivative
 * in @p x keeps the owned values and natural data of the direction, the
 * derivative in @p data takes its exterior values; the transposes split a
 * covector the same way (see the file comment).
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
 * boundary data @p g. Linear in @p x and @p g together: the derivative in
 * @p x drops the natural data of the direction, the derivative in @p g
 * writes the direction of @p g as natural data (the corners of a dual
 * k-form, \f$k \le n - 2\f$, derived from the faces and owned values as
 * Form::set_boundary_values() derives them); the transpose in @p g returns
 * the natural-data part of a covector as a form of the boundary space (see
 * the file comment).
 *
 * @throws TypeError if @p x is hosted on the primal complex, or @p g is not
 *         in its boundary space.
 */
[[nodiscard]] Expr with_boundary_values(const Expr& x, const Expr& g);

/**
 * @brief @p x read on the boundary, as Form::boundary_values() reads it: a
 *        form of `x.space()->boundary_space()`.
 *
 * For @p x hosted on the primal complex the trace (a Trace node); hosted on
 * the dual complex its natural boundary data, the inverse of
 * with_boundary_values(): `boundary_values(with_boundary_values(x, g))` is
 * @p g. Linear in @p x and its data together, with the derivative the
 * operator itself. The owned values of a dual-hosted @p x do not enter, so
 * the assembled matrix is zero and the transpose has only a data part,
 * \f$\beta_{\sigma'_F} = s_{\sigma,F}\, g_\sigma\f$ on the faces and zero on
 * the cells beyond two or more walls.
 *
 * It lets a graph use wall values that an operator wrote into the data of
 * its result, for example \f$-d_\partial B_w\f$ with \f$B_w\f$ from
 * TriskWallClosure::wall_bernoulli_node().
 *
 * @throws TypeError for \f$n\f$-forms and forms already on the boundary.
 */
[[nodiscard]] Expr boundary_values(const Expr& x);

/**
 * @brief @p x with the natural boundary data its space declares
 *        (FormSpace::with_natural(), written as set_natural_values() does).
 *
 * Affine in @p x (NaryOperator::is_affine(), the declared data being the
 * constant part); the derivative keeps the owned and exterior values of the
 * direction and drops its natural data.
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
 * @brief A form of @p space with the values its essential conditions
 *        prescribe (set_essential_values()), for a parameter leaf.
 *
 * with_essential_values(x) reads the conditions when the graph is built and
 * makes a constant. To differentiate against the essential data, or to
 * change them without building the graph again, make them a leaf:
 * `auto g = essential_data(V); Expr G = Expr::parameter(g, "g");` and use
 * `with_essential_values(x, G)`. The caller refills `*g` (for instance with
 * set_essential_values() after the conditions changed in time); adjoint()
 * with respect to `G` gives the covector of the data on the constrained
 * cells (zero elsewhere).
 *
 * @throws TypeError if @p space has no essential conditions.
 */
[[nodiscard]] std::shared_ptr<Form> essential_data(const SpacePtr& space);

/**
 * @brief The residual that NonlinearSolver and LinearSolver solve for a
 *        space with essential conditions, as one graph:
 *        \f$R(x, g) = P\, G(P x + (I - P) g) + (I - P)(x - g)\f$.
 *
 * \f$P\f$ is boundary_projection() of the space of @p x on @p regions:
 * the residual of @p G at with_essential_values(x, g) on the free cells and
 * \f$x - g\f$ on the constrained ones. At the solver's iterates, whose
 * constrained values are \f$g\f$, it equals the residual the solver
 * evaluates, and it is zero at the solution; so the adjoint of a model
 * differentiates the residual its solver solved, in \f$x\f$ and in the
 * essential data \f$g\f$ (a leaf, see essential_data()).
 *
 * @throws TypeError if @p G does not map the space of @p x to a space of
 *         the same type, or @p g is not of that type.
 */
[[nodiscard]] Expr constrained_residual(const NonlinearPtr& G, const Expr& x, const Expr& g,
                                        const std::vector<BoundaryRegion>& regions);

/// @brief constrained_residual() on the regions of the essential conditions of the space of @p x.
[[nodiscard]] Expr constrained_residual(const NonlinearPtr& G, const Expr& x, const Expr& g);

/**
 * @brief The strong inflow condition of @p L on @p alpha: its inflow cells
 *        set to its inflow data (SkewLieDerivative::impose_inflow()).
 *
 * The data are the exterior values of @p alpha on the inflow cells, so
 * inflow data that change in time enter as
 * `impose_inflow(L, with_exterior_values(alpha, data))`. Affine in
 * @p alpha, with the derivative \f$\mathrm{diag}(1 - m)\f$, \f$m\f$ the
 * inflow cells (SkewLieDerivative::inflow_cells()), plus the data of the
 * direction on the inflow cells: linear in the owned values and the inflow
 * data together, so the data are differentiable inputs (the transpose
 * returns the exterior part of the covector on the inflow cells). The
 * identity on a periodic grid.
 *
 * @throws TypeError if @p alpha is not in the domain of @p L.
 */
[[nodiscard]] Expr impose_inflow(std::shared_ptr<const SkewLieDerivative> L, const Expr& alpha);

} // namespace declib

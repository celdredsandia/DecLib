/**
 * @file boundary_condition.hpp
 * @brief Boundary regions, essential and natural boundary conditions.
 */
#pragma once

#include <memory>
#include <optional>
#include <string>

#include "declib/core/types.hpp"
#include "declib/geometry/geometry.hpp"

namespace declib {

class Form;

/// @brief Low or high end of a structured-grid axis.
enum class Side {
    Low, ///< Index 0 along the axis.
    High ///< Last index along the axis.
};

/**
 * @brief A part of \f$\partial M\f$.
 *
 * Structured grids name boundary faces by axis and side; unstructured
 * meshes will name them by a `DMLabel` value.
 */
class BoundaryRegion {
public:
    /// @brief The whole boundary.
    [[nodiscard]] static BoundaryRegion all() noexcept;

    /// @brief One face of a structured box: the @p side end of axis @p axis.
    [[nodiscard]] static BoundaryRegion face(int axis, Side side) noexcept;

    /// @brief Cells marked with @p value in the `DMLabel` named @p label (unstructured grids).
    [[nodiscard]] static BoundaryRegion label(std::string label, int value);

    /// @brief True for all().
    [[nodiscard]] bool is_all() const noexcept { return !axis_ && label_.empty(); }

    /// @brief The axis of a face() region.
    [[nodiscard]] std::optional<int> axis() const noexcept { return axis_; }

    /// @brief The side of a face() region.
    [[nodiscard]] Side side() const noexcept { return side_; }

    /// @brief The label name of a label() region, empty otherwise.
    [[nodiscard]] const std::string& label_name() const noexcept { return label_; }

private:
    BoundaryRegion() = default;

    std::optional<int> axis_;
    Side side_ = Side::Low;
    std::string label_;
    int label_value_ = 0;
};

/**
 * @brief An essential (strong) boundary condition.
 *
 * Fixes the values of a form on the cells of its host complex that lie in
 * @ref region. Attach conditions with FormSpace::with_essential() and
 * impose them on an assembled system with apply_essential(), which
 * eliminates the constrained rows and columns, so the remaining degrees of
 * freedom form the relative cochain space \f$C^k(M, \partial M)\f$ (or
 * relative to a part of \f$\partial M\f$).
 *
 * For a \f$k\f$-form with \f$k \ge 1\f$ the condition can also prescribe
 * the trace of the codifferential, \f$\mathrm{tr}\,\delta_w u\f$
 * (@ref codifferential_value): the values of the \f$(k-1)\f$-form
 * \f$\delta_w u\f$ on the primal boundary cells of @ref region, which
 * hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&) reads; empty
 * means \f$\mathrm{tr}\,\delta_w u = 0\f$ there.
 *
 * Natural conditions are values on the extended dual boundary cells, see
 * NaturalCondition and Form::set_boundary_values().
 */
struct EssentialCondition {
    BoundaryRegion region = BoundaryRegion::all(); ///< Where the condition holds.
    /// @brief Prescribed form; empty means homogeneous (zero) values.
    std::optional<FormFunction> value;
    /// @brief How @ref value is read; degree-1 forms in 2D must say. See FieldKind.
    FieldKind kind = FieldKind::Components;
    /**
     * @brief Prescribed values as a form on the boundary, instead of @ref value.
     *
     * A form of the constrained space's boundary_space() (one value per
     * primal boundary cell, as Trace gives); the condition fixes the values
     * on the cells in @ref region to it. Set at most one of @ref value and
     * @ref boundary_value; see from_boundary_form().
     */
    std::shared_ptr<const Form> boundary_value;
    /**
     * @brief \f$\mathrm{tr}\,\delta_w u\f$: the \f$(k-1)\f$-form (same orientation and
     *        bundle) that \f$\delta_w u\f$ takes on the primal boundary cells of @ref region.
     *
     * Read by hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&);
     * empty means zero. Only for \f$k \ge 1\f$.
     */
    std::optional<FormFunction> codifferential_value;
    /// @brief How @ref codifferential_value is read; degree-1 forms in 2D must say. See FieldKind.
    FieldKind codifferential_kind = FieldKind::Components;

    /// @brief The condition that fixes the values in @p region to the boundary form @p g.
    [[nodiscard]] static EssentialCondition from_boundary_form(BoundaryRegion region, const Form& g);
};

/**
 * @brief A natural boundary condition: data on the extended dual boundary cells.
 *
 * Forms hosted on the dual complex have no degrees of freedom on the
 * boundary; operators read data on the extended dual boundary cells instead
 * (Form::set_boundary_values()). A natural condition declares such data on
 * a space, for the forms of the Hodge Laplacian of a \f$k\f$-form \f$u\f$
 * that are hosted on the dual complex:
 *
 * | \f$u\f$ hosted on | data | read by |
 * |---|---|---|
 * | primal complex | \f$\mathrm{tr}\star_{w_k} u\f$ (@ref star_value) | the dual \f$d\f$ in \f$\delta_w u\f$ |
 * | primal complex | \f$\mathrm{tr}\star_{w_{k+1}} du\f$ (@ref star_derivative_value) | the dual \f$d\f$ in \f$\delta_w
 * du\f$ | | dual complex | \f$\mathrm{tr}\,u\f$ (@ref value) | \f$du\f$: LinearSolver writes it into the solution | |
 * dual complex | \f$\mathrm{tr}\,\delta_w u\f$ (@ref codifferential_value) | \f$d(\delta_w u)\f$ |
 *
 * The material stars \f$\star_{w_j}\f$ are those of the MaterialSet the
 * operator is built with, so with a material the data are the weighted
 * fluxes (for diffusion, \f$\mathrm{tr}\star_w du\f$ is the normal flux
 * \f$-w\, \partial_\nu u\f$ up to sign). Each function is read like the
 * argument of FormSpace::from_function(), as a form of the type of the form
 * whose boundary cells it fills: \f$\star u\f$ is an \f$(n-k)\f$-form of the
 * opposite orientation, \f$\star du\f$ an \f$(n-k-1)\f$-form, \f$\delta u\f$ a
 * \f$(k-1)\f$-form of the orientation of \f$u\f$. An empty function means
 * homogeneous data, which is also what a region without a condition gets.
 *
 * Attach conditions with FormSpace::with_natural(). The operators that read
 * them are hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&),
 * codifferential(const Expr&, const MaterialSet&, const HodgeOptions&) and
 * hodge_laplacian_terms(), which add the data as the constant part of an
 * affine expression, and LinearSolver, which writes @ref value into the
 * solution as set_natural_values() does. On a form hosted on the primal
 * complex the essential conditions of the partial differential equation,
 * \f$\mathrm{tr}\,u\f$ and \f$\mathrm{tr}\,\delta u\f$, are EssentialCondition;
 * natural conditions on \f$\star u\f$ hosted on the primal complex (a form
 * hosted on the dual complex with \f$\mathrm{tr}\star u\f$ prescribed) are not
 * implemented yet: solve for \f$v = \star u\f$ instead.
 */
struct NaturalCondition {
    BoundaryRegion region = BoundaryRegion::all(); ///< Where the condition holds.
    /// @brief \f$\mathrm{tr}\star_{w_k} u\f$ (\f$u\f$ hosted on the primal complex, \f$k \ge 1\f$); empty means zero.
    std::optional<FormFunction> star_value;
    /// @brief How @ref star_value is read. See FieldKind.
    FieldKind star_kind = FieldKind::Components;
    /// @brief \f$\mathrm{tr}\star_{w_{k+1}} du\f$ (\f$u\f$ hosted on the primal complex, \f$k < n\f$); empty means zero.
    std::optional<FormFunction> star_derivative_value;
    /// @brief How @ref star_derivative_value is read. See FieldKind.
    FieldKind star_derivative_kind = FieldKind::Components;
    /// @brief \f$\mathrm{tr}\,u\f$ (\f$u\f$ hosted on the dual complex, \f$k < n\f$); empty means zero.
    std::optional<FormFunction> value;
    /// @brief How @ref value is read. See FieldKind.
    FieldKind kind = FieldKind::Components;
    /// @brief \f$\mathrm{tr}\,\delta_w u\f$ (\f$u\f$ hosted on the dual complex, \f$k \ge 1\f$); empty means zero.
    std::optional<FormFunction> codifferential_value;
    /// @brief How @ref codifferential_value is read. See FieldKind.
    FieldKind codifferential_kind = FieldKind::Components;
};

} // namespace declib

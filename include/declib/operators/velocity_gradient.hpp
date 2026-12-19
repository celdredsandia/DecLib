/**
 * @file velocity_gradient.hpp
 * @brief The gradient \f$\nabla X\f$ of a vector field at the centers of the cells of a space.
 */
#pragma once

#include <memory>
#include <mutex>

#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib::ir {
class MatrixStencil;
} // namespace declib::ir

namespace declib {

/**
 * @brief The velocity gradient \f$\partial_b X^a\f$ at the centers of the
 *        storage cells of a target space.
 *
 * The Lie derivative of a form with values in the tangent or cotangent
 * bundle has a term that acts on the fiber with \f$\nabla X\f$ (see
 * LieDerivative); this operator supplies it. Its domain is the space of
 * \f$X\f$: a twisted \f$(n-1)\f$-form (a flux) or a straight vector-valued
 * 0-form, as for InteriorProduct. Its range has the cells, degree and
 * orientation of @p target and values in Bundle::trivial(\f$n^2\f$), with
 * \f$\partial_b X^a\f$ at component \f$a n + b\f$ (a scalar range in 1D).
 * Its values are **point values** at the cell centers, not integrals over
 * the cells.
 *
 * **Scheme.** \f$X\f$ is first read at the primal cell centers with
 * ProxyReconstruction (FieldKind::NMinusOneForm for a flux,
 * FieldKind::Components for a vector). Then, along each axis \f$b\f$, the
 * derivative is a central difference of those values centered on the
 * target cell's center: over two cells where the center lies on a line of
 * cell centers, over one cell where it lies between two; along the other
 * axes the values are averaged the same way. On a non-periodic axis, where
 * those stencils would reach past the first or last cell center, they are
 * replaced by the one-sided stencils through the three nearest centers
 * (the derivative or value of the quadratic through them), so the boundary
 * cells need no data from outside the box. The result is second order
 * accurate on uniform grids and exact for affine \f$X\f$, up to the boundary.
 *
 * On a structured mapped geometry the differences are taken on the
 * reference grid, of the Cartesian components of \f$X\f$ (ProxyReconstruction
 * applies the Piola map), and the chain rule gives the physical gradient,
 * \f$\partial_c X^a = \sum_b \partial_{\xi_b} X^a\, (J^{-1})_{bc}\f$ with
 * \f$J\f$ at the reference centre of the target cell: second order on smooth
 * maps, exact for affine \f$X\f$ on affine maps.
 *
 * Its matrix is assembled once at creation. Rectilinear and structured
 * mapped geometries are supported; a non-periodic axis needs at least 3
 * cells, and 2 on each rank.
 */
class VelocityGradient final : public LinearOperator {
public:
    /**
     * @brief \f$\nabla X\f$ for \f$X\f$ in @p vector_space at the cells of @p target.
     * @throws TypeError if @p vector_space does not hold a vector field (see
     *         representation_of()), the spaces are on different manifolds,
     *         either is a boundary space, the geometry is not uniform, or a
     *         non-periodic axis has too few cells.
     */
    [[nodiscard]] static std::shared_ptr<const VelocityGradient> create(SpacePtr vector_space, SpacePtr target);

    ~VelocityGradient() override;
    VelocityGradient(const VelocityGradient&) = delete;
    VelocityGradient& operator=(const VelocityGradient&) = delete;

    [[nodiscard]] const SpacePtr& domain() const noexcept override { return domain_; }
    [[nodiscard]] const SpacePtr& range() const noexcept override { return range_; }
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override { return "velocity_gradient"; }

    /// @cond INTERNAL
    // The rows of the matrix as stencil rows (built on first use; null when they do not fit the ghost layers).
    [[nodiscard]] const ir::MatrixStencil* stencil() const;
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    VelocityGradient(SpacePtr vector_space, SpacePtr target);

    SpacePtr domain_, range_;
    Mat A_ = nullptr;
    mutable std::once_flag stencil_once_;
    mutable std::shared_ptr<const ir::MatrixStencil> stencil_;
};

} // namespace declib

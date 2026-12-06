/**
 * @file boundary_space.hpp
 * @brief Spaces of discrete forms on the boundary of the domain.
 */
#pragma once

#include <memory>

#include <petscdm.h>
#include <petscvec.h>

#include "declib/forms/form_space.hpp"

namespace declib {

/**
 * @brief The space \f$\Lambda^k(\partial M)\f$ of discrete \f$k\f$-forms on the boundary.
 *
 * The boundary \f$\partial M\f$ of a box is an \f$(n-1)\f$-dimensional
 * complex. Its primal cells are the primal cells of \f$M\f$ that lie in the
 * boundary faces; its dual cells are the extended dual cells that lie in the
 * boundary. A primal cell \f$\sigma\f$ on an edge
 * or corner of the box lies in several faces and has one extended dual
 * partner \f$\sigma'_F\f$ in each; together they make up its dual cell
 * \f$\sigma'\f$ in \f$\partial M\f$, of measure
 * \f$|\sigma'| = \sum_F |\sigma'_F|\f$.
 *
 * A boundary space has the same FormType as the domain space it comes from
 * (FormSpace::boundary_space()) and lives on the same complex:
 * - **Hosted on the primal complex:** one value per primal boundary
 *   \f$k\f$-cell, the trace of a domain form (Form::boundary_values(),
 *   Trace).
 * - **Hosted on the dual complex:** one value per boundary dual
 *   \f$k\f$-cell \f$\sigma'\f$, the natural boundary data of a domain form
 *   gathered over the faces, \f$g_{\sigma} = \sum_F s_{\sigma,F}\, \beta_{\sigma'_F}\f$.
 *   The signs orient \f$\sigma'\f$ so that its outer orientation agrees
 *   with the inner orientation of its primal partner \f$\sigma\f$ (an
 *   \f$(n-1-k)\f$-cell) in \f$\partial M\f$ oriented by the outward normal,
 *   which makes every sign of the BoundaryTopologicalPairing \f$\pm 1\f$
 *   uniform.
 *
 * In both cases the values are indexed by primal boundary cells, in the
 * same order for a space and its partner of degree \f$n-1-k\f$, so the
 * BoundaryHodgeStar is diagonal. Boundary values are degrees of freedom of
 * the boundary space, so operators between boundary spaces are ordinary
 * LinearOperator objects with assembled matrices.
 *
 * Boundary spaces have no essential conditions and no boundary of their
 * own; the domain operators (exterior derivative, Hodge star, products)
 * reject them. On a grid that is periodic in every direction the space is
 * empty.
 */
class BoundaryFormSpace final : public FormSpace {
public:
    /// @cond INTERNAL
    struct Data;
    /// @endcond

    /// @brief Created by DiscreteManifold::boundary_space(); not called directly.
    BoundaryFormSpace(std::shared_ptr<const DiscreteManifold> manifold, FormType type);
    ~BoundaryFormSpace() override;
    BoundaryFormSpace(const BoundaryFormSpace&) = delete;
    BoundaryFormSpace& operator=(const BoundaryFormSpace&) = delete;

    [[nodiscard]] bool is_boundary() const noexcept override { return true; }

    /// @brief The domain space whose traces or boundary data this space holds.
    [[nodiscard]] const SpacePtr& domain_space() const noexcept;

    /// @brief Dimension of the primal boundary cells that index the values: \f$k\f$ or \f$n-1-k\f$.
    [[nodiscard]] int cell_dimension() const noexcept;

    /// @brief \f$|\sigma|\f$ for every value, in the layout of this space. Owned by the space.
    [[nodiscard]] Vec primal_measures() const noexcept;

    /// @brief \f$|\sigma'| = \sum_F |\sigma'_F|\f$ (codimension 1) for every value. Owned by the space.
    [[nodiscard]] Vec dual_measures() const noexcept;

    /// @brief A `DMShell` with `VECKOKKOS` vectors; local and global vectors hold the same values.
    [[nodiscard]] DM dm() const noexcept override;
    [[nodiscard]] std::size_t local_size() const override;
    [[nodiscard]] PetscInt global_size() const override;

    /// @brief Throws TypeError: boundary spaces have no boundary.
    [[nodiscard]] IS boundary_indices(const BoundaryRegion& region) const override;

    /// @cond INTERNAL
    [[nodiscard]] const Data& data() const noexcept { return *data_; }
    /// @endcond

protected:
    [[nodiscard]] SpacePtr clone_with(std::vector<EssentialCondition> essential,
                                      std::vector<NaturalCondition> natural) const override;
    void validate_region(const BoundaryRegion& region) const override;
    void de_rham(const FormFunction& components, Form& out, Quadrature quad) const override;

private:
    std::unique_ptr<Data> data_;
};

} // namespace declib

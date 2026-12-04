/**
 * @file hodge_star.hpp
 * @brief The discrete Hodge stars of the domain and of its boundary.
 */
#pragma once

#include <memory>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/geometry/material.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

namespace detail {
struct StencilOp;
}

/// @brief Discretization of the Hodge star.
enum class HodgeScheme {
    /**
     * Ratio of measures, \f$(\star_k)_{\sigma\sigma} = |\star\sigma| / |\sigma|\f$
     * for straight-to-twisted. Requires an orthogonal geometry
     * (Geometry::is_orthogonal()).
     */
    Diagonal,
    /**
     * Mass matrix of tensor-product Whitney forms on each cell. Symmetric
     * positive definite on any mapped geometry, but not diagonal, so its
     * inverse is a solve. Not implemented yet.
     */
    Galerkin,
    /// Wider-stencil, higher-order stars. Reserved.
    HighOrder
};

/**
 * @brief The Hodge star \f$\star_k : \Lambda^k \to \tilde\Lambda^{n-k}\f$.
 *
 * Maps a \f$k\f$-form to an \f$(n-k)\f$-form of the opposite orientation,
 * which under either GridMapping lives on the opposite complex but on the
 * same primal cells. It carries the metric: it is the only first-order
 * operator that reads the Geometry.
 *
 * In the continuum \f$\star\star = (-1)^{k(n-k)}\f$; the Diagonal scheme
 * builds \f$\star_{n-k}\f$ on the opposite complex so that this holds
 * exactly.
 *
 * This is the star of the domain: on a grid with boundaries it maps between
 * primal cells and the dual cells that cross them (half cells at the
 * boundary). The extended dual cells that lie in the boundary are reached by
 * BoundaryHodgeStar instead.
 *
 * **Material star.** With a Material \f$w\f$ the star is
 * \f$\star_w = w\star\f$: the Diagonal scheme multiplies the entry of every
 * primal–dual pair by the pair's diamond average \f$\bar w_\sigma\f$
 * (Material::pair_weights()),
 * \f[ (\star_w)_{\sigma\sigma} = \bar w_\sigma \frac{|\star\sigma|}{|\sigma|}, \f]
 * in both directions. Then \f$\star_w\star_w = (-1)^{k(n-k)} \bar w^2\f$,
 * \f$\star_w^{-1} = \star_{1/w}\f$ (Material::reciprocal()) and
 * \f$\langle \alpha, \star_w \alpha \rangle \ge 0\f$ hold exactly, and a
 * constant \f$w = c\f$ gives \f$c\star\f$.
 */
class HodgeStar final : public LinearOperator {
public:
    /**
     * @brief Build \f$\star\f$ on @p domain.
     * @param domain Space of \f$k\f$-forms of either orientation.
     * @param scheme Discretization.
     * @param material Optional material coefficient (null: \f$w = 1\f$).
     * @return Operator with range `manifold.space(n-k, opposite orientation, same bundle)`.
     * @throws TypeError if @p scheme does not support the geometry, if
     *         @p material lives on another geometry, or for a tensor
     *         material on a degree with no proxy axis (see Material).
     */
    [[nodiscard]] static std::shared_ptr<const HodgeStar> create(SpacePtr domain,
                                                                 HodgeScheme scheme = HodgeScheme::Diagonal,
                                                                 MaterialPtr material = nullptr);

    ~HodgeStar() override;

    /// @brief The discretization in use.
    [[nodiscard]] HodgeScheme scheme() const noexcept;

    /// @brief The material coefficient, or null for \f$w = 1\f$.
    [[nodiscard]] const MaterialPtr& material() const noexcept { return material_; }

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] bool is_diagonal() const noexcept override;
    [[nodiscard]] std::string name() const override;

private:
    HodgeStar(SpacePtr domain, HodgeScheme scheme, MaterialPtr material);

    SpacePtr domain_;
    SpacePtr range_;
    HodgeScheme scheme_;
    MaterialPtr material_;
    Vec weighted_num_ = nullptr; // measure(range) * pair weights, when weighted
    std::shared_ptr<const detail::StencilOp> stencil_;
};

/**
 * @brief The Hodge star of the boundary,
 *        \f$\star_\partial : \Lambda^k(\partial M) \to \tilde\Lambda^{n-1-k}(\partial M)\f$.
 *
 * Maps between boundary spaces (BoundaryFormSpace): from forms on the primal
 * \f$k\f$-cells that lie in the boundary to forms on their dual cells in
 * the boundary, made of the extended dual cells that hold natural boundary
 * data, or back. Both are cells of the \f$(n-1)\f$-dimensional boundary, so
 * the ratio uses their measures in it (codimension-1 measures). A primal
 * boundary cell \f$\sigma\f$ and its boundary dual cell \f$\sigma'\f$
 * (made of one part \f$\sigma'_F\f$ per boundary face \f$F\f$ that holds
 * \f$\sigma\f$, \f$|\sigma'| = \sum_F |\sigma'_F|\f$) index the same value
 * in both spaces, so the star is diagonal:
 * \f[
 *   (\star_\partial \alpha)_{\sigma'} = \frac{|\sigma'|}{|\sigma|}\, \alpha_\sigma ,
 *   \qquad
 *   (\star_\partial \beta)_{\sigma} = (-1)^{k(n-1-k)} \frac{|\sigma|}{|\sigma'|}\, \beta_{\sigma'} ,
 * \f]
 * for a primal-hosted \f$\alpha\f$ and a dual-hosted \f$\beta\f$
 * (\f$k\f$ the dimension of \f$\sigma\f$). With the orientation of the
 * boundary dual cells (see BoundaryFormSpace),
 * \f$\langle \alpha, \star_\partial \alpha \rangle_\partial \ge 0\f$ and
 * \f$\star_\partial \star_\partial = (-1)^{k(n-1-k)}\f$ exactly.
 *
 * It is a LinearOperator like the star of the domain: assemble() gives the
 * diagonal matrix, inverse() is exact, and pairing_adjoint() uses the signs
 * of BoundaryTopologicalPairing. To start from a form of the domain, take
 * its boundary values first (Form::boundary_values(), Trace); to turn the
 * result into natural boundary data, use Form::set_boundary_values(const Form&).
 * Needs an orthogonal geometry.
 */
class BoundaryHodgeStar final : public LinearOperator {
public:
    /**
     * @brief Build \f$\star_\partial\f$ on @p domain.
     * @param domain A boundary space of \f$k\f$-forms hosted on either complex,
     *        or a domain space, in which case its boundary_space() is used.
     * @param scheme Discretization; only HodgeScheme::Diagonal is implemented.
     * @return Operator with range the boundary space of degree \f$n-1-k\f$,
     *         opposite orientation and the same bundle.
     * @throws TypeError for \f$n\f$-forms, another scheme, a non-orthogonal
     *         geometry or a topology without extended dual boundary cells.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryHodgeStar>
    create(SpacePtr domain, HodgeScheme scheme = HodgeScheme::Diagonal);

    ~BoundaryHodgeStar() override;

    /// @brief The discretization in use.
    [[nodiscard]] HodgeScheme scheme() const noexcept;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] bool is_diagonal() const noexcept override { return true; }
    [[nodiscard]] std::string name() const override;

private:
    BoundaryHodgeStar(SpacePtr domain, HodgeScheme scheme);

    SpacePtr domain_;
    SpacePtr range_;
    HodgeScheme scheme_;
    Vec diagonal_ = nullptr;
};

} // namespace declib

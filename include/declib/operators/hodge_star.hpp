/**
 * @file hodge_star.hpp
 * @brief The discrete Hodge stars of the domain and of its boundary.
 */
#pragma once

#include <memory>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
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
 */
class HodgeStar final : public LinearOperator {
public:
    /**
     * @brief Build \f$\star\f$ on @p domain.
     * @param domain Space of \f$k\f$-forms of either orientation.
     * @param scheme Discretization.
     * @return Operator with range `manifold.space(n-k, opposite orientation, same bundle)`.
     * @throws TypeError if @p scheme does not support the geometry.
     */
    [[nodiscard]] static std::shared_ptr<const HodgeStar> create(SpacePtr domain,
                                                                 HodgeScheme scheme = HodgeScheme::Diagonal);

    /// @brief The discretization in use.
    [[nodiscard]] HodgeScheme scheme() const noexcept;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] bool is_diagonal() const noexcept override;
    [[nodiscard]] std::string name() const override;

private:
    HodgeStar(SpacePtr domain, HodgeScheme scheme);

    SpacePtr domain_;
    SpacePtr range_;
    HodgeScheme scheme_;
    std::shared_ptr<const detail::StencilOp> stencil_;
};

/**
 * @brief The Hodge star of the boundary,
 *        \f$\star_\partial : \Lambda^k(\partial M) \to \tilde\Lambda^{n-1-k}(\partial M)\f$.
 *
 * On a grid with boundaries, maps between primal \f$k\f$-cells that lie in
 * the boundary and the extended dual \f$(n-1-k)\f$-cells that lie in the
 * boundary, the ones that hold natural boundary data. Both are cells of the
 * \f$(n-1)\f$-dimensional boundary, so the ratio uses their measures in it
 * (codimension-1 measures): for a primal boundary cell \f$\sigma\f$ and its
 * partner \f$\sigma'_F\f$ in the boundary face \f$F\f$,
 * \f[
 *   (\star_\partial \alpha)_{\sigma'_F} = s_{\sigma,F}\, \frac{|\sigma'_F|}{|\sigma|}\, \alpha_\sigma ,
 * \f]
 * with the signs \f$s\f$ of BoundaryTopologicalPairing, so that
 * \f$\langle \alpha, \star_\partial \alpha \rangle_\partial \ge 0\f$.
 *
 * - **From a form hosted on the primal complex** (its trace) to the boundary
 *   data of a form hosted on the dual complex, of degree \f$n-1-k\f$ and the
 *   opposite orientation. apply() overwrites the boundary data of the result
 *   on every face and leaves its owned values alone; operator()() returns a
 *   form with zero owned values, like Form::boundary_lift().
 * - **From a form hosted on the dual complex** (its boundary data) to the
 *   values on the primal boundary cells of a form hosted on the primal
 *   complex, zero elsewhere. A primal cell on an edge or corner of the
 *   domain has one boundary dual partner per face; their values are added
 *   and divided by their total measure.
 *
 * The two directions satisfy \f$\star_\partial \star_\partial = (-1)^{k(n-1-k)}\f$
 * on traces exactly. The star is not a LinearOperator: boundary data are not
 * degrees of freedom, so it has no assembled matrix. Needs
 * DualBoundary::Extended and an orthogonal geometry.
 */
class BoundaryHodgeStar {
public:
    /**
     * @brief Build \f$\star_\partial\f$ on @p domain.
     * @param domain Space of \f$k\f$-forms, \f$k \le n-1\f$, hosted on either complex.
     * @param scheme Discretization; only HodgeScheme::Diagonal is implemented.
     * @throws TypeError for \f$n\f$-forms, another scheme, a non-orthogonal
     *         geometry or a topology without extended dual boundary cells.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryHodgeStar>
    create(SpacePtr domain, HodgeScheme scheme = HodgeScheme::Diagonal);

    /// @brief Space of the argument.
    [[nodiscard]] const SpacePtr& domain() const noexcept;

    /// @brief Space of the result: degree \f$n-1-k\f$, opposite orientation, same bundle.
    [[nodiscard]] const SpacePtr& range() const noexcept;

    /// @brief Write \f$\star_\partial x\f$ into @p y (boundary data or boundary values, see above).
    void apply(const Form& x, Form& y) const;

    /// @brief \f$\star_\partial x\f$ as a new form of range().
    [[nodiscard]] Form operator()(const Form& x) const;

private:
    BoundaryHodgeStar(SpacePtr domain, HodgeScheme scheme);

    SpacePtr domain_;
    SpacePtr range_;
};

} // namespace declib

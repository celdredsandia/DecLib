/**
 * @file pairing.hpp
 * @brief Topological pairings and inner products, on the domain and on its boundary.
 */
#pragma once

#include <memory>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

/**
 * @brief The topological (duality) pairing \f$\langle \cdot, \cdot \rangle : V \times V^* \to \mathbb{R}\f$.
 *
 * Pairs a \f$k\f$-form \f$\alpha\f$ with a form \f$\beta\f$ of the
 * complementary type (degree \f$n-k\f$, opposite orientation, dual
 * bundle): the discrete counterpart of
 * \f$\int_M \alpha \wedge \beta\f$. Both live on the same primal cells,
 * so the pairing is a signed sum of products with no metric factors:
 * \f[
 *   \langle \alpha, \beta \rangle = \sum_\sigma s_\sigma\, \alpha_\sigma \beta_{\star\sigma},
 * \f]
 * with signs \f$s_\sigma = \pm 1\f$ fixed by the orientation convention.
 * Fiber values are contracted with the canonical pairing of
 * \f$E \times E^*\f$.
 *
 * The sum runs over the cells of the domain, primal and dual: on a grid
 * with boundaries the half dual cells count, and the extended dual cells
 * that lie in the boundary do not. Those pair with the primal boundary cells
 * in BoundaryTopologicalPairing.
 */
class TopologicalPairing {
public:
    /// @brief The pairing between @p space and `space->dual_space()`.
    [[nodiscard]] static std::shared_ptr<const TopologicalPairing> create(SpacePtr space);

    /// @brief Space of the first argument.
    [[nodiscard]] const SpacePtr& left() const noexcept;

    /// @brief Space of the second argument, `left()->dual_space()`.
    [[nodiscard]] const SpacePtr& right() const noexcept;

    /// @brief \f$\langle \alpha, \beta \rangle\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

    ~TopologicalPairing();
    TopologicalPairing(const TopologicalPairing&) = delete;
    TopologicalPairing& operator=(const TopologicalPairing&) = delete;

    /**
     * @brief The signs \f$s_\sigma\f$ for @p space as a global vector in its layout.
     *
     * \f$\langle \alpha, \beta \rangle = \sum s_\sigma \alpha_\sigma \beta_\sigma\f$,
     * the coefficients of \f$\beta\f$ indexed like those of \f$\alpha\f$.
     * @return A new `Vec` owned by the caller.
     */
    [[nodiscard]] static Vec signs(const FormSpace& space);

private:
    explicit TopologicalPairing(SpacePtr space);

    SpacePtr left_;
    SpacePtr right_;
    Vec signs_ = nullptr;
};

/**
 * @brief The \f$L^2\f$ inner product \f$(\alpha, \beta) = \langle \alpha, \star\beta \rangle\f$ on a form space.
 *
 * Built from the TopologicalPairing and the HodgeStar of the space. With
 * the diagonal star the signs cancel,
 * \f$(\alpha, \beta) = \sum_\tau \frac{|\tau'|}{|\tau|} \alpha_\tau \beta_\tau\f$,
 * so it is symmetric positive definite. Fibers of bundle-valued forms are
 * contracted with the Euclidean metric of the global Cartesian frame.
 */
class InnerProduct {
public:
    /// @brief The inner product on @p space, with the Hodge star of @p scheme.
    [[nodiscard]] static std::shared_ptr<const InnerProduct> create(SpacePtr space,
                                                                    HodgeScheme scheme = HodgeScheme::Diagonal);

    /// @brief The space of both arguments.
    [[nodiscard]] const SpacePtr& space() const noexcept;

    /// @brief The mass matrix \f$M = \star : V \to V^*\f$, so \f$(\alpha, \beta) = \langle \alpha, M \beta \rangle\f$.
    [[nodiscard]] const OpPtr& mass() const noexcept;

    /// @brief \f$(\alpha, \beta)\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

    ~InnerProduct();
    InnerProduct(const InnerProduct&) = delete;
    InnerProduct& operator=(const InnerProduct&) = delete;

private:
    InnerProduct(SpacePtr space, HodgeScheme scheme);

    SpacePtr space_;
    OpPtr mass_;
    Vec signs_ = nullptr;
};

/**
 * @brief The topological pairing on the boundary,
 *        \f$\langle \alpha, \beta \rangle_\partial = \int_{\partial M} \operatorname{tr}\alpha \wedge \operatorname{tr}\beta\f$.
 *
 * On a grid with boundaries, primal \f$k\f$-cells that lie in the boundary
 * are paired with the extended dual \f$(n-1-k)\f$-cells that lie in the
 * boundary, the cells that hold natural boundary data (see
 * Form::set_boundary_values()). One argument is a form hosted on the primal
 * complex, read through its values on primal boundary cells (its trace);
 * the other is a form hosted on the dual complex of degree \f$n-1-k\f$, the
 * opposite orientation and the dual bundle, read through its boundary data:
 * \f[
 *   \langle \alpha, \beta \rangle_\partial = \sum_{F} \sum_{\sigma \subset F} s_{\sigma,F}\, \alpha_\sigma \beta_{\sigma'_F},
 * \f]
 * summed over the boundary faces \f$F\f$ and the primal boundary cells in
 * each, with \f$\sigma'_F\f$ the boundary dual cell paired with
 * \f$\sigma\f$ in \f$F\f$ (a primal cell on an edge or corner of the
 * domain has one partner per face, each a part of its dual cell in
 * \f$\partial M\f$). The signs \f$s = \pm 1\f$ make discrete integration by
 * parts exact,
 * \f[
 *   \langle d\alpha, \beta \rangle = (-1)^{k+1} \langle \alpha, d\beta \rangle + \langle \alpha, \beta \rangle_\partial ,
 * \f]
 * the discrete \f$\int_M d\alpha \wedge \beta = (-1)^{k+1} \int_M \alpha \wedge d\beta + \int_{\partial M} \alpha \wedge \beta\f$
 * with \f$\partial M\f$ oriented by the outward normal.
 *
 * Either argument may come first: when the first space is hosted on the dual
 * complex the pairing is \f$(-1)^{k(n-1-k)}\f$ times the swapped one.
 * Needs DualBoundary::Extended. On a grid that is periodic in every
 * direction the boundary is empty and the pairing is zero.
 */
class BoundaryTopologicalPairing {
public:
    /**
     * @brief The boundary pairing between @p space and its boundary partner.
     * @param space A space of \f$k\f$-forms, \f$k \le n-1\f$, hosted on either complex.
     * @throws TypeError for \f$n\f$-forms, or without extended dual boundary cells.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryTopologicalPairing> create(SpacePtr space);

    /// @brief Space of the first argument.
    [[nodiscard]] const SpacePtr& left() const noexcept;

    /// @brief Space of the second argument: degree \f$n-1-k\f$, opposite orientation, dual bundle.
    [[nodiscard]] const SpacePtr& right() const noexcept;

    /// @brief \f$\langle \alpha, \beta \rangle_\partial\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

private:
    explicit BoundaryTopologicalPairing(SpacePtr space);

    SpacePtr left_;
    SpacePtr right_;
};

/**
 * @brief The \f$L^2\f$ inner product on the boundary,
 *        \f$(\alpha, \beta)_\partial = \langle \alpha, \star_\partial \beta \rangle_\partial\f$.
 *
 * Built from the BoundaryTopologicalPairing and the BoundaryHodgeStar. For
 * forms hosted on the primal complex it reads their traces,
 * \f[
 *   (\alpha, \beta)_\partial = \sum_F \sum_{\sigma \subset F} \frac{|\sigma'_F|}{|\sigma|}\, \alpha_\sigma \beta_\sigma ,
 * \f]
 * with codimension-1 measures of the boundary dual cells. For forms hosted
 * on the dual complex it reads their boundary data, gathering the parts of
 * each boundary dual cell (see BoundaryHodgeStar). Symmetric positive
 * semi-definite; definite on the traces, or on the boundary data.
 */
class BoundaryInnerProduct {
public:
    /**
     * @brief The boundary inner product on @p space.
     * @throws TypeError for \f$n\f$-forms, or without extended dual boundary cells.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryInnerProduct>
    create(SpacePtr space, HodgeScheme scheme = HodgeScheme::Diagonal);

    /// @brief The space of both arguments.
    [[nodiscard]] const SpacePtr& space() const noexcept;

    /// @brief \f$(\alpha, \beta)_\partial\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

private:
    BoundaryInnerProduct(SpacePtr space, HodgeScheme scheme);

    SpacePtr space_;
    std::shared_ptr<const BoundaryHodgeStar> star_;
    std::shared_ptr<const BoundaryTopologicalPairing> pairing_;
};

} // namespace declib

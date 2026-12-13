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
 * @brief The cross pairing of the mimetic Galerkin difference (MGD) bases,
 *        \f$\langle \alpha, \tilde\beta \rangle_P = \int_M R\alpha \wedge \tilde R \tilde\beta\f$.
 *
 * Pairs a \f$k\f$-form with a form of the complementary type, like the
 * TopologicalPairing, through the MGD reconstructions of both arguments
 * (the primal basis for the primal-hosted one, the dual basis for the
 * dual-hosted one) of a given order:
 * \f[
 *   \langle \alpha, \tilde\beta \rangle_P = \sum_i s_i\, (P \alpha)_i\, \tilde\beta_i ,
 * \f]
 * with the cross pairing matrix \f$P_{ij} = \int \tilde W_i \wedge W_j\f$
 * of HodgeStar::cross_pairing() (metric free, the tensor product of 1D cross
 * matrices) and the signs \f$s_i\f$ of the TopologicalPairing. At order 2
 * on a periodic grid it is not the cell-by-cell pairing: the Whitney bases
 * of the two complexes are not biorthogonal.
 *
 * It is the pairing in which the cross-paired star
 * (GalerkinVariant::CrossPaired) is symmetric: with the metric on the
 * primal side, \f$\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta\f$,
 * the Galerkin mass matrix. A dual-hosted argument on a bounded grid
 * contributes its natural boundary data through the dual wall functions
 * (at every order) when the form carries them.
 *
 * **Collocation star.** With the options of a cross-paired collocation
 * star (CollocationVariant::CrossPaired) the matrix is the pairing of the
 * deconvolutions, \f$P = \prod_{a \in A} D_a^T \prod_{a \notin A} D_a\f$
 * on the cells spanning the axes \f$A\f$ (HodgeStar::cross_pairing()),
 * in which that star is symmetric,
 * \f$\langle \alpha, \star\beta \rangle_P = \alpha^T M \beta\f$ with
 * \f$M\f$ its mass matrix. It is a quadrature of
 * \f$\int \alpha \wedge \tilde\beta\f$ of the order of the star.
 */
class CrossPairing {
public:
    /**
     * @brief The cross pairing between @p space and `space->dual_space()`.
     * @param space The space of the first argument, primal- or dual-hosted.
     * @param order The order of the MGD bases: 2, 4 or 6.
     * @throws TypeError for another order, a geometry without a structured
     *         reference grid, barycentric dual vertices at order 4 or 6, or
     *         an axis with fewer than order cells.
     */
    [[nodiscard]] static std::shared_ptr<const CrossPairing> create(SpacePtr space, int order = 4);
    /**
     * @brief The cross pairing of the cross-paired star of @p options
     *        between @p space and `space->dual_space()`.
     * @param space The space of the first argument, primal- or dual-hosted.
     * @param options A cross-paired star: HodgeScheme::Galerkin with
     *        GalerkinVariant::CrossPaired (the MGD pairing of its order, as
     *        create(space, order)) or HodgeScheme::Collocation with
     *        CollocationVariant::CrossPaired (the pairing of the
     *        deconvolutions).
     * @throws TypeError for other options, and as HodgeStar::create() for
     *         the star of @p options on @p space.
     */
    [[nodiscard]] static std::shared_ptr<const CrossPairing> create(SpacePtr space, const HodgeOptions& options);
    /// @brief Space of the first argument.
    [[nodiscard]] const SpacePtr& left() const noexcept;
    /// @brief Space of the second argument, `left()->dual_space()`.
    [[nodiscard]] const SpacePtr& right() const noexcept;
    /// @brief The cross pairing matrix \f$P\f$, from the primal-hosted space to the dual-hosted one.
    [[nodiscard]] const OpPtr& matrix() const noexcept;
    /// @brief \f$\langle \alpha, \tilde\beta \rangle_P\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;
    ~CrossPairing();
    CrossPairing(const CrossPairing&) = delete;
    CrossPairing& operator=(const CrossPairing&) = delete;

private:
    CrossPairing(SpacePtr space, int order);
    CrossPairing(SpacePtr space, const HodgeOptions& options);
    SpacePtr left_;
    SpacePtr right_;
    OpPtr matrix_;     // P, primal to dual
    OpPtr transpose_;  // P^T, dual to primal (dual dofs)
    std::shared_ptr<const detail::GalerkinBoundary> boundary_; // its wall columns (natural data)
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
 *
 * With the cross-paired Galerkin star (GalerkinVariant::CrossPaired) the
 * inner product uses its mass() on the side that carries the metric
 * (HodgeOptions::sparse_from), \f$(\alpha, \beta) = \alpha^T M \beta\f$,
 * which is symmetric positive definite; on the other side it throws
 * TypeError (\f$\langle \alpha, \star\beta \rangle\f$ is not symmetric
 * there).
 */
class InnerProduct {
public:
    /// @brief The inner product on @p space, with the Hodge star of @p scheme (a HodgeScheme converts to it).
    [[nodiscard]] static std::shared_ptr<const InnerProduct> create(SpacePtr space, const HodgeOptions& scheme = {});

    /// @brief The space of both arguments.
    [[nodiscard]] const SpacePtr& space() const noexcept;

    /// @brief The mass matrix \f$M = \star : V \to V^*\f$, so \f$(\alpha, \beta) = \langle \alpha, M \beta \rangle\f$.
    [[nodiscard]] const OpPtr& mass() const noexcept;

    /// @brief \f$(\alpha, \beta)\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

    /**
     * @brief The Riesz representative \f$r\f$ in space() of a derivative:
     *        \f$(r, u) = c \cdot u\f$ for every \f$u\f$ when @p c is a
     *        coefficient covector in space() (ComposedFunctional::covector()),
     *        \f$(r, u) = \langle u, c \rangle\f$ when @p c is a dual form in
     *        `space()->dual_space()` (ComposedFunctional::gradient()).
     *
     * A solve with the mass matrix, \f$r = M^{-1} g\f$ with \f$g = s \circ c\f$
     * for a covector (\f$s\f$ the signs of the TopologicalPairing) and
     * \f$g = c\f$ for a dual form: the gradient of a functional in the
     * \f$L^2\f$ metric of the forms, which steepest descent and
     * quasi-Newton methods use. Pointwise for a diagonal star, a `KSP` solve
     * (inverse(), built once and kept) otherwise.
     * @throws TypeError if @p c is in neither space, or @p r not in space().
     */
    void riesz(const Form& c, Form& r) const;

    /// @brief riesz() as a new form of space().
    [[nodiscard]] Form riesz(const Form& c) const;

    ~InnerProduct();
    InnerProduct(const InnerProduct&) = delete;
    InnerProduct& operator=(const InnerProduct&) = delete;

private:
    InnerProduct(SpacePtr space, const HodgeOptions& scheme);

    SpacePtr space_;
    OpPtr mass_;
    Vec signs_ = nullptr;
    mutable OpPtr inverse_mass_; // built on first use by riesz()
};

/// @brief The Riesz representative of @p c in @p inner_product (InnerProduct::riesz()).
[[nodiscard]] Form riesz(const Form& c, const InnerProduct& inner_product);

/**
 * @brief The topological pairing on the boundary,
 *        \f$\langle \alpha, \beta \rangle_\partial = \int_{\partial M} \alpha \wedge \beta\f$.
 *
 * Pairs a boundary space of \f$k\f$-forms (BoundaryFormSpace) with the
 * boundary space of degree \f$n-1-k\f$, opposite orientation and dual
 * bundle, its dual_space(). One of them lives on the primal boundary cells
 * and the other on their dual cells in the boundary, which are indexed the
 * same way and oriented to agree, so the pairing is metric-free and
 * \f[
 *   \langle \alpha, \beta \rangle_\partial = \sum_{\sigma \subset \partial M} \alpha_\sigma \beta_{\sigma'}
 * \f]
 * with the primal-hosted form first, and \f$(-1)^{k(n-1-k)}\f$ times that
 * with the dual-hosted form first. In terms of the natural boundary data
 * \f$\beta_{\sigma'_F}\f$ of a domain form, face by face,
 * \f$\langle \alpha, \beta \rangle_\partial = \sum_F \sum_{\sigma \subset F} s_{\sigma,F}\, \alpha_\sigma \beta_{\sigma'_F}\f$,
 * with the signs \f$s = \pm 1\f$ that make discrete integration by parts
 * exact,
 * \f[
 *   \langle d\alpha, \beta \rangle = (-1)^{k+1} \langle \alpha, d\beta \rangle + \langle \operatorname{tr} \alpha, \beta|_\partial \rangle_\partial ,
 * \f]
 * the discrete \f$\int_M d\alpha \wedge \beta = (-1)^{k+1} \int_M \alpha \wedge d\beta + \int_{\partial M} \alpha \wedge \beta\f$
 * with \f$\partial M\f$ oriented by the outward normal.
 *
 * For convenience either argument may also be a form of the domain space
 * behind its boundary space; it is then read through
 * Form::boundary_values() (its trace, or its natural boundary data). On a grid that is periodic in every direction the
 * boundary is empty and the pairing is zero.
 */
class BoundaryTopologicalPairing {
public:
    /**
     * @brief The boundary pairing between @p space and its dual_space().
     * @param space A boundary space of \f$k\f$-forms, or a domain space, in
     *        which case its boundary_space() is used.
     * @throws TypeError for \f$n\f$-forms, or without extended dual boundary cells.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryTopologicalPairing> create(SpacePtr space);

    /// @brief Boundary space of the first argument.
    [[nodiscard]] const SpacePtr& left() const noexcept;

    /// @brief Boundary space of the second argument: degree \f$n-1-k\f$, opposite orientation, dual bundle.
    [[nodiscard]] const SpacePtr& right() const noexcept;

    /// @brief \f$\langle \alpha, \beta \rangle_\partial\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

    ~BoundaryTopologicalPairing();
    BoundaryTopologicalPairing(const BoundaryTopologicalPairing&) = delete;
    BoundaryTopologicalPairing& operator=(const BoundaryTopologicalPairing&) = delete;

private:
    explicit BoundaryTopologicalPairing(SpacePtr space);

    SpacePtr left_;
    SpacePtr right_;
    Vec signs_ = nullptr;
};

/**
 * @brief The \f$L^2\f$ inner product on the boundary,
 *        \f$(\alpha, \beta)_\partial = \langle \alpha, \star_\partial \beta \rangle_\partial\f$.
 *
 * Built from the BoundaryTopologicalPairing and the BoundaryHodgeStar of a
 * boundary space; the signs cancel, so with the diagonal star
 * \f[
 *   (\alpha, \beta)_\partial = \sum_{\sigma \subset \partial M} \frac{|\sigma'|}{|\sigma|}\, \alpha_\sigma \beta_\sigma
 * \f]
 * on a primal-hosted space and \f$\sum |\sigma| / |\sigma'|\, \alpha_{\sigma'} \beta_{\sigma'}\f$
 * on a dual-hosted one, with codimension-1 measures: symmetric positive
 * definite, the discrete \f$\int_{\partial M} \alpha \cdot \beta\f$. Its
 * mass() is the boundary star; with the Galerkin, discrete geometric and
 * metric-averaged schemes (curved or non-orthogonal boundaries) it is the
 * sparse mass matrix \f$\langle \alpha, M_\partial \beta \rangle\f$ on a
 * primal-hosted space and \f$\langle \alpha, M_\partial^{-1} \beta \rangle\f$
 * on a dual-hosted one, still symmetric positive definite. As for the pairing, the arguments may also
 * be forms of the domain space, read through Form::boundary_values().
 */
class BoundaryInnerProduct {
public:
    /**
     * @brief The boundary inner product on @p space (a boundary space, or a domain space whose boundary_space() is used).
     * @param space The boundary space.
     * @param options The scheme of its boundary star (BoundaryHodgeStar::create()).
     * @throws TypeError for \f$n\f$-forms, or without extended dual boundary
     *         cells, and as BoundaryHodgeStar::create().
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryInnerProduct> create(SpacePtr space, HodgeOptions options = {});

    /// @brief The boundary space of both arguments.
    [[nodiscard]] const SpacePtr& space() const noexcept;

    /// @brief The mass matrix \f$M_\partial = \star_\partial\f$, so \f$(\alpha, \beta)_\partial = \langle \alpha, M_\partial \beta \rangle_\partial\f$.
    [[nodiscard]] const OpPtr& mass() const noexcept;

    /// @brief \f$(\alpha, \beta)_\partial\f$, reduced over all ranks.
    [[nodiscard]] Scalar operator()(const Form& alpha, const Form& beta) const;

    ~BoundaryInnerProduct();
    BoundaryInnerProduct(const BoundaryInnerProduct&) = delete;
    BoundaryInnerProduct& operator=(const BoundaryInnerProduct&) = delete;

private:
    BoundaryInnerProduct(SpacePtr space, const HodgeOptions& options);

    SpacePtr space_;
    OpPtr mass_;
    Vec signs_ = nullptr;
};

} // namespace declib

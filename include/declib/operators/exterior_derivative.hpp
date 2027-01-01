/**
 * @file exterior_derivative.hpp
 * @brief The discrete exterior derivative and its covariant version.
 */
#pragma once

#include <memory>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/geometry/connection.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

namespace detail {
struct StencilOp;
}

/**
 * @brief The exterior derivative \f$d_k : \Lambda^k \to \Lambda^{k+1}\f$.
 *
 * Metric-free: it reads only the topology and the mapping. On the primal
 * complex \f$d_k = \partial_{k+1}^T\f$. On the dual complex
 * \f$\tilde d_k = \pm \partial_{n-k}\f$, with the sign fixed by the
 * orientation convention and boundary terms from the extended dual cells.
 *
 * Bundle-valued forms are differentiated componentwise, which requires a
 * trivial bundle; use CovariantExteriorDerivative for tangent, cotangent and
 * other bundles.
 *
 * Invariants checked by the test suite:
 * - \f$d_{k+1} \circ d_k = 0\f$ to round-off;
 * - Stokes: \f$\langle d\alpha, c \rangle = \langle \alpha, \partial c \rangle\f$
 *   on random chains;
 * - \f$d R = R d\f$ for the de Rham map \f$R\f$, up to quadrature error;
 * - pairing_adjoint() equals the dual-complex derivative up to sign.
 */
class ExteriorDerivative final : public LinearOperator {
public:
    /**
     * @brief Build \f$d\f$ on @p domain.
     * @param domain Space of \f$k\f$-forms, \f$k < n\f$, either orientation.
     * @return Operator with range `manifold.space(k+1, same orientation, same bundle)`.
     * @throws TypeError if \f$k = n\f$, the bundle is not trivial, or
     *         @p domain is a boundary space (use BoundaryExteriorDerivative).
     */
    [[nodiscard]] static std::shared_ptr<const ExteriorDerivative> create(SpacePtr domain);

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    /// @brief \f$d^T y\f$; on the dual complex of a bounded grid with the data part (the extended dual cells).
    void apply_transpose(const Form& y, Form& x) const override;
    /// @brief \f$d^T y\f$ on one-component multi-forms.
    void apply_transpose(const MultiForm& y, MultiForm& x) const override { LinearOperator::apply_transpose(y, x); }
    /// @brief True on the dual complex of a grid with a non-periodic axis: \f$\tilde d\f$ reads the extended dual cells.
    [[nodiscard]] bool reads_boundary_data() const noexcept override { return reads_data_; }
    [[nodiscard]] bool has_data_transpose() const noexcept override { return true; }
    [[nodiscard]] OpPtr pairing_adjoint() const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit ExteriorDerivative(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
    std::shared_ptr<const detail::StencilOp> stencil_;
    bool reads_data_ = false;
};

/**
 * @brief The exterior derivative \f$d_\partial\f$ of forms on the boundary
 *        \f$\partial M\f$ (BoundaryFormSpace).
 *
 * The boundary of a box is a closed \f$(n-1)\f$-manifold made of the
 * boundary faces, with its own primal complex (the primal cells of \f$M\f$
 * lying in \f$\partial M\f$) and dual complex (the extended dual cells).
 * \f$d_\partial\f$ maps boundary \f$k\f$-forms to boundary
 * \f$(k+1)\f$-forms, \f$k \le n-2\f$:
 *
 * - on a space hosted on the primal complex it is the incidence of the
 *   primal boundary cells, with the signs of ExteriorDerivative, so that
 *   \f$d_\partial \operatorname{tr} = \operatorname{tr} d\f$ exactly
 *   (Trace);
 * - on a space hosted on the dual complex it is fixed by summation by parts
 *   on the closed boundary,
 *   \f$\langle d_\partial a, b\rangle_\partial = (-1)^{j+1} \langle a, d_\partial b\rangle_\partial\f$
 *   for primal-hosted \f$j\f$-forms \f$a\f$ and the BoundaryTopologicalPairing.
 *
 * Both satisfy \f$d_\partial \circ d_\partial = 0\f$ and the discrete
 * Stokes theorem on their cells, \f$d_\partial R = R\, d\f$ for the de Rham
 * map of the boundary space (BoundaryFormSpace::de_rham). Bundle-valued
 * forms are differentiated componentwise (identity transport). The
 * operator is assembled once, as a sparse matrix.
 */
class BoundaryExteriorDerivative final : public LinearOperator {
public:
    /**
     * @brief Build \f$d_\partial\f$ on @p domain.
     * @param domain A boundary space of \f$k\f$-forms, \f$k \le n-2\f$, on
     *        either complex, or a domain space, whose boundary_space() is used.
     * @return Operator with range the boundary space of degree \f$k+1\f$,
     *         same orientation and bundle.
     * @throws TypeError for \f$k \ge n-1\f$ (no boundary \f$n\f$-forms exist).
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryExteriorDerivative> create(SpacePtr domain);

    ~BoundaryExteriorDerivative() override;
    BoundaryExteriorDerivative(const BoundaryExteriorDerivative&) = delete;
    BoundaryExteriorDerivative& operator=(const BoundaryExteriorDerivative&) = delete;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    // Its statements; forms on the boundary are fields on the primal cells of the grid there.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit BoundaryExteriorDerivative(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
    Mat matrix_ = nullptr;
};

/**
 * @brief The mean of a 0-form on the boundary over the two ends of every
 *        boundary 1-cell, a coefficient for boundary 1-forms.
 *
 * \f[ (A_\partial a)_e = \tfrac12 \sum_{v \in \partial e} o_v\, a_v, \f]
 *
 * with \f$\partial e\f$ the two ends of \f$e\f$ (the nonzeros of
 * \f$d_\partial\f$, BoundaryExteriorDerivative) and \f$o\f$ the de Rham
 * map of the constant function 1, \f$\pm 1\f$: the values of a 0-form
 * hosted on the dual complex carry the orientation of the boundary, which
 * differs from face to face, and the mean takes it out. So
 * \f$A_\partial\f$ of the constant 1 is 1 on every cell, and
 * \f$(A_\partial a)_e\, (d_\partial b)_e\f$ is the boundary 1-form
 * \f$a\, db\f$ (to second order, exactly for constant \f$a\f$). The two
 * satisfy the product rule
 * \f$d_\partial(o a b) = A_\partial a\, d_\partial b + A_\partial b\, d_\partial a\f$
 * value by value. The operator is assembled once, as a sparse matrix.
 */
class BoundaryMean final : public LinearOperator {
public:
    /**
     * @brief Build \f$A_\partial\f$ on @p domain.
     * @param domain A boundary space of 0-forms on a boundary of dimension
     *        at least 1 (\f$n \ge 2\f$), on either complex, or a domain
     *        space, whose boundary_space() is used.
     * @return Operator with range the boundary space of 1-forms, same
     *         orientation and bundle.
     * @throws TypeError for forms of positive degree and for \f$n = 1\f$.
     */
    [[nodiscard]] static std::shared_ptr<const BoundaryMean> create(SpacePtr domain);

    ~BoundaryMean() override;
    BoundaryMean(const BoundaryMean&) = delete;
    BoundaryMean& operator=(const BoundaryMean&) = delete;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    void apply_transpose(const Form& y, Form& x) const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    // Its statements; forms on the boundary are fields on the primal cells of the grid there.
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit BoundaryMean(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
    Mat matrix_ = nullptr;
};

/**
 * @brief The covariant exterior derivative \f$d^\nabla : \Lambda^k(E) \to \Lambda^{k+1}(E)\f$.
 *
 * Differentiates forms with values in a vector bundle \f$E\f$ using the
 * Connection that DiscreteManifold::connection() returns for \f$E\f$:
 *
 * \f[
 *   (d^\nabla \alpha)_\sigma = \sum_{\tau \in \partial\sigma} [\sigma : \tau]\, U(\tau \to \sigma)\, \alpha_\tau ,
 * \f]
 *
 * with \f$[\sigma : \tau]\f$ the incidence signs of ExteriorDerivative and
 * \f$U\f$ the parallel transport. With the TrivialConnection (every bundle
 * in the global Cartesian frame of \f$\mathbb{R}^n\f$) \f$U\f$ is the
 * identity, so \f$d^\nabla\f$ is the exterior derivative applied to each
 * fiber component, on any geometry.
 *
 * Invariants checked by the test suite, for tangent, cotangent and trivial
 * bundles:
 * - \f$d^\nabla \circ d^\nabla = 0\f$ to round-off (the connection is flat);
 * - \f$d^\nabla R = R\, d^\nabla\f$ for the de Rham map, up to quadrature error;
 * - pairing_adjoint() is exact, \f$(-1)^{k+1} d^\nabla\f$ on the dual bundle
 *   and the opposite complex;
 * - apply(), assemble() and shell() agree.
 */
class CovariantExteriorDerivative final : public LinearOperator {
public:
    /**
     * @brief Build \f$d^\nabla\f$ on @p domain.
     * @param domain Space of \f$E\f$-valued \f$k\f$-forms, \f$k < n\f$, either orientation.
     * @return Operator with range `manifold.space(k+1, same orientation, same bundle)`.
     * @throws TypeError if \f$k = n\f$ or the manifold has no connection for the bundle.
     * @throws Error for a connection whose transport is not the identity
     *         (not implemented yet).
     */
    [[nodiscard]] static std::shared_ptr<const CovariantExteriorDerivative> create(SpacePtr domain);

    /// @brief The connection used.
    [[nodiscard]] const Connection& connection() const noexcept;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    /// @brief \f$d^T y\f$; on the dual complex of a bounded grid with the data part (the extended dual cells).
    void apply_transpose(const Form& y, Form& x) const override;
    /// @brief \f$d^T y\f$ on one-component multi-forms.
    void apply_transpose(const MultiForm& y, MultiForm& x) const override { LinearOperator::apply_transpose(y, x); }
    /// @brief True on the dual complex of a grid with a non-periodic axis: \f$\tilde d\f$ reads the extended dual cells.
    [[nodiscard]] bool reads_boundary_data() const noexcept override { return reads_data_; }
    [[nodiscard]] bool has_data_transpose() const noexcept override { return true; }
    [[nodiscard]] OpPtr pairing_adjoint() const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;
    /// @cond INTERNAL
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    explicit CovariantExteriorDerivative(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
    std::shared_ptr<const Connection> connection_;
    std::shared_ptr<const detail::StencilOp> stencil_;
    bool reads_data_ = false;
};

} // namespace declib

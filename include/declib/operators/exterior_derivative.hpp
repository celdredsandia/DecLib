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
 * orientation convention and, for DualBoundary::Extended, boundary terms
 * from the extended dual cells.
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
     * @throws TypeError if \f$k = n\f$ or the bundle is not trivial.
     */
    [[nodiscard]] static std::shared_ptr<const ExteriorDerivative> create(SpacePtr domain);

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& x, Form& y) const override;
    [[nodiscard]] OpPtr pairing_adjoint() const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;

private:
    explicit ExteriorDerivative(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
    std::shared_ptr<const detail::StencilOp> stencil_;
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
    [[nodiscard]] OpPtr pairing_adjoint() const override;
    [[nodiscard]] Mat assemble(MatType type = MATAIJKOKKOS) const override;
    [[nodiscard]] std::string name() const override;

private:
    explicit CovariantExteriorDerivative(SpacePtr domain);

    SpacePtr domain_;
    SpacePtr range_;
    std::shared_ptr<const Connection> connection_;
    std::shared_ptr<const detail::StencilOp> stencil_;
};

} // namespace declib

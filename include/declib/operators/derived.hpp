/**
 * @file derived.hpp
 * @brief Operators composed from \f$d\f$, \f$\star\f$, \f$\wedge\f$ and \f$i_X\f$.
 */
#pragma once

#include <memory>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/**
 * @brief Codifferential \f$\delta = (-1)^{n(k+1)+1} \star^{-1} d \star\f$ on @p space.
 *
 * Maps \f$k\f$-forms to \f$(k-1)\f$-forms of the same orientation. On
 * forms valued in a non-trivial bundle (tangent, cotangent) \f$d\f$ is the
 * CovariantExteriorDerivative.
 */
[[nodiscard]] OpPtr codifferential(SpacePtr space, HodgeScheme scheme = HodgeScheme::Diagonal);

/// @brief Hodge Laplacian \f$\Delta = d\delta + \delta d\f$ on @p space, with
///        \f$d^\nabla\f$ in place of \f$d\f$ on non-trivial bundles.
[[nodiscard]] OpPtr hodge_laplacian(SpacePtr space, HodgeScheme scheme = HodgeScheme::Diagonal);

/**
 * @brief Mass matrix \f$M : V \to V^*\f$ of the \f$L^2\f$ inner product.
 *
 * \f$(\alpha, \beta) = \langle \alpha, M \beta \rangle\f$; \f$M\f$ is
 * \f$\star\f$ up to sign.
 */
[[nodiscard]] OpPtr mass(SpacePtr space, HodgeScheme scheme = HodgeScheme::Diagonal);

/**
 * @brief Lie derivative \f$L_X = d\, i_X + i_X\, d\f$ on @p space, by Cartan's formula, as a linear operator.
 *
 * Holds @p X by reference. @p X is a twisted \f$(n-1)\f$-form (a flux) or a
 * straight vector-valued 0-form, see representation_of(). The scheme must be
 * linear in the form for a fixed \f$X\f$ (InteriorScheme::is_linear_in_form()):
 * the centered or the upwind extrusion. The upwind side follows the sign of
 * @p X when @p X changes.
 * @throws TypeError for WENO schemes, whose \f$L_X\f$ is nonlinear in the
 *         form; use LieDerivative.
 */
[[nodiscard]] OpPtr lie_derivative(const Form& X, SpacePtr space,
                                   std::shared_ptr<const InteriorScheme> scheme);

/**
 * @brief The Lie derivative \f$\alpha \mapsto L_X \alpha = d\, i_X \alpha + i_X\, d\alpha\f$ for any interior product scheme.
 *
 * Cartan's formula with the extrusion interior product of any
 * reconstruction: centered, upwind, WENO3 or WENO5. With a WENO
 * reconstruction the weights depend on the form, so \f$L_X\f$ is a
 * NonlinearOperator in \f$\alpha\f$ for a fixed vector field \f$X\f$;
 * with the centered and upwind reconstructions it is linear, and
 * lie_derivative() gives the same map as a LinearOperator.
 *
 * Since both terms use the same interior product,
 * \f$d\, L_X = L_X\, d\f$ holds exactly for every scheme.
 *
 * jacobian() is the Picard linearization: the reconstruction frozen at
 * \f$\alpha\f$ in both terms,
 * \f$\beta \mapsto d\, i_X^{(\alpha)} \beta + i_X^{(d\alpha)} d\beta\f$, built from
 * InteriorProduct::linearization(). Applied to \f$\alpha\f$ itself it gives
 * exactly \f$L_X \alpha\f$. It is the exact Jacobian for the centered and
 * upwind reconstructions; for WENO it leaves out the derivative of the
 * weights, so Newton's method with it converges like a Picard iteration.
 *
 * Holds @p X by reference: later changes of @p X are seen by apply() and by
 * Jacobians.
 */
class LieDerivative final : public NonlinearOperator {
public:
    /**
     * @brief Build \f$L_X\f$ on @p space.
     * @param X Vector field: a twisted scalar \f$(n-1)\f$-form (a flux) or a
     *          straight vector-valued 0-form. Held by reference.
     * @param space Space of scalar \f$k\f$-forms, \f$0 \le k \le n\f$.
     * @param scheme Interior product scheme, for example
     *        ExtrusionScheme::upwind() or ExtrusionScheme::weno().
     * @throws TypeError if the scheme does not support the types.
     */
    [[nodiscard]] static std::shared_ptr<const LieDerivative> create(const Form& X, SpacePtr space,
                                                                     std::shared_ptr<const InteriorScheme> scheme);

    /// @brief The interior product scheme.
    [[nodiscard]] const InteriorScheme& scheme() const noexcept;

    /// @brief The vector field \f$X\f$.
    [[nodiscard]] const Form& vector_field() const noexcept;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& alpha, Form& y) const override;

    /// @brief The Picard linearization at @p alpha, see above. Holds @p alpha by reference.
    [[nodiscard]] OpPtr jacobian(const Form& alpha) const override;

    [[nodiscard]] std::string name() const override;

private:
    LieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme);

    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const InteriorScheme> scheme_;
    std::shared_ptr<const InteriorProduct> ik_;  // on k-forms, k >= 1
    std::shared_ptr<const InteriorProduct> ik1_; // on (k+1)-forms, k < n
    OpPtr d_;                                    // d on k-forms, k < n
    OpPtr dm_;                                   // d on (k-1)-forms, k >= 1
};

} // namespace declib

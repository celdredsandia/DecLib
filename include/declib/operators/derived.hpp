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

/**
 * @brief Hodge Laplacian \f$\Delta = d\delta + \delta d\f$ on @p space, with
 *        \f$d^\nabla\f$ in place of \f$d\f$ on non-trivial bundles.
 *
 * Without essential conditions on @p space this is the natural problem:
 * the dual-complex \f$d\f$ inside \f$\delta\f$ reads the extended dual
 * boundary cells, which hold homogeneous data
 * (\f$\mathrm{tr}\star u = 0\f$, \f$\mathrm{tr}\star du = 0\f$) unless
 * Form::set_boundary_values() says otherwise.
 *
 * With essential conditions (FormSpace::with_essential()) on a \f$k\f$-form
 * with \f$k \ge 1\f$, it is the Laplacian of the relative cochain complex
 * \f$C^\bullet(M, \Gamma_E)\f$, with \f$\Gamma_E\f$ the union of the
 * condition regions:
 *
 * \f[ \Delta_E = d_{k-1} P_{k-1} \delta_k + \delta_{k+1} d_k, \f]
 *
 * where \f$P_{k-1}\f$ = boundary_projection() zeroes the dofs of
 * \f$\delta u\f$ on \f$\Gamma_E\f$. apply_essential() then fixes the
 * dofs of \f$u\f$ there, so the solved problem is
 * \f$\mathrm{tr}\,u = g\f$, \f$\mathrm{tr}\,\delta u = 0\f$ on
 * \f$\Gamma_E\f$: the eliminated form of the mixed problem with
 * \f$\sigma = \delta u \in C^{k-1}(M, \Gamma_E)\f$. Leaving
 * \f$\delta u\f$ free would instead impose
 * \f$\mathrm{tr}\star u = 0\f$ too, and the solution would not converge.
 * For \f$k = 0\f$ the two coincide. The rows of the constrained dofs of
 * \f$u\f$ are meant to be replaced by apply_essential().
 */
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
 * @p X when @p X changes. Bundle-valued forms are handled as in
 * LieDerivative. Exterior values of the argument (inflow data) are not
 * read: this is the linear part of LieDerivative with inflow data.
 * @throws TypeError for WENO schemes, whose \f$L_X\f$ is nonlinear in the
 *         form (use LieDerivative), and for a custom bundle.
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
 * InteriorProduct::linearization(). Without inflow data, applied to \f$\alpha\f$ itself it gives
 * exactly \f$L_X \alpha\f$. It is the exact Jacobian for the centered and
 * upwind reconstructions; for WENO it leaves out the derivative of the
 * weights, so Newton's method with it converges like a Picard iteration.
 *
 * **Bundle-valued forms.** Forms take values in the global Cartesian frame
 * (see TrivialConnection), so for scalar and trivial bundles \f$L_X\f$ acts
 * on each fiber component. For the tangent and cotangent bundles the frame
 * itself is dragged by the flow, which adds a term acting on the fiber with
 * the velocity gradient \f$G^a_b = \partial_b X^a\f$:
 * \f[
 *   (L_X T)^a = L_X (T^a) - G^a_b\, T^b, \qquad
 *   (L_X \omega)_a = L_X (\omega_a) + G^b_a\, \omega_b,
 * \f]
 * for a vector-valued form \f$T\f$ and a covector-valued form
 * \f$\omega\f$ (so \f$L_X Y = [X, Y]\f$ for a vector field \f$Y\f$). The
 * discrete term is \f$G\f$ at the cell center (VelocityGradient) times the
 * cochain value: it is exact for affine \f$X\f$ (translations,
 * rotations, uniform strains) and second order otherwise, which caps the
 * order of the higher-order reconstructions at two for non-affine \f$X\f$.
 * It needs a uniform periodic grid. Custom bundles have no Lie derivative
 * and throw TypeError.
 *
 * **Inflow data.** On a non-periodic grid apply() reads the exterior values
 * of \f$\alpha\f$ (Form::set_exterior_values()) as inflow data, on the
 * upwind side of the boundary faces, and those of \f$X\f$ in the velocity
 * interpolation; it derives the exterior values of \f$d\alpha\f$ from those
 * of \f$\alpha\f$, so both terms see the data. That needs \f$\alpha\f$
 * hosted on the primal complex and a topology stencil width of at least
 * `scheme->stencil_width() + 1`, or apply() and jacobian() throw TypeError.
 * apply() is then affine in \f$\alpha\f$; jacobian() (with the weights frozen
 * at \f$\alpha\f$ and its exterior values) is its linear part.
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
     * @param space Space of \f$k\f$-forms, \f$0 \le k \le n\f$, scalar or
     *        valued in a trivial, tangent or cotangent bundle.
     * @param scheme Interior product scheme, for example
     *        ExtrusionScheme::upwind() or ExtrusionScheme::weno().
     * @throws TypeError if the scheme does not support the types, for a
     *         custom bundle, or for a tangent or cotangent bundle on a grid
     *         VelocityGradient does not support.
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
    OpPtr fiber_;                                // fiber term, tangent and cotangent bundles
};

} // namespace declib

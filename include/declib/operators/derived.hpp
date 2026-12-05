/**
 * @file derived.hpp
 * @brief Operators composed from \f$d\f$, \f$\star\f$, \f$\wedge\f$ and \f$i_X\f$.
 */
#pragma once

#include <array>
#include <memory>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/**
 * @brief Material coefficients per form degree, for the weighted operators.
 *
 * Entry \f$j\f$ is the Material \f$w_j\f$ of the weighted inner product
 * \f$(\alpha, \beta)_{w_j} = \int \alpha \wedge \star_{w_j} \beta\f$ of
 * \f$j\f$-forms of the orientation of the space an operator is built on;
 * a null entry means \f$w_j = 1\f$. A \f$k\f$-form operator reads
 * \f$w_{k-1}\f$, \f$w_k\f$ and \f$w_{k+1}\f$.
 */
struct MaterialSet {
    std::array<MaterialPtr, 4> by_degree{}; ///< \f$w_0, \dots, w_n\f$ (\f$n \le 3\f$).

    /// @brief \f$w_j\f$, or null (\f$w_j = 1\f$) when @p j is out of range or unset.
    [[nodiscard]] MaterialPtr operator[](int j) const
    {
        return j >= 0 && j < static_cast<int>(by_degree.size()) ? by_degree[static_cast<std::size_t>(j)] : nullptr;
    }

    /// @brief Set \f$w_j\f$ and return *this, for chaining.
    MaterialSet& set(int j, MaterialPtr w)
    {
        by_degree.at(static_cast<std::size_t>(j)) = std::move(w);
        return *this;
    }
};

/**
 * @brief Codifferential \f$\delta = (-1)^{n(k+1)+1} \star^{-1} d \star\f$ on @p space.
 *
 * Maps \f$k\f$-forms to \f$(k-1)\f$-forms of the same orientation. On
 * forms valued in a non-trivial bundle (tangent, cotangent) \f$d\f$ is the
 * CovariantExteriorDerivative.
 */
[[nodiscard]] OpPtr codifferential(SpacePtr space, HodgeScheme scheme = HodgeScheme::Diagonal);

/**
 * @brief Weighted codifferential \f$\delta_w = (-1)^{n(k+1)+1} \star_{w_{k-1}}^{-1} d \star_{w_k}\f$ on @p space.
 *
 * The adjoint of \f$d\f$ for the weighted inner products of
 * @p materials: in the continuum
 * \f$\delta_w v = w_{k-1}^{-1} \delta(w_k v)\f$. The inverse star is the
 * material star of Material::reciprocal() on the opposite complex, so it is
 * exact. With all weights 1 it is codifferential(space, scheme).
 */
[[nodiscard]] OpPtr codifferential(SpacePtr space, const MaterialSet& materials,
                                   HodgeScheme scheme = HodgeScheme::Diagonal);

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
 * @brief Weighted Hodge Laplacian \f$L_w = d\,\delta_w + \delta_w d\f$ on @p space.
 *
 * \f[ L_w u = w_k^{-1}\delta(w_{k+1} du) + d\big(w_{k-1}^{-1}\delta(w_k u)\big) \f]
 * in the continuum, with codifferential(space, materials, scheme) for
 * \f$\delta_w\f$. \f$M_k L_w\f$, with \f$M_k\f$ = mass(space, materials),
 * is symmetric. Essential conditions give the relative Laplacian
 * \f$d P \delta_w + \delta_w d\f$ exactly as for hodge_laplacian(space, scheme).
 * With all weights 1 it is hodge_laplacian(space, scheme).
 */
[[nodiscard]] OpPtr hodge_laplacian(SpacePtr space, const MaterialSet& materials,
                                    HodgeScheme scheme = HodgeScheme::Diagonal);

/**
 * @brief Mass matrix \f$M : V \to V^*\f$ of the \f$L^2\f$ inner product.
 *
 * \f$(\alpha, \beta) = \langle \alpha, M \beta \rangle\f$; \f$M\f$ is
 * \f$\star\f$ up to sign.
 */
[[nodiscard]] OpPtr mass(SpacePtr space, HodgeScheme scheme = HodgeScheme::Diagonal);

/// @brief Mass matrix of the weighted inner product, \f$\star_{w_k}\f$ up to sign (\f$w_k\f$ from @p materials).
[[nodiscard]] OpPtr mass(SpacePtr space, const MaterialSet& materials, HodgeScheme scheme = HodgeScheme::Diagonal);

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
 * The operator is a ComposedOperator (composed()) with \f$\alpha\f$ as
 * argument and \f$X\f$ as parameter; jacobian() is its Jacobian with
 * Linearization::Exact for the centered and upwind reconstructions and
 * Linearization::Approximate (InteriorProduct::approximate_jacobian_right(),
 * which is InteriorProduct::linearization()) for WENO.
 * apply_jacobian() and apply_jacobian_transpose() are its forward and
 * reverse sweeps. For forms hosted on the dual complex of a grid with a
 * non-periodic axis each of the two terms is one node, which adds the
 * closure of the cut cells (see Inflow data below).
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
 * It needs a uniform grid; on non-periodic axes VelocityGradient uses
 * one-sided stencils. Custom bundles have no Lie derivative and throw
 * TypeError.
 *
 * **Inflow data.** On a non-periodic grid apply() reads the exterior values
 * of \f$\alpha\f$ (Form::set_exterior_values()) as inflow data, on the
 * upwind side of the boundary faces, and those of \f$X\f$ in the velocity
 * interpolation; it derives the exterior values of \f$d\alpha\f$ from those
 * of \f$\alpha\f$, so both terms see the data. That needs a topology
 * stencil width of at least `scheme->stencil_width() + 1`, and 3 for forms
 * hosted on the dual complex, or apply() and jacobian() throw TypeError.
 * A dual-hosted form's cells are cut by the boundary: the pieces of their
 * boundary in it carry i_X alpha from the inflow data on inflow faces and
 * extrapolated from inside on outflow faces, and d alpha reads the trace of
 * alpha from the data there. The error on the cut cells is first order
 * relative to the values of k-forms, k >= 1 (zeroth for upwind).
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
    /// @brief True for the centered and upwind reconstructions, false for WENO (jacobian() is then Picard).
    [[nodiscard]] bool has_exact_jacobian() const noexcept override;

    /// @brief \f$J(\alpha) v\f$ by a forward sweep of composed().
    void apply_jacobian(const Form& alpha, const Form& v, Form& y) const override;
    /// @brief \f$J(\alpha)^T w\f$ by a reverse sweep of composed().
    void apply_jacobian_transpose(const Form& alpha, const Form& w, Form& z) const override;

    /**
     * @brief The composed operator \f$\alpha \mapsto d\, i_X \alpha + i_X\, d\alpha\f$
     *        (plus the fiber term) that implements apply() and the Jacobians.
     */
    [[nodiscard]] const ComposedOperator& composed() const noexcept;

    [[nodiscard]] std::string name() const override;

private:
    LieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme);
    void check(const Form& alpha) const;
    [[nodiscard]] Linearization kind() const noexcept;

    const Form* X_;
    SpacePtr space_;
    std::shared_ptr<const InteriorScheme> scheme_;
    std::shared_ptr<const ComposedOperator> G_;
    bool needs_derivative_ = false; // k < n: the i_X d term
};

} // namespace declib

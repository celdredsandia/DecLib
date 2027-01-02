/**
 * @file derived.hpp
 * @brief Operators composed from \f$d\f$, \f$\star\f$, \f$\wedge\f$ and \f$i_X\f$.
 */
#pragma once

#include <array>
#include <functional>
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

/// @cond INTERNAL
namespace ir {
class MatrixStencil;
} // namespace ir
/// @endcond

class LimitedFlux;
class WallFlux;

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
[[nodiscard]] OpPtr codifferential(SpacePtr space, const HodgeOptions& scheme = {});

/**
 * @brief Weighted codifferential \f$\delta_w = (-1)^{n(k+1)+1} \star_{w_{k-1}}^{-1} d \star_{w_k}\f$ on @p space.
 *
 * The adjoint of \f$d\f$ for the weighted inner products of
 * @p materials: in the continuum
 * \f$\delta_w v = w_{k-1}^{-1} \delta(w_k v)\f$. The inverse star is the
 * material star of Material::reciprocal() on the opposite complex, so it is
 * exact. With all weights 1 it is codifferential(space, scheme).
 */
[[nodiscard]] OpPtr codifferential(SpacePtr space, const MaterialSet& materials, const HodgeOptions& scheme = {});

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
 *
 * This is a linear operator: the data that the conditions of @p space
 * declare (EssentialCondition::codifferential_value, NaturalCondition)
 * do not enter it. hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&)
 * is the affine operator with them, whose linear part this is.
 */
[[nodiscard]] OpPtr hodge_laplacian(SpacePtr space, const HodgeOptions& scheme = {});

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
[[nodiscard]] OpPtr hodge_laplacian(SpacePtr space, const MaterialSet& materials, const HodgeOptions& scheme = {});

/**
 * @brief The codifferential \f$\delta_w u\f$ of an expression, with the
 *        natural boundary data of its space.
 *
 * As codifferential(SpacePtr, const MaterialSet&, const HodgeOptions&) on
 * `u.space()`, as an expression node. For \f$u\f$ hosted on the primal
 * complex the dual \f$d\f$ inside reads the extended dual boundary cells of
 * \f$\star_{w_k} u\f$; the NaturalCondition::star_value of the natural
 * conditions of `u.space()` give them their data, so
 * \f[ \delta_w u = \pm\star_{w_{k-1}}^{-1}\big(d \star_{w_k} u + d\, \ell(\mathrm{tr}\star_w u)\big), \f]
 * with \f$\ell\f$ the lift of the data (Form::boundary_lift()), an affine
 * expression whose constant part a ComposedOperator, LinearProblem and
 * LinearSolver handle as such. Without data it is linear. For \f$u\f$ hosted
 * on the dual complex, \f$\star u\f$ is hosted on the primal complex and
 * no data enter.
 * @throws TypeError for 0-forms.
 */
[[nodiscard]] Expr codifferential(const Expr& u, const MaterialSet& materials = {}, const HodgeOptions& scheme = {});

/**
 * @brief The terms of the Hodge Laplacian of an expression, with the
 *        boundary data that the conditions of its space declare.
 *
 * See hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&). Empty
 * members are terms that vanish for the degree: there is no
 * codifferential of a 0-form and no derivative of an \f$n\f$-form.
 */
struct HodgeLaplacianTerms {
    /// @brief \f$\sigma = \delta_w u\f$ with \f$\mathrm{tr}\star_w u\f$, as codifferential(const Expr&, const
    /// MaterialSet&, const HodgeOptions&); empty for \f$k = 0\f$.
    Expr codifferential;
    /// @brief \f$d(P\sigma + g_\sigma)\f$ (primal complex) or \f$d\sigma\f$ with \f$\mathrm{tr}\,\delta_w u\f$ (dual complex); empty for \f$k = 0\f$.
    Expr derivative_of_codifferential;
    /// @brief \f$\delta_w du\f$ with \f$\mathrm{tr}\star_w du\f$; empty for \f$k = n\f$.
    Expr codifferential_of_derivative;
};

/**
 * @brief The terms of hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&), for mixed formulations.
 *
 * A mixed formulation takes \f$\sigma = \delta_w u\f$ as an unknown, and
 * needs the codifferential and the \f$\delta_w d\f$ term with the same
 * boundary data as the Laplacian:
 * @code
 * auto s = Expr::argument(S), u = Expr::argument(V);
 * auto t = hodge_laplacian_terms(u, materials);
 * auto G = ComposedOperator::create({-(*W0)(s) + (*W0)(t.codifferential),
 *                                    (*W1)((*d)(s)) + (*W1)(t.codifferential_of_derivative)}, {s, u});
 * @endcode
 *
 * The natural data in these terms suit the diagonal star. With the order-4
 * and order-6 stars, build the weak form from mass matrices and take its
 * data from natural_load().
 * @throws TypeError as hodge_laplacian(const Expr&, const MaterialSet&, const HodgeOptions&).
 */
[[nodiscard]] HodgeLaplacianTerms hodge_laplacian_terms(const Expr& u, const MaterialSet& materials = {},
                                                        const HodgeOptions& scheme = {});

/**
 * @brief The Hodge Laplacian \f$L_w u = d\,\delta_w u + \delta_w d u\f$ of an
 *        expression, with the boundary data that the conditions of its
 *        space declare: an affine expression whose constant part
 *        LinearProblem and LinearSolver move to the right-hand side.
 *
 * `u.space()` is a space of \f$k\f$-forms. Its conditions give all four
 * traces of the Hodge Laplacian problem:
 *
 * | trace | \f$u\f$ hosted on the primal complex | \f$u\f$ hosted on the dual complex |
 * |---|---|---|
 * | \f$\mathrm{tr}\,u\f$ | EssentialCondition::value (degrees of freedom) | NaturalCondition::value (the solution's
 * data) | | \f$\mathrm{tr}\,\delta_w u\f$ | EssentialCondition::codifferential_value |
 * NaturalCondition::codifferential_value | | \f$\mathrm{tr}\star_w u\f$ | NaturalCondition::star_value | not
 * implemented yet | | \f$\mathrm{tr}\star_w du\f$ | NaturalCondition::star_derivative_value | not implemented yet |
 *
 * On the primal complex, with essential conditions on the regions
 * \f$\Gamma_E\f$:
 * \f[ L_w u = d\big(P\,\delta_w u + g_\sigma\big) + \delta_w d u, \f]
 * where \f$P\f$ = boundary_projection() zeroes the dofs of
 * \f$\sigma = \delta_w u\f$ on \f$\Gamma_E\f$ and \f$g_\sigma\f$ holds the
 * EssentialCondition::codifferential_value there (zero elsewhere), and both
 * codifferentials read the natural data of \f$\star_w u\f$ and
 * \f$\star_w du\f$ on the other faces (codifferential(const Expr&, const MaterialSet&, const HodgeOptions&)).
 * The constrained dofs of \f$u\f$ are fixed by the solver
 * (LinearSolver, or apply_essential()), as for hodge_laplacian(SpacePtr, const HodgeOptions&).
 *
 * On the dual complex, \f$\delta_w u\f$ is hosted on the dual complex
 * and the outer \f$d\f$ reads its data, the
 * NaturalCondition::codifferential_value. The data of \f$u\f$ itself
 * (NaturalCondition::value) are the boundary data of the argument, which
 * LinearSolver writes into the solution (set_natural_values()) and the
 * dual \f$d\f$ reads; apply the expression to a form that carries them.
 *
 * The linear part is hodge_laplacian(u.space(), materials, scheme): the
 * Jacobian of `ComposedOperator::create(hodge_laplacian(u), {u})` assembles
 * to the same matrix. With the diagonal star the solution converges at
 * second order for every degree, as in the tests of
 * `test_natural_conditions.cpp`.
 * @throws TypeError if `u` is empty.
 */
[[nodiscard]] Expr hodge_laplacian(const Expr& u, const MaterialSet& materials = {}, const HodgeOptions& scheme = {});

/**
 * @brief Mass matrix \f$M : V \to V^*\f$ of the \f$L^2\f$ inner product.
 *
 * \f$(\alpha, \beta) = \langle \alpha, M \beta \rangle\f$; \f$M\f$ is
 * \f$\star\f$ up to sign. With the cross-paired Galerkin star
 * (GalerkinVariant::CrossPaired) it is the Galerkin mass matrix of the side
 * that carries the metric (HodgeStar::mass()), as for InnerProduct.
 * @throws TypeError for the cross-paired star on the other side.
 */
[[nodiscard]] OpPtr mass(SpacePtr space, const HodgeOptions& scheme = {});

/// @brief Mass matrix of the weighted inner product, \f$\star_{w_k}\f$ up to sign (\f$w_k\f$ from @p materials).
[[nodiscard]] OpPtr mass(SpacePtr space, const MaterialSet& materials, const HodgeOptions& scheme = {});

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
 * @brief The velocity flux \f$X = F / \bar\rho\f$ of a mass flux \f$F\f$ and a density \f$\rho\f$.
 *
 * \f$F\f$ is a twisted scalar \f$(n-1)\f$-form, \f$F(T) = \int_T \rho\, u \cdot n\f$,
 * and \f$\rho\f$ a twisted scalar \f$n\f$-form. \f$X\f$ approximates
 * \f$\int_T u \cdot n\f$ on each face \f$T\f$, to the order of the face density
 * \f$\bar\rho(T)\f$, which must not vanish.
 *
 * **Order 2** (the default): \f$X(T) = F(T) / \bar\rho(T)\f$ with
 * \f$\bar\rho(T)\f$ the average of the densities \f$\rho(\sigma) / |\sigma|\f$ of
 * the two cells \f$\sigma\f$ on either side: the centered reconstruction of
 * the extrusion interior product, so that \f$i_X \rho = F\f$ exactly for
 * ExtrusionScheme::centered() with second-order velocity interpolation. On
 * a non-periodic axis a boundary face reads the exterior values of
 * \f$\rho\f$ if it has them, and the density of its one inner cell otherwise
 * (where the centered reconstruction reads zero outside, so that there
 * \f$i_X \rho = F / 2\f$). If \f$F\f$ has exterior values, so does \f$X\f$:
 * those of \f$F\f$ divided by the density of the cells beside each face
 * outside the domain (the outer parts of cut cells), interpolated linearly
 * to the face.
 *
 * **Order 4**: \f$\bar\rho(T)\f$ is the average of \f$\rho\f$ over \f$T\f$
 * to fourth order, interpolated along the normal of \f$T\f$ from the four
 * nearest cells, \f$(-1, 7, 7, -1)/12\f$, and \f$X\f$ the average of
 * \f$u \cdot n\f$ over \f$T\f$ times \f$|T|\f$, also to fourth order:
 * \f[
 *   X(T) = \frac{1}{\bar\rho(T)} \Big( F(T) - \frac{1}{48}
 *          \sum_{c} \Delta_c \bar\rho\; \Delta_c \frac{F}{\bar\rho} \Big),
 * \f]
 * which removes the product term \f$\tfrac{h^2}{12} \partial_c \rho\, \partial_c u\f$ of
 * \f$\langle \rho u \rangle = \langle \rho \rangle \langle u \rangle + \dots\f$ along each axis
 * \f$c\f$ tangent to \f$T\f$, with \f$\Delta_c\f$ the central difference of
 * the neighbouring faces (\f$2h\, \partial_c\f$; one-sided at the boundary).
 * Near a non-periodic boundary the interpolation shifts to the four
 * nearest cells on one side, reading cells beyond the boundary only from
 * the exterior values of \f$\rho\f$; exterior values of \f$X\f$ are computed
 * the same way from those of \f$F\f$. It needs a rectilinear geometry
 * with a topology stencil width of at least 2, or a structured mapped
 * geometry with at least 3, and, on a grid with a non-periodic axis, a
 * density hosted on the primal complex (whole cells).
 *
 * On a structured mapped geometry the interpolation and the differences run
 * on the reference grid, where \f$X(T) = \int_{\hat T} \hat f / \rho\f$ with
 * \f$\hat f\f$ the reference density of \f$F\f$ and \f$\rho\f$ the physical
 * density. The windows therefore read reference averages of \f$\rho\f$:
 * \f$R / M\f$ (cell integral over physical measure) is
 * \f$\langle \rho J \rangle / \langle J \rangle\f$ with \f$J = \det\f$ of the
 * Jacobian of the map, so each cell's density is corrected to
 * \f[
 *   \langle \rho \rangle = \frac{R}{M} - \sum_c \frac{w_c^2}{12}\,
 *       \frac{\partial_c \rho\; \partial_c \langle J \rangle}{\langle J \rangle},
 * \f]
 * with \f$w_c\f$ the reference width along axis \f$c\f$ and the derivatives
 * from three neighbouring cells (\f$\langle J \rangle = M / |\hat\sigma|\f$).
 * Without the correction the face density would be second order on a
 * curved map.
 */
class DensityWeightedVelocity : public std::enable_shared_from_this<DensityWeightedVelocity> {
public:
    /**
     * @brief Build the map for fluxes in @p flux_space and densities in @p density_space.
     * @param order Order of the face density, 2 or 4 (see above).
     * @throws TypeError unless @p flux_space holds twisted scalar \f$(n-1)\f$-forms
     *         and @p density_space twisted scalar \f$n\f$-forms on the same manifold,
     *         and, for order 4, the geometry and topology support it.
     */
    [[nodiscard]] static std::shared_ptr<const DensityWeightedVelocity> create(SpacePtr flux_space,
                                                                               SpacePtr density_space,
                                                                               int order = 2);

    /// @brief Order of the face density, 2 or 4.
    [[nodiscard]] int order() const noexcept;

    /// @brief Space of \f$F\f$ and of \f$X\f$.
    [[nodiscard]] const SpacePtr& flux_space() const noexcept;
    /// @brief Space of \f$\rho\f$.
    [[nodiscard]] const SpacePtr& density_space() const noexcept;

    /// @brief \f$X = F / \bar\rho\f$ into @p X (a form of flux_space()).
    void apply(const Form& F, const Form& rho, Form& X) const;
    /// @brief \f$F / \bar\rho\f$ as a new form.
    [[nodiscard]] Form operator()(const Form& F, const Form& rho) const;

    /**
     * @brief \f$X = F / \bar\rho\f$ as a node of an expression graph in both arguments.
     *
     * Its values are those of apply(). It is linear in \f$F\f$ and its
     * first and second derivatives in \f$(F, \rho)\f$ are exact (both
     * orders: \f$\bar\rho\f$ is linear in \f$\rho\f$, and \f$X\f$ is
     * \f$F / \bar\rho\f$ minus the product correction, a rational function
     * of the face densities). The stencils are those of apply() at the
     * point. Natural data and exterior values of \f$F\f$ and \f$\rho\f$
     * are data: the derivatives hold them fixed (the result's exterior
     * values, made from them, are data too).
     * @throws TypeError if @p F is not in flux_space() or @p rho not in density_space().
     */
    [[nodiscard]] Expr operator()(const Expr& F, const Expr& rho) const;

    /**
     * @brief The derivative \f$\delta\rho \mapsto \partial X / \partial \rho\; \delta\rho\f$ at
     *        \f$(F, \rho)\f$, a linear operator from density_space() to flux_space().
     *
     * Exact; the exterior values of \f$\rho\f$ are data and enter no entry.
     * Holds both forms by reference and follows their later changes.
     */
    [[nodiscard]] OpPtr jacobian(const Form& F, const Form& rho) const;

private:
    DensityWeightedVelocity(SpacePtr flux_space, SpacePtr density_space, int order);
    SpacePtr flux_, density_;
    int order_ = 2;
    // X = node(F, rho[, last(r)[, r]]) with r = rho or averages(rho), and that graph.
    NaryPtr averages_, last_, node_;
    ComposedPtr graph_;
};

/**
 * @brief The velocity of the fiber term of LieDerivative on tangent and cotangent bundles.
 */
enum class LieFiber {
    Gradient, ///< \f$\mp G\f$ at the cell centers, from VelocityGradient (the default).
    Adjoint,  ///< \f$-K_m^\dagger u\f$: the pairing adjoint of the transport term (covector-valued volume forms).
};

/**
 * @brief What LieDerivative::vector_field_jacobian() does with the derivative of a smooth upwind switch.
 */
enum class SwitchDerivative {
    Included, ///< The derivative of the switch is part of the map (the exact derivative in \f$X\f$; the default).
    Held,     ///< The switch is held with the reconstruction: applied to \f$X\f$ the map gives \f$L_X \alpha\f$.
};

/**
 * @brief Options of LieDerivative.
 */
struct LieOptions {
    /// @brief How the fiber term on tangent and cotangent bundles is built.
    LieFiber fiber = LieFiber::Gradient;
    /**
     * @brief Order of the fiber term: 2 or 4.
     *
     * With 4 the velocity gradient is the average over the cells to fourth order (VelocityGradient of order 4), and
     * the product with the form has the correction for the average of a product, as in the extrusion with velocity
     * order 4: smooth tangent- and cotangent-valued forms then converge with the order of that transport.
     *
     * With LieFiber::Adjoint and 4 the operator does no work on \f$v = u - \delta^2 u / 24\f$ (along each axis) instead
     * of on \f$u\f$, see LieDerivative; periodic uniform grids only.
     */
    int gradient_order = 2;
    /**
     * @brief Density \f$\rho\f$ (a twisted scalar \f$n\f$-form, held by
     *        reference), or null. When set, the vector field is a mass flux
     *        \f$F\f$ and the operator uses the velocity \f$F / \bar\rho\f$.
     */
    const Form* density = nullptr;
    /**
     * @brief The density is the form the operator acts on: \f$\alpha \mapsto
     *        L_{F/\bar\alpha}\, \alpha\f$, with the vector field a mass flux \f$F\f$
     *        (density must then be null).
     */
    bool advected_density = false;
    /// @brief Order of the face density \f$\bar\rho\f$, 2 or 4 (DensityWeightedVelocity).
    int density_order = 2;
    /**
     * @brief Mixing-ratio reconstruction of the transported density by a
     *        carrier \f$\rho\f$ (see MixingRatio): \f$L_X \alpha = d(\hat\sigma\, i_X \rho)\f$
     *        face by face, with the limited ratio \f$\hat\sigma\f$ of
     *        \f$\alpha / \rho\f$. With MixingRatio::volume() the carrier is the volume
     *        form: local bounds of the density itself (not with a reference).
     *        Twisted scalar \f$n\f$-forms only; not with a density. In cells cut by
     *        walls the ratio is that of their contents, and \f$X\f$ must be a flux.
     */
    MixingRatio mixing_ratio;
    /**
     * @brief Reference state \f$\alpha_{\mathrm{ref}}\f$ (see ReferenceState), or none.
     *        When set, both interior products reconstruct the deviation from
     *        the reference and add the reference's centered face values:
     *        \f$L_X \alpha = d\, i_X^{\mathrm{ref}} \alpha + i_X^{\mathrm{ref}}\, d\alpha\f$,
     *        with \f$d\alpha_{\mathrm{ref}}\f$ the reference of the second term.
     *        The operator is then affine in \f$\alpha\f$ for the centered and
     *        upwind reconstructions. With ReferenceState::carrier it is a ratio
     *        reference, which needs mixing_ratio (twisted scalar \f$n\f$-forms):
     *        \f$L_X \alpha = d(\sigma_{\mathrm{ref},f}\, i_X \rho + i_X w)\f$.
     *        ReferenceFace::Supplied on \f$n\f$-forms only. Not with
     *        a mixing ratio without a ratio reference.
     */
    ReferenceState reference;
    /**
     * @brief Limit the scheme's flux inside a time step, or null:
     *        \f$L_X \alpha = d\,\bigl(F^L + \theta \odot (F^H - F^L)\bigr)\f$ with \f$F^H = i_X \alpha\f$ of the
     *        scheme, \f$F^L\f$ the upwind flux of the physical densities and \f$\theta\f$ the factors of this
     *        LimitedFlux, whose options are the bounds. Needs time_step. Twisted scalar \f$n\f$-forms
     *        and a flux \f$X\f$; not with a mixing ratio. With a reference state (an offset one) the local bounds
     *        are those of the deviation, see FluxReference, and \f$F^L\f$ is the reference's own flux plus the
     *        upwind flux of the deviation.
     */
    std::shared_ptr<const LimitedFlux> flux_limiter;
    /// @brief The size \f$\Delta t\f$ of the Euler step for flux_limiter: a number of LimitedFlux::steps(), held by reference.
    const Form* time_step = nullptr;
    /**
     * @brief With flux_limiter, measure the density by the volume that \f$X\f$ moves (FluxCarrierKind::Volume),
     *        so that a flow that compresses may raise it beyond its neighbours; false for the volume at rest.
     *
     * Without divergence the two are the same.
     */
    bool moving_volume = true;
};

/**
 * @brief The Lie derivative \f$\alpha \mapsto L_X \alpha = d\, i_X \alpha + i_X\, d\alpha\f$ for any interior product scheme.
 *
 * Cartan's formula with the extrusion interior product of any
 * reconstruction: centered, upwind, WENO3, WENO5 or the WENO family. With a WENO
 * reconstruction the weights depend on the form, so \f$L_X\f$ is a
 * NonlinearOperator in \f$\alpha\f$ for a fixed vector field \f$X\f$;
 * with the centered and upwind reconstructions it is linear, and
 * lie_derivative() gives the same map as a LinearOperator.
 *
 * Since both terms use the same interior product,
 * \f$d\, L_X = L_X\, d\f$ holds exactly for every scheme.
 *
 * jacobian() is the exact Jacobian
 * \f$\beta \mapsto d\, \partial_\alpha i_X \beta + \partial_{d\alpha} i_X\, d\beta\f$
 * (InteriorProduct::derivative_in_form() in both terms) when the scheme is
 * differentiable in the form (InteriorScheme::is_differentiable_in_form():
 * centered, upwind, and the WENO, smooth-cutoff TENO and (on pencils)
 * adaptive-order families with a fixed epsilon), so that Newton's method
 * converges quadratically. Otherwise it is the Picard linearization: the
 * reconstruction frozen at \f$\alpha\f$ in both terms,
 * \f$\beta \mapsto d\, i_X^{(\alpha)} \beta + i_X^{(d\alpha)} d\beta\f$, built from
 * InteriorProduct::linearization(); without inflow data, applied to \f$\alpha\f$ itself it gives
 * exactly \f$L_X \alpha\f$. It leaves out the derivative of the weights, so
 * Newton's method with it converges like a Picard iteration.
 *
 * The operator is a ComposedOperator (composed()) with \f$\alpha\f$ as
 * argument and \f$X\f$ as parameter; jacobian() is its Jacobian with
 * Linearization::Exact when has_exact_jacobian() (the interior products
 * enter through InteriorProduct::exact_jacobian_right()) and
 * Linearization::Approximate (InteriorProduct::approximate_jacobian_right(),
 * which is InteriorProduct::linearization()) otherwise.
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
 * order of the higher-order reconstructions at two for non-affine \f$X\f$. With
 * LieOptions::gradient_order 4 the term is fourth order, on uniform and
 * mapped grids, with and without walls.
 * It needs a uniform grid; on non-periodic axes VelocityGradient uses
 * one-sided stencils. Custom bundles have no Lie derivative and throw
 * TypeError.
 *
 * **Inflow data.** On a non-periodic grid apply() reads the exterior values
 * of \f$\alpha\f$ (Form::set_exterior_values()) as inflow data, on the
 * upwind side of the boundary faces, and those of \f$X\f$ in the velocity
 * interpolation; it derives the exterior values of \f$d\alpha\f$ from those
 * of \f$\alpha\f$, so both terms see the data. The cells of a primal-hosted
 * form in the boundary itself (k < n) are degrees of freedom: \f$d\alpha\f$
 * outside reads their own values, not the data's, so the flow carries
 * wall values that differ from the data away. That needs a topology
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
 * **Adjoint fiber term.** For covector-valued volume forms \f$m\f$ (twisted
 * \f$n\f$-forms with straight cotangent fibers, a momentum density) and \f$X = u\f$
 * a vector-valued 0-form in `space->dual_space()`, LieOptions::fiber =
 * LieFiber::Adjoint builds the fiber term as the pairing adjoint of the
 * transport term instead of from VelocityGradient:
 * \f[
 *   L_u m = d\, i_u m - K_m^\dagger u, \qquad K_m w = d\, i_w m,
 * \f]
 * with the reconstruction of \f$K_m\f$ frozen at \f$(u, m)\f$ (the upwind
 * side from \f$u\f$, the WENO weights from \f$m\f$), so that
 * \f$d\, i_u m = K_m u\f$ and \f$\langle L_u m, u \rangle = \langle K_m u, u
 * \rangle - \langle u, K_m u \rangle = 0\f$ for every scheme: the discrete
 * \f$L_u\f$ does no work on \f$u\f$, as in the continuum, where
 * \f$-K_m^\dagger u = m_c\, \nabla u^c\f$ is the velocity-gradient term. For
 * the centered reconstruction \f$w \mapsto \langle L_u m, w \rangle\f$ is
 * moreover antisymmetric in \f$(u, w)\f$ at fixed \f$m\f$. The term is linear
 * in \f$m\f$ for the centered and upwind reconstructions; for the others
 * jacobian() differentiates its weights as those of the transport term, and
 * approximate_jacobian() freezes them. With LieOptions::reference \f$K_m\f$ holds
 * the face values of the reference too, as the transport term does, so the
 * operator does no work on \f$u\f$ whatever the reference is. On a grid with a non-periodic axis it
 * needs the form on the primal complex and second-order velocity
 * interpolation.
 *
 * With LieOptions::gradient_order 4 the integrals of \f$m\f$ pair with \f$v = R u\f$, \f$R = \prod_a (1 - \delta_a^2 / 24)\f$,
 * as a pairing of fourth order needs, and \f$L_u m = K_m P v - P K_m^\dagger v\f$ with
 * \f$P = \prod_a (1 + \delta_a^2 / 24)\f$: \f$\langle L_u m, v \rangle = 0\f$, and the term is fourth order on periodic
 * uniform and mapped grids with a velocity order of 4 or more. TypeError on other grids.
 *
 * **Fluxes on mapped grids.** An interior product divides a flux by the reference measure of its face times
 * \f$\det J\f$ at the centre, a velocity of second order. With a velocity order of 4 or 6 this operator
 * gives its interior products the flux of the averaged velocity instead, to fourth order (not its exterior values, and not
 * with ExtrusionOptions::geometric_carrier, a mixing ratio or a flux limiter, which read the flux itself).
 *
 * **Density-weighted velocity.** With LieOptions::density = \f$\rho\f$ (a
 * twisted scalar \f$n\f$-form), @p X is a mass flux \f$F\f$ (a twisted
 * scalar \f$(n-1)\f$-form) and the operator is \f$L_{F/\bar\rho}\f$, with the
 * velocity flux of DensityWeightedVelocity: \f$F\f$ divided face by face by
 * the face density \f$\bar\rho\f$ of LieOptions::density_order (the centered
 * average of the two cells beside the face for order 2). For the centered
 * reconstruction with second-order velocity interpolation and order 2
 * \f$i_{F/\bar\rho}\, \rho = F\f$ exactly, so \f$L_{F/\bar\rho}\, \rho = dF\f$.
 * The velocity is recomputed when apply() or a Jacobian method of this
 * operator is called after \f$F\f$ or \f$\rho\f$ changed; the Jacobians
 * treat it as fixed.
 *
 * **Advected density.** With LieOptions::advected_density the density is
 * the form itself: on twisted scalar \f$n\f$-forms \f$\rho\f$ the operator is
 * \f$\rho \mapsto L_{F/\bar\rho}\, \rho = d\, i_{F/\bar\rho}\, \rho\f$, nonlinear in
 * \f$\rho\f$ for every scheme, and consistent with the mass flux: for the
 * centered reconstruction and order 2 it is \f$dF\f$ on a periodic grid.
 * The velocity is a node of composed(), so the Jacobians differentiate
 * through \f$\bar\rho\f$ (DensityWeightedVelocity::jacobian()). They are exact
 * for the centered reconstruction. For the upwind reconstruction the
 * derivative of \f$i_X \rho\f$ in \f$X\f$ keeps the upwind side and the
 * reconstruction fixed (InteriorProduct::approximate_jacobian_left()),
 * which is exact away from \f$X = 0\f$; for WENO it also freezes the weights.
 * Not on forms hosted on the dual complex of a grid with a non-periodic
 * axis (cut cells).
 *
 * **Reference state.** With LieOptions::reference = \f$\alpha_{\mathrm{ref}}\f$
 * both interior products are built with InteriorProduct::create(..., ReferenceState):
 * \f[
 *   L_X \alpha = d\,\bigl(i_X^{s}(\alpha - \alpha_{\mathrm{ref}}) + i_X^{c}\alpha_{\mathrm{ref}}\bigr)
 *     + i_X^{s}(d\alpha - d\alpha_{\mathrm{ref}}) + i_X^{c}\, d\alpha_{\mathrm{ref}},
 * \f]
 * with \f$s\f$ the scheme and \f$c\f$ the centered reconstruction. For
 * \f$\alpha = \alpha_{\mathrm{ref}}\f$ this is the centered Lie derivative of
 * the reference, whatever the scheme; the scheme's oscillation control
 * acts on the deviation. With a ratio reference (ReferenceState::carrier and
 * LieOptions::mixing_ratio, \f$n\f$-forms) it is
 * \f$L_X \alpha = d\bigl(\sigma_{\mathrm{ref},f}\, i_X^s \rho + i_X^s(\alpha - \sigma_{\mathrm{ref}}\rho)\bigr)\f$,
 * and with supplied faces the reference's part uses ReferenceState::face_values. \f$d\alpha_{\mathrm{ref}}\f$ is recomputed by apply()
 * and the Jacobian methods when the reference changes. jacobian() is the
 * derivative at the deviation for differentiable schemes (exact), else the
 * linear part with the weights frozen at the deviation. In cells cut by walls the closure adds what the reference
 * sends through them: exterior values of \f$\alpha_{\mathrm{ref}}\f$ belong to those of \f$\alpha\f$, and
 * \f$d\alpha_{\mathrm{ref}}\f$ follows the velocity too, whose outflow walls carry its traces.
 *
 * **Bounds inside a time step.** With LieOptions::flux_limiter the flux of the scheme is limited so that an
 * Euler step \f$\alpha - \Delta t\, L_X \alpha\f$ of the size LieOptions::time_step, and every SSP Runge-Kutta
 * method made of such steps, keeps the bounds of the LimitedFlux up to the full upwind Courant number, for
 * any scheme. jacobian() then holds the factors fixed, piecewise_jacobian() differentiates through them,
 * and vector_field_jacobian() is the blend of those of the two fluxes. The upwind flux reads
 * inflow data, and the range of a cell at a wall covers those that enter there. With LieOptions::reference
 * the bounds are those of the deviation, and the reference state itself moves as without a limiter.
 *
 * **Bounds in cells cut by walls.** On the dual complex of a grid with walls LieOptions::mixing_ratio and
 * LieOptions::flux_limiter also limit the fluxes that inflow data send through the walls (WallFlux): with
 * RatioLimitedFlux for the ratios, whose bounds are those of the extrusion, and with LimitedFlux inside a time step.
 * The value of a cut cell is its content over the volume, or the carrier, inside the domain, and its range covers the
 * exterior values beside a wall that lets something in. A carrier needs exterior values where the form has them.
 * Without inflow data the walls are closed. On mapped grids the scheme runs there with
 * ExtrusionOptions::geometric_carrier, whether it is set or not: the bounds are those of the physical density.
 * With LieOptions::reference the bounds of a ratio reference, FaceBound::Positive (on mapped grids with the geometric
 * carrier) and the flux limiter are such graphs too: the fluxes of the reference pass the walls as its transport without a
 * limiter sends them (WallFlux::reference()), and the limits act on the whole density or, with the flux limiter, on the
 * deviation.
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
     * @param options The fiber term and the density weighting, see above.
     * @throws TypeError if the scheme does not support the types, for a
     *         custom bundle, for a tangent or cotangent bundle on a grid
     *         VelocityGradient does not support, for LieFiber::Adjoint
     *         unless @p space holds twisted covector-valued \f$n\f$-forms on a periodic
     *         grid and @p X is in `space->dual_space()`, for a density
     *         unless @p X is a scalar flux and the density a twisted scalar
     *         \f$n\f$-form on the same manifold, and for an advected density
     *         unless @p space holds twisted scalar \f$n\f$-forms without cut cells,
     *         and for a reference state not in @p space, with natural
     *         boundary data, with a scheme that is not an ExtrusionScheme or has
     *         a face bound on degrees other than \f$n\f$, with LieFiber::Adjoint, a mixing ratio without a ratio
     *         reference (or a ratio reference without a mixing ratio), or supplied face
     *         values on degrees other than \f$n\f$; for a flux limiter
     *         without a time step, of another space, or with one of the options it excludes; and as
     *         InteriorProduct::create() with a MixingRatio and a ReferenceState.
     */
    [[nodiscard]] static std::shared_ptr<const LieDerivative> create(const Form& X, SpacePtr space,
                                                                     std::shared_ptr<const InteriorScheme> scheme,
                                                                     LieOptions options = {});

    /// @brief The options.
    [[nodiscard]] const LieOptions& options() const noexcept;

    /// @brief The interior product scheme.
    [[nodiscard]] const InteriorScheme& scheme() const noexcept;

    /// @brief The vector field \f$X\f$ as given (the mass flux with a density).
    [[nodiscard]] const Form& vector_field() const noexcept;

    /// @brief The velocity the operator uses: \f$X\f$, or \f$F / \bar\rho\f$ with a density (as last computed; with
    ///        an advected density, at the form of the last apply() or Jacobian).
    [[nodiscard]] const Form& velocity() const noexcept;

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& alpha, Form& y) const override;

    /// @brief The exact Jacobian, or the Picard linearization, at @p alpha, see above. Holds @p alpha by reference.
    [[nodiscard]] OpPtr jacobian(const Form& alpha) const override;
    /// @brief True when the scheme is differentiable in the form (InteriorScheme::is_differentiable_in_form()) and
    ///        no mixing ratio is set (a ratio reference with an unbounded one is fine; jacobian() is otherwise
    ///        Picard); with an advected density true for the centered reconstruction only. A reference state does
    ///        not change it, unless a limiter reads it (FaceBound with an offset reference, bounds of a ratio
    ///        reference): false.
    [[nodiscard]] bool has_exact_jacobian() const noexcept override;
    /// @brief True when the exact or active-branch Jacobian is dense once assembled (an interior product with
    ///        the domain-mean epsilon, InteriorProduct::has_dense_jacobian_right()); approximate_jacobian()
    ///        stays sparse.
    [[nodiscard]] bool has_dense_jacobian() const noexcept override;
    /// @brief The Picard linearization at @p alpha (reconstruction frozen at @p alpha), also when jacobian() is
    ///        exact: the cheaper operator for Picard iterations and preconditioners. Holds @p alpha by reference.
    [[nodiscard]] OpPtr approximate_jacobian(const Form& alpha) const override;
    /// @brief True when the graph has exact or active-branch derivatives (ComposedOperator::derivative_quality()
    ///        Exact or Piecewise): the piecewise-smooth schemes (sharp TENO, limiters, MP5, PPM, THINC-BVD, face bounds)
    ///        through InteriorProduct::derivative_in_form(), limiters that read a reference state included, but for
    ///        those on block stencils of a grid with walls.
    [[nodiscard]] bool has_piecewise_jacobian() const noexcept override;
    /// @brief jacobian() with Linearization::Piecewise: the derivative of the active branch. Holds @p alpha by
    ///        reference. @throws TypeError if has_piecewise_jacobian() is false.
    [[nodiscard]] OpPtr piecewise_jacobian(const Form& alpha) const override;
    /// @brief The graph's ComposedOperator::derivative_quality().
    [[nodiscard]] DerivativeQuality differentiability(int order = 1) const noexcept override;

    /// @brief True when differentiability() of order 2 is DerivativeQuality::Exact or DerivativeQuality::Piecewise:
    ///        the schemes linear in the form (centered, upwind with the sign switch), whose second derivative in
    ///        the form is zero.
    [[nodiscard]] bool has_second_derivative() const noexcept override;
    /// @brief \f$D^2 L(\alpha)[v_1, v_2]\f$ from composed() (ComposedOperator::apply_second_derivative()).
    void apply_second_derivative(const Form& alpha, const Form& v1, const Form& v2, Form& y) const override;
    /// @brief \f$(D^2 L(\alpha)[v])^T w\f$ from composed() (ComposedOperator::apply_second_derivative_transpose()).
    void apply_second_derivative_transpose(const Form& alpha, const Form& v, const Form& w, Form& z) const override;

    /// @brief \f$J(\alpha) v\f$ by a forward sweep of composed().
    void apply_jacobian(const Form& alpha, const Form& v, Form& y) const override;
    /// @brief \f$J(\alpha)^T w\f$ by a reverse sweep of composed().
    void apply_jacobian_transpose(const Form& alpha, const Form& w, Form& z) const override;

    /**
     * @brief The derivative of \f$L_X \alpha\f$ in the vector field at fixed
     *        \f$\alpha\f$, with the reconstruction frozen at \f$(X, \alpha)\f$:
     *        the linear map \f$w \mapsto d\, i_w \alpha + i_w\, d\alpha\f$ plus
     *        the derivative of the fiber term.
     *
     * Its domain is the space of \f$X\f$ and its range the space of the form.
     * The interior products are InteriorProduct::approximate_jacobian_left()
     * at \f$(X, \alpha)\f$ and \f$(X, d\alpha)\f$: the upwind side from \f$X\f$
     * and the WENO weights from the forms, exact for the centered
     * reconstruction. The fiber term contributes
     * - LieFiber::Gradient: \f$w \mapsto -\nabla w\, T\f$ for vectors and
     *   \f$(\nabla w)^T \omega\f$ for covectors (VelocityGradient of \f$w\f$
     *   at the cell centers, times the cochain value);
     * - LieFiber::Adjoint: \f$-K_m^\dagger\f$ with \f$K_m w = d\, i_w m\f$,
     *   so the map is \f$K_m - K_m^\dagger\f$, which is skew in the pairing.
     *
     * So, for \f$X\f$ without exterior values, applying the map to \f$X\f$
     * gives apply() of \f$\alpha\f$ exactly for the centered reconstruction
     * and for the upwind and WENO reconstructions with the sign switch (the
     * frozen reconstruction is the one apply() uses; the adjoint fiber term of
     * a bounded scheme at velocity orders above 2 differs by the derivative of
     * the clips in the velocity). With a smooth upwind
     * switch the map also differentiates the switch
     * (InteriorProduct::approximate_jacobian_left()), which adds a term
     * where \f$|X|\f$ is below the switch width. The map is
     * linear: the exterior values of its argument are not read, while the
     * exterior values of \f$\alpha\f$ (inflow data) enter as in apply().
     * Its pairing adjoint (LinearOperator::pairing_adjoint()) gives the
     * "diamond" terms of Lie–Poisson brackets,
     * \f$\langle L_w \alpha, \beta \rangle = \langle w, J^\dagger \beta \rangle\f$.
     *
     * Holds @p alpha and \f$X\f$ by reference and follows their changes.
     * Works on periodic and non-periodic grids, for forms without cut cells.
     *
     * With LieOptions::flux_limiter the factors are held too: the map is \f$d\f$ of the blend of the
     * derivatives of the two fluxes.
     *
     * @throws TypeError with a density (LieOptions::density or
     *         LieOptions::advected_density), or for forms hosted on the dual
     *         complex of a grid with a non-periodic axis.
     */
    [[nodiscard]] OpPtr vector_field_jacobian(const Form& alpha) const;

    /**
     * @brief The linear map from \f$X\f$ to the vector field that the interior products read, or null if that is
     *        \f$X\f$ itself.
     *
     * A flux on a mapped grid with a velocity order of 4 or more is corrected for the variation of \f$\det J\f$ over its
     * faces, and the adjoint fiber term of order 4 reads \f$X\f$ through averages over the cells. Exterior values pass
     * unchanged. Code that chooses exterior values of \f$X\f$ so that the interpolated velocity has some property, such
     * as no flow through a wall, must apply this map to \f$X\f$ first.
     */
    [[nodiscard]] OpPtr averaged_velocity() const;

    /**
     * @brief vector_field_jacobian() with the derivative of a smooth upwind switch included or left out.
     *
     * SwitchDerivative::Held takes InteriorProduct::held_jacobian_left() for the interior products: applied to
     * \f$X\f$ the map then gives apply() of \f$\alpha\f$ for every upwind switch, and frozen_apply() is
     * differentiable in the coefficients. Brackets of moving fluids want this one.
     * @throws TypeError as vector_field_jacobian(), and with SwitchDerivative::Held, a smooth switch and a
     *         reference state or LieOptions::flux_limiter.
     */
    [[nodiscard]] OpPtr vector_field_jacobian(const Form& alpha, SwitchDerivative rule) const;

    /**
     * @brief The composed operator \f$\alpha \mapsto d\, i_X \alpha + i_X\, d\alpha\f$
     *        (plus the fiber term) that implements apply() and the Jacobians.
     */
    [[nodiscard]] const ComposedOperator& composed() const noexcept;

    /// @brief True on a grid with a non-periodic axis: the transport reads natural boundary data and exterior
    ///        values (inflow data). A periodic grid has none.
    [[nodiscard]] bool reads_data() const noexcept override;
    /// @brief Whether the composed operator writes data of its result (composed()).
    [[nodiscard]] bool writes_data() const noexcept override;
    /// @brief Whether the Jacobians carry the data of their direction and the transposes return the data part of
    ///        the covector: where every node of composed() that reads data does (the interior product on pencil
    ///        stencils without a mixing ratio or reference state, with a face bound for 0-forms only, see
    ///        InteriorProduct::has_data_derivative()).
    [[nodiscard]] bool has_data_derivative() const noexcept override;
    [[nodiscard]] std::string name() const override;

    /// @cond INTERNAL
    // composed() inlined into one step (ir::lower_subgraph()) on a periodic grid, without a density or a
    // reference state of a k-form, k < n (their forms are refreshed by apply()).
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override;
    /// @endcond

private:
    LieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme, LieOptions options);
    void check(const Form& alpha) const;
    // The limited flux of the scheme's flux of @p alpha along @p x, with LieOptions::flux_limiter.
    [[nodiscard]] Expr limited_flux(const Expr& x, const Expr& alpha, const Expr& high) const;
    // Ratio bounds, a flux limiter or nonnegative densities with a reference on n-forms whose cells are cut by walls: the
    // divergence of the limited fluxes
    // through the faces and the walls (WallFlux), and the forms it needs.
    [[nodiscard]] bool limits_cut_cells() const;
    void prepare_cut_cells();
    [[nodiscard]] Expr limited_divergence(const Expr& x, const Expr& alpha, bool picard) const;
    void refresh_velocity() const;
    void refresh_reference() const;
    [[nodiscard]] Linearization kind() const noexcept;
    [[nodiscard]] Linearization second_kind() const noexcept;

    const Form* X_;
    LieOptions options_;
    std::shared_ptr<const DensityWeightedVelocity> weight_; // with a density
    std::shared_ptr<Form> velocity_;                               // F / rho_bar, with a density
    mutable PetscObjectState velocity_seen_ = -1;
    SpacePtr space_;
    std::shared_ptr<const InteriorScheme> scheme_;
    // The graph for the data that alpha has, and the Jacobian that follows alpha to it.
    [[nodiscard]] const ComposedOperator& graph(const Form& alpha) const noexcept;
    [[nodiscard]] OpPtr jacobian_of(const Form& alpha, Linearization rule) const;
    std::shared_ptr<const ComposedOperator> G_;
    std::shared_ptr<const ComposedOperator> without_data_; // G_ without the terms of cut cells that read exterior values
    bool needs_derivative_ = false; // k < n: the i_X d term
    std::shared_ptr<Form> dref_;    // d alpha_ref, with a reference state and k < n
    std::function<void(const Form&, Form&)> dref_from_; // d with the exterior values of its result
    mutable PetscObjectState dref_seen_ = -1;
    std::shared_ptr<const WallFlux> walls_;                // cut cells that inflow data may open
    std::shared_ptr<const Form> inverse_volume_;           // 1 / |c|, with limits on cut cells
};

} // namespace declib

/**
 * @file interior_product.hpp
 * @brief The discrete interior product and its pairing adjoint.
 */
#pragma once

#include <memory>
#include <string>

#include "declib/core/types.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/mapping/grid_mapping.hpp"
#include "declib/operators/bilinear_operator.hpp"

namespace declib {

namespace detail {
class InteriorKernel;
} // namespace detail

/// @brief How the advecting vector field \f$X\f$ of an interior product is held.
enum class VectorRepresentation {
    /// A scalar twisted \f$(n-1)\f$-form, the flux \f$i_X \mathrm{vol}\f$:
    /// on each \f$(n-1)\f$-cell the flux of \f$X\f$ along the cell's
    /// normal (FieldKind::NMinusOneForm).
    Flux,
    /// A straight 0-form with values in the tangent bundle (or a trivial
    /// bundle of rank \f$n\f$): the components \f$X^b\f$ at the vertices.
    Vector
};

/**
 * @brief The representation of a vector field held in forms of @p type.
 *
 * A twisted scalar \f$(n-1)\f$-form is a Flux and a straight vector-valued
 * 0-form is a Vector. Under either GridMapping; the mapping only decides
 * which complex holds the values.
 * @throws TypeError for any other type.
 */
[[nodiscard]] VectorRepresentation representation_of(const FormType& type, int n);

/**
 * @brief A discretization of the interior product.
 *
 * A scheme states which vector representations and form types it accepts,
 * whether it is bilinear, and how wide a halo it needs.
 */
class InteriorScheme {
public:
    virtual ~InteriorScheme() = default;

    /// @brief Scheme name, also its PETSc options value (`-declib_interior_type <name>`).
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief True if the scheme accepts these argument types on @p mapping.
    [[nodiscard]] virtual bool supports(VectorRepresentation x, const FormType& form,
                                        const GridMapping& mapping) const = 0;

    /**
     * @brief True if \f$i_X \alpha\f$ is linear in both \f$X\f$ and \f$\alpha\f$.
     *
     * Upwind and WENO reconstructions depend on the sign of \f$X\f$ and on
     * \f$\alpha\f$ itself, so they are not. For those schemes
     * InteriorProduct::fix_right() and adjoint() throw, and
     * InteriorProduct::linearization() gives the linear operator with the
     * reconstruction frozen.
     */
    [[nodiscard]] virtual bool is_bilinear() const noexcept { return true; }

    /**
     * @brief True if \f$\alpha \mapsto i_X \alpha\f$ is linear for every fixed \f$X\f$.
     *
     * Bilinear schemes are, and so is the upwind reconstruction, which
     * depends on the sign of \f$X\f$ only. WENO reconstructions are not:
     * their weights depend on \f$\alpha\f$. InteriorProduct::fix_left()
     * and lie_derivative() need this; LieDerivative works with any scheme.
     */
    [[nodiscard]] virtual bool is_linear_in_form() const noexcept { return is_bilinear(); }

    /// @brief Halo width in cells that the scheme reads, see stag::Topology::Options::stencil_width.
    [[nodiscard]] virtual int stencil_width() const noexcept { return 1; }
};

/// @brief How the extrusion interior product reconstructs a form at the faces it sweeps.
enum class Reconstruction {
    Centered, ///< Average of the two neighbouring cells: bilinear, second order, non-dissipative.
    Upwind,   ///< The upwind cell: first order, the basic scheme of Mullen et al.
    WENO3,    ///< Third-order WENO from the upwind side (Jiang and Shu weights, \f$\epsilon \propto h^2\f$).
    WENO5     ///< Fifth-order WENO from the upwind side (Jiang and Shu weights, \f$\epsilon \propto h^2\f$).
};

/**
 * @brief How upwind-biased reconstructions choose the upwind side of a face.
 *
 * The upwind, WENO3 and WENO5 reconstructions at a face are
 * \f$\theta(u)\, \hat\alpha^- + (1 - \theta(u))\, \hat\alpha^+\f$, with
 * \f$\hat\alpha^\mp\f$ the reconstructions from the left and from the
 * right and \f$u\f$ the velocity component across the face. The centered
 * reconstruction does not use it.
 */
enum class UpwindSwitch {
    Sign,     ///< \f$\theta = 1\f$ for \f$u \ge 0\f$, 0 otherwise: the classical, discontinuous switch.
    Tanh,     ///< \f$\theta = \tfrac12 (1 + \tanh(u/\delta))\f$: smooth in \f$u\f$.
    Algebraic ///< \f$\theta = \tfrac12 (1 + u/\sqrt{u^2 + \delta^2})\f$: smooth, with algebraic tails.
};

/// @brief Construction options of an ExtrusionScheme.
struct ExtrusionOptions {
    Reconstruction reconstruction = Reconstruction::Centered; ///< Face reconstruction.
    /**
     * @brief Coefficient \f$c\f$ of \f$\epsilon_b = c\, \overline{(\Delta_b \rho)^2}\f$ in the
     *        WENO weights \f$d_r / (\epsilon + \beta_r)^2\f$.
     *
     * \f$\overline{(\Delta_b \rho)^2}\f$ is the mean over the domain of the
     * squared difference of neighbouring densities along the reconstruction
     * axis \f$b\f$, computed from the form at every application. For smooth
     * data it is of order \f$h^2\f$, which keeps the design order near
     * critical points (a fixed small \f$\epsilon\f$ drops WENO3 to second
     * order there); at a discontinuity it stays far below the jump squared,
     * so the weights still switch off the stencils that cross it. It does
     * not change when the form is scaled or shifted. Larger \f$c\f$ reaches
     * the design order on coarser grids and lets more oscillation through.
     */
    Real weno_epsilon = 1;
    /**
     * @brief Order of the centered interpolation of the velocity to the swept cells: 2, 4 or 6.
     *
     * Above 2, the average over each swept cell of the product of velocity
     * and density is also computed to fourth order. Near a non-periodic
     * boundary the interpolation falls back to lower orders.
     */
    int velocity_order = 2;
    /**
     * @brief The upwind switch of the upwind and WENO reconstructions.
     *
     * A smooth switch makes \f$i_X \alpha\f$ a smooth function of \f$X\f$
     * (useful when \f$X\f$ depends on the solution, or for Newton's method
     * on it) and blends the two one-sided reconstructions where
     * \f$|u| \lesssim \delta\f$, which is less dissipative there; both are
     * consistent, so the order is kept. The inflow and outflow sides of
     * non-periodic boundaries are still told apart by the sign of \f$u\f$.
     */
    UpwindSwitch upwind_switch = UpwindSwitch::Sign;
    /// @brief The width \f$\delta > 0\f$ of a smooth upwind switch, in units of velocity.
    Real switch_width = 0;
};

/**
 * @brief The extrusion interior product of Mullen, Memari, de Goes and Desbrun.
 *
 * In "Discrete Lie advection of differential forms" (Found. Comput. Math.,
 * 2011) the interior product of a \f$k\f$-form is defined through the
 * extrusion of a \f$(k-1)\f$-cell \f$\sigma\f$ along the flow of \f$X\f$:
 * \f$\int_\sigma i_X \alpha = \frac{d}{dt}\big|_{t=0} \int_{E_X(\sigma, t)} \alpha\f$.
 * On a structured grid the extrusion is split by dimension. For each axis
 * \f$b\f$ that \f$\sigma\f$ does not span, the \f$k\f$-cells \f$\sigma + b\f$
 * form a row of finite volumes with \f$\sigma\f$ as the face between two of
 * them, and
 * \f[
 *   (i_X \alpha)(\sigma) = \sum_{b \notin \sigma} (-1)^{m_b}\, |\sigma|\, u^b(\sigma)\, \hat\alpha_b(\sigma),
 * \f]
 * where \f$m_b\f$ is the position of \f$b\f$ among the axes of
 * \f$\sigma + b\f$, \f$u^b\f$ is the velocity component averaged to the
 * centre of \f$\sigma\f$, and \f$\hat\alpha_b\f$ is the density
 * \f$\alpha / |\sigma + b|\f$ reconstructed at \f$\sigma\f$. The reconstruction
 * is the only free choice: Reconstruction::Centered gives a bilinear,
 * second-order centered scheme; the upwind and WENO reconstructions give
 * the upwind finite-volume fluxes of the paper.
 *
 * On a non-periodic grid the cells beyond the boundary hold the exterior
 * values of the forms (Form::set_exterior_values(), zero unless set). The
 * upwind and WENO reconstructions read them on the upwind side of a face
 * only: they are inflow data. Stencils that would read beyond the boundary
 * on the downwind side fall back to what stays inside: the WENO5
 * substencils that do (linear weights renormalized), then WENO3's linear
 * extrapolation from the upwind side, then the upwind cell. The centered
 * reconstruction reads the cells on both sides of every face. The velocity
 * interpolation reads the exterior values of X on both sides; without them
 * it falls back to lower orders near the boundary.
 *
 * Works for straight and twisted forms of every degree \f$k \ge 1\f$ on
 * either grid mapping, scalar or bundle-valued, with \f$X\f$ given as a flux
 * (twisted \f$(n-1)\f$-form) or a straight vector-valued 0-form.
 */
class ExtrusionScheme final : public InteriorScheme {
public:
    /// @brief Construction options.
    using Options = ExtrusionOptions;

    /// @brief A scheme with @p options.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> create(Options options);

    /// @brief Shorthand for the centered reconstruction.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> centered(int velocity_order = 2);

    /// @brief Shorthand for the first-order upwind reconstruction.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> upwind(int velocity_order = 2);

    /// @brief Shorthand for a WENO reconstruction of order 3 or 5.
    [[nodiscard]] static std::shared_ptr<const ExtrusionScheme> weno(int order = 5, Real epsilon = 1,
                                                                     int velocity_order = 2);

    /// @brief The options in use.
    [[nodiscard]] const Options& options() const noexcept { return options_; }

    /**
     * @brief `extrusion-centered`, `extrusion-upwind`, `extrusion-weno3` or
     *        `extrusion-weno5`, with `-u4` or `-u6` appended for a velocity order above 2
     *        and `-tanh` or `-algebraic` for a smooth upwind switch.
     */
    [[nodiscard]] std::string name() const override;
    [[nodiscard]] bool supports(VectorRepresentation x, const FormType& form,
                                const GridMapping& mapping) const override;
    [[nodiscard]] bool is_bilinear() const noexcept override;
    [[nodiscard]] bool is_linear_in_form() const noexcept override;
    [[nodiscard]] int stencil_width() const noexcept override;

private:
    explicit ExtrusionScheme(Options options) : options_(options) {}
    Options options_;
};

class InteriorProductAdjoint;

/**
 * @brief The interior product \f$(X, \alpha) \mapsto i_X \alpha\f$, \f$\Lambda^k \to \Lambda^{k-1}\f$.
 *
 * Bilinear in the vector field \f$X\f$ (left argument) and the form
 * \f$\alpha\f$ (right argument). \f$X\f$ is a twisted \f$(n-1)\f$-form
 * (a flux) or a straight vector-valued 0-form, see representation_of().
 *
 * The scheme is a required argument with no default.
 */
class InteriorProduct final : public BilinearOperator {
public:
    /**
     * @brief Build \f$i_X\f$.
     * @param vector_space Space holding \f$X\f$: twisted scalar \f$(n-1)\f$-forms
     *                     or straight vector-valued 0-forms.
     * @param form_space   Space of \f$k\f$-forms, \f$k \ge 1\f$.
     * @param scheme       Discretization.
     * @throws TypeError if @p vector_space cannot hold a vector field, or the
     *         scheme does not support the types.
     */
    [[nodiscard]] static std::shared_ptr<const InteriorProduct>
    create(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme);

    /// @brief How the vector field is represented.
    [[nodiscard]] VectorRepresentation representation() const noexcept;

    /**
     * @brief The adjoint \f$(X, \beta) \mapsto i_X^\dagger \beta\f$.
     *
     * \f$\beta\f$ lives in `range()->dual_space()` and the result in
     * `right()->dual_space()`, with
     * \f$\langle i_X \alpha, \beta \rangle = \langle \alpha, i_X^\dagger \beta \rangle\f$
     * for all \f$X, \alpha, \beta\f$, to round-off.
     *
     * @throws TypeError if the scheme is not bilinear; use
     *         `linearization(X, alpha)->pairing_adjoint()` instead.
     */
    [[nodiscard]] std::shared_ptr<const InteriorProductAdjoint> adjoint() const;

    /**
     * @brief The operator \f$\alpha \mapsto i_X \alpha\f$, assembled from the stencil.
     *
     * Holds @p X by reference and reassembles its cached matrix when @p X
     * changes. With the upwind reconstruction the upwind side follows the
     * sign of @p X.
     * @throws TypeError if the scheme is not linear in the form
     *         (InteriorScheme::is_linear_in_form()), that is for WENO.
     */
    [[nodiscard]] OpPtr fix_left(const Form& X) const override;

    /// @brief The operator \f$X \mapsto i_X \alpha\f$. @throws TypeError if the scheme is not bilinear.
    [[nodiscard]] OpPtr fix_right(const Form& alpha) const override;

    /**
     * @brief The linear operator \f$\beta \mapsto i_X \beta\f$ with the
     *        reconstruction weights frozen at \f$(X, \alpha)\f$.
     *
     * Applied to \f$\alpha\f$ itself it gives exactly
     * `apply(X, alpha)`. For a scheme linear in the form (centered, upwind)
     * it equals fix_left(X) and ignores @p alpha. For WENO schemes it is the Picard
     * linearization used in implicit solvers, and its pairing_adjoint() is
     * the exact adjoint of that linearization. Holds both forms by
     * reference.
     */
    [[nodiscard]] OpPtr linearization(const Form& X, const Form& alpha) const;

    /// @brief The discretization in use.
    [[nodiscard]] const InteriorScheme& scheme() const noexcept;

    /// @brief True for bilinear schemes (centered): linear in \f$X\f$.
    [[nodiscard]] bool is_linear_in_left() const noexcept override;
    /// @brief True for schemes linear in the form (centered, upwind).
    [[nodiscard]] bool is_linear_in_right() const noexcept override;
    /// @brief The Picard linearization(a, b) (fix_left(a) for schemes linear in the form).
    [[nodiscard]] OpPtr approximate_jacobian_right(const Form& a, const Form& b) const override;
    /**
     * @brief The derivative in \f$X\f$ of \f$i_X \alpha\f$ at @p X with the upwind side
     *        and the WENO weights frozen at (@p X, @p alpha): fix_right(alpha) for
     *        bilinear schemes.
     *
     * For an upwind-biased reconstruction with a smooth upwind switch it
     * includes the derivative of the switch (except in the fourth-order
     * product term of velocity interpolation of order 4 or 6), so that for
     * the upwind reconstruction it is exact away from \f$X = 0\f$; for WENO it
     * leaves out the derivative of the weights. Holds both forms by
     * reference; an assembled matrix, rebuilt when either changes.
     */
    [[nodiscard]] OpPtr approximate_jacobian_left(const Form& X, const Form& alpha) const override;
    /// @brief True: every scheme has a Picard linearization in the form.
    [[nodiscard]] bool has_approximate_jacobian_right() const noexcept override { return true; }
    /// @brief True: every scheme has the frozen derivative in the velocity (approximate_jacobian_left()).
    [[nodiscard]] bool has_approximate_jacobian_left() const noexcept override { return true; }

    [[nodiscard]] const SpacePtr& left() const noexcept override;
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& X, const Form& alpha, Form& out) const override;
    [[nodiscard]] std::string name() const override;

private:
    InteriorProduct(SpacePtr vector_space, SpacePtr form_space, std::shared_ptr<const InteriorScheme> scheme);

    SpacePtr vector_space_;
    SpacePtr form_space_;
    SpacePtr range_;
    std::shared_ptr<const InteriorScheme> scheme_;
    VectorRepresentation representation_ = VectorRepresentation::Flux;
    std::shared_ptr<const detail::InteriorKernel> kernel_;

public:
    /// @cond INTERNAL
    // The structured-grid kernel (used by LieDerivative's boundary closure).
    [[nodiscard]] const std::shared_ptr<const detail::InteriorKernel>& kernel() const noexcept { return kernel_; }
    /// @endcond
};

/**
 * @brief The pairing adjoint \f$i_X^\dagger\f$ of an InteriorProduct.
 *
 * In the continuum the adjoint of \f$i_X\f$ under
 * \f$\int \alpha \wedge \beta\f$ is \f$(-1)^{k+1} i_X\f$ acting on the
 * complementary twisted forms. Discretely the two cannot be defined
 * independently and remain exactly adjoint, so this operator is defined as
 * the pairing adjoint of `InteriorProduct::fix_left(X)`, computed as
 * \f$S_V A^T S_W\f$ from the assembled matrix \f$A\f$ of
 * \f$\alpha \mapsto i_X \alpha\f$ and the sign patterns \f$S\f$ of the two
 * pairings. Exact adjointness is what makes discrete Lie derivatives and
 * Hamiltonian brackets conserve energy.
 *
 * Only constructed through InteriorProduct::adjoint().
 */
class InteriorProductAdjoint final : public BilinearOperator {
public:
    /// @brief The interior product this is the adjoint of.
    [[nodiscard]] const InteriorProduct& primal() const noexcept;

    [[nodiscard]] const SpacePtr& left() const noexcept override;
    [[nodiscard]] const SpacePtr& right() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& X, const Form& beta, Form& out) const override;

    /// @brief \f$\beta \mapsto i_X^\dagger \beta\f$; reuses its assembled matrix until @p X changes.
    [[nodiscard]] OpPtr fix_left(const Form& X) const override;

    [[nodiscard]] std::string name() const override;

private:
    friend class InteriorProduct;
    explicit InteriorProductAdjoint(std::shared_ptr<const InteriorProduct> primal);

    std::shared_ptr<const InteriorProduct> primal_;
    SpacePtr right_, range_;
};

} // namespace declib

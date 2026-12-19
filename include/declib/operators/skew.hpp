/**
 * @file skew.hpp
 * @brief The energy-conserving split form of the centered Lie derivative, with inflow boundaries.
 */
#pragma once

#include <memory>
#include <vector>
#include <string>

#include "declib/forms/form.hpp"
#include "declib/operators/interior_product.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/// @brief How SkewLieDerivative takes inflow data on non-periodic boundaries.
enum class SkewInflow {
    Sat,    ///< A simultaneous-approximation-term penalty toward the data.
    Strong, ///< The inflow unknowns are set to the data (SkewLieDerivative::impose_inflow()).
};

/**
 * @brief The skew-symmetric split form of the centered Lie derivative, conserving
 *        \f$\tfrac12 \langle \alpha, \star \alpha \rangle\f$ up to boundary terms.
 *
 * With \f$A\f$ the centered \f$L_X\f$ and \f$M\f$ the (diagonal) Hodge star,
 * the split form is
 * \f[
 *   S = \tfrac12 \left( A - M^{-1} A^\dagger M \right),
 * \f]
 * which is skew in the energy inner product, so
 * \f$\langle S\alpha, M\alpha \rangle = 0\f$. For a divergence-free
 * \f$X\f$ it is a consistent \f$L_X\f$ on scalar 0- and n-forms (and for any
 * degree when \f$X\f$ is a Killing field, like solid-body rotation).
 *
 * **Periodic grids.** apply() is \f$S\alpha\f$, for any degree.
 *
 * **Non-periodic grids.** Here \f$A\f$ is the centered \f$L_X\f$ with the
 * exterior values of \f$\alpha\f$ extrapolated linearly from inside (call it
 * \f$A_E\f$), which satisfies summation by parts:
 * \f$M A_E + A_E^T M = B\f$, nonzero only on the cells in the boundary,
 * and diagonal for a constant \f$X\f$. The boundary form kept is the
 * diagonal \f$B_{ii} = 2 M_{ii} (A_E)_{ii}\f$ on the cells in the boundary,
 * split by sign into outflow \f$B_\text{out} \ge 0\f$ and inflow
 * \f$B_\text{in} \le 0\f$. With inflow data \f$g\f$ taken from the exterior
 * values of \f$\alpha\f$ on the cells in the boundary (as set by
 * Form::set_exterior_values()):
 * - SkewInflow::Sat:
 *   \f$L\alpha = S\alpha + \tfrac12 M^{-1}\left(B_\text{out}\alpha + B_\text{in}(2g - \alpha)\right)\f$.
 *   The energy then changes at the rate
 *   \f$-\tfrac12 \alpha^T B_\text{out} \alpha - \tfrac12 g^T B_\text{in} g
 *   + \tfrac12 (\alpha - g)^T B_\text{in} (\alpha - g)\f$ (outflow loss,
 *   inflow of the data's energy, and a dissipative penalty), which
 *   boundary_energy_rate() returns.
 * - SkewInflow::Strong:
 *   \f$L\alpha = S\alpha + \tfrac12 M^{-1} B_\text{out}\alpha\f$ on every
 *   cell but the inflow ones, where it is zero: the caller sets those to the
 *   data with impose_inflow() (after every stage of an explicit method, or
 *   as identity rows of an implicit one).
 *
 * This is the classical SBP–SAT closure: for 0-forms the extrapolation
 * makes the boundary rows one-sided differences, first order locally,
 * which keeps second order globally. Only primal-hosted 0-forms (scalar or
 * trivial bundle) are supported on non-periodic grids: for cells that
 * extend along an axis the extrapolation is constant along it, zeroth
 * order locally, and a linear one makes \f$B\f$ indefinite.
 *
 * The operator is affine in \f$\alpha\f$ (the data enter through its
 * exterior values); jacobian() is its linear part, the same for every
 * \f$\alpha\f$. The boundary closure is assembled at creation by probing
 * the centered \f$L_X\f$, so @p X must not change afterwards (the split
 * form needs a steady \f$X\f$ anyway): build a new operator instead.
 */
class SkewLieDerivative final : public NonlinearOperator {
public:
    /**
     * @brief Build the split form on @p space.
     * @param X Vector field, as for LieDerivative. Held by reference; must
     *          not change afterwards.
     * @param space Scalar or trivial-bundle forms; on a grid with a
     *              non-periodic axis, primal-hosted 0-forms.
     * @param scheme A reconstruction linear in the form, normally
     *               ExtrusionScheme::centered().
     * @param inflow How inflow data are taken on non-periodic grids.
     * @throws TypeError for a scheme that is not linear in the form, a
     *         tangent, cotangent or custom bundle, a form the non-periodic
     *         closure does not support, or a topology stencil width too
     *         small for exterior values (see LieDerivative).
     */
    [[nodiscard]] static std::shared_ptr<const SkewLieDerivative> create(const Form& X, SpacePtr space,
                                                                         std::shared_ptr<const InteriorScheme> scheme,
                                                                         SkewInflow inflow = SkewInflow::Sat);

    [[nodiscard]] const SpacePtr& domain() const noexcept override;
    [[nodiscard]] const SpacePtr& range() const noexcept override;
    void apply(const Form& alpha, Form& y) const override;

    /// @brief The linear part (the same for every @p alpha, which is not held).
    [[nodiscard]] OpPtr jacobian(const Form& alpha) const override;

    /// @brief True: the operator is affine, its second derivative is zero.
    [[nodiscard]] bool has_second_derivative() const noexcept override { return true; }
    /// @brief DerivativeQuality::Exact at every order.
    [[nodiscard]] DerivativeQuality differentiability(int) const noexcept override { return DerivativeQuality::Exact; }
    /// @brief Zero.
    void apply_second_derivative(const Form& alpha, const Form& v1, const Form& v2, Form& y) const override;
    /// @brief Zero.
    void apply_second_derivative_transpose(const Form& alpha, const Form& v, const Form& w, Form& z) const override;

    /// @brief The linear part as an operator.
    [[nodiscard]] const OpPtr& linear() const noexcept { return linear_; }

    /// @brief The inflow treatment.
    [[nodiscard]] SkewInflow inflow() const noexcept { return inflow_; }

    /// @brief True if the grid has a non-periodic axis (and so a boundary closure).
    [[nodiscard]] bool bounded() const noexcept { return bounded_; }

    /**
     * @brief The diagonal boundary form \f$B\f$ as a form: \f$B_{ii}\f$ on the
     *        cells in the boundary (negative on inflow cells), zero elsewhere.
     */
    [[nodiscard]] const Form& boundary_form() const noexcept { return B_; }

    /// @brief 1 on the inflow cells (\f$B_{ii} < 0\f$), 0 elsewhere.
    [[nodiscard]] const Form& inflow_cells() const noexcept { return inflow_mask_; }

    /**
     * @brief Set the inflow cells of @p alpha to its inflow data (its exterior
     *        values there, or zero without exterior values).
     *
     * For SkewInflow::Strong; does nothing on a periodic grid.
     */
    void impose_inflow(Form& alpha) const;

    /**
     * @brief The boundary terms of \f$\frac{d}{dt} \tfrac12 \langle \alpha, M \alpha \rangle\f$
     *        under \f$\dot\alpha = -L\alpha\f$, with \f$M\f$ taken positive.
     *
     * For SkewInflow::Sat it is the whole rate (see above). For
     * SkewInflow::Strong it is
     * \f$-\tfrac12 \alpha^T B_\text{out} \alpha - \tfrac12 g^T B_\text{in} g\f$:
     * the outflow loss and the energy flux of the data. Zero on a periodic
     * grid.
     */
    [[nodiscard]] Real boundary_energy_rate(const Form& alpha) const;

    /// @brief True on a grid with a non-periodic axis: the transport reads the exterior values (inflow data) on its
    ///        inflow cells. A periodic grid has none.
    [[nodiscard]] bool reads_data() const noexcept override { return bounded_; }
    /// @brief True: with SkewInflow::Sat the Jacobian carries the forcing by the inflow data of its direction and
    ///        its transpose returns the exterior part of the covector (the data are linear inputs).
    [[nodiscard]] bool has_data_derivative() const noexcept override { return true; }

    /**
     * @brief The inflow data's part, linear in the exterior values: @p out = \f$c_i g_i\f$ on the inflow cells
     *        (zero elsewhere) from the exterior values \f$g\f$ of @p in; with @p transpose, the exterior values
     *        \f$c_i w_i\f$ on the inflow cells from the owned values of @p in (owned values of @p out zero).
     *
     * \f$c_i = 2 (A_E)_{ii}\f$ (the SAT forcing) with @p sat, else 1 (impose_inflow()).
     */
    void inflow_data(const Form& in, Form& out, bool transpose, bool sat) const;
    [[nodiscard]] std::string name() const override;

    /// @cond INTERNAL
    // On a periodic grid, the statements of S (its terms expanded, LinearOperator::lower()).
    [[nodiscard]] bool lower(ir::NodeBuilder& b) const override { return !bounded_ && linear_->lower(b); }
    /// @endcond

private:
    struct BoundaryCell {
        int local;  // index in the ghosted local vector
        Real d;     // (A_E)_ii
        Real m;     // |M_ii|
        bool in;    // inflow cell
    };

    SkewLieDerivative(const Form& X, SpacePtr space, std::shared_ptr<const InteriorScheme> scheme,
                      SkewInflow inflow);
    void build_closure(const Form& X, const std::shared_ptr<const InteriorScheme>& scheme, const OpPtr& A0,
                       OpPtr& K);

    SpacePtr space_;
    SkewInflow inflow_;
    bool bounded_ = false;
    OpPtr linear_;
    Form B_;
    Form inflow_mask_;
    std::vector<BoundaryCell> cells_; // owned cells in the boundary
};

} // namespace declib

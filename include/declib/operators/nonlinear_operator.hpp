/**
 * @file nonlinear_operator.hpp
 * @brief Nonlinear operators on forms, and scalar functionals.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <petscsnes.h>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

class SnesResidual;
class Expr;

/**
 * @brief A differentiable nonlinear map \f$F : V \to W\f$.
 *
 * Examples: potential vorticity \f$q = \star(du + f)/\star h\f$, or a Hodge
 * star whose coefficients depend on the solution.
 */
class NonlinearOperator : public std::enable_shared_from_this<NonlinearOperator> {
public:
    virtual ~NonlinearOperator() = default;

    /// @brief Space of inputs.
    [[nodiscard]] virtual const SpacePtr& domain() const noexcept = 0;

    /// @brief Space of outputs.
    [[nodiscard]] virtual const SpacePtr& range() const noexcept = 0;

    /// @brief \f$y = F(x)\f$.
    virtual void apply(const Form& x, Form& y) const = 0;

    /// @brief \f$F(x)\f$ as a new form of range().
    [[nodiscard]] Form operator()(const Form& x) const;

    /// @brief The expression node \f$F(x)\f$ (see Expr, ComposedOperator); Expr is declared with ComposedOperator.
    [[nodiscard]] Expr operator()(const Expr& x) const;

    /**
     * @brief The linearization \f$DF(x)\f$.
     *
     * Holds @p x by reference, so it follows later updates of @p x.
     */
    [[nodiscard]] virtual OpPtr jacobian(const Form& x) const = 0;

    /**
     * @brief True when jacobian() is the exact derivative \f$DF(x)\f$.
     *
     * False for operators whose jacobian() is an approximation, such as
     * the Picard linearization of a LieDerivative with a WENO
     * reconstruction. Solvers use it to choose between Newton's method with
     * the assembled Jacobian and a Jacobian-free method preconditioned with
     * it. The default is true.
     */
    [[nodiscard]] virtual bool has_exact_jacobian() const noexcept { return true; }

    /**
     * @brief A cheaper linearization at @p x, for preconditioning.
     *
     * Holds @p x by reference, like jacobian(). The default returns
     * jacobian(@p x). Its adjoints are those of the approximation, not of
     * \f$DF(x)\f$.
     */
    [[nodiscard]] virtual OpPtr approximate_jacobian(const Form& x) const;

    /**
     * @brief The Jacobian-vector product \f$y = DF(x)\, v\f$.
     *
     * The default applies jacobian(@p x); operators override it when the
     * product is cheaper than building the linearization.
     */
    virtual void apply_jacobian(const Form& x, const Form& v, Form& y) const;

    /**
     * @brief The vector-Jacobian product \f$z = DF(x)^T w\f$, the
     *        building block of reverse-mode differentiation.
     *
     * @p w is in range() and @p z in domain(). The default applies the
     * transpose of jacobian(@p x), which is matrix-free for every operator
     * of the library.
     */
    virtual void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const;

    /**
     * @brief Taylor remainders \f$|F(x + h v) - F(x) - h\, DF(x) v|_\infty\f$
     *        for \f$h = h_0 2^{-i}\f$, \f$i < n\f$, with apply_jacobian().
     *
     * They fall by about 4 per halving when the Jacobian is exact and by
     * about 2 for a first-order approximation; for debugging Jacobians.
     */
    [[nodiscard]] std::vector<Real> check_jacobian(const Form& x, const Form& v, Real h0 = 1e-2, int n = 6) const;

    /**
     * @brief Install the residual \f$R(x) = \sigma x + \tau F(x) - b\f$ and
     *        its assembled Jacobian \f$\sigma I + \tau DF(x)\f$ on @p snes.
     *
     * Starts with \f$\sigma = 0\f$, \f$\tau = 1\f$ (the residual
     * \f$F(x) - b\f$) and a copy of @p b. The returned handle changes
     * \f$b\f$, \f$\sigma\f$ and \f$\tau\f$ between solves, so one `SNES`
     * serves a sequence of related equations, such as the stage equations
     * \f$Y - h\,G(Y) = r\f$ of an implicit Runge–Kutta method
     * (\f$\sigma = 1\f$, \f$\tau = -h\f$, \f$b = r\f$, \f$F = G\f$). State
     * the operator holds by reference, such as the vector field of a
     * LieDerivative, can change between solves too, for example to the time
     * of the next stage.
     *
     * The `SNES` keeps the residual alive; the handle may be dropped.
     * Attaching again replaces the previous residual. `SNES` options that
     * act on the Jacobian, such as `-snes_mf_operator` (Jacobian-free
     * Newton–Krylov preconditioned with the assembled Jacobian) or
     * `-snes_lag_jacobian`, work as usual.
     *
     * @return The installed residual.
     * @throws TypeError if domain() and range() have different layouts, or
     *         @p b is not in range().
     */
    std::shared_ptr<SnesResidual> attach(SNES snes, const Form& b) const;

    /// @brief attach(snes, b) with \f$b = 0\f$.
    std::shared_ptr<SnesResidual> attach(SNES snes) const;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;
};

/// @brief Shared pointer to an immutable NonlinearOperator.
using NonlinearPtr = std::shared_ptr<const NonlinearOperator>;

/**
 * @brief The residual \f$R(x) = \sigma x + \tau F(x) - b\f$ that
 *        NonlinearOperator::attach() installs on a `SNES`.
 *
 * Holds the operator \f$F\f$ and its own copy of \f$b\f$. Changes made
 * through set_rhs(), rhs() and set_coefficients() are seen by the next
 * residual and Jacobian evaluation. A Jacobian that the `SNES` lags (for
 * example with `SNESSetLagJacobian()`) is not reassembled when the
 * coefficients change; ask for a new one with `SNESSetLagJacobian(snes, -2)`.
 *
 * @code
 * // Implicit midpoint for u' = -L(u): Y - (dt/2)(-L(Y)) = u, then u <- 2Y - u.
 * auto R = L->attach(snes);
 * R->set_coefficients(1, 0.5 * dt);
 * for (int n = 0; n < steps; ++n) {
 *     R->set_rhs(u);
 *     Form Y = u.copy();
 *     SNESSolve(snes, nullptr, Y.global_vec());
 *     u.scale(-1).axpy(2, Y);
 * }
 * @endcode
 */
class SnesResidual {
public:
    /// @cond INTERNAL
    SnesResidual(NonlinearPtr F, Form b);
    /// @endcond

    /// @brief The operator \f$F\f$.
    [[nodiscard]] const NonlinearOperator& op() const noexcept { return *F_; }

    /// @brief The right-hand side \f$b\f$, in the operator's range; may be changed in place.
    [[nodiscard]] Form& rhs() noexcept { return b_; }

    /// @brief The right-hand side \f$b\f$.
    [[nodiscard]] const Form& rhs() const noexcept { return b_; }

    /**
     * @brief Copy the values of @p b into rhs().
     * @throws TypeError unless @p b has the type of the operator's range.
     */
    void set_rhs(const Form& b);

    /**
     * @brief Set \f$\sigma\f$ (@p shift) and \f$\tau\f$ (@p scale).
     * @throws TypeError if @p shift is not zero and the operator's domain
     *         and range have different types (\f$\sigma x\f$ would not be in
     *         the range).
     */
    void set_coefficients(Scalar shift, Scalar scale);

    /// @brief \f$\sigma\f$, the coefficient of \f$x\f$.
    [[nodiscard]] Scalar shift() const noexcept { return shift_; }

    /// @brief \f$\tau\f$, the coefficient of \f$F(x)\f$.
    [[nodiscard]] Scalar scale() const noexcept { return scale_; }

    /// @brief \f$r = R(x)\f$, as the `SNES` evaluates it.
    void residual(const Form& x, Form& r) const;

    /// @brief \f$DR(x) = \sigma I + \tau DF(x)\f$; just \f$DF(x)\f$ when \f$\sigma = 0\f$, \f$\tau = 1\f$.
    [[nodiscard]] OpPtr jacobian(const Form& x) const;

private:
    NonlinearPtr F_;
    Form b_;
    Scalar shift_ = 0;
    Scalar scale_ = 1;
};

/**
 * @brief A differentiable scalar functional \f$\mathcal{F} : V \to \mathbb{R}\f$.
 *
 * Energies and Hamiltonians. The gradient is the variational derivative,
 * an element of the dual space \f$V^*\f$ defined through the metric-free
 * pairing:
 * \f$d\mathcal{F}(x)[\delta x] = \langle \delta x, \delta\mathcal{F}/\delta x \rangle\f$.
 * Keeping gradients in \f$V^*\f$ makes brackets built from \f$d\f$,
 * \f$\star\f$, \f$\wedge\f$, \f$i_X\f$ and \f$i_X^\dagger\f$ antisymmetric
 * by construction.
 */
class Functional : public std::enable_shared_from_this<Functional> {
public:
    virtual ~Functional() = default;

    /// @brief Space of arguments.
    [[nodiscard]] virtual const SpacePtr& domain() const noexcept = 0;

    /// @brief \f$\mathcal{F}(x)\f$, reduced over all ranks.
    [[nodiscard]] virtual Scalar value(const Form& x) const = 0;

    /// @brief \f$g = \delta\mathcal{F}/\delta x\f$, with @p g in `domain()->dual_space()`.
    virtual void gradient(const Form& x, Form& g) const = 0;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;
};

/// @brief Shared pointer to an immutable Functional.
using FunctionalPtr = std::shared_ptr<const Functional>;

} // namespace declib

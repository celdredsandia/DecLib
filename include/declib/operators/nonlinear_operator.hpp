/**
 * @file nonlinear_operator.hpp
 * @brief Nonlinear operators on forms, and scalar functionals.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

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

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;
};

/// @brief Shared pointer to an immutable NonlinearOperator.
using NonlinearPtr = std::shared_ptr<const NonlinearOperator>;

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

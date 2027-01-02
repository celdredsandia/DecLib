/**
 * @file composed_functional.hpp
 * @brief Scalar expressions of forms (ScalarExpr) and functionals built from them (ComposedFunctional).
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/hodge_star.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/// @cond INTERNAL
namespace detail {
struct ScalarNode;
}
/// @endcond

/**
 * @brief A scalar node of an expression graph: a number computed from
 *        operator expressions (Expr).
 *
 * The leaves of a scalar expression reduce forms to numbers:
 *
 * | Expression | Value |
 * |---|---|
 * | `pair(a, b)` | \f$\langle a, b \rangle\f$, the TopologicalPairing (\f$b\f$ in the dual space of \f$a\f$) |
 * | `quadratic(a, Aa)` | \f$\langle a, A a \rangle\f$ for a self-adjoint \f$A\f$: a pair() whose gradient applies \f$A\f$ once |
 * | `inner(a, b, scheme)` | \f$(a, b) = \langle a, \star b \rangle\f$, the InnerProduct of the Hodge star @p scheme |
 * | `integral(a)` | \f$\int_M a\f$ for an \f$n\f$-form, \f$\int_M a \star 1\f$ for a 0-form |
 * | `sum_of(a)`, `max_of(a)`, `min_of(a)` | sum, maximum, minimum of the coefficients of \f$a\f$ |
 *
 * Every leaf reads the cells of the domain only, as the TopologicalPairing
 * does. Inner nodes combine scalars: `+`, `-`, `*`, `/` between scalar
 * expressions and numbers, and the functions of namespace `scalar`
 * (scalar::exp(), scalar::log(), scalar::sqrt(), scalar::pow(), ...).
 * Using the same ScalarExpr or Expr twice shares its node.
 *
 * A ComposedFunctional evaluates a scalar expression and differentiates it
 * in reverse mode: the scalar sweep seeds a covector per leaf, and one
 * reverse sweep of the form graph pulls them back to the arguments.
 *
 * @code
 * auto u = Expr::argument(V1, "u");
 * auto E = 0.5 * inner(u, u) + 0.1 * scalar::pow(integral((*d1)(u)), 2);
 * auto F = ComposedFunctional::create(E, {u});
 * Scalar e = F->value(u0);
 * F->gradient(u0, g);   // g in V1->dual_space()
 * @endcode
 */
class ScalarExpr {
public:
    /// @brief The constant 0.
    ScalarExpr();

    /// @brief The constant @p c (converts implicitly, so numbers mix with scalar expressions).
    ScalarExpr(Scalar c); // NOLINT(google-explicit-constructor)

    /// @brief A description of the node, for error messages.
    [[nodiscard]] std::string name() const;

    /// @brief True when the expression reads no form.
    [[nodiscard]] bool is_constant() const noexcept;

    /// @cond INTERNAL
    explicit ScalarExpr(std::shared_ptr<const detail::ScalarNode> node) : node_(std::move(node)) {}
    [[nodiscard]] const std::shared_ptr<const detail::ScalarNode>& node() const noexcept { return node_; }
    /// @endcond

private:
    std::shared_ptr<const detail::ScalarNode> node_;
};

/**
 * @brief \f$\langle a, b \rangle\f$, the TopologicalPairing.
 * @throws TypeError unless @p b is in `a.space()->dual_space()`.
 */
[[nodiscard]] ScalarExpr pair(const Expr& a, const Expr& b);

/**
 * @brief \f$\langle a, A a \rangle\f$ for a linear, self-adjoint \f$A\f$:
 *        \f$\langle a, A b \rangle = \langle b, A a \rangle\f$, as for the
 *        mass matrix of a Hodge star.
 *
 * The value is that of `pair(a, Aa)`. The gradient in \f$a\f$ is
 * \f$2 A a\f$, which the value has computed already, where the sweep of
 * pair() forms \f$A a + A^\dagger a\f$ and so applies \f$A\f$ twice.
 *
 * @p Aa is an expression of @p a, linear in it. That it is linear and
 * self-adjoint is the caller's promise, which nothing here checks: without
 * it the gradient is wrong, by \f$A^\dagger a - A a\f$. self_adjoint_defect()
 * tests an operator, a Taylor test the functional. Derivatives through
 * @p Aa with respect to anything but @p a (a coefficient of \f$A\f$, say)
 * are not part of the gradient; take pair() when \f$A\f$ depends on an
 * argument.
 * @throws TypeError as pair().
 */
[[nodiscard]] ScalarExpr quadratic(const Expr& a, const Expr& Aa);

/**
 * @brief \f$(a, b) = \langle a, M b \rangle\f$, the InnerProduct with the
 *        mass matrix of the Hodge star @p scheme.
 * @throws TypeError unless @p a and @p b are in the same space.
 */
[[nodiscard]] ScalarExpr inner(const Expr& a, const Expr& b, const HodgeOptions& scheme = {});

/**
 * @brief The boundary pairing \f$\langle a, b \rangle_\partial\f$
 *        (BoundaryTopologicalPairing) as a scalar node.
 *
 * @p a and @p b are forms of a boundary space and of its dual boundary
 * space, or primal-hosted forms of the domain, which enter through their
 * trace (a Trace node). Natural boundary data of a dual-hosted form are
 * not values of the graph: pass them as a form of its boundary space.
 * Bilinear, with exact gradients.
 * @throws TypeError for a dual-hosted domain form, \f$n\f$-forms, or
 *         spaces that are not dual on the boundary.
 */
[[nodiscard]] ScalarExpr boundary_pair(const Expr& a, const Expr& b);

/**
 * @brief The boundary inner product \f$(a, b)_\partial\f$
 *        (BoundaryInnerProduct with @p scheme) as a scalar node.
 *
 * The arguments as for boundary_pair(), both in the same boundary space.
 * Bilinear, with exact gradients.
 * @throws TypeError as boundary_pair(), and if the spaces differ.
 */
[[nodiscard]] ScalarExpr boundary_inner(const Expr& a, const Expr& b, const HodgeOptions& scheme = {});

/**
 * @brief \f$\int_M a\f$: \f$\langle a, 1 \rangle\f$ for an \f$n\f$-form,
 *        \f$(a, 1) = \langle a, \star 1 \rangle\f$ for a 0-form with the
 *        Hodge star @p scheme (ignored for \f$n\f$-forms).
 * @throws TypeError for other degrees and for bundle-valued forms.
 */
[[nodiscard]] ScalarExpr integral(const Expr& a, const HodgeOptions& scheme = {});

/// @brief \f$\sum_\sigma a_\sigma\f$ over the coefficients of the domain's cells.
[[nodiscard]] ScalarExpr sum_of(const Expr& a);

/**
 * @brief \f$\max_\sigma a_\sigma\f$ over the coefficients of the domain's cells.
 *
 * Its gradient is the unit covector at the first coefficient (in the
 * global numbering) that attains the maximum: a subgradient.
 */
[[nodiscard]] ScalarExpr max_of(const Expr& a);

/// @brief \f$\min_\sigma a_\sigma\f$, with a subgradient as max_of().
[[nodiscard]] ScalarExpr min_of(const Expr& a);

/// @brief \f$x + y\f$.
[[nodiscard]] ScalarExpr operator+(const ScalarExpr& x, const ScalarExpr& y);
/// @brief \f$x - y\f$.
[[nodiscard]] ScalarExpr operator-(const ScalarExpr& x, const ScalarExpr& y);
/// @brief \f$-x\f$.
[[nodiscard]] ScalarExpr operator-(const ScalarExpr& x);
/// @brief \f$x y\f$.
[[nodiscard]] ScalarExpr operator*(const ScalarExpr& x, const ScalarExpr& y);
/// @brief \f$x / y\f$.
[[nodiscard]] ScalarExpr operator/(const ScalarExpr& x, const ScalarExpr& y);
/// @brief \f$x + c\f$.
[[nodiscard]] ScalarExpr operator+(const ScalarExpr& x, Scalar c);
/// @brief \f$c + x\f$.
[[nodiscard]] ScalarExpr operator+(Scalar c, const ScalarExpr& x);
/// @brief \f$x - c\f$.
[[nodiscard]] ScalarExpr operator-(const ScalarExpr& x, Scalar c);
/// @brief \f$c - x\f$.
[[nodiscard]] ScalarExpr operator-(Scalar c, const ScalarExpr& x);
/// @brief \f$c x\f$.
[[nodiscard]] ScalarExpr operator*(Scalar c, const ScalarExpr& x);
/// @brief \f$x c\f$.
[[nodiscard]] ScalarExpr operator*(const ScalarExpr& x, Scalar c);
/// @brief \f$x / c\f$.
[[nodiscard]] ScalarExpr operator/(const ScalarExpr& x, Scalar c);
/// @brief \f$c / x\f$.
[[nodiscard]] ScalarExpr operator/(Scalar c, const ScalarExpr& x);

/**
 * @brief The form \f$s\, x\f$: a scalar expression scaling an operator expression.
 *
 * A node of the form graph whose inputs are the forms the leaves of @p s
 * read and @p x. Its derivatives are exact: \f$s\f$ times the identity in
 * \f$x\f$, and the rank-one operators \f$\delta y \mapsto (c \cdot \delta y)\, x\f$
 * in the leaves' forms, with \f$c\f$ the coefficient covector of
 * \f$s\f$. A constant @p s gives a linear combination node.
 */
[[nodiscard]] Expr operator*(const ScalarExpr& s, const Expr& x);
/// @brief \f$s\, x\f$.
[[nodiscard]] Expr operator*(const Expr& x, const ScalarExpr& s);

/// @brief Functions of scalar expressions.
namespace scalar {
[[nodiscard]] ScalarExpr exp(const ScalarExpr& x);                 ///< \f$e^x\f$.
[[nodiscard]] ScalarExpr log(const ScalarExpr& x);                 ///< \f$\log x\f$.
[[nodiscard]] ScalarExpr sqrt(const ScalarExpr& x);                ///< \f$\sqrt x\f$.
[[nodiscard]] ScalarExpr abs(const ScalarExpr& x);                 ///< \f$|x|\f$ (subgradient 0 at 0).
[[nodiscard]] ScalarExpr pow(const ScalarExpr& x, Real p);         ///< \f$x^p\f$.
[[nodiscard]] ScalarExpr tanh(const ScalarExpr& x);                ///< \f$\tanh x\f$.
[[nodiscard]] ScalarExpr max(const ScalarExpr& x, const ScalarExpr& y); ///< \f$\max(x, y)\f$ (gradient of the larger; of @p x on a tie).
[[nodiscard]] ScalarExpr min(const ScalarExpr& x, const ScalarExpr& y); ///< \f$\min(x, y)\f$ (gradient of the smaller; of @p x on a tie).
} // namespace scalar

class ComposedFunctional;

/// @brief Shared pointer to an immutable ComposedFunctional.
using ComposedFunctionalPtr = std::shared_ptr<const ComposedFunctional>;

/**
 * @brief A functional \f$\mathcal{F}(x_0, x_1, \dots)\f$ built from a
 *        scalar expression (ScalarExpr) of operator expressions.
 *
 * The forms its leaves read are the outputs of one ComposedOperator over
 * the arguments, so the value costs one evaluation of the form graph, and
 * the gradient one evaluation and one reverse sweep (reverse mode, the
 * cost of a few evaluations whatever the number of unknowns).
 *
 * **Gradients.** With \f$c_j = \partial\mathcal{F} / \partial x_j\f$ the
 * coefficient covector of argument \f$j\f$, so that
 * \f$d\mathcal{F}[v] = \sum_j \sum_\sigma (c_j)_\sigma (v_j)_\sigma\f$
 * (covector()), the gradient is the dual form \f$g_j\f$ with
 * \f$d\mathcal{F}[v] = \sum_j \langle v_j, g_j \rangle\f$, in
 * `domain(j)->dual_space()` (gradient(), as Functional::gradient()):
 * \f$g_j = s \circ c_j\f$ with the signs of the TopologicalPairing. The
 * Riesz representative in the \f$L^2\f$ inner product is
 * \f$M^{-1} g_j\f$.
 *
 * The Linearization kind is that of ComposedOperator::jacobian(): Exact
 * by default (TypeError names a node without an exact derivative),
 * Approximate for the nodes' own rules (Expr::linearized()), which gives
 * the gradient of a frozen or Picard-linearized functional.
 *
 * Parameters are read by reference. A functional keeps intermediate forms
 * per object, so it must not be evaluated from two threads at once.
 */
class ComposedFunctional : public Functional {
public:
    /**
     * @brief Build \f$(x_0, x_1, \dots) \mapsto\f$ @p expression.
     *
     * @param expression The scalar expression.
     * @param arguments  The arguments, in order, as ComposedOperator::create():
     *                   each an Expr::argument() listed once, every argument
     *                   the expression depends on listed.
     * @param name       Name used in error messages.
     * @param options    How the graph of forms under the scalar nodes, and
     *                   the graphs of the Hessian actions, evaluate
     *                   (ComposedOperator::create()). With
     *                   Evaluation::Compiled and an exact or active-branch
     *                   rule, gradients pull back through the compiled
     *                   adjoint operator and Hessian actions run generated
     *                   kernels where the nodes lower.
     * @throws TypeError for an unlisted, repeated or non-argument entry, or no arguments.
     */
    [[nodiscard]] static ComposedFunctionalPtr create(const ScalarExpr& expression, std::vector<Expr> arguments,
                                                      std::string name = "functional", ComposedOptions options = {});

    ~ComposedFunctional() override;
    ComposedFunctional(const ComposedFunctional&) = delete;
    ComposedFunctional& operator=(const ComposedFunctional&) = delete;

    /// @brief Number of arguments.
    [[nodiscard]] int num_arguments() const noexcept;

    /// @brief Space of the argument for one argument; null otherwise (see domains()).
    [[nodiscard]] const SpacePtr& domain() const noexcept override;

    /// @brief Space of argument @p j.
    [[nodiscard]] const SpacePtr& domain(int j) const;

    /// @brief The product of the argument spaces.
    [[nodiscard]] const MultiSpacePtr& domains() const noexcept;

    /// @brief \f$\mathcal{F}(x)\f$ for a one-argument functional.
    [[nodiscard]] Scalar value(const Form& x) const override;

    /// @brief \f$\mathcal{F}(x_0, x_1, \dots)\f$; @p x holds one form per argument.
    [[nodiscard]] Scalar value(const std::vector<const Form*>& x) const;

    /// @brief \f$\mathcal{F}(x)\f$ with @p x in domains().
    [[nodiscard]] Scalar value(const MultiForm& x) const;

    /// @brief The gradient \f$g\f$ in `domain()->dual_space()`, for a one-argument functional.
    void gradient(const Form& x, Form& g) const override;

    /// @brief The gradients \f$g_j\f$ in `domain(j)->dual_space()` (null entries are skipped).
    void gradient(const std::vector<const Form*>& x, const std::vector<Form*>& g,
                  Linearization kind = Linearization::Exact) const;

    /// @brief The gradients, @p g in `domains()->dual_space()`.
    void gradient(const MultiForm& x, MultiForm& g, Linearization kind = Linearization::Exact) const;

    /**
     * @brief The value, and the gradients into @p g (null entries are
     *        skipped), with one evaluation of the graph.
     */
    Scalar value_and_gradient(const std::vector<const Form*>& x, const std::vector<Form*>& g,
                              Linearization kind = Linearization::Exact) const;

    /// @brief value_and_gradient() on multi-forms.
    Scalar value_and_gradient(const MultiForm& x, MultiForm& g, Linearization kind = Linearization::Exact) const;

    /**
     * @brief The coefficient covectors \f$c_j = \partial\mathcal{F} / \partial x_j\f$
     *        in `domain(j)` (null entries are skipped), and the value.
     *
     * \f$d\mathcal{F}[v] = \sum_j c_j \cdot v_j\f$, the Euclidean dot
     * product of coefficient vectors: the form of the gradient that
     * optimizers acting on coefficients use.
     */
    Scalar covector(const std::vector<const Form*>& x, const std::vector<Form*>& c,
                    Linearization kind = Linearization::Exact) const;

    /**
     * @brief The Hessian actions \f$h_j = \sum_l D_l\, g_j(x)[v_l]\f$, the
     *        derivatives of the gradients along @p v, as dual forms in
     *        `domain(j)->dual_space()` (null entries are skipped):
     *        \f$\sum_j \langle u_j, h_j \rangle = D^2\mathcal{F}(x)[v, u]\f$.
     *
     * The tangent of gradient_expression() (one evaluation of a graph of
     * about twice the size of the gradient's), built once per kind and kept.
     * Exact where every node on the way has an exact second derivative
     * (derivative_quality() of order 2).
     * @throws TypeError as tangent() for @p kind.
     */
    void hessian_action(const std::vector<const Form*>& x, const std::vector<const Form*>& v,
                        const std::vector<Form*>& h, Linearization kind = Linearization::Exact) const;

    /// @brief hessian_action() on multi-forms: @p x, @p v in domains(), @p h in `domains()->dual_space()`.
    void hessian_action(const MultiForm& x, const MultiForm& v, MultiForm& h,
                        Linearization kind = Linearization::Exact) const;

    /// @brief hessian_action() of a one-argument functional (Functional::hessian_action()).
    void hessian_action(const Form& x, const Form& v, Form& h) const override;

    /**
     * @brief The Hessian actions as coefficient covectors,
     *        \f$c_j = \sum_l \partial^2\mathcal{F} / \partial x_j \partial x_l\, v_l\f$
     *        in `domain(j)` (null entries are skipped): the derivatives of
     *        covector() along @p v, so that \f$\sum_j c_j \cdot u_j = D^2\mathcal{F}(x)[v, u]\f$.
     *
     * The tangent of covector_expression(), built once per kind and kept: the
     * Hessian-vector product that optimizers acting on coefficients use.
     * @throws TypeError as tangent() for @p kind.
     */
    void hessian_covector(const std::vector<const Form*>& x, const std::vector<const Form*>& v,
                          const std::vector<Form*>& c, Linearization kind = Linearization::Exact) const;

    /// @brief True when every node that depends on an argument has an exact derivative.
    [[nodiscard]] bool has_exact_gradient() const noexcept;

    /**
     * @brief The quality of the derivatives of order @p order: the gradient for order 1, the Hessian for 2.
     *
     * Order 1 is ComposedOperator::derivative_quality() of forms(), and DerivativeQuality::Piecewise at best
     * with max_of(), min_of(), max(), min() or abs() of scalars (the gradient of the branch they take). Order
     * \f$k > 1\f$ is the weaker of order 1 and order \f$k - 1\f$ of the covector expressions
     * (covector_expression()), as derivative_quality() of graphs.
     */
    [[nodiscard]] DerivativeQuality derivative_quality(int order = 1) const;

    /**
     * @brief The coefficient covector \f$c_j\f$ as an expression of the
     *        arguments, in `domain(j)`.
     *
     * The reverse sweep as a graph (adjoint()): the scalar adjoints are
     * scalar expressions, each leaf's covector a form expression scaled by
     * one, and the form graph's transpose is built node by node. Put it in
     * another graph, or differentiate it again: the Jacobian of the
     * gradient is the Hessian, exact where every node on the way has an
     * exact second derivative (see tangent()).
     */
    [[nodiscard]] Expr covector_expression(int j, Linearization kind = Linearization::Exact) const;

    /// @brief The gradient \f$g_j = s \circ c_j\f$ as an expression, in `domain(j)->dual_space()`.
    [[nodiscard]] Expr gradient_expression(int j, Linearization kind = Linearization::Exact) const;

    /// @brief The arguments, as given to create().
    [[nodiscard]] const std::vector<Expr>& arguments() const noexcept;

    /// @brief The ComposedOperator whose outputs are the forms the leaves read (null when there are none).
    [[nodiscard]] const ComposedPtr& forms() const noexcept;

    /**
     * @brief Taylor remainders
     *        \f$|\mathcal{F}(x + h v) - \mathcal{F}(x) - h \sum_j \langle v_j, g_j \rangle|\f$
     *        for \f$h = h_0 2^{-i}\f$, \f$i < n\f$.
     *
     * They fall by about 4 per halving for an exact gradient.
     */
    [[nodiscard]] std::vector<Real> check_gradient(const MultiForm& x, const MultiForm& v, Real h0 = 1e-2,
                                                   int n = 6) const;

    /// @brief check_gradient() for a one-argument functional.
    [[nodiscard]] std::vector<Real> check_gradient(const Form& x, const Form& v, Real h0 = 1e-2, int n = 6) const;

    /// @brief Name used in error messages.
    [[nodiscard]] std::string name() const override;

    /// @cond INTERNAL
    struct Impl;
    /// @endcond

private:
    explicit ComposedFunctional(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace declib

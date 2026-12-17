/**
 * @file nonlinear_operator.hpp
 * @brief Nonlinear operators on forms, and scalar functionals.
 */
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/derivative_quality.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/multi_operator.hpp"

namespace declib {

class Expr;
class ComposedOperator;

/// @cond INTERNAL
namespace ir {
class NodeBuilder;
} // namespace ir
/// @endcond

/**
 * @brief How a nonlinear map is linearized.
 *
 * See ComposedOperator::jacobian(), tangent(), adjoint() and
 * NonlinearOperator::approximate_jacobian(). As a kind of Jacobian,
 * Exact and Piecewise apply to every node of a graph (a node that has no
 * such derivative throws TypeError) and Approximate lets each node use
 * its own rule (Expr::linearized()); as the rule of one node, each value
 * names the derivative that node uses.
 */
enum class Linearization {
    Exact,       ///< The true derivative.
    Approximate, ///< The operator's cheaper linearization (NonlinearOperator::approximate_jacobian(), BilinearOperator::approximate_jacobian_left() and approximate_jacobian_right()).
    Frozen,      ///< The derivative of the node is dropped: its inputs are treated as constants.
    /**
     * The true derivative where the operator has one, else the derivative
     * of its active branch (NonlinearOperator::piecewise_jacobian(),
     * BilinearOperator::piecewise_jacobian_left() and
     * piecewise_jacobian_right(), NaryOperator::piecewise_derivative()):
     * for upwind switches, TENO cutoffs, limiters and the other rules that
     * are smooth only between switching points (DerivativeQuality::Piecewise).
     */
    Piecewise
};

/// @brief The name of @p kind: `exact`, `approximate`, `frozen` or `piecewise`.
[[nodiscard]] const char* to_string(Linearization kind) noexcept;

/// @brief The structure of a map: found by analysing the graph of a composed operator, declared by other operators.
enum class Structure {
    Constant,  ///< Does not depend on any argument.
    Linear,    ///< Linear in its arguments, with no constant part.
    Affine,    ///< Linear plus a part that depends on no argument.
    Bilinear,  ///< Two arguments, linear in each, every term depending on both.
    Nonlinear  ///< Anything else.
};

/**
 * @brief A differentiable nonlinear map \f$F : V \to W\f$ between forms,
 *        or \f$F : V_0 \times \dots \times V_{m-1} \to W_0 \times \dots
 *        \times W_{k-1}\f$ between multi-forms.
 *
 * Examples: potential vorticity \f$q = \star(du + f)/\star h\f$, a Hodge
 * star whose coefficients depend on the solution, the tendency of a model
 * on its whole state, the stacked stage equations of an implicit
 * Runge–Kutta method.
 *
 * Every operator takes both kinds of argument, as LinearProblem and
 * NonlinearProblem do: an operator on forms is the one-component case of
 * the multi-form interface (domains(), ranges(), apply(), jacobian() and
 * approximate_jacobian() on MultiForm%s), and an operator on multi-forms
 * with one component takes forms. A subclass overrides one of the two
 * sets:
 *
 * - on forms: domain(), range(), apply(const Form&, Form&) and
 *   jacobian(const Form&) (with approximate_jacobian(const Form&) when it
 *   has a cheaper one); the multi-form methods wrap them;
 * - on multi-forms: domains(), ranges(), apply(const MultiForm&, MultiForm&)
 *   and jacobian(const MultiForm&) (and approximate_jacobian(const MultiForm&)).
 *   The form methods then act on views of one-component multi-forms, which
 *   carry no boundary data; override them too where that matters.
 *
 * from_functions() builds an operator from functions, without a subclass,
 * with optional linearizations: one without an exact Jacobian
 * (has_exact_jacobian() false) is solved by Jacobian-free Newton–Krylov,
 * preconditioned with its approximate linearization when it has one
 * (has_approximate_jacobian()). A linear or affine map declares it with
 * structure(), so that LinearProblem takes it.
 */
class NonlinearOperator : public std::enable_shared_from_this<NonlinearOperator> {
public:
    virtual ~NonlinearOperator() = default;

    /// @brief Space of inputs; for an operator on multi-forms, the one component of domains() (null for several).
    [[nodiscard]] virtual const SpacePtr& domain() const;

    /// @brief Space of outputs; for an operator on multi-forms, the one component of ranges() (null for several).
    [[nodiscard]] virtual const SpacePtr& range() const;

    /// @brief Space of inputs as a multi-form space; for an operator on forms, the product of domain() alone.
    [[nodiscard]] virtual const MultiSpacePtr& domains() const;

    /// @brief Space of outputs as a multi-form space; for an operator on forms, the product of range() alone.
    [[nodiscard]] virtual const MultiSpacePtr& ranges() const;

    /**
     * @brief \f$y = F(x)\f$.
     * @throws TypeError for an operator on several forms.
     */
    virtual void apply(const Form& x, Form& y) const;

    /// @brief \f$y = F(x)\f$ on multi-forms of domains() and ranges(); @p y must not share memory with @p x.
    virtual void apply(const MultiForm& x, MultiForm& y) const;

    /// @brief \f$F(x)\f$ as a new form of range().
    [[nodiscard]] Form operator()(const Form& x) const;

    /// @brief \f$F(x)\f$ as a new multi-form of ranges().
    [[nodiscard]] MultiForm operator()(const MultiForm& x) const;

    /// @brief The expression node \f$F(x)\f$ (see Expr, ComposedOperator); Expr is declared with ComposedOperator.
    [[nodiscard]] Expr operator()(const Expr& x) const;

    /**
     * @brief The linearization \f$DF(x)\f$.
     *
     * Holds @p x by reference, so it follows later updates of @p x.
     * @throws TypeError for an operator without one (has_exact_jacobian()
     *         false and no approximate linearization) or on several forms.
     */
    [[nodiscard]] virtual OpPtr jacobian(const Form& x) const;

    /**
     * @brief The linearization \f$DF(x)\f$ as a block operator, holding @p x by reference.
     * @throws TypeError when the operator has none.
     */
    [[nodiscard]] virtual MultiOpPtr jacobian(const MultiForm& x) const;

    /**
     * @brief True when jacobian() is the exact derivative \f$DF(x)\f$.
     *
     * False for operators whose jacobian() is an approximation, such as
     * the Picard linearization of a LieDerivative with a WENO
     * reconstruction, and for operators from from_functions() without an
     * exact Jacobian. Solvers use it to choose between Newton's method with
     * the assembled Jacobian and a Jacobian-free method preconditioned with
     * the approximate one. The default is true.
     */
    [[nodiscard]] virtual bool has_exact_jacobian() const noexcept { return true; }

    /**
     * @brief True when approximate_jacobian() is available. The default is
     *        true; false for operators from from_functions() without any
     *        linearization, which solvers treat by Jacobian-free
     *        Newton–Krylov with no preconditioner matrix.
     */
    [[nodiscard]] virtual bool has_approximate_jacobian() const noexcept { return true; }

    /**
     * @brief A cheaper linearization at @p x, for preconditioning.
     *
     * Holds @p x by reference, like jacobian(). The default returns
     * jacobian(@p x). Its adjoints are those of the approximation, not of
     * \f$DF(x)\f$.
     */
    [[nodiscard]] virtual OpPtr approximate_jacobian(const Form& x) const;

    /// @brief The cheaper linearization as a block operator; the default wraps the form version.
    [[nodiscard]] virtual MultiOpPtr approximate_jacobian(const MultiForm& x) const;

    /**
     * @brief True when piecewise_jacobian() is available: the exact
     *        derivative, or the derivative of the active branch for an
     *        operator that is smooth only between switching points.
     *
     * The default is has_exact_jacobian(). Operators whose jacobian() is a
     * Picard linearization but which can give the derivative of the active
     * branch (a LieDerivative with a sharp TENO cutoff or a limiter) override it.
     */
    [[nodiscard]] virtual bool has_piecewise_jacobian() const noexcept { return has_exact_jacobian(); }

    /**
     * @brief True when jacobian() (or piecewise_jacobian()) couples every degree of freedom (a
     *        dependence on a domain-wide quantity, such as the domain-mean
     *        epsilon of the WENO weights), so that it is dense once
     *        assembled. The default is false.
     *
     * A ComposedOperator then keeps approximate_jacobian() for this operator
     * in Linearization::Approximate, and NonlinearProblem resolves
     * JacobianMode::Auto to JacobianMode::ExactMatrixFree instead of
     * assembling the exact Jacobian.
     */
    [[nodiscard]] virtual bool has_dense_jacobian() const noexcept { return false; }

    /**
     * @brief The exact Jacobian where there is one, else the derivative of
     *        the active branch at @p x (Linearization::Piecewise).
     *
     * Holds @p x by reference, like jacobian(). The default returns
     * jacobian(@p x) when has_exact_jacobian().
     * @throws TypeError when has_piecewise_jacobian() is false.
     */
    [[nodiscard]] virtual OpPtr piecewise_jacobian(const Form& x) const;

    /// @brief piecewise_jacobian() as a block operator; the default wraps the form version.
    [[nodiscard]] virtual MultiOpPtr piecewise_jacobian(const MultiForm& x) const;

    /**
     * @brief The quality of the derivative of order @p order.
     *
     * Order 0 is the operator itself (DerivativeQuality::Exact). The
     * default gives quality_of(has_exact_jacobian(), has_piecewise_jacobian(),
     * has_approximate_jacobian()) for order 1. Order 2 is
     * DerivativeQuality::Exact when structure() declares a linear or affine
     * map; with has_second_derivative() it is DerivativeQuality::Exact when
     * order 1 is, DerivativeQuality::Piecewise otherwise (the second
     * derivative of the active branch); DerivativeQuality::None without
     * one. Higher orders: DerivativeQuality::Exact for a linear or affine
     * map, DerivativeQuality::None otherwise. PointwiseMap reports the
     * kinks of \f$|x|\f$ and the derivatives of its built-in functions;
     * operators made of a graph report the graph's
     * ComposedOperator::derivative_quality().
     */
    [[nodiscard]] virtual DerivativeQuality differentiability(int order = 1) const noexcept;

    /**
     * @brief True when apply_second_derivative() and
     *        apply_second_derivative_transpose() are available.
     *
     * The default is true for a map whose structure() is linear, affine or
     * constant (its second derivative is zero) and false otherwise.
     * Operators override it with the two methods; the second derivative is
     * that of jacobian() where it is exact and of piecewise_jacobian()
     * otherwise, so the second-derivative nodes of tangent() and adjoint()
     * through the operator are differentiable once more.
     */
    [[nodiscard]] virtual bool has_second_derivative() const noexcept;

    /// @brief Whether apply() reads the data of its argument (natural boundary data, exterior values). Default: false.
    [[nodiscard]] virtual bool reads_data() const noexcept { return false; }

    /// @brief Whether apply() writes data of its result. Default: false.
    [[nodiscard]] virtual bool writes_data() const noexcept { return false; }

    /**
     * @brief Whether the Jacobians and their transposes carry the data parts:
     *        a direction's data enter the action and the transpose returns
     *        the data part of the covector (see LinearOperator), so that
     *        tangent() and adjoint() can differentiate in data that the
     *        graph puts on the argument (with_boundary_values(),
     *        with_exterior_values()). Default: true when the operator
     *        neither reads nor writes data; tangent() and adjoint() throw
     *        TypeError naming it otherwise.
     */
    [[nodiscard]] virtual bool has_data_derivative() const noexcept { return !reads_data() && !writes_data(); }

    /**
     * @brief The second derivative \f$y = D^2 F(x)[v_1, v_2]\f$, symmetric in
     *        \f$v_1\f$ and \f$v_2\f$.
     *
     * The derivative of \f$x \mapsto DF(x)\, v_1\f$ along \f$v_2\f$, with
     * @p x, @p v1 and @p v2 in domain() and @p y in range(). The default
     * writes zero for a linear or affine map and calls the multi-form
     * version otherwise; an operator overrides the form or the multi-form
     * version, as for apply().
     * @throws TypeError when has_second_derivative() is false.
     */
    virtual void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const;

    /// @brief \f$y = D^2 F(x)[v_1, v_2]\f$ on multi-forms; the default wraps the form version.
    virtual void apply_second_derivative(const MultiForm& x, const MultiForm& v1, const MultiForm& v2,
                                         MultiForm& y) const;

    /**
     * @brief The second-order adjoint product \f$z = (D^2 F(x)[v])^T w\f$.
     *
     * The derivative of \f$x \mapsto DF(x)^T w\f$ along @p v: the
     * vector-Hessian-vector product, with
     * \f$\langle z, u \rangle = \langle w, D^2 F(x)[v, u] \rangle\f$ for
     * every @p u (Euclidean products of coefficient vectors). @p x, @p v and
     * @p z are in domain(), @p w in range(). Defaults as
     * apply_second_derivative().
     * @throws TypeError when has_second_derivative() is false.
     */
    virtual void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const;

    /// @brief \f$z = (D^2 F(x)[v])^T w\f$ on multi-forms; the default wraps the form version.
    virtual void apply_second_derivative_transpose(const MultiForm& x, const MultiForm& v, const MultiForm& w,
                                                   MultiForm& z) const;

    /**
     * @brief The structure of \f$F\f$ as its author declares it:
     *        Structure::Linear or Structure::Affine lets LinearProblem take
     *        it. The default is Structure::Nonlinear.
     */
    [[nodiscard]] virtual Structure structure() const noexcept { return Structure::Nonlinear; }

    /**
     * @brief The Jacobian-vector product \f$y = DF(x)\, v\f$.
     *
     * The default applies jacobian(@p x); operators override it when the
     * product is cheaper than building the linearization.
     */
    virtual void apply_jacobian(const Form& x, const Form& v, Form& y) const;

    /// @brief \f$y = DF(x)\, v\f$ on multi-forms.
    virtual void apply_jacobian(const MultiForm& x, const MultiForm& v, MultiForm& y) const;

    /**
     * @brief The vector-Jacobian product \f$z = DF(x)^T w\f$, the
     *        building block of reverse-mode differentiation.
     *
     * @p w is in range() and @p z in domain(). The default applies the
     * transpose of jacobian(@p x), which is matrix-free for every operator
     * of the library.
     */
    virtual void apply_jacobian_transpose(const Form& x, const Form& w, Form& z) const;

    /// @brief \f$z = DF(x)^T w\f$ on multi-forms (algebraic transpose).
    virtual void apply_jacobian_transpose(const MultiForm& x, const MultiForm& w, MultiForm& z) const;

    /**
     * @brief Taylor remainders \f$|F(x + h v) - F(x) - h\, DF(x) v|_\infty\f$
     *        for \f$h = h_0 2^{-i}\f$, \f$i < n\f$, with apply_jacobian().
     *
     * They fall by about 4 per halving when the Jacobian is exact and by
     * about 2 for a first-order approximation; for debugging Jacobians.
     */
    [[nodiscard]] std::vector<Real> check_jacobian(const Form& x, const Form& v, Real h0 = 1e-2, int n = 6) const;

    /**
     * @brief Taylor remainders on multi-forms, with jacobian() for
     *        Linearization::Exact, piecewise_jacobian() for
     *        Linearization::Piecewise and approximate_jacobian() otherwise.
     */
    [[nodiscard]] std::vector<Real> check_jacobian(const MultiForm& x, const MultiForm& v, Real h0 = 1e-2, int n = 6,
                                                   Linearization kind = Linearization::Exact) const;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;

    /// @cond INTERNAL
    // Writes the statements of this operator for the stencil representation
    // (src/ir/builder.hpp) into b; false when the operator has none and stays
    // an opaque call.
    [[nodiscard]] virtual bool lower(ir::NodeBuilder& b) const
    {
        (void)b;
        return false;
    }
    /// @endcond

    /// @brief The action on forms, as from_functions() takes it.
    using FormFunction = std::function<void(const Form& x, Form& y)>;
    /// @brief A linearization on forms at a point (held by reference), as from_functions() takes it.
    using FormJacobian = std::function<OpPtr(const Form& x)>;
    /// @brief The action on multi-forms, as from_functions() takes it.
    using MultiFormFunction = std::function<void(const MultiForm& x, MultiForm& y)>;
    /// @brief A linearization on multi-forms at a point (held by reference), as from_functions() takes it.
    using MultiFormJacobian = std::function<MultiOpPtr(const MultiForm& x)>;

    /**
     * @brief The operator on forms with action @p apply and linearizations
     *        @p jacobian (exact) and @p approximate (cheaper), either of
     *        which may be empty.
     *
     * With only @p jacobian, it serves as the approximate linearization too;
     * with only @p approximate, has_exact_jacobian() is false; with neither,
     * has_approximate_jacobian() is false too. @p structure is the declared
     * structure (see structure()).
     * @throws Error for null spaces or an empty @p apply.
     */
    [[nodiscard]] static std::shared_ptr<const NonlinearOperator>
    from_functions(SpacePtr domain, SpacePtr range, FormFunction apply, FormJacobian jacobian = {},
                   FormJacobian approximate = {}, Structure structure = Structure::Nonlinear,
                   std::string name = "NonlinearOperator");

    /// @brief As from_functions() on forms, for an operator on multi-forms.
    [[nodiscard]] static std::shared_ptr<const NonlinearOperator>
    from_functions(MultiSpacePtr domains, MultiSpacePtr ranges, MultiFormFunction apply, MultiFormJacobian jacobian = {},
                   MultiFormJacobian approximate = {}, Structure structure = Structure::Nonlinear,
                   std::string name = "NonlinearOperator");

    /**
     * @brief @p G as an operator on the multi-forms of its arguments and
     *        outputs: its action, ComposedOperator::jacobian() (exact and
     *        approximate) and ComposedOperator::structure().
     */
    [[nodiscard]] static std::shared_ptr<const NonlinearOperator>
    from_composed(std::shared_ptr<const ComposedOperator> G);

protected:
    /**
     * @brief The single block of @p J (a linearization of a one-component
     *        operator at @p view), kept alive with @p view: how the form
     *        methods of an operator on multi-forms return linearizations.
     */
    [[nodiscard]] static OpPtr single_block(std::shared_ptr<MultiForm> view, MultiOpPtr J);

private:
    mutable MultiSpacePtr domains_, ranges_; // the products of domain() and range(), built on first use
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

    /**
     * @brief The Hessian action \f$h = D(\delta\mathcal{F}/\delta x)(x)[v]\f$,
     *        the derivative of gradient() along @p v, in `domain()->dual_space()`:
     *        \f$\langle u, h \rangle = D^2\mathcal{F}(x)[v, u]\f$.
     * @throws TypeError by default (a functional without second derivatives).
     */
    virtual void hessian_action(const Form& x, const Form& v, Form& h) const;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;
};

/// @brief Shared pointer to an immutable Functional.
using FunctionalPtr = std::shared_ptr<const Functional>;

} // namespace declib

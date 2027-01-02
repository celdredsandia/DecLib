/**
 * @file composed.hpp
 * @brief Expressions of operators (Expr) and composed operators (ComposedOperator).
 */
#pragma once

#include <functional>
#include <memory>
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/bilinear_operator.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/multi_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/// @cond INTERNAL
namespace detail {
struct ExprNode;
}
/// @endcond

/**
 * @brief A node of an operator expression: the building block of ComposedOperator.
 *
 * An Expr is a shared, immutable handle to a node of a directed acyclic
 * graph. Its leaves are *arguments* (the unknowns of a composed operator,
 * argument()) and *parameters* (forms held by reference, parameter(), or
 * owned constants, constant()); its inner nodes apply an operator:
 *
 * | Expression | Node |
 * |---|---|
 * | `(*A)(x)` for a LinearOperator | \f$A x\f$ |
 * | `(*B)(a, b)` for a BilinearOperator | \f$B(a, b)\f$ |
 * | `(*F)(x)` for a NonlinearOperator | \f$F(x)\f$ |
 * | `x + y`, `x - y`, `-x`, `2.0 * x`, `x / 2.0` | linear combinations (any degree) |
 * | `x * y`, `x / y`, `x + 1.0`, `pointwise::exp(x)`, ... | pointwise operations (0-forms and n-forms, see PointwiseMap) |
 * | `valuewise::multiply(x, y)`, `valuewise::exp(x)`, ... | value-wise operations (any degree, see PointwiseMap::on_values()) |
 *
 * Every node knows the space of its value and checks the spaces of its
 * inputs when it is built, throwing TypeError there. Using the same Expr
 * twice shares the node: it is evaluated once per application.
 *
 * @code
 * auto a = Expr::argument(V);               // the unknown
 * auto X = Expr::parameter(flux);           // held by reference
 * Expr L = (*d1)((*ip0)(X, a)) + (*ip1)(X, (*d0)(a));
 * auto op = ComposedOperator::create(L, {a});
 * @endcode
 */
class Expr {
public:
    /// @brief An empty handle; most operations throw on it.
    Expr() = default;

    /**
     * @brief An argument (unknown) in @p space.
     *
     * Each call makes a distinct argument, identified by its node; list it
     * among the arguments of ComposedOperator::create().
     */
    [[nodiscard]] static Expr argument(SpacePtr space, std::string name = {});

    /// @brief A parameter: @p form held by reference, so later changes of it are seen.
    [[nodiscard]] static Expr parameter(const Form& form, std::string name = {});

    /// @brief A parameter that keeps @p form alive (for bindings and owned data).
    [[nodiscard]] static Expr parameter(std::shared_ptr<const Form> form, std::string name = {});

    /// @brief A constant: owns @p value.
    [[nodiscard]] static Expr constant(Form value, std::string name = {});

    /// @brief The space of the node's value.
    [[nodiscard]] const SpacePtr& space() const;

    /// @brief The node's name (argument and parameter names, or a description of the node).
    [[nodiscard]] std::string name() const;

    /// @brief True for an argument.
    [[nodiscard]] bool is_argument() const noexcept;

    /// @brief True when the handle is not empty.
    [[nodiscard]] explicit operator bool() const noexcept { return node_ != nullptr; }

    /**
     * @brief This node with linearization rule @p rule, used by
     *        approximate Jacobians (ComposedOperator::jacobian()).
     *
     * Returns a new node computing the same value from the same inputs.
     * Arguments and parameters cannot carry a rule.
     */
    [[nodiscard]] Expr linearized(Linearization rule) const;

    /// @brief linearized(Linearization::Frozen): the node is a constant for approximate Jacobians.
    [[nodiscard]] Expr frozen() const { return linearized(Linearization::Frozen); }

    /// @cond INTERNAL
    explicit Expr(std::shared_ptr<const detail::ExprNode> node) : node_(std::move(node)) {}
    [[nodiscard]] const std::shared_ptr<const detail::ExprNode>& node() const noexcept { return node_; }
    /// @endcond

private:
    std::shared_ptr<const detail::ExprNode> node_;
};

/// @brief \f$x + y\f$ (same type, any degree).
[[nodiscard]] Expr operator+(const Expr& x, const Expr& y);
/// @brief \f$x - y\f$ (same type, any degree).
[[nodiscard]] Expr operator-(const Expr& x, const Expr& y);
/// @brief \f$-x\f$.
[[nodiscard]] Expr operator-(const Expr& x);
/// @brief \f$a x\f$.
[[nodiscard]] Expr operator*(Scalar a, const Expr& x);
/// @brief \f$a x\f$.
[[nodiscard]] Expr operator*(const Expr& x, Scalar a);
/// @brief \f$x / a\f$.
[[nodiscard]] Expr operator/(const Expr& x, Scalar a);
/// @brief Pointwise product (0-forms and n-forms).
[[nodiscard]] Expr operator*(const Expr& x, const Expr& y);
/// @brief Pointwise quotient (0-forms and n-forms).
[[nodiscard]] Expr operator/(const Expr& x, const Expr& y);
/// @brief \f$x + c\f$, with @p c the de Rham map of the constant (0-forms and n-forms).
[[nodiscard]] Expr operator+(const Expr& x, Scalar c);
/// @brief \f$c + x\f$ (0-forms and n-forms).
[[nodiscard]] Expr operator+(Scalar c, const Expr& x);
/// @brief \f$x - c\f$ (0-forms and n-forms).
[[nodiscard]] Expr operator-(const Expr& x, Scalar c);
/// @brief \f$c - x\f$ (0-forms and n-forms).
[[nodiscard]] Expr operator-(Scalar c, const Expr& x);
/// @brief \f$c / x\f$ (0-forms and n-forms).
[[nodiscard]] Expr operator/(Scalar c, const Expr& x);

namespace pointwise {
[[nodiscard]] Expr exp(const Expr& x);                  ///< Node \f$e^x\f$.
[[nodiscard]] Expr log(const Expr& x);                  ///< Node \f$\log x\f$.
[[nodiscard]] Expr sqrt(const Expr& x);                 ///< Node \f$\sqrt x\f$.
[[nodiscard]] Expr sin(const Expr& x);                  ///< Node \f$\sin x\f$.
[[nodiscard]] Expr cos(const Expr& x);                  ///< Node \f$\cos x\f$.
[[nodiscard]] Expr tan(const Expr& x);                  ///< Node \f$\tan x\f$.
[[nodiscard]] Expr asin(const Expr& x);                 ///< Node \f$\arcsin x\f$.
[[nodiscard]] Expr acos(const Expr& x);                 ///< Node \f$\arccos x\f$.
[[nodiscard]] Expr atan(const Expr& x);                 ///< Node \f$\arctan x\f$.
[[nodiscard]] Expr sinh(const Expr& x);                 ///< Node \f$\sinh x\f$.
[[nodiscard]] Expr cosh(const Expr& x);                 ///< Node \f$\cosh x\f$.
[[nodiscard]] Expr tanh(const Expr& x);                 ///< Node \f$\tanh x\f$.
[[nodiscard]] Expr abs(const Expr& x);                  ///< Node \f$|x|\f$.
[[nodiscard]] Expr sign(const Expr& x);                 ///< Node \f$\operatorname{sign} x\f$ (1 at 0).
[[nodiscard]] Expr step(const Expr& x);                 ///< Node \f$H(x)\f$ (1 at 0).
[[nodiscard]] Expr pow(const Expr& x, Real p);          ///< Node \f$x^p\f$.
[[nodiscard]] Expr pow(const Expr& x, const Expr& y);   ///< Node \f$x^y\f$.
[[nodiscard]] Expr atan2(const Expr& y, const Expr& x); ///< Node \f$\operatorname{atan2}(y, x)\f$.
[[nodiscard]] Expr min(const Expr& x, const Expr& y);   ///< Node \f$\min(x, y)\f$.
[[nodiscard]] Expr max(const Expr& x, const Expr& y);   ///< Node \f$\max(x, y)\f$.
} // namespace pointwise

/// Value-wise nodes on forms of any degree (see PointwiseMap::on_values()).
namespace valuewise {
[[nodiscard]] Expr exp(const Expr& x);                     ///< Node \f$e^{x_i}\f$.
[[nodiscard]] Expr log(const Expr& x);                     ///< Node \f$\log x_i\f$.
[[nodiscard]] Expr sqrt(const Expr& x);                    ///< Node \f$\sqrt{x_i}\f$.
[[nodiscard]] Expr sin(const Expr& x);                     ///< Node \f$\sin x_i\f$.
[[nodiscard]] Expr cos(const Expr& x);                     ///< Node \f$\cos x_i\f$.
[[nodiscard]] Expr tan(const Expr& x);                     ///< Node \f$\tan x_i\f$.
[[nodiscard]] Expr asin(const Expr& x);                    ///< Node \f$\arcsin x_i\f$.
[[nodiscard]] Expr acos(const Expr& x);                    ///< Node \f$\arccos x_i\f$.
[[nodiscard]] Expr atan(const Expr& x);                    ///< Node \f$\arctan x_i\f$.
[[nodiscard]] Expr sinh(const Expr& x);                    ///< Node \f$\sinh x_i\f$.
[[nodiscard]] Expr cosh(const Expr& x);                    ///< Node \f$\cosh x_i\f$.
[[nodiscard]] Expr tanh(const Expr& x);                    ///< Node \f$\tanh x_i\f$.
[[nodiscard]] Expr abs(const Expr& x);                     ///< Node \f$|x_i|\f$.
[[nodiscard]] Expr sign(const Expr& x);                    ///< Node \f$\operatorname{sign} x_i\f$ (1 at 0).
[[nodiscard]] Expr step(const Expr& x);                    ///< Node \f$H(x_i)\f$ (1 at 0).
[[nodiscard]] Expr pow(const Expr& x, Real p);             ///< Node \f$x_i^p\f$.
[[nodiscard]] Expr pow(const Expr& x, const Expr& y);      ///< Node \f$x_i^{y_i}\f$.
[[nodiscard]] Expr multiply(const Expr& x, const Expr& y); ///< Node \f$x_i y_i\f$.
[[nodiscard]] Expr divide(const Expr& x, const Expr& y);   ///< Node \f$x_i / y_i\f$.
[[nodiscard]] Expr divide(Scalar c, const Expr& x);        ///< Node \f$c / x_i\f$.
[[nodiscard]] Expr atan2(const Expr& y, const Expr& x);    ///< Node \f$\operatorname{atan2}(y_i, x_i)\f$.
[[nodiscard]] Expr min(const Expr& x, const Expr& y);      ///< Node \f$\min(x_i, y_i)\f$.
[[nodiscard]] Expr min(const Expr& x, Scalar c);           ///< Node \f$\min(x_i, c)\f$.
[[nodiscard]] Expr max(const Expr& x, const Expr& y);      ///< Node \f$\max(x_i, y_i)\f$.
[[nodiscard]] Expr max(const Expr& x, Scalar c);           ///< Node \f$\max(x_i, c)\f$.
[[nodiscard]] Expr plus(const Expr& x, Scalar c);          ///< Node \f$x_i + c\f$.
} // namespace valuewise

/**
 * @brief An operator of several forms, \f$y = G(x_0, \dots, x_{m-1})\f$,
 *        as one node of an expression graph.
 *
 * Linear, bilinear and nonlinear operators are nodes of one or two inputs;
 * an NaryOperator is a node of any number of inputs, called on a list of
 * expressions. Subclasses give its action and, per input, its partial
 * derivative at a point as a LinearOperator (held by reference to the
 * point, like every Jacobian). The derivative nodes of tangent() and
 * adjoint() are NaryOperators.
 *
 * **Structure.** is_linear_in() marks the inputs the operator is linear in
 * for fixed other inputs and depends_on() the inputs it reads at all; a
 * node that is linear in every input it depends on is multilinear, and
 * ComposedOperator::structure() multiplies the degrees of those inputs.
 * Any other dependence makes the node nonlinear.
 */
class NaryOperator : public std::enable_shared_from_this<NaryOperator> {
public:
    virtual ~NaryOperator() = default;

    /// @brief Number of inputs.
    [[nodiscard]] virtual int num_inputs() const noexcept = 0;

    /// @brief Space of input @p s.
    [[nodiscard]] virtual const SpacePtr& input(int s) const = 0;

    /// @brief Space of the result.
    [[nodiscard]] virtual const SpacePtr& range() const noexcept = 0;

    /// @brief \f$y = G(x_0, \dots)\f$; @p x holds one form per input.
    virtual void apply(const std::vector<const Form*>& x, Form& y) const = 0;

    /// @brief Whether \f$G\f$ is linear in input @p s for fixed other inputs. Default: false.
    [[nodiscard]] virtual bool is_linear_in(int s) const noexcept { return false; }

    /**
     * @brief Whether \f$G\f$ is linear in all its inputs together,
     *        \f$G(x_0, \dots) = \sum_s A_s x_s\f$. Default: false.
     *
     * Such a node joins the structure of a graph as a sum (not a product)
     * of its inputs, its tangent is the node itself applied to the tangents
     * of its inputs, and its derivatives do not depend on the point, so
     * derivative graphs of it can be differentiated again. Natural boundary
     * data and exterior values count with the values: a node that takes
     * the data of its result from an input is linear in that input when
     * its derivative carries the data of the direction (see
     * has_data_derivative()).
     */
    [[nodiscard]] virtual bool is_linear() const noexcept { return false; }

    /**
     * @brief Whether \f$G\f$ is affine in all its inputs together,
     *        \f$G(x_0, \dots) = \sum_s A_s x_s + c\f$. Default: is_linear().
     *
     * Such a node joins the structure of a graph as a sum of its inputs and
     * a constant, and its derivatives \f$A_s\f$ do not depend on the point
     * (with_natural_values(): the natural data of the space are \f$c\f$).
     */
    [[nodiscard]] virtual bool is_affine() const noexcept { return is_linear(); }

    /// @brief Whether \f$G\f$ reads input @p s (a false input has a zero derivative). Default: true.
    [[nodiscard]] virtual bool depends_on(int s) const noexcept { return true; }

    /// @brief Whether derivative() is exact for input @p s. Default: true.
    [[nodiscard]] virtual bool has_exact_derivative(int s) const noexcept { return true; }

    /// @brief Whether approximate_derivative() gives an operator for input @p s (false: the input is frozen). Default: true.
    [[nodiscard]] virtual bool has_approximate_derivative(int s) const noexcept { return true; }

    /**
     * @brief \f$\partial G / \partial x_s\f$ at @p x, from `input(s)` to
     *        range(), holding @p x by reference.
     *
     * Its transpose must be matrix-free when its action is.
     */
    [[nodiscard]] virtual OpPtr derivative(int s, const std::vector<const Form*>& x) const = 0;

    /// @brief A cheaper linearization for input @p s, used by Linearization::Approximate. Default: derivative().
    [[nodiscard]] virtual OpPtr approximate_derivative(int s, const std::vector<const Form*>& x) const
    {
        return derivative(s, x);
    }

    /// @brief Whether piecewise_derivative() is available for input @p s (exact, or the derivative of the
    ///        active branch). Default: has_exact_derivative().
    [[nodiscard]] virtual bool has_piecewise_derivative(int s) const noexcept { return has_exact_derivative(s); }

    /**
     * @brief True when the exact derivative for input @p s couples every
     *        degree of freedom (a dependence on a domain-wide quantity, such
     *        as the domain-mean epsilon of the WENO weights), so that it is a
     *        dense matrix once assembled. Default: false.
     *
     * Linearization::Approximate keeps approximate_derivative() for such an
     * input even when an exact derivative exists, so that the assembled
     * approximate Jacobian stays sparse; the exact derivative is still
     * available matrix-free.
     */
    [[nodiscard]] virtual bool has_dense_derivative(int s) const noexcept
    {
        (void)s;
        return false;
    }

    /**
     * @brief The exact derivative for input @p s where there is one, else
     *        the derivative of the active branch (Linearization::Piecewise).
     *
     * Default: derivative() when has_exact_derivative().
     * @throws TypeError when has_piecewise_derivative() is false.
     */
    [[nodiscard]] virtual OpPtr piecewise_derivative(int s, const std::vector<const Form*>& x) const;

    /**
     * @brief The quality of the derivative of order @p order with respect
     *        to input @p s.
     *
     * Order 0 is DerivativeQuality::Exact, and so is every order for an
     * input the node does not read. Order 1: quality_of(has_exact_derivative(),
     * has_piecewise_derivative(), has_approximate_derivative()), except that
     * an input whose derivative the approximation drops counts as
     * DerivativeQuality::Approximate. Every order is DerivativeQuality::Exact
     * for a multilinear node (linear in each input it reads). Order 2
     * otherwise: when has_second_derivative() holds for @p s and every input
     * the node reads, DerivativeQuality::Exact if order 1 is,
     * DerivativeQuality::Piecewise otherwise; DerivativeQuality::None when
     * a pair is missing. Higher orders: DerivativeQuality::None.
     */
    [[nodiscard]] virtual DerivativeQuality differentiability(int s, int order = 1) const noexcept;

    /**
     * @brief Whether apply_second_derivative() and
     *        apply_second_derivative_transpose() are available for inputs
     *        @p s and @p t; symmetric in @p s and @p t.
     *
     * Default: true when the node does not read input @p s or @p t (the
     * second derivative is zero), when it is linear in input @p s and
     * @p s equals @p t (zero), and when it is linear in both inputs (the
     * node itself with the directions in inputs @p s and @p t); false
     * otherwise. A subclass with other second derivatives overrides the
     * three methods; the derivative nodes of tangent() and adjoint() then
     * become differentiable.
     */
    [[nodiscard]] virtual bool has_second_derivative(int s, int t) const noexcept;

    /// @brief Whether apply() reads the data of input @p s (natural boundary data, exterior values). Default: false.
    [[nodiscard]] virtual bool reads_data(int s) const noexcept { return false; }

    /// @brief Whether apply() writes data of its result. Default: false.
    [[nodiscard]] virtual bool writes_data() const noexcept { return false; }

    /**
     * @brief Whether the derivatives in input @p s and their transposes
     *        carry the data parts (see NonlinearOperator::has_data_derivative()).
     *        Default: true when the node neither reads the data of input
     *        @p s nor writes data.
     */
    [[nodiscard]] virtual bool has_data_derivative(int s) const noexcept { return !reads_data(s) && !writes_data(); }

    /**
     * @brief Whether the data of the result are made from input @p s
     *        (with_boundary_values() and with_exterior_values() from their
     *        second input). Default: false.
     *
     * tangent() and adjoint() in such an input check that every node that
     * reads the data downstream has derivatives in them
     * (has_data_derivative()), and throw TypeError naming the first that
     * has not.
     */
    [[nodiscard]] virtual bool injects_data(int s) const noexcept { return false; }

    /**
     * @brief The second derivative
     *        \f$y = \partial^2 G / \partial x_s \partial x_t\, (x)[v, u]\f$:
     *        @p v in `input(s)`, @p u in `input(t)`, @p y in range().
     *
     * Exact where derivative() is, of the active branch otherwise. The
     * default is the one has_second_derivative() describes.
     * @throws TypeError when has_second_derivative() is false for @p s and @p t.
     */
    virtual void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                         const Form& u, Form& y) const;

    /**
     * @brief The second-order adjoint product
     *        \f$z = (\partial_t \partial_s G(x)[v])^T w\f$ in `input(t)`, with
     *        \f$\langle z, u \rangle = \langle w, \partial^2 G / \partial x_s \partial x_t\, (x)[v, u] \rangle\f$
     *        for every @p u: @p v in `input(s)`, @p w in range().
     *
     * The default is zero, or the transpose of derivative() in input @p t
     * at @p x with @p v in input @p s, as has_second_derivative() describes.
     * @throws TypeError when has_second_derivative() is false for @p s and @p t.
     */
    virtual void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x,
                                                   const Form& v, const Form& w, Form& z) const;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const { return "nary"; }

    /// @brief The node \f$G(x_0, \dots)\f$. @throws TypeError for a wrong number or type of inputs.
    [[nodiscard]] Expr operator()(const std::vector<Expr>& inputs) const;

    /// @cond INTERNAL
    // Writes the statements of this operator for the stencil representation
    // (src/ir/builder.hpp) into b; false when the operator has none and stays
    // an opaque call.
    [[nodiscard]] virtual bool lower(ir::NodeBuilder& b) const
    {
        (void)b;
        return false;
    }
    // Whether the transpose of the derivative in input s is lowered (the
    // gather form of the statements' adjoint); false keeps it an opaque
    // call where the node's own transpose is cheaper.
    [[nodiscard]] virtual bool lowers_adjoint(int s) const
    {
        (void)s;
        return true;
    }
    // Whether that transpose is lowered only with its partials computed
    // into storage first (BilinearOperator::stores_adjoint_partials()).
    [[nodiscard]] virtual bool stores_adjoint_partials(int s) const
    {
        (void)s;
        return false;
    }
    // Whether the derivative in input s (its tangent and its transpose) is
    // lowered at all; false keeps both opaque calls where the statements of
    // the derivative would be too large to compile.
    [[nodiscard]] virtual bool lowers_derivative(int s) const
    {
        (void)s;
        return true;
    }
    /// @endcond
};

/// @brief Shared pointer to an immutable NaryOperator.
using NaryPtr = std::shared_ptr<const NaryOperator>;

/**
 * @brief The node \f$y = T[p_0, \dots, p_{k-1}]\, w\f$ of a linear operator
 *        whose coefficients are forms it holds by reference.
 *
 * @p T reads the forms of @p coefficients (held by reference, like a
 * frozen Jacobian such as
 * BilinearOperator::approximate_jacobian_left() or
 * LieDerivative::vector_field_jacobian()); the node's inputs are the
 * coefficient expressions, then @p w. Before every use the node copies the
 * value of each coefficient expression into its form, so the graph
 * computes \f$T\f$ at its own coefficients, and several nodes on the same
 * forms (an operator and its pairing adjoint) agree. A copy is skipped
 * while neither the input nor the form has changed since the last one, so
 * code outside the graph may also write the forms (they are copied again).
 *
 * Linear in @p w, with derivative \f$T\f$ at the coefficients. The
 * coefficients are frozen: no exact derivative (Linearization::Exact names
 * the node) and none in Linearization::Approximate (a Picard
 * linearization in them). For schemes written as \f$T(u, q)\, w\f$ whose
 * skew-symmetry needs both \f$T\f$ and \f$T^\dagger\f$ at the same
 * coefficients.
 *
 * The linearizations of an interior product
 * (InteriorProduct::linearization(),
 * InteriorProduct::approximate_jacobian_left() with the sign switch, and
 * their pairing adjoints), on coefficients without exterior values and
 * without a reference state, mixing ratio or face bound, are lowered to
 * the nodes of InteriorProduct::frozen_extrusion() of the coefficient
 * expressions: the same values, read from the expressions instead of the
 * held forms (which are then not written), with the derivatives of the
 * frozen extrusion in the coefficients. Linearization::Approximate keeps
 * only the derivative in @p w, as above.
 * @throws TypeError if a coefficient expression is not in its form's space
 *         or @p w not in the domain of @p T.
 */
[[nodiscard]] Expr frozen_apply(OpPtr T, const std::vector<std::pair<Form*, Expr>>& coefficients, const Expr& w,
                                std::string name = {});

/**
 * @brief The tangents \f$\dot y_i = \sum_l \partial G_i / \partial z_l\, \dot z_l\f$
 *        of @p outputs as expressions.
 *
 * Differentiation as a transformation of the graph: each entry of
 * @p directions pairs a leaf \f$z_l\f$ (an argument or a parameter) with
 * an expression \f$\dot z_l\f$ in its space, usually a new argument. The
 * result shares the nodes of @p outputs, so a ComposedOperator of the
 * outputs and their tangents evaluates them once. Every node of the
 * result is again differentiable (linear and bilinear nodes, linear
 * combinations and the arithmetic pointwise operations to any order; the
 * derivatives of other nodes once, see NaryOperator). An output that
 * depends on no leaf has a zero tangent (a constant).
 *
 * With Linearization::Exact a node without an exact derivative on the
 * way throws TypeError naming it; Linearization::Piecewise takes the
 * derivative of the active branch of a node without one and throws only
 * for a node with neither; Linearization::Approximate uses each
 * node's own rule, as ComposedOperator::jacobian() does. A
 * ComposedOperator of the tangents agrees with
 * ComposedOperator::apply_jacobian() to round-off.
 */
[[nodiscard]] std::vector<Expr> tangent(const std::vector<Expr>& outputs,
                                        const std::vector<std::pair<Expr, Expr>>& directions,
                                        Linearization kind = Linearization::Exact);

/// @brief tangent() of one output.
[[nodiscard]] Expr tangent(const Expr& output, const std::vector<std::pair<Expr, Expr>>& directions,
                           Linearization kind = Linearization::Exact);

/**
 * @brief The adjoints \f$\bar z_l = \sum_i (\partial G_i / \partial z_l)^T w_i\f$
 *        with respect to @p leaves, as expressions.
 *
 * @p weights holds one expression per output, in its space (an empty
 * Expr is zero); @p leaves are arguments or parameters. The covectors
 * are coefficient vectors, as in ComposedOperator::apply_jacobian_transpose(),
 * and a ComposedOperator of the adjoints agrees with it to round-off. The
 * result shares the nodes of @p outputs; nodes read twice get the sum of
 * their consumers' contributions, and a leaf that no output depends on
 * gets zero (a constant). Exactness and @p kind as in tangent().
 */
[[nodiscard]] std::vector<Expr> adjoint(const std::vector<Expr>& outputs, const std::vector<Expr>& weights,
                                        const std::vector<Expr>& leaves, Linearization kind = Linearization::Exact);

/// @brief adjoint() of one output.
[[nodiscard]] std::vector<Expr> adjoint(const Expr& output, const Expr& weight, const std::vector<Expr>& leaves,
                                        Linearization kind = Linearization::Exact);

/**
 * @brief The quality of the derivatives of order @p order of @p outputs
 *        with respect to @p leaves (arguments or parameters): the weakest
 *        node on the paths from the leaves to the outputs.
 *
 * Order 1 asks every node that depends on a leaf for the quality of its
 * derivative in each input that does (NonlinearOperator::differentiability(),
 * BilinearOperator::differentiability(), NaryOperator::differentiability(),
 * PointwiseMap::differentiability(); DerivativeQuality::Piecewise for the
 * kinks of \f$|x|\f$, \f$\min\f$ and \f$\max\f$, which
 * Linearization::Exact accepts as the derivative of the branch they take).
 * Order \f$k > 1\f$ is the weaker of order 1 and order \f$k - 1\f$ of the
 * adjoint graph (adjoint() with new weights, with the best kind order 1
 * allows), so it reports what the derivative graphs give: the second
 * derivatives that are missing (nonlinear operators, abs, min, max, atan2
 * and powers of two forms) make it DerivativeQuality::Approximate, the
 * terms the approximate Jacobian of the derivative graph drops.
 * Order 0 is DerivativeQuality::Exact.
 */
[[nodiscard]] DerivativeQuality derivative_quality(const std::vector<Expr>& outputs, const std::vector<Expr>& leaves,
                                                   int order = 1);

class ComposedOperator;

/// @brief Shared pointer to an immutable ComposedOperator.
using ComposedPtr = std::shared_ptr<const ComposedOperator>;

/// @brief How a ComposedOperator evaluates its graph (ComposedOptions::evaluation).
enum class Evaluation {
    /// Node by node: one kernel and one intermediate form per node.
    PerNode,
    /// The nodes that lower to the stencil representation run as generated
    /// Kokkos kernels, compiled at the first application (or found in the
    /// kernel cache); the other nodes, and every node when no kernel can be
    /// built, run node by node. Matrices (as_linear(), frozen arguments of
    /// as_bilinear(), Jacobians and their transposes) whose paths lower are
    /// assembled by a generated kernel into a COO pattern built once.
    Compiled
};

/**
 * @brief How compiled evaluation uses the value of a node that other nodes of
 *        its fused kernel read (ComposedOptions::schedule).
 *
 * The generated kernel of a group of consecutive lowered nodes recomputes
 * the value of a node at every offset its readers read it at (inlines it)
 * as long as the ghost layers allow; or it writes the value and starts a
 * new kernel at its first reader, which reads it back after its ghost
 * layers are exchanged (materializes it); or, on host backends, it computes
 * the value once per point into a rolling buffer that the reading loops
 * fill a row (2D) or plane (3D) ahead of themselves (buffers it). With Auto
 * a cost model decides: it inlines unless recomputing the value at its
 * offsets costs more operations than buffering it or computing it once and
 * storing it. The values inside a node that evaluates a graph of its own
 * (the Lie derivative composites) are buffered or inlined by the same
 * model.
 */
enum class Schedule {
    /// The cost model decides (the default).
    Auto,
    /// Recomputed at every offset it is read at, while the ghost layers allow.
    Inline,
    /// Written and read back by a new kernel.
    Materialize,
    /// Computed once per point into a rolling buffer of the loops that read
    /// it (host backends; inlined on device backends).
    Buffer
};

/// @brief Options of ComposedOperator::create().
struct ComposedOptions {
    /**
     * @brief How to evaluate the graph. Unset: the PETSc option
     *        `-declib_kernels pernode|compiled` of the process, and
     *        Evaluation::Compiled without it.
     */
    std::optional<Evaluation> evaluation;
    /**
     * @brief Compiled evaluation on host backends: the generated kernels loop
     *        over rows of the grid in tiles of `row_tile[0]` rows along the
     *        second axis times `row_tile[1]` planes along the third, one tile
     *        per parallel iteration (blocked row loops in 3D). The default,
     *        one row per tile, suits grids whose planes fit in cache. Kernels
     *        with rolling buffers (Schedule::Buffer) use tiles of at least 32
     *        rows in 2D, at least 8 rows times 16 planes in 3D: the buffered
     *        rows or planes beyond a tile are computed by both of its
     *        neighbours.
     */
    std::array<int, 2> row_tile{1, 1};
    /**
     * @brief Compiled evaluation: the schedule of chosen nodes of the graph
     *        (expressions of the output's graph), overriding the cost model.
     *        explain() prints the groups, what each inlines and buffers and
     *        why a group ends. The derived operators (tangent_operator() and the others)
     *        have graphs of their own and do not inherit them.
     */
    std::vector<std::pair<Expr, Schedule>> schedule;
};

/**
 * @brief An operator built from an expression graph (Expr) of linear,
 *        bilinear, nonlinear and pointwise operators.
 *
 * A composed operator has one output expression and one or more arguments
 * (Expr::argument() leaves). It evaluates the graph in topological order,
 * each shared node once, into intermediate forms it allocates at create().
 *
 * **Structure.** structure() classifies the graph from the polynomial
 * degree of every node in every argument: linear operators and linear
 * combinations keep degrees, a bilinear node adds the degrees of its inputs
 * (an input it is not linear in, such as the form of a WENO
 * InteriorProduct, makes it nonlinear), pointwise products multiply,
 * every other nonlinear node is nonlinear. as_linear(), as_bilinear() and
 * as_nonlinear() present the operator as the existing kinds.
 *
 * **Jacobians** are formed by the chain rule over the graph. The local
 * derivative of a node with respect to one of its inputs is: the operator
 * itself for a LinearOperator, the coefficient for a linear combination,
 * BilinearOperator::fix_right() and fix_left() at the node's inputs for a
 * bilinear node, NonlinearOperator::jacobian() for a nonlinear node, and
 * the diagonal partial derivatives of pointwise operations. With
 * Linearization::Exact every node must have an exact derivative
 * (TypeError names the first that has not); with
 * Linearization::Approximate each node uses its own rule
 * (Expr::linearized()), by default exact where possible and approximate
 * otherwise (NonlinearOperator::approximate_jacobian(),
 * BilinearOperator::approximate_jacobian_left() and
 * approximate_jacobian_right(), such as the Picard linearization of WENO
 * interior products), and Frozen nodes contribute nothing.
 *
 * A Jacobian is a LinearOperator holding the linearization point by
 * reference: it re-evaluates the intermediate values when an argument or a
 * parameter changes. It applies by a forward (tangent) sweep over the
 * graph, applies its transpose by a reverse (adjoint) sweep that sums the
 * contributions of shared nodes, both matrix-free, and assembles from the
 * operator algebra (compositions and sums of the local derivatives).
 *
 * **Boundary data.** Arguments and parameters are read as given, natural
 * boundary data and exterior values included, so applying the composed
 * operator is affine where its operators are; intermediate forms carry
 * whatever the operators write. Jacobians, like every matrix of the
 * library, hold the linear part in the owned values, with what reaches the
 * result through boundary data that one node computes from them and another
 * reads.
 *
 * **Several outputs.** create() also takes a list of outputs, which may
 * share nodes. The operator then maps a MultiForm of arguments (domains())
 * to a MultiForm of outputs (ranges()); its Jacobian is a MultiOperator
 * whose block \f$(i, j)\f$ is \f$\partial G_i / \partial x_j\f$ (null when
 * output \f$i\f$ does not depend on argument \f$j\f$), applied with one
 * forward sweep and transposed with one reverse sweep over all blocks. The
 * single-form interfaces need a single output.
 *
 * Parameters are read by reference. A composed operator keeps one set of
 * intermediate forms per object (and each Jacobian its own), so it must
 * not be applied from two threads at once.
 */
class ComposedOperator : public std::enable_shared_from_this<ComposedOperator> {
public:
    /**
     * @brief Build the operator \f$(x_0, x_1, \dots) \mapsto\f$ @p output.
     *
     * @param output    The expression to evaluate.
     * @param arguments The arguments, in order; each must be an
     *                  Expr::argument(), listed once. Every argument the
     *                  output depends on must be listed; listed arguments
     *                  it does not depend on are allowed.
     * @param name      Name used in error messages.
     * @param options   How to evaluate the graph (ComposedOptions).
     * @throws TypeError for an unlisted argument, a non-argument in the
     *         list, or a repeated one.
     */
    [[nodiscard]] static ComposedPtr create(Expr output, std::vector<Expr> arguments,
                                            std::string name = "composed", ComposedOptions options = {});

    /**
     * @brief Build the operator \f$(x_0, x_1, \dots) \mapsto (G_0, G_1, \dots)\f$
     *        with one output per entry of @p outputs.
     *
     * As create(output, arguments, name); the outputs may share nodes and
     * may repeat. @throws TypeError also for an empty list of outputs.
     */
    [[nodiscard]] static ComposedPtr create(std::vector<Expr> outputs, std::vector<Expr> arguments,
                                            std::string name = "composed", ComposedOptions options = {});

    ~ComposedOperator();
    ComposedOperator(const ComposedOperator&) = delete;

    /// @brief How the operator evaluates its graph (from ComposedOptions::evaluation or the PETSc option).
    [[nodiscard]] Evaluation evaluation() const noexcept;

    /**
     * @brief A description of how the graph is evaluated: the lowered
     *        program of the stencil representation (fields, the statements
     *        of each lowered node, the opaque nodes), and with
     *        Evaluation::Compiled which nodes run as generated kernels,
     *        where the kernels came from (loaded, the kernel cache,
     *        compiled, or node by node with the reason) and the compile
     *        time.
     *
     * With Evaluation::Compiled it compiles the kernels if the operator
     * has not been applied yet, so it is collective on the operator's
     * communicator.
     */
    [[nodiscard]] std::string explain() const;
    ComposedOperator& operator=(const ComposedOperator&) = delete;

    /// @brief Number of arguments.
    [[nodiscard]] int num_arguments() const noexcept;

    /// @brief Space of argument @p j.
    [[nodiscard]] const SpacePtr& domain(int j = 0) const;

    /// @brief Number of outputs.
    [[nodiscard]] int num_outputs() const noexcept;

    /// @brief Space of the (first) output.
    [[nodiscard]] const SpacePtr& range() const noexcept;

    /// @brief Space of output @p i.
    [[nodiscard]] const SpacePtr& range(int i) const;

    /// @brief The product of the argument spaces. @throws TypeError when there are no arguments.
    [[nodiscard]] const MultiSpacePtr& domains() const;

    /// @brief The product of the output spaces.
    [[nodiscard]] const MultiSpacePtr& ranges() const;

    /// @brief \f$y_i = G_i(x_0, x_1, \dots)\f$ for every output.
    void apply(const MultiForm& x, MultiForm& y) const;

    /**
     * @brief The Jacobian at @p x (held by reference) as a block operator,
     *        block \f$(i, j) = \partial G_i / \partial x_j\f$, null where
     *        output \f$i\f$ does not depend on argument \f$j\f$.
     *
     * Dependence is read from the graph: with Linearization::Approximate a
     * block whose every path the approximation drops is present and acts as
     * zero.
     *
     * Applies by one forward sweep and transposes by one reverse sweep;
     * assembles block by block from the operator algebra. Follows later
     * changes of @p x and of the parameters.
     * @throws TypeError with Linearization::Exact if a node on the way has
     *         no exact derivative, with Linearization::Piecewise if one has
     *         neither an exact nor an active-branch derivative.
     */
    [[nodiscard]] MultiOpPtr jacobian(const MultiForm& x, Linearization kind = Linearization::Exact) const;

    /// @brief \f$y = DG(x)\, v\f$ by one forward sweep (compiled evaluation: as the one-argument overload).
    void apply_jacobian(const MultiForm& x, const MultiForm& v, MultiForm& y,
                        Linearization kind = Linearization::Exact) const;

    /// @brief \f$z = DG(x)^T w\f$ by one reverse sweep.
    void apply_jacobian_transpose(const MultiForm& x, const MultiForm& w, MultiForm& z,
                                  Linearization kind = Linearization::Exact) const;

    /**
     * @brief A linear operator of any number of arguments and outputs as a
     *        MultiOperator: apply() evaluates the graph, transposes and
     *        assembly come from its Jacobian. @throws TypeError unless structure() is Linear.
     */
    [[nodiscard]] MultiOpPtr as_multi_linear() const;

    /**
     * @brief \f$y_i = G_i(x_0, x_1, \dots)\f$ for every output; @p x holds
     *        one form per argument and @p y one per output (null entries
     *        are skipped).
     */
    void apply(const std::vector<const Form*>& x, const std::vector<Form*>& y) const;

    /**
     * @brief \f$z_j = \sum_i (\partial G_i / \partial x_j)^T w_i\f$ for
     *        every argument in one reverse sweep; @p w holds one form per
     *        output (null entries are zero) and @p z one per argument (null
     *        entries are skipped).
     */
    void apply_jacobian_transpose(const std::vector<const Form*>& x, const std::vector<const Form*>& w,
                                  const std::vector<Form*>& z, Linearization kind = Linearization::Exact) const;

    /**
     * @brief The outputs and a reverse sweep seeded from them, with one
     *        evaluation of the graph.
     *
     * Evaluates the outputs at @p x, calls @p seed with them and one form
     * per output to fill with the weights \f$w_i\f$ (in the output spaces,
     * zero on entry), then writes
     * \f$z_j = \sum_i (\partial G_i / \partial x_j)^T w_i\f$ as
     * apply_jacobian_transpose(). This is the reverse mode of a scalar
     * function of the outputs (ComposedFunctional). The output forms
     * passed to @p seed live until it returns.
     */
    void apply_and_pullback(
        const std::vector<const Form*>& x,
        const std::function<void(const std::vector<const Form*>& y, const std::vector<Form*>& w)>& seed,
        const std::vector<Form*>& z, Linearization kind = Linearization::Exact) const;

    /// @brief \f$y = G(x)\f$ for a one-argument operator.
    void apply(const Form& x, Form& y) const;

    /// @brief \f$y = G(x_0, x_1, \dots)\f$; @p x holds one form per argument.
    void apply(const std::vector<const Form*>& x, Form& y) const;

    /// @brief \f$G(x)\f$ as a new form, for a one-argument operator.
    [[nodiscard]] Form operator()(const Form& x) const;

    /// @brief The Jacobian at @p x of a one-argument operator, held by reference.
    [[nodiscard]] OpPtr jacobian(const Form& x, Linearization kind = Linearization::Exact) const;

    /**
     * @brief The partial derivative with respect to argument @p j at @p x
     *        (one form per argument, held by reference).
     *
     * A zero operator if the output does not depend on argument @p j.
     * @throws TypeError with Linearization::Exact if a node on the way has
     *         no exact derivative; Linearization::Frozen is not a kind.
     */
    [[nodiscard]] OpPtr jacobian(const std::vector<const Form*>& x, int j,
                                 Linearization kind = Linearization::Exact) const;

    /**
     * @brief \f$y = DG(x)\, v\f$ by a forward sweep, for a one-argument operator.
     *
     * With Evaluation::Compiled and an exact or active-branch @p kind, the
     * Jacobian products (this one and apply_jacobian_transpose()) apply
     * tangent_operator() and adjoint_operator() instead, whose lowered nodes
     * run as generated kernels; the values agree to round-off.
     */
    void apply_jacobian(const Form& x, const Form& v, Form& y, Linearization kind = Linearization::Exact) const;

    /// @brief \f$z = DG(x)^T w\f$ by a reverse sweep, for a one-argument operator.
    void apply_jacobian_transpose(const Form& x, const Form& w, Form& z,
                                  Linearization kind = Linearization::Exact) const;

    /**
     * @brief \f$z_j = (\partial G / \partial x_j)^T w\f$ for every argument
     *        in one reverse sweep; @p z holds one form per argument (null
     *        entries are skipped).
     */
    void apply_jacobian_transpose(const std::vector<const Form*>& x, const Form& w, const std::vector<Form*>& z,
                                  Linearization kind = Linearization::Exact) const;

    /// @brief The structure found by analysing the graph.
    [[nodiscard]] Structure structure() const noexcept;

    /**
     * @brief The number of nodes of the evaluation graph: arguments,
     *        parameters and operators, with every chain of pointwise
     *        operations counted once.
     *
     * Built-in pointwise operations (pointwise::exp(), products, quotients,
     * powers, ...) and linear combinations of 0-forms or \f$n\f$-forms
     * whose intermediate results feed only the next operation are fused
     * into one node, evaluated by one kernel without temporary forms, and
     * differentiated in the same kernel. A node with its own linearization
     * rule (Expr::linearized()), an output, or a value read twice ends a
     * chain.
     */
    [[nodiscard]] std::size_t num_nodes() const noexcept;

    /// @brief True when every node that depends on an argument has an exact derivative.
    [[nodiscard]] bool has_exact_jacobian() const noexcept;

    /**
     * @brief True when a node that depends on an argument has an exact
     *        (or active-branch) derivative that is dense once assembled
     *        (NaryOperator::has_dense_derivative() and its bilinear and
     *        nonlinear counterparts).
     *
     * Linearization::Approximate keeps the approximate derivative of those
     * nodes, so the assembled approximate Jacobian stays sparse; the exact
     * Jacobian is best applied matrix-free (JacobianMode::ExactMatrixFree).
     */
    [[nodiscard]] bool has_dense_jacobian() const noexcept;

    /// @brief Whether a node of the graph reads data (natural boundary data, exterior values) of its inputs.
    [[nodiscard]] bool reads_data() const noexcept;

    /// @brief Whether a node of the graph writes data of its result.
    [[nodiscard]] bool writes_data() const noexcept;

    /**
     * @brief Whether every node that reads or writes data has derivatives
     *        (transposes) that carry them, so the Jacobians' transposes
     *        return the data parts (LinearOperator::has_data_transpose()).
     */
    [[nodiscard]] bool has_data_derivative() const noexcept;

    /**
     * @brief The quality of the derivatives of order @p order with respect
     *        to the arguments: derivative_quality() of the outputs and the
     *        arguments, computed once per order.
     *
     * Order 1 is DerivativeQuality::Exact when has_exact_jacobian() and the
     * graph has no kink of \f$|x|\f$, \f$\min\f$ or \f$\max\f$,
     * DerivativeQuality::Piecewise when jacobian() with
     * Linearization::Piecewise succeeds.
     */
    [[nodiscard]] DerivativeQuality derivative_quality(int order = 1) const;

    /**
     * @brief The outputs as expressions (the graph as built, before
     *        pointwise chains are fused), to differentiate it or use it in
     *        another graph.
     */
    [[nodiscard]] const std::vector<Expr>& output_expressions() const noexcept;

    /// @brief The arguments as expressions (Expr::argument() leaves), in order.
    [[nodiscard]] const std::vector<Expr>& argument_expressions() const noexcept;

    /**
     * @brief The tangent operator
     *        \f$(x, \dot z) \mapsto \sum_l \partial G_i / \partial z_l\, \dot z_l\f$
     *        with respect to @p leaves (arguments or parameters; empty: the
     *        arguments), built from tangent() and kept for later calls.
     *
     * Its arguments are those of this operator followed by one direction per
     * leaf (in the leaf's space); its outputs are the tangents of the
     * outputs. It agrees with apply_jacobian() to round-off. It is built
     * with the ComposedOptions of this operator (and so evaluates the same
     * way); with Evaluation::Compiled its transposed and local derivative
     * nodes lower too.
     * @throws TypeError as tangent().
     */
    [[nodiscard]] ComposedPtr tangent_operator(const std::vector<Expr>& leaves = {},
                                               Linearization kind = Linearization::Exact) const;

    /**
     * @brief The adjoint operator
     *        \f$(x, w) \mapsto \sum_i (\partial G_i / \partial z_l)^T w_i\f$
     *        with respect to @p leaves (empty: the arguments), built from
     *        adjoint() and kept for later calls.
     *
     * Its arguments are those of this operator followed by one weight per
     * output (in the output's space); its outputs are one coefficient
     * covector per leaf. It agrees with apply_jacobian_transpose() to round-off.
     * @throws TypeError as adjoint().
     */
    [[nodiscard]] ComposedPtr adjoint_operator(const std::vector<Expr>& leaves = {},
                                               Linearization kind = Linearization::Exact) const;

    /**
     * @brief The second-order adjoint operator
     *        \f$(x, \dot z, w, \dot w) \mapsto DG^T \dot w + (D^2 G[\dot z])^T w\f$
     *        with respect to @p leaves (empty: the arguments): the tangent of
     *        adjoint_operator() along the directions of the leaves and of the
     *        weights, kept for later calls.
     *
     * Its arguments are those of this operator, one direction per leaf, one
     * weight per output, and one direction of each weight; its outputs are
     * one covector per leaf. With \f$\dot w = 0\f$ it is the
     * vector-Hessian-vector product \f$(D^2 G[\dot z])^T w\f$, whose blocks
     * are the products \f$F_{UU}\f$, \f$F_{UP}\f$, \f$F_{PU}\f$,
     * \f$F_{PP}\f$ of PETSc's TSSetRHSHessianProduct().
     * @throws TypeError as tangent() and adjoint() (for instance under
     *         Linearization::Exact when a node has no second derivative).
     */
    [[nodiscard]] ComposedPtr second_order_adjoint_operator(const std::vector<Expr>& leaves = {},
                                                            Linearization kind = Linearization::Exact) const;

    /**
     * @brief The second derivatives \f$y_i = D^2 G_i(x)[v_1, v_2]\f$ with
     *        respect to the arguments: @p x, @p v1 and @p v2 hold one form per
     *        argument, @p y one per output (null entries are skipped).
     *
     * Evaluates the tangent operator of tangent_operator() along @p v2, built
     * once per kind and kept: the second derivatives come from the nodes of
     * the graph, so this is exact where every node on the way has an exact
     * second derivative (derivative_quality() of order 2).
     * @throws TypeError as tangent() for @p kind.
     */
    void apply_second_derivative(const std::vector<const Form*>& x, const std::vector<const Form*>& v1,
                                 const std::vector<const Form*>& v2, const std::vector<Form*>& y,
                                 Linearization kind = Linearization::Exact) const;

    /// @brief apply_second_derivative() on multi-forms of domains() and ranges().
    void apply_second_derivative(const MultiForm& x, const MultiForm& v1, const MultiForm& v2, MultiForm& y,
                                 Linearization kind = Linearization::Exact) const;

    /// @brief apply_second_derivative() of a one-argument, one-output operator.
    void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y,
                                 Linearization kind = Linearization::Exact) const;

    /**
     * @brief The second-order adjoint products
     *        \f$z_j = \sum_i (\partial_j\, D G_i(x)[v])^T w_i\f$, the derivative of
     *        \f$x \mapsto DG(x)^T w\f$ along @p v, with respect to the arguments.
     *
     * @p x, @p v and @p z hold one form per argument (null entries of @p z
     * are skipped), @p w one per output (null entries are zero). Evaluates
     * the tangent operator of adjoint_operator() along @p v, built once per
     * kind and kept; second_order_adjoint_operator() with \f$\dot w = 0\f$
     * gives the same.
     * @throws TypeError as tangent() and adjoint() for @p kind.
     */
    void apply_second_derivative_transpose(const std::vector<const Form*>& x, const std::vector<const Form*>& v,
                                           const std::vector<const Form*>& w, const std::vector<Form*>& z,
                                           Linearization kind = Linearization::Exact) const;

    /// @brief apply_second_derivative_transpose() on multi-forms: @p x, @p v and @p z in domains(), @p w in ranges().
    void apply_second_derivative_transpose(const MultiForm& x, const MultiForm& v, const MultiForm& w,
                                           MultiForm& z, Linearization kind = Linearization::Exact) const;

    /// @brief apply_second_derivative_transpose() of a one-argument, one-output operator.
    void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z,
                                           Linearization kind = Linearization::Exact) const;

    /**
     * @brief The operator as a LinearOperator.
     *
     * Its action evaluates the graph; assembly and transposes come from its
     * Jacobian, which does not depend on the point. Follows changes of the
     * parameters. @throws TypeError unless structure() is Linear with one argument.
     */
    [[nodiscard]] OpPtr as_linear() const;

    /**
     * @brief The operator as a BilinearOperator in its two arguments.
     *
     * fix_left(a) and fix_right(b) are the partial derivatives at the fixed
     * argument. @throws TypeError unless structure() is Bilinear.
     */
    [[nodiscard]] BilinearPtr as_bilinear() const;

    /**
     * @brief The operator as a NonlinearOperator (one argument).
     *
     * Its jacobian() is exact when has_exact_jacobian(), approximate
     * otherwise; approximate_jacobian() uses Linearization::Approximate.
     * @throws TypeError unless the operator has one argument.
     */
    [[nodiscard]] NonlinearPtr as_nonlinear() const;

    /**
     * @brief Taylor remainders \f$|G(x + h v) - G(x) - h\, DG(x) v|_\infty\f$
     *        for \f$h = h_0 2^{-i}\f$, \f$i < n\f$ (one-argument operators).
     *
     * They fall by about 4 per halving for an exact Jacobian and by about 2
     * for a first-order approximation.
     */
    [[nodiscard]] std::vector<Real> check_jacobian(const Form& x, const Form& v, Real h0 = 1e-2, int n = 6,
                                                   Linearization kind = Linearization::Exact) const;

    /// @brief Name used in error messages.
    [[nodiscard]] const std::string& name() const noexcept;

    /// @cond INTERNAL
    struct Impl;
    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }
    /// @endcond

private:
    explicit ComposedOperator(std::unique_ptr<Impl> impl);
    void require_single_output(const char* what) const;
    std::unique_ptr<Impl> impl_;
};

} // namespace declib

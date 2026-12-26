/**
 * @file bilinear_operator.hpp
 * @brief Bilinear operators \f$B : U \times V \to W\f$ on forms.
 */
#pragma once

#include <memory>
#include <string>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/form_space.hpp"
#include "declib/operators/derivative_quality.hpp"
#include "declib/operators/linear_operator.hpp"

namespace declib {

class Expr;
class MultiOperator;

/// @cond INTERNAL
namespace detail {
class OwnStatements;
} // namespace detail
/// @endcond

/**
 * @brief A bilinear map \f$B : U \times V \to W\f$ between form spaces.
 *
 * Examples are the wedge product and the interior product. Freezing one
 * argument gives a LinearOperator, which is how bilinear operators enter
 * solvers and how their Jacobians are formed:
 * \f$\partial B(a,b)[\delta a, \delta b] = B(\delta a, b) + B(a, \delta b)\f$,
 * that is `fix_right(b)` applied to \f$\delta a\f$ plus `fix_left(a)`
 * applied to \f$\delta b\f$.
 */
class BilinearOperator : public std::enable_shared_from_this<BilinearOperator> {
public:
    virtual ~BilinearOperator() = default;

    /// @brief Space \f$U\f$ of the first argument.
    [[nodiscard]] virtual const SpacePtr& left() const noexcept = 0;

    /// @brief Space \f$V\f$ of the second argument.
    [[nodiscard]] virtual const SpacePtr& right() const noexcept = 0;

    /// @brief Space \f$W\f$ of the result.
    [[nodiscard]] virtual const SpacePtr& range() const noexcept = 0;

    /// @brief \f$c = B(a, b)\f$.
    virtual void apply(const Form& a, const Form& b, Form& c) const = 0;

    /// @brief \f$c \mathrel{+}= s B(a, b)\f$. The default calls apply() into a temporary.
    virtual void apply_add(const Form& a, const Form& b, Form& c, Scalar s = 1) const;

    /// @brief Convenience: a new form \f$B(a, b)\f$ in range().
    [[nodiscard]] Form operator()(const Form& a, const Form& b) const;

    /// @brief The expression node \f$B(a, b)\f$ (see Expr, ComposedOperator); Expr is declared with ComposedOperator.
    [[nodiscard]] Expr operator()(const Expr& a, const Expr& b) const;

    /**
     * @brief The linear operator \f$b \mapsto B(a, b)\f$.
     *
     * Holds @p a by reference: updating @p a updates the operator, which is
     * what a Newton iteration needs. @p a must outlive the returned operator.
     */
    [[nodiscard]] virtual OpPtr fix_left(const Form& a) const;

    /// @brief The linear operator \f$a \mapsto B(a, b)\f$. Holds @p b by reference.
    [[nodiscard]] virtual OpPtr fix_right(const Form& b) const;

    /**
     * @brief True when \f$B(a, b)\f$ is linear in \f$a\f$ for fixed \f$b\f$,
     *        so that fix_right() is the exact derivative with respect to \f$a\f$.
     *
     * Composed operators (ComposedOperator) use it for their structure and
     * exact Jacobians. The default is true.
     */
    [[nodiscard]] virtual bool is_linear_in_left() const noexcept { return true; }

    /// @brief True when \f$B(a, b)\f$ is linear in \f$b\f$, so that fix_left() is exact. The default is true.
    [[nodiscard]] virtual bool is_linear_in_right() const noexcept { return true; }

    /**
     * @brief True when the exact derivative with respect to \f$a\f$ is available
     *        (exact_jacobian_left()); the default is is_linear_in_left().
     *
     * An operator that is nonlinear but differentiable in \f$a\f$ overrides it
     * together with exact_jacobian_left(). Composed operators use it for
     * their exact Jacobians.
     */
    [[nodiscard]] virtual bool has_exact_jacobian_left() const noexcept { return is_linear_in_left(); }

    /// @brief As has_exact_jacobian_left(), for \f$b\f$ (exact_jacobian_right()); the default is is_linear_in_right().
    [[nodiscard]] virtual bool has_exact_jacobian_right() const noexcept { return is_linear_in_right(); }

    /**
     * @brief The exact derivative \f$\delta a \mapsto \partial_a B(a, b)\, \delta a\f$ at \f$(a, b)\f$.
     *
     * The default is fix_right(b) when is_linear_in_left(). Holds its
     * arguments by reference.
     * @throws TypeError if has_exact_jacobian_left() is false.
     */
    [[nodiscard]] virtual OpPtr exact_jacobian_left(const Form& a, const Form& b) const;

    /// @brief As exact_jacobian_left(), for \f$b\f$: fix_left(a) by default. @throws TypeError if
    ///        has_exact_jacobian_right() is false.
    [[nodiscard]] virtual OpPtr exact_jacobian_right(const Form& a, const Form& b) const;

    /**
     * @brief An approximate derivative with respect to \f$a\f$ at \f$(a, b)\f$,
     *        or null when the approximation drops it (treats \f$a\f$ as constant).
     *
     * Used by the approximate Jacobians of composed operators. The default
     * is fix_right(b) when is_linear_in_left(), null otherwise. Holds its
     * arguments by reference.
     */
    [[nodiscard]] virtual OpPtr approximate_jacobian_left(const Form& a, const Form& b) const;

    /**
     * @brief An approximate derivative with respect to \f$b\f$ at \f$(a, b)\f$,
     *        or null when the approximation drops it.
     *
     * The default is fix_left(a) when is_linear_in_right(), null otherwise;
     * InteriorProduct returns its Picard linearization(). Holds its arguments
     * by reference.
     */
    [[nodiscard]] virtual OpPtr approximate_jacobian_right(const Form& a, const Form& b) const;

    /**
     * @brief True when approximate_jacobian_left() returns an operator,
     *        false when the approximation drops the derivative with respect
     *        to \f$a\f$.
     *
     * Approximate Jacobians of composed operators leave a block null when
     * the approximation drops every path from an argument to an output. The
     * default is is_linear_in_left(), which matches the default
     * approximate_jacobian_left(): an operator that overrides
     * approximate_jacobian_left() to return an operator where it is not
     * linear in \f$a\f$ must override this too, or composed operators treat
     * the derivative as dropped.
     */
    [[nodiscard]] virtual bool has_approximate_jacobian_left() const noexcept { return is_linear_in_left(); }

    /// @brief As has_approximate_jacobian_left(), for approximate_jacobian_right(); the default is is_linear_in_right().
    [[nodiscard]] virtual bool has_approximate_jacobian_right() const noexcept { return is_linear_in_right(); }

    /**
     * @brief True when piecewise_jacobian_left() is available: the exact
     *        derivative with respect to \f$a\f$, or the derivative of the
     *        active branch for an operator smooth only between switching
     *        points. The default is has_exact_jacobian_left().
     */
    [[nodiscard]] virtual bool has_piecewise_jacobian_left() const noexcept { return has_exact_jacobian_left(); }

    /// @brief As has_piecewise_jacobian_left(), for \f$b\f$; the default is has_exact_jacobian_right().
    [[nodiscard]] virtual bool has_piecewise_jacobian_right() const noexcept { return has_exact_jacobian_right(); }

    /**
     * @brief True when exact_jacobian_left() couples every degree of freedom
     *        (a dependence on a domain-wide quantity), so that it is dense
     *        once assembled. Linearization::Approximate then keeps
     *        approximate_jacobian_left(). The default is false.
     */
    [[nodiscard]] virtual bool has_dense_jacobian_left() const noexcept { return false; }

    /// @brief As has_dense_jacobian_left(), for \f$b\f$; the default is false.
    [[nodiscard]] virtual bool has_dense_jacobian_right() const noexcept { return false; }

    /**
     * @brief The exact derivative with respect to \f$a\f$ where there is one,
     *        else the derivative of the active branch at \f$(a, b)\f$
     *        (Linearization::Piecewise).
     *
     * The default is exact_jacobian_left(). InteriorProduct gives the
     * derivative in the vector field with the upwind side frozen for a
     * sharp switch. Holds its arguments by reference.
     * @throws TypeError if has_piecewise_jacobian_left() is false.
     */
    [[nodiscard]] virtual OpPtr piecewise_jacobian_left(const Form& a, const Form& b) const;

    /**
     * @brief As piecewise_jacobian_left(), for \f$b\f$: exact_jacobian_right() by
     *        default; InteriorProduct::derivative_in_form() for the
     *        piecewise-smooth reconstructions.
     * @throws TypeError if has_piecewise_jacobian_right() is false.
     */
    [[nodiscard]] virtual OpPtr piecewise_jacobian_right(const Form& a, const Form& b) const;

    /**
     * @brief True when apply_second_derivative() and
     *        apply_second_derivative_transpose() are available for the
     *        arguments @p s and @p t (0 for \f$a\f$, 1 for \f$b\f$).
     *
     * The default: true for an operator linear in both arguments (the pair
     * \f$(a, b)\f$ gives the partial applications, the pairs of an argument
     * with itself are zero), false otherwise. InteriorProduct has them for
     * nonlinear reconstructions through its frozen extrusion node.
     */
    [[nodiscard]] virtual bool has_second_derivative(int s, int t) const noexcept;

    /// @brief Whether apply() reads the data of argument @p s (0 left, 1 right): natural boundary data, exterior values. Default: false.
    [[nodiscard]] virtual bool reads_data(int s) const noexcept { return false; }

    /// @brief Whether apply() writes data of its result. Default: false.
    [[nodiscard]] virtual bool writes_data() const noexcept { return false; }

    /**
     * @brief Whether the Jacobians in argument @p s and their transposes
     *        carry the data parts (see NonlinearOperator::has_data_derivative()).
     *        Default: true when the operator neither reads the data of
     *        argument @p s nor writes data.
     */
    [[nodiscard]] virtual bool has_data_derivative(int s) const noexcept { return !reads_data(s) && !writes_data(); }

    /**
     * @brief The second derivative \f$y = \partial_t \partial_s B(a, b)[v, u]\f$,
     *        @p v in argument @p s and @p u in argument @p t; symmetric in
     *        the two (with @p s and @p t exchanged).
     *
     * It is exact where differentiability(s, 1) and differentiability(t, 1)
     * are DerivativeQuality::Exact, and of the active branch otherwise.
     * @throws TypeError when has_second_derivative(s, t) is false.
     */
    virtual void apply_second_derivative(int s, int t, const Form& a, const Form& b, const Form& v, const Form& u,
                                         Form& y) const;

    /**
     * @brief The second-order adjoint: \f$z = (\partial_t \partial_s B(a, b)[v,
     *        \cdot])^T w\f$, @p v in argument @p s, @p w in the range and
     *        @p z in argument @p t (a coefficient covector).
     * @throws TypeError when has_second_derivative(s, t) is false.
     */
    virtual void apply_second_derivative_transpose(int s, int t, const Form& a, const Form& b, const Form& v,
                                                   const Form& w, Form& z) const;

    /**
     * @brief The quality of the derivative of order @p order with respect
     *        to argument @p argument (0 for \f$a\f$, 1 for \f$b\f$).
     *
     * Order 0 is DerivativeQuality::Exact. Order 1 is
     * quality_of(has_exact_jacobian_left(), has_piecewise_jacobian_left(),
     * has_approximate_jacobian_left()) for \f$a\f$, and likewise for
     * \f$b\f$. Higher orders: DerivativeQuality::Exact for an operator linear
     * in both arguments (its derivatives are the partial applications and
     * the partial transposes, to any order); otherwise, at order 2, the
     * weaker of the two first-order qualities where has_second_derivative()
     * holds for the argument with itself and with the other one
     * (DerivativeQuality::Exact or DerivativeQuality::Piecewise), and
     * DerivativeQuality::None beyond.
     * An argument other than 0 or 1 gives DerivativeQuality::None.
     */
    [[nodiscard]] virtual DerivativeQuality differentiability(int argument, int order = 1) const noexcept;

    /**
     * @brief The Jacobian of \f$(a, b) \mapsto B(a, b)\f$ at \f$(a, b)\f$ as a
     *        1x2 block operator \f$[\,\partial_a B \;\; \partial_b B\,]\f$.
     *
     * The domain is the multi-form space \f$U \times V\f$ (components
     * "left" and "right"), the range is \f$W\f$ (one component). The blocks
     * are exact_jacobian_left(a, b) and exact_jacobian_right(a, b) (fix_right(b)
     * and fix_left(a) for a bilinear operator). Throws TypeError when an
     * exact derivative is not available (has_exact_jacobian_left(),
     * has_exact_jacobian_right()); approximate_jacobian() covers that case.
     * Holds @p a and @p b by reference.
     */
    [[nodiscard]] std::shared_ptr<const MultiOperator> jacobian(const Form& a, const Form& b) const;

    /**
     * @brief The approximate Jacobian at \f$(a, b)\f$: the 1x2 block operator
     *        [approximate_jacobian_left(a, b), approximate_jacobian_right(a, b)].
     *
     * A block the approximation drops is null (a zero block). Same spaces as
     * jacobian(). Holds @p a and @p b by reference.
     */
    [[nodiscard]] std::shared_ptr<const MultiOperator> approximate_jacobian(const Form& a, const Form& b) const;

    /**
     * @brief The 1x2 block operator [piecewise_jacobian_left(a, b),
     *        piecewise_jacobian_right(a, b)]: the Jacobian of
     *        Linearization::Piecewise. Same spaces as jacobian().
     * @throws TypeError when either piecewise derivative is not available.
     */
    [[nodiscard]] std::shared_ptr<const MultiOperator> piecewise_jacobian(const Form& a, const Form& b) const;

    /// @brief Name used in error messages.
    [[nodiscard]] virtual std::string name() const;

    /// @cond INTERNAL
    // Writes the statements of this product for the stencil representation
    // (src/ir/builder.hpp; inputs a and b) into b; false when the product
    // has none and stays an opaque call.
    [[nodiscard]] virtual bool lower(ir::NodeBuilder&) const { return false; }
    // Whether the transpose of the derivative in argument s (0 or 1) is
    // lowered (the gather form of the statements' adjoint); false keeps it
    // an opaque call where the gather form would be too large to compile.
    [[nodiscard]] virtual bool lowers_adjoint(int s) const
    {
        (void)s;
        return true;
    }
    // Whether that transpose is lowered only with its partials computed
    // into storage first (ir::Step::stored): where recomputing them at every
    // point that reads them would be too large to compile.
    [[nodiscard]] virtual bool stores_adjoint_partials(int s) const
    {
        (void)s;
        return false;
    }

    // apply(), and the transpose and the matrix of its derivative in
    // argument s (0 or 1), by the statements that lower() writes: the
    // generated kernels of this one operator, built at the first use, or the
    // host evaluator of the statements where kernels cannot be built. The
    // argument s of a map that is linear in it is not read and may be null.
    // With `data`, the transpose takes the natural boundary data that the
    // result carries (writes_data()) from w's data part; it writes (or
    // clears) the data part of x. The rule is Exact or Piecewise.
    void apply_statements(const Form& a, const Form& b, Form& c) const;
    void apply_statements_transpose(int s, const Form* a, const Form* b, const Form& w, Form& x, bool data = true,
                                    Linearization rule = Linearization::Exact) const;
    [[nodiscard]] Mat assemble_statements(int s, const Form* a, const Form* b, MatType type,
                                          Linearization rule = Linearization::Exact) const;

protected:
    detail::OwnStatements& own_statements() const;

private:
    mutable std::shared_ptr<detail::OwnStatements> own_statements_;
    /// @endcond
};

/// @brief Shared pointer to an immutable BilinearOperator.
using BilinearPtr = std::shared_ptr<const BilinearOperator>;

/**
 * @brief The transpose of @p B in its first argument: the operator
 *        \f$T(b, w) = B(\cdot, b)^T w\f$, \f$V \times W \to U\f$ for
 *        \f$B : U \times V \to W\f$.
 *
 * The adjoint of \f$a \mapsto B(a, b)\f$ applied to @p w, as an operator
 * of both: in an expression graph (Expr) it is the node that applies the
 * transpose of an operator that depends on the state, as in
 * \f$L(x)^T W L(x) a\f$. Linear in \f$w\f$; linear in \f$b\f$ when
 * @p B is bilinear, and then fix_left() and fix_right() are exact (the
 * latter's transpose is \f$z \mapsto B(z, \cdot)^T w\f$). Coefficient
 * vectors, as LinearOperator::apply_transpose().
 * @throws TypeError if @p B is not linear in its first argument.
 */
[[nodiscard]] BilinearPtr transpose_left(BilinearPtr B);

/**
 * @brief The transpose of @p B in its second argument:
 *        \f$T(a, w) = B(a, \cdot)^T w\f$, \f$U \times W \to V\f$.
 *
 * As transpose_left() with the arguments exchanged.
 * @throws TypeError if @p B is not linear in its second argument.
 */
[[nodiscard]] BilinearPtr transpose_right(BilinearPtr B);

} // namespace declib

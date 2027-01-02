/**
 * @file checks.hpp
 * @brief Checks of derivatives: dot-product tests of adjoints and Taylor
 *        tests of second derivatives.
 */
#pragma once

#include <vector>

#include "declib/core/types.hpp"
#include "declib/forms/form.hpp"
#include "declib/forms/multi_form.hpp"
#include "declib/operators/composed.hpp"
#include "declib/operators/linear_operator.hpp"
#include "declib/operators/nonlinear_operator.hpp"

namespace declib {

/**
 * @brief The dot-product test of a transpose:
 *        \f$|\langle A v, w \rangle - \langle v, A^T w \rangle| /
 *        (\|A v\|\, \|w\| + \|v\|\, \|A^T w\|)\f$.
 *
 * The brackets are Euclidean dot products of coefficient vectors, the
 * convention of LinearOperator::apply_transpose() and of every adjoint of
 * the library, and the norms are 2-norms. Round-off (about
 * \f$10^{-15}\f$) for a correct transpose. @p v is in domains() and
 * @p w in ranges(); collective. Zero when both products vanish; for an
 * operator that vanishes up to round-off the ratio is of order one, so
 * compare \f$|\langle A v, w \rangle - \langle v, A^T w \rangle|\f$
 * with an absolute floor there.
 * @throws TypeError if @p v or @p w is not in the spaces of @p A.
 */
[[nodiscard]] Real check_adjoint(const LinearOperator& A, const MultiForm& v, const MultiForm& w);

/// @brief check_adjoint() of an operator on forms.
[[nodiscard]] Real check_adjoint(const LinearOperator& A, const Form& v, const Form& w);

/**
 * @brief How far @p A : \f$V \to V^*\f$ is from self-adjoint in the duality
 *        pairing: \f$|\langle v, A w \rangle - \langle w, A v \rangle| /
 *        (\|v\|\, \|A w\| + \|w\|\, \|A v\|)\f$.
 *
 * Round-off (about \f$10^{-15}\f$) for the mass matrix of a Hodge star, and
 * up to the tolerance of its solve for a star that solves. Norms as in
 * check_adjoint(); collective. quadratic() needs such an operator.
 * @throws TypeError unless @p v and @p w are in the domain of @p A and its
 *         range is the dual space.
 */
[[nodiscard]] Real self_adjoint_defect(const LinearOperator& A, const Form& v, const Form& w);

/**
 * @brief The dot-product test of the Jacobian of @p F at @p x: its
 *        jacobian() (Linearization::Exact), piecewise_jacobian()
 *        (Linearization::Piecewise) or approximate_jacobian() against its
 *        apply_jacobian() and apply_jacobian_transpose() products.
 *
 * Returns the larger of check_adjoint() of the Jacobian and the
 * dot-product test of apply_jacobian() against apply_jacobian_transpose()
 * (Linearization::Exact only; those two products are the exact ones).
 * @throws TypeError when @p F has no linearization of that kind.
 */
[[nodiscard]] Real check_adjoint(const NonlinearOperator& F, const MultiForm& x, const MultiForm& v,
                                 const MultiForm& w, Linearization kind = Linearization::Exact);

/**
 * @brief The dot-product test of the derivative graphs of @p G at @p x:
 *        \f$\langle DG\, v, w \rangle\f$ from ComposedOperator::tangent_operator()
 *        against \f$\langle v, DG^T w \rangle\f$ from
 *        ComposedOperator::adjoint_operator(), relative as for linear operators.
 *
 * @p x and @p v are in the domains() of @p G, @p w in its ranges().
 * @throws TypeError as tangent() and adjoint() for @p kind.
 */
[[nodiscard]] Real check_adjoint(const ComposedOperator& G, const MultiForm& x, const MultiForm& v,
                                 const MultiForm& w, Linearization kind = Linearization::Exact);

/// @brief check_adjoint() of a one-argument, one-output composed operator, on forms.
[[nodiscard]] Real check_adjoint(const ComposedOperator& G, const Form& x, const Form& v, const Form& w,
                                 Linearization kind = Linearization::Exact);

/// @brief The result of check_second_derivative().
struct SecondDerivativeCheck {
    /**
     * @brief \f$|A(x + h v) - A(x) - h\, S(x; v)|_\infty\f$ for
     *        \f$h = h_0 2^{-i}\f$, \f$i < n\f$, with \f$A(x) = DG(x)^T w\f$
     *        and \f$S(x; v) = (D^2 G(x)[v])^T w\f$: they fall by about 4 per
     *        halving when the second derivative is exact (and sit at
     *        round-off when \f$A\f$ is affine in \f$x\f$).
     */
    std::vector<Real> remainders;
    /**
     * @brief \f$|\langle S(x; v), u \rangle - \langle S(x; u), v \rangle|\f$
     *        relative to \f$\|S(x; v)\|\, \|u\| + \|S(x; u)\|\, \|v\|\f$: both
     *        are \f$w^T D^2 G(x)[v, u]\f$, so round-off for an exact second
     *        derivative.
     */
    Real symmetry = 0;
};

/**
 * @brief Taylor test and symmetry test of the second-order adjoint
 *        product of @p G at @p x, along @p v and @p u, with weights @p w.
 *
 * \f$A\f$ is ComposedOperator::adjoint_operator() and \f$S\f$
 * ComposedOperator::second_order_adjoint_operator() with a zero direction
 * of the weights, both with respect to the arguments. @p x, @p v and @p u
 * are in the domains() of @p G, @p w in its ranges().
 * @throws TypeError as ComposedOperator::second_order_adjoint_operator()
 *         for @p kind.
 */
[[nodiscard]] SecondDerivativeCheck check_second_derivative(const ComposedOperator& G, const MultiForm& x,
                                                            const MultiForm& v, const MultiForm& u,
                                                            const MultiForm& w, Real h0 = 1e-2, int n = 6,
                                                            Linearization kind = Linearization::Exact);

/// @brief check_second_derivative() of a one-argument, one-output composed operator, on forms.
[[nodiscard]] SecondDerivativeCheck check_second_derivative(const ComposedOperator& G, const Form& x, const Form& v,
                                                            const Form& u, const Form& w, Real h0 = 1e-2, int n = 6,
                                                            Linearization kind = Linearization::Exact);

/**
 * @brief Taylor test and symmetry test of the second derivative of a
 *        nonlinear operator @p F at @p x, along @p v and @p u, with weights @p w.
 *
 * \f$A(y) = DF(y)^T w\f$ is NonlinearOperator::apply_jacobian_transpose()
 * (Linearization::Exact) or the transpose of
 * NonlinearOperator::piecewise_jacobian() (Linearization::Piecewise), and
 * \f$S(x; v)\f$ is NonlinearOperator::apply_second_derivative_transpose().
 * SecondDerivativeCheck::symmetry is the larger of the symmetry test of
 * \f$S\f$ and the dot-product test of
 * NonlinearOperator::apply_second_derivative() against it,
 * \f$|\langle D^2 F(x)[v, u], w \rangle - \langle S(x; v), u \rangle|\f$
 * relative to \f$\|D^2 F(x)[v, u]\|\, \|w\| + \|S(x; v)\|\, \|u\|\f$.
 * @p x, @p v and @p u are in the domains() of @p F, @p w in its ranges().
 * @throws TypeError when @p F has no second derivative or no Jacobian of that kind.
 */
[[nodiscard]] SecondDerivativeCheck check_second_derivative(const NonlinearOperator& F, const MultiForm& x,
                                                            const MultiForm& v, const MultiForm& u,
                                                            const MultiForm& w, Real h0 = 1e-2, int n = 6,
                                                            Linearization kind = Linearization::Exact);

/// @brief check_second_derivative() of a nonlinear operator on forms.
[[nodiscard]] SecondDerivativeCheck check_second_derivative(const NonlinearOperator& F, const Form& x, const Form& v,
                                                            const Form& u, const Form& w, Real h0 = 1e-2, int n = 6,
                                                            Linearization kind = Linearization::Exact);

} // namespace declib
